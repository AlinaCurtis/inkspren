use crate::KernelId;
use super::{Range, Seg, Step};
use inkspren_core::gguf::{T_IQ3_XXS, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K};
use crate::Result;

#[derive(Clone, Copy)]
pub(super) enum Projection {
    Input,
    Output,
}

fn eligible(s: &Seg) -> bool {
    let block_bytes = match s.wtype {
        T_IQ3_XXS => 98,
        T_IQ4_XS => 136,
        T_Q4_K => 144,
        T_Q5_K => 176,
        T_Q6_K => 210,
        _ => return false,
    };
    s.epi == 0
        && s.in_off.is_multiple_of(4)
        && s.w_lo.is_multiple_of(2)
        && s.nrows.is_multiple_of(64)
        && s.k.is_multiple_of(256)
        && s.row_bytes == s.k / 256 * block_bytes
}

fn covered_rows(tokens: usize, stride: u32) -> usize {
    if tokens >= 32 && stride.is_multiple_of(4) {
        tokens / 16 * 16
    } else {
        0
    }
}

impl Step<'_> {
    pub(super) fn mv_qk_projection(
        &mut self,
        segs: &[Seg],
        tokens: usize,
        kind: Projection,
    ) -> Result<()> {
        let (arenas, stride) = self.act_rows(tokens);
        let covered = covered_rows(tokens, stride);
        if covered == 0
            || self.ms_strict_width.is_some()
            || self.generation
            || !self.prefill.is_fast()
            || !self.device.packed_dense()
        {
            return self.mv_qk_vector(segs, tokens, arenas, stride, kind);
        }
        let matrix;
        let segs = if segs.iter().all(eligible) {
            segs
        } else {
            let (packed, vector): (Vec<_>, Vec<_>) = segs.iter().copied().partition(eligible);
            self.mv_qk_vector(&vector, tokens, arenas.clone(), stride, kind)?;
            if packed.is_empty() {
                return Ok(());
            }
            matrix = packed;
            &matrix
        };
        // Arena rows run newest-first; the vector tail starts at the first uncovered address.
        let split = arenas.start + covered * stride as usize;
        self.mv_matrix_in(KernelId::MvQkWmma, segs, covered, arenas.start..split, stride)?;
        if covered != tokens {
            self.mv_qk_vector(segs, tokens - covered, split..arenas.end, stride, kind)?;
        }
        Ok(())
    }

    fn mv_qk_vector(
        &mut self,
        segs: &[Seg],
        tokens: usize,
        arenas: Range<usize>,
        stride: u32,
        kind: Projection,
    ) -> Result<()> {
        let _ = kind;
        if tokens >= 2 {
            self.mv_projection_tile_in::<4>(
                KernelId::MvQkProj,
                segs,
                tokens,
                0,
                arenas,
                stride,
            )
        } else {
            self.mv_in(segs, tokens, arenas, stride)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_matrix_needs_aligned_complete_tiles() {
        let q6 = Seg {
            wtype: T_Q6_K,
            nrows: 1024,
            k: 2304,
            row_bytes: 9 * 210,
            in_off: 4,
            ..Default::default()
        };
        assert!(eligible(&q6));
        assert!(eligible(&Seg {
            wtype: T_Q5_K,
            row_bytes: 9 * 176,
            ..q6
        }));
        for invalid in [
            Seg {
                wtype: inkspren_core::gguf::T_Q4_K,
                ..q6
            },
            Seg { nrows: 1023, ..q6 },
            Seg { k: 2305, ..q6 },
            Seg {
                row_bytes: q6.row_bytes + 2,
                ..q6
            },
            Seg { w_lo: 1, ..q6 },
            Seg { in_off: 1, ..q6 },
            Seg { epi: 1, ..q6 },
        ] {
            assert!(!eligible(&invalid));
        }
        for (tokens, covered) in [
            (1, 0),
            (22, 0),
            (31, 0),
            (32, 32),
            (33, 32),
            (51, 48),
            (255, 240),
            (256, 256),
        ] {
            assert_eq!(covered_rows(tokens, 4), covered);
            assert_eq!(covered_rows(tokens, 5), 0);
        }
    }

    /// The staged 64-token kernel must reproduce k_mv_qk_wmma bit for bit and write exactly the
    /// arena words it writes, for each K-quant format and every 16-token remainder of a tile.
    #[cfg(all(feature = "cuda", feature = "iq3"))]
    #[test]
    #[ignore = "requires an explicitly assigned CUDA GPU; no model required"]
    fn staged_qk_projection_matches_wmma() -> Result<()> {
        use crate::driver::{self, LaunchConfig, PushKernelArg};
        use crate::model::abi::{ArgPack, MvArgs, MvQ8Args};
        let ctx = driver::new_context(driver::device_ordinal()?)?;
        driver::validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let module = driver::load_module(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/qk_wmma.module")),
        )?;
        const K: usize = 2304;
        const ROWS: usize = 128;
        const STRIDE: usize = K + ROWS + 64;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Positive f16 scales in [2^-7, 2^-6).
        let half = |bits: u64| (0x2000u16 | (bits as u16 & 0x3ff)).to_le_bytes();
        for (wtype, block) in [(T_Q4_K, 144usize), (T_Q5_K, 176), (T_Q6_K, 210)] {
            let row_bytes = K / 256 * block;
            let mut weights: Vec<u8> = (0..ROWS * row_bytes).map(|_| next() as u8).collect();
            for b in 0..ROWS * K / 256 {
                let at = b * block;
                if wtype == T_Q6_K {
                    weights[at + 208..at + 210].copy_from_slice(&half(next()));
                } else {
                    weights[at..at + 2].copy_from_slice(&half(next()));
                    weights[at + 2..at + 4].copy_from_slice(&half(next()));
                }
            }
            let w = stream.clone_htod(&weights)?;
            for tokens in [16usize, 32, 48, 64, 80, 112, 640] {
                let arena: Vec<f32> = (0..tokens.next_multiple_of(64) * STRIDE)
                    .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0)
                    .collect();
                let mut mv = MvArgs {
                    nseg: 1,
                    tstride: STRIDE as u32,
                    ..Default::default()
                };
                mv.seg[0] = Seg {
                    row_bytes: row_bytes as u32,
                    wtype,
                    nrows: ROWS as u32,
                    k: K as u32,
                    out_off: K as u32,
                    ..Default::default()
                };
                let args = ArgPack::new(&[MvQ8Args {
                    mv,
                    tokens: tokens as u32,
                }]);
                let null = 0u64;
                let mut outs = Vec::new();
                for (kernel, tile) in [(KernelId::MvQkWmma, 32), (KernelId::MvQkWmma64, 64)] {
                    let mut a = stream.clone_htod(&arena)?;
                    let fun = module.load_function(kernel.name())?;
                    let mut builder = stream.launch_builder(&fun);
                    builder
                        .arg(&w)
                        .arg(&null)
                        .arg(&mut a)
                        .arg(&null)
                        .arg(&null)
                        .arg(&null)
                        .arg(&args);
                    unsafe {
                        builder.launch(LaunchConfig {
                            grid_dim: ((ROWS / 64) as u32, tokens.div_ceil(tile) as u32, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?
                    };
                    outs.push(stream.clone_dtoh(&a)?);
                }
                stream.synchronize()?;
                let written = outs[0].iter().zip(&arena).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert!(written >= ROWS * tokens * 9 / 10, "wtype {wtype} tokens {tokens}: wmma wrote {written} words");
                if let Some(i) = outs[0].iter().zip(&outs[1]).position(|(a, b)| a.to_bits() != b.to_bits()) {
                    panic!(
                        "wtype {wtype} tokens {tokens}: token {} column {}: staged {} vs wmma {}",
                        i / STRIDE,
                        i % STRIDE,
                        outs[1][i],
                        outs[0][i]
                    );
                }
                eprintln!("wtype {wtype} tokens {tokens}: {written} words identical");
            }
        }
        Ok(())
    }
}
