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

/// CUDA K-quant dense prefill with the raw blocks staged in shared memory (`k_mv_qk_staged`,
/// lever 4, DENSE_PREFILL.md): on unless `INK_QK_BLOCKS=0`, which keeps `k_mv_qk_wmma64`.
/// Both give the same output.
fn qk_blocks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INK_QK_BLOCKS").is_none_or(|v| v != "0"))
}

/// CUDA K-quant dense prefill v2 (`k_mv_qk_staged128` / `k_mv_qk_staged64_v2`: hoisted pair-j
/// scale decoding + XOR-swizzled `ldmatrix.x4` activation loads + 128-token tiles, lever 4 v2):
/// on unless `INK_QK_V2=0`, which keeps `k_mv_qk_staged` v1. Bit-identical to `k_mv_qk_wmma`.
fn qk_v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INK_QK_V2").is_none_or(|v| v != "0"))
}

/// Whether `k_mv_qk_staged` can run segment `s` (already `eligible`): Q4_K, Q5_K or Q6_K with an
/// 8-byte-aligned weight offset (its 8-byte copies keep each row's offset mod 8).
fn blocks_fit(s: &Seg) -> bool {
    matches!(s.wtype, T_Q4_K | T_Q5_K | T_Q6_K) && s.w_lo.is_multiple_of(8)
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
        if !(cfg!(feature = "cuda")
            && super::qk_staged()
            && qk_blocks()
            && self.mv_qk_blocks(segs, covered, arenas.start..split, stride)?)
        {
            self.mv_matrix_in(KernelId::MvQkWmma, segs, covered, arenas.start..split, stride)?;
        }
        if covered != tokens {
            self.mv_qk_vector(segs, tokens - covered, split..arenas.end, stride, kind)?;
        }
        Ok(())
    }

    /// CUDA: Q4_K/Q5_K/Q6_K segments through `k_mv_qk_staged` (raw blocks staged in shared
    /// memory, FP16 activations made once per input by `k_quant_x_f16` into dead `act` scratch);
    /// other formats through `mv_matrix_in` as before. Same output. Returns false, having
    /// launched nothing, when the activations don't fit or the layout doesn't allow it.
    fn mv_qk_blocks(&mut self, segs: &[Seg], covered: usize, arenas: Range<usize>, stride: u32) -> Result<bool> {
        if !stride.is_multiple_of(4) || covered < 16 {
            return Ok(false);
        }
        let (staged, rest): (Vec<Seg>, Vec<Seg>) = segs.iter().copied().partition(blocks_fit);
        if staged.is_empty() {
            return Ok(false);
        }
        // FP16 copies of each distinct input, K/2 words each, in `act` (dead during projections).
        let act_limit = (super::TOPK * super::FF) as u32;
        let act0 = self.ar.act.next_multiple_of(4);
        let act_end = self.ar.act + act_limit;
        let disjoint = |off: u32, len: u32| off + len <= self.ar.act || off >= act_end;
        if !segs.iter().all(|s| disjoint(s.in_off, s.k) && disjoint(s.out_off, s.nrows)) {
            return Ok(false);
        }
        let mut unique: arrayvec::ArrayVec<Seg, 12> = arrayvec::ArrayVec::new();
        let mut q_segs: arrayvec::ArrayVec<Seg, 12> = arrayvec::ArrayVec::new();
        let mut cursor = act0;
        for &s in &staged {
            let slot = match unique.iter().find(|u| u.in_off == s.in_off && u.k == s.k) {
                Some(u) => u.in2_off as u32,
                None => {
                    let words = s.k / 2;
                    if cursor + words > act_end {
                        return Ok(false);
                    }
                    unique.push(Seg { in2_off: cursor as i32, ..s });
                    cursor += words;
                    cursor - words
                }
            };
            q_segs.push(Seg { in2_off: slot as i32, ..s });
        }
        let (mv, _) = self.mv_args(&unique, stride, 64);
        let max_k = unique.iter().map(|s| s.k as usize).max().unwrap_or(0);
        self.go_in(
            KernelId::QuantXF16,
            &super::MvQ8Args { mv, tokens: covered as u32 },
            ((max_k / 4).div_ceil(256), covered, unique.len()),
            256,
            arenas.clone(),
            0,
        )?;
        let (mv, blocks) = self.mv_args(&q_segs, stride, 64);
        let (qk_kernel, tok_tile) = if qk_v2() {
            if covered >= 64 && blocks * covered.div_ceil(128) >= 92 {
                (KernelId::MvQkStaged128, 128)
            } else {
                (KernelId::MvQkStaged64V2, 64)
            }
        } else {
            (KernelId::MvQkStaged, 64)
        };
        self.go_in(
            qk_kernel,
            &super::MvQ8Args { mv, tokens: covered as u32 },
            (blocks, covered.div_ceil(tok_tile), 1),
            128,
            arenas.clone(),
            0,
        )?;
        if !rest.is_empty() {
            self.mv_matrix_in(KernelId::MvQkWmma, &rest, covered, arenas, stride)?;
        }
        Ok(true)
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

    /// The staged 64-token kernel, and k_quant_x_f16 + k_mv_qk_staged (raw blocks staged in shared
    /// memory, lever 4), must reproduce k_mv_qk_wmma bit for bit and write exactly the arena words
    /// it writes (outside the FP16 slot), for each K-quant format and every 16-token remainder.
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
        // Input [0, K), output [K, K + ROWS), FP16 copy of the input from IN2 (K / 2 words).
        const IN2: usize = K + ROWS + 64;
        const STRIDE: usize = IN2 + K / 2 + 12;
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
            // + 8: the staged copy reads up to 8 bytes past the last row (inside the weights
            // buffer in the engine).
            let mut weights: Vec<u8> = (0..ROWS * row_bytes + 8).map(|_| next() as u8).collect();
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
            for tokens in [16usize, 32, 48, 64, 80, 112, 144, 208, 640] {
                let arena: Vec<f32> = (0..tokens.next_multiple_of(128) * STRIDE)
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
                    in2_off: IN2 as i32,
                    ..Default::default()
                };
                let args = ArgPack::new(&[MvQ8Args {
                    mv,
                    tokens: tokens as u32,
                }]);
                let null = 0u64;
                let mut outs = Vec::new();
                let launches: [&[(KernelId, (u32, u32, u32), u32)]; 5] = [
                    &[(KernelId::MvQkWmma, ((ROWS / 64) as u32, tokens.div_ceil(32) as u32, 1), 128)],
                    &[(KernelId::MvQkWmma64, ((ROWS / 64) as u32, tokens.div_ceil(64) as u32, 1), 128)],
                    &[
                        (KernelId::QuantXF16, ((K / 4).div_ceil(256) as u32, tokens as u32, 1), 256),
                        (KernelId::MvQkStaged, ((ROWS / 64) as u32, tokens.div_ceil(64) as u32, 1), 128),
                    ],
                    &[
                        (KernelId::QuantXF16, ((K / 4).div_ceil(256) as u32, tokens as u32, 1), 256),
                        (KernelId::MvQkStaged64V2, ((ROWS / 64) as u32, tokens.div_ceil(64) as u32, 1), 128),
                    ],
                    &[
                        (KernelId::QuantXF16, ((K / 4).div_ceil(256) as u32, tokens as u32, 1), 256),
                        (KernelId::MvQkStaged128, ((ROWS / 64) as u32, tokens.div_ceil(128) as u32, 1), 128),
                    ],
                ];
                for launch in launches {
                    let mut a = stream.clone_htod(&arena)?;
                    for &(kernel, grid_dim, threads) in launch {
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
                                grid_dim,
                                block_dim: (threads, 1, 1),
                                shared_mem_bytes: 0,
                            })?
                        };
                    }
                    outs.push(stream.clone_dtoh(&a)?);
                }
                stream.synchronize()?;
                let written = outs[0].iter().zip(&arena).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert!(written >= ROWS * tokens * 9 / 10, "wtype {wtype} tokens {tokens}: wmma wrote {written} words");
                for (name, out) in [
                    ("staged", &outs[1]),
                    ("blocks", &outs[2]),
                    ("blocks64_v2", &outs[3]),
                    ("blocks128", &outs[4]),
                ] {
                    let differs = out
                        .iter()
                        .zip(&outs[0])
                        .enumerate()
                        .find(|&(i, (a, b))| i % STRIDE < IN2 && a.to_bits() != b.to_bits());
                    if let Some((i, (a, b))) = differs {
                        panic!(
                            "wtype {wtype} tokens {tokens}: token {} column {}: {name} {a} vs wmma {b}",
                            i / STRIDE,
                            i % STRIDE,
                        );
                    }
                }
                eprintln!("wtype {wtype} tokens {tokens}: {written} words identical");
            }
        }
        Ok(())
    }

    /// Lever 4 (DENSE_PREFILL.md): `k_mv_q8_wmma16` (16-token tiles) must reproduce
    /// `k_mv_q8_wmma` bit for bit, with activations quantized in the kernel and pre-quantized by
    /// `k_quant_x_q8`, for the loop controllers' down shape (K = 4608) and the router's (128 rows).
    #[cfg(all(feature = "cuda", feature = "iq3"))]
    #[test]
    #[ignore = "requires an explicitly assigned CUDA GPU; no model required"]
    fn q8_tile16_matches_wmma() -> Result<()> {
        use crate::driver::{self, LaunchConfig, PushKernelArg};
        use crate::model::abi::{ArgPack, MvArgs, MvQ8Args};
        use inkspren_core::gguf::T_Q8_0;
        let ctx = driver::new_context(driver::device_ordinal()?)?;
        driver::validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let module = driver::load_module(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/q8_wmma.module")))?;
        let mut state = 0x51_7cc1_b727_220au64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (rows, k) in [(192usize, 4608usize), (128, 2304), (64, 4608)] {
            let row_bytes = k / 32 * 34;
            let mut weights: Vec<u8> = (0..rows * row_bytes).map(|_| next() as u8).collect();
            for b in weights.chunks_exact_mut(34) {
                b[..2].copy_from_slice(&(0x2000u16 | (next() as u16 & 0x83ff)).to_le_bytes());
            }
            let w = stream.clone_htod(&weights)?;
            // Input [0, k), output [k, k + rows), pre-quantized input from in2 (k / 32 * 9 words).
            let in2 = (k + rows + 64).next_multiple_of(4) as u32;
            let stride = (in2 as usize + k / 32 * 9 + 12).next_multiple_of(4);
            for tokens in [16usize, 32, 48, 64, 80, 112, 144, 640] {
                let arena: Vec<f32> = (0..tokens.next_multiple_of(128) * stride)
                    .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0)
                    .collect();
                let mut outs = Vec::new();
                // 0: live wmma, 1: live wmma16, 2: preq wmma, 3: preq wmma16,
                // 4: split16, 5: split32, 6: split64, 7: split128
                for arm in 0..8usize {
                    let prequant = arm >= 2;
                    let split = arm >= 4;
                    let row_tile = if arm == 7 { 128usize } else { 64usize };
                    let mut mv = MvArgs {
                        nseg: 1,
                        tstride: stride as u32,
                        ..Default::default()
                    };
                    mv.seg[0] = Seg {
                        row_bytes: row_bytes as u32,
                        wtype: T_Q8_0,
                        nrows: rows as u32,
                        k: k as u32,
                        out_off: k as u32,
                        in2_off: if prequant { in2 as i32 } else { -1 },
                        ..Default::default()
                    };
                    let args = ArgPack::new(&[MvQ8Args {
                        mv,
                        tokens: tokens as u32,
                    }]);
                    let null = 0u64;
                    let mut a = stream.clone_htod(&arena)?;
                    let mut launches: Vec<(KernelId, (u32, u32, u32), u32)> = Vec::new();
                    if prequant {
                        let qk = if split { KernelId::QuantX8Split } else { KernelId::QuantX8 };
                        launches.push((qk, ((k / 32).div_ceil(64) as u32, tokens as u32, 1), 256));
                    }
                    let blocks = rows.div_ceil(row_tile) as u32;
                    launches.push(match arm {
                        0 | 2 => (KernelId::MvQ8Wmma, (blocks, tokens.div_ceil(64) as u32, 1), 128),
                        1 | 3 => (KernelId::MvQ8Wmma16, (blocks, (tokens / 16) as u32, 1), 128),
                        4 => (KernelId::MvQ8WmmaSplit16, (blocks, (tokens / 16) as u32, 1), 128),
                        5 => (KernelId::MvQ8WmmaSplit32, (blocks, tokens.div_ceil(32) as u32, 1), 128),
                        6 => (KernelId::MvQ8WmmaSplit64, (blocks, tokens.div_ceil(64) as u32, 1), 128),
                        _ => (KernelId::MvQ8WmmaSplit128, (blocks, tokens.div_ceil(128) as u32, 1), 256),
                    });
                    for (kernel, grid_dim, threads) in launches {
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
                                grid_dim,
                                block_dim: (threads, 1, 1),
                                shared_mem_bytes: 0,
                            })?
                        };
                    }
                    outs.push(stream.clone_dtoh(&a)?);
                }
                stream.synchronize()?;
                let written = outs[0].iter().zip(&arena).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert!(written >= rows * tokens * 9 / 10, "rows {rows} tokens {tokens}: wmma wrote {written} words");
                for (name, i, j) in [
                    ("tile16", 0, 1),
                    ("prequant", 0, 2),
                    ("prequant tile16", 2, 3),
                    ("split16", 0, 4),
                    ("split32", 0, 5),
                    ("split64", 0, 6),
                    ("split128", 0, 7),
                ] {
                    // Columns from in2 hold the pre-quantized copy in the prequant runs.
                    let differs = outs[i]
                        .iter()
                        .zip(&outs[j])
                        .enumerate()
                        .position(|(at, (a, b))| at % stride < in2 as usize && a.to_bits() != b.to_bits());
                    if let Some(at) = differs {
                        panic!(
                            "rows {rows} k {k} tokens {tokens}: {name}: token {} column {}: {} vs {}",
                            at / stride,
                            at % stride,
                            outs[j][at],
                            outs[i][at]
                        );
                    }
                }
                eprintln!("rows {rows} k {k} tokens {tokens}: {written} words identical");
            }
        }
        Ok(())
    }

    /// Lever 8 items 6 and 7 (DECODE_ITEMS.md): `k_mv_iq3_xxs_lf` must reproduce `k_mv`'s
    /// IQ3_XXS rows bit for bit, and the dp4a decode matvecs must pick the same segments from the
    /// compact `seg_starts` table as from each segment's `tg_start` (table marked invalid), with
    /// the conv + residual epilogue, over several segments with partial last tiles.
    #[cfg(all(feature = "cuda", feature = "iq3"))]
    #[test]
    #[ignore = "requires an explicitly assigned CUDA GPU; no model required"]
    fn decode_matvec_variants_match() -> Result<()> {
        use crate::driver::{self, LaunchConfig, PushKernelArg};
        use crate::model::abi::{ArgPack, MvArgs};
        use inkspren_core::gguf::{T_BF16, T_Q8_0};
        let ctx = driver::new_context(driver::device_ordinal()?)?;
        driver::validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let module = driver::load_module(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/matvec.module")))?;
        const K: usize = 2304;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Arena: x [0, K), pre-quantized x (K / 32 * 10 words) at K, then outputs and residuals.
        let in2 = K as u32;
        let out0 = (K + K / 32 * 10 + 64) as u32;
        let rows_total = 400usize;
        let res0 = out0 + rows_total as u32 + 64;
        let mut arena = vec![0.0f32; res0 as usize + rows_total + 64];
        for v in &mut arena[..K] {
            *v = ((next() % 20001) as f32 - 10000.0) / 8192.0;
        }
        for i in 0..K / 32 * 8 {
            arena[K + i] = f32::from_bits(next() as u32);
        }
        for i in 0..K / 32 * 2 {
            arena[K + K / 32 * 8 + i] = (next() % 1000 + 1) as f32 / 65536.0;
        }
        for v in &mut arena[res0 as usize..] {
            *v = ((next() % 2001) as f32 - 1000.0) / 256.0;
        }
        let cs: Vec<f32> = (0..3 * rows_total).map(|_| ((next() % 2001) as f32 - 1000.0) / 512.0).collect();
        let taps: Vec<u8> = (0..4 * rows_total)
            .flat_map(|_| (((next() % 2001) as f32 - 1000.0) / 1024.0).to_ne_bytes())
            .collect();
        let pb = stream.clone_htod(&taps)?;
        let null = 0u64;
        // (kernel, row tile, weight type, block bytes per 256 or 32 values, segment rows). Kernels
        // of one weight type after the first must match the first bit for bit.
        let cases: [(&str, u32, u32, usize, &[u32]); 14] = [
            ("k_mv", 8, T_IQ3_XXS, 98, &[70, 41, 3]),
            ("k_mv_iq3_xxs_lf", 8, T_IQ3_XXS, 98, &[70, 41, 3]),
            ("k_mv_q8_dp4a_preq", 4, T_Q8_0, 34, &[37, 64, 5, 100, 12]),
            ("k_mv_q8_dp4a_preq_1r", 1, T_Q8_0, 34, &[37, 64, 5, 100, 12]),
            ("k_mv_bf16_1r", 1, T_BF16, 0, &[9, 4]),
            ("k_mv_q6k_dp4a_preq", 8, T_Q6_K, 210, &[70, 41, 3]),
            ("k_mv_q6k_dp4a_preq_lf2", 8, T_Q6_K, 210, &[70, 41, 3]),
            ("k_mv_q6k_dp4a_preq_lf3", 8, T_Q6_K, 210, &[70, 41, 3]),
            ("k_mv_q5k_dp4a_preq", 8, T_Q5_K, 176, &[70, 41, 3]),
            ("k_mv_q5k_dp4a_preq_lf2", 8, T_Q5_K, 176, &[70, 41, 3]),
            ("k_mv_q5k_dp4a_preq_lf3", 8, T_Q5_K, 176, &[70, 41, 3]),
            ("k_mv_q4k_dp4a_preq", 8, T_Q4_K, 144, &[70, 41, 3]),
            ("k_mv_q4k_dp4a_preq_lf2", 8, T_Q4_K, 144, &[70, 41, 3]),
            ("k_mv_q4k_dp4a_preq_lf3", 8, T_Q4_K, 144, &[70, 41, 3]),
        ];
        let mut first_of_type: std::collections::HashMap<u32, (&str, (Vec<f32>, Vec<f32>))> =
            std::collections::HashMap::new();
        for (name, tile, wtype, block, rows) in cases {
            let row_bytes = match wtype {
                T_Q8_0 => K / 32 * block,
                T_BF16 => K * 2,
                _ => K / 256 * block,
            };
            let total: usize = rows.iter().map(|&r| r as usize).sum();
            // Weights seeded by type, so k_mv and k_mv_iq3_xxs_lf read the same matrix.
            let mut wstate = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(wtype);
            let mut next = move || {
                wstate ^= wstate << 13;
                wstate ^= wstate >> 7;
                wstate ^= wstate << 17;
                wstate
            };
            let mut weights: Vec<u8> = (0..total * row_bytes).map(|_| next() as u8).collect();
            if wtype == T_IQ3_XXS || wtype == T_Q8_0 {
                let stride = if wtype == T_IQ3_XXS { 98 } else { 34 };
                for b in weights.chunks_exact_mut(stride) {
                    b[..2].copy_from_slice(&(0x2000u16 | (next() as u16 & 0x83ff)).to_le_bytes());
                }
            } else if wtype == T_Q6_K {
                for b in weights.chunks_exact_mut(block) {
                    b[208..210].copy_from_slice(&(0x2000u16 | (next() as u16 & 0x3ff)).to_le_bytes());
                }
            } else if wtype == T_Q4_K || wtype == T_Q5_K {
                for b in weights.chunks_exact_mut(block) {
                    b[..2].copy_from_slice(&(0x2000u16 | (next() as u16 & 0x3ff)).to_le_bytes());
                    b[2..4].copy_from_slice(&(0x2000u16 | (next() as u16 & 0x3ff)).to_le_bytes());
                }
            } else {
                for w in weights.chunks_exact_mut(2) {
                    w.copy_from_slice(&(0x3c00u16 | (next() as u16 & 0x83ff)).to_le_bytes());
                }
            }
            let w = stream.clone_htod(&weights)?;
            let mut mv = MvArgs { nseg: rows.len() as u32, ..Default::default() };
            let (mut first_row, mut blocks) = (0u32, 0u32);
            for (i, &n) in rows.iter().enumerate() {
                let epi = (i % 2) as u32;
                mv.seg[i] = Seg {
                    w_lo: first_row * row_bytes as u32,
                    row_bytes: row_bytes as u32,
                    wtype,
                    nrows: n,
                    k: K as u32,
                    tg_start: blocks,
                    in_off: 0,
                    in2_off: in2 as i32,
                    out_off: out0 + first_row,
                    epi,
                    res_off: if epi == 1 { (res0 + first_row) as i32 } else { -1 },
                    cs_off: 3 * first_row,
                    convw_off: 16 * first_row,
                    ..Default::default()
                };
                first_row += n;
                blocks += n.div_ceil(tile);
            }
            let fun = module.load_function(name)?;
            let mut outs = Vec::new();
            for valid in [true, false] {
                mv.set_seg_starts();
                if !valid {
                    mv.seg_starts[0] |= 0xFFFF;
                }
                let args = ArgPack::new(&[mv]);
                let mut a = stream.clone_htod(&arena)?;
                let mut c = stream.clone_htod(&cs)?;
                let mut builder = stream.launch_builder(&fun);
                builder.arg(&w).arg(&pb).arg(&mut a).arg(&null).arg(&mut c).arg(&null).arg(&args);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: (blocks, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?
                };
                outs.push((stream.clone_dtoh(&a)?, stream.clone_dtoh(&c)?));
            }
            stream.synchronize()?;
            let (a0, c0) = &outs[0];
            let out = &a0[out0 as usize..out0 as usize + total];
            assert!(out.iter().all(|v| v.is_finite()), "{name}: outputs not finite");
            assert!(out.iter().filter(|v| **v != 0.0).count() > total / 2, "{name}: outputs not written");
            for (a1, c1) in &outs[1..] {
                if let Some(i) = a0.iter().zip(a1).position(|(x, y)| x.to_bits() != y.to_bits()) {
                    panic!("{name}: compact table vs per-segment starts differ at arena {i}");
                }
                assert!(c0.iter().zip(c1).all(|(x, y)| x.to_bits() == y.to_bits()), "{name}: conv history differs");
            }
            // Q8_0's 1-row kernel sums in another order than the 4-row one: compare it only to
            // itself (valid vs invalid table above).
            if name != "k_mv_q8_dp4a_preq_1r" {
                match first_of_type.get(&wtype) {
                    None => {
                        first_of_type.insert(wtype, (name, outs.swap_remove(0)));
                    }
                    Some((first, (ra, rc))) => {
                        if let Some(i) = ra.iter().zip(a0).position(|(x, y)| x.to_bits() != y.to_bits()) {
                            panic!("{name}: differs from {first} at arena {i}: {} vs {}", a0[i], ra[i]);
                        }
                        assert!(rc.iter().zip(c0).all(|(x, y)| x.to_bits() == y.to_bits()), "{name}: conv history differs from {first}");
                    }
                }
            }
            eprintln!("{name}: {total} rows in {} segments identical", rows.len());
        }
        Ok(())
    }

    /// Lever 8 item 5: the CUDA B1 mixes' pre-quantized outputs (`q8_out`) equal what
    /// `k_quant_x_q8_b1` makes from their float outputs, and asking for them changes nothing else.
    #[test]
    #[ignore = "requires a CUDA device"]
    #[cfg(feature = "cuda")]
    fn mix_q8_out_matches_quant_x() -> Result<()> {
        use crate::driver::{self, LaunchConfig, PushKernelArg};
        use crate::model::abi::{ArgPack, MixJob, MvArgs};
        use crate::model::E;
        let ctx = driver::new_context(driver::device_ordinal()?)?;
        driver::validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let matvec = driver::load_module(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/matvec.module")))?;
        let quant = matvec.load_function("k_quant_x_q8_b1")?;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rand = |scale: f32| ((next() % 20001) as f32 - 10000.0) / scale;
        // Arena: 4 states, 3 outputs, 3 mix slots, 3 reference slots. PB: 3 queries, 3 norm weights.
        let words = (E / 32 * 10) as u32;
        let out0 = 4 * E as u32;
        let slot0 = 7 * E as u32;
        assert!(slot0.is_multiple_of(64));
        let ref0 = slot0 + 3 * words;
        let mut arena = vec![0.0f32; (ref0 + 3 * words) as usize + 64];
        for v in &mut arena[..4 * E] {
            *v = rand(4096.0);
        }
        for v in &mut arena[slot0 as usize..] {
            *v = f32::from_bits(0x7fc0_1234);
        }
        let pbf: Vec<f32> = (0..6 * E).map(|i| if i < 3 * E { rand(8192.0) } else { 1.0 + rand(40000.0) }).collect();
        let pb = stream.clone_htod(&pbf.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>())?;
        let null = 0u64;
        let mut job = MixJob {
            n_s: 4,
            n_q: 3,
            s_off: [0, E as u32, 2 * E as u32, 3 * E as u32, 0, 0],
            q_off: 0,
            out_off: [out0, out0 + E as u32, out0 + 2 * E as u32, 0],
            norm_off: [(12 * E) as i32, (16 * E) as i32, (20 * E) as i32, -1],
            eps: 1e-6,
            ncopy: [[-1; 3]; 4],
            hcopy: [[-1; 3]; 4],
            hout: [-1; 4],
            hstride: (2 * E) as u32,
            ..Default::default()
        };
        let mut mv = MvArgs { nseg: 3, ..Default::default() };
        for q in 0..3 {
            mv.seg[q] = Seg {
                k: E as u32,
                nrows: 1,
                in_off: job.out_off[q],
                in2_off: (ref0 + q as u32 * words) as i32,
                ..Default::default()
            };
        }
        mv.set_seg_starts();
        for (module, name) in [("state", "k_mix"), ("mix_b1", "k_mix_b1_attn")] {
            let bytes: &[u8] = match module {
                "state" => include_bytes!(concat!(env!("OUT_DIR"), "/state.module")),
                _ => include_bytes!(concat!(env!("OUT_DIR"), "/mix_b1.module")),
            };
            let fun = driver::load_module(&ctx, bytes)?.load_function(name)?;
            let mut runs = Vec::new();
            for fused in [false, true] {
                job.q8_out = if fused { slot0 | 0b111 } else { 0 };
                let mut a = stream.clone_htod(&arena)?;
                let args = ArgPack::new(&[job]);
                let mut builder = stream.launch_builder(&fun);
                builder.arg(&pb).arg(&pb).arg(&mut a).arg(&null).arg(&null).arg(&null).arg(&args);
                unsafe {
                    builder.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (576, 1, 1), shared_mem_bytes: 0 })?
                };
                let qargs = ArgPack::new(&[mv]);
                let mut builder = stream.launch_builder(&quant);
                builder.arg(&pb).arg(&pb).arg(&mut a).arg(&null).arg(&null).arg(&null).arg(&qargs);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: ((E / 32).div_ceil(16) as u32, 3, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?
                };
                runs.push(stream.clone_dtoh(&a)?);
            }
            stream.synchronize()?;
            let (plain, fused) = (&runs[0], &runs[1]);
            let outs = out0 as usize..out0 as usize + 3 * E;
            assert!(plain[outs.clone()].iter().all(|v| v.is_finite() && *v != 0.0), "{name}: outputs not written");
            for (i, (x, y)) in plain.iter().zip(fused).enumerate() {
                let in_slots = (slot0 as usize..ref0 as usize).contains(&i);
                if !in_slots {
                    assert_eq!(x.to_bits(), y.to_bits(), "{name}: q8_out changed arena {i}");
                } else {
                    assert_eq!(x.to_bits(), 0x7fc0_1234, "{name}: wrote slot {i} without q8_out");
                }
            }
            for q in 0..3 {
                let mine = &fused[(slot0 + q * words) as usize..(slot0 + (q + 1) * words) as usize];
                let reference = &fused[(ref0 + q * words) as usize..(ref0 + (q + 1) * words) as usize];
                if let Some(i) = mine.iter().zip(reference).position(|(x, y)| x.to_bits() != y.to_bits()) {
                    panic!("{name}: output {q} pre-quantized word {i} differs from k_quant_x_q8_b1");
                }
            }
            eprintln!("{name}: 3 pre-quantized outputs identical to k_quant_x_q8_b1");
        }
        Ok(())
    }
}
