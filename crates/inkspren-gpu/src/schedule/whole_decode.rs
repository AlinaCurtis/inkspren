use super::{full_tau, split_work, Arena, ArgmaxArgs, Argument, AttnArgs, Blocks, CombineArgs, E,
    GraphBuilder, KernelId, MoeArgs, Result, Step, Visit, EXT, LOOP_END, LOOP_START,
    NH, NKV, N_PASS, SPLIT_TARGET};
use std::ops::Range;

#[repr(C)]
#[derive(Clone, Copy)]
struct LiveAttention {
    attn: AttnArgs,
    meta: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LiveCombine {
    combine: CombineArgs,
    ring: u32,
    meta: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LiveArgmax {
    argmax: ArgmaxArgs,
    meta: [u32; 2],
}

// Repr(C), only initialized 32-bit POD fields.
unsafe impl Argument for LiveAttention {}
unsafe impl Argument for LiveCombine {}
unsafe impl Argument for LiveArgmax {}
const _: () = assert!(size_of::<LiveAttention>() == 144);
const _: () = assert!(size_of::<LiveCombine>() == 28);
const _: () = assert!(size_of::<LiveArgmax>() == 40);

#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
#[repr(C)]
#[derive(Clone, Copy)]
struct DraftTapArgs {
    src: u32,
    stride: u32,
    rows: u32,
    tap: u32,
    dst: [u32; 2],
}
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
unsafe impl Argument for DraftTapArgs {}
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
const _: () = assert!(size_of::<DraftTapArgs>() == 24);

pub(super) fn step_meta(pos: usize, tau: f32) -> [u32; 8] {
    let split = |keys| {
        let (span, count) = split_work(keys);
        [keys as u32, span as u32, count as u32]
    };
    let [keys, span, count] = split(pos + 1);
    let [swa_keys, swa_span, swa_count] = split((pos + 1).min(EXT));
    [pos as u32, tau.to_bits(), keys, span, count, swa_keys, swa_span, swa_count]
}

impl Step<'_> {
    pub(super) fn can_capture_whole(&self) -> bool {
        self.prefill.is_fast()
            && self.pager.is_none()
            && self.device.can_capture_whole_decode()
    }

    pub(super) fn decode_whole(&mut self, pos: usize, token: u32, argmax: bool) -> Result<()> {
        self.whole_meta = Some(self.device.upload_whole_decode(
            self.model,
            token,
            step_meta(pos, full_tau(self.model, pos)),
        )?);
        if let Some(cut) = self.device.first_cold_coda_layer().filter(|_| self.draft_rows == 0) {
            if self.device.whole_decode.graphs[0].is_none()
                || self.device.whole_decode.prefix_tail.is_none()
            {
                let stream = self.device.stream.clone();
                let started = std::time::Instant::now();
                let mut tail = None;
                let captured = GraphBuilder::capture(&stream, || {
                    tail = Some(self.decode_prefix_until(0, cut)?);
                    Ok(())
                })
                .and_then(|builder| {
                    let nodes = builder.node_count();
                    builder
                        .finish((0, MoeArgs::default()), 0)
                        .map(|graph| (nodes, graph))
                });
                match captured {
                    Ok((nodes, graph)) => {
                        self.device.whole_decode.graphs[0] = Some(graph);
                        self.device.whole_decode.prefix_tail = tail;
                        self.device.whole_decode.builds += 1;
                        if std::env::var_os("INKSPREN_TRACE_GRAPHS").is_some() {
                            eprintln!(
                                "\n[inkspren] whole B1 prefix graph (cut=L{cut}): nodes={nodes} build_ms={:.3}",
                                started.elapsed().as_secs_f64() * 1000.
                            );
                        }
                    }
                    Err(error) => {
                        self.device.drain_whole_decode()?;
                        self.whole_meta = None;
                        eprintln!("[inkspren] whole B1 prefix capture failed, disabled: {error}");
                        return self.decode_body(pos, true, argmax);
                    }
                }
            }
            self.device.whole_decode.graphs[0].as_ref().unwrap().launch()?;
            self.device.whole_decode.replays += 1;
            self.whole_meta = None;
            let (cur, blocks, va_next) = self.device.whole_decode.prefix_tail.clone().unwrap();
            self.visit = LOOP_START + N_PASS * (LOOP_END - LOOP_START) + (cut - LOOP_END);
            return self.decode_coda_tail(pos, cut, cur, blocks, va_next, true, argmax);
        }
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        let taps = self.draft_rows != 0;
        #[cfg(not(any(feature = "rocm", feature = "cuda")))]
        let taps = false;
        let index = usize::from(argmax) + usize::from(taps) * 2;
        if self.device.whole_decode.graphs[index].is_none() {
            let stream = self.device.stream.clone();
            let started = std::time::Instant::now();
            // Only a pre-launch capture/instantiate failure degrades: drain and
            // disable, then run this step eagerly. A launch failure of an
            // already-built graph is a real error and propagates.
            let captured = GraphBuilder::capture(&stream, || self.decode_body(0, true, argmax))
                .and_then(|builder| {
                    let nodes = builder.node_count();
                    builder
                        .finish((0, MoeArgs::default()), 0)
                        .map(|graph| (nodes, graph))
                });
            match captured {
                Ok((nodes, graph)) => {
                    self.device.whole_decode.graphs[index] = Some(graph);
                    self.device.whole_decode.builds += 1;
                    if std::env::var_os("INKSPREN_TRACE_GRAPHS").is_some() {
                        eprintln!(
                            "\n[inkspren] whole B1 HIP graph: argmax={argmax} taps={taps} nodes={nodes} build_ms={:.3}",
                            started.elapsed().as_secs_f64() * 1000.
                        );
                    }
                }
                Err(error) => {
                    self.device.drain_whole_decode()?;
                    eprintln!("[inkspren] whole B1 capture failed, disabled: {error}");
                    return self.decode_body(0, true, argmax);
                }
            }
        }
        self.device.whole_decode.graphs[index].as_ref().unwrap().launch()?;
        self.device.whole_decode.replays += 1;
        Ok(())
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(crate) fn enable_draft_taps(&mut self, rows: usize) {
        self.draft_rows = rows;
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(super) fn draft_enter(&mut self, visit: Visit, cur: usize) -> Result<()> {
        if self.draft_rows != 0 {
            let tap = match visit.slot {
                5 => 0,
                29 => 1,
                47 => 2,
                _ => return Ok(()),
            };
            self.draft_tap(tap, Arena::vec(cur))?;
        }
        Ok(())
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(super) fn draft_head(&mut self, cur: usize, blocks: &mut Blocks) -> Result<()> {
        if self.draft_rows != 0 {
            blocks.push(cur);
            self.mix_head(0..self.draft_rows, blocks)?;
            blocks.pop();
            self.draft_tap(3, self.ar.fout)?;
        }
        Ok(())
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(super) fn draft_tap(&mut self, tap: u32, src: u32) -> Result<()> {
        let rows = self.draft_rows;
        self.draft_tap_at(tap, src, rows, 0)
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(super) fn draft_tap_at(
        &mut self,
        tap: u32,
        src: u32,
        rows: usize,
        tap_row_offset: usize,
    ) -> Result<()> {
        let (arenas, stride) = self.act_rows(rows);
        let args = DraftTapArgs {
            src,
            stride,
            rows: rows as u32,
            tap,
            dst: self.device.draft_taps_address_at(tap_row_offset, rows),
        };
        self.go_in(KernelId::DraftTap, &args, (E / 256, rows, 1), 256, arenas, 0)
    }

    pub(super) fn whole_attention(&mut self, visit: Visit, meta: [u32; 2]) -> Result<()> {
        let (mut attn, swa) = self.visit_args(visit);
        let ring = u32::from(swa);
        attn.ring = ring;
        attn.pad = 1;
        self.go(KernelId::WholeAttn, &LiveAttention { attn, meta }, (SPLIT_TARGET, NKV, 1), 128)?;
        let combine = CombineArgs {
            part_off: self.ar.part,
            nsplit: 0,
            gate_off: self.ar.gate,
            out_off: self.ar.attn_g,
        };
        self.go(KernelId::WholeAttnCombine, &LiveCombine { combine, ring, meta }, (NH, 1, 1), 128)
    }

    pub(super) fn whole_argmax(&mut self, argmax: ArgmaxArgs, meta: [u32; 2], act: Range<usize>) -> Result<()> {
        self.go_in(KernelId::WholeArgmax2, &LiveArgmax { argmax, meta }, (1, 1, 1), 32, act, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_tracks_split_count_across_context_and_swa_wrap() {
        for occupied in [1, 31, 32, 33, 255, 256, 257, EXT - 1, EXT, EXT + 1, 12_293, 65_535] {
            let meta = step_meta(occupied - 1, 1.125);
            assert_eq!(meta[0] as usize, occupied - 1);
            assert_eq!(meta[1], 1.125f32.to_bits());
            for (first, expected_keys) in [(2, occupied), (5, occupied.min(EXT))] {
                let [keys, span, count]: [u32; 3] = meta[first..first+3].try_into().unwrap();
                assert_eq!(keys as usize, expected_keys);
                assert_eq!(span % 32, 0);
                assert!(count > 0 && count as usize <= SPLIT_TARGET);
                assert!((count - 1) * span < keys && count * span >= keys);
            }
        }
    }
}
