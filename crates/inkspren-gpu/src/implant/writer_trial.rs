//! Trial sidecar for `PatchSpec::SparseMoeWriter` under single-stream speculation.
//!
//! The sidecar owns the staging and snapshot buffers for writer activity inside a
//! verify trial. Live diagnostic accumulators (`WriterDiag`) are never touched by a
//! trial: staged amplitudes are keyed `(slot, writer, row)` and folded per row into
//! snapshot planes by `k_implant_writer_fold_trial`, and
//! `k_implant_writer_publish_trial` publishes row `keep - 1` onto the live pair only
//! when rows are accepted. Staging is slot-keyed, so the sidecar holds no per-trial
//! host or device counters and replays identically inside a captured graph.

use super::{GpuPatchStack, GpuSparseWriter};
use crate::driver::{Buffer, LaunchConfig, PushKernelArg, Stream};
use inkspren_core::traversal::{execution_slots, physical_layer};
use crate::Result;
use std::sync::Arc;

/// Verify-trial staging width; must equal `verify_graph::WIDTH` where the trial
/// runs.
pub(super) const STAGE_WIDTH: usize = 8;
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
const _: () = assert!(STAGE_WIDTH == crate::schedule::verify_graph::WIDTH);

/// Trial receipt cutoff slot; must equal `verify_graph::DETECTOR` where the trial
/// runs.
const TRIAL_DETECTOR: usize = 8 + STAGE_WIDTH;
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
const _: () = assert!(TRIAL_DETECTOR == crate::schedule::verify_graph::DETECTOR);

/// Snapshot row layout: `[eval, trigger]` per layer table, then amp bits per layer
/// table.
pub(super) const WRITER_PLANES: usize = 4 + 2;

pub(super) struct WriterTrial {
    ops: Buffer<u32>,
    pub(super) staged: Buffer<f32>,
    snapshots: Buffer<u32>,
}

impl WriterTrial {
    #[cfg_attr(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")), allow(dead_code))]
    pub(super) fn bind(stream: &Arc<Stream>, writers: &[GpuSparseWriter]) -> Result<Option<Self>> {
        if writers.is_empty() {
            return Ok(None);
        }
        let mut ops = Vec::new();
        let mut stage_words = 0;
        for slot in execution_slots() {
            let layer_idx = match physical_layer(slot) {
                16 => 0,
                17 => 1,
                _ => continue,
            };
            for (writer, _) in writers.iter().enumerate().filter(|(_, w)| w.visits.matches(slot, true)) {
                let base = (slot * writers.len() + writer) * STAGE_WIDTH;
                ops.push([u32::try_from(base)?, layer_idx]);
                stage_words = stage_words.max(base + STAGE_WIDTH);
            }
        }
        if ops.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            ops: stream.clone_htod(ops.as_flattened())?,
            staged: stream.alloc_zeros(stage_words)?,
            snapshots: stream.alloc_zeros(STAGE_WIDTH * WRITER_PLANES)?,
        }))
    }
}

impl GpuPatchStack {
    /// Folds staged trial amplitudes into per-row snapshot planes. Called after the
    /// signal fold wrote the trial cutoff into `receipt`; no-op without a bound
    /// sidecar.
    #[cfg_attr(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")), allow(dead_code))]
    pub(crate) fn writer_trial_fold(
        &mut self,
        stream: &Arc<Stream>,
        receipt: &Buffer<u32>,
        width: u32,
        read_cutoff: bool,
    ) -> Result<()> {
        let Some(tx) = self.writer_tx.as_mut() else {
            return Ok(());
        };
        let Some(k) = self.kernels.as_ref() else {
            return Ok(());
        };
        let diag = self
            .writer_diag
            .as_mut()
            .expect("writers installed without diagnostics");
        let cutoff = receipt.slice(TRIAL_DETECTOR..TRIAL_DETECTOR + 1);
        let nops = u32::try_from(tx.ops.len() / 2)?;
        let use_cutoff = u32::from(read_cutoff);
        unsafe {
            stream
                .launch_builder(&k.writer_fold_fn)
                .arg(&tx.ops)
                .arg(&tx.staged)
                .arg(&diag.counts)
                .arg(&diag.amps)
                .arg(&mut tx.snapshots)
                .arg(&cutoff)
                .arg(&nops)
                .arg(&use_cutoff)
                .arg(&width)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Publishes the accepted row's writer diagnostics onto the live pair; keep 0
    /// and an unbound sidecar write nothing.
    #[cfg_attr(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")), allow(dead_code))]
    pub(crate) fn writer_trial_publish(&mut self, stream: &Arc<Stream>, keep: usize) -> Result<()> {
        let Some(tx) = self.writer_tx.as_ref() else {
            return Ok(());
        };
        let Some(k) = self.kernels.as_ref() else {
            return Ok(());
        };
        let diag = self
            .writer_diag
            .as_mut()
            .expect("writers installed without diagnostics");
        let keep = keep as u32;
        unsafe {
            stream
                .launch_builder(&k.writer_publish_fn)
                .arg(&tx.snapshots)
                .arg(&mut diag.counts)
                .arg(&mut diag.amps)
                .arg(&keep)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (8, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Host mirror of `k_implant_writer_fold_trial` + `k_implant_writer_publish_trial`:
    /// per-row prefix planes from the live pair, cut rows excluded, publish reads row
    /// `keep - 1`. Order of accumulation matches sequential decode: row r's layer-16
    /// visit precedes row r's layer-17 visit.
    fn host_fold(
        ops: &[(usize, usize, u32)],
        staged: &[f32],
        live_counts: [u32; 4],
        live_amps: [f32; 2],
        nwriters: usize,
        cutoff: u32,
        width: usize,
    ) -> Vec<[u32; WRITER_PLANES]> {
        let mut counts = live_counts;
        let mut amps = live_amps;
        let mut rows = Vec::with_capacity(width);
        for r in 0..width {
            if r < cutoff as usize {
                for &(slot, layer_idx, mask) in ops {
                    for w in 0..nwriters {
                        if mask & (1 << w) == 0 {
                            continue;
                        }
                        let a = staged[(slot * nwriters + w) * STAGE_WIDTH + r];
                        counts[layer_idx * 2] += 1;
                        if a != 0.0 {
                            counts[layer_idx * 2 + 1] += 1;
                            amps[layer_idx] += a.abs();
                        }
                    }
                }
            }
            let mut row = [0u32; WRITER_PLANES];
            row[..4].copy_from_slice(&counts);
            for (i, amp) in amps.iter().enumerate() {
                row[4 + i] = amp.to_bits();
            }
            rows.push(row);
        }
        rows
    }

    fn publish(rows: &[[u32; WRITER_PLANES]], keep: usize) -> Option<[u32; WRITER_PLANES]> {
        if keep == 0 {
            return None;
        }
        Some(rows[keep - 1])
    }

    #[test]
    fn trial_fold_excludes_cut_rows_and_preserves_accumulation_order() {
        // Two writers: writer 0 matches layer-16 and layer-17 slots, writer 1 only
        // layer 17. Sequential decode order: per row, layer 16 first.
        let ops = [(16usize, 0usize, 0b01), (40, 1, 0b11)];
        let nwriters = 2;
        let mut staged = vec![0.0f32; 41 * nwriters * STAGE_WIDTH];
        let put = |staged: &mut [f32], slot: usize, w: usize, row: usize, a: f32| {
            staged[(slot * nwriters + w) * STAGE_WIDTH + row] = a;
        };
        // Committed rows 0..2 carry real amplitudes; row 3 sits past the cut and is
        // poisoned.
        put(&mut staged, 16, 0, 0, 0.5);
        put(&mut staged, 16, 0, 1, -1.25);
        put(&mut staged, 16, 0, 2, 4.0);
        put(&mut staged, 40, 0, 0, 2.0);
        put(&mut staged, 40, 1, 0, 8.0);
        put(&mut staged, 40, 0, 1, 0.0);
        put(&mut staged, 40, 1, 1, 1.0);
        put(&mut staged, 40, 0, 2, -3.0);
        put(&mut staged, 40, 1, 2, 0.5);
        for slot in [16, 40] {
            for w in 0..nwriters {
                put(&mut staged, slot, w, 3, f32::NAN);
            }
        }
        let live_counts = [10, 7, 20, 14];
        let live_amps = [1.5, 2.5];
        let rows = host_fold(&ops, &staged, live_counts, live_amps, nwriters, 3, STAGE_WIDTH);

        // Row 0: layer 16 (+1 eval, +1 trig, amps[0] = 1.5 + 0.5), then layer 17
        // (writers 0 and 1: +2 eval, +2 trig, amps[1] = 2.5 + 2 + 8).
        assert_eq!(rows[0], [11, 8, 22, 16, (1.5f32 + 0.5).to_bits(), (2.5f32 + 2.0 + 8.0).to_bits()]);
        // Row 1: layer-17 writer 0 amp is 0 (eval only, no trig); layer 16 adds |-1.25|.
        assert_eq!(rows[1], [12, 9, 24, 17, (2.0f32 + 1.25).to_bits(), (12.5f32 + 1.0).to_bits()]);
        // Row 2: zeros and negatives still evaluate; only nonzero adds amps.
        assert_eq!(rows[2], [13, 10, 26, 19, (3.25f32 + 4.0).to_bits(), (13.5f32 + 3.0 + 0.5).to_bits()]);
        // Row 3 sits past the cut: identical to row 2 despite poisoned staging.
        assert_eq!(rows[3], rows[2]);

        // Keep keeps the accepted row verbatim; keep 0 publishes nothing.
        assert_eq!(publish(&rows, 3), Some(rows[2]));
        assert_eq!(publish(&rows, 0), None);
    }

    /// Kernel-level cut fixture: the trial amp twin must be bit-identical to the
    /// live amp on the same synthetic rows, and fold+publish with a fixed cut must
    /// land exactly the committed prefix (rows past the cutoff are poisoned) on the
    /// live diagnostic pair.
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    #[test]
    #[ignore = "requires GPU device"]
    fn trial_sidecar_matches_live_amp_and_publishes_only_the_kept_prefix() -> Result<()> {
        use crate::driver::{device_ordinal, new_context, validate_device};
        use crate::model::{FF, N_PHYS as NL, NH};
        use crate::schedule::verify_graph::DETECTOR;
        use inkspren_core::implant::tables::{CHANNELS, COEFFS, EXPERTS, WSP_WIDTH};
        use inkspren_core::implant::{ModelFingerprint, PatchPlan};

        let ordinal = device_ordinal()?;
        let ctx = new_context(ordinal)?;
        let _ = validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let mut stack = GpuPatchStack::new(&stream, PatchPlan::default())?;
        let fp = ModelFingerprint {
            arch: "inkling2_loop".to_string(),
            n_phys: NL,
            n_slot: 48,
            embed_dim: WSP_WIDTH,
            n_head: NH,
            n_kv_head: 8,
            head_dim: 128,
            n_experts: 128,
            top_k: 8,
            ff_dim: FF,
            output_weight_ty: Some(inkspren_core::gguf::T_Q5_K),
            expert_weight_ty: None,
        };
        let mut plan = PatchPlan::resolve_for_cli("check", &["static:6.0".to_string()], false, &fp)
            .map_err(|detail| crate::ImplantGpuError::PatchPlan {
                detail: detail.into(),
            })?;
        let inkspren_core::implant::PatchSpec::SparseMoeWriter { visits, .. } = &mut plan.active[0].patches[0] else {
            unreachable!("static preset must install a writer");
        };
        *visits = inkspren_core::implant::VisitFilter::DecodeSlot(16);
        stack.set_plan(&stream, None, plan)?;
        let width = STAGE_WIDTH;
        let first = 0u32;
        let post_rows = width as u32;
        let stride_words = 4096usize;
        let stride = -(stride_words as i32);
        let oldest = ((width - 1) * stride_words) as u32;
        let routes_off = oldest + 64;
        let y_off = oldest + 512;

        let mut host_arena = vec![0.0f32; width * stride_words];
        let mut host_act = vec![0.0f32; width * 8 * 1152];
        let e0 = EXPERTS[0][0];
        let c0 = CHANNELS[0][0] as usize;
        for t in 0..width {
            let row_base = (width - 1 - t) * stride_words;
            for k in 0..8 {
                let exp_id = if k == 0 { e0 } else { (t * 8 + k + 1) as u32 };
                host_arena[row_base as usize + 64 + k] = exp_id as f32;
                host_arena[row_base as usize + 64 + 8 + k] = 0.25;
            }
            for c in 0..WSP_WIDTH {
                host_arena[row_base as usize + 512 + c] = ((t * 13 + c) as f32) * 0.001 - 0.5;
            }
            // Real excitation on rows 0..2; the row past the cut stays poisoned
            // with non-finite act so any fold leakage would show.
            if t < 3 {
                host_act[t * 8 * 1152 + c0] = (1.0 + t as f32) / COEFFS[0][0];
            } else {
                host_act[t * 8 * 1152 + c0] = f32::NAN;
            }
        }

        // Live path first: real diagnostic pair, amp twin output in amp_buf.
        let mut d_arena_live = stream.clone_htod(&host_arena)?;
        let d_act = stream.clone_htod(&host_act)?;
        unsafe {
            stack.run_moe_writers(
                &stream, &mut d_arena_live, &d_act, 16, 16, true, false, first, post_rows,
                routes_off, y_off, stride,
            )?;
        }
        let arena_live = stream.clone_dtoh(&d_arena_live)?;
        let live_diag = (
            stream.clone_dtoh(&stack.writer_diag.as_ref().unwrap().counts)?,
            stream.clone_dtoh(&stack.writer_diag.as_ref().unwrap().amps)?,
        );
        let live_amp = stream.clone_dtoh(&stack.kernels.as_ref().unwrap().amp_buf)?;

        // Trial path onto identical inputs: stats-free staging, arena write only.
        stack.reset_session(&stream)?;
        stream.memcpy_htod(
            &[f32::NAN; STAGE_WIDTH],
            &mut stack.kernels.as_mut().unwrap().amp_buf.slice_mut(..STAGE_WIDTH),
        )?;
        let mut d_arena_trial = stream.clone_htod(&host_arena)?;
        unsafe {
            stack.run_moe_writers(
                &stream, &mut d_arena_trial, &d_act, 16, 16, false, true, first, post_rows,
                routes_off, y_off, stride,
            )?;
        }
        let arena_trial = stream.clone_dtoh(&d_arena_trial)?;
        assert_eq!(
            arena_trial, arena_live,
            "trial sub write must match the live sub write bitwise"
        );
        let staged = {
            let tx = stack.writer_tx.as_ref().unwrap();
            stream.clone_dtoh(&tx.staged)?
        };
        // Writer 0 stages at every matched slot; slot 16's rows equal the live amp.
        let slot16 = 16 * 1 * STAGE_WIDTH;
        assert_eq!(&staged[slot16..slot16 + STAGE_WIDTH], &live_amp[..STAGE_WIDTH]);

        // Fixed cut: commit rows 0..3, publish keep = 3.
        let mut receipt = stream.alloc_zeros(DETECTOR + 1)?;
        stream.memcpy_htod(&[3u32], &mut receipt.slice_mut(DETECTOR..DETECTOR + 1))?;
        stack.writer_trial_fold(&stream, &receipt, width as u32, true)?;
        let snapshots = {
            let tx = stack.writer_tx.as_ref().unwrap();
            stream.clone_dtoh(&tx.snapshots)?
        };
        stack.writer_trial_publish(&stream, 3)?;
        let pub_counts = stream.clone_dtoh(&stack.writer_diag.as_ref().unwrap().counts)?;
        let pub_amps = stream.clone_dtoh(&stack.writer_diag.as_ref().unwrap().amps)?;

        let rows = host_fold(
            &[(16, 0, 1)],
            &staged,
            [0; 4],
            [0.0; 2],
            1,
            3,
            width,
        );
        let want = rows[2];
        assert_eq!(pub_counts[..4], want[..4]);
        for (got, expected) in pub_amps.iter().zip(&want[4..]) {
            assert_eq!(got.to_bits(), *expected);
        }
        // The committed prefix equals the live diagnostics of exactly those rows:
        // every committed visit evaluated once per slot and triggered per nonzero amp.
        assert_eq!(pub_counts[0], 3, "one visit for each committed row");
        assert_eq!(live_diag.0[0], width as u32, "one live launch evaluates once per row");
        assert_eq!(&snapshots[3 * WRITER_PLANES..4 * WRITER_PLANES], &want);
        stack.reset_session(&stream)?;
        stream.memcpy_htod(&[0u32], &mut receipt.slice_mut(DETECTOR..=DETECTOR))?;
        stack.writer_trial_fold(&stream, &receipt, width as u32, false)?;
        stack.writer_trial_publish(&stream, width)?;
        let all = stream.clone_dtoh(&stack.writer_diag.as_ref().unwrap().counts)?;
        assert_eq!(all[0], width as u32, "writer-only trial must ignore unused cutoff words");
        stream.synchronize()?;
        Ok(())
    }
}
