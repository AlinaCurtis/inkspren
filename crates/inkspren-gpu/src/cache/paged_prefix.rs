use crate::cache::{
    backing::PageBacking,
    pager::{TILE_ROWS, V8_WORDS},
    Encoding,
};
use crate::device::{PrefixShape, PrefixState};
use crate::model::N_SLOT;
use crate::{Engine, Result};
use std::{io, ops::Range};

pub(crate) struct CheckpointShape {
    pub(crate) dense: PrefixShape,
    packed_pages: [u32; N_SLOT],
    has_wht: bool,
}

/// Host-only checkpoint. Tail offsets follow the sequence encoding. Sealed
/// V8 tiles retain their original bytes at the front of the FP16 tile envelope.
pub(crate) struct Checkpoint {
    dense: PrefixState,
    pages: Box<[u16]>,
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    wht: Option<crate::cache::pager::wht::WhtSnapshot>,
}

impl Checkpoint {
    pub(crate) fn bytes(&self) -> usize {
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        let wht_bytes = self.wht.as_ref().map_or(0, |w| w.bytes());
        #[cfg(not(any(feature = "rocm", feature = "cuda")))]
        let wht_bytes = 0;
        self.dense.bytes() + size_of_val(&*self.pages) + wht_bytes
    }

    /// Bytes [`Self::write_parked`] writes: [`Self::bytes`], plus a small header for a
    /// sparse KV4 (WHT) checkpoint.
    pub(crate) fn disk_bytes(&self) -> usize {
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if let Some(wht) = &self.wht {
            return self.dense.bytes() + size_of_val(&*self.pages) + wht.disk_bytes();
        }
        self.bytes()
    }

    /// The dense state, any packed tiles, then a WHT checkpoint's header and pages
    /// (`WhtSnapshot::write_disk`, lever 26).
    pub(crate) fn write_parked(&self, out: &mut PageBacking) -> io::Result<()> {
        self.dense.write_parked(out)?;
        out.append(&self.pages)?;
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if let Some(wht) = &self.wht {
            wht.write_disk(out)?;
        }
        Ok(())
    }
}

impl CheckpointShape {
    /// `(pos, dense_rows, packed_pages, has_wht)`, as the checkpoint store saves them.
    pub(crate) fn parts(&self) -> (usize, usize, [u32; N_SLOT], bool) {
        (self.dense.pos, self.dense.dense_rows, self.packed_pages, self.has_wht)
    }
}

pub(crate) enum Restore<'a> {
    Ram(&'a Checkpoint),
    Disk(&'a PageBacking),
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Restored {
    Ready,
    NoRoom,
    Incompatible,
    Unreadable,
    Cancelled,
}

fn tail_range(visit: usize, rows: usize, encoding: Encoding) -> Range<usize> {
    let words = rows * encoding.row_words();
    visit * words..(visit + 1) * words
}

impl Engine {
    pub(crate) fn can_capture_checkpoint(&self) -> bool {
        if self.device.implants.prefill_mutates_signal_state() {
            return false;
        }
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        {
            true
        }
        #[cfg(not(any(feature = "rocm", feature = "cuda")))]
        {
            self.pager.as_ref().is_none_or(|pager| pager.wht.is_none())
        }
    }

    pub(crate) fn checkpoint_size(&self, pos: usize) -> usize {
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if let Some(pool) = self.pager.as_ref().and_then(|p| p.wht.as_ref()) {
            let dense_rows = self.snapshot_dense_rows(pos).unwrap_or(0);
            let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
            return self.device.prefix_state_bytes_at(&self.cache, shape) + pool.snapshot_bytes();
        }
        // Every full visit saves the same logical rows regardless of placement.
        self.device.prefix_state_bytes(&self.cache, pos)
    }

    pub(crate) fn capture_checkpoint(
        &self,
        pos: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Option<(CheckpointShape, Checkpoint)>> {
        if !self.can_capture_checkpoint() {
            return Ok(None);
        }
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if let Some(pool) = self.pager.as_ref().and_then(|p| p.wht.as_ref()) {
            let Some(dense_rows) = self.snapshot_dense_rows(pos) else {
                return Ok(None);
            };
            let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
            let wht = pool.capture_snapshot(&self.device)?;
            if cancelled() {
                return Ok(None);
            }
            let dense = self.device.capture_prefix_at(&self.cache, shape)?;
            if cancelled() {
                return Ok(None);
            }
            return Ok(Some((
                CheckpointShape {
                    dense: shape,
                    packed_pages: [0; N_SLOT],
                    has_wht: true,
                },
                Checkpoint {
                    dense,
                    pages: Box::new([]),
                    wht: Some(wht),
                },
            )));
        }
        let mut shape = self.device.prefix_shape(&self.cache, pos);
        if let Some(pager) = &self.pager {
            shape.dense_rows = pager.resident_rows;
        }
        let rows = shape.pos - shape.dense_rows;
        let encoding = self.cache.encoding();
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s));
        let mut pages =
            vec![0; tail_range(visits.clone().count(), rows, encoding).start].into_boxed_slice();
        let mut packed_pages = [0; N_SLOT];
        if let Some(pager) = &self.pager {
            for (visit, slot) in visits.enumerate() {
                packed_pages[slot] = pager.packed_pages(slot) as u32;
                pager.check_start(slot, pos)?;
                if !pager.export_rows(
                    &self.device,
                    slot,
                    &mut pages[tail_range(visit, rows, encoding)],
                    cancelled,
                )? {
                    return Ok(None);
                }
            }
        }
        if cancelled() {
            return Ok(None);
        }
        let dense = self.device.capture_prefix_at(&self.cache, shape)?;
        if cancelled() {
            return Ok(None);
        }
        Ok(Some((
            CheckpointShape {
                dense: shape,
                packed_pages,
                has_wht: false,
            },
            Checkpoint {
                dense,
                pages,
                #[cfg(any(feature = "rocm", feature = "cuda"))]
                wht: None,
            },
        )))
    }

    /// [`Self::checkpoint_size`] for capture planning (lever 26): a position the KV4 pool has
    /// not reached yet, or a `--kv4` run whose pool doesn't exist yet, gets the KV4 estimate
    /// instead of the current pool's size or the dense one (~3.7x too large).
    pub(crate) fn planned_checkpoint_size(&self, pos: usize) -> usize {
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        {
            let pool = self.pager.as_ref().and_then(|p| p.wht.as_ref());
            let at_pool = pool.is_some_and(|pool| {
                pool.visits.iter().all(|v| v.rows == 0 || v.rows == pos)
            });
            let sparse_from_zero = match pool {
                Some(pool) => pool.recent.is_none(),
                None => self.pager.is_none() && self.pager_policy.kv4.is_some(),
            };
            if !at_pool && sparse_from_zero && pos != 0 {
                return self.kv4_checkpoint_estimate(pos);
            }
        }
        self.checkpoint_size(pos)
    }

    /// The bytes of a sparse-from-zero KV4 checkpoint at `pos` (no recent ring): the
    /// sliding-window state, every full slot's pages and, with a selection, its summaries.
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    fn kv4_checkpoint_estimate(&self, pos: usize) -> usize {
        use crate::cache::pager::wht::{km_words, summary_words, Mode, PAGE_ROWS};
        let shape = self.device.prefix_shape_at(&self.cache, pos, 0);
        let full_slots = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
        let pages = pos.div_ceil(PAGE_ROWS) * Mode::Kv4.page_bytes();
        let summaries = if self.pager_policy.kv4 == Some(crate::Kv4Selection::Sparse) {
            (summary_words(pos) + km_words(pos)) * size_of::<u32>()
        } else {
            0
        };
        self.device.prefix_state_bytes_at(&self.cache, shape) + full_slots * (pages + summaries)
    }

    /// Restores a sparse KV4 checkpoint that [`Checkpoint::write_parked`] wrote, streaming
    /// its pages from the backing (lever 26). Mirrors the RAM path of
    /// [`Self::restore_checkpoint`]. A store file's CRC is checked by serve before this runs.
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    fn restore_wht_disk(
        &mut self,
        checkpoint: &CheckpointShape,
        file: &PageBacking,
        keep_free: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Restored> {
        use crate::cache::pager::wht::{kv4_format, kv4_top, DiskLayout, Mode, Pool, Selection, SnapSource};
        let shape = &checkpoint.dense;
        let dense_bytes = self.device.prefix_state_bytes_at(&self.cache, *shape) as u64;
        let Ok(Some(layout)) = DiskLayout::read(file, dense_bytes) else {
            return Ok(Restored::Unreadable);
        };
        if layout.end != file.len_bytes()
            || layout.visits.iter().any(|v| !self.cache.is_full(v.slot) || v.rows != shape.pos)
        {
            return Ok(Restored::Unreadable);
        }
        if layout.mode != Mode::Kv4 || layout.v2 != kv4_format() || layout.has_recent {
            return Ok(Restored::Incompatible);
        }
        if cancelled() {
            return Ok(Restored::Cancelled);
        }
        let pos = shape.pos;
        let encoding = self.cache.encoding();
        self.device.stream.synchronize()?;
        self.reserve_token_tape(pos)?;
        self.cache.reserve_swa(pos, &mut self.device)?;
        self.device.release_hot_pairs()?;
        self.device.load_paged(encoding, false)?;
        self.device.load_wht()?;
        let full_count = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
        let mut pager = crate::cache::pager::Pager::new(
            &self.device,
            0,
            self.position_limit(),
            self.prefill_width,
            encoding,
            |slot| self.cache.is_full(slot),
            self.pager_policy.page_device_cap,
        )?;
        let mut pool = Pool::new(
            layout.mode,
            self.position_limit(),
            full_count,
            self.pager_policy.page_device_cap,
        )?;
        if layout.has_selection {
            // Selection doesn't change the pages: use this server's `INK_KV4_TOP`.
            pool.selection = Some(Selection::new(
                &self.device,
                Some(kv4_top()),
                self.position_limit(),
                &[],
            )?);
        }
        let overhead = pager.allocated_workspace().0;
        if cancelled() {
            return Ok(Restored::Cancelled);
        }
        if !self.device.restore_parked_prefix(&self.cache, shape, file, cancelled)? {
            return Ok(if cancelled() { Restored::Cancelled } else { Restored::Unreadable });
        }
        pool.set_restore_keep_free(keep_free);
        let read = pool.restore_snapshot_from(&self.device, overhead, SnapSource::Disk(file, &layout))?;
        pool.set_restore_keep_free(0);
        if !read {
            return Ok(Restored::Unreadable);
        }
        pager.wht = Some(pool);
        self.pager = Some(pager);
        Ok(Restored::Ready)
    }

    /// The shape of a checkpoint read back from the store, in this server's geometry; the
    /// store already checked that the geometry (`store_compat`) is the one it was saved with.
    pub(crate) fn stored_shape(
        &self,
        pos: usize,
        dense_rows: usize,
        packed: &[u32],
        has_wht: bool,
    ) -> Option<CheckpointShape> {
        let packed_pages: [u32; N_SLOT] = packed.try_into().ok()?;
        (dense_rows <= pos).then(|| CheckpointShape {
            dense: self.device.prefix_shape_at(&self.cache, pos, dense_rows),
            packed_pages,
            has_wht,
        })
    }

    /// Everything that makes a saved checkpoint unusable by this server if it differs
    /// (lever 26, `KV_DISK.md`), as text. `INK_KV4_TOP` is not here: it changes only selection.
    pub(crate) fn store_compat(&self) -> Vec<u8> {
        use std::fmt::Write as _;
        let model = model_fingerprint(&self.model.g);
        let mut out = String::new();
        let _ = writeln!(out, "store_format=1");
        let _ = writeln!(out, "model_sha256={model}");
        let _ = writeln!(out, "encoding={:?}", self.cache.encoding());
        let _ = writeln!(out, "prefix_layout={:?}", self.cache.prefix_layout());
        let empty = self.device.prefix_shape_at(&self.cache, 0, 0);
        let _ = writeln!(out, "empty_state_bytes={}", self.device.prefix_state_bytes_at(&self.cache, empty));
        let _ = writeln!(out, "kv4={:?}", self.pager_policy.kv4);
        let _ = writeln!(out, "v8_on_spill={}", self.pager_policy.v8_on_spill);
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        {
            use crate::cache::pager::wht::{kv4_scorer, kv4_v2, km_words, summary_words, Mode, PAGE_ROWS};
            let _ = writeln!(out, "auto_sparse={}", self.pager_policy.auto_sparse);
            let _ = writeln!(out, "kv4_v2={}", kv4_v2());
            let _ = writeln!(out, "kv4_page_bytes={} page_rows={PAGE_ROWS} summary_words={}",
                Mode::Kv4.page_bytes(), summary_words(PAGE_ROWS));
            // Lever 28: only when set, so stores written without it keep their key.
            if kv4_scorer() != 0 {
                let _ = writeln!(out, "kv4_scorer={} km_words={}", kv4_scorer(), km_words(PAGE_ROWS));
            }
        }
        let _ = writeln!(out, "guidance={:?}", self.guidance());
        let _ = writeln!(out, "patch_cache_key={:016x}", self.device.patch_cache_key());
        out.into_bytes()
    }

    pub(crate) fn checkpoint_compatible(&self, checkpoint: &CheckpointShape) -> bool {
        let policy = self.pager_policy;
        let shape = &checkpoint.dense;
        if checkpoint.has_wht {
            #[cfg(any(feature = "rocm", feature = "cuda"))]
            return !self.device.implants.prefill_mutates_signal_state()
                && shape.encoding() == self.cache.encoding()
                && shape.pos <= self.position_limit()
                && !policy.contiguous_only;
            #[cfg(not(any(feature = "rocm", feature = "cuda")))]
            return false;
        }
        !self.device.implants.prefill_mutates_signal_state()
            && shape.encoding() == self.cache.encoding()
            && (!policy.contiguous_only || shape.pos == shape.dense_rows)
            && policy
                .contiguous_cap
                .is_none_or(|cap| shape.dense_rows <= cap)
            && (policy.v8_on_spill || checkpoint.packed_pages.iter().all(|&n| n == 0))
    }

    /// `keep_arena` (lever 26 fix (c), on with the checkpoint store): the rows the request will
    /// prefill after the restore. A sparse KV4 restore then leaves VRAM for that prefill's arena
    /// and spills the oldest pages to host instead.
    pub(crate) fn restore_checkpoint(
        &mut self,
        checkpoint: &CheckpointShape,
        source: Restore<'_>,
        keep_arena: Option<usize>,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Restored> {
        assert!(self.pager.is_none());
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        let keep_free = keep_arena.map_or(0, |new| self.restore_arena_bytes(new));
        #[cfg(not(any(feature = "rocm", feature = "cuda")))]
        let _ = keep_arena;
        let shape = &checkpoint.dense;
        if !self.checkpoint_compatible(checkpoint) {
            return Ok(Restored::Incompatible);
        }
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if checkpoint.has_wht {
            let Restore::Ram(state) = source else {
                let Restore::Disk(file) = source else { unreachable!() };
                return self.restore_wht_disk(checkpoint, file, keep_free, cancelled);
            };
            let Some(wht_snap) = &state.wht else {
                return Ok(Restored::Incompatible);
            };
            if cancelled() {
                return Ok(Restored::Cancelled);
            }
            use crate::cache::pager::wht::{Pool, Selection, RECENT_ROWS};
            let pos = shape.pos;
            let encoding = self.cache.encoding();
            self.device.stream.synchronize()?;
            self.reserve_token_tape(pos)?;
            self.cache.reserve_swa(pos, &mut self.device)?;
            self.device.release_hot_pairs()?;
            self.device.load_paged(encoding, false)?;
            self.device.load_wht()?;
            if wht_snap.has_recent {
                let [swa, full] = self.cache.capacities_now();
                if full != RECENT_ROWS {
                    let target_swa = swa.max(pos.min(crate::model::EXT));
                    if !self.cache.resize(&mut self.device, [target_swa, RECENT_ROWS])? {
                        return Ok(Restored::NoRoom);
                    }
                }
            }
            let full_count = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
            let mut pager = crate::cache::pager::Pager::new(
                &self.device,
                0,
                self.position_limit(),
                self.prefill_width,
                encoding,
                |slot| self.cache.is_full(slot),
                self.pager_policy.page_device_cap,
            )?;
            let mut pool = Pool::new(
                wht_snap.mode,
                self.position_limit(),
                full_count,
                self.pager_policy.page_device_cap,
            )?;
            if wht_snap.has_selection {
                let top = (wht_snap.top != 0).then_some(wht_snap.top);
                pool.selection = Some(Selection::new(
                    &self.device,
                    top,
                    self.position_limit(),
                    &[],
                )?);
            }
            let overhead = pager.allocated_workspace().0;
            if wht_snap.has_recent {
                pool.enable_recent(&self.device, overhead + pool.allocation())?;
            }
            if cancelled() {
                return Ok(Restored::Cancelled);
            }
            self.device.restore_prefix_state(&self.cache, &state.dense)?;
            if keep_free == 0 {
                pool.restore_snapshot(&self.device, overhead, wht_snap)?;
            } else {
                pool.set_restore_keep_free(keep_free);
                pool.restore_snapshot(&self.device, overhead, wht_snap)?;
                pool.set_restore_keep_free(0);
            }
            pager.wht = Some(pool);
            self.pager = Some(pager);
            return Ok(Restored::Ready);
        }
        let encoding = self.cache.encoding();
        let rows = shape.pos - shape.dense_rows;
        // Restore a dense image even if the request's total extent won't fit.
        // For a page-bearing image reserve only the original logical origin;
        // normal pager placement owns all history after that boundary.
        self.reserve(shape.dense_rows)?;
        if shape.dense_rows > self.cache.full_cap() {
            return Ok(Restored::NoRoom);
        }
        self.cache.reserve_swa(shape.pos, &mut self.device)?;
        self.reserve_token_tape(shape.pos)?;
        if !self.device.prefix_shape_fits(&self.cache, shape) {
            return Ok(Restored::Incompatible);
        }
        if cancelled() {
            return Ok(Restored::Cancelled);
        }
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
        let total = self.checkpoint_size(shape.pos);
        let page_bytes = tail_range(visits, rows, encoding).start * size_of::<u16>();
        let dense_bytes = total - page_bytes;
        match source {
            Restore::Ram(state) => self
                .device
                .restore_prefix_state(&self.cache, &state.dense)?,
            Restore::Disk(file) => {
                if file.len_bytes() != total as u64
                    || !self
                        .device
                        .restore_parked_prefix(&self.cache, shape, file, cancelled)?
                {
                    return Ok(if cancelled() {
                        Restored::Cancelled
                    } else {
                        Restored::Unreadable
                    });
                }
            }
        }
        if rows == 0 {
            return Ok(Restored::Ready);
        }
        let mut pager = self.start_pager(shape.dense_rows)?;
        let mut scratch = match source {
            Restore::Ram(_) => Vec::new(),
            Restore::Disk(_) => vec![0; rows.min(TILE_ROWS) * encoding.row_words()],
        };
        for (visit, slot) in (0..N_SLOT).filter(|&s| self.cache.is_full(s)).enumerate() {
            let words = tail_range(visit, rows, encoding);
            for (index, offset) in (0..rows).step_by(TILE_ROWS).enumerate() {
                if cancelled() {
                    return Ok(Restored::Cancelled);
                }
                let packed = index < checkpoint.packed_pages[slot] as usize;
                let count = if packed {
                    V8_WORDS
                } else {
                    (rows - offset).min(TILE_ROWS) * encoding.row_words()
                };
                let start = words.start + offset * encoding.row_words();
                let tile = match source {
                    Restore::Ram(state) => &state.pages[start..start + count],
                    Restore::Disk(file) => {
                        let scratch = &mut scratch[..count];
                        if file
                            .read((dense_bytes + start * size_of::<u16>()) as u64, scratch)
                            .is_err()
                        {
                            return Ok(Restored::Unreadable);
                        }
                        scratch
                    }
                };
                let position = shape.dense_rows + offset;
                if packed {
                    if !pager.import_v8(&self.device, slot, position, tile)? {
                        drop(pager);
                        self.reset()?;
                        return Ok(Restored::NoRoom);
                    }
                } else {
                    pager.import_rows(&self.device, slot, position, tile)?;
                }
            }
            pager.check_start(slot, shape.pos)?;
        }
        if self.pager_policy.v8_on_spill {
            pager.enable_v8();
        }
        self.pager = Some(pager);
        Ok(Restored::Ready)
    }
}

/// Bytes hashed per slice, and slices per tensor, in [`model_fingerprint`].
const FINGERPRINT_SLICE: usize = 4096;
const FINGERPRINT_SLICES: usize = 4;

/// Tells model files apart for `store_compat` without reading all of them (hex SHA-256): the
/// file length, the tensor table, the first and last 4 MiB (header, metadata, some weights)
/// and four slices spread over every tensor's data. The slices matter for a file edited in
/// place, such as a merged LoRA: size, table and ends stay as they were. About 10 MB more are
/// read for Inkling 2 Mini.
fn model_fingerprint(g: &inkspren_core::gguf::Gguf) -> String {
    // The file's own bytes: the mapping is longer, and past the last page they can't be read.
    let map = g.span(0, g.file_len);
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    ctx.update(&(g.file_len as u64).to_le_bytes());
    let mut tensors: Vec<_> = g.tensors.values().collect();
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    for t in &tensors {
        ctx.update(t.name.as_bytes());
        ctx.update(&t.ty.to_le_bytes());
        for n in &t.ne {
            ctx.update(&n.to_le_bytes());
        }
        ctx.update(&t.file_off.to_le_bytes());
        ctx.update(&t.nbytes.to_le_bytes());
    }
    let edge = (4usize << 20).min(map.len() / 2);
    ctx.update(&map[..edge]);
    ctx.update(&map[map.len() - edge..]);
    for t in &tensors {
        let data = &map[t.file_off as usize..][..t.nbytes as usize];
        if data.len() <= FINGERPRINT_SLICE * FINGERPRINT_SLICES {
            ctx.update(data);
            continue;
        }
        for i in 0..FINGERPRINT_SLICES {
            let at = (data.len() - FINGERPRINT_SLICE) / (FINGERPRINT_SLICES - 1) * i;
            ctx.update(&data[at..][..FINGERPRINT_SLICE]);
        }
    }
    ctx.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visit_tail_ranges_never_include_padding_or_dense_rows() {
        let rows = TILE_ROWS + 17;
        for encoding in [Encoding::Fp16, Encoding::Kv8] {
            for visit in 0..8 {
                let range = tail_range(visit, rows, encoding);
                assert_eq!(range.len(), rows * encoding.row_words());
                assert_eq!(range.end, tail_range(visit + 1, rows, encoding).start);
                assert_eq!(tail_range(visit, 0, encoding), 0..0);
            }
        }
    }

    /// A GGUF file with one byte tensor per entry of `sizes`, all data bytes 7.
    fn write_gguf(path: &std::path::Path, sizes: &[usize]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((sizes.len() as u64).to_le_bytes());
        out.extend(0u64.to_le_bytes());
        let mut off = 0usize;
        for (i, size) in sizes.iter().enumerate() {
            let name = format!("blk.{i}.weight");
            out.extend((name.len() as u64).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(1u32.to_le_bytes());
            out.extend((*size as u64 / 4).to_le_bytes());
            out.extend(inkspren_core::gguf::T_F32.to_le_bytes());
            out.extend((off as u64).to_le_bytes());
            off = (off + size).next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32) + off, 7);
        std::fs::write(path, &out).unwrap();
        out
    }

    fn fingerprint(path: &std::path::Path) -> String {
        model_fingerprint(&inkspren_core::gguf::Gguf::open(path.to_str().unwrap()).unwrap())
    }

    /// Two model files of one size and tensor table whose weights differ only away from both
    /// ends, as a LoRA merged in place leaves them, must not share stored checkpoints.
    #[test]
    fn model_fingerprint_sees_weights_changed_in_the_middle_of_the_file() {
        const MIB: usize = 1 << 20;
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a.gguf"), dir.path().join("b.gguf"));
        let base = write_gguf(&a, &[5 * MIB, 2 * MIB, 64, 5 * MIB]);
        std::fs::write(&b, &base).unwrap();
        assert_eq!(fingerprint(&a), fingerprint(&b));
        // The second tensor, then the third, smaller than a slice.
        let data = base.len() - (12 * MIB + 64);
        for changed in [5 * MIB..7 * MIB, 7 * MIB..7 * MIB + 64] {
            let mut other = base.clone();
            other[data + changed.start..data + changed.end].fill(8);
            std::fs::write(&b, &other).unwrap();
            assert_ne!(fingerprint(&a), fingerprint(&b), "{changed:?}");
        }
    }

    /// The mapping is rounded up to 16 KiB; its whole pages past the end of the file can't be
    /// read (SIGBUS). A file that ends in the first page of such a unit has three of them.
    #[test]
    fn model_fingerprint_stays_inside_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let len = write_gguf(&path, &[16 * 16384]).len();
        assert!((1..=4096).contains(&(len % 16384)), "{len}");
        fingerprint(&path);
    }
}
