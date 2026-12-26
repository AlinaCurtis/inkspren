use super::super::{PageBacking, host_fits_page, open_disk};
use super::{GatherArgs, Result};
use crate::driver::{
    Buffer, DevicePtr, DevicePtrMut, DeviceRepr, HostBuffer, HostPrefix, HostRange, Stream,
    TimingEvent, ValidAsZeroBits, alloc_pinned, host_device_address, mark_host_read,
};
use crate::model::NKV;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

// Head masks are bytes.
const _: () = assert!(NKV <= 8);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Location {
    Ram(u64),
    File(u64),
    /// Slot index in the page-locked arena.
    Pinned(u64),
}

const PINNED_CHUNK_PAGES: usize = 256;
const _: () = assert!(PINNED_CHUNK_PAGES == 256);
const DEFAULT_PINNED_HOST_HEADROOM_MIB: u64 = 2048;
const PINNED_HOST_HEADROOM: u64 = DEFAULT_PINNED_HOST_HEADROOM_MIB << 20;
const PINNED_ALLOC_RETRY_SPILLS: u32 = 64;

fn parse_pinned_headroom_bytes(raw: Option<&str>) -> u64 {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return PINNED_HOST_HEADROOM;
    };
    match raw.parse::<u64>() {
        Ok(mib) => mib.saturating_mul(1 << 20),
        Err(_) => {
            eprintln!(
                "[wht] ignoring invalid INK_PINNED_HEADROOM_MIB={raw:?}; using default {DEFAULT_PINNED_HOST_HEADROOM_MIB} MiB"
            );
            PINNED_HOST_HEADROOM
        }
    }
}

struct PinnedGrowthGate {
    headroom: u64,
    disabled: bool,
    paused: bool,
    alloc_backoff: u32,
}

impl PinnedGrowthGate {
    fn from_env() -> Self {
        let disabled = std::env::var("INK_PIN_COLD_KV").is_ok_and(|value| value == "0");
        let headroom = parse_pinned_headroom_bytes(
            std::env::var("INK_PINNED_HEADROOM_MIB").ok().as_deref(),
        );
        Self { headroom, disabled, paused: false, alloc_backoff: 0 }
    }

    fn begin_grow(
        &mut self,
        bytes: u64,
        used: usize,
        mem_avail: impl FnOnce() -> Option<u64>,
    ) -> bool {
        if self.disabled {
            return false;
        }
        if self.alloc_backoff > 0 {
            self.alloc_backoff -= 1;
            return false;
        }
        let avail = mem_avail();
        if avail.is_some_and(|available| available >= bytes.saturating_add(self.headroom)) {
            true
        } else {
            if !self.paused {
                self.paused = true;
                eprintln!(
                    "[wht] pinned KV arena paused: MemAvailable={} MiB < chunk+headroom={} MiB (used={} pages, headroom={} MiB)",
                    avail.unwrap_or(0) >> 20,
                    bytes.saturating_add(self.headroom) >> 20,
                    used,
                    self.headroom >> 20,
                );
            }
            false
        }
    }

    fn finish_grow(&mut self, succeeded: bool, used: usize, chunks_len: usize, avail_mib: u64) {
        if succeeded {
            if self.paused {
                self.paused = false;
                eprintln!(
                    "[wht] pinned KV arena resumed: MemAvailable={avail_mib} MiB (chunks={chunks_len}, used={used} pages)"
                );
            }
        } else {
            if !self.paused {
                self.paused = true;
                eprintln!(
                    "[wht] pinned KV arena alloc failed (MemAvailable={avail_mib} MiB); retrying after {PINNED_ALLOC_RETRY_SPILLS} spills"
                );
            }
            self.alloc_backoff = PINNED_ALLOC_RETRY_SPILLS;
        }
    }
}

/// Page-locked slots for cold pages. A spill copies a device page straight into a slot and a
/// fetch copies it straight back, both queued on the stream with no host copy or host wait;
/// the pageable RAM and file tiers stage every page through the CPU instead. Chunks are
/// added only while the system keeps `INK_PINNED_HEADROOM_MIB` (default 2 GiB) available,
/// retrying on later spills once memory is free again; `INK_PIN_COLD_KV=0` turns the arena off.
struct PinnedArena {
    chunks: Vec<HostBuffer<u16>>,
    /// Device-visible address of each chunk, for `k_wht_gather_heads`.
    bases: Vec<u64>,
    used: usize,
    page_words: usize,
    gate: PinnedGrowthGate,
}

impl PinnedArena {
    fn new(page_words: usize) -> Self {
        Self {
            chunks: Vec::new(),
            bases: Vec::new(),
            used: 0,
            page_words,
            gate: PinnedGrowthGate::from_env(),
        }
    }

    fn bytes(&self) -> u64 {
        (self.used * self.page_words * size_of::<u16>()) as u64
    }

    /// Claims the next slot, growing the arena by one chunk when the host can spare it.
    fn claim(&mut self, stream: &Arc<Stream>) -> Option<usize> {
        if self.gate.disabled {
            return None;
        }
        if self.used == self.chunks.len() * PINNED_CHUNK_PAGES {
            let words = PINNED_CHUNK_PAGES * self.page_words;
            let bytes = (words * size_of::<u16>()) as u64;
            let mut avail = None;
            if !self.gate.begin_grow(bytes, self.used, || {
                avail = crate::driver::host_mem_available_bytes().ok();
                avail
            }) {
                return None;
            }
            let chunk = pinned::<u16>(stream, words)
                .ok()
                .and_then(|chunk| Some((host_device_address(&chunk).ok()?, chunk)));
            match chunk {
                Some((base, chunk)) => {
                    self.bases.push(base);
                    self.chunks.push(chunk);
                    self.gate.finish_grow(
                        true,
                        self.used,
                        self.chunks.len(),
                        avail.unwrap_or(0) >> 20,
                    );
                }
                None => {
                    self.gate.finish_grow(
                        false,
                        self.used,
                        self.chunks.len(),
                        avail.unwrap_or(0) >> 20,
                    );
                    return None;
                }
            }
        }
        self.used += 1;
        Some(self.used - 1)
    }

    fn locate(&self, slot: u64) -> (usize, std::ops::Range<usize>) {
        let slot = slot as usize;
        assert!(slot < self.used);
        let start = slot % PINNED_CHUNK_PAGES * self.page_words;
        (slot / PINNED_CHUNK_PAGES, start..start + self.page_words)
    }

    fn address(&self, slot: u64) -> u64 {
        let (chunk, range) = self.locate(slot);
        self.bases[chunk] + (range.start * size_of::<u16>()) as u64
    }

    fn place(&mut self, slot: u64) -> (&mut HostBuffer<u16>, std::ops::Range<usize>) {
        let (chunk, range) = self.locate(slot);
        (&mut self.chunks[chunk], range)
    }
}

#[derive(Default)]
pub struct Traffic {
    pub d2h: u64,
    pub h2d_calls: u64,
    pub table_h2d: u64,
    pub table_uploads: u64,
    pub pinned_reuse_wait: Duration,
    pub spill_copy_wait: Duration,
    pub h2d: u64,
    pub ram_read: u64,
    pub disk_read: u64,
    pub disk_written: u64,
    pub skipped_cold: u64,
    pub selector_readback: u64,
    pub selector_wait: Duration,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

#[derive(Default, Clone)]
struct ProfileBucket {
    tokens: u64,
    visits: u64,
    gpu_visits: u64,
    wall_ms: f64,
    gpu_union_ms: f64,
    gpu_dtoh_ms: f64,
    gpu_idle_host_ms: f64,
    gpu_table_h2d_ms: f64,
    gpu_gather_ms: f64,
    gpu_fold_ms: f64,
    host_select_ms: f64,
    host_cache_ms: f64,
    host_launch_ms: f64,
    hits: u64,
    misses: u64,
    pinned_misses: u64,
    non_pinned_misses: u64,
    table_h2d_bytes: u64,
    gather_h2d_bytes: u64,
}

impl ProfileBucket {
    fn format_line(&self, tag: &str, pos: usize, cold_pages: usize, cache_pages: usize) -> String {
        let visits = self.visits.max(1) as f64;
        let gvisits = self.gpu_visits.max(1) as f64;
        let tokens = self.tokens.max(1) as f64;
        let wall_tok = self.wall_ms / tokens;
        let tok_s = if self.wall_ms > 0.0 { tokens * 1000.0 / self.wall_ms } else { 0.0 };
        let per_tok = 8.0;
        let union_tok = self.gpu_union_ms / gvisits * per_tok;
        let dtoh_tok = self.gpu_dtoh_ms / gvisits * per_tok;
        let idle_tok = self.gpu_idle_host_ms / gvisits * per_tok;
        let table_tok = self.gpu_table_h2d_ms / gvisits * per_tok;
        let roundtrip_tok = union_tok + dtoh_tok + idle_tok + table_tok;
        let gather_tok = self.gpu_gather_ms / gvisits * per_tok;
        let fold_tok = self.gpu_fold_ms / gvisits * per_tok;
        let h_sel_tok = self.host_select_ms / visits * per_tok;
        let h_cache_tok = self.host_cache_ms / visits * per_tok;
        let h_launch_tok = self.host_launch_ms / visits * per_tok;
        let total_lookups = self.hits + self.misses;
        let hit_pct = if total_lookups > 0 { 100.0 * self.hits as f64 / total_lookups as f64 } else { 0.0 };
        let misses_tok = self.misses as f64 / visits * per_tok;
        let pinned_pct = if self.misses > 0 { 100.0 * self.pinned_misses as f64 / self.misses as f64 } else { 0.0 };
        let table_kib_tok = self.table_h2d_bytes as f64 / visits * per_tok / 1024.0;
        let gather_kib_tok = self.gather_h2d_bytes as f64 / visits * per_tok / 1024.0;
        format!(
            "[wht-profile] {tag} pos={pos} tokens={} visits={} cold_pages={cold_pages} cache_pages={cache_pages} \
             wall_ms/tok={wall_tok:.3} tok/s={tok_s:.2} \
             roundtrip_ms/tok={roundtrip_tok:.3} (union={union_tok:.3} dtoh={dtoh_tok:.3} gpu_idle={idle_tok:.3} table_h2d={table_tok:.3}) \
             gather_ms/tok={gather_tok:.3} fold_ms/tok={fold_tok:.3} \
             host_ms/tok={:.3} (select={h_sel_tok:.3} cache={h_cache_tok:.3} launch={h_launch_tok:.3}) \
             hit_pct={hit_pct:.2} misses/tok={misses_tok:.2} pinned_miss_pct={pinned_pct:.1} \
             table_kib/tok={table_kib_tok:.1} gather_kib/tok={gather_kib_tok:.1}",
            self.tokens,
            self.visits,
            h_sel_tok + h_cache_tok + h_launch_tok,
        )
    }
}

struct ProfileEvents {
    ev_before_union: TimingEvent,
    ev_after_union: TimingEvent,
    ev_after_dtoh: TimingEvent,
    ev_before_table_h2d: TimingEvent,
    ev_after_table_h2d: TimingEvent,
    ev_after_gather: TimingEvent,
    ev_after_fold: TimingEvent,
}

impl ProfileEvents {
    fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            ev_before_union: TimingEvent::new(stream)?,
            ev_after_union: TimingEvent::new(stream)?,
            ev_after_dtoh: TimingEvent::new(stream)?,
            ev_before_table_h2d: TimingEvent::new(stream)?,
            ev_after_table_h2d: TimingEvent::new(stream)?,
            ev_after_gather: TimingEvent::new(stream)?,
            ev_after_fold: TimingEvent::new(stream)?,
        })
    }
}

/// Opt-in Phase 1 decode round-trip profiler (`INK_WHT_PROFILE=1`).
pub(crate) struct DecodeProfile {
    events: Option<[ProfileEvents; 2]>,
    cur: usize,
    pub(crate) in_visit: bool,
    has_pending_gpu: bool,
    pending_in_steady: bool,
    last_pos: Option<usize>,
    last_token_start: Option<Instant>,
    tokens: u64,
    last_cold_pages: usize,
    last_cache_pages: usize,
    window: ProfileBucket,
    steady: ProfileBucket,
}

impl DecodeProfile {
    fn from_env() -> Option<Self> {
        std::env::var_os("INK_WHT_PROFILE")
            .is_some_and(|v| v != "0" && !v.is_empty())
            .then(|| Self {
                events: None,
                cur: 0,
                in_visit: false,
                has_pending_gpu: false,
                pending_in_steady: false,
                last_pos: None,
                last_token_start: None,
                tokens: 0,
                last_cold_pages: 0,
                last_cache_pages: 0,
                window: ProfileBucket::default(),
                steady: ProfileBucket::default(),
            })
    }

    fn current_events(&mut self, stream: &Stream) -> Result<&ProfileEvents> {
        if self.events.is_none() {
            self.events = Some([ProfileEvents::new(stream)?, ProfileEvents::new(stream)?]);
        }
        Ok(&self.events.as_ref().unwrap()[self.cur])
    }

    pub(crate) fn on_visit_start(
        &mut self,
        stream: &Stream,
        pos: usize,
        cold_pages: usize,
        cache_pages: usize,
    ) -> Result<()> {
        self.last_cold_pages = cold_pages;
        self.last_cache_pages = cache_pages;
        if self.last_pos != Some(pos) {
            if let (Some(prev_pos), Some(t0)) = (self.last_pos, self.last_token_start) {
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.window.wall_ms += wall_ms;
                self.window.tokens += 1;
                if self.tokens >= 64 {
                    self.steady.wall_ms += wall_ms;
                    self.steady.tokens += 1;
                }
                self.tokens += 1;
                if self.tokens.is_multiple_of(64) {
                    eprintln!(
                        "{}",
                        self.window.format_line("window", prev_pos, cold_pages, cache_pages)
                    );
                    if self.steady.visits > 0 {
                        eprintln!(
                            "{}",
                            self.steady.format_line("steady", prev_pos, cold_pages, cache_pages)
                        );
                    }
                    self.window = ProfileBucket::default();
                }
            }
            self.last_pos = Some(pos);
            self.last_token_start = Some(Instant::now());
        }
        self.current_events(stream)?.ev_before_union.record(stream)?;
        Ok(())
    }

    pub(crate) fn on_after_union(&mut self, stream: &Stream) -> Result<()> {
        if let Some(ev) = &self.events {
            ev[self.cur].ev_after_union.record(stream)?;
        }
        Ok(())
    }

    pub(crate) fn on_after_dtoh(&mut self, stream: &Stream) -> Result<()> {
        if let Some(ev) = &self.events {
            ev[self.cur].ev_after_dtoh.record(stream)?;
        }
        Ok(())
    }

    pub(crate) fn on_after_sync(&mut self) -> Result<()> {
        if !self.has_pending_gpu {
            return Ok(());
        }
        self.has_pending_gpu = false;
        let Some(events) = &self.events else { return Ok(()) };
        let ev = &events[self.cur ^ 1];
        let u = ev.ev_before_union.elapsed_ms(&ev.ev_after_union)? as f64;
        let dtoh = ev.ev_after_union.elapsed_ms(&ev.ev_after_dtoh)? as f64;
        let idle = ev.ev_after_dtoh.elapsed_ms(&ev.ev_before_table_h2d)? as f64;
        let t_h2d = ev.ev_before_table_h2d.elapsed_ms(&ev.ev_after_table_h2d)? as f64;
        let gather = ev.ev_after_table_h2d.elapsed_ms(&ev.ev_after_gather)? as f64;
        let fold = ev.ev_after_gather.elapsed_ms(&ev.ev_after_fold)? as f64;
        let add = |b: &mut ProfileBucket| {
            b.gpu_visits += 1;
            b.gpu_union_ms += u;
            b.gpu_dtoh_ms += dtoh;
            b.gpu_idle_host_ms += idle;
            b.gpu_table_h2d_ms += t_h2d;
            b.gpu_gather_ms += gather;
            b.gpu_fold_ms += fold;
        };
        add(&mut self.window);
        if self.pending_in_steady {
            add(&mut self.steady);
        }
        Ok(())
    }

    pub(crate) fn add_host_select(&mut self, ms: f64) {
        self.window.host_select_ms += ms;
        if self.tokens >= 64 {
            self.steady.host_select_ms += ms;
        }
    }

    pub(crate) fn on_before_table_h2d(&mut self, stream: &Stream) -> Result<()> {
        if let Some(ev) = &self.events {
            ev[self.cur].ev_before_table_h2d.record(stream)?;
        }
        Ok(())
    }

    pub(crate) fn on_after_table_h2d(&mut self, stream: &Stream) -> Result<()> {
        if let Some(ev) = &self.events {
            ev[self.cur].ev_after_table_h2d.record(stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_after_gather(
        &mut self,
        stream: &Stream,
        host_cache_ms: f64,
        host_launch_ms: f64,
        hits: u64,
        misses: u64,
        pinned_misses: u64,
        non_pinned_misses: u64,
        table_h2d_bytes: u64,
        gather_h2d_bytes: u64,
    ) -> Result<()> {
        if let Some(ev) = &self.events {
            ev[self.cur].ev_after_gather.record(stream)?;
        }
        let add = |b: &mut ProfileBucket| {
            b.visits += 1;
            b.host_cache_ms += host_cache_ms;
            b.host_launch_ms += host_launch_ms;
            b.hits += hits;
            b.misses += misses;
            b.pinned_misses += pinned_misses;
            b.non_pinned_misses += non_pinned_misses;
            b.table_h2d_bytes += table_h2d_bytes;
            b.gather_h2d_bytes += gather_h2d_bytes;
        };
        add(&mut self.window);
        if self.tokens >= 64 {
            add(&mut self.steady);
        }
        Ok(())
    }

    pub(crate) fn on_after_fold(&mut self, stream: &Stream) -> Result<()> {
        if let Some(ev) = &self.events {
            ev[self.cur].ev_after_fold.record(stream)?;
            self.has_pending_gpu = true;
            self.pending_in_steady = self.tokens >= 64;
            self.cur ^= 1;
        }
        Ok(())
    }
}

impl Drop for DecodeProfile {
    fn drop(&mut self) {
        if let (Some(pos), Some(t0)) = (self.last_pos, self.last_token_start.take()) {
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.window.wall_ms += wall_ms;
            self.window.tokens += 1;
            if self.tokens >= 64 {
                self.steady.wall_ms += wall_ms;
                self.steady.tokens += 1;
            }
            if self.window.visits > 0 {
                eprintln!(
                    "{}",
                    self.window.format_line(
                        "final-window",
                        pos,
                        self.last_cold_pages,
                        self.last_cache_pages,
                    )
                );
            }
            if self.steady.visits > 0 {
                eprintln!(
                    "{}",
                    self.steady.format_line(
                        "final-steady",
                        pos,
                        self.last_cold_pages,
                        self.last_cache_pages,
                    )
                );
            }
        }
    }
}

pub(super) struct Backing {
    page_bytes: usize,
    ram_limit: u64,
    file_limit: u64,
    directory: Option<PathBuf>,
    ram: PageBacking,
    file: Option<PageBacking>,
}

impl Backing {
    pub(super) fn new(
        page_bytes: usize,
        ram_limit: u64,
        file_limit: u64,
        directory: Option<PathBuf>,
    ) -> Self {
        Self {
            page_bytes,
            ram_limit,
            file_limit,
            directory,
            ram: PageBacking::ram(ram_limit),
            file: None,
        }
    }

    pub(super) fn bytes(&self) -> [u64; 2] {
        [
            self.ram.len_bytes(),
            self.file.as_ref().map_or(0, PageBacking::len_bytes),
        ]
    }

    /// `pinned` RAM-tier bytes live in the page-locked arena and count against the RAM limit.
    fn ram_has_room(&self, pinned: u64) -> bool {
        self.file.is_none() && self.ram.len_bytes() + pinned + self.page_bytes as u64 <= self.ram_limit
    }

    fn reserve(&mut self, pinned: u64) -> Result<()> {
        if self.ram_has_room(pinned)
            && host_fits_page(self.page_bytes).unwrap_or(false)
        {
            return Ok(());
        }
        self.reserve_file()
    }

    fn reserve_file(&mut self) -> Result<()> {
        if self.file.as_ref().map_or(0, PageBacking::len_bytes) + self.page_bytes as u64
            > self.file_limit
        {
            return Err(crate::CacheError::WhtBackingLimitReached.into());
        }
        if self.file.is_none() {
            self.file = Some(open_disk(&mut self.directory, self.file_limit)?);
        }
        Ok(())
    }

    fn append(&mut self, words: &[u16]) -> Result<Location> {
        assert_eq!(size_of_val(words), self.page_bytes);
        if self.file.is_none() {
            match self.ram.append(words) {
                Ok(offset) => return Ok(Location::Ram(offset)),
                Err(err) if err.kind() == std::io::ErrorKind::OutOfMemory => self.reserve_file()?,
                Err(err) => return Err(err.into()),
            }
        }
        Ok(Location::File(self.file.as_mut().unwrap().append(words)?))
    }

    fn read(&self, place: Location, dest: &mut [u16]) -> Result<()> {
        assert_eq!(size_of_val(dest), self.page_bytes);
        match place {
            Location::Ram(offset) => self.ram.read(offset, dest)?,
            Location::File(offset) => self
                .file
                .as_ref()
                .expect("committed private file")
                .read(offset, dest)?,
            Location::Pinned(_) => unreachable!("pinned pages are read through the arena"),
        }
        Ok(())
    }
}

pub(crate) const FETCH_PAGES: usize = 32;

struct Stage {
    host: HostBuffer<u16>,
    /// Device-visible address of `host`.
    host_address: u64,
    payload: Buffer<u16>,
    host_table: HostBuffer<u64>,
    table: Buffer<u64>,
}

fn pinned<T: ValidAsZeroBits + DeviceRepr>(
    stream: &Arc<Stream>,
    words: usize,
) -> Result<HostBuffer<T>> {
    // SAFETY: the fresh allocation is initialized before exposing a safe slice.
    let mut buffer = unsafe { alloc_pinned::<T>(stream.context(), words)? };
    unsafe { buffer.as_mut_ptr()?.write_bytes(0, words) };
    Ok(buffer)
}

impl Stage {
    fn new(stream: &Arc<Stream>, page_words: usize) -> Result<Self> {
        let words = FETCH_PAGES * page_words;
        let host = pinned(stream, words)?;
        Ok(Self {
            host_address: host_device_address(&host)?,
            host,
            payload: stream.alloc_zeros(words)?,
            host_table: pinned(stream, FETCH_PAGES)?,
            table: stream.alloc_zeros(FETCH_PAGES)?,
        })
    }
}

const COLD_CACHE_TIERS: &[usize] = &[2048, 1536, 1024, 768, 512, 256, 128, 64];

/// Cache slots added after the first allocation, so growing never needs both pools at once.
struct Segment {
    /// Owns the segment's frames; kernels reach them through `base`.
    #[allow(dead_code)]
    pool: crate::cache::DedicatedBuffer<u16>,
    base: u64,
    first: usize,
}

const MAX_CACHE_PAGES: usize = 16_384;
const MIN_CACHE_GROWTH: usize = 256;
pub(super) const MAX_CACHE_SEGMENTS: usize = 8;
const CACHE_GROWTH_INTERVAL: u32 = 256;

/// Frames the cache keeps for itself before it lends its growth (264 MiB of KV4 pages).
pub(super) const LEND_FROM_PAGES: usize = 2048;

/// Growth of the cache that the expert annex uses instead (docs/engine/EXPERT_ANNEX.md, 5): the
/// frames are not allocated, but every memory decision counts them as if they were, so KV
/// placement and prefill widths stay the same. `total` is the device's sum over all pools.
struct Lent {
    /// Pages of each segment that would have been added, oldest first.
    segments: Vec<usize>,
    page_bytes: usize,
    total: Arc<AtomicUsize>,
}

impl Lent {
    fn pages(&self) -> usize {
        self.segments.iter().sum()
    }

    fn push(&mut self, pages: usize) {
        self.segments.push(pages);
        self.total.fetch_add(pages * self.page_bytes, Ordering::Relaxed);
    }

    fn pop(&mut self) -> Option<usize> {
        let pages = self.segments.pop()?;
        self.total.fetch_sub(pages * self.page_bytes, Ordering::Relaxed);
        Some(pages)
    }
}

impl Lent {
    fn pop_oldest(&mut self) {
        let pages = self.segments.remove(0);
        self.total.fetch_sub(pages * self.page_bytes, Ordering::Relaxed);
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

struct ColdCache {
    /// Owns the first frames; kernels reach them through `pool_base`.
    #[cfg_attr(not(test), allow(dead_code))]
    pool: Buffer<u16>,
    pool_base: u64,
    segments: Vec<Segment>,
    /// Frames: each holds up to eight KV heads, possibly of different pages, in page layout.
    cap: usize,
    heads: [HeadCache; NKV],
    tick: u64,
    table_host: [HostBuffer<u64>; 2],
    table_dev: [Buffer<u64>; 2],
    table_cap: usize,
    table_stage: usize,
    table_scratch: Vec<u64>,
}

/// One KV head's share of the cache: frame `i` holds this head's regions of `slots[i]`.
/// Each head selects its own top pages, so the eight heads fill their shares evenly.
struct HeadCache {
    slots: Vec<Option<Location>>,
    used_at: Vec<u64>,
    hits: Vec<u32>,
    index: HashMap<Location, usize>,
    /// Recency list over frames, least recently used first; empty frames start at the front.
    prev: Vec<u32>,
    next: Vec<u32>,
    lru: u32,
    mru: u32,
}

const NIL: u32 = u32::MAX;

impl HeadCache {
    fn new(cap: usize) -> Self {
        let mut head = Self {
            slots: Vec::new(),
            used_at: Vec::new(),
            hits: Vec::new(),
            index: HashMap::with_capacity(cap),
            prev: Vec::new(),
            next: Vec::new(),
            lru: NIL,
            mru: NIL,
        };
        head.resize(cap);
        head
    }

    /// Adds empty frames up to `cap`, at the front of the recency list in frame order.
    fn resize(&mut self, cap: usize) {
        let old = self.slots.len();
        self.slots.resize(cap, None);
        self.used_at.resize(cap, 0);
        self.hits.resize(cap, 0);
        self.prev.resize(cap, NIL);
        self.next.resize(cap, NIL);
        for frame in (old..cap).rev() {
            self.next[frame] = self.lru;
            self.prev[frame] = NIL;
            match self.lru {
                NIL => self.mru = frame as u32,
                first => self.prev[first as usize] = frame as u32,
            }
            self.lru = frame as u32;
        }
    }

    /// Marks `frame` used at `now`: it moves to the back of the recency list.
    fn touch(&mut self, frame: usize, now: u64) {
        self.used_at[frame] = now;
        if self.mru == frame as u32 {
            return;
        }
        let (prev, next) = (self.prev[frame], self.next[frame]);
        match prev {
            NIL => self.lru = next,
            p => self.next[p as usize] = next,
        }
        // `frame` is not the back, so it has a successor.
        self.prev[next as usize] = prev;
        self.prev[frame] = self.mru;
        self.next[frame] = NIL;
        self.next[self.mru as usize] = frame as u32;
        self.mru = frame as u32;
    }

    /// Drops the frames from `cap` on and forgets the pages they hold. The remaining frames
    /// keep their recency order.
    fn truncate(&mut self, cap: usize) {
        if cap >= self.slots.len() {
            return;
        }
        for frame in cap..self.slots.len() {
            if let Some(place) = self.slots[frame] {
                self.index.remove(&place);
            }
        }
        let mut order = Vec::with_capacity(cap);
        let mut frame = self.lru;
        while frame != NIL {
            if (frame as usize) < cap {
                order.push(frame);
            }
            frame = self.next[frame as usize];
        }
        self.slots.truncate(cap);
        self.used_at.truncate(cap);
        self.hits.truncate(cap);
        self.prev.truncate(cap);
        self.next.truncate(cap);
        for (i, &frame) in order.iter().enumerate() {
            self.prev[frame as usize] = if i == 0 { NIL } else { order[i - 1] };
            self.next[frame as usize] = order.get(i + 1).copied().unwrap_or(NIL);
        }
        self.lru = order.first().copied().unwrap_or(NIL);
        self.mru = order.last().copied().unwrap_or(NIL);
    }

    /// The `missing` least recently used frames not used at `now`, in eviction order.
    fn lru_victims(&self, now: u64, missing: usize) -> Vec<usize> {
        let mut victims = Vec::with_capacity(missing);
        let mut frame = self.lru;
        while victims.len() < missing && frame != NIL {
            if self.used_at[frame as usize] != now {
                victims.push(frame as usize);
            }
            frame = self.next[frame as usize];
        }
        victims
    }
}

impl ColdCache {
    fn new(stream: &Arc<Stream>, cap: usize, page_words: usize) -> Result<Self> {
        let pool = stream.alloc_zeros(cap * page_words)?;
        let (base, access) = pool.device_ptr(stream);
        let pool_base = base as u64;
        drop(access);
        let init_table = 256;
        Ok(Self {
            pool,
            pool_base,
            segments: Vec::new(),
            cap,
            heads: std::array::from_fn(|_| HeadCache::new(cap)),
            tick: 0,
            table_host: [pinned(stream, init_table)?, pinned(stream, init_table)?],
            table_dev: [
                stream.alloc_zeros(init_table)?,
                stream.alloc_zeros(init_table)?,
            ],
            table_cap: init_table,
            table_stage: 0,
            table_scratch: Vec::new(),
        })
    }

    fn bytes(&self, page_bytes: usize) -> [usize; 2] {
        let table = 2 * self.table_cap * size_of::<u64>();
        [self.cap * page_bytes + table, table]
    }

    fn address(&self, slot: usize, page_bytes: usize) -> u64 {
        let (base, first) = match self.segments.iter().rev().find(|segment| segment.first <= slot) {
            Some(segment) => (segment.base, segment.first),
            None => (self.pool_base, 0),
        };
        base + ((slot - first) * page_bytes) as u64
    }

    /// Adds `pages` empty slots in a new segment; `false` when the device has no room.
    fn grow(&mut self, stream: &Arc<Stream>, pages: usize, page_words: usize) -> Result<bool> {
        let Some(pool) = crate::cache::DedicatedBuffer::allocate_words(stream, pages * page_words)? else {
            return Ok(false);
        };
        let (base, access) = pool.buffer().device_ptr(stream);
        let base = base as u64;
        drop(access);
        self.segments.push(Segment { pool, base, first: self.cap });
        self.cap += pages;
        for head in &mut self.heads {
            head.resize(self.cap);
        }
        Ok(true)
    }

    /// Frees the newest segment and forgets the pages cached in it. Returns its frame count,
    /// or 0 when only the first pool is left. Frame addresses are looked up per fetch, so no
    /// table outlives this; the caller drains the stream first.
    fn shrink(&mut self) -> Result<usize> {
        let Some(segment) = self.segments.pop() else {
            return Ok(0);
        };
        let pages = self.cap - segment.first;
        self.cap = segment.first;
        for head in &mut self.heads {
            head.truncate(self.cap);
        }
        segment.pool.retire()?;
        Ok(pages)
    }

    fn ensure_table(&mut self, stream: &Arc<Stream>, needed: usize) -> Result<()> {
        if needed <= self.table_cap {
            return Ok(());
        }
        let next = needed.next_power_of_two().max(256);
        stream.synchronize()?;
        self.table_host = [pinned(stream, next)?, pinned(stream, next)?];
        self.table_dev = [stream.alloc_zeros(next)?, stream.alloc_zeros(next)?];
        self.table_cap = next;
        Ok(())
    }
}

const GPU_GATHER_GRID_X: u32 = 64;
const MAX_GPU_SELECT_PER_HEAD: usize = 128;

/// GPU-side CLOCK decode cold page cache (`INK_WHT_GPU_CACHE=0` disables).
pub(crate) fn gpu_cache_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INK_WHT_GPU_CACHE").is_none_or(|v| v != "0"))
}

struct VisitGpuSlots {
    dev: Buffer<u32>,
    synced: usize,
    all_pinned: bool,
}

struct GpuClockCache {
    stream: Arc<Stream>,
    page_to_frame: Buffer<u16>,
    slot_cap: usize,
    frame_slot: Buffer<u32>,
    frame_meta: Buffer<u32>,
    clock_hand: Buffer<u32>,
    pinned_bases: Buffer<u64>,
    synced_chunks: usize,
    table_dev: Buffer<u64>,
    miss_descs: Buffer<u64>,
    miss_count: Buffer<u32>,
    stats: Buffer<u64>,
    synced_hits: u64,
    synced_misses: u64,
    visits: Vec<Option<VisitGpuSlots>>,
    epoch: u32,
    gpu_visits: u64,
    head_bytes: u64,
}

impl GpuClockCache {
    fn new(stream: &Arc<Stream>, init_slots: usize, init_chunks: usize, init_table: usize, page_bytes: usize) -> Result<Self> {
        let slot_cap = init_slots.next_power_of_two().max(256);
        let chunk_cap = init_chunks.next_power_of_two().max(16);
        let table_cap = init_table.next_power_of_two().max(256 * NKV);
        let mut visits = Vec::with_capacity(crate::model::N_SLOT);
        for _ in 0..crate::model::N_SLOT {
            visits.push(None);
        }
        Ok(Self {
            stream: stream.clone(),
            page_to_frame: stream.alloc_zeros(slot_cap * NKV)?,
            slot_cap,
            frame_slot: stream.alloc_zeros(NKV * MAX_CACHE_PAGES)?,
            frame_meta: stream.alloc_zeros(NKV * MAX_CACHE_PAGES)?,
            clock_hand: stream.alloc_zeros(NKV)?,
            pinned_bases: stream.alloc_zeros(chunk_cap)?,
            synced_chunks: 0,
            table_dev: stream.alloc_zeros(table_cap)?,
            miss_descs: stream.alloc_zeros(2 * NKV * MAX_GPU_SELECT_PER_HEAD)?,
            miss_count: stream.alloc_zeros(1)?,
            stats: stream.alloc_zeros(2)?,
            synced_hits: 0,
            synced_misses: 0,
            visits,
            epoch: 0,
            gpu_visits: 0,
            head_bytes: (page_bytes / NKV) as u64,
        })
    }

    fn bytes(&self) -> usize {
        self.page_to_frame.num_bytes()
            + self.frame_slot.num_bytes()
            + self.frame_meta.num_bytes()
            + self.clock_hand.num_bytes()
            + self.pinned_bases.num_bytes()
            + self.table_dev.num_bytes()
            + self.miss_descs.num_bytes()
            + self.miss_count.num_bytes()
            + self.stats.num_bytes()
            + self
                .visits
                .iter()
                .flatten()
                .map(|v| v.dev.num_bytes())
                .sum::<usize>()
    }

    fn seed_from_host(&mut self, stream: &Arc<Stream>, cache: &ColdCache) -> Result<()> {
        stream.memset_zeros(&mut self.frame_slot)?;
        stream.memset_zeros(&mut self.frame_meta)?;
        let mut p2f = vec![0u16; self.slot_cap * NKV];
        let mut hands = [0u32; NKV];
        for (g, head) in cache.heads.iter().enumerate() {
            let mut head_fslot = vec![0u32; cache.cap];
            let mut first_empty = None;
            for (frame, &slot_opt) in head.slots[..cache.cap].iter().enumerate() {
                if let Some(Location::Pinned(pslot)) = slot_opt {
                    let idx = pslot as usize;
                    if idx < self.slot_cap {
                        head_fslot[frame] = (idx + 1) as u32;
                        p2f[idx * NKV + g] = (frame + 1) as u16;
                    } else if first_empty.is_none() {
                        first_empty = Some(frame as u32);
                    }
                } else if first_empty.is_none() {
                    first_empty = Some(frame as u32);
                }
            }
            hands[g] = first_empty.unwrap_or(0);
            let off = g * MAX_CACHE_PAGES;
            stream.memcpy_htod(
                &head_fslot,
                &mut self.frame_slot.slice_mut(off..off + cache.cap),
            )?;
        }
        stream.memcpy_htod(&p2f, &mut self.page_to_frame)?;
        stream.memcpy_htod(&hands, &mut self.clock_hand)?;
        self.epoch = 0;
        Ok(())
    }

    fn on_grow(&mut self, stream: &Arc<Stream>, old_cap: usize) -> Result<()> {
        let hands = [old_cap as u32; NKV];
        stream.memcpy_htod(&hands, &mut self.clock_hand)?;
        Ok(())
    }

    /// Invalidates frames in `new_cap..old_cap` after `ColdCache::shrink` drops a segment.
    /// Caller has already called `stream.synchronize()?`.
    fn on_shrink(&mut self, stream: &Arc<Stream>, old_cap: usize, new_cap: usize) -> Result<()> {
        if new_cap >= old_cap {
            return Ok(());
        }
        let mut p2f = stream.clone_dtoh(&self.page_to_frame)?;
        let mut hands = stream.clone_dtoh(&self.clock_hand)?;
        for (g, hand) in hands.iter_mut().enumerate() {
            let off = g * MAX_CACHE_PAGES;
            let dropped = stream.clone_dtoh(&self.frame_slot.slice(off + new_cap..off + old_cap))?;
            for entry in dropped {
                if entry != 0 {
                    let pslot = (entry - 1) as usize;
                    if pslot < self.slot_cap {
                        p2f[pslot * NKV + g] = 0;
                    }
                }
            }
            stream.memset_zeros(&mut self.frame_slot.slice_mut(off + new_cap..off + old_cap))?;
            stream.memset_zeros(&mut self.frame_meta.slice_mut(off + new_cap..off + old_cap))?;
            if *hand >= new_cap as u32 {
                *hand = 0;
            }
        }
        stream.memcpy_htod(&p2f, &mut self.page_to_frame)?;
        stream.memcpy_htod(&hands, &mut self.clock_hand)?;
        Ok(())
    }
}

impl Drop for GpuClockCache {
    fn drop(&mut self) {
        if self.gpu_visits > 0 && self.stream.synchronize().is_ok() {
            if let Ok(s) = self.stream.clone_dtoh(&self.stats) {
                let (hits, misses) = (s[0], s[1]);
                let total = hits + misses;
                let pct = if total > 0 { 100.0 * hits as f64 / total as f64 } else { 0.0 };
                let h2d_mib = (misses * self.head_bytes) as f64 / (1024.0 * 1024.0);
                eprintln!(
                    "[wht] decode cache (gpu): visits={} hits={} misses={} ({pct:.2}% hit, {h2d_mib:.1} MiB H2D)",
                    self.gpu_visits, hits, misses
                );
            }
        }
    }
}

pub(crate) struct Cold {
    stages: Option<[Stage; 2]>,
    cache: Option<ColdCache>,
    lent: Option<Lent>,
    gpu_cache: Option<GpuClockCache>,
    gpu_active: bool,
    cache_reserve_pages: usize,
    backing: Backing,
    pinned: PinnedArena,
    growth_check: u32,
    /// One KV head's regions of a page, `{offset of head 0, head stride, bytes}`.
    regions: [[u32; 3]; 4],
    pub(crate) traffic: Traffic,
    pub(crate) profile: Option<DecodeProfile>,
    decode_host_visits: u64,
    decode_host_hits: u64,
    decode_host_misses: u64,
    decode_host_h2d: u64,
}

impl Drop for Cold {
    fn drop(&mut self) {
        if self.decode_host_visits > 0 {
            let total = self.decode_host_hits + self.decode_host_misses;
            let pct = if total > 0 {
                100.0 * self.decode_host_hits as f64 / total as f64
            } else {
                0.0
            };
            eprintln!(
                "[wht] decode cache (host): visits={} hits={} misses={} ({pct:.2}% hit, {:.1} MiB H2D)",
                self.decode_host_visits,
                self.decode_host_hits,
                self.decode_host_misses,
                self.decode_host_h2d as f64 / (1024.0 * 1024.0),
            );
        }
    }
}

impl Cold {
    pub(super) fn new(backing: Backing) -> Self {
        Self {
            stages: None,
            cache: None,
            lent: None,
            gpu_cache: None,
            gpu_active: false,
            cache_reserve_pages: 0,
            pinned: PinnedArena::new(backing.page_bytes / size_of::<u16>()),
            regions: {
                // Until `with_regions`: head g owns the g-th eighth of the page.
                let bytes = (backing.page_bytes / NKV) as u32;
                [[0, bytes, bytes], [0; 3], [0; 3], [0; 3]]
            },
            backing,
            growth_check: 0,
            traffic: Traffic::default(),
            profile: DecodeProfile::from_env(),
            decode_host_visits: 0,
            decode_host_hits: 0,
            decode_host_misses: 0,
            decode_host_h2d: 0,
        }
    }

    /// Sets where each KV head's bytes sit in a page (`Mode::head_regions`).
    pub(super) fn with_regions(mut self, regions: [[u32; 3]; 4]) -> Self {
        let bytes: u32 = regions.iter().map(|r| r[2]).sum();
        assert_eq!(bytes as usize * NKV, self.backing.page_bytes);
        assert!(regions.iter().flatten().all(|&v| v % 16 == 0));
        self.regions = regions;
        self
    }

    pub(super) fn with_cache_reserve(mut self, pages: usize) -> Self {
        self.cache_reserve_pages = pages;
        self
    }

    pub(super) fn bytes(&self) -> [u64; 2] {
        let [ram, file] = self.backing.bytes();
        [ram + self.pinned.bytes(), file]
    }

    #[cfg(all(test, any(feature = "rocm", feature = "cuda")))]
    pub(super) fn restrict_backing(&mut self, ram: Option<u64>, file: Option<u64>) {
        assert_eq!(self.bytes(), [0, 0]);
        // The limits describe the pageable tiers.
        self.pinned.gate.disabled = true;
        if let Some(bytes) = ram {
            self.backing.ram_limit = bytes;
            self.backing.ram = PageBacking::ram(bytes);
        }
        if let Some(bytes) = file {
            self.backing.file_limit = bytes;
        }
    }

    pub(crate) fn cache_pages(&self) -> usize {
        self.cache.as_ref().map_or(0, |cache| cache.cap)
    }

    pub(crate) fn can_lower_cache_reserve(&self) -> bool {
        self.stages.is_none() && self.cache_reserve_pages > 1024
    }

    pub(crate) fn cache_reserve_pages(&self) -> usize {
        self.cache_reserve_pages
    }

    pub(crate) fn set_cache_reserve(&mut self, pages: usize) {
        assert!(self.stages.is_none());
        self.cache_reserve_pages = pages;
    }

    pub(crate) fn staging_pending_bytes(&self) -> usize {
        if self.stages.is_none() {
            self.stage_bytes()
        } else {
            0
        }
    }

    pub(crate) fn cache_reserve_bytes(&self) -> usize {
        if self.stages.is_none() {
            self.cache_reserve_pages * self.backing.page_bytes
        } else {
            0
        }
    }

    /// Largest cold-cache tier that stays proportional to the current resident page count.
    pub(crate) fn proportional_cache_reserve_bytes(
        &self,
        resident_pages: usize,
        payload_cap: Option<usize>,
    ) -> usize {
        if self.stages.is_some() || self.cache_reserve_pages == 0 {
            return 0;
        }
        let max_pages = (resident_pages * 3 / 2).min(self.cache_reserve_pages);
        let page_bytes = self.backing.page_bytes;
        COLD_CACHE_TIERS
            .iter()
            .copied()
            .find(|&tier| {
                tier <= max_pages
                    && payload_cap.is_none_or(|cap| cap >= 2 * tier * page_bytes)
            })
            .map_or(0, |tier| tier * page_bytes)
    }

    pub(super) fn workspace(&self) -> [usize; 2] {
        let staged = self.stages.as_ref().map_or(0, |_| self.stage_bytes());
        let [cdev, chost] = self
            .cache
            .as_ref()
            .map_or([0, 0], |c| c.bytes(self.backing.page_bytes));
        let gdev = self.gpu_cache.as_ref().map_or(0, GpuClockCache::bytes);
        [staged + cdev + gdev + self.lent_bytes(), staged + chost]
    }

    fn stage_bytes(&self) -> usize {
        2 * FETCH_PAGES * (self.backing.page_bytes + size_of::<u64>())
    }

    fn ensure_stages(
        &mut self,
        stream: &Arc<Stream>,
        mut admit_stages: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        if self.stages.is_some() {
            return Ok(());
        }
        let stage_bytes = self.stage_bytes();
        admit_stages(stage_bytes)?;
        let page_words = self.backing.page_bytes / size_of::<u16>();
        self.stages = Some([
            Stage::new(stream, page_words)?,
            Stage::new(stream, page_words)?,
        ]);
        if self.cache_reserve_pages > 0 {
            for &cap in COLD_CACHE_TIERS {
                if cap > self.cache_reserve_pages {
                    continue;
                }
                let cache_bytes = cap * self.backing.page_bytes + 2 * 256 * size_of::<u64>();
                if admit_stages(stage_bytes + cache_bytes).is_ok() {
                    if let Ok(cache) = ColdCache::new(stream, cap, page_words) {
                        eprintln!(
                            "[wht] cold cache allocated: {} pages ({:.1} MiB)",
                            cap,
                            cache_bytes as f64 / (1024.0 * 1024.0)
                        );
                        self.cache = Some(cache);
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    /// A RAM-tier slot in the page-locked arena, within the RAM limit and before any page
    /// moved to the file tier.
    fn claim_pinned(&mut self, stream: &Arc<Stream>) -> Option<usize> {
        if !self.backing.ram_has_room(self.pinned.bytes()) {
            return None;
        }
        self.pinned.claim(stream)
    }

    /// True once every `CACHE_GROWTH_INTERVAL` calls while a cache exists that could grow.
    pub(crate) fn cache_growth_due(&mut self) -> bool {
        let Some(cache) = &self.cache else { return false };
        let (segments, pages) =
            self.lent.as_ref().map_or((0, 0), |lent| (lent.segments.len(), lent.pages()));
        if cache.segments.len() + segments >= MAX_CACHE_SEGMENTS
            || cache.cap + pages >= MAX_CACHE_PAGES
        {
            return false;
        }
        self.growth_check = self.growth_check.wrapping_add(1);
        self.growth_check % CACHE_GROWTH_INTERVAL == 1
    }

    /// Grows the cache by up to `free_bytes` of device memory, never past the number of cold
    /// pages, in steps of at least `MIN_CACHE_GROWTH` pages. With `lend` (the device's sum of
    /// lent bytes) a cache of `LEND_FROM_PAGES` leaves the growth to the expert annex. A cache
    /// that has lent some lends the rest too: `shrink_cache` must find the newest growth last.
    pub(crate) fn grow_cache(
        &mut self,
        stream: &Arc<Stream>,
        free_bytes: usize,
        lend: Option<&Arc<AtomicUsize>>,
    ) -> Result<()> {
        let n = self.backing.page_bytes;
        let [ram, file] = self.bytes();
        let cold_pages = ((ram + file) / n as u64) as usize;
        let lent = self.lent.as_ref().map_or(0, Lent::pages);
        let Some(cache) = self.cache.as_mut() else { return Ok(()) };
        let pages = cold_pages
            .min(MAX_CACHE_PAGES)
            .saturating_sub(cache.cap + lent)
            .min(free_bytes / n);
        if pages < MIN_CACHE_GROWTH {
            return Ok(());
        }
        if let Some(lent) = self.lent.as_mut() {
            lent.push(pages);
            return Ok(());
        }
        if let Some(total) = lend.filter(|_| cache.cap >= LEND_FROM_PAGES) {
            let mut lent =
                Lent { segments: Vec::new(), page_bytes: n, total: Arc::clone(total) };
            lent.push(pages);
            self.lent = Some(lent);
            return Ok(());
        }
        self.add_segment(stream, pages).map(drop)
    }

    /// Bytes the cache has lent to the expert annex.
    pub(crate) fn lent_bytes(&self) -> usize {
        self.lent.as_ref().map_or(0, |lent| lent.pages() * lent.page_bytes)
    }

    /// Takes the lent growth back as real frames, oldest first. The annex must be gone. What
    /// finds no room (another program took it) stays lent, so it stays counted.
    pub(crate) fn reclaim_lent(&mut self, stream: &Arc<Stream>) -> Result<()> {
        while let Some(pages) = self.lent.as_ref().and_then(|lent| lent.segments.first().copied()) {
            if !self.add_segment(stream, pages)? {
                return Ok(());
            }
            self.lent.as_mut().expect("a lent segment").pop_oldest();
        }
        self.lent = None;
        Ok(())
    }

    /// `false` when the device has no room.
    fn add_segment(&mut self, stream: &Arc<Stream>, pages: usize) -> Result<bool> {
        let n = self.backing.page_bytes;
        let Some(cache) = self.cache.as_mut() else { return Ok(false) };
        let old_cap = cache.cap;
        let grown = cache.grow(stream, pages, n / size_of::<u16>())?;
        if grown {
            eprintln!(
                "[wht] cold cache grown by {pages} pages to {} ({:.1} MiB)",
                cache.cap,
                (cache.cap * n) as f64 / (1024.0 * 1024.0)
            );
            if self.gpu_active {
                if let Some(gpu) = self.gpu_cache.as_mut() {
                    gpu.on_grow(stream, old_cap)?;
                }
            }
        }
        Ok(grown)
    }

    /// Gives the cache's newest segment back to the device, for KV metadata that must grow
    /// (the WHT summaries double at 2^k pages per slot). The cache only holds copies of host
    /// pages, so this costs hits, not data. Returns the bytes freed; 0 when only the first
    /// pool is left.
    pub(crate) fn shrink_cache(&mut self, stream: &Arc<Stream>) -> Result<usize> {
        let n = self.backing.page_bytes;
        // What was lent is newer than the frames. The annex holds its VRAM until the next step
        // renews it; until then the room that `Pool::lent_spare` left free has to do.
        if let Some(pages) = self.lent.as_mut().and_then(Lent::pop) {
            if self.lent.as_ref().is_some_and(|lent| lent.segments.is_empty()) {
                self.lent = None;
            }
            return Ok(pages * n);
        }
        let Some(cache) = self.cache.as_mut() else { return Ok(0) };
        if cache.segments.is_empty() {
            return Ok(0);
        }
        // Queued gathers and folds may still read frames of the segment.
        stream.synchronize()?;
        let old_cap = cache.cap;
        let pages = cache.shrink()?;
        let new_cap = cache.cap;
        eprintln!(
            "[wht] cold cache shrunk by {pages} pages to {} ({:.1} MiB) for KV metadata",
            new_cap,
            (new_cap * n) as f64 / (1024.0 * 1024.0)
        );
        if self.gpu_active {
            self.sync_gpu_stats(stream)?;
            if let Some(gpu) = self.gpu_cache.as_mut() {
                gpu.on_shrink(stream, old_cap, new_cap)?;
            }
        }
        Ok(pages * n)
    }

    pub(crate) fn sync_gpu_stats(&mut self, stream: &Arc<Stream>) -> Result<()> {
        let Some(gpu) = self.gpu_cache.as_mut() else { return Ok(()) };
        stream.synchronize()?;
        let s = stream.clone_dtoh(&gpu.stats)?;
        let dh = s[0].saturating_sub(gpu.synced_hits);
        let dm = s[1].saturating_sub(gpu.synced_misses);
        gpu.synced_hits = s[0];
        gpu.synced_misses = s[1];
        self.traffic.cache_hits += dh;
        self.traffic.cache_misses += dm;
        self.traffic.h2d += dm * gpu.head_bytes;
        self.traffic.ram_read += dm * gpu.head_bytes;
        Ok(())
    }

    fn deactivate_gpu_cache(&mut self, stream: &Arc<Stream>) -> Result<()> {
        if !self.gpu_active {
            return Ok(());
        }
        self.sync_gpu_stats(stream)?;
        if let Some(cache) = self.cache.as_mut() {
            for head in &mut cache.heads {
                *head = HeadCache::new(cache.cap);
            }
        }
        self.gpu_active = false;
        Ok(())
    }

    /// Resolves decode cold-page selections directly on the GPU using a per-head CLOCK policy,
    /// filling misses from the pinned arena with no host round trip. Returns `Ok(None)` when
    /// preconditions aren't met (no cache, non-pinned pages, or demand > cap), leaving the
    /// caller to use the host path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fetch_cached_gpu(
        &mut self,
        stream: &Arc<Stream>,
        visit_slot: usize,
        visit_pages: &[super::Page],
        hot_start: usize,
        sparse: &super::SparseArgs,
        mut launch_gpu: impl FnMut(super::CacheLookupArgs, super::GatherIndirectArgs, u32) -> Result<()>,
    ) -> Result<Option<&Buffer<u64>>> {
        let Some(cache) = self.cache.as_ref() else {
            return Ok(None);
        };
        if hot_start == 0
            || hot_start > sparse.far as usize
            || (sparse.top as usize) > MAX_GPU_SELECT_PER_HEAD
            || cache.cap < (sparse.top as usize).min(hot_start)
        {
            return Ok(None);
        }
        let synced_start = if let Some(gpu) = &self.gpu_cache {
            if let Some(Some(v)) = gpu.visits.get(visit_slot) {
                if !v.all_pinned {
                    return Ok(None);
                }
                v.synced
            } else {
                0
            }
        } else {
            0
        };
        let mut new_slots = Vec::new();
        if synced_start < hot_start {
            new_slots.reserve(hot_start - synced_start);
            for p in &visit_pages[synced_start..hot_start] {
                if let super::Page::Backed(Location::Pinned(pslot)) = p {
                    new_slots.push(*pslot as u32);
                } else {
                    if let Some(gpu) = &mut self.gpu_cache {
                        if let Some(Some(v)) = gpu.visits.get_mut(visit_slot) {
                            v.all_pinned = false;
                        }
                    }
                    return Ok(None);
                }
            }
        }

        if self.gpu_cache.is_none() {
            self.gpu_cache = Some(GpuClockCache::new(
                stream,
                self.pinned.used,
                self.pinned.bases.len(),
                hot_start * NKV,
                self.backing.page_bytes,
            )?);
        }
        let gpu = self.gpu_cache.as_mut().unwrap();

        if gpu.visits[visit_slot].is_none() {
            let cap = hot_start.next_power_of_two().max(256);
            gpu.visits[visit_slot] = Some(VisitGpuSlots {
                dev: stream.alloc_zeros(cap)?,
                synced: 0,
                all_pinned: true,
            });
        }
        let v = gpu.visits[visit_slot].as_mut().unwrap();
        if !new_slots.is_empty() {
            if hot_start > v.dev.len() {
                let next = hot_start.next_power_of_two().max(256);
                stream.synchronize()?;
                let mut buf = stream.alloc_zeros(next)?;
                if v.synced > 0 {
                    stream.memcpy_dtod(&v.dev.slice(..v.synced), &mut buf.slice_mut(..v.synced))?;
                }
                v.dev = buf;
            }
            stream.memcpy_htod(&new_slots, &mut v.dev.slice_mut(v.synced..hot_start))?;
            v.synced = hot_start;
        }

        if self.pinned.used > gpu.slot_cap {
            let next = self.pinned.used.next_power_of_two().max(256);
            stream.synchronize()?;
            let mut buf = stream.alloc_zeros(next * NKV)?;
            stream.memcpy_dtod(&gpu.page_to_frame, &mut buf.slice_mut(..gpu.slot_cap * NKV))?;
            gpu.page_to_frame = buf;
            gpu.slot_cap = next;
        }

        if self.pinned.bases.len() > gpu.synced_chunks {
            if self.pinned.bases.len() > gpu.pinned_bases.len() {
                let next = self.pinned.bases.len().next_power_of_two().max(16);
                stream.synchronize()?;
                let mut buf = stream.alloc_zeros(next)?;
                if gpu.synced_chunks > 0 {
                    stream.memcpy_dtod(
                        &gpu.pinned_bases.slice(..gpu.synced_chunks),
                        &mut buf.slice_mut(..gpu.synced_chunks),
                    )?;
                }
                gpu.pinned_bases = buf;
            }
            stream.memcpy_htod(
                &self.pinned.bases[gpu.synced_chunks..],
                &mut gpu.pinned_bases.slice_mut(gpu.synced_chunks..self.pinned.bases.len()),
            )?;
            gpu.synced_chunks = self.pinned.bases.len();
        }

        if hot_start * NKV > gpu.table_dev.len() {
            let next = (hot_start * NKV).next_power_of_two().max(256 * NKV);
            stream.synchronize()?;
            gpu.table_dev = stream.alloc_zeros(next)?;
        }

        if !self.gpu_active {
            gpu.seed_from_host(stream, cache)?;
            self.gpu_active = true;
        }

        gpu.epoch += 1;
        if gpu.epoch >= 0x8000_0000 {
            stream.memset_zeros(&mut gpu.frame_meta)?;
            gpu.epoch = 1;
        }

        let mut seg_bases = [[0u32; 2]; super::MAX_CACHE_SEGS_TOTAL];
        let mut seg_firsts = [0u32; super::MAX_CACHE_SEGS_TOTAL];
        seg_bases[0] = super::wide_u64(cache.pool_base);
        seg_firsts[0] = 0;
        let num_segs = 1 + cache.segments.len();
        assert!(num_segs <= super::MAX_CACHE_SEGS_TOTAL);
        for (idx, seg) in cache.segments.iter().enumerate() {
            seg_bases[1 + idx] = super::wide_u64(seg.base);
            seg_firsts[1 + idx] = seg.first as u32;
        }

        let visit_slots_ptr = {
            let (p, g) = gpu.visits[visit_slot].as_ref().unwrap().dev.device_ptr(stream);
            drop(g);
            p as u64
        };
        let pinned_bases_ptr = {
            let (p, g) = gpu.pinned_bases.device_ptr(stream);
            drop(g);
            p as u64
        };
        let p2f_ptr = {
            let (p, g) = gpu.page_to_frame.device_ptr_mut(stream);
            drop(g);
            p as u64
        };
        let fslot_ptr = {
            let (p, g) = gpu.frame_slot.device_ptr_mut(stream);
            drop(g);
            p as u64
        };
        let fmeta_ptr = {
            let (p, g) = gpu.frame_meta.device_ptr_mut(stream);
            drop(g);
            p as u64
        };
        let hand_ptr = {
            let (p, g) = gpu.clock_hand.device_ptr_mut(stream);
            drop(g);
            p as u64
        };
        let table_ptr = {
            let (p, g) = gpu.table_dev.device_ptr_mut(stream);
            drop(g);
            p as u64
        };
        let descs_ptr = {
            let (p, g) = gpu.miss_descs.device_ptr_mut(stream);
            drop(g);
            p as u64
        };
        let count_ptr = {
            let (p, g) = gpu.miss_count.device_ptr_mut(stream);
            drop(g);
            p as u64
        };
        let stats_ptr = {
            let (p, g) = gpu.stats.device_ptr_mut(stream);
            drop(g);
            p as u64
        };

        // The lookup reads head g's mask at work + g * (far + mask_words) + far: pass the mask
        // layout as far = 0 and the pitch, which also covers the pass-shared masks.
        let (mask_base, mask_pitch) = sparse.mask_layout();
        let lookup_args = super::CacheLookupArgs {
            work: super::wide_u64(mask_base),
            visit_slots: super::wide_u64(visit_slots_ptr),
            pinned_bases: super::wide_u64(pinned_bases_ptr),
            page_to_frame: super::wide_u64(p2f_ptr),
            frame_slot: super::wide_u64(fslot_ptr),
            frame_meta: super::wide_u64(fmeta_ptr),
            clock_hand: super::wide_u64(hand_ptr),
            table: super::wide_u64(table_ptr),
            miss_descs: super::wide_u64(descs_ptr),
            miss_count: super::wide_u64(count_ptr),
            stats: super::wide_u64(stats_ptr),
            seg_bases,
            seg_firsts,
            num_segs: num_segs as u32,
            cap: cache.cap as u32,
            max_frames: MAX_CACHE_PAGES as u32,
            far: 0,
            mask_words: mask_pitch as u32,
            hot_start: hot_start as u32,
            page_bytes: self.backing.page_bytes as u32,
            epoch: gpu.epoch,
        };
        launch_gpu(
            lookup_args,
            super::GatherIndirectArgs::new(descs_ptr, count_ptr, self.regions),
            GPU_GATHER_GRID_X,
        )?;
        for chunk in &self.pinned.chunks {
            mark_host_read(chunk, stream);
        }
        gpu.gpu_visits += 1;
        Ok(Some(&gpu.table_dev))
    }

    pub(crate) fn read_page(&self, place: Location) -> Result<Vec<u16>> {
        if let Location::Pinned(slot) = place {
            let (chunk, range) = self.pinned.locate(slot);
            return Ok(self.pinned.chunks[chunk].as_slice()?[range].to_vec());
        }
        let mut out = vec![0u16; self.backing.page_bytes / size_of::<u16>()];
        self.backing.read(place, &mut out)?;
        Ok(out)
    }

    pub(super) fn spill_host(
        &mut self,
        stream: &Arc<Stream>,
        words: &[u16],
        admit_stages: impl FnMut(usize) -> Result<()>,
    ) -> Result<Location> {
        self.ensure_stages(stream, admit_stages)?;
        if let Some(slot) = self.claim_pinned(stream) {
            let (chunk, range) = self.pinned.place(slot as u64);
            chunk.as_mut_slice()?[range].copy_from_slice(words);
            return Ok(Location::Pinned(slot as u64));
        }
        self.backing.reserve(self.pinned.bytes())?;
        let place = self.backing.append(words)?;
        if matches!(place, Location::File(_)) {
            self.traffic.disk_written += self.backing.page_bytes as u64;
        }
        Ok(place)
    }

    pub(super) fn spill(
        &mut self,
        stream: &Arc<Stream>,
        page: &Buffer<u16>,
        admit_stages: impl FnMut(usize) -> Result<()>,
    ) -> Result<Location> {
        self.ensure_stages(stream, admit_stages)?;
        let n = self.backing.page_bytes;
        if let Some(slot) = self.claim_pinned(stream) {
            // Stream order alone protects the slot: later fetches copy it back on this stream.
            let (chunk, range) = self.pinned.place(slot as u64);
            stream.memcpy_dtoh(page, &mut HostRange(chunk, range))?;
            self.traffic.d2h += n as u64;
            return Ok(Location::Pinned(slot as u64));
        }
        self.backing.reserve(self.pinned.bytes())?;
        let host = &mut self.stages.as_mut().unwrap()[0].host;
        let words = n / size_of::<u16>();
        let started = Instant::now();
        stream.memcpy_dtoh(page, &mut HostPrefix(host, words))?;
        // Borrowing the pinned buffer waits on its DMA event on either backend.
        let payload = &host.as_slice()?[..words];
        self.traffic.spill_copy_wait += started.elapsed();
        self.traffic.d2h += n as u64;
        let place = self.backing.append(payload)?;
        if matches!(place, Location::File(_)) {
            self.traffic.disk_written += n as u64;
        }
        Ok(place)
    }

    /// Resolves the selected KV heads of cold pages in `0..range_len` through the GPU cache.
    /// `selected` lists `(logical page, place, head mask)`. Missed heads are copied into
    /// cache frames by `gather(args, count)`, which launches `k_wht_gather_heads`; only those
    /// heads cross the bus. The returned table holds one frame address per (logical page,
    /// KV head), zero for heads not selected, for a fold with `FoldArgs::per_head`.
    /// `Ok(None)` when there is no cache or a head selects more pages than the cache has
    /// frames; callers then fall back to `fetch_batch`.
    pub(crate) fn fetch_cached_range(
        &mut self,
        stream: &Arc<Stream>,
        range_len: usize,
        selected: &[(usize, Location, u8)],
        victims: Victims,
        mut gather: impl FnMut(GatherArgs, usize) -> Result<()>,
    ) -> Result<Option<&Buffer<u64>>> {
        self.deactivate_gpu_cache(stream)?;
        if self.lent.is_some() {
            // A prefill chunk may want more pages of a head than the kept frames (from 262K
            // tokens on). Decode never does, so there is no annex now.
            let cap = self.cache_pages();
            let wanted =
                |g: usize| selected.iter().filter(|&&(_, _, heads)| heads >> g & 1 != 0).count();
            if selected.len() > cap && (0..NKV).any(|g| wanted(g) > cap) {
                self.reclaim_lent(stream)?;
            }
        }
        let Some(cache) = self.cache.as_mut() else {
            return Ok(None);
        };
        let prof_active = self.profile.as_ref().is_some_and(|p| p.in_visit);
        let cache_t0 = prof_active.then(Instant::now);
        let mut demand = [0usize; NKV];
        for &(_, _, heads) in selected {
            for (g, count) in demand.iter_mut().enumerate() {
                *count += usize::from(heads >> g & 1);
            }
        }
        if demand.iter().any(|&count| count > cache.cap) {
            return Ok(None);
        }
        cache.tick = cache.tick.wrapping_add(1);
        let now = cache.tick;
        // Periodically age hit counts so old working sets (e.g. prefill -> decode)
        // decay quickly while active recurrent pages stay pinned.
        if now.is_multiple_of(32) {
            for head in &mut cache.heads {
                for h in &mut head.hits {
                    *h >>= 1;
                }
            }
        }

        // Pass 1: pin the cached heads this call uses so misses cannot evict them.
        for &(_, loc, heads) in selected {
            for (g, head) in cache.heads.iter_mut().enumerate() {
                if heads >> g & 1 == 0 {
                    continue;
                }
                if let Some(&frame) = head.index.get(&loc) {
                    head.touch(frame, now);
                    head.hits[frame] = head.hits[frame].saturating_add(1).min(4);
                }
            }
        }

        // Pass 2: per KV head, victim frames for its missed pages, in `victims` order.
        let cap = cache.cap;
        let mut misses: Vec<(Location, usize, usize)> = Vec::new();
        let mut visit_hits = 0u64;
        let mut visit_misses = 0u64;
        for (g, head) in cache.heads.iter_mut().enumerate() {
            let wanted = selected.iter().filter(|&&(_, _, heads)| heads >> g & 1 != 0);
            let missing = wanted.clone().filter(|(_, loc, _)| !head.index.contains_key(loc)).count();
            visit_hits += (demand[g] - missing) as u64;
            visit_misses += missing as u64;
            self.traffic.cache_hits += (demand[g] - missing) as u64;
            self.traffic.cache_misses += missing as u64;
            let mut victims = match victims {
                // Equal to `rank_victims(Victims::Lru, ..)` without scanning every frame.
                Victims::Lru => head.lru_victims(now, missing),
                Victims::ScanResistant => {
                    rank_victims(victims, &head.slots[..cap], &head.used_at[..cap], &head.hits[..cap], now, missing)
                }
            }
            .into_iter();
            for &(_, loc, _) in wanted {
                if head.index.contains_key(&loc) {
                    continue;
                }
                let frame = victims.next().expect("selected pages fit in the cache");
                debug_assert!(head.used_at[frame] != now);
                if let Some(old) = head.slots[frame].replace(loc) {
                    head.index.remove(&old);
                }
                head.touch(frame, now);
                head.hits[frame] = 0;
                head.index.insert(loc, frame);
                misses.push((loc, g, frame));
            }
        }

        // Pass 3: the frame table, then gather descriptors [source, frame | head], in one upload.
        // Arena pages are read over the bus where they are; pageable pages are read whole into
        // the staging buffers, grouped so one host read serves all of a page's heads.
        misses.sort_unstable_by_key(|&(loc, g, _)| (!matches!(loc, Location::Pinned(_)), loc, g));
        let pinned = misses.iter().take_while(|(loc, ..)| matches!(loc, Location::Pinned(_))).count();
        let n = self.backing.page_bytes;
        let table_len = range_len * NKV;
        let len = table_len + 2 * misses.len();
        // Room for as many misses as there could be: the table's size counts in memory decisions,
        // which must not depend on how many frames are lent.
        cache.ensure_table(stream, table_len + 2 * demand.iter().sum::<usize>())?;
        let tslot = cache.table_stage % 2;
        cache.table_stage += 1;
        let started = Instant::now();
        let mut words = std::mem::take(&mut cache.table_scratch);
        words.clear();
        words.resize(len, 0);
        for &(logical, loc, heads) in selected {
            for (g, head) in cache.heads.iter().enumerate() {
                if heads >> g & 1 != 0 {
                    words[logical * NKV + g] = cache.address(head.index[&loc], n);
                }
            }
        }
        let stage_base = self.stages.as_ref().map(|stages| [stages[0].host_address, stages[1].host_address]);
        let mut staged: Vec<Location> = Vec::new();
        let mut batches = vec![pinned];
        for (i, &(loc, g, frame)) in misses.iter().enumerate() {
            let source = if let Location::Pinned(slot) = loc {
                self.pinned.address(slot)
            } else {
                if staged.last() != Some(&loc) {
                    if staged.len().is_multiple_of(FETCH_PAGES) && !staged.is_empty() {
                        batches.push(i);
                    }
                    staged.push(loc);
                }
                let k = staged.len() - 1;
                let base = stage_base.expect("cold pages have staging")[k / FETCH_PAGES % 2];
                base + (k % FETCH_PAGES * n) as u64
            };
            let target = cache.address(frame, n);
            debug_assert_eq!(target & 7, 0);
            words[table_len + 2 * i] = source;
            words[table_len + 2 * i + 1] = target | g as u64;
        }
        batches.push(misses.len());
        cache.table_host[tslot].as_mut_slice()?[..len].copy_from_slice(&words);
        cache.table_scratch = words;
        self.traffic.pinned_reuse_wait += started.elapsed();
        let host_cache_ms = cache_t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let launch_t0 = prof_active.then(Instant::now);
        if prof_active {
            if let Some(prof) = self.profile.as_mut() {
                prof.on_before_table_h2d(stream)?;
            }
        }
        stream.memcpy_htod(
            &HostPrefix(&mut cache.table_host[tslot], len),
            &mut cache.table_dev[tslot],
        )?;
        if prof_active {
            if let Some(prof) = self.profile.as_mut() {
                prof.on_after_table_h2d(stream)?;
            }
        }
        let table_h2d_bytes = (len * size_of::<u64>()) as u64;
        self.traffic.table_h2d += table_h2d_bytes;
        self.traffic.table_uploads += 1;
        self.traffic.skipped_cold += range_len.saturating_sub(selected.len()) as u64;
        let descs = {
            let (ptr, guard) = cache.table_dev[tslot].device_ptr(stream);
            drop(guard);
            ptr as u64 + (table_len * size_of::<u64>()) as u64
        };
        let head_bytes = (n / NKV) as u64;
        let launch = |gather: &mut dyn FnMut(GatherArgs, usize) -> Result<()>, from: usize, to: usize| {
            gather(GatherArgs::new(descs + (2 * from * size_of::<u64>()) as u64, to - from, self.regions), to - from)
        };
        let mut gather_h2d_bytes = 0u64;
        if pinned > 0 {
            launch(&mut gather, 0, pinned)?;
            // Arena slots are written once, but keep any later host write behind this read.
            for chunk in &self.pinned.chunks {
                mark_host_read(chunk, stream);
            }
            let bytes = pinned as u64 * head_bytes;
            gather_h2d_bytes += bytes;
            self.traffic.h2d += bytes;
            self.traffic.ram_read += bytes;
            self.traffic.h2d_calls += 1;
        }
        let page_words = n / size_of::<u16>();
        for (batch, pages) in staged.chunks(FETCH_PAGES).enumerate() {
            let io = &mut self.stages.as_mut().expect("cold pages have staging")[batch % 2];
            let started = Instant::now();
            let host = io.host.as_mut_slice()?;
            self.traffic.pinned_reuse_wait += started.elapsed();
            for (k, &loc) in pages.iter().enumerate() {
                self.backing.read(loc, &mut host[k * page_words..(k + 1) * page_words])?;
                match loc {
                    Location::Ram(_) => self.traffic.ram_read += n as u64,
                    Location::File(_) => self.traffic.disk_read += n as u64,
                    Location::Pinned(_) => unreachable!("gathered from the arena above"),
                }
            }
            let (from, to) = (batches[batch], batches[batch + 1]);
            launch(&mut gather, from, to)?;
            mark_host_read(&io.host, stream);
            let bytes = (to - from) as u64 * head_bytes;
            gather_h2d_bytes += bytes;
            self.traffic.h2d += bytes;
            self.traffic.h2d_calls += 1;
        }
        if matches!(victims, Victims::Lru) {
            self.decode_host_visits += 1;
            self.decode_host_hits += visit_hits;
            self.decode_host_misses += visit_misses;
            self.decode_host_h2d += gather_h2d_bytes;
        }
        if prof_active {
            let host_launch_ms = launch_t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            if let Some(prof) = self.profile.as_mut() {
                prof.on_after_gather(
                    stream,
                    host_cache_ms,
                    host_launch_ms,
                    visit_hits,
                    visit_misses,
                    pinned as u64,
                    (misses.len() - pinned) as u64,
                    table_h2d_bytes,
                    gather_h2d_bytes,
                )?;
            }
        }
        Ok(Some(&cache.table_dev[tslot]))
    }

    /// Logical entries correspond to the caller's contiguous window; holes remain zero.
    /// All readers must run on `stream` before reusing the same stage.
    pub(crate) fn fetch_batch(
        &mut self,
        stream: &Arc<Stream>,
        places: &[Option<Location>],
        stage: usize,
    ) -> Result<&Buffer<u64>> {
        self.deactivate_gpu_cache(stream)?;
        assert!(!places.is_empty() && places.len() <= FETCH_PAGES);
        let io = &mut self.stages.as_mut().expect("cold pages have staging")[stage];
        let n = self.backing.page_bytes;
        let (base, access) = io.payload.device_ptr(stream);
        drop(access);
        let started = Instant::now();
        let pointers = io.host_table.as_mut_slice()?;
        let words = io.host.as_mut_slice()?;
        self.traffic.pinned_reuse_wait += started.elapsed();
        let mut packed = 0;
        let mut from_arena = Vec::new();
        let count = fill_batch(places, pointers, words, base as u64, n, |place, dest| {
            match place {
                Location::Pinned(slot) => from_arena.push((slot, packed)),
                Location::File(_) => self.traffic.disk_read += n as u64,
                Location::Ram(_) => {}
            }
            if !matches!(place, Location::File(_)) {
                self.traffic.ram_read += n as u64;
            }
            if !matches!(place, Location::Pinned(_)) {
                self.backing.read(place, dest)?;
            }
            packed += 1;
            Ok(())
        })?;
        self.traffic.skipped_cold += (places.len() - count) as u64;
        let page_words = n / size_of::<u16>();
        if count > from_arena.len() {
            // Arena pages overwrite their slots of this staged copy below, in stream order.
            stream.memcpy_htod(&HostPrefix(&mut io.host, count * page_words), &mut io.payload)?;
            self.traffic.h2d += ((count - from_arena.len()) * n) as u64;
            self.traffic.h2d_calls += 1;
        }
        for (slot, index) in from_arena {
            let (chunk, range) = self.pinned.place(slot);
            stream.memcpy_htod(
                &HostRange(chunk, range),
                &mut io.payload.slice_mut(index * page_words..(index + 1) * page_words),
            )?;
            self.traffic.h2d += n as u64;
            self.traffic.h2d_calls += 1;
        }
        stream.memcpy_htod(&HostPrefix(&mut io.host_table, places.len()), &mut io.table)?;
        self.traffic.table_h2d += (places.len() * size_of::<u64>()) as u64;
        self.traffic.table_uploads += 1;
        Ok(&io.table)
    }
}

fn fill_batch(
    places: &[Option<Location>],
    pointers: &mut [u64],
    out: &mut [u16],
    base: u64,
    page_bytes: usize,
    mut read: impl FnMut(Location, &mut [u16]) -> Result<()>,
) -> Result<usize> {
    let words = page_bytes / size_of::<u16>();
    let mut packed = 0;
    for (&entry, pointer) in places.iter().zip(&mut pointers[..places.len()]) {
        *pointer = if let Some(place) = entry {
            let start = packed * words;
            read(place, &mut out[start..start + words])?;
            packed += 1;
            base + (start * size_of::<u16>()) as u64
        } else {
            0
        };
    }
    Ok(packed)
}

/// Which cached heads a miss evicts first. Empty frames always go first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Victims {
    /// Probation frames (hits <= 1) most recently used first, so the eight visits' cyclic
    /// prefill sweeps don't flush each other, then hot frames by frequency and age.
    ScanResistant,
    /// Least recently used first. Decode reuses ~35 % of a head's pages at the next token, and
    /// MRU probation evicted exactly those: a 322K decode trace replayed at 61 % hits per head
    /// with `ScanResistant` and 89 % with LRU (Belady's bound: 95 %).
    Lru,
}

fn victim_key(victims: Victims, slot: Option<Location>, used_at: u64, hits: u32) -> (u8, u32, u64) {
    match (slot, victims) {
        (None, _) => (0, 0, 0),
        (Some(_), Victims::Lru) => (1, 0, used_at),
        (Some(_), Victims::ScanResistant) if hits <= 1 => (1, hits, u64::MAX - used_at),
        (Some(_), Victims::ScanResistant) => (2, hits, used_at),
    }
}

/// The cache slots `missing` misses evict, in order. Assigning a victim only takes that slot out
/// of the candidates (it is stamped `now`), so ranking the candidates once by (key, slot) picks
/// exactly what a fresh min-scan per miss would, without an O(capacity) scan per missed page.
fn rank_victims(
    victims: Victims,
    slots: &[Option<Location>],
    used_at: &[u64],
    hits: &[u32],
    now: u64,
    missing: usize,
) -> Vec<usize> {
    if missing == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<_> = (0..slots.len())
        .filter(|&i| used_at[i] != now)
        .map(|i| (victim_key(victims, slots[i], used_at[i], hits[i]), i))
        .collect();
    if missing < ranked.len() {
        ranked.select_nth_unstable(missing);
        ranked.truncate(missing);
    }
    ranked.sort_unstable();
    ranked.into_iter().map(|(_, slot)| slot).collect()
}

#[test]
fn ranked_victims_match_per_miss_scans() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    for trial in 0..400 {
        let victims = if trial % 2 == 0 { Victims::ScanResistant } else { Victims::Lru };
        let cap = 1 + next(300) as usize;
        let now = 50 + next(50);
        let mut slots: Vec<_> = (0..cap)
            .map(|i| (next(5) != 0).then_some(Location::Ram(i as u64)))
            .collect();
        let mut used_at: Vec<_> = (0..cap).map(|_| if next(6) == 0 { now } else { next(now) }).collect();
        let mut hits: Vec<_> = (0..cap).map(|_| next(5) as u32).collect();
        let free = used_at.iter().filter(|&&t| t != now).count();
        let missing = next(free as u64 + 1) as usize;
        let ranked = rank_victims(victims, &slots, &used_at, &hits, now, missing);
        for (k, &got) in ranked.iter().enumerate() {
            let want = (0..cap)
                .filter(|&i| used_at[i] != now)
                .min_by_key(|&i| victim_key(victims, slots[i], used_at[i], hits[i]))
                .unwrap();
            assert_eq!(got, want, "trial {trial}, miss {k}");
            slots[want] = Some(Location::Ram(u64::MAX - k as u64));
            used_at[want] = now;
            hits[want] = 0;
        }
        assert_eq!(ranked.len(), missing);
    }
}

#[test]
fn recency_list_matches_ranked_lru() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let mut head = HeadCache::new(40);
    for now in 1..2000u64 {
        if now % 500 == 0 {
            head.resize(head.slots.len() + 7);
        }
        let cap = head.slots.len();
        // Hits on a few cached frames, then misses into ranked victims, as fetch_cached_range does.
        for _ in 0..next(6) {
            let frame = next(cap as u64) as usize;
            if head.slots[frame].is_some() {
                head.touch(frame, now);
            }
        }
        let free = head.used_at.iter().filter(|&&t| t != now).count();
        let missing = next(free.min(12) as u64 + 1) as usize;
        let want = rank_victims(Victims::Lru, &head.slots, &head.used_at, &head.hits, now, missing);
        let got = head.lru_victims(now, missing);
        // Frames used in the same call tie on age; the list keeps them in touch order.
        let age = |frames: &[usize]| -> Vec<_> {
            frames.iter().map(|&f| (head.slots[f].is_some(), head.used_at[f])).collect()
        };
        assert_eq!(age(&got), age(&want), "tick {now}");
        for (k, frame) in got.into_iter().enumerate() {
            head.slots[frame] = Some(Location::Ram(now * 64 + k as u64));
            head.touch(frame, now);
        }
    }
}

#[test]
fn a_loan_counts_until_it_is_popped_or_dropped() {
    let total = Arc::new(AtomicUsize::new(0));
    let lend = |pages: &[usize]| {
        let mut lent = Lent { segments: Vec::new(), page_bytes: 10, total: Arc::clone(&total) };
        pages.iter().for_each(|&pages| lent.push(pages));
        lent
    };
    let mut a = lend(&[300, 256]);
    let b = lend(&[400]);
    assert_eq!(total.load(Ordering::Relaxed), 9560);
    assert_eq!((a.pop(), a.pages()), (Some(256), 300));
    a.push(256);
    a.pop_oldest();
    assert_eq!((a.pages(), total.load(Ordering::Relaxed)), (256, 6560));
    a.pop_oldest();
    a.push(300);
    drop(b);
    assert_eq!(total.load(Ordering::Relaxed), 3000);
    assert_eq!((a.pop(), a.pop()), (Some(300), None));
    drop(a);
    assert_eq!(total.load(Ordering::Relaxed), 0);
}

#[test]
fn truncated_head_cache_keeps_recency_order_and_index() {
    let walk = |head: &HeadCache| -> (Vec<u32>, Vec<u32>) {
        let (mut forward, mut backward) = (Vec::new(), Vec::new());
        let mut frame = head.lru;
        while frame != NIL {
            forward.push(frame);
            frame = head.next[frame as usize];
        }
        let mut frame = head.mru;
        while frame != NIL {
            backward.push(frame);
            frame = head.prev[frame as usize];
        }
        backward.reverse();
        (forward, backward)
    };
    let mut head = HeadCache::new(12);
    // Frames 9, 10 and 11 stay empty; the rest hold pages, used in a scrambled order.
    for (now, frame) in [3usize, 7, 0, 5, 8, 1, 6, 2, 4, 7, 0].into_iter().enumerate() {
        let place = Location::Ram(100 + frame as u64);
        if head.slots[frame].replace(place).is_none() {
            head.index.insert(place, frame);
        }
        head.touch(frame, now as u64 + 1);
    }
    let (before, _) = walk(&head);
    head.truncate(5);
    let (forward, backward) = walk(&head);
    let kept: Vec<u32> = before.into_iter().filter(|&frame| frame < 5).collect();
    assert_eq!(forward, kept);
    assert_eq!(backward, kept);
    assert_eq!(head.slots.len(), 5);
    assert_eq!(head.index.len(), 5);
    for (&place, &frame) in &head.index {
        assert!(frame < 5);
        assert_eq!(head.slots[frame], Some(place));
    }
    assert_eq!(head.lru_victims(100, 5), kept.iter().map(|&f| f as usize).collect::<Vec<_>>());
    // Growing again adds empty frames in front, as after a fresh allocation.
    head.resize(7);
    assert_eq!(head.lru_victims(100, 2), vec![5, 6]);
    head.truncate(9);
    assert_eq!(head.slots.len(), 7);
}

#[test]
fn sparse_batch_compacts_payload_and_clears_holes_on_stage_reuse() -> Result<()> {
    use Location::Ram;
    let mut table = [u64::MAX; FETCH_PAGES];
    let mut data = [0xffff; FETCH_PAGES * 4];
    let fill = |place, out: &mut [u16]| -> Result<()> {
        let Ram(value) = place else {
            panic!("wrong tier")
        };
        out.fill(value as u16);
        Ok(())
    };
    let places = [None, Some(Ram(0x1234)), None, Some(Ram(0xabcd))];
    assert_eq!(
        fill_batch(&places, &mut table, &mut data, 1024, 8, fill)?,
        2
    );
    assert_eq!(&table[..4], &[0, 1024, 0, 1032]);
    assert_eq!(
        &data[..12],
        &[
            0x1234, 0x1234, 0x1234, 0x1234, 0xabcd, 0xabcd, 0xabcd, 0xabcd, 0xffff, 0xffff, 0xffff,
            0xffff
        ]
    );
    let places = [Some(Ram(7)), None];
    assert_eq!(
        fill_batch(&places, &mut table, &mut data, 1024, 8, fill)?,
        1
    );
    assert_eq!(&table[..2], &[1024, 0]);
    assert_eq!(&data[..4], &[7; 4]);
    assert_eq!(
        fill_batch(
            &[None; FETCH_PAGES],
            &mut table,
            &mut data,
            1024,
            8,
            |_, _| panic!("read a hole")
        )?,
        0
    );
    assert_eq!(table, [0; FETCH_PAGES]);
    Ok(())
}

// Spilled and fetched pages must hold the bytes their queued copy moved, even when the
// stream is still busy with earlier work: the pinned staging buffers are reused right away.
#[cfg(any(feature = "rocm", feature = "cuda"))]
#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn staging_reuse_waits_for_queued_copies() -> Result<()> {
    const WORDS: usize = 8192;
    const PAGES: usize = 100;
    let pattern = |page: usize| -> Vec<u16> {
        (0..WORDS)
            .map(|word| (page as u16).wrapping_mul(40_503) ^ (word as u16).wrapping_mul(2_654) ^ 0x5a5a)
            .collect()
    };
    use crate::driver::{LaunchConfig, PushKernelArg};
    let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
    let stream = ctx.new_stream()?;
    let module = crate::driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let gather_heads = module.load_function(crate::model::kernel::KernelId::WhtGatherHeads.name())?;
    let params: Buffer<f32> = stream.alloc_zeros(16)?;
    let arena: Buffer<f32> = stream.alloc_zeros(16)?;
    let null = 0u64;
    let gather = |args: GatherArgs, count: usize| -> Result<()> {
        let packed = crate::model::abi::ArgPack::new(&[args]);
        let mut builder = stream.launch_builder(&gather_heads);
        builder.arg(&null).arg(&params).arg(&arena).arg(&null).arg(&null).arg(&null).arg(&packed);
        let grid = (count as u32, 4, 1);
        unsafe { builder.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        Ok(())
    };
    let busy_src: Buffer<u8> = stream.alloc_zeros(128 << 20)?;
    let mut busy_dst: Buffer<u8> = stream.alloc_zeros(128 << 20)?;
    let mut busy = |copies: usize| -> Result<()> {
        for _ in 0..copies {
            stream.memcpy_dtod(&busy_src, &mut busy_dst)?;
        }
        Ok(())
    };
    let bytes = (2 * PAGES * WORDS * size_of::<u16>()) as u64;
    let sources = (0..PAGES)
        .map(|page| stream.clone_htod(&pattern(page)))
        .collect::<std::result::Result<Vec<Buffer<u16>>, _>>()?;
    stream.synchronize()?;
    let mut page: Buffer<u16> = stream.alloc_zeros(WORDS)?;
    // Both the page-locked arena and the pageable RAM tier behind its staging buffers.
    for pinned in [true, false] {
        let backing = || {
            let mut cold = Cold::new(Backing::new(WORDS * size_of::<u16>(), bytes, bytes, None));
            cold.pinned.gate.disabled = !pinned;
            cold
        };
        let tier = if pinned { "pinned" } else { "pageable" };

        // Device -> host: each page is written on the device behind queued work, then spilled.
        let mut cold = backing();
        let mut spilled = Vec::new();
        for source in &sources {
            busy(2)?;
            stream.memcpy_dtod(source, &mut page)?;
            spilled.push(cold.spill(&stream, &page, |_| Ok(()))?);
        }
        stream.synchronize()?;
        let stale = spilled
            .iter()
            .enumerate()
            .filter(|&(index, &place)| cold.read_page(place).unwrap() != pattern(index))
            .count();
        assert!(spilled.iter().all(|place| matches!(place, Location::Pinned(_)) == pinned));
        assert_eq!(stale, 0, "{stale} of {PAGES} spilled {tier} pages hold another page's bytes");

        // Host -> device: one cached fetch with more misses than the two staging buffers hold.
        let mut cold = backing().with_cache_reserve(128);
        let places = (0..PAGES)
            .map(|index| cold.spill_host(&stream, &pattern(index), |_| Ok(())))
            .collect::<Result<Vec<_>>>()?;
        let selected: Vec<_> = places.iter().enumerate().map(|(i, &place)| (i, place, 0xff)).collect();
        busy(16)?;
        assert!(cold.fetch_cached_range(&stream, PAGES, &selected, Victims::Lru, gather)?.is_some());
        let cache = cold.cache.as_ref().expect("128-page cold cache");
        let pool = stream.clone_dtoh(&cache.pool)?;
        stream.synchronize()?;
        // Until `with_regions`, head g owns the g-th eighth of the page.
        let share = WORDS / NKV;
        let stale = places
            .iter()
            .enumerate()
            .filter(|&(index, place)| {
                cache.heads.iter().enumerate().any(|(g, head)| {
                    let at = head.index[place] * WORDS + g * share;
                    pool[at..at + share] != pattern(index)[g * share..(g + 1) * share]
                })
            })
            .count();
        assert_eq!(stale, 0, "{stale} of {PAGES} fetched {tier} pages hold another page's bytes");
    }
    Ok(())
}

// A shrunk cache forgets the pages of its dropped segment and fetches them again into the
// frames it keeps, while pages in kept frames stay cached.
#[cfg(any(feature = "rocm", feature = "cuda"))]
#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn shrunk_cache_refetches_pages_of_its_dropped_segment() -> Result<()> {
    const WORDS: usize = 8192;
    const PAGES: usize = 120;
    let pattern = |page: usize| -> Vec<u16> {
        (0..WORDS)
            .map(|word| (page as u16).wrapping_mul(31_337) ^ (word as u16).wrapping_mul(7_919) ^ 0xa5a5)
            .collect()
    };
    use crate::driver::{LaunchConfig, PushKernelArg};
    let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
    let stream = ctx.new_stream()?;
    let module = crate::driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let gather_heads = module.load_function(crate::model::kernel::KernelId::WhtGatherHeads.name())?;
    let params: Buffer<f32> = stream.alloc_zeros(16)?;
    let arena: Buffer<f32> = stream.alloc_zeros(16)?;
    let null = 0u64;
    let gather = |args: GatherArgs, count: usize| -> Result<()> {
        let packed = crate::model::abi::ArgPack::new(&[args]);
        let mut builder = stream.launch_builder(&gather_heads);
        builder.arg(&null).arg(&params).arg(&arena).arg(&null).arg(&null).arg(&null).arg(&packed);
        let grid = (count as u32, 4, 1);
        unsafe { builder.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        Ok(())
    };
    let bytes = (2 * PAGES * WORDS * size_of::<u16>()) as u64;
    let mut cold = Cold::new(Backing::new(WORDS * size_of::<u16>(), bytes, bytes, None)).with_cache_reserve(64);
    let places = (0..PAGES)
        .map(|index| cold.spill_host(&stream, &pattern(index), |_| Ok(())))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(cold.shrink_cache(&stream)?, 0, "the first pool is never given back");
    assert!(cold.cache.as_mut().expect("64-page cold cache").grow(&stream, 64, WORDS)?);
    assert_eq!(cold.cache_pages(), 128);
    let select = |range: std::ops::Range<usize>| -> Vec<_> { range.map(|i| (i, places[i], 0xffu8)).collect() };
    // Growth puts the segment's empty frames at the front of the recency list, so 100 pages
    // fill its 64 frames first and then 36 of the first pool's frames.
    assert!(cold.fetch_cached_range(&stream, PAGES, &select(0..100), Victims::Lru, gather)?.is_some());
    let in_segment: Vec<usize> = (0..100)
        .filter(|&i| cold.cache.as_ref().unwrap().heads[0].index[&places[i]] >= 64)
        .collect();
    assert_eq!(in_segment.len(), 64);

    assert_eq!(cold.shrink_cache(&stream)?, 64 * WORDS * size_of::<u16>());
    assert_eq!(cold.cache_pages(), 64);
    let cache = cold.cache.as_ref().unwrap();
    for head in &cache.heads {
        assert_eq!(head.slots.len(), 64);
        assert!(head.index.values().all(|&frame| frame < 64));
        assert!(in_segment.iter().all(|&i| !head.index.contains_key(&places[i])));
    }

    // The dropped pages miss and come back into kept frames; pages still cached hit.
    let again: Vec<usize> = in_segment.iter().copied().take(20).chain((0..100).filter(|i| !in_segment.contains(i)).take(30)).collect();
    let selected: Vec<_> = again.iter().map(|&i| (i, places[i], 0xffu8)).collect();
    let misses = cold.traffic.cache_misses;
    assert!(cold.fetch_cached_range(&stream, PAGES, &selected, Victims::Lru, gather)?.is_some());
    assert_eq!(cold.traffic.cache_misses - misses, 20 * NKV as u64);
    let cache = cold.cache.as_ref().unwrap();
    let pool = stream.clone_dtoh(&cache.pool)?;
    stream.synchronize()?;
    let share = WORDS / NKV;
    let stale = again
        .iter()
        .filter(|&&index| {
            cache.heads.iter().enumerate().any(|(g, head)| {
                let at = head.index[&places[index]] * WORDS + g * share;
                pool[at..at + share] != pattern(index)[g * share..(g + 1) * share]
            })
        })
        .count();
    assert_eq!(stale, 0, "{stale} of {} pages hold another page's bytes after the shrink", again.len());
    Ok(())
}

#[test]
fn backing_moves_from_ram_to_private_file_without_reencoding() -> Result<()> {
    let dir = std::env::temp_dir();
    let mut store = Backing::new(8, 8, 16, Some(dir));
    let mut receipts = Vec::new();
    for input in [
        [0xffff, 0x7e00, 0xa111, 0xbb33],
        [0xad01, 0x4321, 0x9012, 0x0987],
        [0, 1, 2, 3],
    ] {
        store.reserve(0)?;
        receipts.push((store.append(&input)?, input));
    }
    assert!(matches!(receipts[0].0, Location::Ram(0)));
    assert!(matches!(receipts[1].0, Location::File(0)));
    assert!(matches!(receipts[2].0, Location::File(8)));
    assert!(store.reserve(0).is_err());
    assert_eq!(store.bytes(), [8, 16]);
    for (place, input) in receipts.into_iter().rev() {
        let mut words = [0; 4];
        store.read(place, &mut words)?;
        assert_eq!(words, input);
    }
    Ok(())
}

#[cfg(test)]
struct ClockRef {
    cap: usize,
    page_to_frame: Vec<u16>,
    frame_slot: Vec<u32>,
    frame_meta: Vec<u32>,
    hand: usize,
    epoch: u32,
}

#[cfg(test)]
impl ClockRef {
    fn new(cap: usize, slots: usize) -> Self {
        Self {
            cap,
            page_to_frame: vec![0; slots],
            frame_slot: vec![0; cap],
            frame_meta: vec![0; cap],
            hand: 0,
            epoch: 0,
        }
    }

    fn grow(&mut self, new_cap: usize) {
        let old = self.cap;
        self.frame_slot.resize(new_cap, 0);
        self.frame_meta.resize(new_cap, 0);
        self.cap = new_cap;
        self.hand = old;
    }

    fn shrink(&mut self, new_cap: usize) {
        if new_cap >= self.cap {
            return;
        }
        for frame in new_cap..self.cap {
            let entry = self.frame_slot[frame];
            if entry != 0 {
                let pslot = (entry - 1) as usize;
                if pslot < self.page_to_frame.len() {
                    self.page_to_frame[pslot] = 0;
                }
            }
        }
        self.frame_slot.truncate(new_cap);
        self.frame_meta.truncate(new_cap);
        self.cap = new_cap;
        if self.hand >= new_cap {
            self.hand = 0;
        }
    }

    fn visit(&mut self, selected: &[usize]) -> (u64, u64, Vec<usize>) {
        self.epoch += 1;
        let epoch = self.epoch;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut is_miss = vec![false; selected.len()];
        let mut out_frames = vec![0usize; selected.len()];
        for (i, &pslot) in selected.iter().enumerate() {
            let entry = self.page_to_frame[pslot];
            if entry != 0 {
                let frame = (entry - 1) as usize;
                self.frame_meta[frame] = 0x8000_0000 | epoch;
                out_frames[i] = frame;
                hits += 1;
            } else {
                is_miss[i] = true;
                misses += 1;
            }
        }
        for (i, &pslot) in selected.iter().enumerate() {
            if !is_miss[i] {
                continue;
            }
            loop {
                let meta = self.frame_meta[self.hand];
                let busy = (meta & 0x7FFF_FFFF) == epoch;
                let r = (meta & 0x8000_0000) != 0;
                if !busy && !r {
                    break;
                }
                if r {
                    self.frame_meta[self.hand] = meta & 0x7FFF_FFFF;
                }
                self.hand = (self.hand + 1) % self.cap;
            }
            let victim = self.hand;
            self.hand = (victim + 1) % self.cap;
            let old_entry = self.frame_slot[victim];
            if old_entry != 0 {
                self.page_to_frame[(old_entry - 1) as usize] = 0;
            }
            self.frame_slot[victim] = (pslot + 1) as u32;
            self.frame_meta[victim] = epoch;
            self.page_to_frame[pslot] = (victim + 1) as u16;
            out_frames[i] = victim;
        }
        (hits, misses, out_frames)
    }
}

#[test]
fn clock_bookkeeping_second_chance_and_visit_pinning() {
    let mut clk = ClockRef::new(4, 16);
    // Cold fill into frames 0, 1, 2, 3.
    let (h, m, f) = clk.visit(&[10, 11, 12, 13]);
    assert_eq!((h, m), (0, 4));
    assert_eq!(f, vec![0, 1, 2, 3]);
    assert_eq!(clk.hand, 0);

    // Hit on 10 (frame 0) and 12 (frame 2) sets their ref bits, plus miss on 14.
    // Hand starts at 0: skips frame 0 (ref=1 -> clears ref), takes frame 1 (ref=0)!
    let (h, m, f) = clk.visit(&[10, 12, 14]);
    assert_eq!((h, m), (2, 1));
    assert_eq!(f, vec![0, 2, 1]);
    assert_eq!(clk.page_to_frame[11], 0);
    assert_eq!(clk.page_to_frame[14], 2);
    assert_eq!(clk.hand, 2);

    // Next visit hits frame 3 (ref=1, epoch-pinned) and misses on 15 & 9.
    // Hand at 2: skips frame 2 (pinned in this visit! ref cleared), skips frame 3 (pinned!),
    // takes frame 0 (not pinned, ref was cleared earlier), then advances past 1 -> takes 1?
    // Wait: frame 1 had ref=0 and was NOT used in this visit, so 9 takes frame 1!
    let (h, m, f) = clk.visit(&[12, 13, 15, 9]);
    assert_eq!((h, m), (2, 2));
    assert_eq!(f, vec![2, 3, 0, 1]);
    // Both 12 and 13 stayed resident (neither was evicted by 15 or 9).
    assert_ne!(clk.page_to_frame[12], 0);
    assert_ne!(clk.page_to_frame[13], 0);
}

#[test]
fn clock_grow_fills_new_frames_first_and_shrink_invalidates_dropped() {
    let mut clk = ClockRef::new(4, 16);
    let _ = clk.visit(&[0, 1, 2, 3]);
    // Grow from 4 to 8: hand jumps to 4, so next 4 misses fill frames 4..8 first.
    clk.grow(8);
    assert_eq!(clk.hand, 4);
    let (h, m, f) = clk.visit(&[4, 5, 6, 7]);
    assert_eq!((h, m), (0, 4));
    assert_eq!(f, vec![4, 5, 6, 7]);
    // All 8 slots 0..8 are now cached simultaneously!
    for p in 0..8usize {
        assert_eq!(clk.page_to_frame[p], (p + 1) as u16);
    }
    // Set hand into the dropped region to test wrap on shrink.
    clk.hand = 6;
    clk.shrink(4);
    assert_eq!(clk.hand, 0);
    for p in 0..4usize {
        assert_eq!(clk.page_to_frame[p], (p + 1) as u16);
    }
    for p in 4..8usize {
        assert_eq!(clk.page_to_frame[p], 0);
    }
    // Visiting [4, 5, 0, 1] hits 0 and 1, misses 4 and 5 (refetched into 2 and 3).
    let (h, m, f) = clk.visit(&[4, 5, 0, 1]);
    assert_eq!((h, m), (2, 2));
    assert_ne!(clk.page_to_frame[4], 0);
    assert_ne!(clk.page_to_frame[5], 0);
    assert_eq!(f[2], 0);
    assert_eq!(f[3], 1);
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn gpu_clock_cache_matches_reference_and_handles_grow_shrink() -> Result<()> {
    use crate::cache::paged_attention::PagedArgs;
    use crate::driver::{LaunchConfig, PushKernelArg};
    use crate::model::abi::ArgPack;
    use crate::model::kernel::KernelId;
    const WORDS: usize = 8192;
    const PAGES: usize = 512;
    const TOP: usize = 24;
    let pattern = |page: usize| -> Vec<u16> {
        (0..WORDS)
            .map(|word| (page as u16).wrapping_mul(31_337) ^ (word as u16).wrapping_mul(7_919) ^ 0xa5a5)
            .collect()
    };
    let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
    let stream = ctx.new_stream()?;
    let module = crate::driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let lookup_fn = module.load_function(KernelId::WhtCacheLookup.name())?;
    let gather_ind_fn = module.load_function(KernelId::WhtGatherHeadsIndirect.name())?;
    let gather_fn = module.load_function(KernelId::WhtGatherHeads.name())?;
    let params: Buffer<f32> = stream.alloc_zeros(16)?;
    let arena: Buffer<f32> = stream.alloc_zeros(16)?;
    let null = 0u64;

    let launch_gpu = |lookup_args: super::CacheLookupArgs, gather_args: super::GatherIndirectArgs, grid_x: u32| -> Result<()> {
        let p_lookup = ArgPack::new(&[lookup_args]);
        let mut b1 = stream.launch_builder(&lookup_fn);
        b1.arg(&null).arg(&params).arg(&arena).arg(&null).arg(&null).arg(&null).arg(&p_lookup);
        unsafe { b1.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        let p_gather = ArgPack::new(&[gather_args]);
        let mut b2 = stream.launch_builder(&gather_ind_fn);
        b2.arg(&null).arg(&params).arg(&arena).arg(&null).arg(&null).arg(&null).arg(&p_gather);
        unsafe { b2.launch(LaunchConfig { grid_dim: (grid_x, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        Ok(())
    };
    let launch_gather = |args: GatherArgs, count: usize| -> Result<()> {
        let packed = ArgPack::new(&[args]);
        let mut builder = stream.launch_builder(&gather_fn);
        builder.arg(&null).arg(&params).arg(&arena).arg(&null).arg(&null).arg(&null).arg(&packed);
        unsafe { builder.launch(LaunchConfig { grid_dim: (count as u32, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        Ok(())
    };

    let bytes = (2 * PAGES * WORDS * size_of::<u16>()) as u64;
    let mut cold = Cold::new(Backing::new(WORDS * size_of::<u16>(), bytes, bytes, None))
        .with_cache_reserve(256);
    let places = (0..PAGES)
        .map(|index| cold.spill_host(&stream, &pattern(index), |_| Ok(())))
        .collect::<Result<Vec<_>>>()?;
    assert!(places.iter().all(|p| matches!(p, Location::Pinned(_))));
    let visit_pages: Vec<super::Page> = places.iter().map(|&p| super::Page::Backed(p)).collect();

    let far = PAGES;
    let mask_words = far.div_ceil(32);
    let work: Buffer<u32> = stream.alloc_zeros(NKV * (far + mask_words))?;
    let work_addr = work.device_ptr(&stream).0 as u64;
    let sparse = super::SparseArgs {
        base: super::WhtArgs {
            chunk: PagedArgs::new(crate::model::abi::AttnArgs::default(), 0, 0, &[1.0]),
            visit: 0,
            mode: super::Mode::Kv4,
            page_start: 0,
            valid_rows: 0,
            first_row: 0,
            row_count: 0,
            v2: 0,
            mu: [0, 0],
        },
        summary: [0, 0],
        work: super::wide_u64(work_addr),
        pins: [0, 0],
        counters: [0, 0],
        style: 1,
        far: far as u32,
        top: TOP as u32,
        words: mask_words as u32,
        masks: [0, 0],
        km: [0, 0],
    };

    let share = WORDS / NKV;
    let verify_visit = |cold: &mut Cold, refs: &mut [ClockRef; NKV], per_head: &[Vec<usize>; NKV]| -> Result<()> {
        let mut host_work = vec![0u32; NKV * (far + mask_words)];
        for (g, list) in per_head.iter().enumerate() {
            let base = g * (far + mask_words) + far;
            for &logical in list {
                host_work[base + logical / 32] |= 1u32 << (logical % 32);
            }
        }
        let mut work_mut = unsafe { crate::driver::upgrade_ptr::<u32>(&stream, work_addr, host_work.len())? };
        stream.memcpy_htod(&host_work, &mut work_mut)?;
        crate::driver::leak_slice(work_mut);

        let hits_before = cold.traffic.cache_hits;
        let misses_before = cold.traffic.cache_misses;
        let table = cold
            .fetch_cached_gpu(&stream, 0, &visit_pages, PAGES, &sparse, launch_gpu)?
            .expect("gpu cache active");
        let table_host = stream.clone_dtoh(table)?;
        cold.sync_gpu_stats(&stream)?;

        let mut want_hits = 0u64;
        let mut want_misses = 0u64;
        let mut want_frames = Vec::with_capacity(NKV);
        for g in 0..NKV {
            let (h, m, frames) = refs[g].visit(&per_head[g]);
            want_hits += h;
            want_misses += m;
            want_frames.push(frames);
        }
        assert_eq!(cold.traffic.cache_hits - hits_before, want_hits);
        assert_eq!(cold.traffic.cache_misses - misses_before, want_misses);

        let cache = cold.cache.as_ref().unwrap();
        let page_bytes = WORDS * size_of::<u16>();
        let mut seg_pools = vec![stream.clone_dtoh(&cache.pool)?];
        for seg in &cache.segments {
            seg_pools.push(stream.clone_dtoh(seg.pool.buffer())?);
        }
        stream.synchronize()?;

        for g in 0..NKV {
            for (i, &logical) in per_head[g].iter().enumerate() {
                let got_addr = table_host[logical * NKV + g];
                let expected_frame = want_frames[g][i];
                let expected_addr = cache.address(expected_frame, page_bytes);
                assert_eq!(got_addr, expected_addr, "head {g} page {logical}");
                let (seg_idx, first) = match cache.segments.iter().enumerate().rev().find(|(_, s)| s.first <= expected_frame) {
                    Some((idx, s)) => (idx + 1, s.first),
                    None => (0, 0),
                };
                let at = (expected_frame - first) * WORDS + g * share;
                assert_eq!(
                    &seg_pools[seg_idx][at..at + share],
                    &pattern(logical)[g * share..(g + 1) * share],
                    "stale bytes head {g} page {logical}"
                );
            }
        }
        Ok(())
    };

    let mut refs: [ClockRef; NKV] = std::array::from_fn(|_| ClockRef::new(256, PAGES));
    // Phase 1: fill initial 256-frame pool and trigger evictions (350 distinct pages > 256).
    for step in 0..20usize {
        let per_head: [Vec<usize>; NKV] = std::array::from_fn(|g| {
            let mut v: Vec<usize> = (0..20).map(|k| (step * 17 + g * 7 + k * 3) % 350).collect();
            v.sort_unstable();
            v.dedup();
            v
        });
        verify_visit(&mut cold, &mut refs, &per_head)?;
    }

    // Phase 2: grow 256 -> 512, verify new frames 256..512 fill first.
    cold.grow_cache(&stream, 256 * WORDS * size_of::<u16>(), None)?;
    assert_eq!(cold.cache_pages(), 512);
    for r in &mut refs {
        r.grow(512);
    }
    for step in 0..8usize {
        let per_head: [Vec<usize>; NKV] = std::array::from_fn(|g| {
            let mut v: Vec<usize> = (0..24).map(|k| (350 + step * 19 + g * 5 + k) % PAGES).collect();
            v.sort_unstable();
            v.dedup();
            v
        });
        verify_visit(&mut cold, &mut refs, &per_head)?;
    }

    // Phase 3: shrink 512 -> 256, verify dropped frames invalidate and kept frames hit.
    assert_eq!(cold.shrink_cache(&stream)?, 256 * WORDS * size_of::<u16>());
    assert_eq!(cold.cache_pages(), 256);
    for r in &mut refs {
        r.shrink(256);
    }
    for step in 0..6usize {
        let per_head: [Vec<usize>; NKV] = std::array::from_fn(|g| {
            let mut v: Vec<usize> = (0..24).map(|k| (350 + step * 11 + g * 3 + k) % PAGES).collect();
            v.sort_unstable();
            v.dedup();
            v
        });
        verify_visit(&mut cold, &mut refs, &per_head)?;
    }

    // Phase 4: GPU -> host -> GPU transition preserves host-cached frames and exact bytes.
    let host_sel: Vec<_> = (0..16).map(|i| (i, places[i], 0xffu8)).collect();
    assert!(cold.fetch_cached_range(&stream, PAGES, &host_sel, Victims::Lru, launch_gather)?.is_some());
    assert!(!cold.gpu_active);
    let mut seeded_refs: [ClockRef; NKV] = {
        let cache = cold.cache.as_ref().unwrap();
        std::array::from_fn(|g| {
            let mut r = ClockRef::new(256, PAGES);
            let mut first_empty = None;
            for (frame, &slot_opt) in cache.heads[g].slots[..256].iter().enumerate() {
                if let Some(Location::Pinned(pslot)) = slot_opt {
                    r.frame_slot[frame] = (pslot + 1) as u32;
                    r.page_to_frame[pslot as usize] = (frame + 1) as u16;
                } else if first_empty.is_none() {
                    first_empty = Some(frame);
                }
            }
            r.hand = first_empty.unwrap_or(0);
            r
        })
    };
    let per_head: [Vec<usize>; NKV] = std::array::from_fn(|_| (0..24).collect());
    let hits_before = cold.traffic.cache_hits;
    let misses_before = cold.traffic.cache_misses;
    verify_visit(&mut cold, &mut seeded_refs, &per_head)?;
    assert_eq!(cold.traffic.cache_hits - hits_before, 16 * NKV as u64);
    assert_eq!(cold.traffic.cache_misses - misses_before, 8 * NKV as u64);
    assert!(cold.gpu_active);

    // Phase 5: lent growth is counted, but only becomes frames when it is taken back.
    let bytes = 256 * WORDS * size_of::<u16>();
    let total = Arc::new(AtomicUsize::new(0));
    let used = cold.workspace()[0];
    for take_back in [false, true] {
        let page_bytes = WORDS * size_of::<u16>();
        cold.lent = Some(Lent { segments: Vec::new(), page_bytes, total: Arc::clone(&total) });
        cold.grow_cache(&stream, bytes, None)?;
        assert_eq!((cold.cache_pages(), cold.lent_bytes()), (256, bytes));
        assert_eq!((cold.workspace()[0], total.load(Ordering::Relaxed)), (used + bytes, bytes));
        if take_back {
            cold.reclaim_lent(&stream)?;
        } else {
            assert_eq!(cold.shrink_cache(&stream)?, bytes);
        }
        assert!(cold.lent.is_none() && total.load(Ordering::Relaxed) == 0);
    }
    assert_eq!((cold.cache_pages(), cold.workspace()[0]), (512, used + bytes));
    for r in &mut seeded_refs {
        r.grow(512);
    }
    for step in 0..8usize {
        let per_head: [Vec<usize>; NKV] =
            std::array::from_fn(|g| (0..24).map(|k| 300 + step * 19 + g * 5 + k).collect());
        verify_visit(&mut cold, &mut seeded_refs, &per_head)?;
    }
    Ok(())
}

#[test]
fn pinned_headroom_parsing_and_retry_gate() {
    assert_eq!(parse_pinned_headroom_bytes(None), 2 << 30);
    assert_eq!(parse_pinned_headroom_bytes(Some("")), 2 << 30);
    assert_eq!(parse_pinned_headroom_bytes(Some("  1024 ")), 1024 << 20);
    assert_eq!(parse_pinned_headroom_bytes(Some("0")), 0);
    assert_eq!(parse_pinned_headroom_bytes(Some("not-a-number")), 2 << 30);

    let chunk = 33 << 20;
    let headroom = 1024 << 20;
    let mut gate = PinnedGrowthGate {
        headroom,
        disabled: false,
        paused: false,
        alloc_backoff: 0,
    };

    // Guard refuses when MemAvailable < chunk + headroom, without disabling retries.
    assert!(!gate.begin_grow(chunk, 0, || Some(headroom + chunk - 1)));
    assert!(gate.paused);
    assert!(!gate.disabled);
    assert!(!gate.begin_grow(chunk, 1, || Some(headroom)));
    assert!(gate.paused);

    // Once host memory is free again, the next spill retries and resumes.
    assert!(gate.begin_grow(chunk, 2, || Some(headroom + chunk)));
    gate.finish_grow(true, 2, 1, (headroom + chunk) >> 20);
    assert!(!gate.paused);

    // Allocation failure backs off for PINNED_ALLOC_RETRY_SPILLS calls, then retries.
    assert!(gate.begin_grow(chunk, 256, || Some(headroom + chunk)));
    gate.finish_grow(false, 256, 1, (headroom + chunk) >> 20);
    assert!(gate.paused);
    assert_eq!(gate.alloc_backoff, PINNED_ALLOC_RETRY_SPILLS);
    for _ in 0..PINNED_ALLOC_RETRY_SPILLS {
        assert!(!gate.begin_grow(chunk, 256, || unreachable!("should skip during backoff")));
    }
    assert!(gate.begin_grow(chunk, 256, || Some(headroom + chunk)));
    gate.finish_grow(true, 256, 2, (headroom + chunk) >> 20);
    assert!(!gate.paused);

    // Explicitly disabled arena never attempts to grow.
    gate.disabled = true;
    assert!(!gate.begin_grow(chunk, 512, || unreachable!("disabled should not probe")));
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn pinned_arena_retries_after_headroom_recovers() -> Result<()> {
    const WORDS: usize = 8192;
    let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
    let stream = ctx.new_stream()?;
    let page_bytes = WORDS * size_of::<u16>();
    let mut cold = Cold::new(Backing::new(page_bytes, (4 * page_bytes) as u64, (4 * page_bytes) as u64, None));
    let pattern0: Vec<u16> = (0..WORDS).map(|i| (i as u16).wrapping_mul(17) ^ 0x1234).collect();
    let pattern1: Vec<u16> = (0..WORDS).map(|i| (i as u16).wrapping_mul(31) ^ 0x5678).collect();

    cold.pinned.gate.headroom = u64::MAX / 2;
    let first = cold.spill_host(&stream, &pattern0, |_| Ok(()))?;
    assert!(matches!(first, Location::Ram(_)));
    assert!(cold.pinned.gate.paused);
    assert!(!cold.pinned.gate.disabled);

    cold.pinned.gate.headroom = 0;
    let second = cold.spill_host(&stream, &pattern1, |_| Ok(()))?;
    assert_eq!(second, Location::Pinned(0));
    assert!(!cold.pinned.gate.paused);
    assert_eq!(cold.read_page(first)?, pattern0);
    assert_eq!(cold.read_page(second)?, pattern1);
    Ok(())
}
