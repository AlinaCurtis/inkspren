use super::super::{PageBacking, host_fits_page, open_disk};
use super::{GatherArgs, Result};
use crate::driver::{
    Buffer, DevicePtr, DeviceRepr, HostBuffer, HostPrefix, HostRange, Stream, ValidAsZeroBits,
    alloc_pinned, host_device_address, mark_host_read,
};
use crate::model::NKV;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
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
const PINNED_HOST_HEADROOM: u64 = 2 << 30;

/// Page-locked slots for cold pages. A spill copies a device page straight into a slot and a
/// fetch copies it straight back, both queued on the stream with no host copy or host wait;
/// the pageable RAM and file tiers stage every page through the CPU instead. Chunks are
/// added only while the system keeps `PINNED_HOST_HEADROOM` available; `INK_PIN_COLD_KV=0`
/// turns the arena off.
struct PinnedArena {
    chunks: Vec<HostBuffer<u16>>,
    /// Device-visible address of each chunk, for `k_wht_gather_heads`.
    bases: Vec<u64>,
    used: usize,
    page_words: usize,
    full: bool,
}

impl PinnedArena {
    fn new(page_words: usize) -> Self {
        let full = std::env::var("INK_PIN_COLD_KV").is_ok_and(|value| value == "0");
        Self { chunks: Vec::new(), bases: Vec::new(), used: 0, page_words, full }
    }

    fn bytes(&self) -> u64 {
        (self.used * self.page_words * size_of::<u16>()) as u64
    }

    /// Claims the next slot, growing the arena by one chunk when the host can spare it.
    fn claim(&mut self, stream: &Arc<Stream>) -> Option<usize> {
        if self.full {
            return None;
        }
        if self.used == self.chunks.len() * PINNED_CHUNK_PAGES {
            let words = PINNED_CHUNK_PAGES * self.page_words;
            let bytes = (words * size_of::<u16>()) as u64;
            let room = crate::driver::host_mem_available_bytes()
                .is_ok_and(|available| available >= bytes + PINNED_HOST_HEADROOM);
            let chunk = room.then(|| pinned::<u16>(stream, words)).and_then(Result::ok);
            match chunk.and_then(|chunk| Some((host_device_address(&chunk).ok()?, chunk))) {
                Some((base, chunk)) => {
                    self.bases.push(base);
                    self.chunks.push(chunk);
                }
                None => {
                    self.full = true;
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
const MAX_CACHE_SEGMENTS: usize = 8;
const CACHE_GROWTH_INTERVAL: u32 = 256;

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

pub(crate) struct Cold {
    stages: Option<[Stage; 2]>,
    cache: Option<ColdCache>,
    cache_reserve_pages: usize,
    backing: Backing,
    pinned: PinnedArena,
    growth_check: u32,
    /// One KV head's regions of a page, `{offset of head 0, head stride, bytes}`.
    regions: [[u32; 3]; 4],
    pub(crate) traffic: Traffic,
}

impl Cold {
    pub(super) fn new(backing: Backing) -> Self {
        Self {
            stages: None,
            cache: None,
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
        self.pinned.full = true;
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
        [staged + cdev, staged + chost]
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
        if cache.segments.len() >= MAX_CACHE_SEGMENTS || cache.cap >= MAX_CACHE_PAGES {
            return false;
        }
        self.growth_check = self.growth_check.wrapping_add(1);
        self.growth_check % CACHE_GROWTH_INTERVAL == 1
    }

    /// Grows the cache by up to `free_bytes` of device memory, never past the number of cold
    /// pages, in steps of at least `MIN_CACHE_GROWTH` pages.
    pub(crate) fn grow_cache(&mut self, stream: &Arc<Stream>, free_bytes: usize) -> Result<()> {
        let n = self.backing.page_bytes;
        let [ram, file] = self.bytes();
        let cold_pages = ((ram + file) / n as u64) as usize;
        let Some(cache) = self.cache.as_mut() else { return Ok(()) };
        let pages = cold_pages
            .min(MAX_CACHE_PAGES)
            .saturating_sub(cache.cap)
            .min(free_bytes / n);
        if pages < MIN_CACHE_GROWTH {
            return Ok(());
        }
        if cache.grow(stream, pages, n / size_of::<u16>())? {
            eprintln!(
                "[wht] cold cache grown by {pages} pages to {} ({:.1} MiB)",
                cache.cap,
                (cache.cap * n) as f64 / (1024.0 * 1024.0)
            );
        }
        Ok(())
    }

    /// Gives the cache's newest segment back to the device, for KV metadata that must grow
    /// (the WHT summaries double at 2^k pages per slot). The cache only holds copies of host
    /// pages, so this costs hits, not data. Returns the bytes freed; 0 when only the first
    /// pool is left.
    pub(crate) fn shrink_cache(&mut self, stream: &Arc<Stream>) -> Result<usize> {
        let n = self.backing.page_bytes;
        let Some(cache) = self.cache.as_mut() else { return Ok(0) };
        if cache.segments.is_empty() {
            return Ok(0);
        }
        // Queued gathers and folds may still read frames of the segment.
        stream.synchronize()?;
        let pages = cache.shrink()?;
        eprintln!(
            "[wht] cold cache shrunk by {pages} pages to {} ({:.1} MiB) for KV metadata",
            cache.cap,
            (cache.cap * n) as f64 / (1024.0 * 1024.0)
        );
        Ok(pages * n)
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
        let Some(cache) = self.cache.as_mut() else {
            return Ok(None);
        };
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
        for (g, head) in cache.heads.iter_mut().enumerate() {
            let wanted = selected.iter().filter(|&&(_, _, heads)| heads >> g & 1 != 0);
            let missing = wanted.clone().filter(|(_, loc, _)| !head.index.contains_key(loc)).count();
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
        cache.ensure_table(stream, len)?;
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
        stream.memcpy_htod(
            &HostPrefix(&mut cache.table_host[tslot], len),
            &mut cache.table_dev[tslot],
        )?;
        self.traffic.table_h2d += (len * size_of::<u64>()) as u64;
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
        if pinned > 0 {
            launch(&mut gather, 0, pinned)?;
            // Arena slots are written once, but keep any later host write behind this read.
            for chunk in &self.pinned.chunks {
                mark_host_read(chunk, stream);
            }
            self.traffic.h2d += pinned as u64 * head_bytes;
            self.traffic.ram_read += pinned as u64 * head_bytes;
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
            self.traffic.h2d += (to - from) as u64 * head_bytes;
            self.traffic.h2d_calls += 1;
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
            cold.pinned.full = !pinned;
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
