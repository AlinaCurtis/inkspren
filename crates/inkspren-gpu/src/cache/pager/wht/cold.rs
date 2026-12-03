use super::super::{PageBacking, host_fits_page, open_disk};
use super::Result;
use crate::driver::{
    Buffer, DevicePtr, DeviceRepr, HostBuffer, HostPrefix, HostRange, Stream, ValidAsZeroBits,
    alloc_pinned,
};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    used: usize,
    page_words: usize,
    full: bool,
}

impl PinnedArena {
    fn new(page_words: usize) -> Self {
        let full = std::env::var("INK_PIN_COLD_KV").is_ok_and(|value| value == "0");
        Self { chunks: Vec::new(), used: 0, page_words, full }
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
            match room.then(|| pinned::<u16>(stream, words)) {
                Some(Ok(chunk)) => self.chunks.push(chunk),
                _ => {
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
        Ok(Self {
            host: pinned(stream, words)?,
            payload: stream.alloc_zeros(words)?,
            host_table: pinned(stream, FETCH_PAGES)?,
            table: stream.alloc_zeros(FETCH_PAGES)?,
        })
    }
}

const COLD_CACHE_TIERS: &[usize] = &[2048, 1536, 1024, 768, 512, 256, 128, 64];

/// Cache slots added after the first allocation, so growing never needs both pools at once.
struct Segment {
    pool: crate::cache::DedicatedBuffer<u16>,
    base: u64,
    first: usize,
}

const MAX_CACHE_PAGES: usize = 16_384;
const MIN_CACHE_GROWTH: usize = 256;
const MAX_CACHE_SEGMENTS: usize = 8;
const CACHE_GROWTH_INTERVAL: u32 = 256;

struct ColdCache {
    pool: Buffer<u16>,
    pool_base: u64,
    first_cap: usize,
    segments: Vec<Segment>,
    cap: usize,
    slots: Vec<Option<Location>>,
    used_at: Vec<u64>,
    hits: Vec<u32>,
    index: HashMap<Location, usize>,
    tick: u64,
    table_host: [HostBuffer<u64>; 2],
    table_dev: [Buffer<u64>; 2],
    table_cap: usize,
    table_stage: usize,
    dma_stage: usize,
    table_scratch: Vec<u64>,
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
            first_cap: cap,
            segments: Vec::new(),
            cap,
            slots: vec![None; cap],
            used_at: vec![0; cap],
            hits: vec![0; cap],
            index: HashMap::with_capacity(cap),
            tick: 0,
            table_host: [pinned(stream, init_table)?, pinned(stream, init_table)?],
            table_dev: [
                stream.alloc_zeros(init_table)?,
                stream.alloc_zeros(init_table)?,
            ],
            table_cap: init_table,
            table_stage: 0,
            dma_stage: 0,
            table_scratch: Vec::new(),
        })
    }

    fn bytes(&self, page_bytes: usize) -> [usize; 2] {
        let table = 2 * self.table_cap * size_of::<u64>();
        [self.cap * page_bytes + table, table]
    }

    /// The first slot past the segment holding `slot`.
    fn segment_end(&self, slot: usize) -> usize {
        if slot < self.first_cap {
            return self.first_cap;
        }
        self.segments
            .iter()
            .map(|segment| segment.first)
            .chain([self.cap])
            .find(|&first| first > slot)
            .unwrap()
    }

    fn address(&self, slot: usize, page_bytes: usize) -> u64 {
        let (base, first) = match self.segments.iter().rev().find(|segment| segment.first <= slot) {
            Some(segment) => (segment.base, segment.first),
            None => (self.pool_base, 0),
        };
        base + ((slot - first) * page_bytes) as u64
    }

    /// Device words of `len` slots from `slot`, which must share one segment.
    fn pages_mut(
        &mut self,
        slot: usize,
        len: usize,
        page_words: usize,
    ) -> crate::driver::BufferViewMut<'_, u16> {
        assert!(slot + len <= self.segment_end(slot));
        let (pool, first) = match self.segments.iter_mut().rev().find(|segment| segment.first <= slot) {
            Some(segment) => (segment.pool.buffer_mut(), segment.first),
            None => (&mut self.pool, 0),
        };
        pool.slice_mut((slot - first) * page_words..(slot - first + len) * page_words)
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
        self.slots.resize(self.cap, None);
        self.used_at.resize(self.cap, 0);
        self.hits.resize(self.cap, 0);
        Ok(true)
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
    pub(crate) traffic: Traffic,
}

impl Cold {
    pub(super) fn new(backing: Backing) -> Self {
        Self {
            stages: None,
            cache: None,
            cache_reserve_pages: 0,
            pinned: PinnedArena::new(backing.page_bytes / size_of::<u16>()),
            backing,
            growth_check: 0,
            traffic: Traffic::default(),
        }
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

    /// Resolve all selected cold pages in `0..range_len` via the GPU-resident LRU cache,
    /// DMA'ing only missed pages from RAM/disk and returning a single device pointer table
    /// covering `0..range_len`. Returns `Ok(None)` if the cache is absent or too small
    /// for `selected.len()` (caller falls back to chunked `fetch_batch` streaming).
    pub(crate) fn fetch_cached_range(
        &mut self,
        stream: &Arc<Stream>,
        range_len: usize,
        selected: &[(usize, Location)],
    ) -> Result<Option<&Buffer<u64>>> {
        let Some(cache) = self.cache.as_mut() else {
            return Ok(None);
        };
        if selected.len() > cache.cap {
            return Ok(None);
        }
        cache.ensure_table(stream, range_len)?;
        cache.tick = cache.tick.wrapping_add(1);
        let now = cache.tick;
        // Periodically age hit counts so old working sets (e.g. prefill -> decode)
        // decay quickly while active recurrent pages stay pinned.
        if now.is_multiple_of(32) {
            for h in &mut cache.hits {
                *h >>= 1;
            }
        }

        // Pass 1: pin all currently cached entries used by this call so misses cannot evict them.
        for &(_, loc) in selected {
            if let Some(&slot) = cache.index.get(&loc) {
                cache.used_at[slot] = now;
                cache.hits[slot] = cache.hits[slot].saturating_add(1).min(4);
            }
        }

        // Pass 2: assign scan-resistant victim slots for unique missed pages.
        // Prefer empty slots first, then cold probation slots (hits == 0) in MRU order to
        // prevent cyclic Belady thrashing across the 8 full-attention visits, and finally
        // lowest-frequency / oldest hot slots.
        let missing = selected.iter().filter(|(_, loc)| !cache.index.contains_key(loc)).count();
        let cap = cache.cap;
        let mut victims =
            rank_victims(&cache.slots[..cap], &cache.used_at[..cap], &cache.hits[..cap], now, missing)
                .into_iter();
        let mut misses: Vec<(Location, usize)> = Vec::new();
        for &(_, loc) in selected {
            if cache.index.contains_key(&loc) {
                self.traffic.cache_hits += 1;
            } else {
                let victim = victims.next().expect("selected pages fit in the cache");
                debug_assert!(cache.used_at[victim] != now);
                if let Some(old) = cache.slots[victim] {
                    cache.index.remove(&old);
                }
                cache.slots[victim] = Some(loc);
                cache.used_at[victim] = now;
                cache.hits[victim] = 0;
                cache.index.insert(loc, victim);
                misses.push((loc, victim));
                self.traffic.cache_misses += 1;
            }
        }

        let n = self.backing.page_bytes;
        let page_words = n / size_of::<u16>();

        // Pass 3: DMA ONLY missed pages into their assigned GPU cache slots. Pinned pages
        // copy straight from the arena; the pageable tiers stage through the CPU.
        let mut run: Option<(u64, usize, usize)> = None;
        for &(loc, slot) in &misses {
            let Location::Pinned(source) = loc else { continue };
            match &mut run {
                Some((first, at, len)) if *first + *len as u64 == source && *at + *len == slot => *len += 1,
                _ => {
                    if let Some(done) = run.replace((source, slot, 1)) {
                        self.pinned_to_cache(stream, done)?;
                    }
                }
            }
        }
        if let Some(done) = run {
            self.pinned_to_cache(stream, done)?;
        }
        misses.retain(|(loc, _)| !matches!(loc, Location::Pinned(_)));
        let cache = self.cache.as_mut().expect("checked above");
        if !misses.is_empty() {
            let stages = self.stages.as_mut().expect("cold pages have staging");
            for chunk in misses.chunks(FETCH_PAGES) {
                let st = cache.dma_stage % 2;
                cache.dma_stage += 1;
                let io = &mut stages[st];
                let started = Instant::now();
                let words = io.host.as_mut_slice()?;
                self.traffic.pinned_reuse_wait += started.elapsed();
                for (i, &(loc, _)) in chunk.iter().enumerate() {
                    let dst = &mut words[i * page_words..(i + 1) * page_words];
                    self.backing.read(loc, dst)?;
                    match loc {
                        Location::Ram(_) => self.traffic.ram_read += n as u64,
                        Location::File(_) => self.traffic.disk_read += n as u64,
                        Location::Pinned(_) => unreachable!("copied from the arena above"),
                    }
                }
                let mut idx = 0;
                while idx < chunk.len() {
                    let start_slot = chunk[idx].1;
                    let mut len = 1;
                    let end = cache.segment_end(start_slot);
                    while idx + len < chunk.len()
                        && chunk[idx + len].1 == start_slot + len
                        && start_slot + len < end
                    {
                        len += 1;
                    }
                    let src_range = idx * page_words..(idx + len) * page_words;
                    stream.memcpy_htod(
                        &HostRange(&mut io.host, src_range),
                        &mut cache.pages_mut(start_slot, len, page_words),
                    )?;
                    self.traffic.h2d += (len * n) as u64;
                    self.traffic.h2d_calls += 1;
                    idx += len;
                }
            }
        }

        // Pass 4: populate device pointer table for selected entries and upload in one DMA.
        let tslot = cache.table_stage % 2;
        cache.table_stage += 1;
        let started = Instant::now();
        let mut pointers = std::mem::take(&mut cache.table_scratch);
        pointers.clear();
        pointers.resize(range_len, 0);
        for &(logical, loc) in selected {
            pointers[logical] = cache.address(cache.index[&loc], n);
        }
        cache.table_host[tslot].as_mut_slice()?[..range_len].copy_from_slice(&pointers);
        cache.table_scratch = pointers;
        self.traffic.pinned_reuse_wait += started.elapsed();
        stream.memcpy_htod(
            &HostPrefix(&mut cache.table_host[tslot], range_len),
            &mut cache.table_dev[tslot],
        )?;
        self.traffic.table_h2d += (range_len * size_of::<u64>()) as u64;
        self.traffic.table_uploads += 1;
        self.traffic.skipped_cold += range_len.saturating_sub(selected.len()) as u64;
        Ok(Some(&cache.table_dev[tslot]))
    }

    /// Copies `len` consecutive arena slots from `source` into cache slots from `slot` on.
    /// A run never crosses an arena chunk, so it is one contiguous host range.
    fn pinned_to_cache(&mut self, stream: &Arc<Stream>, (source, slot, len): (u64, usize, usize)) -> Result<()> {
        let n = self.backing.page_bytes;
        let words = n / size_of::<u16>();
        let mut done = 0;
        while done < len {
            let (chunk, range) = self.pinned.locate(source + done as u64);
            let cache = self.cache.as_mut().expect("cached fetch");
            let within = PINNED_CHUNK_PAGES - range.start / words;
            let count = (len - done).min(within).min(cache.segment_end(slot + done) - (slot + done));
            stream.memcpy_htod(
                &HostRange(&mut self.pinned.chunks[chunk], range.start..range.start + count * words),
                &mut cache.pages_mut(slot + done, count, words),
            )?;
            self.traffic.h2d += (count * n) as u64;
            self.traffic.ram_read += (count * n) as u64;
            self.traffic.h2d_calls += 1;
            done += count;
        }
        Ok(())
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

/// The cache slots `missing` misses evict, in order. Assigning a victim only takes that slot out
/// of the candidates (it is stamped `now`), so ranking the candidates once by (key, slot) picks
/// exactly what a fresh min-scan per miss would, without an O(capacity) scan per missed page.
/// Keys: empty slots first, then probation slots (hits <= 1) most recently used first, so the
/// eight visits' cyclic sweeps don't flush each other, then hot slots by frequency and age.
fn rank_victims(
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
        .map(|i| {
            let key = if slots[i].is_none() {
                (0u8, 0u32, 0u64)
            } else if hits[i] <= 1 {
                (1u8, hits[i], u64::MAX - used_at[i])
            } else {
                (2u8, hits[i], used_at[i])
            };
            (key, i)
        })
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
    for trial in 0..200 {
        let cap = 1 + next(300) as usize;
        let now = 50 + next(50);
        let mut slots: Vec<_> = (0..cap)
            .map(|i| (next(5) != 0).then_some(Location::Ram(i as u64)))
            .collect();
        let mut used_at: Vec<_> = (0..cap).map(|_| if next(6) == 0 { now } else { next(now) }).collect();
        let mut hits: Vec<_> = (0..cap).map(|_| next(5) as u32).collect();
        let free = used_at.iter().filter(|&&t| t != now).count();
        let missing = next(free as u64 + 1) as usize;
        let ranked = rank_victims(&slots, &used_at, &hits, now, missing);
        for (k, &got) in ranked.iter().enumerate() {
            let want = (0..cap)
                .filter(|&i| used_at[i] != now)
                .min_by_key(|&i| {
                    if slots[i].is_none() {
                        (0u8, 0u32, 0u64)
                    } else if hits[i] <= 1 {
                        (1u8, hits[i], u64::MAX - used_at[i])
                    } else {
                        (2u8, hits[i], used_at[i])
                    }
                })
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
    let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
    let stream = ctx.new_stream()?;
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
        let selected: Vec<_> = places.iter().copied().enumerate().collect();
        busy(16)?;
        assert!(cold.fetch_cached_range(&stream, PAGES, &selected)?.is_some());
        let cache = cold.cache.as_ref().expect("128-page cold cache");
        let pool = stream.clone_dtoh(&cache.pool)?;
        stream.synchronize()?;
        let stale = places
            .iter()
            .enumerate()
            .filter(|&(index, place)| {
                let slot = cache.index[place];
                pool[slot * WORDS..(slot + 1) * WORDS] != pattern(index)[..]
            })
            .count();
        assert_eq!(stale, 0, "{stale} of {PAGES} fetched {tier} pages hold another page's bytes");
    }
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
