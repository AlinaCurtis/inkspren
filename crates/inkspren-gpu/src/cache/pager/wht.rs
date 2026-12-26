pub(crate) mod cold;
#[cfg(test)]
mod tests;

use super::{Device, DevicePage, Result, table_capacity};
use crate::model::abi::Argument;
use crate::cache::DedicatedBuffer;
use crate::driver::{Buffer, DevicePtr, DevicePtrMut};
use crate::model::{EXT, HD, N_SLOT, NH, NKV};
use crate::cache::paged_attention::PagedArgs;
use inkspren_core::traversal::{physical_layer, BLOCK, LOOP_END, LOOP_START, N_PHYS};

pub(crate) const PAGE_ROWS: usize = 128;
pub(crate) const QUERY_GROUP: usize = 16;
/// Far pages scored per CTA by `k_wht_select_score` (`select_tile_pages` in the kernel).
pub(crate) const SELECT_TILE_PAGES: usize = 64;

/// KV4 format v2 (lever 22, `KV4_V2.md`): the 16-level clipped grid for every 4-bit code
/// (rows and page centroids), decoded unchanged as (c - 8) * scale.
pub(crate) const V2_GRID: u32 = 1;
/// KV4 format v2: keys are stored minus a fixed per-(visit, KV head) mean key, and the sink
/// takes q.mu (`k_wht_query`), so attention is unchanged in exact arithmetic.
pub(crate) const V2_CENTER: u32 = 2;

/// Lever 28 (`PAGE_SCORER.md`, `INK_KV4_SCORER=kmeans`): far pages carry 8 k-means cluster
/// sketches of their keys (4-bit, with log row counts) instead of 8 contiguous 2-bit sub-block
/// means, and the selector scores them by log-sum-exp. Clusters 0-3 take the WHT2 sketch's
/// place; 4-7 live in a second per-slot buffer (`KM_PAGE_BYTES` per page).
pub(crate) const V2_KMEANS: u32 = 4;
/// `INK_KV4_SCORER=lse`: today's WHT2 sketch, scored by log-sum-exp over the rows, query heads
/// and sub-blocks instead of their max. No format change.
pub(crate) const V2_LSE: u32 = 8;
const KM_PAGE_BYTES: usize = NKV * 272;
const KM_WORDS: usize = KM_PAGE_BYTES / size_of::<u32>();

/// `INK_KV4_SCORER`: `kmeans` = lever 28's k-means page sketches (`V2_KMEANS`); `lse` = today's
/// sketch scored by log-sum-exp (`V2_LSE`); unset, empty, `0` or `sketch` = today's selector.
/// Read once per process, like `INK_KV4_V2`: summaries of one kind must never meet the other
/// selector. Returns the format flag.
pub(crate) fn kv4_scorer() -> u32 {
    static SCORER: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SCORER.get_or_init(|| match std::env::var("INK_KV4_SCORER").as_deref() {
        Err(_) | Ok("") | Ok("0") | Ok("sketch") => 0,
        Ok("kmeans") => V2_KMEANS,
        Ok("lse") => V2_LSE,
        Ok(other) => panic!("INK_KV4_SCORER={other}: expected kmeans, lse or sketch"),
    })
}

pub(crate) fn kv4_scorer_kmeans() -> bool {
    kv4_scorer() == V2_KMEANS
}

/// The pool's format flags: `INK_KV4_V2` and `INK_KV4_SCORER`. A checkpoint restores only into
/// a pool with the same flags (`KV_DISK.md`, the store's compatibility block).
pub(crate) fn kv4_format() -> u32 {
    kv4_v2() | kv4_scorer()
}

/// k-means words of one visit at `rows` rows in format `v2`: 0 without `V2_KMEANS`.
fn km_len(v2: u32, rows: usize) -> usize {
    if v2 & V2_KMEANS != 0 { rows / PAGE_ROWS * KM_WORDS } else { 0 }
}

/// k-means words of one visit at `rows` rows, as a checkpoint of this process saves them.
pub(crate) fn km_words(rows: usize) -> usize {
    km_len(kv4_format(), rows)
}

/// `INK_KV4_V2`: `1` (or `on`) = grid and centred keys; `grid` or `center` alone; unset or `0`
/// = v1, today's format. Read once per process: pages of one format must never meet the other.
pub(crate) fn kv4_v2() -> u32 {
    static V2: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V2.get_or_init(|| match std::env::var("INK_KV4_V2").as_deref() {
        Ok("1") | Ok("on") => V2_GRID | V2_CENTER,
        Ok("grid") => V2_GRID,
        Ok("center") => V2_CENTER,
        Ok("0") | Ok("") | Err(_) => 0,
        Ok(other) => panic!("INK_KV4_V2={other}: expected 1, grid, center or 0"),
    })
}

/// Most far pages one selection may keep per KV head and query group (`Selection::new`,
/// `cold::MAX_GPU_SELECT_PER_HEAD`, `sp::max_top`).
pub(crate) const MAX_TOP: usize = 128;

/// `INK_KV4_TOP=<n>` (lever 19, `PAGE_SELECT.md`): far pages read exactly per KV head and query
/// group by `--kv4 sparse` and the default mode's KV8 -> KV4 migration. Unset or empty: 48 (24
/// before 2026-12-12; `INK_KV4_TOP=24` gives the old selection).
pub(crate) fn kv4_top() -> usize {
    static TOP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TOP.get_or_init(|| match std::env::var("INK_KV4_TOP").as_deref() {
        Err(_) | Ok("") => 48,
        Ok(v) => match v.parse::<usize>() {
            Ok(n) if (1..=MAX_TOP).contains(&n) => n,
            _ => panic!("INK_KV4_TOP={v}: expected 1 to {MAX_TOP}"),
        },
    })
}

/// `INK_KV4_SHARE_SELECT` (lever 18, `PAGE_SELECT.md`): a later pass of a looped full-attention
/// layer reuses an earlier pass's far-page selection instead of scoring its own. Layer 11 runs
/// as slots 11, 29, 41 and layer 17 as 17, 35, 47 (`traversal`); slots 5 and 23 always select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShareSelect {
    /// Unset, `0` or empty: every slot selects its own pages (8 selections per token).
    Off,
    /// `1` or `all`: passes 2 and 3 reuse pass 1's selection (4 per token).
    All,
    /// `pass3`: pass 3 reuses pass 2's selection (6 per token).
    Pass3,
}

pub(crate) fn kv4_share_select() -> ShareSelect {
    static SHARE: std::sync::OnceLock<ShareSelect> = std::sync::OnceLock::new();
    *SHARE.get_or_init(|| match std::env::var("INK_KV4_SHARE_SELECT").as_deref() {
        Err(_) | Ok("") | Ok("0") => ShareSelect::Off,
        Ok("1") | Ok("all") => ShareSelect::All,
        Ok("pass3") => ShareSelect::Pass3,
        Ok(other) => panic!("INK_KV4_SHARE_SELECT={other}: expected all, pass3 or 0"),
    })
}

/// Looped full-attention layers whose passes can share: one mask section each.
const SHARE_SECTIONS: usize = (LOOP_END - LOOP_START) / BLOCK;
/// Mask entries per section: one per 128-row attention tile of a prefill chunk, keyed by the
/// tile's first row; chunks of more tiles fall back to their own selection.
const SHARE_ENTRIES: usize = 16;

/// A slot's part in `INK_KV4_SHARE_SELECT`: its mask section, and whether it writes the
/// section's masks (`Lead`) or reads them (`Follow`). `None`: it selects alone, in the scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShareRole {
    Lead(usize),
    Follow(usize),
}

fn share_role(mode: ShareSelect, slot: usize) -> Option<ShareRole> {
    let layer = physical_layer(slot);
    if mode == ShareSelect::Off || !(LOOP_START..LOOP_END).contains(&layer) {
        return None;
    }
    let pass = if slot < N_PHYS { 0 } else { 1 + (slot - N_PHYS) / (LOOP_END - LOOP_START) };
    let section = (layer - LOOP_START) / BLOCK;
    match (mode, pass) {
        (ShareSelect::All, 0) | (ShareSelect::Pass3, 1) => Some(ShareRole::Lead(section)),
        (ShareSelect::All, _) | (ShareSelect::Pass3, 2) => Some(ShareRole::Follow(section)),
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn share_roles_follow_the_traversal() {
    use ShareRole::{Follow, Lead};
    let roles = |mode| [5, 11, 17, 23, 29, 35, 41, 47].map(|slot| share_role(mode, slot));
    assert_eq!(roles(ShareSelect::Off), [None; 8]);
    assert_eq!(
        roles(ShareSelect::All),
        [None, Some(Lead(0)), Some(Lead(1)), None, Some(Follow(0)), Some(Follow(1)), Some(Follow(0)), Some(Follow(1))]
    );
    assert_eq!(
        roles(ShareSelect::Pass3),
        [None, None, None, None, Some(Lead(0)), Some(Lead(1)), Some(Follow(0)), Some(Follow(1))]
    );
    // Execution order: every leader runs before its followers.
    let order: Vec<usize> = inkspren_core::traversal::execution_slots().collect();
    let at = |slot| order.iter().position(|&s| s == slot).unwrap();
    assert!(at(11) < at(29) && at(29) < at(41) && at(17) < at(35) && at(35) < at(47));
}

/// The fixed mean keys of the full-attention visits (`kv4_mean_keys.bin`, calibrated offline on
/// real text, `bench/kv4v2/mean_keys.py`): u32 count, count visit ids, then count x NKV x HD
/// FP32 means of the normalized keys before rotation. Any table is exact (the sink absorbs it);
/// a good one lowers the 4-bit error.
const MEAN_KEYS: &[u8] = include_bytes!("wht/kv4_mean_keys.bin");

/// The mean keys rotated like the pages (`pool::sign`, WHT-128 / sqrt(128)), `[visit][NKV][HD]`.
pub(crate) fn rotated_mean_keys() -> Vec<f32> {
    let word = |i: usize| u32::from_le_bytes(MEAN_KEYS[4 * i..4 * i + 4].try_into().unwrap());
    let count = word(0) as usize;
    let mut out = vec![0f32; N_SLOT * NKV * HD];
    for e in 0..count {
        let visit = word(1 + e) as usize;
        assert!(visit < N_SLOT, "kv4_mean_keys.bin: visit {visit}");
        for g in 0..NKV {
            let base = 1 + count + (e * NKV + g) * HD;
            let x: Vec<f64> = (0..HD)
                .map(|j| f64::from(f32::from_bits(word(base + j))) * f64::from(wht_sign(visit as u32, g as u32, j as u32)))
                .collect();
            for d in 0..HD {
                let sum: f64 = (0..HD)
                    .map(|j| if (d & j).count_ones() % 2 == 0 { x[j] } else { -x[j] })
                    .sum();
                out[(visit * NKV + g) * HD + d] = (sum / (HD as f64).sqrt()) as f32;
            }
        }
    }
    out
}

/// `pool::sign` (wht_pool.h).
pub(crate) fn wht_sign(visit: u32, head: u32, dim: u32) -> f32 {
    let mut h = visit.wrapping_mul(2654435761) ^ head.wrapping_mul(2246822519) ^ dim.wrapping_mul(3266489917);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    if h & 1 != 0 { -1.0 } else { 1.0 }
}

pub(crate) fn far_pages(first_query: usize) -> usize {
    first_query.saturating_add(1).saturating_sub(EXT) / PAGE_ROWS
}

#[cfg(test)]
#[test]
fn recent_ring_covers_a_full_tile_past_256k() {
    let qw = super::super::super::paged_attention::MAX_QUERIES;
    for pos in (262_144 - PAGE_ROWS)..(262_144 + 2 * PAGE_ROWS) {
        let old = far_pages(pos) * PAGE_ROWS;
        assert!(old + EXT - 1 <= pos);
        assert!(pos + qw - old <= RECENT_ROWS);
        assert!((old % RECENT_ROWS) + PAGE_ROWS <= RECENT_ROWS);
    }
    assert!(far_pages(262_145) > 2_000);
}

#[cfg(any(test, feature = "rocm", feature = "cuda"))]
pub(crate) const RECENT_ROWS: usize = EXT + 2 * PAGE_ROWS;
// A legacy packed trial may write reserved suffix rows, but never expose them
// to eviction. A rejected summary is overwritten when its page really seals.
struct Trial {
    pos: usize,
    end: usize,
    slots: [bool; N_SLOT],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct RecentArgs {
    base: PagedArgs,
    states: [u32; 2],
    visit: u32,
}
const _: () = assert!(size_of::<RecentArgs>() == 712 && align_of::<RecentArgs>() == 4);
unsafe impl Argument for RecentArgs {}
impl RecentArgs {
    pub fn new(base: PagedArgs, states: usize, visit: usize) -> Self {
        Self { base, states: address(states), visit: visit as u32 }
    }
}

const SUMMARY_PAGE_BYTES: usize = NKV * 416;

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct SparseArgs {
    pub base: WhtArgs,
    summary: [u32; 2],
    work: [u32; 2],
    pins: [u32; 2],
    counters: [u32; 2],
    style: u32,
    pub far: u32,
    pub top: u32,
    words: u32,
    /// Nonzero (`INK_KV4_SHARE_SELECT`): the masks live here, `[group][KV head][words]`, in a
    /// pass-shared store; zero: after each (group, KV head)'s scores in `work`.
    masks: [u32; 2],
    /// `V2_KMEANS` (lever 28): the slot's second summary buffer, `[page][KV head]` 272 B; 0 otherwise.
    km: [u32; 2],
}
const _: () = assert!(size_of::<SparseArgs>() == 800 && align_of::<SparseArgs>() == 4);
// Pointers are serialized as two initialized words; owners live on the same stream.
unsafe impl Argument for SparseArgs {}

impl SparseArgs {
    /// Device address of the selector work rows: per (group, KV head), `far` scores then `words` mask words.
    pub(crate) fn work_address(&self) -> u64 {
        u64::from(self.work[0]) | u64::from(self.work[1]) << 32
    }

    pub(crate) fn mask_words(&self) -> usize {
        self.words as usize
    }

    /// Device address of group 0, KV head 0's mask, and the words from one KV head's mask to
    /// the next (`mask_for` in wht_attention.hip).
    pub(crate) fn mask_layout(&self) -> (u64, usize) {
        let masks = u64::from(self.masks[0]) | u64::from(self.masks[1]) << 32;
        if masks != 0 {
            (masks, self.words as usize)
        } else {
            (self.work_address() + u64::from(self.far) * size_of::<u32>() as u64,
             (self.far + self.words) as usize)
        }
    }
}

const B1_MAX_TILES: usize = 64;
// One page per tile until the tile cap: a short hot range is mostly exact pages.
const B1_PAGES_PER_TILE: usize = 1;
const PARTIAL_WORDS: usize = NH * (HD + 2);
const B1_PARTIAL_WORDS: usize = B1_MAX_TILES * PARTIAL_WORDS;

pub(crate) fn fold_shape(pages: usize, rows: usize) -> (usize, usize) {
    assert!(pages > 0 && rows > 0);
    let width = if rows == 1 {
        B1_PAGES_PER_TILE.max(pages.div_ceil(B1_MAX_TILES))
    } else {
        pages
    };
    (width, pages.div_ceil(width))
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct FoldArgs {
    sparse: SparseArgs,
    table: [u32; 2],
    partial: [u32; 2],
    page_width: u32,
    tiles: u32,
    begin: u32,
    end: u32,
    emit: u32,
    head_table: u32,
}
const _: () = assert!(size_of::<FoldArgs>() == 840 && align_of::<FoldArgs>() == 4);
// Matches the HIP struct; included buffers and the page owners live on the same stream.
unsafe impl Argument for FoldArgs {}

impl FoldArgs {
    pub fn new(
        base: WhtArgs,
        sparse: Option<SparseArgs>,
        table: usize,
        partial: usize,
        range: std::ops::Range<usize>,
        rows: usize,
        emit: bool,
    ) -> Self {
        let (page_width, tiles) = fold_shape(range.len(), rows);
        let sparse = sparse.unwrap_or(SparseArgs {
            base,
            summary: [0; 2],
            work: [0; 2],
            pins: [0; 2],
            counters: [0; 2],
            style: 0,
            far: 0,
            top: 0,
            words: 0,
            masks: [0; 2],
            km: [0; 2],
        });
        Self {
            sparse: SparseArgs { base, ..sparse },
            table: address(table),
            partial: address(partial),
            page_width: page_width as u32,
            tiles: tiles as u32,
            begin: range.start as u32,
            end: range.end as u32,
            emit: u32::from(emit),
            head_table: 0,
        }
    }

    /// The table holds one frame address per (page, KV head) rather than one per page.
    pub fn per_head(self, per_head: bool) -> Self {
        Self { head_table: u32::from(per_head), ..self }
    }
}

/// Arguments of `k_wht_gather_heads`: `count` pairs `[source page, frame | head]` at `descs`.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct GatherArgs {
    descs: [u32; 2],
    count: u32,
    regions: [[u32; 3]; 4],
}
const _: () = assert!(size_of::<GatherArgs>() == 60 && align_of::<GatherArgs>() == 4);
// Initialized words; the descriptor table stays owned until the stream passes the launch.
unsafe impl Argument for GatherArgs {}

impl GatherArgs {
    pub fn new(descs: u64, count: usize, regions: [[u32; 3]; 4]) -> Self {
        Self { descs: address(descs as usize), count: count as u32, regions }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct FetchArgs {
    sparse: SparseArgs,
    target: [u32; 2],
    words: u32,
}
const _: () = assert!(size_of::<FetchArgs>() == 812 && align_of::<FetchArgs>() == 4);
// Initialized words; the output buffer remains owned through readback.
unsafe impl Argument for FetchArgs {}

impl FetchArgs {
    pub fn new(sparse: SparseArgs, target: usize, words: usize) -> Self {
        Self {
            sparse,
            target: address(target),
            words: words as u32,
        }
    }
}

pub(crate) fn wide_u64(p: u64) -> [u32; 2] {
    [p as u32, (p >> 32) as u32]
}

pub(crate) const MAX_CACHE_SEGS_TOTAL: usize = 1 + cold::MAX_CACHE_SEGMENTS;

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct CacheLookupArgs {
    pub work: [u32; 2],
    pub visit_slots: [u32; 2],
    pub pinned_bases: [u32; 2],
    pub page_to_frame: [u32; 2],
    pub frame_slot: [u32; 2],
    pub frame_meta: [u32; 2],
    pub clock_hand: [u32; 2],
    pub table: [u32; 2],
    pub miss_descs: [u32; 2],
    pub miss_count: [u32; 2],
    pub stats: [u32; 2],
    pub seg_bases: [[u32; 2]; MAX_CACHE_SEGS_TOTAL],
    pub seg_firsts: [u32; MAX_CACHE_SEGS_TOTAL],
    pub num_segs: u32,
    pub cap: u32,
    pub max_frames: u32,
    pub far: u32,
    pub mask_words: u32,
    pub hot_start: u32,
    pub page_bytes: u32,
    pub epoch: u32,
}
const _: () = assert!(size_of::<CacheLookupArgs>() == 228 && align_of::<CacheLookupArgs>() == 4);
unsafe impl Argument for CacheLookupArgs {}

/// Arguments of `k_wht_gather_heads_indirect`: `descs` pairs `[source page, frame | head]`,
/// count read from device `*count_ptr`.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct GatherIndirectArgs {
    descs: [u32; 2],
    count_ptr: [u32; 2],
    regions: [[u32; 3]; 4],
}
const _: () = assert!(size_of::<GatherIndirectArgs>() == 64 && align_of::<GatherIndirectArgs>() == 4);
unsafe impl Argument for GatherIndirectArgs {}

impl GatherIndirectArgs {
    pub fn new(descs: u64, count_ptr: u64, regions: [[u32; 3]; 4]) -> Self {
        Self { descs: wide_u64(descs), count_ptr: wide_u64(count_ptr), regions }
    }
}

fn address(p: usize) -> [u32; 2] {
    [p as u32, (p >> 32) as u32]
}

const SUMMARY_WORDS: usize = SUMMARY_PAGE_BYTES / size_of::<u32>();
const SELECT_GROUPS: usize =
    super::super::super::paged_attention::MAX_QUERIES.div_ceil(QUERY_GROUP);

const SUMMARY_STEP_THRESHOLD_PAGES: usize = 1024;
const SUMMARY_GROWTH_STEP_PAGES: usize = 512;

fn allocation_pages(need: usize, capacity: usize) -> usize {
    assert!(need <= capacity);
    need.next_power_of_two().min(capacity)
}

/// Allocates WHT summary buffers in powers of two up to 1,024 pages (131K rows), then in
/// 512-page (64K-row, 13.0 MiB) steps so prompts past 524K don't jump straight to 1M VRAM.
/// `INK_SUMMARY_POW2=1` restores power-of-two sizing.
fn summary_allocation_pages(need: usize, capacity: usize) -> usize {
    assert!(need <= capacity);
    if std::env::var("INK_SUMMARY_POW2").as_deref() == Ok("1")
        || need <= SUMMARY_STEP_THRESHOLD_PAGES
    {
        need.next_power_of_two().min(capacity)
    } else {
        need.next_multiple_of(SUMMARY_GROWTH_STEP_PAGES)
            .min(capacity)
    }
}

fn summary_prefix(rows: usize) -> std::ops::Range<usize> {
    0..rows / PAGE_ROWS * SUMMARY_WORDS
}

/// Summary words of one visit at `rows` rows, as a checkpoint saves them.
pub(crate) fn summary_words(rows: usize) -> usize {
    summary_prefix(rows).len()
}

struct ScratchLayout {
    work: usize,
    pins: usize,
}

impl ScratchLayout {
    fn new(pages: usize, has_anchors: bool) -> Self {
        let mask = pages.div_ceil(32);
        Self {
            work: NKV * SELECT_GROUPS * (pages + mask),
            pins: if has_anchors { mask } else { 0 },
        }
    }

    fn words(&self) -> usize {
        self.work + self.pins
    }

    fn pin_words(&self, pages: usize, anchors: &[usize]) -> Vec<u32> {
        let mut mask = vec![0; self.pins];
        for &page in anchors.iter().take_while(|&&page| page < pages) {
            mask[page / 32] |= 1 << (page % 32);
        }
        mask
    }
}

struct Scratch {
    buffer: DedicatedBuffer<u32>,
    pages: usize,
    layout: ScratchLayout,
}

/// `INK_KV4_SHARE_SELECT`'s pass-shared masks, `[section][entry][SELECT_GROUPS][NKV][words]`
/// with `words` for the scratch's pages, and per entry the (first row, rows, scratch
/// generation) of the leader's selection it holds.
struct SharedMasks {
    buffer: DedicatedBuffer<u32>,
    entry_words: usize,
    stamps: Box<[Option<(usize, usize, u64)>]>,
}

impl SharedMasks {
    fn entry_words(pages: usize) -> usize {
        SELECT_GROUPS * NKV * pages.div_ceil(32)
    }

    fn words(pages: usize) -> usize {
        SHARE_SECTIONS * SHARE_ENTRIES * Self::entry_words(pages)
    }
}

pub(crate) struct Selection {
    top: usize,
    capacity: usize,
    anchors: Box<[usize]>,
    summaries: [Option<DedicatedBuffer<u32>>; N_SLOT],
    /// `INK_KV4_SCORER=kmeans`: k-means clusters 4-7 per page and KV head, grown with `summaries`.
    km: [Option<DedicatedBuffer<u32>>; N_SLOT],
    kmeans: bool,
    scratch: Option<Scratch>,
    share: ShareSelect,
    shared: Option<SharedMasks>,
    /// Bumped whenever the scratch (and the shared masks) are reallocated.
    generation: u64,
    share_stats: ShareStats,
}

/// `INK_KV4_SHARE_SELECT`: follower selections reused from their leader, and made alone
/// because the leader's masks for the same rows were not there. Reported when dropped.
#[derive(Default)]
struct ShareStats {
    reused: u64,
    alone: u64,
}

impl Drop for ShareStats {
    fn drop(&mut self) {
        if self.reused + self.alone != 0 {
            eprintln!(
                "[inkspren] INK_KV4_SHARE_SELECT: {} selections reused from an earlier pass, {} made alone",
                self.reused, self.alone
            );
        }
    }
}

impl Selection {
    pub fn new(
        _device: &Device,
        top: Option<usize>,
        limit: usize,
        anchors: &[usize],
    ) -> Result<Self> {
        let capacity = limit.div_ceil(PAGE_ROWS);
        if !(1..=super::super::super::MAX_POSITION_ROWS).contains(&limit)
            || top.is_some_and(|k| k > 128 || anchors.len() > k)
        {
            return Err(crate::CacheError::WhtInvalidConfig.into());
        }
        let mut anchors = anchors.to_vec();
        anchors.sort_unstable();
        if anchors.last().is_some_and(|&page| page >= capacity)
            || anchors.windows(2).any(|pages| pages[0] == pages[1])
        {
            return Err(crate::CacheError::WhtInvalidAnchor.into());
        }
        Ok(Self {
            top: top.unwrap_or(capacity),
            capacity,
            anchors: anchors.into_boxed_slice(),
            summaries: std::array::from_fn(|_| None),
            km: std::array::from_fn(|_| None),
            kmeans: kv4_scorer_kmeans(),
            scratch: None,
            share: kv4_share_select(),
            shared: None,
            generation: 0,
            share_stats: ShareStats::default(),
        })
    }

    fn bytes(&self) -> usize {
        self.scratch
            .as_ref()
            .map_or(0, |s| s.buffer.buffer().num_bytes())
            + self.shared.as_ref().map_or(0, |m| m.buffer.buffer().num_bytes())
            + self
                .summaries
                .iter()
                .chain(self.km.iter())
                .flatten()
                .map(|b| b.buffer().num_bytes())
                .sum::<usize>()
    }

    fn allocate(
        device: &Device,
        words: usize,
        error: &'static str,
    ) -> Result<DedicatedBuffer<u32>> {
        Ok(DedicatedBuffer::allocate_words(&device.stream, words)?
            .ok_or(crate::CacheError::AllocationFailed { buffer: error })?)
    }

    fn scratch_growth(&self, end: usize) -> Option<usize> {
        let logical = end.div_ceil(PAGE_ROWS);
        (self.top > 0
            && logical > self.top
            && self.scratch.as_ref().is_none_or(|s| s.pages < logical))
        .then(|| allocation_pages(logical, self.capacity))
    }

    /// Pages the slot's summary buffers must grow to for `end` rows, if they must.
    fn summary_pages(&self, slot: usize, end: usize) -> Option<usize> {
        let complete = end / PAGE_ROWS;
        if complete == 0
            || self.summaries[slot]
                .as_ref()
                .is_some_and(|a| a.buffer().len() >= complete * SUMMARY_WORDS)
        {
            None
        } else {
            Some(summary_allocation_pages(complete, self.capacity))
        }
    }

    /// Words per page of the slot's summary buffers: the WHT2 summaries, plus the k-means
    /// clusters 4-7 under `INK_KV4_SCORER=kmeans`.
    fn summary_page_words(&self) -> usize {
        SUMMARY_WORDS + if self.kmeans { KM_WORDS } else { 0 }
    }

    /// Words the slot's summary buffers grow by for `end` rows (both buffers), for VRAM checks.
    fn summary_growth(&self, slot: usize, end: usize) -> usize {
        self.summary_pages(slot, end).map_or(0, |pages| pages * self.summary_page_words())
    }

    fn scratch_growth_bytes(&self, end: usize) -> usize {
        self.scratch_growth(end).map_or(0, |pages| {
            (ScratchLayout::new(pages, !self.anchors.is_empty()).words() + self.shared_words(pages))
                * size_of::<u32>()
        })
    }

    fn shared_words(&self, pages: usize) -> usize {
        if self.share == ShareSelect::Off { 0 } else { SharedMasks::words(pages) }
    }

    fn grow(
        &mut self,
        device: &Device,
        mut occupied: usize,
        slot: usize,
        previous_rows: usize,
        end: usize,
    ) -> Result<()> {
        let logical = end.div_ceil(PAGE_ROWS);
        assert!(logical <= self.capacity);
        if let Some(pages) = self.scratch_growth(end) {
            let layout = ScratchLayout::new(pages, !self.anchors.is_empty());
            let bytes = layout.words() * size_of::<u32>();
            device.check_required_kv(occupied, bytes)?;
            let mut buffer =
                Self::allocate(device, layout.words(), "WHT selector allocation failed")?;
            if layout.pins != 0 {
                let mask = layout.pin_words(pages, &self.anchors);
                let uploaded = device
                    .stream
                    .memcpy_htod(&mask, &mut buffer.buffer_mut().slice_mut(layout.work..));
                let drained = device.stream.synchronize();
                uploaded?;
                drained?;
            } else if self.scratch.is_some() {
                device.stream.synchronize()?;
            }
            if let Some(old) = self.scratch.replace(Scratch {
                buffer,
                pages,
                layout,
            }) {
                occupied -= old.buffer.buffer().num_bytes();
                old.buffer.retire()?;
            }
            occupied += bytes;
            self.generation += 1;
            let shared = self.shared_words(pages);
            if shared != 0 {
                if let Some(old) = self.shared.take() {
                    occupied -= old.buffer.buffer().num_bytes();
                    old.buffer.retire()?;
                }
                device.check_required_kv(occupied, shared * size_of::<u32>())?;
                let buffer = Self::allocate(device, shared, "WHT shared selection allocation failed")?;
                occupied += shared * size_of::<u32>();
                self.shared = Some(SharedMasks {
                    buffer,
                    entry_words: SharedMasks::entry_words(pages),
                    stamps: vec![None; SHARE_SECTIONS * SHARE_ENTRIES].into_boxed_slice(),
                });
            }
        }

        let Some(pages) = self.summary_pages(slot, end) else {
            return Ok(());
        };
        device.check_required_kv(occupied, pages * self.summary_page_words() * size_of::<u32>())?;
        let mut buffers = vec![(&mut self.summaries[slot], SUMMARY_WORDS, "WHT summary allocation failed")];
        if self.kmeans {
            buffers.push((&mut self.km[slot], KM_WORDS, "WHT k-means summary allocation failed"));
        }
        for (owner, page_words, error) in buffers {
            let mut next = Self::allocate(device, pages * page_words, error)?;
            if let Some(old) = owner.as_ref() {
                let prefix = 0..previous_rows / PAGE_ROWS * page_words;
                let copied = if prefix.is_empty() {
                    Ok(())
                } else {
                    device.stream.memcpy_dtod(
                        &old.buffer().slice(prefix.clone()),
                        &mut next.buffer_mut().slice_mut(prefix),
                    )
                };
                let drained = device.stream.synchronize();
                copied?;
                drained?;
            }
            if let Some(old) = owner.replace(next) {
                old.retire()?;
            }
        }
        Ok(())
    }

    /// Issues `slot`'s attention over rows `first..first + rows` with its selector arguments.
    /// `issue`'s flag says the masks are already in place (`INK_KV4_SHARE_SELECT`: an earlier
    /// pass selected for these rows), so the selector kernels must not run.
    pub fn dispatch<T>(
        &mut self,
        device: &mut Device,
        slot: usize,
        first: usize,
        rows: usize,
        base: WhtArgs,
        issue: impl FnOnce(&mut Device, SparseArgs, bool) -> Result<T>,
    ) -> Result<T> {
        let far = far_pages(first);
        let stream = device.stream.clone();
        let role = (self.top > 0 && self.top < far).then(|| share_role(self.share, slot)).flatten();
        let (masks, reuse, mw) = match (role, self.shared.as_mut()) {
            (Some(role), Some(shared)) => {
                let section = match role { ShareRole::Lead(s) | ShareRole::Follow(s) => s };
                let entry = section * SHARE_ENTRIES + (first / PAGE_ROWS) % SHARE_ENTRIES;
                let stamp = Some((first, rows, self.generation));
                let (ptr, guard) = shared.buffer.buffer_mut().device_ptr_mut(&stream);
                let address = ptr as usize + entry * shared.entry_words * size_of::<u32>();
                match role {
                    ShareRole::Lead(_) => {
                        shared.stamps[entry] = stamp;
                        (address, false, Some(guard))
                    }
                    ShareRole::Follow(_) if shared.stamps[entry] == stamp => {
                        self.share_stats.reused += 1;
                        (address, true, Some(guard))
                    }
                    ShareRole::Follow(_) => {
                        if self.share_stats.alone == 0 {
                            eprintln!("[inkspren] INK_KV4_SHARE_SELECT: slot {slot} rows {first}+{rows}: \
                                       no leader selection for these rows, selecting alone");
                        }
                        self.share_stats.alone += 1;
                        (0, false, None)
                    }
                }
            }
            _ => (0, false, None),
        };
        let (summary, sw) = self.summaries[slot].as_mut().map_or((0, None), |owner| {
            let (ptr, guard) = owner.buffer_mut().device_ptr_mut(&stream);
            (ptr as usize, Some(guard))
        });
        let (km, kw) = self.km[slot].as_mut().map_or((0, None), |owner| {
            let (ptr, guard) = owner.buffer_mut().device_ptr_mut(&stream);
            (ptr as usize, Some(guard))
        });
        let (work, pins, ww) = if self.top > 0 && self.top < far {
            let scratch = self
                .scratch
                .as_mut()
                .expect("reserved sparse selector scratch");
            assert!(far <= scratch.pages);
            let (ptr, guard) = scratch.buffer.buffer_mut().device_ptr_mut(&stream);
            let work = ptr as usize;
            let pins = if scratch.layout.pins == 0 {
                0
            } else {
                work + scratch.layout.work * size_of::<u32>()
            };
            (work, pins, Some(guard))
        } else {
            (0, 0, None)
        };
        let args = SparseArgs {
            base,
            summary: address(summary),
            work: address(work),
            pins: address(pins),
            counters: [0, 0],
            style: 1,
            far: far as u32,
            top: self.top as u32,
            words: far.div_ceil(32) as u32,
            masks: address(masks),
            km: address(km),
        };
        let result = issue(device, args, reuse);
        drop((sw, kw, ww, mw));
        result
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Mode {
    #[cfg(test)]
    K3V2 = 3,
    Kv4 = 4,
}

impl Mode {
    /// Bytes per row of one KV head's key and value codes.
    const fn code_bytes(self) -> [usize; 2] {
        match self {
            #[cfg(test)]
            Self::K3V2 => [48, 32],
            Self::Kv4 => [64, 64],
        }
    }

    /// One KV head's four regions in a page, `{offset of head 0, head stride, bytes}`:
    /// key codes, value codes, key scales, value scales (`wht_pool.h` `Layout`).
    pub(crate) const fn head_regions(self) -> [[u32; 3]; 4] {
        let [k, v] = self.code_bytes();
        let plane = NKV * PAGE_ROWS;
        let scales = plane * (k + v);
        let s = PAGE_ROWS * size_of::<u16>();
        [
            [0, (PAGE_ROWS * k) as u32, (PAGE_ROWS * k) as u32],
            [(plane * k) as u32, (PAGE_ROWS * v) as u32, (PAGE_ROWS * v) as u32],
            [scales as u32, s as u32, s as u32],
            [(scales + plane * size_of::<u16>()) as u32, s as u32, s as u32],
        ]
    }

    pub(crate) const fn page_bytes(self) -> usize {
        (match self {
            #[cfg(test)]
            Self::K3V2 => 84,
            Self::Kv4 => 132,
        }) * NKV
            * PAGE_ROWS
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct WhtArgs {
    pub chunk: PagedArgs,
    pub visit: u32,
    pub mode: Mode,
    pub page_start: u32,
    pub valid_rows: u32,
    pub first_row: u32,
    pub row_count: u32,
    /// KV4 format v2 (lever 22): `V2_GRID` | `V2_CENTER`, 0 for v1.
    pub v2: u32,
    /// Device address of the rotated mean keys, `[visit][NKV][HD]` FP32 (`V2_CENTER`).
    pub mu: [u32; 2],
}
const _: () = assert!(size_of::<WhtArgs>() == 736 && align_of::<WhtArgs>() == 4);
// The layout consists of initialized 32-bit words and contains no pointers.
unsafe impl Argument for WhtArgs {}

pub(crate) enum Page {
    Device(DevicePage),
    Backed(cold::Location),
}

#[derive(Default)]
pub(crate) struct Visit {
    pub(crate) rows: usize,
    pub(crate) pages: Vec<Page>,
    pub(crate) first_device: usize,
    pub(crate) table: Option<Buffer<u64>>,
}

/// The expert annex leaves room for this many rows of decode, then it is sized again.
pub(crate) const ANNEX_ROWS: usize = 4096;

/// `INK_LONG_ANNEX`: the row up to which a spilled KV cache lends VRAM to the expert annex; 0
/// turns it off.
#[cfg(any(feature = "rocm", feature = "cuda"))]
fn lend_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("INK_LONG_ANNEX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(262_144)
    })
}

pub(crate) struct Recent {
    pub states: Buffer<f32>,
    scratch: DevicePage,
}

impl Drop for Recent {
    fn drop(&mut self) {
        crate::cache::fence_for_drop(self.scratch.buffer().stream());
    }
}

pub(crate) struct Pool {
    pub(crate) mode: Mode,
    pub(crate) visits: [Visit; N_SLOT],
    pages: usize,
    pub partial: Option<Buffer<f32>>,
    pub selection: Option<Selection>,
    pub cold: cold::Cold,
    pub fetch: Option<Buffer<u32>>,
    pub recent: Option<Recent>,
    payload_cap: Option<usize>,
    /// `INK_KV4_GPU_PAGES`: the device page count is held at the cap (see `crate::pin`).
    pinned_pages: Option<usize>,
    trial: Option<Trial>,
    /// KV4 format v2 flags (`kv4_v2`), fixed for the pool's life.
    pub(crate) v2: u32,
    /// `V2_CENTER`: the rotated mean keys on the device, `[visit][NKV][HD]` FP32.
    mean_keys: Option<Buffer<f32>>,
    /// VRAM a snapshot restore leaves free for the next prefill's arena (lever 26); 0 = none.
    restore_keep_free: usize,
}

impl Pool {
    pub fn new(
        mode: Mode,
        limit: usize,
        visits: usize,
        payload_cap: Option<usize>,
    ) -> Result<Self> {
        let bytes =
            u64::try_from(limit.div_ceil(PAGE_ROWS))? * visits as u64 * mode.page_bytes() as u64;
        let pinned_pages = crate::pin::kv4_gpu_pages()?;
        let payload_cap = pinned_pages.map(|pages| pages * mode.page_bytes()).or(payload_cap);
        Ok(Self {
            mode,
            visits: std::array::from_fn(|_| Visit::default()),
            pages: 0,
            partial: None,
            selection: None,
            cold: cold::Cold::new(cold::Backing::new(mode.page_bytes(), bytes, bytes, None))
                .with_regions(mode.head_regions())
                .with_cache_reserve(2048),
            fetch: None,
            recent: None,
            payload_cap,
            pinned_pages,
            trial: None,
            v2: kv4_format(),
            mean_keys: None,
            restore_keep_free: 0,
        })
    }

    pub(crate) fn set_restore_keep_free(&mut self, bytes: usize) {
        self.restore_keep_free = bytes;
    }

    /// The device address of the rotated mean keys (`V2_CENTER`), uploaded on first use; 0
    /// without centring.
    pub(crate) fn mean_keys(&mut self, device: &Device) -> Result<usize> {
        if self.v2 & V2_CENTER == 0 {
            return Ok(0);
        }
        if self.mean_keys.is_none() {
            let table = rotated_mean_keys();
            device.check_required_kv(0, table.len() * size_of::<f32>())?;
            self.mean_keys = Some(device.stream.clone_htod(&table)?);
        }
        let (ptr, _guard) = self.mean_keys.as_ref().unwrap().device_ptr(&device.stream);
        Ok(ptr as usize)
    }

    /// Logs, once, that VRAM did not hold the pinned device page count.
    fn pin_short(&self, row: usize, why: &str) {
        static SHORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if let Some(pinned) = self.pinned_pages {
            crate::pin::not_held(&SHORT, || {
                format!("{}={pinned}: {} device pages at row {row} ({why})",
                    crate::pin::KV4_GPU_PAGES, self.pages)
            });
        }
    }

    pub fn bytes(&self) -> usize {
        self.pages * self.mode.page_bytes()
    }

    pub fn allocation(&self) -> usize {
        self.bytes()
            + self.selection.as_ref().map_or(0, Selection::bytes)
            + self.partial.as_ref().map_or(0, Buffer::num_bytes)
            + self.fetch.as_ref().map_or(0, Buffer::num_bytes)
            + self.mean_keys.as_ref().map_or(0, Buffer::num_bytes)
            + self.cold.workspace()[0]
            + self.recent.as_ref().map_or(0, |recent| {
                recent.states.num_bytes() + recent.scratch.buffer().num_bytes()
            })
            + self
                .visits
                .iter()
                .filter_map(|v| v.table.as_ref())
                .map(Buffer::num_bytes)
                .sum::<usize>()
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(crate) fn enable_recent(&mut self, device: &Device, overhead: usize) -> Result<()> {
        let words = super::super::super::paged_attention::MAX_QUERIES * PARTIAL_WORDS;
        let bytes = self.mode.page_bytes();
        let base = words * size_of::<f32>() + bytes;
        device.check_required_kv(overhead, base + self.cold.staging_pending_bytes())?;
        device.check_live_packed_growth(overhead, 0, base)?;
        let scratch = DevicePage::allocate_words(&device.stream, bytes / size_of::<u16>())?
            .ok_or(crate::CacheError::AllocationFailed { buffer: "WHT conversion page" })?;
        self.recent = Some(Recent { states: device.stream.alloc_zeros(words)?, scratch });
        Ok(())
    }

    #[cfg(all(test, any(feature = "rocm", feature = "cuda")))]
    pub(crate) fn restrict_backing(&mut self, ram: Option<u64>, file: Option<u64>) {
        self.cold.restrict_backing(ram, file);
    }

    // Imported pages are complete. Packed history ends on a page boundary;
    // the unchanged recent ring (FP16 or KV8) owns everything after it.
    pub(crate) fn import_until(
        &mut self, device: &Device, overhead: usize, slot: usize,
        [k, v, cap]: [usize; 3], pos: usize, encoding: super::super::Encoding, migrating: bool,
    ) -> Result<()> {
        let previous = self.visits[slot].rows;
        let count = far_pages(pos);
        let end = count * PAGE_ROWS;
        assert!(previous <= end);
        if previous == end { return Ok(()); }
        let occupied = overhead + self.allocation();
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        let selection = self.selection.as_ref().expect("recent mode needs selection");
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        device.check_live_packed_growth(
            occupied,
            self.backing_bytes().into_iter().sum::<u64>() as usize + self.cold.workspace()[1],
            ((end - previous) / PAGE_ROWS) * self.mode.page_bytes()
                + 2 * self.cold.staging_pending_bytes()
                + selection.scratch_growth_bytes(end)
                + selection.summary_growth(slot, end) * size_of::<u32>()
                + self.page_growth(slot, end)?.1 * size_of::<u64>()
                + self.fetch_growth(end)? * size_of::<u32>()
                + self.next_partial_bytes(end),
        )?;
        let metadata = self.selection.as_ref().map_or(0, |s| {
            s.scratch_growth_bytes(end) + s.summary_growth(slot, end) * size_of::<u32>()
        });
        let occupied = if metadata != 0 && self.shrink_cold_cache_for(device, overhead, metadata)? {
            overhead + self.allocation()
        } else {
            occupied
        };
        self.selection.as_mut().unwrap().grow(device, occupied, slot, previous, end)?;
        // One union mask per KV head.
        let words = NKV * count.div_ceil(32);
        if words != 0 && self.fetch.as_ref().is_none_or(|f| f.len() < words) {
            let len = table_capacity(words)?;
            device.check_required_kv(overhead + self.allocation(), len * size_of::<u32>())?;
            self.fetch = Some(device.stream.alloc_zeros(len)?);
        }
        self.reserve_decode_partial(device, overhead, end)?;
        let vw = encoding.vector_words();
        let stride = cap * vw;
        for index in previous / PAGE_ROWS..count {
            let physical = index * PAGE_ROWS % cap;
            assert!(physical + PAGE_ROWS <= cap);
            let charge = overhead + self.allocation();
            let mut resident = None;
            if !migrating {
                let free = device.pager_headroom(charge, self.headroom_reserve())?.available();
                let (_, len) = self.page_growth(slot, end)?;
                if self.payload_room(free.saturating_sub(len * size_of::<u64>())) > 0 {
                    resident = DevicePage::allocate_words(&device.stream, self.mode.page_bytes() / size_of::<u16>())?;
                }
                if resident.is_none() {
                    resident = self.evict(device, overhead)?;
                }
                if resident.is_some() && len != 0 {
                    device.check_required_kv(overhead + self.allocation(), len * size_of::<u64>() + self.mode.page_bytes())?;
                    let mut next = device.stream.alloc_zeros(len)?;
                    let visit = &mut self.visits[slot];
                    if let Some(previous) = &visit.table {
                        device.stream.memcpy_dtod(previous, &mut next.slice_mut(..previous.len()))?;
                    }
                    visit.table = Some(next);
                }
            }
            let mean_keys = self.mean_keys(device)?;
            let charge = overhead + self.allocation();
            let scratch = &mut self.recent.as_mut().unwrap().scratch;
            let owner = resident.as_mut().unwrap_or(scratch);
            let selection = self.selection.as_mut().unwrap();
            let summary = selection.summaries[slot].as_mut().unwrap();
            let km = selection.km[slot].as_mut().map(|b| b.buffer_mut());
            device.import_wht_page(owner.buffer_mut(), summary.buffer_mut(), km, slot,
                                   [k + physical * vw, v + physical * vw, stride], index,
                                   encoding.is_kv8(), self.v2, mean_keys)?;
            let visit = &mut self.visits[slot];
            let page = if let Some(owner) = resident {
                device.publish_page_encoding(owner.buffer(), visit.table.as_mut().unwrap(), index, false)?;
                self.pages += 1;
                Page::Device(owner)
            } else {
                let location = self.cold.spill(&device.stream, scratch.buffer(), |bytes| {
                    device.check_required_kv(charge, bytes)
                })?;
                assert_eq!(visit.first_device, index);
                visit.first_device += 1;
                Page::Backed(location)
            };
            visit.pages.push(page);
            visit.rows += PAGE_ROWS;
        }
        Ok(())
    }

    /// Hybrid decode fills VRAM with resident pages up to the live headroom, so selector
    /// metadata grows inside that headroom. A summary doubling can outgrow it (8 slots ×
    /// 27 → 54.5 MB at 2^20 rows), so cold-cache segments go back while fewer than
    /// `bytes` plus a margin are physically free. The cache only holds copies of host pages:
    /// this costs hits, not data. Returns whether the cache shrank.
    fn shrink_cold_cache_for(&mut self, device: &Device, overhead: usize, bytes: usize) -> Result<bool> {
        const MARGIN: usize = 64 << 20;
        let mut shrunk = false;
        loop {
            let room = device.pager_headroom(overhead + self.allocation(), 0)?;
            if room.hip_free.min(room.pci_free) >= bytes + MARGIN || self.cold.shrink_cache(&device.stream)? == 0 {
                return Ok(shrunk);
            }
            shrunk = true;
        }
    }

    pub fn reserve_decode_partial(
        &mut self,
        device: &Device,
        overhead: usize,
        end: usize,
    ) -> Result<()> {
        if self.partial.is_none() && fold_shape(end.div_ceil(PAGE_ROWS), 1).1 > 1 {
            device.check_required_kv(
                overhead + self.allocation(),
                B1_PARTIAL_WORDS * size_of::<f32>(),
            )?;
            self.partial = Some(device.stream.alloc_zeros(B1_PARTIAL_WORDS)?);
        }
        Ok(())
    }

    #[cfg(feature = "serve")]
    pub(crate) fn serving_memory(&self) -> (usize, usize, usize, usize) {
        let [ram, disk] = self.backing_bytes();
        let rows = self.visits.iter().map(|visit| visit.rows).sum();
        (self.bytes(), ram as usize, disk as usize, rows)
    }

    #[cfg(feature = "serve")]
    pub(crate) fn host_workspace(&self) -> usize {
        self.cold.workspace()[1]
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(crate) fn serving_backing_bytes(&self) -> usize {
        self.backing_bytes().into_iter().sum::<u64>() as usize + self.cold.workspace()[1]
    }

    pub fn backing_bytes(&self) -> [u64; 2] {
        self.cold.bytes()
    }

    fn page_growth(&self, slot: usize, end: usize) -> Result<(usize, usize)> {
        let visit = &self.visits[slot];
        let logical = end.div_ceil(PAGE_ROWS);
        let count = logical.saturating_sub(visit.pages.len());
        let table = if visit.table.as_ref().is_none_or(|t| t.len() < logical) {
            table_capacity(logical)?
        } else {
            0
        };
        Ok((count, table))
    }

    fn eviction_slot(&self) -> Option<usize> {
        self.visits
            .iter()
            .enumerate()
            .filter(|(slot, visit)| {
                let rows = self.trial.as_ref().filter(|t| t.slots[*slot])
                    .map_or(visit.rows, |t| t.pos);
                let sealed = if self.recent.is_some() { rows / PAGE_ROWS } else { far_pages(rows) };
                visit.first_device < sealed
            })
            .min_by_key(|(_, visit)| visit.first_device)
            .map(|(slot, _)| slot)
    }

    fn evict(&mut self, device: &Device, overhead: usize) -> Result<Option<DevicePage>> {
        let Some(slot) = self.eviction_slot() else {
            return Ok(None);
        };
        let charge = overhead + self.allocation();
        let visit = &mut self.visits[slot];
        let entry = &mut visit.pages[visit.first_device];
        let Page::Device(owner) = entry else {
            unreachable!("hot range starts here")
        };
        let location = self.cold.spill(&device.stream, owner.buffer(), |bytes| {
            device.check_required_kv(charge, bytes)
        })?;
        let Page::Device(owner) = std::mem::replace(entry, Page::Backed(location)) else {
            unreachable!()
        };
        self.pages -= 1;
        visit.first_device += 1;
        Ok(Some(owner))
    }

    fn payload_room(&self, available: usize) -> usize {
        let bytes = self.payload_cap.map_or(available, |cap| {
            available.min(cap.saturating_sub(self.bytes()))
        });
        bytes / self.mode.page_bytes()
    }

    fn headroom_reserve(&self) -> usize {
        self.cold.staging_pending_bytes()
            + self
                .cold
                .proportional_cache_reserve_bytes(self.pages, self.payload_cap)
    }

    /// Whether the whole prompt's pages fit in VRAM. With `scratch` (the narrowest wide
    /// arena), they must also fit together with the cold-cache tier that their count
    /// reserves (`headroom_reserve` grows with resident pages), and leave room for that
    /// arena: the arena may use the cold-cache reserve, since it is freed before decode.
    /// Without the arena the prompt would prefill at B256, ~1.5x slower than a wide
    /// prefill that spills its oldest pages.
    pub fn can_reserve_prefill(
        &self,
        device: &Device,
        overhead: usize,
        slots: impl Iterator<Item = usize>,
        end: usize,
        next: usize,
        scratch: Option<usize>,
    ) -> Result<bool> {
        // Wide scratch is optional. Admit it only after reserving a fully resident
        // prefill; otherwise let real chunk boundaries seal pages before recycling.
        if self.trial.is_some() || self.cold.bytes() != [0, 0] {
            return Ok(false);
        }
        let mut payload = 0;
        let mut workspace =
            self.next_partial_bytes(next) + self.fetch_growth(end)? * size_of::<u32>();
        if let Some(selection) = &self.selection {
            workspace += selection.scratch_growth_bytes(end);
        }
        for slot in slots {
            let (count, table) = self.page_growth(slot, end)?;
            payload += count;
            workspace += table * size_of::<u64>();
            workspace += self
                .selection
                .as_ref()
                .map_or(0, |s| s.summary_growth(slot, end) * size_of::<u32>());
        }
        let occupied = overhead + self.allocation();
        let Some(scratch) = scratch else {
            let free = device.pager_headroom(occupied, self.headroom_reserve())?.available();
            return Ok(workspace <= free && payload <= self.payload_room(free - workspace));
        };
        let reserve = self.cold.staging_pending_bytes()
            + self
                .cold
                .proportional_cache_reserve_bytes(self.pages + payload, self.payload_cap);
        let free = device.pager_headroom(occupied, reserve)?.available();
        let physical_total = physical_prefill_bytes(workspace, payload, self.mode.page_bytes());
        let fits = physical_total <= free && payload <= self.payload_room(free - workspace);
        let arena_room = device
            .physical_headroom(0)?
            .available()
            .saturating_sub(physical_total);
        Ok(fits && arena_room >= scratch)
    }

    /// VRAM that decode from here to row `end` won't need, or `None` if this pool has spilled
    /// pages or would spill some on the way: then its cold cache wants the VRAM.
    pub(crate) fn decode_spare(
        &self,
        device: &Device,
        overhead: usize,
        slots: impl Iterator<Item = usize>,
        end: usize,
    ) -> Result<Option<usize>> {
        if self.trial.is_some() || self.recent.is_some() || self.cold.bytes() != [0, 0] {
            return Ok(None);
        }
        let mut payload = 0;
        let mut workspace =
            self.next_partial_bytes(end) + self.fetch_growth(end)? * size_of::<u32>();
        if let Some(selection) = &self.selection {
            workspace += selection.scratch_growth_bytes(end);
        }
        for slot in slots {
            let (count, table) = self.page_growth(slot, end)?;
            payload += count;
            workspace += table * size_of::<u64>();
            workspace += self
                .selection
                .as_ref()
                .map_or(0, |s| s.summary_growth(slot, end) * size_of::<u32>());
        }
        let reserve = self.cold.staging_pending_bytes()
            + self
                .cold
                .proportional_cache_reserve_bytes(self.pages + payload, self.payload_cap);
        let needed = physical_prefill_bytes(workspace, payload, self.mode.page_bytes());
        let room = device.pager_headroom(overhead + self.allocation(), reserve)?.available();
        if needed > room || payload > self.payload_room(room - workspace) {
            return Ok(None);
        }
        // The reserve is for a cold cache, which only a spill needs, so an annex may use it.
        Ok(Some(device.physical_headroom(0)?.available() - needed))
    }

    /// Physical VRAM reserve required for KV metadata, cold staging/cache, and a minimal
    /// unsealed working window when running wide prefill over a spilling prompt.
    pub fn spilling_prefill_reserve_bytes(
        &self,
        slots: impl Iterator<Item = usize>,
        end: usize,
        next: usize,
    ) -> Result<Option<usize>> {
        if self.trial.is_some() {
            return Ok(None);
        }
        let mut workspace =
            self.next_partial_bytes(next) + self.fetch_growth(end)? * size_of::<u32>();
        if let Some(selection) = &self.selection {
            workspace += selection.scratch_growth_bytes(end);
        }
        for slot in slots {
            let (_, table) = self.page_growth(slot, end)?;
            workspace += table * size_of::<u64>();
            workspace += self
                .selection
                .as_ref()
                .map_or(0, |s| s.summary_growth(slot, end) * size_of::<u32>());
        }
        let min_working = (128 * self.mode.page_bytes()).saturating_sub(self.bytes());
        let reserve = workspace
            + self.cold.staging_pending_bytes()
            + self.cold.cache_reserve_bytes()
            + min_working;
        Ok(Some(reserve))
    }

    /// Decode selects far pages through the cold cache, so once prefill scratch is gone the
    /// cache takes the VRAM that KV metadata over the next 64K rows, a 128-page working window
    /// and new pages will not need. Called from decode while this pool has cold pages.
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(crate) fn grow_cold_cache(&mut self, device: &Device, overhead: usize) -> Result<()> {
        const MARGIN: usize = 64 << 20;
        if !self.cold.cache_growth_due() {
            return Ok(());
        }
        let rows = self.visits.iter().map(|visit| visit.rows).max().unwrap_or(0);
        let limit = self.selection.as_ref().map_or(rows, |s| s.capacity * PAGE_ROWS);
        let end = (rows + 65_536).min(limit).max(rows);
        let slots = (0..N_SLOT).filter(|&slot| self.visits[slot].rows > 0).collect::<Vec<_>>();
        let Some(keep) = self.spilling_prefill_reserve_bytes(slots.into_iter(), end, end)? else {
            return Ok(());
        };
        let free = device
            .pager_headroom(overhead + self.allocation(), self.headroom_reserve() + keep + MARGIN)?
            .available();
        let can_lend = self.can_lend(rows + ANNEX_ROWS);
        if !can_lend && device.annex_bytes() == 0 {
            // `Engine::renew_annex` does the same, but only runs while one request is active.
            self.cold.reclaim_lent(&device.stream)?;
        }
        let lend = can_lend.then(|| device.annex_loan()).flatten();
        self.cold.grow_cache(&device.stream, free, lend)
    }

    /// Whether the expert annex gets the VRAM that the cold cache would grow by. Up to
    /// `lend_rows` the kept frames hold what decode reads, or nearly.
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    fn can_lend(&self, rows: usize) -> bool {
        self.trial.is_none()
            && self.recent.is_none()
            && self.pinned_pages.is_none()
            // Decode must never want more pages of a head than the kept frames.
            && self.selection.as_ref().is_some_and(|s| s.top <= cold::LEND_FROM_PAGES)
            && rows <= lend_rows()
    }

    /// VRAM that the expert annex must leave of the loan for decode up to row `end`; `None` where
    /// the cold cache needs the loan itself and has taken it back. Asked without an annex.
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(crate) fn lent_spare(
        &mut self,
        device: &Device,
        slots: impl Iterator<Item = usize>,
        end: usize,
    ) -> Result<Option<usize>> {
        if !self.can_lend(end) {
            self.cold.reclaim_lent(&device.stream)?;
            return Ok(None);
        }
        // `shrink_cache` can pop the loan inside a step, and that step allocates its KV metadata
        // and at most one page per slot while the annex is still there.
        let mut metadata =
            self.next_partial_bytes(end) + self.fetch_growth(end)? * size_of::<u32>();
        if let Some(selection) = &self.selection {
            metadata += selection.scratch_growth_bytes(end);
        }
        for slot in slots {
            metadata += self.mode.page_bytes()
                + self.page_growth(slot, end)?.1 * size_of::<u64>()
                + self
                    .selection
                    .as_ref()
                    .map_or(0, |s| s.summary_growth(slot, end) * size_of::<u32>());
        }
        Ok(Some(metadata))
    }

    fn fetch_growth(&self, end: usize) -> Result<usize> {
        // Bound union capacity by occupied rows, including a prefix that may be evicted now.
        let words = NKV * far_pages(end).div_ceil(32);
        if self.selection.is_some()
            && words != 0
            && self.fetch.as_ref().is_none_or(|f| f.len() < words)
        {
            table_capacity(words)
        } else {
            Ok(0)
        }
    }

    fn next_partial_bytes(&self, end: usize) -> usize {
        if self.partial.is_none() && end.div_ceil(PAGE_ROWS) > B1_PAGES_PER_TILE {
            B1_PARTIAL_WORDS * size_of::<f32>()
        } else {
            0
        }
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(crate) fn begin_trial(
        &mut self,
        device: &Device,
        overhead: usize,
        slots: impl Iterator<Item = usize>,
        pos: usize,
        rows: usize,
    ) -> Result<()> {
        assert!(self.trial.is_none() && self.recent.is_none());
        assert!((1..=crate::schedule::verify_graph::WIDTH).contains(&rows));
        let end = pos + rows;
        let mut trial = Trial { pos, end, slots: [false; N_SLOT] };
        for slot in slots {
            assert_eq!(self.visits[slot].rows, pos);
            self.reserve(device, overhead, slot, end)?;
            trial.slots[slot] = true;
        }
        self.trial = Some(trial);
        Ok(())
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(crate) fn finish_trial(&mut self, keep: usize) {
        let trial = self.trial.take().expect("active packed trial");
        assert!(keep <= trial.end - trial.pos);
        for (slot, visit) in self.visits.iter_mut().enumerate() {
            if trial.slots[slot] {
                assert!(visit.rows <= trial.end && trial.pos + keep <= visit.rows);
                visit.rows = trial.pos + keep;
            }
        }
    }

    pub fn reserve(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
    ) -> Result<()> {
        if let Some(trial) = &self.trial {
            assert!(trial.slots[slot] && end <= trial.end);
            assert!(end.div_ceil(PAGE_ROWS) <= self.visits[slot].pages.len());
        } else {
            assert!(self.reserve_pages(device, overhead, slot, end, true)?);
        }
        Ok(())
    }

    pub fn reserve_prefill(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
    ) -> Result<bool> {
        self.reserve_pages(device, overhead, slot, end, false)
    }

    fn reserve_pages(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
        spill: bool,
    ) -> Result<bool> {
        let previous = self.visits[slot].rows;
        let (count, table_len) = self.page_growth(slot, end)?;
        let partial = if end - previous == 1 {
            self.next_partial_bytes(end)
        } else {
            0
        };
        let selection = self.selection.as_ref().map_or(0, |s| {
            s.scratch_growth_bytes(end) + s.summary_growth(slot, end) * size_of::<u32>()
        });
        let fetch_len = self.fetch_growth(end)?;
        let bytes =
            table_len * size_of::<u64>() + partial + selection + fetch_len * size_of::<u32>();
        if count == 0 && bytes == 0 {
            return Ok(true);
        }
        let free = loop {
            let free = device
                .pager_headroom(
                    overhead + self.allocation(),
                    self.headroom_reserve(),
                )?
                .available();
            if free >= bytes {
                break free;
            }
            if !spill {
                return Ok(false);
            }
            // Pinned pages stay: the cold cache gives back a segment before one spills.
            if self.pinned_pages.is_some() && self.cold.shrink_cache(&device.stream)? > 0 {
                continue;
            }
            if let Some(owner) = self.evict(device, overhead)? {
                self.pin_short(end, "KV metadata took the VRAM of a pinned page");
                owner.retire()?;
            } else if self.cold.shrink_cache(&device.stream)? > 0 {
                // No resident page is left to spill: the cold cache gives back a segment.
                // It grew into free VRAM with only the next 64K rows of metadata kept free,
                // so a summary doubling further out (8,193 pages per slot at 2^20 rows)
                // would otherwise find no room.
            } else {
                // Estimates guide placement; mandated metadata still gets an actual attempt.
                break free;
            }
        };
        if fetch_len != 0 {
            device.check_required_kv(overhead + self.allocation(), fetch_len * size_of::<u32>())?;
            self.fetch = Some(device.stream.alloc_zeros(fetch_len)?);
        }
        if partial != 0 {
            self.reserve_decode_partial(device, overhead, end)?;
        }
        let occupied = overhead + self.allocation();
        if let Some(s) = &mut self.selection {
            s.grow(device, occupied, slot, previous, end)?;
        }
        if table_len != 0 {
            device.check_required_kv(overhead + self.allocation(), table_len * size_of::<u64>())?;
            let mut next = device.stream.alloc_zeros(table_len)?;
            let visit = &mut self.visits[slot];
            if let Some(previous) = &visit.table {
                device
                    .stream
                    .memcpy_dtod(previous, &mut next.slice_mut(..previous.len()))?;
            }
            visit.table = Some(next);
        }
        let mut new_pages = self.payload_room(free.saturating_sub(bytes));
        if new_pages < self.payload_room(usize::MAX).min(count) {
            self.pin_short(end, "free VRAM holds fewer pages than the pin");
        }
        let page_words = self.mode.page_bytes() / size_of::<u16>();
        for _ in 0..count {
            let mut page = None;
            let attempted = new_pages != 0;
            if attempted {
                new_pages -= 1;
                page = DevicePage::allocate_words(
                    &device.stream,
                    page_words,
                                    )?;
            }
            let page = match page {
                Some(page) => page,
                None if !spill => return Ok(false),
                None => {
                    if attempted {
                        self.pin_short(end, "a page allocation failed");
                    }
                    // Commit the old packed bytes before moving the live range.
                    // The same-stream append can then reassign that exact allocation.
                    new_pages = 0;
                    match self.evict(device, overhead)? {
                        Some(owner) => owner,
                        None if !attempted && self.payload_room(usize::MAX) > 0 => {
                            device.check_required_kv(
                                overhead + self.allocation(),
                                self.mode.page_bytes() + self.cold.staging_pending_bytes(),
                            )?;
                            DevicePage::allocate_words(
                                &device.stream,
                                page_words,
                                                            )?
                            .ok_or(crate::CacheError::AllocationFailed {
                                buffer: "required recent WHT page",
                            })?
                        }
                        None => {
                            return Err(crate::CacheError::WhtDeviceFull.into());
                        }
                    }
                }
            };
            let visit = &mut self.visits[slot];
            let index = visit.pages.len();
            visit.pages.push(Page::Device(page));
            self.pages += 1;
            let Page::Device(page) = &visit.pages[index] else {
                unreachable!()
            };
            device.publish_page_encoding(
                page.buffer(),
                visit.table.as_mut().unwrap(),
                index,
                false,
            )?;
        }
        Ok(true)
    }
}

pub(crate) struct VisitSnapshot {
    pub(crate) slot: usize,
    pub(crate) rows: usize,
    pub(crate) pages: Vec<Vec<u16>>,
    pub(crate) summaries: Option<Vec<u32>>,
    /// `INK_KV4_SCORER=kmeans`: the k-means clusters 4-7 of the complete pages.
    pub(crate) km: Option<Vec<u32>>,
}

pub(crate) struct WhtSnapshot {
    pub(crate) mode: Mode,
    /// KV4 format v2 flags of the pages.
    pub(crate) v2: u32,
    pub(crate) has_recent: bool,
    pub(crate) has_selection: bool,
    pub(crate) top: usize,
    pub(crate) visits: Vec<VisitSnapshot>,
}

/// On-disk WHT checkpoint header (lever 26, `KV_DISK.md`): `WHTS`, then the version. Each
/// visit's pages, then its summaries, then (format `V2_KMEANS`, lever 28) its k-means clusters
/// 4-7, whose length the format flag and the rows give. Checkpoints without k-means are laid
/// out as before lever 28.
const DISK_MAGIC: u32 = 0x5354_4857;
const DISK_VERSION: u32 = 1;
const DISK_HEADER_WORDS: usize = 8;
const DISK_VISIT_WORDS: usize = 5;
const NO_SUMMARIES: u32 = u32::MAX;

fn u32_words(src: &[u32]) -> &[u16] {
    // u32 has no padding; on this little-endian target each value is two u16 words, low first.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), src.len() * 2) }
}

fn u32_words_mut(dst: &mut [u32]) -> &mut [u16] {
    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len() * 2) }
}

/// One visit of a WHT checkpoint on disk: where its pages and summaries are.
pub(crate) struct DiskVisit {
    pub(crate) slot: usize,
    pub(crate) rows: usize,
    pub(crate) pages: usize,
    pub(crate) summaries: Option<usize>,
    /// k-means words (format `V2_KMEANS`), after the summaries.
    pub(crate) km: Option<usize>,
    /// Byte offset of the first page in the backing.
    page_offset: u64,
}

impl DiskVisit {
    fn page_at(&self, index: usize) -> u64 {
        self.page_offset + (index * Mode::Kv4.page_bytes()) as u64
    }

    fn summary_offset(&self) -> u64 {
        self.page_at(self.pages)
    }

    fn km_offset(&self) -> u64 {
        self.summary_offset() + self.summaries.map_or(0, |n| n as u64 * 4)
    }
}

/// The header of a WHT checkpoint written by [`WhtSnapshot::write_disk`].
pub(crate) struct DiskLayout {
    pub(crate) mode: Mode,
    pub(crate) v2: u32,
    pub(crate) has_recent: bool,
    pub(crate) has_selection: bool,
    pub(crate) visits: Vec<DiskVisit>,
    /// Byte offset just past the last visit's data.
    pub(crate) end: u64,
}

impl DiskLayout {
    /// Reads and checks the header at `offset`; `None` if it is not a consistent WHT header.
    pub(crate) fn read(file: &crate::cache::backing::PageBacking, offset: u64) -> std::io::Result<Option<Self>> {
        let mut head = [0u32; DISK_HEADER_WORDS];
        file.read(offset, u32_words_mut(&mut head))?;
        let [magic, version, mode, v2, recent, selection, _top, count] = head;
        if magic != DISK_MAGIC || version != DISK_VERSION || mode != Mode::Kv4 as u32
            || recent > 1 || selection > 1 || count as usize > N_SLOT
        {
            return Ok(None);
        }
        let mut words = vec![0u32; count as usize * DISK_VISIT_WORDS];
        file.read(offset + (DISK_HEADER_WORDS * 4) as u64, u32_words_mut(&mut words))?;
        let page_bytes = Mode::Kv4.page_bytes() as u64;
        let mut at = offset + ((DISK_HEADER_WORDS + words.len()) * 4) as u64;
        let mut visits = Vec::with_capacity(count as usize);
        for w in words.chunks_exact(DISK_VISIT_WORDS) {
            let [slot, lo, hi, pages, summaries] = [w[0], w[1], w[2], w[3], w[4]];
            let rows = (u64::from(hi) << 32 | u64::from(lo)) as usize;
            let summaries = (summaries != NO_SUMMARIES).then_some(summaries as usize);
            if slot as usize >= N_SLOT
                || pages as usize > rows.div_ceil(PAGE_ROWS)
                || summaries.is_some_and(|n| n != summary_prefix(rows).len())
            {
                return Ok(None);
            }
            let km = summaries.filter(|_| v2 & V2_KMEANS != 0).map(|_| km_len(v2, rows));
            visits.push(DiskVisit {
                slot: slot as usize,
                rows,
                pages: pages as usize,
                summaries,
                km,
                page_offset: at,
            });
            at += pages as u64 * page_bytes
                + summaries.map_or(0, |n| n as u64 * 4)
                + km.map_or(0, |n| n as u64 * 4);
        }
        Ok(Some(Self {
            mode: Mode::Kv4,
            v2,
            has_recent: recent == 1,
            has_selection: selection == 1,
            visits,
            end: at,
        }))
    }
}

/// Where [`Pool::restore_snapshot`] reads a checkpoint's pages from.
pub(crate) enum SnapSource<'a> {
    Ram(&'a WhtSnapshot),
    Disk(&'a crate::cache::backing::PageBacking, &'a DiskLayout),
}

impl WhtSnapshot {
    fn disk_header(&self) -> Vec<u32> {
        let mut words = vec![
            DISK_MAGIC,
            DISK_VERSION,
            self.mode as u32,
            self.v2,
            self.has_recent.into(),
            self.has_selection.into(),
            self.top as u32,
            self.visits.len() as u32,
        ];
        for v in &self.visits {
            words.extend([
                v.slot as u32,
                v.rows as u32,
                (v.rows as u64 >> 32) as u32,
                v.pages.len() as u32,
                v.summaries.as_ref().map_or(NO_SUMMARIES, |s| s.len() as u32),
            ]);
        }
        words
    }

    /// Bytes [`Self::write_disk`] appends: [`Self::bytes`] plus the header.
    pub(crate) fn disk_bytes(&self) -> usize {
        (DISK_HEADER_WORDS + DISK_VISIT_WORDS * self.visits.len()) * size_of::<u32>() + self.bytes()
    }

    pub(crate) fn write_disk(&self, out: &mut crate::cache::backing::PageBacking) -> std::io::Result<()> {
        out.append(u32_words(&self.disk_header()))?;
        for v in &self.visits {
            for page in &v.pages {
                out.append(page)?;
            }
            if let Some(summaries) = &v.summaries {
                out.append(u32_words(summaries))?;
            }
            // `DiskLayout::read` derives the k-means length from the format flag and the rows.
            let km_len = v.summaries.as_ref().filter(|_| self.v2 & V2_KMEANS != 0).map(|_| km_len(self.v2, v.rows));
            assert_eq!(v.km.as_ref().map(Vec::len), km_len, "k-means summaries out of step with the KV4 format");
            if let Some(km) = &v.km {
                out.append(u32_words(km))?;
            }
        }
        Ok(())
    }

    pub(crate) fn bytes(&self) -> usize {
        self.visits
            .iter()
            .map(|v| {
                v.pages.iter().map(|p| p.len() * size_of::<u16>()).sum::<usize>()
                    + v.summaries.as_ref().map_or(0, |s| s.len() * size_of::<u32>())
                    + v.km.as_ref().map_or(0, |s| s.len() * size_of::<u32>())
            })
            .sum()
    }
}

impl Pool {
    fn live_page_count(&self, visit: &Visit) -> usize {
        let want = if self.recent.is_some() {
            visit.rows / PAGE_ROWS
        } else {
            visit.rows.div_ceil(PAGE_ROWS)
        };
        want.min(visit.pages.len())
    }

    pub(crate) fn snapshot_bytes(&self) -> usize {
        let page_bytes = self.mode.page_bytes();
        self.visits
            .iter()
            .enumerate()
            .map(|(slot, v)| {
                let pages = self.live_page_count(v) * page_bytes;
                let summaries = if let Some(s) = self.selection.as_ref().filter(|s| s.summaries[slot].is_some()) {
                    v.rows / PAGE_ROWS * s.summary_page_words() * size_of::<u32>()
                } else {
                    0
                };
                pages + summaries
            })
            .sum()
    }

    pub(crate) fn capture_snapshot(&self, device: &Device) -> Result<WhtSnapshot> {
        let mut visits = Vec::new();
        for (slot, visit) in self.visits.iter().enumerate() {
            if visit.rows == 0 && visit.pages.is_empty() {
                continue;
            }
            let live_pages = self.live_page_count(visit);
            let mut pages = Vec::with_capacity(live_pages);
            for page in &visit.pages[..live_pages] {
                let words = match page {
                    Page::Device(owner) => device.stream.clone_dtoh(owner.buffer())?,
                    Page::Backed(loc) => self.cold.read_page(*loc)?,
                };
                pages.push(words);
            }
            let summaries = if let Some(sel) = &self.selection {
                if let Some(buf) = &sel.summaries[slot] {
                    let prefix = summary_prefix(visit.rows);
                    if prefix.is_empty() {
                        Some(Vec::new())
                    } else {
                        Some(device.stream.clone_dtoh(&buf.buffer().slice(prefix))?)
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let km = match self.selection.as_ref().and_then(|sel| sel.km[slot].as_ref()) {
                Some(buf) => {
                    let prefix = 0..visit.rows / PAGE_ROWS * KM_WORDS;
                    if prefix.is_empty() {
                        Some(Vec::new())
                    } else {
                        Some(device.stream.clone_dtoh(&buf.buffer().slice(prefix))?)
                    }
                }
                None => None,
            };
            visits.push(VisitSnapshot {
                slot,
                rows: visit.rows,
                pages,
                summaries,
                km,
            });
        }
        device.stream.synchronize()?;
        let (has_selection, top) = self
            .selection
            .as_ref()
            .map_or((false, 0), |s| (true, s.top));
        Ok(WhtSnapshot {
            mode: self.mode,
            v2: self.v2,
            has_recent: self.recent.is_some(),
            has_selection,
            top,
            visits,
        })
    }

    pub(crate) fn restore_snapshot(
        &mut self,
        device: &Device,
        overhead: usize,
        snap: &WhtSnapshot,
    ) -> Result<()> {
        let read = self.restore_snapshot_from(device, overhead, SnapSource::Ram(snap))?;
        assert!(read, "a RAM snapshot has no read errors");
        Ok(())
    }

    /// Restores a checkpoint from RAM or, page by page, from a disk backing. A disk read
    /// error returns `Ok(false)`; the caller must then reset the pager.
    pub(crate) fn restore_snapshot_from(
        &mut self,
        device: &Device,
        overhead: usize,
        source: SnapSource<'_>,
    ) -> Result<bool> {
        let (mode, v2, visits) = match &source {
            SnapSource::Ram(snap) => (snap.mode, snap.v2, snap.visits.len()),
            SnapSource::Disk(_, layout) => (layout.mode, layout.v2, layout.visits.len()),
        };
        assert_eq!(self.mode, mode);
        assert_eq!(self.v2, v2, "KV4 snapshot of another format (INK_KV4_V2)");
        let page_words = self.mode.page_bytes() / size_of::<u16>();
        let mut page_scratch = Vec::new();
        let mut summary_scratch = Vec::new();
        let mut km_scratch = Vec::new();
        for visit in 0..visits {
            let (slot, rows, count) = match &source {
                SnapSource::Ram(snap) => {
                    let vs = &snap.visits[visit];
                    (vs.slot, vs.rows, vs.pages.len())
                }
                SnapSource::Disk(_, layout) => {
                    let vs = &layout.visits[visit];
                    (vs.slot, vs.rows, vs.pages)
                }
            };
            if rows == 0 && count == 0 {
                continue;
            }
            let summaries: Option<&[u32]> = match &source {
                SnapSource::Ram(snap) => snap.visits[visit].summaries.as_deref(),
                SnapSource::Disk(file, layout) => {
                    let vs = &layout.visits[visit];
                    match vs.summaries {
                        None => None,
                        Some(n) => {
                            summary_scratch.resize(n, 0);
                            if file.read(vs.summary_offset(), u32_words_mut(&mut summary_scratch)).is_err() {
                                return Ok(false);
                            }
                            Some(&summary_scratch)
                        }
                    }
                }
            };
            let km: Option<&[u32]> = match &source {
                SnapSource::Ram(snap) => snap.visits[visit].km.as_deref(),
                SnapSource::Disk(file, layout) => {
                    let vs = &layout.visits[visit];
                    match vs.km {
                        None => None,
                        Some(n) => {
                            km_scratch.resize(n, 0);
                            if file.read(vs.km_offset(), u32_words_mut(&mut km_scratch)).is_err() {
                                return Ok(false);
                            }
                            Some(&km_scratch)
                        }
                    }
                }
            };
            let occupied = overhead + self.allocation();
            if let Some(sel) = &mut self.selection {
                sel.grow(device, occupied, slot, 0, rows)?;
                if let (Some(words), Some(buf)) = (summaries, &mut sel.summaries[slot]) {
                    if !words.is_empty() {
                        device
                            .stream
                            .memcpy_htod(words, &mut buf.buffer_mut().slice_mut(..words.len()))?;
                        if matches!(source, SnapSource::Disk(..)) {
                            device.stream.synchronize()?;
                        }
                    }
                }
                assert_eq!(km.is_some(), sel.km[slot].is_some(), "KV4 snapshot of another scorer (INK_KV4_SCORER)");
                if let (Some(words), Some(buf)) = (km, &mut sel.km[slot]) {
                    if !words.is_empty() {
                        device
                            .stream
                            .memcpy_htod(words, &mut buf.buffer_mut().slice_mut(..words.len()))?;
                        if matches!(source, SnapSource::Disk(..)) {
                            device.stream.synchronize()?;
                        }
                    }
                }
            }
            let fetch_len = self.fetch_growth(rows)?;
            if fetch_len != 0 {
                device.check_required_kv(
                    overhead + self.allocation(),
                    fetch_len * size_of::<u32>(),
                )?;
                self.fetch = Some(device.stream.alloc_zeros(fetch_len)?);
            }
            self.reserve_decode_partial(device, overhead, rows)?;
            let table_len = if count != 0 { table_capacity(count)? } else { 0 };
            if table_len != 0 {
                device.check_required_kv(
                    overhead + self.allocation(),
                    table_len * size_of::<u64>(),
                )?;
                self.visits[slot].table = Some(device.stream.alloc_zeros(table_len)?);
            }
            // Keep sealed pages resident on device if VRAM permits; otherwise spill
            // oldest prefix pages to cold backing while keeping any live recent suffix resident.
            let max_spill = if self.recent.is_some() {
                (rows / PAGE_ROWS).min(count)
            } else {
                far_pages(rows).min(count)
            };
            let free = device
                .pager_headroom(
                    overhead + self.allocation(),
                    self.headroom_reserve(),
                )?
                .available();
            let can_fit = self.payload_room(free.saturating_sub(self.restore_keep_free));
            let spill_count = count
                .saturating_sub(can_fit)
                .min(max_spill);
            for index in 0..count {
                let words: &[u16] = match &source {
                    SnapSource::Ram(snap) => &snap.visits[visit].pages[index],
                    SnapSource::Disk(file, layout) => {
                        page_scratch.resize(page_words, 0);
                        let at = layout.visits[visit].page_at(index);
                        if file.read(at, &mut page_scratch).is_err() {
                            return Ok(false);
                        }
                        &page_scratch
                    }
                };
                assert_eq!(words.len(), page_words);
                let charge = overhead + self.allocation();
                let page = if index < spill_count {
                    let loc = self.cold.spill_host(&device.stream, words, |bytes| {
                        device.check_required_kv(charge, bytes)
                    })?;
                    self.visits[slot].first_device = index + 1;
                    Page::Backed(loc)
                } else {
                    let mut owner = DevicePage::allocate_words(&device.stream, page_words)?
                        .ok_or(crate::CacheError::AllocationFailed {
                            buffer: "WHT page while restoring snapshot",
                        })?;
                    device.stream.memcpy_htod(words, owner.buffer_mut())?;
                    if matches!(source, SnapSource::Disk(..)) {
                        // The scratch page is reused for the next read.
                        device.stream.synchronize()?;
                    }
                    device.publish_page_encoding(
                        owner.buffer(),
                        self.visits[slot].table.as_mut().unwrap(),
                        index,
                        false,
                    )?;
                    self.pages += 1;
                    Page::Device(owner)
                };
                self.visits[slot].pages.push(page);
            }
            self.visits[slot].rows = rows;
        }
        device.stream.synchronize()?;
        Ok(true)
    }
}

/// Physical VRAM consumed by `workspace` metadata buffers plus `pages` dedicated
/// `DevicePage` allocations. On CUDA, `cuMemAlloc` sub-allocates buffers smaller than
/// 2 MiB from 2 MiB driver slabs without crossing slab boundaries (`15` 132 KiB KV4
/// pages per 2 MiB slab, leaving 68 KiB unused per slab), plus up to two 2 MiB slab
/// tails across the separate table, summary, selection, and partial-row allocations.
fn physical_prefill_bytes(workspace: usize, pages: usize, page_bytes: usize) -> usize {
    const CUDA_SLAB_BYTES: usize = 2 << 20;
    if cfg!(feature = "cuda") && page_bytes > 0 && page_bytes < CUDA_SLAB_BYTES {
        let per_slab = CUDA_SLAB_BYTES / page_bytes;
        let page_slabs = if pages == 0 {
            0
        } else {
            pages.div_ceil(per_slab) * CUDA_SLAB_BYTES
        };
        let workspace_slack = if workspace == 0 {
            0
        } else {
            2 * CUDA_SLAB_BYTES
        };
        workspace + workspace_slack + page_slabs
    } else {
        workspace + pages * page_bytes
    }
}

#[cfg(all(test, all(feature = "rocm", feature = "iq3")))]
#[test]
fn trial_never_turns_rejected_suffix_into_an_eviction_source() {
    let pos = EXT + 3 * PAGE_ROWS - 2;
    let mut pool = Pool::new(Mode::Kv4, 32 * PAGE_ROWS, 2, None).unwrap();
    let slot = 0;
    let visit = &mut pool.visits[slot];
    visit.rows = pos + 4;
    visit.first_device = far_pages(pos);
    let mut slots = [false; N_SLOT];
    slots[slot] = true;
    pool.trial = Some(Trial { pos, end: pos + 4, slots });
    assert_eq!(pool.eviction_slot(), None);
    pool.finish_trial(0);
    assert_eq!(pool.visits[slot].rows, pos);
    assert_eq!(pool.eviction_slot(), None);
}

#[test]
fn payload_matches_pinned_pool_without_shared_slab_padding() {
    assert_eq!(Mode::K3V2.page_bytes(), 86_016);
    assert_eq!(Mode::Kv4.page_bytes(), 135_168);
    assert_eq!(Mode::K3V2.page_bytes() * 16, 1_376_256);
}

#[test]
fn selector_workspace_tracks_reserved_pages_across_old_cap() {
    let limit = super::super::super::MAX_POSITION_ROWS.div_ceil(PAGE_ROWS);
    let anchors = [0, 31, 2047, 2048, 8593, 16384];
    let mut previous = Vec::new();
    for (rows, logical, pages, work, pins) in [
        (262_144usize, 2048, 2048, 135_168, 64),
        (262_145, 2049, 4096, 270_336, 128),
        (1_099_999, 8594, 16384, 1_081_344, 512),
    ] {
        assert_eq!(rows.div_ceil(PAGE_ROWS), logical);
        assert_eq!(allocation_pages(logical, limit), pages);
        let layout = ScratchLayout::new(pages, true);
        assert_eq!((layout.work, layout.pins), (work, pins));
        assert_eq!(ScratchLayout::new(pages, false).words(), work);
        let mask = layout.pin_words(pages, &anchors);
        assert_eq!(&mask[..previous.len()], &previous);
        for p in 0..pages {
            assert_eq!(mask[p / 32] & (1 << (p % 32)) != 0, anchors.contains(&p));
        }
        previous = mask;
    }
    assert_eq!(allocation_pages(2049, 2049), 2049);
}

#[test]
fn summary_growth_copies_only_initialized_complete_pages() {
    let limit = super::super::super::MAX_POSITION_ROWS.div_ceil(PAGE_ROWS);
    for (old_rows, new_rows, sealed, allocated) in [
        (262_143, 262_144, 2047, 2048),
        (262_144, 262_145, 2048, 2048),
        (322_409, 322_409, 2518, 2560),
        (557_157, 557_157, 4352, 4608),
        (768_000, 768_000, 6000, 6144),
        (979_364, 979_364, 7651, 7680),
        (1_048_576, 1_048_576, 8192, 8192),
        (524_289, 1_099_999, 4096, 8704),
    ] {
        let prefix = summary_prefix(old_rows);
        assert_eq!(prefix, 0..sealed * SUMMARY_WORDS);
        assert_eq!(summary_allocation_pages(new_rows / PAGE_ROWS, limit), allocated);
        let previous: Vec<_> = (0..prefix.end).map(|i| i as u32).collect();
        let mut next = vec![u32::MAX; allocated * SUMMARY_WORDS];
        next[prefix.clone()].copy_from_slice(&previous[prefix.clone()]);
        assert_eq!(&next[..prefix.end], &previous);
        assert!(next[prefix.end..].iter().all(|&v| v == u32::MAX));
    }
    assert_eq!(summary_allocation_pages(2049, 2049), 2049);
}

#[test]
fn cold_recycling_protects_the_first_query_window_and_uncommitted_rows() -> Result<()> {
    let mut pool = Pool::new(Mode::Kv4, 16_384, 2, None)?;
    pool.visits[0].rows = EXT + PAGE_ROWS - 2;
    assert_eq!(pool.eviction_slot(), None);
    pool.visits[0].rows += 1;
    assert_eq!(pool.eviction_slot(), Some(0));
    pool.visits[0].first_device = 1;
    assert_eq!(pool.eviction_slot(), None);
    pool.visits[1].rows = EXT + PAGE_ROWS - 1;
    assert_eq!(pool.eviction_slot(), Some(1));
    pool.visits[1].first_device = 1;
    assert_eq!(pool.eviction_slot(), None);
    pool.visits[0].rows += PAGE_ROWS;
    assert_eq!(pool.eviction_slot(), Some(0));
    Ok(())
}

#[test]
fn snapshot_excludes_preallocated_unsealed_pages() -> Result<()> {
    let mut pool = Pool::new(Mode::Kv4, 262_144, 2, None)?;
    // Reproduces the exact NodeBB turn-163 state: 1,428 sealed pages (182,784 rows)
    // with 55 extra preallocated unsealed pages in `visit.pages`.
    pool.visits[0].rows = 1_428 * PAGE_ROWS;
    for i in 0..1_483 {
        pool.visits[0]
            .pages
            .push(Page::Backed(cold::Location::Ram(i as u64)));
    }
    assert_eq!(pool.live_page_count(&pool.visits[0]), 1_428);
    assert_eq!(pool.snapshot_bytes(), 1_428 * Mode::Kv4.page_bytes());
    // Non-hybrid partial tail row keeps the active tail page but still drops unsealed pages beyond it.
    pool.visits[0].rows = 1_428 * PAGE_ROWS + 17;
    assert_eq!(pool.live_page_count(&pool.visits[0]), 1_429);
    assert_eq!(pool.snapshot_bytes(), 1_429 * Mode::Kv4.page_bytes());
    Ok(())
}

#[test]
fn physical_prefill_bytes_accounts_for_cuda_2mib_slab_packing() {
    let page_bytes = Mode::Kv4.page_bytes();
    assert_eq!(page_bytes, 135_168);
    assert_eq!(physical_prefill_bytes(0, 0, page_bytes), 0);
    assert_eq!(physical_prefill_bytes(0, 3, 2 << 20), 6 << 20);
    if cfg!(feature = "cuda") {
        let mib = 1usize << 20;
        let workspace = 34 * mib + 147_456;
        let headroom = 906 * mib;
        let min_wide = 287 * mib;
        // 68,107 tokens = 533 pages/slot * 8 slots = 4,264 KV4 pages -> 285 * 2 MiB slabs (570 MiB).
        let phys_68k = physical_prefill_bytes(workspace, 4_264, page_bytes);
        assert_eq!(phys_68k - workspace, (285 * 2 + 4) * mib);
        assert!(headroom.saturating_sub(phys_68k) >= min_wide);
        // 70,033 tokens = 548 pages/slot * 8 slots = 4,384 KV4 pages -> 293 * 2 MiB slabs (586 MiB).
        // Logical accounting underestimated this by ~21 MiB of slab tails and missed min_wide (287 MiB).
        let logical_70k = workspace + 4_384 * page_bytes;
        let phys_70k = physical_prefill_bytes(workspace, 4_384, page_bytes);
        assert_eq!(phys_70k - workspace, (293 * 2 + 4) * mib);
        assert!(headroom.saturating_sub(logical_70k) >= min_wide);
        assert!(headroom.saturating_sub(phys_70k) < min_wide);
    }
}
