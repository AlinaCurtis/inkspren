use crate::experts::dispatch::{stack_span, ExpertRows};
use crate::model::{
    Iq3Experts, RuntimeModel, E, FF, LOOP_END, LOOP_START, NEXP, N_PHYS, TOPK,
};
use crate::cache::DedicatedBuffer;
use crate::experts::{ExpertAddress, StackFence};
use crate::Result;
use crate::driver::{
    Buffer, DevicePtr, Event, Function, HostBuffer, HostPrefix, LaunchConfig, PushKernelArg,
    ReadBack, Stream,
};
use inkspren_core::traversal::{execution_slots, physical_layer, N_SLOT};
use std::{ops::Range, sync::Arc};

const MASK_WORDS: usize = NEXP / u32::BITS as usize;
const _: () = assert!(NEXP == 128);
const ALL_EXPERTS: u128 = u128::MAX;
/// Stage alignment of a placed stack; kernels take 16-byte loads from 128-byte-aligned stacks.
const STACK_ALIGN: usize = 128;

#[derive(Clone)]
pub(crate) struct Bank {
    dense: usize,
    size: usize,
    stacks: [Stack; 2],
}

#[derive(Clone)]
struct Stack {
    at: usize,
    stride: usize,
    guard: Range<usize>,
}

impl Bank {
    fn bind(weights: &Iq3Experts, size: usize) -> Result<Self> {
        let (gu, down) = weights.matrices();
        let gu = (stack_span(gu, E, size)?, gu.expert_bytes as usize);
        let down = (stack_span(down, FF, size)?, down.expert_bytes as usize);
        if gu.0.end > down.0.start || down.0.end.next_multiple_of(128) != size {
            return Err(crate::ModelError::ExpertsMustFormTail.into());
        }
        let dense = gu.0.start;
        let stack = |(range, stride): (Range<usize>, usize)| Stack {
            at: range.start - dense,
            stride,
            guard: range.start - dense + stride * NEXP..range.end - dense,
        };
        Ok(Self {
            dense,
            size: size - dense,
            stacks: [stack(gu), stack(down)],
        })
    }

    pub(crate) fn dense_bytes(&self) -> usize {
        self.dense
    }

    /// Stage offsets of the two stacks in bank mode: gate_up at the start, down at the end.
    /// The next bank's gate_up stack can then fill while this bank's down kernels run.
    fn places(&self, stage: usize) -> [usize; 2] {
        let down = (stage - self.stacks[1].len()) & !(STACK_ALIGN - 1);
        debug_assert!(self.stacks[0].at == 0 && self.stacks[0].len() <= down);
        [0, down]
    }
}

impl Stack {
    /// Expert bytes followed by the zero guard.
    fn len(&self) -> usize {
        self.stride * NEXP + self.guard.len()
    }
}

/// Writes bytes `part` of one stack (its experts, then a zero guard) at stage offset `at`.
fn fill_stack(
    stream: &Arc<Stream>,
    stage: &mut Buffer<u8>,
    at: usize,
    stack: &Stack,
    pinned: &PinnedBank,
    part: Range<usize>,
) -> Result<u64> {
    let body = stack.stride * NEXP;
    let copy = part.start.min(body)..part.end.min(body);
    if !copy.is_empty() {
        stream.memcpy_htod(
            pinned.span(stack.at + copy.start..stack.at + copy.end),
            &mut stage.slice_mut(at + copy.start..at + copy.end),
        )?;
    }
    let zero = part.start.max(body)..part.end.max(body);
    if !zero.is_empty() {
        stream.memset_zeros(&mut stage.slice_mut(at + zero.start..at + zero.end))?;
    }
    Ok(copy.len() as u64)
}

pub(crate) struct Placement {
    pub(crate) banks: [Option<Bank>; N_PHYS],
    pub(crate) stage_bytes: usize,
    /// The cold set came from `INK_COLD_BANKS`, not from the free VRAM.
    pub(crate) pinned: bool,
}

impl Placement {
    pub(crate) fn plan(model: &RuntimeModel, budget: usize) -> Result<Option<Self>> {
        let total: usize = model
            .weights
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != crate::model::EMBED_SET)
            .map(|(_, w)| w.size())
            .sum();
        let pinned = crate::pin::cold_banks()?;
        if let Some(cold) = pinned.filter(|cold| !cold.contains(&true)) {
            if total > budget {
                return Err(pin_too_large(&cold, total, budget));
            }
            return Ok(None);
        }
        if pinned.is_none() && total <= budget {
            return Ok(None);
        }

        let mut banks = Vec::with_capacity(N_PHYS);
        for (index, layer) in model.layers.iter().enumerate() {
            let experts = layer
                .experts
                .iq3()
                .expect("IQ3 placement requires IQ3 weights");
            banks.push(Bank::bind(experts, model.weights[index].size())?);
        }
        let sizes: [usize; N_PHYS] = std::array::from_fn(|i| banks[i].size);
        let fixed = total - sizes.iter().sum::<usize>();
        let available = budget.saturating_sub(Spill::metadata_bytes());
        let (cold, stage_bytes) = match pinned {
            Some(cold) => {
                let stage = pinned_stage(sizes, fixed, available, cold).ok_or_else(|| {
                    pin_too_large(&cold, pinned_need(sizes, fixed, cold) + Spill::metadata_bytes(), budget)
                })?;
                (cold, stage)
            }
            None => select_banks(sizes, fixed, available).ok_or_else(|| {
                crate::ModelError::WeightBudgetTooSmall {
                    fixed_bytes: fixed,
                    staging_bytes: sizes.iter().copied().max().unwrap() + Spill::metadata_bytes(),
                    budget,
                }
            })?,
        };
        let mut banks = banks.into_iter();
        Ok(Some(Self {
            banks: std::array::from_fn(|i| {
                let bank = banks.next().unwrap();
                cold[i].then_some(bank)
            }),
            stage_bytes,
            pinned: pinned.is_some(),
        }))
    }
}

fn pin_too_large(cold: &[bool], need: usize, budget: usize) -> crate::GpuError {
    crate::ScheduleError::PinNotHeld {
        detail: smol_str::format_smolstr!(
            "{}={}: resident weights and staging need {:.0} MiB, {:.0} MiB is free for them; \
             make more banks cold or free VRAM",
            crate::pin::COLD_BANKS,
            crate::pin::describe_banks(cold),
            need as f64 / 1048576.0,
            budget as f64 / 1048576.0,
        ),
    }
    .into()
}

/// Resident bytes plus the stage that the largest cold bank needs.
fn pinned_need<const N: usize>(sizes: [usize; N], fixed: usize, cold: [bool; N]) -> usize {
    let resident: usize = (0..N).filter(|&i| !cold[i]).map(|i| sizes[i]).sum();
    let stage = (0..N).filter(|&i| cold[i]).map(|i| sizes[i]).max().unwrap_or(0);
    fixed + resident + stage
}

/// The stage bytes of a pinned cold set, if its resident banks and stage fit.
fn pinned_stage<const N: usize>(
    sizes: [usize; N],
    fixed: usize,
    available: usize,
    cold: [bool; N],
) -> Option<usize> {
    let stage = (0..N).filter(|&i| cold[i]).map(|i| sizes[i]).max().unwrap_or(0);
    (pinned_need(sizes, fixed, cold) <= available).then_some(stage)
}

fn select_banks<const N: usize>(
    sizes: [usize; N],
    fixed: usize,
    available: usize,
) -> Option<([bool; N], usize)> {
    let mut cold = [true; N];
    let largest = |cold: &[bool; N]| {
        sizes
            .iter()
            .zip(cold)
            .filter_map(|(&bytes, &cold)| cold.then_some(bytes))
            .max()
            .unwrap_or(0)
    };
    let mut stage = largest(&cold);
    let mut resident = fixed;
    if resident + stage > available {
        return None;
    }
    for i in (LOOP_START..LOOP_END)
        .filter(|&i| i < N)
        .chain((0..N).filter(|i| !(LOOP_START..LOOP_END).contains(i)))
    {
        cold[i] = false;
        let next_stage = largest(&cold);
        if resident + sizes[i] + next_stage <= available {
            resident += sizes[i];
            stage = next_stage;
        } else {
            cold[i] = true;
        }
    }
    Some((cold, stage))
}

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct Traffic {
    pub calls: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes: u64,
    /// Decode experts copied early (`ExpertPrefetch`), and how many of them a step then hit.
    pub prefetched: u64,
    pub prefetch_hits: u64,
}

fn host_mem_available_bytes() -> Option<usize> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib = rest.split_whitespace().next()?.parse::<usize>().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

struct PinnedBank {
    _owner: HostBuffer<u8>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `_owner` is page-locked host memory populated once in `PinnedBank::try_new`
// and only read thereafter; `Spill::drop` synchronizes `self.stream` before `_owner` drops.
unsafe impl Send for PinnedBank {}
unsafe impl Sync for PinnedBank {}

impl PinnedBank {
    fn try_new(
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        layer: usize,
        bank: &Bank,
    ) -> Option<Self> {
        const HOST_RAM_HEADROOM: usize = 2 << 30;
        if let Some(avail) = host_mem_available_bytes() {
            if avail < bank.size.saturating_add(HOST_RAM_HEADROOM) {
                return None;
            }
        }
        let mut owner =
            unsafe { crate::driver::alloc_pinned::<u8>(stream.context(), bank.size) }.ok()?;
        let ptr = owner.as_mut_ptr().ok()?;
        unsafe { ptr.write_bytes(0, bank.size) };
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, bank.size) };
        model.weights[layer].pack_range(&model.g, bank.dense, dst);
        Some(Self {
            _owner: owner,
            ptr: ptr.cast_const(),
            len: bank.size,
        })
    }

    fn span(&self, range: Range<usize>) -> &[u8] {
        assert!(range.start <= range.end && range.end <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(range.start), range.len()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CacheSlot {
    entry: Option<(usize, usize)>,
    last_used: u64,
    /// Loaded by a prefetch and not hit since.
    prefetched: bool,
}

const EMPTY_SLOT: CacheSlot = CacheSlot {
    entry: None,
    last_used: 0,
    prefetched: false,
};

/// One `INK_EXPERT_TRACE` stage record (see `experts::trace`).
fn trace_stage(layer: usize, tokens: u32, cached: bool, want: u128, hits: u64, misses: u64) {
    if !super::trace::enabled() {
        return;
    }
    super::trace::write(&[
        super::trace::STAGE_TAG,
        layer as u32,
        tokens,
        cached.into(),
        want as u32,
        (want >> 32) as u32,
        (want >> 64) as u32,
        (want >> 96) as u32,
        hits as u32,
        misses as u32,
    ]);
}

/// A cache slot's stack part must read as zero from `stride` to `stride + guard` after an
/// upload: the kernels read a zero guard past each expert. `zero_from` tracks where the part
/// is known to be zero up to its end (`part` bytes); `None` means nothing is known. Returns
/// the bytes still to clear after the expert is copied to `0..stride`, and updates
/// `zero_from`. A slot keeps the zero tail of its earlier uploads, so after the first upload
/// only a smaller expert than the slot held before needs a clear.
fn guard_to_clear(
    zero_from: &mut Option<usize>,
    stride: usize,
    guard: usize,
    part: usize,
) -> Option<Range<usize>> {
    debug_assert!(stride + guard <= part);
    if guard == 0 {
        *zero_from = zero_from.map(|z| z.max(stride));
        return None;
    }
    let z = zero_from.unwrap_or(part);
    *zero_from = Some(stride);
    (z > stride).then_some(stride..z)
}

#[derive(Clone, Debug)]
struct LruCache {
    slots: Vec<CacheSlot>,
    /// Per slot, gate_up and down part: see `guard_to_clear`.
    zero_from: Vec<[Option<usize>; 2]>,
    lookup: [[Option<usize>; NEXP]; N_PHYS],
    tick: u64,
    /// The layer and experts the device address table was written for. It has no addresses
    /// for that layer's other experts, cached or not.
    table_for: Option<(usize, u128)>,
    table_dirty: bool,
    /// Hits on prefetched slots since the caller last took this count.
    prefetch_hits: u64,
}

impl LruCache {
    fn new(cap: usize) -> Self {
        Self {
            slots: vec![EMPTY_SLOT; cap],
            zero_from: vec![[None; 2]; cap],
            lookup: [[None; NEXP]; N_PHYS],
            tick: 0,
            table_for: None,
            table_dirty: true,
            prefetch_hits: 0,
        }
    }

    #[cfg(test)]
    fn reset(&mut self) {
        self.slots.fill(EMPTY_SLOT);
        self.zero_from.fill([None; 2]);
        self.lookup = [[None; NEXP]; N_PHYS];
        self.tick = 0;
        self.table_for = None;
        self.table_dirty = true;
        self.prefetch_hits = 0;
    }

    /// Adds or drops slots at the end. The experts of dropped slots are forgotten.
    fn resize(&mut self, cap: usize) {
        for slot in self.slots.iter().skip(cap) {
            if let Some((layer, expert)) = slot.entry {
                self.lookup[layer][expert] = None;
                self.table_dirty = true;
            }
        }
        self.slots.resize(cap, EMPTY_SLOT);
        self.zero_from.resize(cap, [None; 2]);
    }

    /// Pin all current-step hits before selecting victims, then allocate/evict LRU
    /// slots for misses. Returns `(hits, misses, evicted_and_loaded_slots)` where
    /// each entry in the returned Vec is `(expert_id, slot_index)` for a newly loaded miss.
    fn step(&mut self, layer: usize, want: u128) -> (u64, u64, Vec<(usize, usize)>) {
        self.tick += 1;
        let tick = self.tick;
        let mut hits = 0u64;
        let mut misses = Vec::new();

        // Pass 1: touch every hit first so none of this step's experts can be evicted.
        let mut rem = want;
        while rem != 0 {
            let e = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if let Some(slot) = self.lookup[layer][e] {
                let slot = &mut self.slots[slot];
                slot.last_used = tick;
                self.prefetch_hits += u64::from(std::mem::take(&mut slot.prefetched));
                hits += 1;
            } else {
                misses.push(e);
            }
        }

        // Pass 2: assign an empty or least-recently-used slot to each miss.
        let miss_count = misses.len() as u64;
        let mut to_load = Vec::with_capacity(misses.len());
        for e in misses {
            let victim = self
                .slots
                .iter()
                .position(|s| s.entry.is_none())
                .unwrap_or_else(|| {
                    self.slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.last_used)
                        .map(|(idx, _)| idx)
                        .expect("non-empty cache")
                });
            debug_assert!(self.slots[victim].entry.is_none() || self.slots[victim].last_used < tick);
            if let Some((old_l, old_e)) = self.slots[victim].entry {
                self.lookup[old_l][old_e] = None;
            }
            self.slots[victim] = CacheSlot {
                entry: Some((layer, e)),
                last_used: tick,
                prefetched: false,
            };
            self.lookup[layer][e] = Some(victim);
            self.table_dirty = true;
            to_load.push((e, victim));
        }

        (hits, miss_count, to_load)
    }

    /// Whether the device address table can serve this step as it is.
    fn table_serves(&self, layer: usize, want: u128) -> bool {
        self.table_for == Some((layer, want)) && !self.table_dirty
    }

    fn table_written(&mut self, layer: usize, want: u128) {
        self.table_for = Some((layer, want));
        self.table_dirty = false;
    }

    /// Assigns slots to the experts of `layer` in `experts` that are not cached, for copies
    /// queued while the last step's kernels may still read its slots: a victim is an empty
    /// slot or the least recently used one that step did not touch. Every expert in
    /// `experts` then counts as used by that step, so none evicts another. Returns
    /// `(expert, slot)` per load, like `step`.
    fn prefetch(&mut self, layer: usize, experts: &[usize]) -> Vec<(usize, usize)> {
        let tick = self.tick;
        let mut to_load = Vec::new();
        for &e in experts {
            if let Some(slot) = self.lookup[layer][e] {
                self.slots[slot].last_used = tick;
                continue;
            }
            let victim = self.slots.iter().position(|s| s.entry.is_none()).or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.last_used < tick)
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(idx, _)| idx)
            });
            let Some(victim) = victim else {
                break;
            };
            if let Some((old_l, old_e)) = self.slots[victim].entry {
                self.lookup[old_l][old_e] = None;
            }
            self.slots[victim] = CacheSlot {
                entry: Some((layer, e)),
                last_used: tick,
                prefetched: true,
            };
            self.lookup[layer][e] = Some(victim);
            self.table_dirty = true;
            to_load.push((e, victim));
        }
        to_load
    }
}

/// Where a cache upload reads an expert: the pinned bank, or the packed weights (pageable).
enum ExpertSource<'a> {
    Pinned(&'a PinnedBank),
    Packed(&'a RuntimeModel, usize),
}

/// Queues expert `e` of `bank` into cache slot `slot` of `stage` on `stream`: each stack part's bytes,
/// then the guard bytes not known to be zero (see `guard_to_clear`). Returns bytes copied.
#[allow(clippy::too_many_arguments)]
fn upload_expert(
    stream: &Arc<Stream>,
    stage: &mut Buffer<u8>,
    (gu_slot, slot_bytes): (usize, usize),
    bank: &Bank,
    source: &ExpertSource<'_>,
    e: usize,
    slot: usize,
    zero_from: &mut [Option<usize>; 2],
) -> Result<u64> {
    let parts = [gu_slot, slot_bytes - gu_slot];
    let slot_base = slot * slot_bytes;
    let offsets = [slot_base, slot_base + gu_slot];
    let mut bytes = 0;
    for (stack_idx, stack) in bank.stacks.iter().enumerate() {
        let start = stack.at + e * stack.stride;
        let dst_off = offsets[stack_idx];
        let src = match source {
            ExpertSource::Pinned(pinned) => pinned.span(start..start + stack.stride),
            ExpertSource::Packed(model, layer) => {
                model.weights[*layer].packed_span(&model.g, bank.dense + start, stack.stride)
            }
        };
        stream.memcpy_htod(src, &mut stage.slice_mut(dst_off..dst_off + stack.stride))?;
        if let Some(zero) = guard_to_clear(
            &mut zero_from[stack_idx],
            stack.stride,
            stack.guard.len(),
            parts[stack_idx],
        ) {
            stream.memset_zeros(&mut stage.slice_mut(dst_off + zero.start..dst_off + zero.end))?;
        }
        bytes += stack.stride as u64;
    }
    Ok(bytes)
}

enum StageMode {
    Bank {
        layer: Option<usize>,
        loaded: u128,
    },
    Cache(LruCache),
}

/// Whole-bank prefetch on a second stream during prefill.
///
/// The stage holds one bank at a time. After a cold layer's gate_up kernels the copy
/// stream refills the gate_up stack with the next cold bank in execution order, and after
/// its down kernels the down stack. The next layer's submit waits for each stack just
/// before the kernels that read it. The first cold bank of a step loads during the
/// resident layers before it.
///
/// A prefetch copies the whole bank. Copying only the experts the layer routed to in the
/// previous chunk saved a fifth of the bytes but was slower: the few it missed are known
/// only at `stage`, where their copies queue behind the down stack still in flight.
struct Prefetch {
    copy: Arc<Stream>,
    /// Main stream: the last submit that read the stage has queued its gate_up kernels.
    gate_up_done: Event,
    /// Main stream: everything that read the stage so far.
    stage_done: Event,
    /// Copy stream: the prefetched gate_up stack is resident.
    gate_up_ready: Event,
    /// Copy stream: the prefetched down stack is resident.
    down_ready: Event,
    /// Physical cold layer that follows each execution slot, if any.
    next_cold: [Option<usize>; N_SLOT],
    /// Bank whose copies the main stream has not fully waited for.
    pending: Option<usize>,
    /// `gate_up_done` was recorded by the last submit that read the stage.
    gate_up_done_current: bool,
    /// `down_ready` was handed to a submit; the stream waits for it again afterwards.
    handed: bool,
}

/// For each execution slot, the first cold layer executed after it in the same step.
fn next_cold_layers(cold: impl Fn(usize) -> bool) -> [Option<usize>; N_SLOT] {
    let mut next = [None; N_SLOT];
    let order: Vec<usize> = execution_slots().collect();
    for (position, &slot) in order.iter().enumerate() {
        next[slot] = order[position + 1..]
            .iter()
            .map(|&later| physical_layer(later))
            .find(|&layer| cold(layer));
    }
    next
}

impl Prefetch {
    fn new(stream: &Arc<Stream>, banks: &[Option<Bank>; N_PHYS]) -> Result<Self> {
        let ctx = stream.context();
        let next_cold = next_cold_layers(|layer| banks[layer].is_some());
        Ok(Self {
            copy: stream.fork()?,
            gate_up_done: ctx.new_event(None)?,
            stage_done: ctx.new_event(None)?,
            gate_up_ready: ctx.new_event(None)?,
            down_ready: ctx.new_event(None)?,
            next_cold,
            pending: None,
            gate_up_done_current: false,
            handed: false,
        })
    }
}

/// Decode: the next cold layer's likely experts, copied on a second stream while this cold
/// layer computes. `INK_EXPERT_PREFETCH=<k>` sets how many (default 6, at most `TOPK`; 0
/// turns it off).
///
/// The scheduler runs the next cold layer's router on this cold layer's normed FFN input and
/// leaves the top-k ids in the activation arena ([`Spill::predicted`]). `stage` reads them
/// with its mask and queues this layer's misses on its own stream. Then the copy stream waits
/// for those and copies the predicted experts that are not cached into LRU slots this layer
/// does not use. The next `stage` waits for the copies before it writes the stage, and so
/// before any kernel reads it. Only which experts sit in which slots changes, so the output
/// does not.
struct ExpertPrefetch {
    copy: Arc<Stream>,
    /// Main stream: this layer's demand copies are queued.
    demand_queued: Event,
    /// Copy stream: the prefetched experts are resident.
    ready: Event,
    /// Prefetch copies the main stream has not waited for.
    pending: bool,
    k: usize,
    /// Physical cold layer that follows each execution slot, if any.
    next_cold: [Option<usize>; N_SLOT],
    /// The predicted ids (`f32`, best first), read with the mask.
    ids: ReadBack<f32>,
    predicted: Option<Prediction>,
}

/// Cold layer `next`'s top-k ids, ranked from cold layer `source`'s input, at arena offset `at`.
#[derive(Clone, Copy)]
struct Prediction {
    source: usize,
    next: usize,
    at: usize,
}

impl ExpertPrefetch {
    fn new(stream: &Arc<Stream>, banks: &[Option<Bank>; N_PHYS], k: usize) -> Result<Self> {
        let ctx = stream.context();
        Ok(Self {
            copy: stream.fork()?,
            demand_queued: ctx.new_event(None)?,
            ready: ctx.new_event(None)?,
            pending: false,
            k,
            next_cold: next_cold_layers(|layer| banks[layer].is_some()),
            ids: crate::driver::read_back(stream, TOPK)?,
            predicted: None,
        })
    }
}

/// A staged cold layer: its address table and, after a prefetch, the fences its submit keeps.
pub(crate) struct Staged<'a> {
    pub(crate) table: &'a Buffer<ExpertAddress>,
    pub(crate) fence: Option<StackFence<'a>>,
}

/// An annex smaller than this isn't worth its allocation.
const MIN_ANNEX_SLOTS: usize = 16;

/// Prefill steps with at least this many live rows prefetch whole cold banks. A 256-row
/// chunk routes to about three quarters of a bank's experts.
pub(crate) const PREFETCH_MIN_ROWS: usize = 128;

/// More slots for the decode cache in VRAM that is free for now (see `device::annex`).
struct Annex {
    buffer: DedicatedBuffer<u8>,
    slots: usize,
}

/// The buffer that holds cache slot `slot`, and the slot's index in it: the stage has the first
/// `cap` slots, the annex the rest.
fn slot_home<'a>(
    stage: &'a mut Buffer<u8>,
    annex: &'a mut Option<Annex>,
    cap: usize,
    slot: usize,
) -> (&'a mut Buffer<u8>, usize) {
    match annex {
        Some(annex) if slot >= cap => (annex.buffer.buffer_mut(), slot - cap),
        _ => {
            assert!(slot < cap, "cache slot without a buffer");
            (stage, slot)
        }
    }
}

pub(crate) struct Spill {
    stream: Arc<Stream>,
    banks: [Option<Bank>; N_PHYS],
    pinned: [Option<PinnedBank>; N_PHYS],
    mask: Buffer<u32>,
    stage: Buffer<u8>,
    table: Buffer<ExpertAddress>,
    table_host: HostBuffer<ExpertAddress>,
    gu_slot: usize,
    slot_bytes: usize,
    /// Cache slots in the stage.
    cache_cap: usize,
    annex: Option<Annex>,
    lru_enabled: bool,
    mode: StageMode,
    /// Bank-mode key `(layer, loaded)` of the address table on the device, if any.
    table_for: Option<(usize, u128)>,
    prefetch: Option<Prefetch>,
    expert_prefetch: Option<ExpertPrefetch>,
    pub(crate) traffic: Traffic,
}

impl Spill {
    fn metadata_bytes() -> usize {
        (MASK_WORDS + 1) * size_of::<u32>() + NEXP * size_of::<ExpertAddress>()
    }

    pub(crate) fn new(
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        layout: Placement,
    ) -> Result<Self> {
        let pin_enabled = std::env::var("INK_PIN_COLD_EXPERTS").as_deref() != Ok("0");
        let pinned = std::array::from_fn(|layer| {
            layout.banks[layer]
                .as_ref()
                .filter(|_| pin_enabled)
                .and_then(|bank| PinnedBank::try_new(stream, model, layer, bank))
        });
        let gu_slot = layout
            .banks
            .iter()
            .flatten()
            .map(|b| b.stacks[0].stride + b.stacks[0].guard.len())
            .max()
            .unwrap_or(0)
            .next_multiple_of(128);
        let down_slot = layout
            .banks
            .iter()
            .flatten()
            .map(|b| b.stacks[1].stride + b.stacks[1].guard.len())
            .max()
            .unwrap_or(0)
            .next_multiple_of(128);
        let slot_bytes = gu_slot + down_slot;
        let cache_cap = if slot_bytes > 0 {
            layout.stage_bytes / slot_bytes
        } else {
            0
        };
        let lru_enabled =
            cache_cap >= TOPK && std::env::var("INK_SPILL_LRU").as_deref() != Ok("0");
        let mut table_host =
            unsafe { crate::driver::alloc_pinned::<ExpertAddress>(stream.context(), NEXP)? };
        unsafe { table_host.as_mut_ptr()?.write_bytes(0, NEXP) };
        // A pageable copy would block the host for the whole bank, so only pinned banks
        // prefetch.
        let prefetch = if std::env::var("INK_SPILL_PREFETCH").as_deref() != Ok("0")
            && pinned.iter().any(Option::is_some)
        {
            Some(Prefetch::new(stream, &layout.banks)?)
        } else {
            None
        };
        let prefetch_k = match std::env::var("INK_EXPERT_PREFETCH") {
            Ok(value) => value.trim().parse::<usize>()?,
            Err(_) => 6,
        }
        .min(TOPK);
        let expert_prefetch = if lru_enabled && prefetch_k > 0 && pinned.iter().any(Option::is_some)
        {
            Some(ExpertPrefetch::new(stream, &layout.banks, prefetch_k)?)
        } else {
            None
        };
        Ok(Self {
            stream: stream.clone(),
            banks: layout.banks,
            pinned,
            mask: stream.alloc_zeros(MASK_WORDS + 1)?,
            stage: unsafe { stream.alloc(layout.stage_bytes)? },
            table: unsafe { stream.alloc(NEXP)? },
            table_host,
            gu_slot,
            slot_bytes,
            cache_cap,
            annex: None,
            lru_enabled,
            mode: StageMode::Bank {
                layer: None,
                loaded: 0,
            },
            table_for: None,
            prefetch,
            expert_prefetch,
            traffic: Traffic::default(),
        })
    }

    /// The cold layer whose experts a decode visit of `layer` at `slot` should predict for an
    /// early copy, if any: the next cold layer in execution order, when `layer` is cold too.
    pub(crate) fn prefetch_target(&self, slot: usize, layer: usize) -> Option<usize> {
        let prefetch = self.expert_prefetch.as_ref()?;
        if !self.cold(layer) {
            return None;
        }
        prefetch.next_cold[slot].filter(|&next| self.pinned[next].is_some())
    }

    /// The scheduler queued `next`'s top-k ids, ranked from `source`'s input, at arena
    /// offset `at`; the next `stage` of `source` reads them.
    pub(crate) fn predicted(&mut self, source: usize, next: usize, at: usize) {
        if let Some(prefetch) = self.expert_prefetch.as_mut() {
            prefetch.predicted = Some(Prediction { source, next, at });
        }
    }

    pub(crate) fn cold(&self, layer: usize) -> bool {
        self.banks[layer].is_some()
    }
    pub(crate) fn bytes(&self) -> usize {
        self.stage.len()
    }
    pub(crate) fn annex_bytes(&self) -> usize {
        self.annex.as_ref().map_or(0, |annex| annex.slots * self.slot_bytes)
    }

    pub(crate) fn takes_annex(&self) -> bool {
        self.lru_enabled
    }

    /// Adds as many cache slots as fit into `spare` bytes of VRAM. Returns how many.
    pub(crate) fn install_annex(&mut self, stream: &Arc<Stream>, spare: usize) -> Result<usize> {
        assert!(self.annex.is_none());
        if !self.lru_enabled {
            return Ok(0);
        }
        // More slots than experts are never filled.
        let experts = self.banks.iter().flatten().count() * NEXP;
        let slots = (spare / self.slot_bytes).min(experts.saturating_sub(self.cache_cap));
        if slots < MIN_ANNEX_SLOTS {
            return Ok(0);
        }
        let Some(buffer) = DedicatedBuffer::allocate_words(stream, slots * self.slot_bytes)? else {
            return Ok(0);
        };
        self.annex = Some(Annex { buffer, slots });
        if let StageMode::Cache(cache) = &mut self.mode {
            cache.resize(self.cache_cap + slots);
        }
        Ok(slots)
    }

    /// Gives the annex's VRAM back.
    pub(crate) fn release_annex(&mut self, stream: &Arc<Stream>) -> Result<()> {
        if self.annex.is_none() {
            return Ok(());
        }
        // Queued kernels may still read its slots, and queued early copies write them. On an error
        // the annex stays: nothing says that they are done.
        stream.synchronize()?;
        if let Some(prefetch) = &self.expert_prefetch {
            prefetch.copy.synchronize()?;
        }
        if let StageMode::Cache(cache) = &mut self.mode {
            cache.resize(self.cache_cap);
        }
        Ok(self.annex.take().unwrap().buffer.retire()?)
    }

    pub(crate) fn pinned_host_bytes(&self) -> usize {
        self.pinned.iter().flatten().map(|p| p.len).sum()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage<'a>(
        &'a mut self,
        stream: &Arc<Stream>,
        gather: &Function,
        model: &RuntimeModel,
        layer: usize,
        arena: &Buffer<f32>,
        rows: ExpertRows,
        first: usize,
    ) -> Result<Staged<'a>> {
        let bank = self.banks[layer].as_ref().unwrap();
        let stride = rows.stride;
        let first = u32::try_from(first)?;
        let count = u32::try_from(rows.tokens)? - first;
        let routes = u32::try_from(rows.routes)?;
        stream.memset_zeros(&mut self.mask)?;
        unsafe {
            stream
                .launch_builder(gather)
                .arg(arena)
                .arg(&routes)
                .arg(&stride)
                .arg(&first)
                .arg(&count)
                .arg(&mut self.mask)
                .launch(LaunchConfig {
                    grid_dim: ((count * TOPK as u32).div_ceil(128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        // A prediction for the next cold layer is read back with the mask.
        let predicted = self
            .expert_prefetch
            .as_mut()
            .and_then(|prefetch| prefetch.predicted.take())
            .filter(|p| p.source == layer && count == 1);
        if let (Some(p), Some(prefetch)) = (predicted, self.expert_prefetch.as_mut()) {
            stream.memcpy_dtoh(
                &arena.slice(p.at..p.at + TOPK),
                &mut HostPrefix(prefetch.ids.as_mut(), TOPK),
            )?;
        }
        // This blocking mask read follows the previous consumer and the current router
        // on their owning stream. It retires previous use before stage/table overwrite.
        let mut mask = [0u32; MASK_WORDS + 1];
        stream.memcpy_dtoh(&self.mask, &mut mask[..])?;
        if mask[MASK_WORDS] != 0 {
            return Err(crate::ModelError::InvalidExpertRoute.into());
        }
        let predicted = match (predicted, self.expert_prefetch.as_ref()) {
            (Some(p), Some(prefetch)) => {
                // SAFETY: the blocking mask read retired the copy queued before it.
                let ids = unsafe { prefetch.ids.completed_slice() };
                let ids: Vec<usize> = ids[..prefetch.k]
                    .iter()
                    .map(|&id| id as usize)
                    .filter(|&id| id < NEXP)
                    .collect();
                Some((p.next, ids))
            }
            _ => None,
        };
        // Earlier expert prefetch copies land before this stream writes the stage.
        if let Some(prefetch) = self.expert_prefetch.as_mut() {
            if prefetch.pending {
                stream.wait(&prefetch.ready)?;
                prefetch.pending = false;
            }
        }
        let want = mask[..MASK_WORDS]
            .iter()
            .enumerate()
            .fold(0u128, |all, (i, &word)| {
                all | (u128::from(word) << (i * 32))
            });

        let want_count = want.count_ones() as usize;
        let cap = self.cache_cap;
        let slots = cap + self.annex.as_ref().map_or(0, |annex| annex.slots);
        let use_cache = self.lru_enabled && count <= 16 && want_count <= cap && cap > 0;

        // Retire a prefetch before this stream writes the stage, unless it filled this
        // bank: then gate_up waits here and down inside the submit, before its kernels.
        let mut fenced = false;
        if let Some(prefetch) = self.prefetch.as_mut() {
            prefetch.gate_up_done_current = false;
            if let Some(pending) = prefetch.pending.take() {
                stream.wait(&prefetch.gate_up_ready)?;
                let filled = matches!(
                    self.mode,
                    StageMode::Bank { layer: Some(held), loaded: ALL_EXPERTS } if held == layer
                );
                if pending == layer && filled && !use_cache {
                    fenced = true;
                } else {
                    stream.wait(&prefetch.down_ready)?;
                }
            }
        }

        if use_cache {
            if !matches!(self.mode, StageMode::Cache(_)) {
                self.mode = StageMode::Cache(LruCache::new(slots));
            }
            let StageMode::Cache(cache) = &mut self.mode else {
                unreachable!()
            };
            let (hits, misses, to_load) = cache.step(layer, want);
            self.traffic.prefetch_hits += std::mem::take(&mut cache.prefetch_hits);
            let layout = (self.gu_slot, self.slot_bytes);

            if !to_load.is_empty() {
                // The copies queue back to back; a guard clear is only needed when a slot
                // takes a smaller expert than it held (see `guard_to_clear`).
                let source = match &self.pinned[layer] {
                    Some(pinned) => ExpertSource::Pinned(pinned),
                    None => ExpertSource::Packed(model, layer),
                };
                let stage_res: Result<()> = (|| {
                    for &(e, slot) in &to_load {
                        let (buffer, at) = slot_home(&mut self.stage, &mut self.annex, cap, slot);
                        self.traffic.bytes += upload_expert(
                            stream,
                            buffer,
                            layout,
                            bank,
                            &source,
                            e,
                            at,
                            &mut cache.zero_from[slot],
                        )?;
                    }
                    Ok(())
                })();
                if let Err(err) = stage_res {
                    self.mode = StageMode::Bank {
                        layer: None,
                        loaded: 0,
                    };
                    return Err(err);
                }
            }

            if !cache.table_serves(layer, want) {
                let base = |buffer: &Buffer<u8>| {
                    let (base, _borrow) = buffer.device_ptr(stream);
                    crate::driver::address(base)
                };
                let stage_base = base(&self.stage);
                let annex_base = self.annex.as_ref().map(|annex| base(annex.buffer.buffer()));
                let host_table = self.table_host.as_mut_slice()?;
                for (expert, entry) in host_table.iter_mut().enumerate() {
                    if want & (1u128 << expert) != 0 {
                        let slot = cache.lookup[layer][expert].expect("loaded in cache");
                        let at = if slot < cap {
                            stage_base + (slot * self.slot_bytes) as u64
                        } else {
                            let base = annex_base.expect("cache slot without a buffer");
                            base + ((slot - cap) * self.slot_bytes) as u64
                        };
                        *entry = ExpertAddress { gu: at, down: at + self.gu_slot as u64 };
                    } else {
                        *entry = ExpertAddress { gu: 0, down: 0 };
                    }
                }
                stream.memcpy_htod(
                    &HostPrefix(&mut self.table_host, NEXP),
                    &mut self.table,
                )?;
                cache.table_written(layer, want);
                self.table_for = None;
            }

            // The next cold layer's predicted experts, behind this layer's copies.
            let target = predicted.and_then(|(next, ids)| {
                Some((next, ids, self.banks[next].as_ref()?, self.pinned[next].as_ref()?))
            });
            if let (Some((next, ids, next_bank, pinned)), Some(prefetch)) =
                (target, self.expert_prefetch.as_mut())
            {
                let loads = cache.prefetch(next, &ids);
                if !loads.is_empty() {
                    let source = ExpertSource::Pinned(pinned);
                    let copy = prefetch.copy.clone();
                    let queued = (|| -> Result<u64> {
                        prefetch.demand_queued.record(stream)?;
                        copy.wait(&prefetch.demand_queued)?;
                        let mut bytes = 0;
                        for &(e, slot) in &loads {
                            let (buffer, at) = slot_home(&mut self.stage, &mut self.annex, cap, slot);
                            bytes += upload_expert(
                                &copy,
                                buffer,
                                layout,
                                next_bank,
                                &source,
                                e,
                                at,
                                &mut cache.zero_from[slot],
                            )?;
                        }
                        Ok(bytes)
                    })();
                    // Set first, so the next `stage` waits even after a failed queue.
                    prefetch.pending = true;
                    match queued.and_then(|bytes| Ok((bytes, prefetch.ready.record(&copy)?))) {
                        Ok((bytes, ())) => {
                            self.traffic.bytes += bytes;
                            self.traffic.prefetched += loads.len() as u64;
                        }
                        Err(err) => {
                            // Cover whatever was queued; the cache no longer matches the stage.
                            copy.context().record_err(prefetch.ready.record(&copy));
                            self.mode = StageMode::Bank {
                                layer: None,
                                loaded: 0,
                            };
                            return Err(err);
                        }
                    }
                }
            }

            self.traffic.calls += 1;
            self.traffic.hits += hits;
            self.traffic.misses += misses;
            trace_stage(layer, count, true, want, hits, misses);
            return Ok(Staged {
                table: &self.table,
                fence: None,
            });
        }

        let (prev_layer, previous) = match &self.mode {
            StageMode::Bank { layer, loaded } => (*layer, *loaded),
            StageMode::Cache(_) => (None, 0),
        };
        let previous = if prev_layer == Some(layer) {
            previous
        } else {
            0
        };
        let missing = want & !previous;
        let loaded = previous | want;
        let places = bank.places(self.stage.len());
        if prev_layer != Some(layer) || missing != 0 {
            // On an interrupted upload conservatively invalidate the whole stage.
            self.mode = StageMode::Bank {
                layer: None,
                loaded: 0,
            };
            for (stack, &at) in bank.stacks.iter().zip(&places) {
                // A bank already in the stage has its guards.
                if prev_layer != Some(layer) {
                    let body = stack.stride * NEXP;
                    stream.memset_zeros(&mut self.stage.slice_mut(at + body..at + stack.len()))?;
                }
                for experts in crate::device::expert_runs(missing) {
                    let start = experts.start * stack.stride;
                    let end = experts.end * stack.stride;
                    let src = match &self.pinned[layer] {
                        Some(pinned) => pinned.span(stack.at + start..stack.at + end),
                        None => model.weights[layer].packed_span(
                            &model.g,
                            bank.dense + stack.at + start,
                            end - start,
                        ),
                    };
                    stream.memcpy_htod(src, &mut self.stage.slice_mut(at + start..at + end))?;
                    self.traffic.bytes += (end - start) as u64;
                }
            }
            self.mode = StageMode::Bank {
                layer: Some(layer),
                loaded,
            };
        }
        if self.table_for != Some((layer, loaded)) {
            self.table_for = None;
            let stage_base = {
                let (base, _stage_borrow) = self.stage.device_ptr(stream);
                crate::driver::address(base)
            };
            let host_table = self.table_host.as_mut_slice()?;
            for (expert, entry) in host_table.iter_mut().enumerate() {
                let addr = |(stack, at): (&Stack, usize)| {
                    if loaded & (1u128 << expert) == 0 {
                        0
                    } else {
                        stage_base + (at + expert * stack.stride) as u64
                    }
                };
                *entry = ExpertAddress {
                    gu: addr((&bank.stacks[0], places[0])),
                    down: addr((&bank.stacks[1], places[1])),
                };
            }
            stream.memcpy_htod(
                &HostPrefix(&mut self.table_host, NEXP),
                &mut self.table,
            )?;
            self.table_for = Some((layer, loaded));
        }
        self.traffic.calls += 1;
        self.traffic.hits += (want & previous).count_ones() as u64;
        self.traffic.misses += missing.count_ones() as u64;
        trace_stage(
            layer,
            count,
            false,
            want,
            (want & previous).count_ones().into(),
            missing.count_ones().into(),
        );
        let fence = if fenced {
            let prefetch = self.prefetch.as_mut().unwrap();
            prefetch.gate_up_done_current = true;
            prefetch.handed = true;
            let prefetch = self.prefetch.as_ref().unwrap();
            Some(StackFence {
                gate_up_done: &prefetch.gate_up_done,
                down_ready: &prefetch.down_ready,
            })
        } else {
            None
        };
        Ok(Staged {
            table: &self.table,
            fence,
        })
    }

    /// Called after every routed submit on `stream`. In a prefill step (`wide`), starts
    /// copying the next cold bank in execution order after `slot` on the copy stream.
    pub(crate) fn after_submit(
        &mut self,
        stream: &Arc<Stream>,
        slot: usize,
        wide: bool,
    ) -> Result<()> {
        let Some(prefetch) = self.prefetch.as_mut() else {
            return Ok(());
        };
        if std::mem::take(&mut prefetch.handed) {
            // Orders later writers after the copy even if the submit stopped early.
            // This must precede the next prefetch, which records `down_ready` again.
            stream.wait(&prefetch.down_ready)?;
        }
        let Some(next) = prefetch.next_cold[slot].filter(|_| wide) else {
            return Ok(());
        };
        // A bank prefetch rewrites the stage after the main stream's work so far.
        if let Some(experts) = self.expert_prefetch.as_mut().filter(|p| p.pending) {
            stream.wait(&experts.ready)?;
            experts.pending = false;
        }
        let Some(pinned) = self.pinned[next].as_ref() else {
            return Ok(());
        };
        let resident = matches!(
            self.mode,
            StageMode::Bank { layer: Some(held), loaded: ALL_EXPERTS } if held == next
        );
        if resident {
            // Already queued, or still in the stage (a lone cold bank stays there).
            return Ok(());
        }
        let bank = self.banks[next].as_ref().unwrap();
        let stage_len = self.stage.len();
        let places = bank.places(stage_len);
        let [gate_up, down] = &bank.stacks;
        // Bytes of the new gate_up stack clear of the held bank's down stack only wait for
        // the held bank's gate_up kernels; the rest waits for everything queued so far.
        let early = match self.mode {
            StageMode::Bank {
                layer: Some(held), ..
            } if prefetch.gate_up_done_current => {
                self.banks[held].as_ref().unwrap().places(stage_len)[1].min(gate_up.len())
            }
            _ => 0,
        };
        prefetch.stage_done.record(stream)?;
        self.mode = StageMode::Bank {
            layer: None,
            loaded: 0,
        };
        // Set before queueing anything, so a failed queue still makes `stage` wait.
        prefetch.pending = Some(next);
        let copy = prefetch.copy.clone();
        let stage = &mut self.stage;
        let queued = (|| -> Result<u64> {
            let mut bytes = 0;
            if early > 0 {
                copy.wait(&prefetch.gate_up_done)?;
                bytes += fill_stack(&copy, stage, places[0], gate_up, pinned, 0..early)?;
            }
            copy.wait(&prefetch.stage_done)?;
            bytes += fill_stack(&copy, stage, places[0], gate_up, pinned, early..gate_up.len())?;
            prefetch.gate_up_ready.record(&copy)?;
            bytes += fill_stack(&copy, stage, places[1], down, pinned, 0..down.len())?;
            prefetch.down_ready.record(&copy)?;
            Ok(bytes)
        })();
        match queued {
            Ok(bytes) => {
                self.traffic.bytes += bytes;
                self.mode = StageMode::Bank {
                    layer: Some(next),
                    loaded: ALL_EXPERTS,
                };
                Ok(())
            }
            Err(err) => {
                // Cover whatever was queued; the stage stays invalid.
                let ctx = copy.context();
                ctx.record_err(prefetch.gate_up_ready.record(&copy));
                ctx.record_err(prefetch.down_ready.record(&copy));
                Err(err)
            }
        }
    }
}

impl Drop for Spill {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        ctx.record_err(crate::driver::guard_cleanup(self.stream.synchronize()));
        if let Some(prefetch) = &self.prefetch {
            ctx.record_err(crate::driver::guard_cleanup(prefetch.copy.synchronize()));
        }
        if let Some(prefetch) = &self.expert_prefetch {
            ctx.record_err(crate::driver::guard_cleanup(prefetch.copy.synchronize()));
        }
        if std::env::var_os("INKSPREN_TRACE_SPILL").is_some() && self.traffic.calls > 0 {
            let total = self.traffic.hits + self.traffic.misses;
            let pct = if total > 0 {
                self.traffic.hits as f64 * 100.0 / total as f64
            } else {
                0.0
            };
            eprintln!(
                "[inkspren] spill: cap={} calls={} hits={} misses={} ({pct:.1}% hit), {:.2} MiB H2D, \
                 prefetched={} ({} hit)",
                self.cache_cap,
                self.traffic.calls,
                self.traffic.hits,
                self.traffic.misses,
                self.traffic.bytes as f64 / (1024.0 * 1024.0),
                self.traffic.prefetched,
                self.traffic.prefetch_hits,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_counts_shared_stage_and_prioritizes_loop_layers() {
        // One cold bank alone has no net capacity benefit.
        assert_eq!(select_banks([5], 100, 104), None);
        let (cold, stage) = select_banks([10, 15, 20, 25, 30, 35, 40, 45], 100, 240).unwrap();
        assert!(!cold[6] && !cold[7]);
        let sizes = [10, 15, 20, 25, 30, 35, 40, 45];
        assert_eq!(
            stage,
            sizes
                .into_iter()
                .zip(cold)
                .filter_map(|(x, c)| c.then_some(x))
                .max()
                .unwrap()
        );
        assert!(
            100 + stage
                + sizes
                    .into_iter()
                    .zip(cold)
                    .filter_map(|(x, c)| (!c).then_some(x))
                    .sum::<usize>()
                <= 240
        );
        assert_eq!(
            select_banks([10, 20, 30], 100, 130),
            Some(([true, true, true], 30))
        );
    }

    #[test]
    fn pinned_banks_fit_or_refuse_without_choosing_others() {
        let sizes = [10, 20, 30];
        // Resident 10 + 20, stage 30 for the one cold bank: 100 + 30 + 30 = 160.
        assert_eq!(pinned_need(sizes, 100, [false, false, true]), 160);
        assert_eq!(pinned_stage(sizes, 100, 160, [false, false, true]), Some(30));
        assert_eq!(pinned_stage(sizes, 100, 159, [false, false, true]), None);
        // The planner would keep all three resident here; a pin may leave banks colder,
        // and its stage is the largest cold bank.
        assert_eq!(select_banks(sizes, 100, 200), Some(([false, false, false], 0)));
        assert_eq!(pinned_stage(sizes, 100, 200, [true, true, false]), Some(20));
    }

    #[test]
    fn prefetch_follows_execution_order_within_a_step() {
        let next = next_cold_layers(|layer| layer >= 18);
        // The prelude and every loop pass lead to the first coda bank.
        assert_eq!(next[0], Some(18));
        assert_eq!(next[17], Some(18));
        assert_eq!(next[N_SLOT - 1], Some(18));
        // The coda runs last: each bank leads to the next, the last to none.
        assert_eq!(next[18], Some(19));
        assert_eq!(next[22], Some(23));
        assert_eq!(next[23], None);
        // A cold loop layer is visited by each pass.
        let next = next_cold_layers(|layer| layer == 7);
        assert_eq!(next[0], Some(7));
        assert_eq!(next[7], Some(7));
        assert_eq!(next[N_PHYS + 1], Some(7));
        assert_eq!(next[N_SLOT - 1], None);
        assert_eq!(next[23], None);
    }

    #[test]
    fn bank_places_down_stack_at_the_stage_end() {
        let stack = |at, stride, guard| Stack {
            at,
            stride,
            guard: at + stride * NEXP..at + stride * NEXP + guard,
        };
        let bank = Bank {
            dense: 0,
            size: 128 * 300 + 128 * 100 + 256,
            stacks: [stack(0, 300, 128), stack(128 * 300 + 128, 100, 0)],
        };
        let stage = bank.size + 1000;
        let [gu, down] = bank.places(stage);
        assert_eq!(gu, 0);
        assert_eq!(down % STACK_ALIGN, 0);
        assert!(down >= bank.stacks[0].len());
        assert!(down + bank.stacks[1].len() <= stage);
        assert!(stage - (down + bank.stacks[1].len()) < STACK_ALIGN);
        // The largest bank fills the stage exactly as it is laid out in the file.
        assert!(bank.places(bank.size)[1] >= bank.stacks[0].len());
    }

    #[test]
    fn guard_clears_only_bytes_not_known_zero() {
        // Simulates a slot part byte for byte and checks the guard after every upload.
        const PART: usize = 256;
        let mut bytes = [0xaau8; PART];
        let mut zero_from = None;
        let uploads = [(200, 40), (200, 40), (160, 40), (230, 20), (100, 0), (160, 40), (90, 60)];
        let mut clears = 0;
        for (stride, guard) in uploads {
            bytes[..stride].fill(0x11);
            if let Some(range) = guard_to_clear(&mut zero_from, stride, guard, PART) {
                bytes[range].fill(0);
                clears += 1;
            }
            assert!(bytes[stride..stride + guard].iter().all(|&b| b == 0), "{stride} {guard}");
            if let Some(z) = zero_from {
                assert!(bytes[z..].iter().all(|&b| b == 0));
            }
        }
        // The first upload and each shrink below the known zero tail: 200 -> 160, 230 -> 160
        // (the guard-free 100 keeps the tail at 230), 160 -> 90.
        assert_eq!(clears, 4);
    }

    /// The table holds addresses only for the experts it was written for. A lone cold bank is
    /// staged again and again with no other layer between, often with every expert cached.
    #[test]
    fn address_table_is_rewritten_when_the_same_layer_wants_other_cached_experts() {
        let mut cache = LruCache::new(8);
        cache.step(23, 0b0011);
        assert!(!cache.table_serves(23, 0b0011));
        cache.table_written(23, 0b0011);
        cache.step(23, 0b1100);
        cache.table_written(23, 0b1100);
        // Same layer, experts 0 and 1 again: both cached, so nothing is loaded or evicted.
        let (hits, misses, _) = cache.step(23, 0b0011);
        assert_eq!((hits, misses), (2, 0));
        assert!(!cache.table_serves(23, 0b0011), "the table has no addresses for experts 0 and 1");
        cache.table_written(23, 0b0011);
        assert!(cache.table_serves(23, 0b0011));
        assert!(!cache.table_serves(22, 0b0011));
    }

    #[test]
    fn annex_slots_come_and_go_without_disturbing_the_stage_slots() {
        let bits = |experts: Range<usize>| experts.fold(0u128, |all, e| all | 1 << e);
        let mut cache = LruCache::new(8);
        cache.step(18, bits(0..8));
        cache.table_written(18, bits(0..8));
        // Growing keeps every expert where it was; the next misses take the new slots.
        cache.resize(24);
        assert!(cache.table_serves(18, bits(0..8)));
        let (hits, misses, loads) = cache.step(19, bits(0..16));
        assert_eq!((hits, misses), (0, 16));
        assert_eq!(loads.iter().map(|&(_, slot)| slot).collect::<Vec<_>>(), (8..24).collect::<Vec<_>>());
        cache.table_written(19, bits(0..16));
        cache.zero_from[20] = [Some(7); 2];
        // Shrinking forgets what the dropped slots held, and the table that points to them.
        cache.resize(8);
        assert!(!cache.table_serves(19, bits(0..16)));
        assert_eq!(cache.lookup[19], [None; NEXP]);
        assert_eq!(cache.step(18, bits(0..8)).0, 8);
        // New memory: nothing is known to be zero.
        cache.resize(24);
        assert_eq!(cache.zero_from[20], [None; 2]);
        // An annex that was never filled leaves the table alone.
        let mut cache = LruCache::new(8);
        cache.resize(24);
        cache.step(18, bits(0..8));
        cache.table_written(18, bits(0..8));
        cache.resize(8);
        assert!(cache.table_serves(18, bits(0..8)));
    }

    #[test]
    fn lru_cache_pins_hits_before_eviction_and_retains_across_layers() {
        let mut cache = LruCache::new(4);
        // Step 1: layer 18 loads experts {0, 1}
        let (hits, misses, loaded) = cache.step(18, 0b11);
        assert_eq!((hits, misses, loaded.len()), (0, 2, 2));
        assert_eq!(cache.lookup[18][0], Some(0));
        assert_eq!(cache.lookup[18][1], Some(1));

        // Step 2: layer 19 loads experts {0, 2} (fills remaining 2 slots)
        let (hits, misses, loaded) = cache.step(19, 0b101);
        assert_eq!((hits, misses, loaded.len()), (0, 2, 2));
        assert_eq!(cache.lookup[19][0], Some(2));
        assert_eq!(cache.lookup[19][2], Some(3));

        // Step 3: layer 18 hits expert 0 (pins slot 0 at tick=3) and misses experts 2, 3!
        // Because slot 0 was touched in Pass 1 before evicting, slot 0 must NOT be evicted;
        // instead slot 1 (18,1) and slot 2 (19,0) at tick=1,2 are evicted.
        let (hits, misses, loaded) = cache.step(18, 0b1101);
        assert_eq!((hits, misses, loaded.len()), (1, 2, 2));
        assert_eq!(cache.lookup[18][0], Some(0));
        assert_eq!(cache.lookup[18][1], None);
        assert_eq!(cache.lookup[19][0], None);
        assert_eq!(cache.lookup[19][2], Some(3));
        assert!(cache.lookup[18][2].is_some());
        assert!(cache.lookup[18][3].is_some());

        // Reset clears everything cleanly
        cache.reset();
        assert!(cache.slots.iter().all(|s| s.entry.is_none()));
        assert_eq!(cache.lookup[18][0], None);
    }

    #[test]
    fn prefetch_spares_the_last_step_and_counts_later_hits() {
        let mut cache = LruCache::new(6);
        cache.step(23, 0b1); // slot 0, tick 1
        cache.step(19, 0b10_0000); // slot 1 holds (19, 5), tick 2
        cache.step(18, 0b1110); // slots 2-4, tick 3: the step whose kernels still run
        // Layer 19's ranking: 5 is cached and kept; 0 takes the empty slot 5, 1 evicts
        // (23, 0), and 2 finds only slots of this step or of the ranking: no load.
        let loads = cache.prefetch(19, &[5, 0, 1, 2]);
        assert_eq!(loads, [(0, 5), (1, 0)]);
        assert_eq!(cache.lookup[23][0], None);
        assert_eq!(cache.lookup[19][2], None);
        assert_eq!(cache.lookup[19][5], Some(1));
        assert_eq!(cache.lookup[18][1..4], [Some(2), Some(3), Some(4)]);
        assert!(cache.slots[5].prefetched && cache.slots[0].prefetched);
        assert!(!cache.slots[1].prefetched);

        let (hits, misses, _) = cache.step(19, 0b10_0011);
        assert_eq!((hits, misses), (3, 0));
        assert_eq!(cache.prefetch_hits, 2);
        assert!(cache.slots.iter().all(|s| !s.prefetched));
    }

    #[test]
    #[ignore = "requires INK_TEST_IQ3_MODEL; CPU-only"]
    fn physical_spill_layout_matches_gguf() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let model = RuntimeModel::load_runtime(&std::env::var("INK_TEST_IQ3_MODEL")?)?;
        assert!(model.uses_packed_iq());
        let full: usize = model
            .weights
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != crate::model::EMBED_SET)
            .map(|(_, w)| w.size())
            .sum();
        assert!(Placement::plan(&model, full)?.is_none());
        for (layer, bound) in model.layers.iter().enumerate() {
            let weights = bound.experts.iq3().unwrap();
            let set = &model.weights[layer];
            let bank = Bank::bind(weights, set.size())?;
            for (suffix, stack) in ["gate_up", "down"].into_iter().zip(bank.stacks) {
                let name = format!("blk.{layer}.ffn_{suffix}_exps.weight");
                let tensor = model.g.opt(&name).unwrap();
                for expert in [0, 1, 127] {
                    let got = set.packed_span(
                        &model.g,
                        bank.dense + stack.at + expert * stack.stride,
                        stack.stride,
                    );
                    let source = tensor.file_off as usize + expert * stack.stride;
                    assert_eq!(got, model.g.span(source, stack.stride));
                }
                let mut guard = vec![0xff; stack.guard.len()];
                set.pack_range(&model.g, bank.dense + stack.guard.start, &mut guard);
                assert!(guard.iter().all(|&byte| byte == 0));
            }
        }
        // Budget deliberately constrains the CPU plan only, with no allocation.
        let budget = 8 * (1 << 30);
        let p = Placement::plan(&model, budget)?.unwrap();
        let cold: Vec<_> = p
            .banks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.as_ref().map(|_| i))
            .collect();
        assert!(cold.len() >= 2 && cold.iter().all(|i| !(LOOP_START..LOOP_END).contains(i)));
        let resident = full - p.banks.iter().flatten().map(|b| b.size).sum::<usize>();
        assert!(resident + p.stage_bytes + Spill::metadata_bytes() <= budget);
        eprintln!(
            "IQ3 full {full}, resident {resident}, stage {}, cold {cold:?}",
            p.stage_bytes
        );
        Ok(())
    }
}
