use crate::experts::dispatch::{stack_span, ExpertRows};
use crate::model::{
    Iq3Experts, RuntimeModel, E, FF, LOOP_END, LOOP_START, NEXP, N_PHYS, TOPK,
};
use crate::experts::{ExpertAddress, StackFence};
use crate::Result;
use crate::driver::{
    Buffer, DevicePtr, Event, Function, HostBuffer, HostPrefix, LaunchConfig, PushKernelArg,
    Stream,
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
        if total <= budget {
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
        let (cold, stage_bytes) = select_banks(sizes, fixed, available).ok_or_else(|| {
            crate::ModelError::WeightBudgetTooSmall {
                fixed_bytes: fixed,
                staging_bytes: sizes.iter().copied().max().unwrap() + Spill::metadata_bytes(),
                budget,
            }
        })?;
        let mut banks = banks.into_iter();
        Ok(Some(Self {
            banks: std::array::from_fn(|i| {
                let bank = banks.next().unwrap();
                cold[i].then_some(bank)
            }),
            stage_bytes,
        }))
    }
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
}

#[derive(Clone, Debug)]
struct LruCache {
    slots: Vec<CacheSlot>,
    lookup: [[Option<usize>; NEXP]; N_PHYS],
    tick: u64,
    table_layer: Option<usize>,
    table_dirty: bool,
}

impl LruCache {
    fn new(cap: usize) -> Self {
        Self {
            slots: vec![
                CacheSlot {
                    entry: None,
                    last_used: 0,
                };
                cap
            ],
            lookup: [[None; NEXP]; N_PHYS],
            tick: 0,
            table_layer: None,
            table_dirty: true,
        }
    }

    #[cfg(test)]
    fn reset(&mut self) {
        self.slots.fill(CacheSlot {
            entry: None,
            last_used: 0,
        });
        self.lookup = [[None; NEXP]; N_PHYS];
        self.tick = 0;
        self.table_layer = None;
        self.table_dirty = true;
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
                self.slots[slot].last_used = tick;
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
            };
            self.lookup[layer][e] = Some(victim);
            self.table_dirty = true;
            to_load.push((e, victim));
        }

        (hits, miss_count, to_load)
    }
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

/// A staged cold layer: its address table and, after a prefetch, the fences its submit keeps.
pub(crate) struct Staged<'a> {
    pub(crate) table: &'a Buffer<ExpertAddress>,
    pub(crate) fence: Option<StackFence<'a>>,
}

/// Prefill steps with at least this many live rows prefetch whole cold banks. A 256-row
/// chunk routes to about three quarters of a bank's experts.
pub(crate) const PREFETCH_MIN_ROWS: usize = 128;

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
    cache_cap: usize,
    lru_enabled: bool,
    mode: StageMode,
    /// Bank-mode key `(layer, loaded)` of the address table on the device, if any.
    table_for: Option<(usize, u128)>,
    prefetch: Option<Prefetch>,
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
            lru_enabled,
            mode: StageMode::Bank {
                layer: None,
                loaded: 0,
            },
            table_for: None,
            prefetch,
            traffic: Traffic::default(),
        })
    }

    pub(crate) fn cold(&self, layer: usize) -> bool {
        self.banks[layer].is_some()
    }
    pub(crate) fn bytes(&self) -> usize {
        self.stage.len()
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
        // This blocking mask read follows the previous consumer and the current router
        // on their owning stream. It retires previous use before stage/table overwrite.
        let mut mask = [0u32; MASK_WORDS + 1];
        stream.memcpy_dtoh(&self.mask, &mut mask[..])?;
        if mask[MASK_WORDS] != 0 {
            return Err(crate::ModelError::InvalidExpertRoute.into());
        }
        let want = mask[..MASK_WORDS]
            .iter()
            .enumerate()
            .fold(0u128, |all, (i, &word)| {
                all | (u128::from(word) << (i * 32))
            });

        let want_count = want.count_ones() as usize;
        let use_cache =
            self.lru_enabled && count <= 16 && want_count <= self.cache_cap && self.cache_cap > 0;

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
                self.mode = StageMode::Cache(LruCache::new(self.cache_cap));
            }
            let StageMode::Cache(cache) = &mut self.mode else {
                unreachable!()
            };
            let (hits, misses, to_load) = cache.step(layer, want);

            if !to_load.is_empty() {
                let stage_res: Result<()> = (|| {
                    for &(e, slot) in &to_load {
                        let slot_base = slot * self.slot_bytes;
                        let offsets = [slot_base, slot_base + self.gu_slot];
                        for (stack_idx, stack) in bank.stacks.iter().enumerate() {
                            let start = stack.at + e * stack.stride;
                            let end = start + stack.stride;
                            let dst_off = offsets[stack_idx];
                            let src = match &self.pinned[layer] {
                                Some(pinned) => pinned.span(start..end),
                                None => model.weights[layer].packed_span(
                                    &model.g,
                                    bank.dense + start,
                                    stack.stride,
                                ),
                            };
                            stream.memcpy_htod(
                                src,
                                &mut self.stage.slice_mut(dst_off..dst_off + stack.stride),
                            )?;
                            if !stack.guard.is_empty() {
                                let g_start = dst_off + stack.stride;
                                stream.memset_zeros(
                                    &mut self.stage.slice_mut(g_start..g_start + stack.guard.len()),
                                )?;
                            }
                            self.traffic.bytes += stack.stride as u64;
                        }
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

            if cache.table_layer != Some(layer) || cache.table_dirty {
                let stage_base = {
                    let (base, _stage_borrow) = self.stage.device_ptr(stream);
                    crate::driver::address(base)
                };
                let host_table = self.table_host.as_mut_slice()?;
                for (expert, entry) in host_table.iter_mut().enumerate() {
                    if want & (1u128 << expert) != 0 {
                        let slot = cache.lookup[layer][expert].expect("loaded in cache");
                        let slot_base = slot * self.slot_bytes;
                        *entry = ExpertAddress {
                            gu: stage_base + slot_base as u64,
                            down: stage_base + (slot_base + self.gu_slot) as u64,
                        };
                    } else {
                        *entry = ExpertAddress { gu: 0, down: 0 };
                    }
                }
                stream.memcpy_htod(
                    &HostPrefix(&mut self.table_host, NEXP),
                    &mut self.table,
                )?;
                cache.table_layer = Some(layer);
                cache.table_dirty = false;
                self.table_for = None;
            }

            self.traffic.calls += 1;
            self.traffic.hits += hits;
            self.traffic.misses += misses;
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
        if std::env::var_os("INKSPREN_TRACE_SPILL").is_some() && self.traffic.calls > 0 {
            let total = self.traffic.hits + self.traffic.misses;
            let pct = if total > 0 {
                self.traffic.hits as f64 * 100.0 / total as f64
            } else {
                0.0
            };
            eprintln!(
                "[inkspren] spill: cap={} calls={} hits={} misses={} ({pct:.1}% hit), {:.2} MiB H2D",
                self.cache_cap,
                self.traffic.calls,
                self.traffic.hits,
                self.traffic.misses,
                self.traffic.bytes as f64 / (1024.0 * 1024.0)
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
