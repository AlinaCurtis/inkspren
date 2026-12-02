use crate::experts::dispatch::{stack_span, ExpertRows};
use crate::model::{
    Iq3Experts, RuntimeModel, E, FF, LOOP_END, LOOP_START, NEXP, N_PHYS, TOPK,
};
use crate::experts::ExpertAddress;
use crate::Result;
use crate::driver::{
    Buffer, DevicePtr, Function, HostBuffer, HostPrefix, LaunchConfig, PushKernelArg, Stream,
};
use std::{ops::Range, sync::Arc};

const MASK_WORDS: usize = NEXP / u32::BITS as usize;
const _: () = assert!(NEXP == 128);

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
    ) -> Result<&'a Buffer<ExpertAddress>> {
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
            }

            self.traffic.calls += 1;
            self.traffic.hits += hits;
            self.traffic.misses += misses;
            return Ok(&self.table);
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
        if prev_layer != Some(layer) || missing != 0 {
            // On an interrupted upload conservatively invalidate the whole stage.
            self.mode = StageMode::Bank {
                layer: None,
                loaded: 0,
            };
            for stack in &bank.stacks {
                stream.memset_zeros(&mut self.stage.slice_mut(stack.guard.clone()))?;
                for experts in crate::device::expert_runs(missing) {
                    let start = stack.at + experts.start * stack.stride;
                    let end = stack.at + experts.end * stack.stride;
                    let src = match &self.pinned[layer] {
                        Some(pinned) => pinned.span(start..end),
                        None => model.weights[layer].packed_span(
                            &model.g,
                            bank.dense + start,
                            end - start,
                        ),
                    };
                    stream.memcpy_htod(src, &mut self.stage.slice_mut(start..end))?;
                    self.traffic.bytes += (end - start) as u64;
                }
            }
            let stage_base = {
                let (base, _stage_borrow) = self.stage.device_ptr(stream);
                crate::driver::address(base)
            };
            let host_table = self.table_host.as_mut_slice()?;
            for (expert, entry) in host_table.iter_mut().enumerate() {
                let addr = |stack: &Stack| {
                    if loaded & (1u128 << expert) == 0 {
                        0
                    } else {
                        stage_base + (stack.at + expert * stack.stride) as u64
                    }
                };
                *entry = ExpertAddress {
                    gu: addr(&bank.stacks[0]),
                    down: addr(&bank.stacks[1]),
                };
            }
            stream.memcpy_htod(
                &HostPrefix(&mut self.table_host, NEXP),
                &mut self.table,
            )?;
            self.mode = StageMode::Bank {
                layer: Some(layer),
                loaded,
            };
        }
        self.traffic.calls += 1;
        self.traffic.hits += (want & previous).count_ones() as u64;
        self.traffic.misses += missing.count_ones() as u64;
        Ok(&self.table)
    }
}

impl Drop for Spill {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        ctx.record_err(crate::driver::guard_cleanup(self.stream.synchronize()));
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
