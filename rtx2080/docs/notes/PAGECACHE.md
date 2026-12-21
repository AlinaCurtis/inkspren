# Lever 6: GPU-side decode page cache (CLOCK) for spilled KV

Status on 2026-12-06: **landed** in `cuda-2080` as `3e5784d` (Claude-Opus-Inkling-Orchestrator, user's go-ahead); the shared binary `inkspren/target/release/inkspren` is rebuilt (sha256 `948c9c592188f14a`) and `bench/parity.py --spill` gives 9/9 identical against `land-pin-1205` (label `land-pagecache-1206`). The old binary is kept as `bench/results/bin/inkspren-545817d`. Implemented on engine branch `wht-gpu-cache` in `inkspren-pagecache/` (based on `cuda-2080` @ `545817d`), by `Antigravity-Gemini-4-Neon-Inkling-PageCache`. Bit-identical (`9/9` greedy parity vs `land-pin-1205`, identical 110K text, identical 322K `token_digest`). Off switch: `INK_WHT_GPU_CACHE=0` restores the host LRU path.

## Summary

- **Phase 1 measurement (`545817d`, `INK_WHT_PROFILE=1`):** on the current binary, the per-visit host round trip during spilled-KV decode costs **`0.630 ms/tok`** at 110K and **`1.050 ms/tok`** at 322K (steady state). That clears the ~1 ms/tok gate at 322K and scales linearly with cold page count toward 600K–1M.
- **Phase 2 design:** decode cold-page bookkeeping (`k_wht_cache_lookup`) and indirect head gathering (`k_wht_gather_heads_indirect`) run entirely on the GPU with no per-visit host sync, using a per-head CLOCK policy with `seed_from_host` preserving prefill's warm frames.
- **Phase 3 verification (`Q15`):**
  - **Greedy parity (`bench/parity.py --spill`):** **9/9 identical** against `land-pin-1205` (no setup differences).
  - **110K needle (`bench/needle_110k.txt`, 323 greedy tokens):** identical text (`HELIOTROPE-42`), **59.54 → 60.97 tok/s** (+2.4 %, −0.39 ms/tok), identical **98.38 %** hit rate (`7,720` misses, `124.4 MiB` H2D).
  - **322K LongBench (`lbv2_66fcffd9bb02136c067c94c5`, 512 tokens):** identical setup and `token_digest` (`3ff2a237ed5357ec`), **53.89 → 55.54 tok/s** (+3.1 %, −0.55 ms/tok), hit rate **86.05 → 86.12 %** (`109,193 → 108,670` misses, `1,759.5 → 1,751.0 MiB` H2D).

---

## Phase 1: Measuring the host round trip (`545817d`)

`545817d` runs next-layer expert prefetch (`INK_EXPERT_PREFETCH=6`, second CUDA stream) by default, and `nsys 2023.4.4`'s `QdstrmImporter` rejects multi-stream prefetch captures ("wrong event order"). Instead, Phase 1 added opt-in CUDA timing events (`INK_WHT_PROFILE=1`, zero overhead when unset) using ping-ponged `TimingEvent` pairs read after the next visit's existing `stream.synchronize()`, adding zero extra synchronizations.

Steady-state per-token breakdown (`bench/results/pagecache-phase1-20261206-0223/summary.txt`, pinned `INK_PREFILL_WIDTH=512 INK_COLD_BANKS=18-23 INK_KV4_GPU_PAGES=512`):

| Metric (per decode token) | 110K needle (258 steady tok) | 322K LongBench (447 steady tok) |
|---|---|---|
| Cold pages / cache frames | 793 / 4,154 | 2,482 / 4,097 |
| Decode speed (steady / overall) | 59.80 / 58.86 tok/s (`16.72 ms/tok`) | 52.87 tok/s (`18.92 ms/tok`) |
| `WhtFetchUnion` (`union`) | `0.035 ms` | `0.035 ms` |
| Mask readback (`dtoh`) | `0.079 ms` | `0.086 ms` |
| GPU idle bubble (`gpu_idle`) | `0.287 ms` | `0.548 ms` |
| Frame table upload (`table_h2d`) | `0.230 ms` (`396.3 KiB`) | `0.380 ms` (`1,243.2 KiB`) |
| **Total round trip (`roundtrip_ms/tok`)** | **`0.630 ms`** | **`1.050 ms`** |
| Host CPU work inside sync (`select` + `cache` + `launch`) | `0.278 ms` (`0.014 + 0.223 + 0.041`) | `0.554 ms` (`0.032 + 0.458 + 0.065`) |
| `k_wht_gather_heads` (`gather`) | `0.055 ms` (`228.4 KiB`) | `0.277 ms` (`2,604.9 KiB`) |
| Cold fold (`fold`) | `0.496 ms` | `0.780 ms` |
| Cache hit rate / misses per tok | `99.06 %` / `13.84` (100 % pinned) | `89.70 %` / `157.87` (100 % pinned) |

Why `1.050 ms/tok` instead of round 2's `~2.3 ms/tok`: round 2 inferred the gap as `wall - ncu` over the whole token (which included ~0.9 ms of non-WHT host gaps that lever 8 later eliminated), and decode itself improved from `46.0 tok/s` (`21.7 ms`) to `~53–54 tok/s` (`~18.6–18.9 ms`). Both `host_cache` (`0.458 ms/tok`) and `table_h2d` (`0.380 ms/tok`, `1,243 KiB/tok`) scale linearly with `cold_pages`, projecting to `~1.7–2.5 ms/tok` at 600K–1M.

---

## Phase 2: Design

Files changed in `inkspren-pagecache/` (branch `wht-gpu-cache`):

- `crates/inkspren-gpu/src/model/kernel.rs` & `device/mod.rs`: registered `WhtCacheLookup` (`k_wht_cache_lookup`) and `WhtGatherHeadsIndirect` (`k_wht_gather_heads_indirect`).
- `crates/inkspren-gpu/src/cache/pager/wht.rs`: added `CacheLookupArgs` (`228` B) and `GatherIndirectArgs` (`64` B) ABI structs.
- `crates/inkspren-gpu/src/kernels/wht_attention.hip`:
  - `k_wht_cache_lookup` (`grid = (1, 1, 1)`, `block = (256, 1, 1)`, 1 warp per KV head):
    1. **Mask scan:** warp-parallel prefix sum over `a.work` (`0..hot_start`) extracts selected logical page IDs deterministically into shared memory (`s_logical[8][128]`).
    2. **Pass 1 (hit check & pin):** maps `logical -> pinned_slot` via `visit_slots`, checks `page_to_frame[pslot * NKV + g]` (`0 = empty`, `frame + 1` cached), marks hits `ref = 1, used = epoch` in `frame_meta`, writes frame address into `table_dev`, and counts per-head misses. Thread 0 writes `*miss_count` and updates `stats = [hits, misses]`.
    3. **Pass 2 (CLOCK eviction):** per head, advances `clock_hand[g]` 32 frames at a time using `ink_ballot32` until finding `!busy && !ref` (clearing `ref` on passed frames, matching `sim_cache.py::clock`). Updates `frame_slot`, `frame_meta` (`ref = 0, used = epoch`), `page_to_frame`, `table_dev`, and emits `[source_bus_addr, frame_addr | g]` into `miss_descs`.
    4. **Segment lookup (`cache_frame_addr`):** `#pragma unroll` over compile-time indices `1..9` so Turing does not spill `CacheLookupArgs` to local memory.
  - `k_wht_gather_heads_indirect` (`grid = (64, 4, 1)`, `block = (256, 1, 1)`): reads `*miss_count` on device (no host readback) and gathers missed head regions from pinned host memory (`PinnedArena` via `cuMemHostGetDevicePointer`).
- `crates/inkspren-gpu/src/cache/pager/wht/cold.rs` & `schedule/mod.rs`:
  - `GpuClockCache` allocates lazily on the first decode visit (`~1.9 MiB` at 322K; zero prefill VRAM overhead) and fences all `PinnedArena` chunks with `mark_host_read`.
  - **`seed_from_host`:** on host → GPU transition, seeds `page_to_frame` and `frame_slot` from `ColdCache::heads` and sets `clock_hand[g]` to the first empty frame (avoiding cold-start misses on pages prefill already cached).
  - **`grow_cache` / `shrink_cache`:** `on_grow` sets `clock_hand = old_cap` so newly added segment frames fill first; `on_shrink` (called after `stream.synchronize()`) clears `page_to_frame` entries pointing to dropped frames `new_cap..old_cap`, zeroes those `frame_slot`/`frame_meta` slices, and wraps `clock_hand >= new_cap` to `0`.
  - **Fallback & off switch:** `INK_WHT_GPU_CACHE=0` disables GPU lookup; prefill (`rows > 1`), `--kv4 full`, pageable/file backing (`INK_PIN_COLD_KV=0`), or `demand > cache.cap` seamlessly fall back to the host path (`deactivate_gpu_cache` syncs GPU hit/miss stats and resets host `HeadCache` before host use).
  - **Profiling & stats:** `INK_WHT_PROFILE=1` remains available on the host path; `Cold::drop` / `GpuClockCache::drop` log `[wht] decode cache (host|gpu): visits=... hits=... misses=...` at request end.

---

## Phase 3: Verification

### Unit tests (`inkspren-pagecache/`)
- **CPU (`cargo test --release`):** `inkspren-core --lib` **55 passed, 0 failed**; `inkspren-gpu --lib` **115 passed, 0 failed**, including two new CLOCK reference tests (`clock_bookkeeping_second_chance_and_visit_pinning` and `clock_grow_fills_new_frames_first_and_shrink_invalidates_dropped`) and the existing truncate/LRU tests.
- **GPU (`--ignored --test-threads=1` via `./gpu.sh`, `20261206-073230-pagecache-unit.log`):** **4/4 passed** in `1.72 s`:
  - `gpu_clock_cache_matches_reference_and_handles_grow_shrink`: verifies hits/misses and exact page bytes against `ClockRef` across initial evictions, `grow_cache` (`256 → 512`), `shrink_cache` (`512 → 256`), and GPU → host → GPU transitions (confirming `seed_from_host` hits all 16×8 host-cached pages).
  - `shrunk_cache_refetches_pages_of_its_dropped_segment`
  - `staging_reuse_waits_for_queued_copies`
  - `cuda_hip_kv4_oracle`

### Parity & decode A/B (`GPU_QUEUE.md` Q15, `bench/micro/pagecache_check.sh`)

#### Why `seed_from_host` mattered (before vs after)
In the initial `Q15` run (`20261206-0250`), `GpuClockCache` cleared its index on the host → GPU transition instead of seeding from `ColdCache::heads`:
- At **110K**, prefill had already loaded the working set into frames `0..2048`. Throwing that away forced `6,320` extra cold-start misses (`14,040` vs `7,720`, `97.06 %` vs `98.38 %`), holding the gain to `+1.27 tok/s` (`59.52 → 60.79 tok/s`).
- At **322K**, the cold start caused `+3,342` extra misses (`112,535` vs `109,193`, `85.63 %` vs `86.05 %`), with `53.60 → 55.71 tok/s`.

#### Final `Q15` results (with `seed_from_host`, `bench/results/pagecache-check-20261206-0732/summary.txt`, exit 0)
- **Greedy parity (`bench/parity.py --spill` vs `land-pin-1205`):** **9/9 identical** (exit 0, no setup differences; 48K spill `62.3 → 63.2 tok/s`).

| Workload (pinned setup) | Arm | Decode speed | Hit rate | Hits / Misses | H2D traffic | Output check |
|---|---|---|---|---|---|---|
| **110K needle** (`512` cap, `323` tok; `WIDTH=512 BANKS=18-23 GPU_PAGES=512`) | `INK_WHT_GPU_CACHE=0` (host LRU) | `59.54 tok/s` (`16.80 ms/tok`) | `98.38 %` | `469,107 / 7,720` | `124.4 MiB` | `HELIOTROPE-42` |
| **110K needle** (`512` cap, `323` tok) | **`INK_WHT_GPU_CACHE=1` (GPU CLOCK)** | **`60.97 tok/s` (`16.40 ms/tok`, +2.4 %, −0.39 ms)** | **`98.38 %`** | **`469,107 / 7,720`** | **`124.4 MiB`** | **identical text** |
| **322K LongBench** (`512` tok; `WIDTH=512 BANKS=18-23 GPU_PAGES=256`) | `INK_WHT_GPU_CACHE=0` (host LRU) | `53.89 tok/s` (`18.56 ms/tok`) | `86.05 %` | `673,716 / 109,193` | `1,759.5 MiB` | `3ff2a237ed5357ec` |
| **322K LongBench** (`512` tok) | **`INK_WHT_GPU_CACHE=1` (GPU CLOCK)** | **`55.54 tok/s` (`18.01 ms/tok`, +3.1 %, −0.55 ms)** | **`86.12 %`** | **`674,239 / 108,670`** | **`1,751.0 MiB`** | **identical digest** |

*(Note: in both 322K arms, `INK_KV4_GPU_PAGES=256` dipped identically by 1 page to `255` at row `262,272` when WHT summaries doubled, ending prefill at `256` with identical `setup` JSON and identical `token_digest`.)*

At 110K, `seed_from_host` matched host LRU down to the exact miss count (`7,720`), and at 322K GPU CLOCK beat host LRU slightly (`86.12 %` vs `86.05 %`, `−523` misses), while removing the per-visit host round trip for `+1.65 tok/s` at 322K (`−0.55 ms/tok`).
