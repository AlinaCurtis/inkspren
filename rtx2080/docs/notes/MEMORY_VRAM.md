# Memory & VRAM Levers (27, 14, 17) — 2026-12-10

**Session:** `Antigravity-Gemini-4-Neon-Inkling-MemVram`  
**Worktree / Branch:** `inkspren-memvram/` (`mem-vram` based on `cuda-2080` @ `b48fabd`, uncommitted, **not landed**).  
**Final binary:** `inkspren-memvram/target/release/inkspren` (`sha256: b96b85e9432a17f4`, built 2026-12-10 16:37).  
**Status on 2026-12-10:** **All three levers (27, 14, 17) implemented, CPU-tested, parity-gated, and GPU-verified through 979K tokens.** Total GPU time: **183 min (3 h 03 min)** of the 5 h budget.

---

## Plain Summary per Lever

### Lever 27 — 1M RAM guard (`INK_PINNED_HEADROOM_MIB` + retry)
- **What changed:** Replaced the hardcoded `2 GiB` (`PINNED_HOST_HEADROOM`) limit and permanent `full = true` latch in `crates/inkspren-gpu/src/cache/pager/wht/cold.rs` with `INK_PINNED_HEADROOM_MIB` (default `2048` MiB = 2 GiB) and `PinnedGrowthGate`. When `MemAvailable < chunk + headroom`, the arena logs `[wht] pinned KV arena paused` once and falls back to pageable RAM without latching `disabled`, so later spills retry checking `MemAvailable` and resume pinning once RAM frees up (`[wht] pinned KV arena resumed`). Driver allocation failures back off for 64 spills (`PINNED_ALLOC_RETRY_SPILLS`) and retry.
- **Measured gain (979,364 tokens, `lbv2_66ebd34d5a08c7b9b35e035d`, `PARKING_RAM_MIB=0`, `INK_PINNED_HEADROOM_MIB=1024`, `evals.py` running):**
  - Decode with GPU page cache **ON:** **50.26 tok/s** (`19.90 ms/tok`, `71.44%` hit, `6,607.8 MiB` H2D) vs forced **OFF:** **47.04 tok/s** (`21.26 ms/tok`, `70.75%` hit, `6,766.3 MiB` H2D) — **+6.8% (+3.22 tok/s, −1.36 ms/tok)** with identical `token_digest` (`b04b67657b3a2c0b`).
  - Lowest `MemAvailable`: **2,473 MiB** (ON) and **2,499 MiB** (OFF); `0` arena pauses, `0` OOMs, `pages=2183/59089/0` (`0` disk).
- **Gates:** CPU tests `55/55` core, `120/120` gpu; GPU unit tests `3/3` (`pinned_arena_retries_after_headroom_recovers`, `shrunk_cache_refetches_pages_of_its_dropped_segment`, `gpu_clock_cache_matches_reference_and_handles_grow_shrink`); parity `9/9 identical` vs `shared-1210` (Lever 27 standalone) and full-build parity below.
- **Linux sysctls:** proposed in writing only in Section 1 (not applied; require `sudo`).

### Lever 14 — Reliable width 640 at 322K
- **What changed:** Combined step-512 WHT summaries above 1,024 pages (`wht.rs`, opt-out `INK_SUMMARY_POW2=1`) with on-demand `wide_splits = 1` on CUDA pure KV4 (`lib.rs`, `WideSplitPolicy::SlimWhenNeeded`, override `INK_WIDE_SPLITS=1|8`). On CUDA, `wide_splits = 8` stays active whenever it fits the same best width (and always below `EXT = 1,024` rows) so identical-setup runs remain bit-identical, dropping to `wide_splits = 1` whenever it unlocks a wider width, fits a pinned width, avoids lowering the cold-cache tier, or rescues a fragmented allocation.
- **Measured gain (322,409 tokens, `lbv2_66fcffd9bb02136c067c94c5`, fresh server):**
  - Spilling reserve dropped **`395 → 356 MiB` (`−39 MiB`)**, raising `available` from `471 → 510 MiB`, while `splits = 1` lowered `need(640)` from **`412 → 359 MiB` (`−53 MiB`)** (**+92 MiB total margin** toward width 640; even a tight 389 MiB fresh server now has **+69 MiB** spare above `w=640`).
  - On this clean server, unpinned 322K unlocked **`w=896`** (`need=502 MiB`), cutting prefill from **`474.55 s` (`679.4 tok/s`, pinned `w=512`) → `405.08 s` (`795.9 tok/s`)** — **`−69.5 s` (`+17.1%` faster prefill)** with unchanged decode (`56.3 vs 56.2 tok/s`, cold cache grew to `4,724` pages / `609.0 MiB` at decode).
- **Gates:** Pinned `w=512` at 322K (`INK_PREFILL_WIDTH=512 INK_COLD_BANKS=18-23 INK_KV4_GPU_PAGES=512`) is **100% bit-identical** to `inkspren/target/release/inkspren` (`token_digest = 382a761716e64f2a`, `474.55 s` vs `475.01 s`).

### Lever 17 — Prefill width above 524K tokens
- **What changed:** Three complementary non-lossy pieces working in order:
  1. Step-512 WHT summaries above 1,024 pages (`wht.rs:summary_allocation_pages`): eliminates the 104 → 208 MiB power-of-two doubling at 524K (`−91 MiB` at 557K, `−52 MiB` at 768K, `−13 MiB` at 979K, `−195 MiB` past 2^20).
  2. On-demand `wide_splits = 1` on CUDA pure KV4 (`lib.rs`): lowers `need(512)` `330 → 287 MiB` (`−43 MiB`) and `need(640)` `412 → 359 MiB` (`−53 MiB`).
  3. Adaptive prefill cold-cache tier fallback (`choose_prefill_cache_tier` in `lib.rs` + `cold.rs`): only if `2,048` cold-cache pages still leave `< min_wide_bytes`, lowers the initial prefill cold-cache tier to `1536` (`−66 MiB`) or `1024` (`−132 MiB`) so `w=512` fits; `grow_cold_cache` regrows on decode step 1.
- **Measured gain (557K and 979K, `PARKING_RAM_MIB=0`, under RAM watchdog):**
  - **557,157 tokens (`lbv2_66ed24c5821e116aacb1eee6`):** old shared binary had `reserve=500 MiB`, `available=366 MiB` (only `36 MiB` over `need(512)=330 MiB`), ran `w=512` in **`931.63 s` (`598.0 tok/s`)**. New build had `reserve=409 MiB` (`−91 MiB`), `available=457 MiB` (**+170 MiB** over `need(512)=287 MiB`), unlocked **`w=768` (`splits=1`)**, cutting prefill to **`837.29 s` (`665.4 tok/s`, −94.3 s / +11.3%)**, decode `53.9 vs 54.3 tok/s`, lowest `MemAvailable` `7,198 MiB`.
  - **979,364 tokens (`lbv2_66ebd34d5a08c7b9b35e035d`, `INK_PINNED_HEADROOM_MIB=1024`):** earlier `l27-1m-on` (pre-Lever 17) had `reserve=500 MiB`, `available=320 MiB < 330 MiB`, fell back to `w=256`, and took **`2,526.75 s` (`387.6 tok/s`, 42.1 min)**. New build had `reserve=487 MiB` (`−13 MiB`), `available=379 MiB` (**+92 MiB** over `need(512)=287 MiB`), unlocked **`w=640` (`splits=1`, `need=359 MiB`)**, cutting prefill to **`1,875.99 s` (`522.1 tok/s`, 31.3 min — −650.8 s / −10.8 min / +34.7% faster)**, decode **`50.27 tok/s`** (`72.79%` GPU cache hit, grew to `2,350` pages / `302.9 MiB`), lowest `MemAvailable` **`3,440 MiB`**, `0` pauses, `0` OOMs.
- **Gates:** Final parity (`memvram-final` vs back-to-back `shared-postreboot`): **8/9 identical** + 1 `SETUP` (`kv4/lbv2_66f78ecf` unlocked `w=1280` vs `1024`, `14.56 → 13.95 s`). With `INK_PREFILL_WIDTH=896` (`memvram-final-pin896` vs `land-swadef-1208`): **8/8 identical**. Unpinned `memvram-final` vs `land-swadef-1208`: **6/9 identical + 3 `SETUP`**, **0 mismatches**.

---

## 1. Lever 27: 1M RAM Guard (`INK_PINNED_HEADROOM_MIB` + Retry)

### Code Changes (`crates/inkspren-gpu/src/cache/pager/wht/cold.rs`)
- `DEFAULT_PINNED_HOST_HEADROOM_MIB = 2048` (`PINNED_HOST_HEADROOM = 2 GiB`).
- `parse_pinned_headroom_bytes(raw)` parses `INK_PINNED_HEADROOM_MIB` (MiB → bytes with `saturating_mul(1 << 20)`), falling back to `2048 MiB` with a warning on invalid values.
- `PinnedGrowthGate` replaces `PinnedArena::full`:
  - `disabled`: set only by `INK_PIN_COLD_KV=0` (or test `restrict_backing`).
  - `paused`: set when `MemAvailable < chunk_bytes + headroom` (logged once), **without** setting `disabled`. Later spills re-check `MemAvailable` and resume pinning when memory frees up.
  - `alloc_backoff`: if `pinned::<u16>(stream, words)` fails despite `MemAvailable`, skips pinning for `PINNED_ALLOC_RETRY_SPILLS = 64` spills, then retries.

### Verification (2026-12-10)
1. **CPU tests:** `cache::pager::wht::cold::pinned_headroom_parsing_and_retry_gate` passes.
2. **GPU unit tests (`memvram-l27-tests`):** **3/3 passed**:
   - `pinned_arena_retries_after_headroom_recovers` (forced `headroom = u64::MAX / 2` → `Location::Ram(_)`, `paused=true, disabled=false`; lowered `headroom = 0` → retried, allocated pinned chunk, returned `Location::Pinned(0)` with exact bytes).
   - `shrunk_cache_refetches_pages_of_its_dropped_segment`.
   - `gpu_clock_cache_matches_reference_and_handles_grow_shrink`.
3. **Standalone Lever 27 parity (`memvram-l27`, binary `ba473abf0597390e`):**
   - vs `shared-1210`: **9/9 identical** (exit 0).
   - vs `land-swadef-1208`: **7/9 identical + 2 SETUP** (`kv4/lbv2_66f78ecf` width `[896] → [1024]`, `kv4-spill/lbv2_66f599ef` cold banks `[19, 20, 21, 23] → [20, 21, 22, 23]`).
4. **~1M-Token A/B (`lbv2_66ebd34d5a08c7b9b35e035d`, 979,364 prompt tokens):**
   - Config: `evals.py run longbench_v2 --kv kv4 --tokens 950k-1000k --tasks lbv2_66ebd34d5a08c7b9b35e035d --max-tokens 1024 --seed 42 --no-runaway-stop`, `INKSPREN__PARKING_RAM_MIB=0`, `INK_PINNED_HEADROOM_MIB=1024`, monitored every 2 s via `/proc/meminfo` + RSS watchdog.

| Metric | `l27-1m-on` (GPU cache ON) | `l27-1m-off` (`INK_WHT_GPU_CACHE=0`) | Delta |
|---|---|---|---|
| Prefill width & spare VRAM | `w=256` (`available=320 MiB`, `need(512)=330 MiB`) | `w=256` (`available=320 MiB`, `need(512)=330 MiB`) | identical |
| Wall / Prefill time | `2,548.57 s` / `2,526.75 s` (`387.6 tok/s`) | `2,545.04 s` / `2,521.85 s` (`388.4 tok/s`) | within 0.2% |
| Decode time (1,024 tokens) | `20.3738 s` (**50.26 tok/s**, `19.90 ms/tok`) | `21.7700 s` (**47.04 tok/s**, `21.26 ms/tok`) | **+6.8% (+3.22 tok/s, −1.36 ms/tok)** |
| Decode cold cache (`8,184` visits) | `71.44%` hit (`1,025,610` hits / `410,082` misses) | `70.75%` hit (`1,015,770` hits / `419,922` misses) | +0.69 pp |
| Decode KV H2D | `6,607.8 MiB` | `6,766.3 MiB` | −158.5 MiB |
| End-of-run pages (`gpu/ram/disk`) | `2183 / 59089 / 0` | `2183 / 59089 / 0` | 0 disk |
| `token_digest` | `b04b67657b3a2c0b` | `b04b67657b3a2c0b` | identical |
| Lowest `MemAvailable` | **2,473 MiB** (`t=2550 s`, `MemFree=237 MiB`, `SwapFree=659 MiB`) | **2,499 MiB** (`t=2536 s`, `MemFree=221 MiB`, `SwapFree=645 MiB`) | safe (>1 GiB) |
| Peak `serve` / `evals` RSS | `10,441 MiB` / `17 MiB` | `11,679 MiB` / `49 MiB` | no OOM |
| Arena pause events | `0` | `0` | — |

   - **Why `MemAvailable` stayed at `2,473 MiB` (and `3,440 MiB` post-reboot in `l17-979k-new`):** `evals.py` already calls `release_memory()` (`gc.collect()` + `malloc_trim(0)`) after loading `longbench_v2_data.json` (~3.4–4 GiB peak), dropping the Python client RSS to `13–22 MiB` before `serve` allocates KV. Before the reboot, `2,473 MiB` was only ~392 MiB above the old `2,081 MiB` (`2,048 + 33 MiB` chunk) floor: keeping `PARKING_RAM_MIB=512..2048` (default `512` in `evals.py`, `2,048` in `inkspren.sh`) or running an untrimmed client / heavier desktop session pushes `MemAvailable` below `2,081 MiB` and trips the old 2 GiB guard.

### Proposed Host Linux Settings (Written Only — Require `sudo`)

Measured host state on 2026-12-10 (kernel `7.0.0-44-generic`, 14.8 GiB RAM):

| Setting | Observed on host (2026-12-10) | Proposed for 1M runs (pack 07) | Why |
|---|---|---|---|
| `vm.min_free_kbytes` | `67584` (66 MiB) | `131072` (128 MiB) | Widens `kswapd` async reclaim gap from 16.5 MiB to 153.6 MiB to absorb 33–64 MiB pinned chunk allocations without direct reclaim stalls (~495 MiB total reserve vs ~159 MiB). |
| `vm.watermark_scale_factor` | `10` | `100` | Pairs with `min_free_kbytes=131072` for async `kswapd` wakeups. |
| `vm.watermark_boost_factor` | `15000` | `0` | Prevents temporary watermark boosts during compaction from causing phantom `MemAvailable` drops that falsely trip the arena guard. |
| THP `defrag` | `[madvise]` (with `enabled=[madvise]`) | `never` (`/sys/kernel/mm/transparent_hugepage/defrag`) | Avoids synchronous 2 MiB compaction stalls colliding with unmovable `FOLL_PIN` pages. |
| Swapfile | `/swap.img` `4G` (`~3.2G` used before reboot; `4,093 MiB` free after) | `8–16 GiB` NVMe swapfile | Absorbs pageable desktop/Python client pages under 1M+ runs (`MemFree` hit `221–237 MiB` and `SwapFree` dropped to `645–659 MiB` even headless). |
| `evals.py` cgroup cap (optional) | uncapped (after `malloc_trim`) | `systemd-run --user --scope -p MemoryHigh=1536M` | Prevents an untrimmed dataset load in a client from starving CUDA pinning or triggering wrong-process OOM kills (`pinned_vm` is excluded from `oom_badness()`). |

Temporary commands (revert on reboot; **not run**):
```bash
sudo sysctl -w vm.min_free_kbytes=131072 vm.watermark_scale_factor=100 vm.watermark_boost_factor=0
echo never | sudo tee /sys/kernel/mm/transparent_hugepage/defrag
```

---

## 2. Levers 14 + 17: 322K Width 640 & >524K Prefill Width

### Code Changes (`lib.rs`, `wht.rs`, `cold.rs`, `arena.rs`, `tests.rs`)
1. **On-demand slim wide arena on CUDA pure KV4 (`lib.rs:try_wide_prefill`, `WideSplitPolicy::SlimWhenNeeded`):**
   - **Parity finding during testing:** An initial unconditional `wide_splits = 1` on CUDA changed `kv4/aime_2025_02` (752 tokens, `6c41ea95 → 6ef0ee7b`, prefill `1.15 → 0.80 s`) while leaving `kv4/lbv2_66f78ecf` (16,478 tokens) bit-identical. Root cause: in `serve` mode, `live_geometry(extent)` (`serve/concurrent_state.rs:103` → `cache/mod.rs:177`) sizes `SWA` `cap = extent.min(EXT)`. For `752 < 1,024`, `cap = 752 != EXT`, so `schedule/mod.rs:3051` sets `tensor = false` and runs `SwaAttnChunk` (not `SwaAttnFlash`) over all 752 tokens; `ar.max_split = 1` changes `SwaAttnChunk` from `nsplit = 8` to `nsplit = 1`, altering FP reduction order. For `extent >= EXT` (`1,024`), `cap == EXT` and `SwaAttnFlash` runs without touching `ar.part` or `ar.max_split`.
   - **Clean fix (`WideSplitPolicy::SlimWhenNeeded`):** Keep `wide_splits = 8` on CUDA whenever it fits the same best width (and always when `end < EXT` or `is_kv8()`), switching to `wide_splits = 1` only when `end >= EXT` and `1` unlocks a strictly wider width than `8`, fits a pinned width that `8` cannot, avoids lowering the cold-cache tier, or rescues a fragmented `try_wide_prefill` allocation. ROCm keeps its existing `wide_splits = 1` default; `INK_WIDE_SPLITS=8|1` overrides for testing.
   - **Arena savings (`85.25 KiB/row`):** `w=512`: `329.6 → 287.0 MiB` (**−42.6 MiB**); `w=640`: `411.8 → 358.6 MiB` (**−53.2 MiB**); `w=768`: `494.1 → 430.1 MiB` (**−64.0 MiB**); `w=896`: `576.3 → 501.7 MiB` (**−74.6 MiB**); `w=1024`: `658.5 → 573.2 MiB` (**−85.3 MiB**).
2. **Finer WHT summary growth (`wht.rs:summary_allocation_pages`):**
   - Power-of-two up to `1,024` pages (`131K` tokens), then multiples of `512` pages (`64K` tokens = `13.0 MiB` across 8 full slots; opt-out `INK_SUMMARY_POW2=1`). Selector scratch keeps `allocation_pages` (~2–4 MiB).
3. **Adaptive prefill cold-cache tier fallback (`lib.rs:prepare_wht_prefill` + `choose_prefill_cache_tier` + `cold.rs`):**
   - When `remaining_device_budget` is `None` and `cold.stages.is_none()`, if `2,048` cold-cache pages leave `< min_wide_bytes` (computed with `split_policy.min_splits()` = `287 MiB`), tries `1536` (`−66.0 MiB`) then `1024` (`−132.0 MiB`), taking the largest tier that lets `MIN_WIDE` fit. If even `1024` cannot fit `MIN_WIDE` (e.g. 48K `--spill` with `INK_KV_RESERVE_MIB=0` and extra resident banks), leaves `2048` untouched. Decode regrows the cold cache on step 1 via `grow_cold_cache`.

### Spilling Prefill Reserve & Margin Breakdown

| Context | Old `summaries` | New `summaries` | Old `reserve` | New `reserve` | Total margin gain (`w=512` / `w=640`) |
|---|---|---|---|---|---|
| 322K (`322,409`) | `104.0 MiB` (4,096 pg) | `65.0 MiB` (2,560 pg) | `395 MiB` | `356 MiB` (**−39 MiB**) | **+81.6 MiB** / **+92.2 MiB** |
| 557K (`557,157`) | `208.0 MiB` (8,192 pg) | `117.0 MiB` (4,608 pg) | `500 MiB` | `409 MiB` (**−91 MiB**) | **+133.6 MiB** / **+144.2 MiB** |
| 768K (`768,000`) | `208.0 MiB` (8,192 pg) | `156.0 MiB` (6,144 pg) | `500 MiB` | `448 MiB` (**−52 MiB**) | **+94.6 MiB** / **+105.2 MiB** |
| 979K (`979,364`) | `208.0 MiB` (8,192 pg) | `195.0 MiB` (7,680 pg) | `500 MiB` | `487 MiB` (**−13 MiB**) | **+55.6 MiB** (or +121.6 w/ `1536` tier) |
| 1048K+ (`1,048,704`) | `416.0 MiB` (16,384 pg) | `221.0 MiB` (8,704 pg) | — | — | **−195.0 MiB** crossing 2^20 |

### Verification Results (2026-12-10, final binary `b96b85e9432a17f4`)

1. **CPU tests:**
   - `cargo test --release -p inkspren-core --lib`: **55 passed; 0 failed; 1 ignored**.
   - `cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib`: **120 passed; 0 failed; 24 ignored**, including `single_split_kv4_arena_fits_moe_sum_and_saves_stride`, `summary_growth_copies_only_initialized_complete_pages`, `choose_prefill_cache_tier_only_lowers_when_needed_to_fit_min_wide`, `choose_wide_splits_keeps_8_unless_slim_unlocks_wider_or_fits_pinned`, and `pinned_headroom_parsing_and_retry_gate`.

2. **Greedy parity gate (post-reboot, 2026-12-10):**
   - `shared-postreboot` (`inkspren/target/release/inkspren`) vs `memvram-final` (`--spill`, all defaults): **8/9 identical + 1 `SETUP`** (`kv4/lbv2_66f78ecf` unlocked `w=1280` vs `w=1024`, prefill `14.56 → 13.95 s`; `kv4/aime_2025_02` `6c41ea95dab4d63d` and `kv4-spill/lbv2_66f599ef` `a9bcb8e54bc0ee16` both identical).
   - `land-swadef-1208` vs `memvram-final-pin896` (`INK_PREFILL_WIDTH=896`): **8/8 identical** (exit 0).
   - `land-swadef-1208` vs `memvram-final` (`--spill`, unpinned): **6/9 identical + 3 `SETUP`**, **0 mismatches**.

3. **Long-context GPU measurements (322K, 557K, 979K):**

| Run | Prompt | Binary | Setup / Trace | Prefill | Decode | `token_digest` | Min `MemAvailable` |
|---|---|---|---|---|---|---|---|
| `l14-322k-old-w512` | 322,409 (`lbv2_66fcffd9`) | shared `b48fabd` | pinned `w=512`, `reserve=395 MiB`, `avail=471 MiB` | `474.55 s` (`679.4 tok/s`) | `56.2 tok/s` | `382a761716e64f2a` | — |
| `l14-322k-new-w512` | 322,409 (`lbv2_66fcffd9`) | `memvram` `b96b85e9` | pinned `w=512`, `reserve=356 MiB`, `avail=510 MiB`, `splits=8` | `475.01 s` (`678.7 tok/s`) | `56.2 tok/s` | **`382a761716e64f2a`** (exact match) | — |
| `l14-322k-new` | 322,409 (`lbv2_66fcffd9`) | `memvram` `b96b85e9` | unpinned **`w=896`**, `reserve=356 MiB`, `avail=510 MiB`, `splits=1` | **`405.08 s` (`795.9 tok/s`, +17.1%)** | `56.3 tok/s` (`86.43%` hit, `4,724` pg) | `5ade9084895d3d95` | — |
| `l17-557k-old` | 557,157 (`lbv2_66ed24c5`) | shared `b48fabd` | unpinned `w=512`, `reserve=500 MiB`, `avail=366 MiB` (`+36 MiB` margin) | `931.63 s` (`598.0 tok/s`) | `54.3 tok/s` (`85.62%` hit, `4,097` pg) | `f0f161ae97d59784` | `6,892 MiB` |
| `l17-557k-new` | 557,157 (`lbv2_66ed24c5`) | `memvram` `b96b85e9` | unpinned **`w=768`**, `reserve=409 MiB`, `avail=457 MiB` (`+170 MiB` over `w=512`), `splits=1` | **`837.29 s` (`665.4 tok/s`, +11.3%)** | `53.9 tok/s` (`83.43%` hit, `3,880` pg) | `648c87ca39db626a` | `7,198 MiB` |
| `l27-1m-on` (baseline) | 979,364 (`lbv2_66ebd34d`) | `memvram` L27-only | unpinned `w=256`, `reserve=500 MiB`, `avail=320 MiB` (`−10 MiB` vs `w=512`) | `2,526.75 s` (`387.6 tok/s`) | `50.26 tok/s` (`71.44%` hit, `1,024` tok) | `b04b67657b3a2c0b` | `2,473 MiB` |
| `l17-979k-new` | 979,364 (`lbv2_66ebd34d`) | `memvram` `b96b85e9` | unpinned **`w=640`**, `reserve=487 MiB`, `avail=379 MiB` (`+92 MiB` over `w=512`), `splits=1` | **`1,875.99 s` (`522.1 tok/s`, +34.7%)** | `50.27 tok/s` (`72.79%` hit, `2,350` pg, `256` tok) | `9f896a0f6e9cfb91` | `3,440 MiB` |

---

## 3. New Knobs Summary

| Knob | Default | Purpose |
|---|---|---|
| `INK_PINNED_HEADROOM_MIB` | `2048` (2 GiB) | Minimum `MemAvailable` (MiB) kept above each new pinned cold-KV chunk before pausing pinned growth (retries when RAM frees up). Recommended `1024` for ~1M runs with `INKSPREN__PARKING_RAM_MIB=0`. |
| `INK_WIDE_SPLITS` | unset (adaptive on CUDA) | `8` forces 8-split wide arenas (old CUDA behavior); `1` forces 1-split pure-KV4 arenas. Unset uses 8 splits whenever it fits the same width and 1 split when it unlocks a wider width (for `end >= 1024`). |
| `INK_SUMMARY_POW2` | unset (`0`) | Set to `1` to revert WHT summary growth above 1,024 pages to power-of-two doubling. |

---

## 4. GPU Time Used (2026-12-10, from `.gpu/history.log`)

| Job | Duration | Outcome | Log |
|---|---|---|---|
| `memvram-l27-tests` | `< 1 min` (0m16s) | exit 0 (3/3 GPU unit tests) | `bench/results/gpu/20261210-052456-memvram-l27-tests.log` |
| `parity-memvram-l27` | `3 min` (3m21s) | exit 0 (9/9 vs `shared-1210`) | `bench/results/gpu/20261210-052459-parity-memvram-l27.log` |
| `l27-1m-on` | `42 min` (42m47s) | exit 0 (979K ON: 50.26 tok/s) | `bench/results/gpu/20261210-052835-l27-1m-on.log` |
| `l27-1m-off` | `42 min` (42m41s) | exit 0 (979K OFF: 47.04 tok/s) | `bench/results/gpu/20261210-061134-l27-1m-off.log` |
| `parity-memvram-all` | `4 min` (4m57s) | exit 1 (caught `aime_2025_02` `ws=1` diff) | `bench/results/gpu/20261210-161326-parity-memvram-all.log` |
| `parity-diag-ws8` | `1 min` (1m47s) | exit 0 (confirmed `ws=8` 8/8 identical) | `bench/results/gpu/20261210-162053-parity-diag-ws8.log` |
| `diag-aime02` + `nsys-aime02` | `< 1 min` (0m35s) | exit 0 (pinpointed `SWA cap=752 < EXT`) | `bench/results/gpu/20261210-163138-diag-aime02.log` |
| `parity-memvram-final` | `8 min` (8m08s) | exit 0 (`8/9` + 1 SETUP vs `shared-postreboot`; `8/8` pinned `w=896`) | `bench/results/gpu/20261210-163741-parity-memvram-final.log` |
| `l14-322k` | `23 min` (23m19s) | exit 0 (`w=896` 405s vs `w=512` 475s; pinned `w=512` bit-identical) | `bench/results/gpu/20261210-164615-l14-322k.log` |
| `l17-557k` | `29 min` (29m58s) | exit 0 (`w=768` 837s vs old `w=512` 932s, +11.3%) | `bench/results/gpu/20261210-171020-l17-557k.log` |
| `l17-979k-new` | `31 min` (31m41s) | exit 0 (`w=640` 1876s vs `w=256` 2527s, +34.7%; min RAM 3,440 MiB) | `bench/results/gpu/20261210-174036-l17-979k-new.log` |
| **Total used** | **183 min (3 h 03 min)** | of 5 h budget (~1 h 57 min under budget) | — |


## Landing (2026-12-11, Claude-Opus-Inkling-Orchestrator)

User: "Yes, land them". Commit `764f4b3` on `mem-vram`, fast-forwarded into `cuda-2080`; the shared binary was rebuilt at 14:21 (old one kept as `bench/results/bins/inkspren-b48fabd`). CPU tests 120/120. Parity of the old against the rebuilt binary, back to back: **8/9 identical, 1 SETUP** (`kv4/lbv2_66f78ecf` prefilled at width 1280 instead of 1024). `land-memvram-1211` is the new parity reference. Nothing is pushed.
