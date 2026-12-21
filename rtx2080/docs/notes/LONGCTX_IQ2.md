# IQ2_XXS long context on the RTX 2080: KV in system RAM

Status 2026-12-03. The code is on branch `longctx-cuda` in the worktree `inkspren-longctx/` (based on `cuda-2080` f8fb3b7). Round 1 is commit `4bfda7b`. Round 2 (per-head cold cache and LRU in decode, [below](#round-2-per-head-cold-cache-and-lru-in-decode)) is commit `b8b62e5`. Both are fast-forwarded into `cuda-2080`, and `inkspren/target/release` was rebuilt from them on 2026-12-03. Round 3 (MoE prefill kernels, [below](#round-3-moe-prefill-kernels)) is commit `846bd47` on branch `moe-prefill`. It was fast-forwarded into `cuda-2080` and the main binary was rebuilt on 2026-12-03. Round 4 (cold expert prefetch, [below](#round-4-cold-expert-prefetch)) is commit `7c212ab` on branch `expert-prefetch`. It was fast-forwarded into `cuda-2080` and the main binary was rebuilt on 2026-12-03. Round 5 (the far-page fold and the K-quant dense projections, [below](#round-5-the-far-page-fold-and-the-k-quant-dense-projections-2026-12-04)) is commit `d0b5ac4` on branch `expert-prefetch`. On 2026-12-04 it was fast-forwarded into `cuda-2080` (followed there by the decode session's `6893508`) and the main binary was rebuilt at 08:43. Round 6 (mid-range prefill width, [below](#round-6-prefill-width-at-60105k-2026-12-04)) is commit `1a226e1` on branch `prefill-width`. It was fast-forwarded into `cuda-2080` and the main binary was rebuilt on 2026-12-04 at 17:16; the previous binary is kept as `bench/results/bin/inkspren-6893508`.

## Summary

- **The LongBench failure was a bug, not a capacity limit.** On CUDA, KV pages spilled to RAM kept bytes from *other* pages, so the model couldn't read most of a long prompt. The cause: cudarc's pinned host buffers never fence their copies when the context runs without event tracking, which `new_context` sets. A staging buffer was reused while earlier copies were still queued. ROCm (rocmrc) was not affected, which is why IQ3_XXS on the RX 9070 XT passed.
- **The 322K LongBench item now passes**: answer D in both runs, matching IQ3_XXS. Your run hit the 32,768-token cap with no answer after 50 min. The final build finishes the item in 22.8 min.
  - On 2026-12-04 the item passed in **2 of 4 runs** on the shared binary `6893508` (seeds 42 twice, 7 and 11; [round 5](#round-5-the-far-page-fold-and-the-k-quant-dense-projections-2026-12-04)). Both failures broke down while recalling the glossary. The passes on rounds 1–4 were single sampled paths, not a margin.
- **Prefill at 322K: 27.9 min → 18.6 min** (1.5×). The rate falls only 309 → 272 tok/s across the prompt, where your run fell 237 → 170.
- **Decode with most KV in RAM:**
  - 110K: 37.1 → 49.8 tok/s (1.34×), 50.1 after round 2.
  - 322K: 23–25 → 35.3 tok/s (1.45×), then **46.0 tok/s** after round 2 (1.9× your run).
- **Round 2 copies only the KV heads that selected a page, and decode evicts least-recently-used pages.** Decode at 322K now moves 1.9 MB per token over PCIe instead of 83 MB.
- **Round 3 speeds up the MoE prefill kernels by 1.4–1.6×, with bit-identical output.**
  - Prefill at 322K: 18.3 → 13.1 min. The whole item now takes 16.1 min, against 50 min (failed) for the main binary.
  - Prefill at 110K: 335 → 239 s.
  - Short prompts: 361 → 565 tok/s.
  - The main fix: on CUDA, the IQ2 codebooks were read from `__constant__` memory, which serves the per-lane lookups one address at a time.
- **Round 4 copies the cold expert banks (layers 18–23) on a second stream while earlier layers compute.** Output is bit-identical.
  - Prefill at 322K: 13.1 → 12.0 min; the whole item takes 15.0 min.
  - Prefill at 110K: ~239 → ~219 s.
  - Short prompts: 561 → 647 tok/s.
  - 31K with the KV spilling: 350 → 385 tok/s.
- **Round 5 (`d0b5ac4`) speeds up the far-page fold 1.85× and the K-quant dense projections 3×.** Output is bit-identical.
  - Long prompts prefilled slower than short ones because the fold and the sliding window grow over the first ~4K positions.
  - A 640-row chunk past 8K: 1,162 → 967 ms.
  - Prefill at 322K: 12.0 → 10.6 min, run back to back with the round 4 binary. 110K: 217 → 185 s. 31K: 560 → 681 tok/s. Short prompts: 622–640 → 706–779 tok/s.
- **Round 6 (`1a226e1`) fixes the prefill width for ~60–105K prompts: 1.5–1.6× faster prefill there.** The planner promised a fully resident KV reservation that couldn't succeed, or one that left no room for a wide arena, so these prompts prefilled at width 256.
  - 69K: 175 → 109 s. 91K: 225 → 145 s. 102K: 251 → 163 s. A 67.6K needle: 167 → 105 s, same answer.
  - Decode within 1 %. Prompts up to 48K and from 108K keep their plan and their exact output.
- **Round 7 (MoE prefill kernels v2; landed 2026-12-08 as `4e9d3b0` in `cuda-2080`, shared binary rebuilt) doubles the speed of the MoE prefill matrix kernels (2.05–2.2×).** Output is bit-identical. 322K prefill 613 → 524 s.
  - Prefill at 322K: 10.65 → 9.13 min. 110K: 179 → 149 s. 31K: 681 → 837 tok/s; with the KV spilling 432 → 554 tok/s.
- Short-context decode speed is unchanged (synthetic suite below).

## LongBench v2 `lbv2_66fcffd9bb02136c067c94c5` (322,409 tokens, KV4 sparse, temp 0.7)

Each row is a single run at temperature 0.7, so the output length varies from run to run.

| | Your run (main binary) | `longctx-cuda`, selector split | `longctx-cuda`, round 1 (`4bfda7b`) | Round 2: per-head cache | Round 3: MoE prefill | Round 4: expert prefetch |
|---|---|---|---|---|---|---|
| Prefill | 27.9 min (193 tok/s; 237 → 170) | 19.0 min (283 tok/s; 310 → 265) | 18.6 min (289 tok/s; 309 → 272) | 18.3 min (294 tok/s) | 13.1 min (409 tok/s; 444 → 385) | **12.0 min** (448 tok/s; 513 → 413) |
| Prefill width | 256 (after the KV starts spilling) | 512 | 512 | 512 | 512 | 512 |
| Decode | 23–25 tok/s | 29.0 tok/s | 35.3 tok/s | 46.0 tok/s | **46.3 tok/s** | 46.2 tok/s |
| Output | 32,768 tokens, all thinking | 13,115 tokens | 8,833 tokens | 8,833 tokens (same text) | 8,330 tokens | 8,330 tokens (same answer text) |
| Result | **fail**, 50 min | **pass (D)**, 26.5 min | **pass (D)**, 22.8 min | **pass (D)**, 21.5 min | **pass (D)**, 16.1 min | **pass (D)**, 15.0 min |

Round 1 and round 2 use the same seed and produced the same 8,833 tokens, so their speeds compare directly. The round 3 run used the updated `bench/evals.py`, which pins every request to seed 42. Its text therefore differs from rounds 1–2, even though round 3 doesn't change any value: the 110K needle and the shorter checks match the previous binary byte for byte.

## 110K needle (`serve`, temp 0, needle at 10 % depth)

| Build | Prefill | Decode | Answer |
|---|---|---|---|
| main binary | 499.8 s (222 tok/s) | 37.1 tok/s | none (hit the 400-token cap) |
| + staging fence, wider prefill | 362.9 s | 33.2 tok/s | HELIOTROPE-42 |
| + pinned RAM arena, cold-cache growth | 360.7 s | 42.9 tok/s | HELIOTROPE-42 |
| + split page selector | 335.6 s | 47.6 tok/s | HELIOTROPE-42 |
| + round-robin decode fold, ranked cache victims | 335.3 s (331 tok/s) | 49.8 tok/s | HELIOTROPE-42 |
| + per-head cold cache (round 2, old victim policy) | 334.8 s | 48.7 tok/s | HELIOTROPE-42 |
| + LRU victims in decode (round 2, final) | 335.6 s | **50.1 tok/s** | HELIOTROPE-42 |
| round 2 binary, 512-token cap | 335.4 s | 49.7 tok/s | HELIOTROPE-42 (182 tokens) |
| + MoE prefill kernels (round 3), 512-token cap | 238.9 s (452 tok/s) | 49.7 tok/s | HELIOTROPE-42, same 182 tokens |
| + cold expert prefetch (round 4), 512-token cap | **~219 s** (wall 242.9 → 222.6 s) | — | HELIOTROPE-42, same token digest |

The last two rows send `max_tokens` 512 instead of 400, and the request's token budget changes what the model writes. On that request both binaries produce the same token digest.

At 110K the cache already hit ~90 % in decode, so round 2 changes little there. Prefill moves 3.5 GiB host-to-device instead of 14.3 GiB, but prefill time doesn't change.

**Heavy spill at 48K** (`INK_KV_RESERVE_MIB=0`, so 72 % of KV4 is in RAM):
- Main binary: "I can't find a critical field log".
- New build: HELIOTROPE-42.

## Short context (`bench/synthetic.sh` against the new binary)

| | Post-rebase baseline | `longctx-cuda` round 1 | Round 2 |
|---|---|---|---|
| 160 / 400-token decode | 62.00 / 61.28 tok/s | 62.34 / 61.51 tok/s | 62.56 / 61.65 tok/s |
| 12K needle, KV8 (prefill / decode) | 387 / 46.8 | 385 / 47.0 | 387 / 47.2 |
| 12K needle, KV4 sparse | 397 / 50.4 | 398 / 52.3 | 398 / 52.4 |
| 31K needle, KV4 sparse | 371 / 49.5 | 366 / 51.7 | 366 / 51.8 |

All needles recalled in every run. The 31K prefill figure is within the 358–371 range of earlier runs. Round 2 doesn't touch these cases: nothing spills, and the fold kernel's new per-head table lookup costs nothing measurable.

## What changed

1. **Fenced pinned buffers** (`driver/cuda.rs`). `HostBuffer` wraps `PinnedHostSlice` with its own event:
   - A copy through the buffer marks it busy on its stream.
   - The next host borrow waits for the copy.
   - A copy on a different stream waits on the event first.

   This also covers every other pinned buffer in the CUDA build. The GPU test `staging_reuse_waits_for_queued_copies` corrupted 100 of 100 pages before the fix and 0 after.
2. **Wider prefill once KV spills** (`lib.rs`, `try_wide_prefill`). The planner only offered half of spare VRAM to the wide prefill. Once KV spilled on 8 GiB, half was less than width 512 needs, so it fell back to width 256. It now uses all spare VRAM when half isn't enough for 512. Long prompts run at 640 (110K) or 512 (322K).
3. **Pinned RAM arena for spilled KV** (`cold.rs`, `PinnedArena`). Spilled pages go straight into page-locked chunks: an async device-to-host copy with no host wait, and an async copy back on fetch. The pageable path copies every page through the CPU instead. Chunks are added only while 2 GiB of RAM stays available, and they count against the existing RAM-tier limit. `INK_PIN_COLD_KV=0` turns the arena off.
4. **Cold-cache growth in decode.** Wide prefill frees its scratch VRAM when it ends. Decode now grows the GPU page cache of RAM-resident pages into it (in segments, up to 16K pages): 2048 → 4356 pages at 110K, 2048 → 4097 at 322K.
5. **Split page selector** (`wht_attention.hip`). ncu showed `k_wht_select` causing nearly all of the prefill slowdown with depth: 24 ms per 640-token chunk at 6K vs 400 ms at 104K. It ran 64 CTAs per prefill launch and 8 per decode launch, with 4-way shared-memory bank conflicts. It is now two kernels:
   - `k_wht_select_score` scores 64-page tiles across the whole GPU. It uses padded Q staging with float4 loads, and two pages per warp pass so each Q load feeds both pages.
   - `k_wht_select_topk` runs the same radix pass, with the bucket walk spread over a warp.

   Scores and masks are bit-identical to the old kernel, which is kept as the reference in `split_selector_matches_fused`.
6. **Round-robin decode fold tiles.** At batch 1 the fold kernel split pages into contiguous tiles. Selected (exact) pages cluster, so one CTA did most of the work: the cold fold took 190–300 µs and the hot fold 96 µs with only 3 tiles. Tiles now take every n-th page, and short ranges get one page per tile. Prefill is untouched: it uses a single tile.
7. **Cache victims ranked once per fetch** (`rank_victims`). Every missed page scanned all cache slots for a victim. At 322K that is ~460 misses × 4,097 slots per decoded token, and ~7K misses per prefill chunk, all while the GPU waits. One sort per call gives exactly the same victims (`ranked_victims_match_per_miss_scans`).

### Kernel time per step (ncu, `gpu__time_duration`, IQ2_XXS, 110K needle)

| | prefill chunk @6K | prefill chunk @104K | decode token @111K |
|---|---|---|---|
| main binary | 2,091 ms | 2,507 ms (select 400) | 22.2 ms (select 3.3, fold 2.5) |
| `longctx-cuda` | 2,074 ms | 2,149 ms (select 58) | 17.9 ms (select 0.36, fold 1.1) |

## Round 2: per-head cold cache and LRU in decode

### Testing the decode cache policy

`INK_WHT_TRACE=<path>` records, for every decode visit, which cold pages each of the 8 KV heads selected. I recorded 3,000 decode tokens of the 322K item and replayed them against cache policies with the same capacity, 4,097 page frames (`tools/sim_cache.py` in the session scratchpad). The first 300 tokens are warm-up and aren't counted.

What the trace shows:
- Each head picks ~22 cold pages per visit. A selected page is read by only 1.46 of the 8 heads on average, but the old cache copied all 8 heads' data.
- A head reuses 34 % of its pages at the next token.

| Policy (same VRAM) | Hit rate | Host-to-device per token |
|---|---|---|
| Round 1 policy, whole pages | 36.9 % | 81.8 MB (measured: ~83 MB) |
| LRU, whole pages | 76.1 % | 31.0 MB |
| Belady (optimal), whole pages | 88.6 % | 14.8 MB |
| Round 1 policy, per head | 60.6 % | 9.2 MB |
| **LRU, per head** | **88.9 %** | **2.6 MB** |
| Belady (optimal), per head | 94.8 % | 1.2 MB |

The round 1 policy put new pages on probation and evicted the most recently used probation page first. That protects prefill's cyclic sweeps across the 8 visits. In decode it evicts exactly the pages the next token reuses: before the same visit comes round again, the other 7 visits' misses push them out. The replay of the round 1 policy matches the measured traffic, so the simulator is faithful.

### Per-head copies

1. **Selector output per head.** `k_wht_fetch_union` now writes one mask per KV head, each the union over that head's query groups. The host builds `(page, location, head mask)` entries from those masks.
2. **8 per-head cache shares** (`cold.rs` `HeadCache`). The cache frames keep the page layout, and head g of any page lives at head g's offsets in some frame. A frame can hold heads of up to 8 different pages. Each head selects its own top pages, so the 8 shares fill evenly. The fold kernel only changes its table lookup: one frame per (page, head) when `FoldArgs::per_head` is set.
3. **`k_wht_gather_heads` copies only missed heads.** It copies each one's 4 regions (K codes, V codes, K scales, V scales; 16.5 KB per head) into a frame, reading the pinned arena directly over PCIe. That makes one launch per visit, not thousands of small copies. Pages in pageable RAM are read whole into the staging buffer, and only their selected heads are gathered from there. The gather descriptors ride in the same upload as the frame table.
4. **LRU victims in decode** (`Victims::Lru`). It uses an O(1) recency list per head share, so decode doesn't scan the 4,097 frames per head on every visit. That scan cost 2 % of decode at 110K. Prefill keeps the round 1 policy (`Victims::ScanResistant`). I have no prefill trace, so I didn't change it blind.

Effect at 322K:
- Decode moves 1.9 MB per token instead of 83 MB, and runs at 46.0 tok/s instead of 35.3.
- Prefill moves ~74 GiB host-to-device instead of ~369 GiB (5× less) and finishes in 18.3 min instead of 18.6.

## Round 3: MoE prefill kernels

Long prompts prefill at width 512 on this card. At that width the routed MoE kernels took **74 %** of a chunk: 1,084 of 1,465 ms (ncu, one 488-row chunk). They ran at ~2 % of INT8 tensor peak. ncu showed four causes on CUDA:

- **Codebooks in constant memory.** Every IQ2 gate_up kernel looked up its codebook in `__constant__` memory, with a different index on each lane. The constant cache serves one address at a time. The XOR consuming each `LDC.64` held ~70 % of the warp stall samples. Time per layer tracked table size:

  | Format | Table | Time per layer |
  |---|---|---|
  | iq2_xxs | 2 KB | 5.6 ms |
  | iq2_xs | 4 KB | 13.6 ms |
  | iq2_s | 8 KB | 23 ms |

  The shared-memory codebook (`CodebookLds`) existed only in the HIP build.
- **Scalar activation loads in the grouped kernels.** Experts with fewer than 8 tokens in a chunk use the FP32 grouped kernels. Each lane read its 8 activation floats with 8 scalar loads, and each load instruction touched 8 cache lines.
- **The down projection gathered from global memory.** Each warp read activation words and scales from 8 rows per instruction. The 4 warps of a block all read the same data.
- **Each IQ2 octet was decoded twice.** In the s8 MMA layout, a lane decodes 8 weights and uses 4.

Changes, all in `routed_gu.hip` and `routed_down_q8.hip`:

1. **`CodebookLds` on CUDA.** The WMMA kernels (`tensor_gu_q8_cuda`) and the grouped kernels read the codebook from LDS. The pair kernels reuse the staging union instead of declaring two more 9.2 KB buffers (27.6 → 13 KB per block).
2. **16-byte activation loads** in the grouped kernels, used when the rows are 4-float aligned (checked per tile).
3. **K permutation for whole-group scales.** iq2_xxs, iq1_s and iq3_xxs have one scale per 32 columns, so both K16 steps sum into the same int32 accumulators. K is permuted so that each lane owns one octet and decodes it once.
4. **Staged activations in the CUDA down projection.** It stages 4 q8 groups per pass in shared memory, one group per thread.

None of the changes alters a value or the accumulation order, and outputs match the previous binary byte for byte:

| Prompt (IQ2_XXS, KV4 sparse) | `b8b62e5` prefill | Round 3 prefill | Output |
|---|---|---|---|
| 488 tokens (one 512-row chunk) | 361 tok/s | 565 tok/s | identical (96 greedy tokens) |
| 3,772 tokens | 408 tok/s | 595 tok/s | identical |
| 31K needle | 366 tok/s | 513 tok/s | identical (160 tokens) |
| 31K needle, KV spilling (`INK_KV_RESERVE_MIB=0`) | 253 tok/s | 349 tok/s | identical |
| 110K needle (`serve`) | 335.4 s | 238.9 s | same token digest |
| 322K LongBench item | 18.3 min | 13.1 min | pass (D) |

On the 488-token prompt, each change in turn: 361 → 471 (LDS codebooks) → 491 (16-byte loads) → 549 (down staging) → 565 tok/s (K permutation). Decode is unchanged; it uses the mmvq kernels.

### Where a 512-row chunk goes now (nsys, 488-token prompt)

The step takes 856 ms:
- Kernels: 714 ms.
- Cold expert bank copies: **137 ms**, none of it overlapped with kernels. That's 1,651 MiB at 12.6 GB/s: layers 18–23 stream from pinned RAM after routing picks their experts.
- Idle: 5 ms.

Kernel time by category:

| Category | Time | Share |
|---|---|---|
| Dense projections (`k_mv_qk_wmma`, `k_mv_q8_wmma`) | 234 ms | 33 % |
| MoE gate_up | 228 ms | 32 % |
| MoE down | 157 ms | 22 % |
| Attention | 70 ms | 10 % |
| Other | 25 ms | 3 % |

Dense projections are now the largest category. Attention's share grows with context: at 300K the fold and selector add ~300 ms per chunk.

The nsys in `/usr/bin` (2023.4.4) doesn't import its own captures. Run `/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i <file>.qdstrm` on the `.qdstrm` it leaves, then `nsys stats`.

## Round 4: cold expert prefetch

At `INK_KV_RESERVE_MIB=512` the expert banks of layers 18–23 don't fit in VRAM next to the other weights; with the KV spilling, layers 19–23. They sit in pinned RAM, and each layer's bank was copied into one shared 390 MiB stage on the compute stream, after routing had picked its experts. Nothing overlapped those copies: 137 ms of each 856 ms chunk. The coda layers run last in a step (execution positions 42–47), back to back.

Changes, in `experts/spill.rs` plus a fence in `experts/mod.rs`:

1. **A copy stream.** After each prefill submit with at least 128 live rows, the copy stream starts on the next cold bank in execution order, if the stage doesn't hold it yet. The first cold bank of a step loads while the 42 resident layer visits before it run.
2. **Gate_up at the start of the stage, down at the end.** In one cold layer, the gate_up kernels finish before the down kernels start. The next bank's gate_up stack therefore copies as soon as this bank's gate_up kernels are done, while its down kernels still run. The next bank's down stack copies after them.
3. **A fence inside the submit (`StackFence`).** The submit records an event after its last gate_up launch, and waits for the down stack just before its first down launch. The next layer's gate_up kernels start as soon as their own stack is in.
4. **The address table** is uploaded whenever its (layer, experts) key changes, not only when the compute stream copies. A prefetched bank arrives without such a copy.

Prefetches copy whole banks. A chunk routes to 96 of 128 experts per layer at 256 rows and 105 at 768, so whole banks move 16–25 % more bytes. I tried copying only the experts each layer used in the previous chunk: ~7 per layer were then missing, and 20 % fewer bytes moved. It was still slower (31K: 554.5 vs 559.6 tok/s resident, 380.5 vs 385.8 with the KV spilling). The missing experts are known only when the layer starts, and their copies queue behind the down stack still in flight.

| Prompt (IQ2_XXS, KV4 sparse) | Round 3 prefill | Round 4 prefill | Output |
|---|---|---|---|
| 488 tokens (one 512-row chunk) | 561 tok/s | 647 tok/s | identical (96 greedy tokens) |
| 3,772 tokens | 593 tok/s | 648 tok/s | identical |
| 31K needle | 513 tok/s | 560 tok/s | identical (160 tokens) |
| 31K needle, KV spilling (`INK_KV_RESERVE_MIB=0`, 256-row chunks) | 350 tok/s | 385 tok/s | identical |
| 110K needle (`serve`) | wall 242.9 s | wall 222.6 s | same token digest |
| 322K LongBench item | 13.1 min, whole item 16.1 min | 12.0 min, whole item 15.0 min | pass (D), same 8,330 tokens and answer |

The round 3 column was rerun in the same session with the main binary, so it differs slightly from the round 3 table. With `INK_SPILL_PREFETCH=0` the round 4 binary runs at round 3 speed and gives the same output; that run covers the new stack placement on the old copy path.

nsys:

| Step | Round 3 | Round 4 |
|---|---|---|
| 488-token chunk (512 rows, KV resident) | 856 ms; copies 137 ms, none overlapped | 753 ms; copies 158.5 ms (1,914 MiB), 29 ms not overlapped |
| Chunk at ~20K, KV spilling (256 rows) | 751 ms; 104 ms of copies not overlapped | 675 ms; 26.5 ms not overlapped |

The remaining ~27 ms per chunk comes from the coda: its banks copy back to back, ~130 ms of copies against ~105 ms of compute.

## Round 5: the far-page fold and the K-quant dense projections (2026-12-04)

Commit `d0b5ac4` on branch `expert-prefetch`, on top of `7c212ab`; in `cuda-2080` since 2026-12-04, main binary rebuilt 08:43. Both changes are speed-only, with bit-identical output.

### Why long prompts prefill slower from the start (lever 2)

nsys over the first 26 chunks of the 110K needle (640-row chunks, round 4 binary): a chunk takes 961 ms at the start and ~1,200 ms from about position 4K on, then stays flat to 16K. Two kernels grow over those first positions:
- the far-page fold (`k_wht_fold_pages_kv4`), from 30 to ~250 ms per chunk, as each head and 16-row query group reaches its 24 selected far pages;
- the sliding-window attention, from 83 to 164 ms, until its 1,024-token window is full.

A plateau chunk then spends: dense 279 ms, MoE gate_up 262, MoE down 185, fold ~250, sliding window 164.

The fold runs in 128-row launches, five per chunk per full-attention visit. ncu on one launch at position 10,240: 6.33 ms, 66 registers, issue slots 30 % busy. The stalls sit on shared-memory loads of q. Each lane reloaded its 3 heads × 32 q values for every key: 24 `LDS.128` per key, plus ~60 shuffles per 8-key block.

### The fold

1. **Several query rows per CTA (tried, dropped).** Rows of one selection group fold the same pages, so R rows can share each key and value load. It was bit-identical but not faster (6.14 ms at R = 2, 6.48 at R = 4). Each row still loads its own q and does its own shuffles, which was the bottleneck.
2. **Four key blocks per load of q (kept).** A warp owns four 8-key blocks of each page. Each lane now computes the dot products for all four with one load of q. It then runs the online softmax and the value sums block by block, in the original order. Exact shortcuts:
   - After the xor-1 and xor-2 sums, the four lanes of a key hold the same logit. So the last two steps of `simd_max` are max(x, x). The last two steps of `simd_sum` are exact doublings, which the `* 0.25f` takes back exactly.
   - A lane's four key words and a block's eight value scales are each one 16-byte load.
   - The KV4 unpack places the code in the low mantissa bits of 2^23 and subtracts 2^23 + 8, which equals `float(int(c) - 8)` without the quarter-rate I2F.

   One launch: 6.33 → 3.43 ms (1.85×, 127 registers). `INK_FOLD_KB=2` (93 registers) takes 3.64 ms, `INK_FOLD_KB=1` (66 registers) 5.80 ms. Decode's split fold uses the same code.

### K-quant dense projections (part of lever 4)

The attention projections of the prelude and coda layers are Q4_K, Q5_K and Q6_K. On CUDA `k_mv_qk_wmma` ran them at ~2 TFLOPS, against ~19 TOPS for the Q8_0 kernel on the same shape. Each warp loaded its own fp32 activations from global memory and converted them for every mma, and one dequantized A fragment fed only 2–4 mmas.

The new `k_mv_qk_wmma64` stages fp16 activations for 64 tokens in shared memory once per CTA, 64 K columns at a time. Each warp then reuses one dequantized A fragment for up to eight n8 tiles. Every output still gets one `m16n8k16` per K16 step, in K order, with the same operands (the same `dequant_pair` weights and the same `pair()` rounding), so the results are identical. It covers the same 16-token multiple as before; the remainder still goes to the vector kernel. 165 → 55 ms per chunk. `INK_QK_STAGED=0` uses the old kernel.

### Results

nsys, per 640-row chunk over positions 8K–16K of the 110K needle:

| | Chunk | Fold | K-quant dense |
|---|---|---|---|
| Before | 1,162 ms | 245 ms | 165 ms |
| Key-block fold only | 1,063 ms | 139 ms | 165 ms |
| Staged dense only | 1,052 ms | 228 ms | 55 ms |
| Both | **967 ms** | 138 ms | 55 ms |

End to end, main binary (round 4) and the round 5 build run alternately in one session:

| Prompt (IQ2_XXS, KV4 sparse) | Round 4 | Round 5 | Output |
|---|---|---|---|
| 488 tokens | 622 tok/s | 706 tok/s | identical |
| 3,772 tokens | 640 tok/s | 779 tok/s | identical |
| 31K needle | 560 tok/s | 681 tok/s | identical |
| 31K needle, KV spilling | 393 tok/s | 448 tok/s | identical |
| 110K needle (`serve`) | prefill 217.2 s, wall 224 s, decode 50.2 tok/s | prefill 184.8 s, wall 192 s, decode 51.4 tok/s | same digest (`5e0780abe66ca23c`, 326 tokens) |

The 322K item, on the rebuilt shared binary (`6893508`: round 5 plus the decode session's gate+up kernels), with the round 4 binary (`bench/results/bin/inkspren-7c212ab`) run right after it, capped at 512 tokens:

| 2026-12-04 | Round 4 (`7c212ab`), 512-token cap | Round 5 + decode kernels (`6893508`) |
|---|---|---|
| Prefill | 12.0 min (448 tok/s; 513 → 413) | **10.6 min** (505 tok/s; 606 → 458) |
| Decode | — | 47.3 tok/s over 32,768 tokens (pos 322K → 355K) |
| Output | 512 tokens, the same text as the right column's first 512 | 32,768 tokens, all thinking; it ends listing invented glossary entries |
| Result | — (capped) | **fail**, no answer, 22.2 min |

Both binaries kept the same KV pages in VRAM (1,379, then 1,244 during prefill) and wrote the same 512 tokens, so round 5 and the decode kernels don't change the output at 322K. Both differ from the round 4 run of 2026-12-03 from the 4th token ("We need answer translation" against "multiple-choice"). That run kept 1,214, then 1,075 pages in VRAM, so the fold merged at a different boundary (see the next paragraph). The 2026-12-03 pass and this failure are two sampled paths of the same model, so one run of this item doesn't measure quality.

Four runs of the item on `6893508`, all with temperature 0.7 and the 32,768-token cap (the two seed runs are queue item Q6):

| Run | Seed | Prefill width | Prefill | Output | Result |
|---|---|---|---|---|---|
| Fresh server, 09:00 | 42 | 512 | 10.6 min | 32,768 tokens; ends listing invented glossary entries | **fail** (cap) |
| Q2 suite, after 23 shorter items | 42 | 640 | 10.0 min | 3,458 tokens, decode 49.9 tok/s | **pass (D)**, 11.2 min |
| Q6, fresh server | 7 | 640 | 10.0 min | 7,856 tokens, decode 49.4 tok/s | **pass (D)**, 12.7 min |
| Q6, fresh server | 11 | 640 | 10.0 min | 1,475 tokens; repeats "koi, koi, …" while scanning the glossary | **fail** (`loop_abort`), 10.5 min |

- **2 of 4 pass.** IQ3_XXS passed its one run (RX 9070 XT). Both failures happen at the same step: the model tries to recall the glossary entries for a word ("kademor") from the 322K prompt, and the recall degenerates, into invented entries or into a repeated list. Whether exact attention over more pages would help is a lossy question for `bench/evals.py`. The fold reads 24 exact pages per (16-row group, KV head) and centroids for the rest.
- **Prefill width depends on free VRAM too.** At 322K, width 640 needs ~412 MiB of spare VRAM (`need(512)` 330 MiB, `need(1024)` 658 MiB). The 09:00 run had 389 MiB and fell back to 512, which costs 0.6 min (10.6 against 10.0 min). The other three runs had at least 23 MiB more. Saving ~25 MiB of prefill or KV reserve would make 640 reliable at 322K.
- Seed 42 gave different text in the 09:00 run and in Q2 because the width differed.

**Identity checks with the KV spilling must run back to back.** How many expert banks stay resident and how many KV pages fit in VRAM both depend on free VRAM at startup. The fold merges partial results at the boundary between cold and resident pages, so a different split rounds differently. One binary gave three different outputs on the 31K spilling test as free VRAM changed: 130.7, 149.5 and 9.3 MiB of KV4 in VRAM. In the last case one more expert bank was resident. The 110K needle today kept up to 1,178 KV pages in VRAM, against 760 on 2026-12-03, and the main binary's digest changed with it (`e92c63877c9b7c85` → `5e0780abe66ca23c`). Compare against the previous binary run in the same session, and check that the `cold expert banks` and `KV4 … MiB GPU` lines match.

## Round 6: prefill width at 60–105K (2026-12-04)

Commit `1a226e1` on branch `prefill-width` in the worktree `inkspren-longctx/`, on top of `6893508`. In `cuda-2080` since 2026-12-04; the main binary was rebuilt at 17:16, and `bench/parity.py --spill` on it matches the worktree build 9/9 (`land-pw-1204`). It changes only the plan, so the arithmetic is the same; outputs change only where the plan changes.

**The gap.** The Benchmarks session's Q2 analysis found that LongBench prompts of 69K, 91K and 102K prefilled at width 256 (395–451 tok/s), while prompts from 108K ran at width 768 (~620 tok/s). The 108K item prefilled faster than the 69K one.

**The cause.** Before a KV4 prompt prefills, `prepare_wht_prefill` decides between two plans:
- *Resident:* if `can_reserve_prefill` estimates that the whole prompt's KV pages fit in VRAM, `reserve_prefill` allocates them all, and the wide arena gets what is left.
- *Spilling:* otherwise only KV metadata, cold staging and a 128-page window are reserved. The wide arena gets the rest, and the oldest pages spill to RAM while the prompt prefills.

The estimate was wrong in two ways:
1. **It left out the cold-cache reserve.** The reservation keeps `headroom_reserve` free, and that reserve grows with the resident page count. From 1,366 pages it holds a 2,048-page cold-cache tier, 264 MiB. The estimate used the value at 0 pages (8 MiB). With ~858 MiB free, it allowed up to 6,445 pages, while the reservation stopped at ~4,290. Prompts of ~68.6K–103K tokens therefore started a resident reservation that failed partway: 4,233 of 4,336 pages at 69K, 4,290 of 5,720 at 91K. The planner then fell through to the spilling plan with VRAM already full (`available=0MiB`) and ran B256.
2. **It didn't ask whether a wide arena still fits.** From ~61K to ~68.6K the resident reservation succeeds but leaves less than the 330 MiB a width-512 arena needs. On the 67.6K needle, 274 MiB was left, so it also ran B256.

**The fix** (`can_reserve_prefill` with `scratch`). The resident plan is taken only if the pages fit together with the cold-cache tier their count will reserve, and the narrowest wide arena (`MIN_WIDE`, 512) still fits beside them. The arena may use the cold-cache reserve, since it is freed before decode. Otherwise the prompt takes the spilling plan, as prompts from 108K already did. The resident plan now ends at ~60K tokens with ~858 MiB free.

Spilling doesn't change the attention math: the selector scores every far page, resident or not, and the fold reads the same 24 exact pages per (16-row group, KV head) plus centroids. Cold pages are fetched through the cold cache instead. What changes is where the fold merges cold and resident partial results, so outputs differ the way they already do when free VRAM differs.

Back to back, shared binary (`6893508`) against the round 6 build, fresh server each. LongBench items capped at 1,024 output tokens; the needle at temperature 0:

| Prompt | Plan before → after | Prefill before | Prefill after | Decode before → after | Output |
|---|---|---|---|---|---|
| 48.1K needle | resident, width 640 (unchanged) | 75.6 s | 75.8 s | 57.2 → 57.2 tok/s | same digest, HELIOTROPE-42 |
| 67.6K needle | resident w256 → spilling w768 | 166.8 s (405 tok/s) | **105.1 s** (643 tok/s) | 57.0 → 56.1 tok/s | HELIOTROPE-42 in both |
| 69.4K LongBench | failed resident w256 → spilling w768 | 174.6 s (397 tok/s) | **109.3 s** (635 tok/s) | 55.6 → 55.0 tok/s | — |
| 91.5K | failed resident w256 → spilling w768 | 225.1 s (406 tok/s) | **145.2 s** (630 tok/s) | 53.2 → 53.1 tok/s | — |
| 102.0K | failed resident w256 → spilling w768 | 250.9 s (406 tok/s) | **163.2 s** (625 tok/s) | 53.2 → 52.7 tok/s | — |
| 108.6K | spilling, width 768 (unchanged) | 175.8 s | 175.4 s | 51.1 → 51.0 tok/s | same digest |

Decode barely moves although most of the KV now sits in RAM. After prefill, the wide arena is freed and decode grows the cold cache into that space (`grow_cold_cache`), so the selected pages are read from VRAM.

`bench/parity.py` (KV8 and KV4 on three AIME prompts and a 16.5K item, plus the 48K KV-spilling prompt), back to back: 9/9 identical. The KV-spilling prompt (`INK_KV_RESERVE_MIB=0`) still runs at width 256 in both builds: with two more expert banks resident, not even the spilling plan has room for a 512 arena.

### Follow-up: CUDA 2 MiB slab packing at ~69.5K–72.4K (2026-12-13, `f5135f2`)

After lever 14/17 (`764f4b3`) slimmed the single-split wide arena requirement to `287 MiB` (`splits=1, width=512`) and increased free VRAM headroom to `~906 MiB`, the resident cutoff moved from `~60K` up to `~69.5K` tokens (`~4,360` KV4 pages), where `docs/engine/PAGE_SCORER.md` §5.3 found a narrow `B256` prefill cliff around `70K–72K`.

**Root cause.** `Pool::can_reserve_prefill` (`crates/inkspren-gpu/src/cache/pager/wht.rs`) subtracted logical `workspace + payload * 135,168` from `cuMemGetInfo` headroom. On CUDA, each resident `DevicePage` is a dedicated `132 KiB` (`135,168 B`) `cuMemAlloc`, and the CUDA driver sub-allocates buffers `< 2 MiB` from `2 MiB` physical slabs without spanning slab boundaries (`floor(2048 / 132) = 15` pages = `1,980 KiB` per `2 MiB` slab, leaving `68 KiB` unused per slab = `+3.43 %`). At `70,033` tokens (`4,384` pages), `293` slabs consume `586.0 MiB` instead of `565.1 MiB` logical (`+20.9 MiB`), plus `~2 MiB` of slab rounding across the separate table/summary/partial allocations. `can_reserve_prefill` therefore predicted `~307 MiB >= 287 MiB`, reserved all pages resident, left `284 MiB` (`70.0K`) and `268 MiB` (`72.0K`) `< 287 MiB`, and fell back to `B256`. By `73,978` tokens (`4,632` pages), even logical accounting fell below `287 MiB`, so `>= 74K` already took `kv4-spilling` wide prefill.

**Fix (`f5135f2` on `cuda-2080`).** Added `physical_prefill_bytes` in `wht.rs` (`pages.div_ceil(SLAB / page_bytes) * SLAB + 2 * SLAB` on CUDA when `page_bytes < 2 MiB`, checked against `device.physical_headroom(0)` to match `lib.rs`). Back-to-back sweep across prefixes of the same novel (`--kv4 sparse --temp 0 --seed 1 --drafter off --max-tokens 16`, `bench/results/tokens-cliff/cliff-ab/`):

| Slice | Tokens | Plan before (`cd7d368`) → after (`f5135f2`) | Prefill before | Prefill after | Decode before → after | Greedy 16-tok output |
|---|---:|---|---:|---:|---|---|
| `novel68k` | 68,107 | `kv4-resident` `w=512` (`avail=300MiB`) → unchanged | 1,024.1 tok/s | **1,028.5 tok/s** | 67.3 → 67.0 tok/s | identical |
| `novel69k` | 69,011 | `kv4-resident` `w=512` (`avail=292MiB`) → unchanged | 1,033.2 tok/s | **1,029.0 tok/s** | 64.8 → 64.5 tok/s | identical |
| `novel70k` | 70,033 | `kv4-resident` `B256` (`avail=284MiB`) → `kv4-spilling` `w=512` | 649.8 tok/s (107.8 s) | **1,019.4 tok/s** (68.7 s, **+56.9 %**) | 64.9 → 63.7 tok/s | differs (mode change) |
| `novel72k` | 72,010 | `kv4-resident` `B256` (`avail=268MiB`) → `kv4-spilling` `w=512` | 648.9 tok/s (111.0 s) | **1,017.1 tok/s** (70.8 s, **+56.7 %**) | 65.4 → 63.9 tok/s | identical |
| `novel74k` | 73,978 | `kv4-spilling` `w=512` → unchanged | 1,015.3 tok/s | **1,014.8 tok/s** | 63.1 → 63.0 tok/s | identical |
| `novel76k` | 75,991 | `kv4-spilling` `w=512` → unchanged | 1,014.5 tok/s | **1,013.5 tok/s** | 65.5 → 65.6 tok/s | identical |

## Round 7: MoE prefill kernels, v2 (2026-12-05, lever 3)

Branch `moe-prefill-2` in the worktree `inkspren-moeprefill/`, on top of `1a226e1`, uncommitted. Session: Claude-Opus-Inkling-MoE-Prefill. Speed only: every output must match the old kernels bit for bit.

**What limits them.** Round 3's ncu SASS profiles of the pair kernels show the top stall is *LG throttle*: too many global load instructions in flight. Each lane fetched its weights with one- and two-byte loads (codes, signs, scales) and its activation words with 4-byte loads, so the load queue was full long before the tensor cores were. Decoding octets twice and the int→float conversions (I2F runs at a quarter rate on Turing) came next.

**v2 kernels** (new header `cuda_moe_v2.h`; `routed_gu.hip` and `routed_down_q8.hip`):
1. **Weights staged through shared memory.** Each warp copies the 32 (gate_up) or 16 (down) weight rows it needs for one 256-column block into its own shared-memory slab with aligned 16-byte loads, one block ahead of the math. The decode then reads shared memory.
2. **Activations staged with 16-byte loads,** 4 q8 groups at a time, prefetched one stage ahead into registers.
3. **Every octet decoded once.** iq2_xs and iq2_s have one scale per 16 columns, so they keep the canonical K order; a quad of lanes swaps the decoded halves with two shuffles instead of decoding each octet twice. iq2_xxs and iq1_s keep round 3's K permutation.
4. **4-tile jobs in one pass.** A job of 4 N16 tiles decodes its weights once and runs all 4 tiles, instead of two passes of 2.
5. **Exact int→float without I2F.** Accumulators start at 1.5·2²³ (`0x4B400000`); reading the int32 sum as a float and subtracting 1.5·2²³ gives exactly `float(sum)` while |sum| < 2²², which the dot products here never reach.
6. **Down projection:** q2_0 uses the K permutation (one scale per 64 columns), and nvfp4 reads its nibbles with 4-byte loads.

The scale math, the order of the float accumulation over q8 groups and K16 steps, and the outputs are the same as v1. iq3_xxs and iq4_nl (IQ3 model only) keep the v1 bodies under the v2 names. Registers: 210–250 for the gate_up pair kernels, 127–168 for down; 21–30 KB of static shared memory; no spills. `INK_MOE_V2=0` loads the v1 kernels.

**Micro-benchmark** (`bench/micro/moe_prefill.sh`, harness `moe_prefill.cu`): loads the engine's kernel modules and runs every MoE slot's gate_up and down, v1 and v2, on random weights with the real routing of 48 slots × 598 tokens (the decode session's expert traces). It compares every output buffer bit for bit and times each kernel. Bench-only variants (no fused 4-tile jobs, no shuffles, I2F instead of the magic bias) show what each part is worth.

### Results (queue Q12 and Q13, 2026-12-05 19:02–19:47)

One frozen binary (`bench/results/moe-v2-bin/inkspren`), v1 (`INK_MOE_V2=0`) and v2 run back to back. Every pair wrote the same tokens.

**Kernels** (micro-benchmark, sums over the 48 MoE slots per chunk, best of 5; every v2 output matched v1 bit for bit):

| Chunk | gate_up v1 → v2 | down v1 → v2 | Both |
|---|---|---|---|
| 512 rows (wide prefill, pair path) | 160.8 → 89.3 ms | 125.3 → 50.1 ms | 286 → 139 ms (**2.05×**) |
| 598 rows (pair path) | 182.0 → 100.0 ms | 142.3 → 56.5 ms | 324 → 157 ms (2.07×) |
| 256 rows (non-pair path) | 111.8 → 56.5 ms | 81.2 → 31.0 ms | 193 → 88 ms (2.21×) |

Per format at 512 rows: iq2_xxs 0.52×, iq2_xs 0.60×, iq2_s 0.44×, iq1_s 0.68× of v1's time; down q2_0 0.42×, nvfp4 0.37×.

**End to end** (KV4 sparse, greedy):

| Prompt | v1 | v2 | Output |
|---|---|---|---|
| 31K needle (twice) | 681 / 680 tok/s | **837 / 837 tok/s** (1.23×) | identical |
| 31K needle, KV spilling | 432 tok/s | **554 tok/s** (1.28×) | identical |
| 110K needle | 178.9 s (611 tok/s) | **148.8 s** (735 tok/s) | identical |
| 322K LongBench item, 512-token cap | 10.65 min | **9.13 min** (−1.5 min) | same digest (`21588358d0bb0b1c`) |
| Parity 16.5K (KV4) / 48K spilling | 23.7 / 115.1 s | 19.1 / 90.9 s | identical |

- Decode is unchanged (56.6 tok/s at 31K in both); it doesn't use these kernels.
- `bench/parity.py --spill`: 9/9 identical v1 against v2, and 9/9 identical against the shared binary of the time (`1a226e1`), labels `moe-{base,v1,v2}-12051901`.
- The 322K gain (−1.5 min) is about twice the −0.8 min `PLAN.md` estimated.

**What each part is worth** (bench-only variants at 512 rows; all bit-identical too):
- Fusing 4-tile jobs into one pass saves 4 % of gate_up and 4 % of down, except iq1_s, which is 6 % *faster* unfused (14.3 vs 15.1 ms), likely from register pressure (210 registers fused).
- The exact int→float trick saves 8 % of gate_up. In down it saves nothing (nvfp4 is 2 % faster with I2F).
- The quad shuffles for iq2_xs/iq2_s don't pay: decoding each octet twice from shared memory is as fast for iq2_s and 5 % faster for iq2_xs (30.6 vs 32.1 ms).
- Picking the best variant per format (iq2_xs without shuffles, iq1_s unfused, nvfp4 with I2F) would save ~3 ms more per 512-row chunk, ~2 % of the MoE kernels and well under 1 % of a chunk.

Raw results: `bench/results/moe-v2-20261205-1901/` (`summary.txt`, `micro/`) and `bench/results/moe-v2-20261205-1926-322k/`; logs in `bench/results/gpu/`.

### Landing (2026-12-08, Claude-Opus-Inkling-Orchestrator, user: "Do that")

- **Commit:** `3b59a43` was cherry-picked onto `cuda-2080` (`8b8bd67`) as `4e9d3b0` without conflicts. The rebuilt branch passes the CPU tests (`inkspren-gpu --lib` 116 passed).
- **Gate:** run on a frozen copy of the build (`bench/results/bins/inkspren-moe-land-4e9d3b0`); results in `bench/results/moe-land-1208-1729/`:
  - **micro-benchmark:** with kernels built from `4e9d3b0`, every v2 output is bit-identical to v1. Per chunk: 598 rows 323 → 156 ms, 512 rows 287 → 140 ms, 256 rows 193 → 87 ms;
  - **parity:** `bench/micro/moe_prefill_ab.sh`, v1 against v2 and the shared binary against v2, both identical;
  - **prefill, same text in every pair, v1 → v2:**
    - 31K: 716 → 889 tok/s;
    - 31K with the KV spilled: 463 → 606 tok/s;
    - 110K needle: 665 → 812 tok/s (164 → 135 s);
    - **322K glossary item: 612.9 → 523.7 s (−89 s, −14.5 %), same digest.**
- **Landed:** `cuda-2080` fast-forwarded to `4e9d3b0`, and the shared binary rebuilt at 18:13 (the old one is kept as `bench/results/bins/inkspren-8b8bd67`).
  - Parity of the old against the rebuilt binary, back to back: **9/9 identical** (`land-moe-1208-old` against `land-moe-1208`). The 48K spill prompt prefilled in 83.4 s instead of 108.6.
  - `land-moe-1208` is the new parity reference. `INK_MOE_V2=0` still loads the v1 kernels.

## Round 8: Q8_0 dense projections (2026-12-05, lever 4)

Commit `87d4b92` in `cuda-2080` (from branch `q8-prefill-v3`, worktree `inkspren-q8/`), landed 2026-12-05; the shared binary was rebuilt at 19:35. Session: Claude-Opus-Inkling-Long-Context. Speed only: the output must match `k_mv_q8_wmma` bit for bit.

The attention projections (q, k, v, gate, rel and output) are Q8_0. Before this round they took ~103 ms of a prefill chunk at ~15–19 TOPS, against an INT8 tensor peak above 100 TOPS.

**Micro-benchmark** (`bench/micro/q8_prefill.cu`, built and run by hand; see its header). V0 is an exact copy of the engine's CUDA pre-quantized path (`project_prequant`). It matches a CPU reference bit for bit on a 64 × 64 corner, and every other variant must match V0 on the whole output. Shapes are the model's (K = 2304, or 3072 for the output projection) at widths 640, 768 and 256, plus a 688-token tail.

**What limits V0** (ncu, `--cache-control none`): L1 at 94 % of peak, the tensor pipe at 10 %, and warps stalled mostly on *LG throttle*, the global load queue. Each lane read its weight fragments as two-byte loads (34-byte Q8_0 blocks are only 2-byte aligned), so one warp load touched 8 rows. Each activation word came from a different token's record, so one load touched 16–32 records. A 32-byte sector carried 4.5 useful bytes on average.

**V3: coalesced staging.**
- **Weights:** each 4-block K step copies a row's 136-byte segment (8-byte aligned when K is a multiple of 256) as 17 `uint2` loads into shared memory.
- **Activations:** a token's 36-word record (4 pre-quantized groups) is copied as 9 `uint4` loads.
- **Pipelining:** the next step's copies are issued before the current step's math.
- **Fragments** come from shared memory, which is padded to 36 words per row so fragment reads hit no bank conflicts. An even block's quants start 2 bytes past a word boundary, so each of its fragments is realigned with one `byte_perm`.
- **Order unchanged:** the tiles (64 rows × 64 tokens), lane layout and accumulation order are V0's.
- **Conversion:** half of the int→float conversions use the exact magic-bias trick, which balances the conversion unit and the FP32 pipe.

| Shape (tokens) | V0 (engine) | V1: pipelined, same loads | **V3** | V4: V3 + `ldmatrix` |
|---|---|---|---|---|
| q+k+v+gate+rel, N 8576 (640) | 1.726 ms, 14.7 TOPS | 1.506 ms | **0.888 ms, 28.5 TOPS** (1.94×) | 0.925 ms |
| q or gate, N 3072 (640) | 0.569 ms | 0.556 ms | **0.311 ms** (1.83×) | 0.330 ms |
| output, K 3072 (640) | 0.700 ms | 0.690 ms | **0.289 ms** (2.42×) | 0.311 ms |
| k or v, N 1024 (640) | 0.194 ms | 0.198 ms | **0.105 ms** (1.85×) | 0.114 ms |
| q+k+v+gate+rel (768) | 2.049 ms | 1.799 ms | **1.046 ms** (1.96×) | 1.093 ms |
| q+k+v+gate+rel (B256) | 0.696 ms | 0.624 ms | **0.357 ms** (1.95×) | 0.376 ms |

All variants match bit for bit. Variants that didn't help:
- **Double-buffered staging:** 37 KB of shared memory allows 1 CTA per SM; it lost 13 %.
- **3 CTAs per SM** (register cap 168): 4 % slower.
- **Magic bias on all conversions:** no faster than on half of them.
- **V4** (`ldmatrix` for activations, scales in their own array): it needs ~250 registers, and the scattered copy cost more than the shared loads it saved.

V3 now runs 2 CTAs (8 warps) per SM, with the tensor pipe at ~20 % and the LSU at ~54 %. Its main stall is the MIO queue (shared-memory instruction issue), so there is room left: fewer shared loads per mma, or more warps.

**In the engine:** new kernel `k_mv_q8_wmma_staged` in `q8_wmma.hip` (CUDA only), launched from `mv_matrix_in` when every segment fits:
- pre-quantized activations in a 4-word aligned slot and stride;
- K a multiple of 256;
- whole 64-row tiles;
- an 8-byte aligned weight offset.

Otherwise `k_mv_q8_wmma` runs as before. `INK_Q8_STAGED=0` switches it off. CPU tests pass (107).

**Engine results** (`bench/parity.py --spill`, shared binary `1a226e1` and the round 8 build back to back, `base-1205c` against `q8s-1205`): **9/9 identical**. Prefill:

| Prompt | Width | Before | After | Change |
|---|---|---|---|---|
| 16.5K LongBench, KV8 | 768 | 30.03 s (549 tok/s) | 28.86 s (571 tok/s) | −3.9 % |
| 16.5K LongBench, KV4 sparse | 896 | 23.69 s | 22.59 s | −4.6 % |
| 48K, KV4 spilling to RAM | 256 | 115.22 s | 111.87 s | −2.9 % |
| AIME prompt (~2K) | — | 1.40–1.43 s | 1.34–1.37 s | −4 % |

Decode is unchanged (the kernel runs only in prefill). At width 768 this saves ~54 ms per chunk, against ~72 ms predicted from the micro-benchmark. At 322K (width 640, ~1.5 s per chunk) the same saving would be ~4 %, about −0.5 min. After landing, the rebuilt shared binary (`land-q8-1205`) matches both the worktree build (`q8s-1205`) and `1a226e1` (`base-1205c`) 9/9.

## Cold cache gives memory back for KV metadata (2026-12-05, lever 16)

Commit `811dc05` in `cuda-2080` (branch `cold-cache-shrink`, worktree `inkspren-longctx/`), landed 2026-12-05 with round 8. It is a fix for the decode crash at 1,048,704 positions (Q7's runaway MRCR item, `docs/engine/LONGCTX_BENCHMARKS.md`).

**The crash.** Each full slot's WHT summaries (3,328 B per page) are allocated in powers of two. Passing 8,192 pages doubles them, 8 slots × 27 → 54.5 MB. Old and new exist side by side during the copy, so the peak is ~245 MB. After a ~300K prefill, decode had grown the cold cache into the freed wide arena (`grow_cold_cache` keeps room only for metadata over the next 64K rows). The cache never shrank. At 2^20, only ~100 MB could still be freed.

**The fix.**
- **`ColdCache::shrink`** drops the newest cache segment: it forgets the pages cached there, truncates each head's frame list in recency order, and frees the segment. The cache only holds copies of host pages, so a dropped page is fetched again on its next use; the output doesn't change.
- **`--kv4 sparse`:** `reserve_pages` shrinks the cache once eviction finds no resident page left to spill.
- **Default KV8 → KV4 migration:** `import_until` never checked for room before growing the summaries. It now shrinks the cache while fewer than the new metadata + 64 MiB are physically free.
- **Normal runs:** they never reach either branch.

**Tests.**
- **CPU:** truncation keeps recency order and the index; 108 pass.
- **GPU (no model):** `shrunk_cache_refetches_pages_of_its_dropped_segment` fills a 64 + 64-frame cache, shrinks it, then fetches again. The 20 dropped pages miss (20 × NKV), the 30 kept ones hit, and every fetched page holds its own bytes. Passes.
- **`bench/parity.py --spill`:** 6/9 identical on the first run. The other 3 changed setup with free VRAM (prefill width, resident banks). Rerun back to back with the shared binary, all 3 are identical (`base-1205b` against `shrink-1205b`). No "cold cache shrunk" line appears in any parity log.
- **Not reproduced end to end:** a decode past 2^20 takes hours.

**Not done:** growing summaries in steps finer than powers of two, which would also help lever 17.

## Prefill width above 524K tokens (2026-12-05)

In Q8 (LongBench v2, 333K–594K), the 557K item prefilled at B256 (353 tok/s) while its neighbours got width 512 (~465 tok/s), costing ~6 min. A trace (`INKSPREN_TRACE_PREFILL=1`, fresh server, `--kv4 sparse`) shows both the 555K and the 557K item planning B256:

`kv=kv4-spilling reserve=500MiB available=242MiB spare=242MiB need(512)=330MiB widths=[]`

The two runs fell on either side of the line by chance. Above 524,288 tokens (4,096 pages) the WHT summaries' power-of-two allocation doubles to 8,192 pages: ~218 MB over the 8 full slots. That joins the 264 MiB cold-cache tier and the other metadata in the spilling reserve. What is left for the wide arena is ~240–330 MiB, against the 330 MiB that width 512 needs. Free VRAM changes by more than that margin from run to run, so each prompt above 524K gets 512 or B256 (−24 % throughput) by chance. The reserve stays the same up to 1,048,576 tokens.

Possible fixes, not done:
1. **Grow the summaries to the prompt's page count in finer steps,** instead of the next power of two. This frees up to ~100 MB just above 524K, and nothing near 1M.
2. **Plan a smaller cold-cache tier during prefill** when that is what lets width 512 fit. 1,536 pages saves 66 MiB, at the price of more host-to-device traffic for far pages.
3. **Slim the wide arena** (~0.64 MiB per token of width).

## `--kv4 full` on CUDA (2026-12-05)

For the Orchestrator's step 1, a test of quality without page selection: `--kv4 full` keeps KV4 pages and spilling but attends to every far page (no `Selection`). It had never run on CUDA. A smoke test on the shared binary `09912d4` (453841fe), 2026-12-05 20:54–21:14, `bench/parity.py` prompts plus one 147K LongBench item, max_tokens 256–512. Full scan works: no errors, and the text is sane at every length.

| Prompt | Prefill full / sparse | Decode full / sparse (tok/s) | Notes |
|---|---|---|---|
| AIME, 78–752 tokens | same | same | Digests identical: fewer than 24 far pages, nothing to select |
| LongBench 16K, resident | 25.5 / 22.6 s (+13 %) | 57.3 / 57.8 | |
| LongBench 48K, spilling (reserve 0) | 152 / 113 s (+35 %) | 55.8 / 62.0 | |
| LongBench 147,857 (`lbv2_6723a1cc`) | 701 / 261 s (×2.7) | 8.1 / 55.1 | Host-to-device traffic: prefill 114 / 15 GiB, decode 1.13 GiB per token |

- **Prefill** is compute-bound (0.2 GB/s from the host). Per prompt token it costs ~1.26 ms + 4.7·10⁻⁵ ms × position; that fit gives 704 s at 147K, against 701 s measured.
- **Decode** re-reads every cold page at each token, at ~9.6 GB/s (PCIe-bound). The LRU cold cache thrashes on a full scan and saves almost nothing.
- **Extrapolated:** 332K: ~50 min of prefill and ~3.5 tok/s. 365K: ~60 min and ~3.2 tok/s. Benchmarks runs the MRCR A/B (Q7's items 0213 and 0255) with these numbers.
- **Outcome (Benchmarks, 2026-12-05/06, `docs/engine/LONGCTX_BENCHMARKS.md` step 1c):** full scan doesn't fix MRCR at 332–365K. On item 0255 it quoted 4 of 8 poems verbatim against sparse's 1, but neither run found the target; on 0213 both quoted 5 of 8 and both skipped it. Decode measured 3.4–3.7 tok/s, as extrapolated. Selection costs some verbatim recall, but it isn't what breaks MRCR here (two items, weak evidence).
- **Not worth doing for now:** a scan-resistant victim policy for full-scan decode, which would cut its traffic by roughly the cache's share of the cold KV.

## Setup pins (2026-12-05)

For the Orchestrator's step 2 (the groundwork for multi-seed evals): three things the engine chooses from free VRAM each change the arithmetic, and so the tokens. Two runs of one prompt can therefore differ only because the desktop held a little more VRAM. The third one (the KV split) turned up while reading the code.
- **The wide-prefill width:** chosen per prompt from the spare VRAM.
- **The cold expert banks:** chosen at load time.
- **The KV4 split between VRAM and RAM:** decided by free VRAM as prefill and decode go. Page selection covers every far page wherever it lives, but the fold merges the device and cold partial results, so the split changes the rounding.

Commit `545817d` (branch `setup-pin`, worktree `inkspren-longctx/`), landed in `cuda-2080` 2026-12-05 with the user's go-ahead; shared binary rebuilt 21:35 (`51207dfc`, old one kept as `bench/results/bin/inkspren-09912d4`). With no pins set, `bench/parity.py --spill` on the rebuilt binary (`land-pin-1205`, 23:23) is 9/9 identical to `land-dec-1205`, at the same speed. Three env knobs, off by default; unset, the engine plans exactly as before:
- **`INK_PREFILL_WIDTH=<rows>`:** `256` (or `0`) is always narrow. A multiple of 128 from 512 to 4096 widens every eligible prompt (more than 384 new tokens) to that width, capped only by the prompt's length. A width that doesn't fit fails the request: `pinned setup not held: INK_PREFILL_WIDTH: the width-1024 arena at row 0 needs 658 MiB, 90 MiB is free; pin a narrower width, fewer INK_KV4_GPU_PAGES or more INK_COLD_BANKS`. It never falls back to a narrower width. A prompt that has no wide path at all (an open KV4 trial, or KV8 beyond the dense cache) logs one line and prefills narrow.
- **`INK_COLD_BANKS=<layers>|none`:** e.g. `18-23` or `19,20,21,22,23`. Startup fails if the resident banks plus staging don't fit, and the startup line says `cold expert banks [...] (pinned)`.
- **`INK_KV4_GPU_PAGES=<pages>`:** KV4 pages kept in VRAM, over all full slots (~132 KiB each). Older pages spill at the cap. When KV metadata needs VRAM, the cold cache gives back a segment before a pinned page spills. A run that cannot hold the count logs `[inkspren] pinned setup not held: INK_KV4_GPU_PAGES=N: …` once.

Code: `crates/inkspren-gpu/src/pin.rs` (parsing, messages), `experts/spill.rs` (`Placement::plan` takes the pinned set), `lib.rs` (`try_wide_prefill`), `cache/pager/wht.rs` (`Pool` cap and the shrink-first rule). CPU tests 113 pass, 3 of them new.

**GPU test** (2026-12-05 21:14–21:21, binary `9bdbeae5`, `bench/parity.py` prompts):

| Group | Env | Result |
|---|---|---|
| No pins | default | AIME ×3 and 16K identical to the shared binary (16K at width 896) |
| 16K, reserve 0 vs 512 | `INK_PREFILL_WIDTH=512 INK_COLD_BANKS=18-23` | `abb16925a91e1a05` both. Unpinned, reserve 0 loads banks [19–23] instead |
| 48K spilling, reserve 0 vs 512 | `INK_PREFILL_WIDTH=256 INK_COLD_BANKS=18-23 INK_KV4_GPU_PAGES=512` | `9aa22cbe886568cd` both; device pages held at 512 |
| 48K, reserve 0 | `INK_PREFILL_WIDTH=1024` | The request fails with the message above (90 MiB free, 658 needed) |

Benchmarks wired the knobs into `evals.py --env` and `parity.py` (the not-held line marks a run as SETUP). Suggested values for ~300K: `INK_PREFILL_WIDTH=512 INK_COLD_BANKS=18-23 INK_KV4_GPU_PAGES=512` (natural runs sit at 587–1,212 device pages there). Above 524K, width 512 may not fit (lever 17); use 256 there. Not yet run at 300K.

## New knobs

- `INK_PIN_COLD_KV=0`: spill KV to pageable RAM as before, not the pinned arena.
- `INKSPREN_TRACE_PREFILL=1`: print each wide-prefill decision: KV state, reserve, spare VRAM, and the widths chosen.
- `INK_PROFILE_FROM=<pos>[,<steps>][;...]`: wrap forward steps at those positions in `cuProfilerStart`/`Stop`, for `ncu --profile-from-start off`. Example: `INK_PROFILE_FROM="104000,2;111250,4"` profiles two deep prefill chunks and four decode steps of the 110K needle.
- `INK_WHT_TRACE=<path>` (round 2): write each decode visit's per-head cold-page selections to a binary file, for replaying cache policies offline.
- `INK_SPILL_PREFETCH=0` (round 4): copy cold expert banks on the compute stream as before. Only pinned banks prefetch, so `INK_PIN_COLD_EXPERTS=0` also turns prefetch off.
- `INK_FOLD_KB=1|2` (round 5): share each load of q over 1 or 2 key blocks in the KV4 fold instead of 4. Same output, slower.
- `INK_QK_STAGED=0` (round 5): use the old `k_mv_qk_wmma` for K-quant dense prefill. Same output.
- `INK_RESIDENT_NEEDS_WIDE=0` (round 6): plan KV4 prefill as before: take the resident reservation whenever the old estimate says the pages fit, even with no room for a wide arena.
- `INK_MOE_V2=0` (round 7): use the v1 MoE prefill matrix kernels (`k_wmma_q8_gu_*`, `k_routed_down_mmq_*`). Same output.
- `INK_SWA_FLASH=0`, `INK_SWA_WIDE=0` (lever 24, `docs/engine/SLIDING_WINDOW.md`): the old sliding-window prefill kernel, or the flash kernel with 128-row tiles. Both are on by default since 2026-12-08 (`b48fabd`); KV8 always uses the old kernel. Not the same output: long KV4 prompts give different tokens.
- `INK_PINNED_HEADROOM_MIB=<MiB>` (lever 27, `docs/engine/MEMORY_VRAM.md`): RAM kept free before the pinned KV arena grows (default 2048); the arena pauses and retries instead of stopping for good. `INK_SUMMARY_POW2=1`: WHT summaries in powers of two as before (default: 512-page steps above 1,024 pages). `INK_WIDE_SPLITS=1|8`: force the wide-prefill split count (default: 8, or 1 on pure KV4 when only that fits a wider width). Landed 2026-12-11 (`764f4b3`).
- `INK_FOLD_TC=0` (lever 9, `docs/engine/PREFILL_FOLD.md`): the old scalar far-page fold in KV4 prefill instead of the tensor-core one (`k_wht_fold_pages_kv4_tc`). The tensor-core fold is on by default since 2026-12-12 (`1e6e365`); decode always uses the scalar fold. Not the same output: KV4 prompts give different tokens (NLL within noise); KV8 is unaffected.
- `INK_MMVQ_DOWN=v1|r4|r6|r8|r12|r16`, `INK_IQ3_LF=0`, `INK_QK_LF=0`, `INK_MIX_Q8=0` (lever 8 items 4–6, `docs/engine/DECODE_ITEMS.md`): the old decode Q2_0 down kernel (default `r4`, 4 rows per block), the old IQ3_XXS and K-quant matvecs, and no quantize fusion in the single-block mix kernels. Landed 2026-12-12 (`a4236a7`); same output either way.
- `INK_QK_BLOCKS=0`, `INK_Q8_TILE16=0` (lever 4 leftover, `docs/engine/DENSE_PREFILL.md`): the old K-quant prefill kernel (`k_mv_qk_wmma64` instead of `k_mv_qk_staged`), and no 16-token tiles for small Q8_0 prefill launches. Landed 2026-12-12 (`2dcbfb7`); same output either way.
- `INK_KV4_V2=1|on|grid|center` (lever 22, `docs/engine/KV4_V2.md`): KV4 format v2, off by default. `grid` = a 16-level clipped grid for the 4-bit codes (encoder only); `center` = keys stored minus a fixed mean-key table (`kv4_mean_keys.bin`) with q·μ folded into the sink; `1` = both. Read once per process. Each page is more accurate, but KL and NLL move only within the noise floor. Landed off 2026-12-12 (`c7e13ce`); unset gives the same output as before.
- `INK_KV4_TOP=<n>` (lever 19, `docs/engine/PAGE_SELECT.md`): far pages read exactly per KV head and query group under `--kv4 sparse` and after the KV8 → KV4 migration, 1–128. **Default 48 since 2026-12-12 (`c297c34`)**, 24 before; `INK_KV4_TOP=24` gives the old tokens. 96 gains more (NLL −0.021 vs −0.013) for ~10 % speed at 322K.
- `INK_KV4_SHARE_SELECT=all|pass3` (lever 18, `docs/engine/PAGE_SELECT.md`): a later pass of looped layers 11 and 17 (slots 11/29/41, 17/35/47) reuses an earlier pass's page selection. Off by default. `all` raises KL 28 %; `pass3` leaves KL unchanged and saves 4 % of prefill at 322K, under 1 % at 16–64K. Landed 2026-12-12 (`c297c34`).
- `INK_Q8_STAGED=0` (round 8): use `k_mv_q8_wmma` for Q8_0 dense prefill instead of `k_mv_q8_wmma_staged`. Same output.
- `INK_PREFILL_WIDTH`, `INK_COLD_BANKS`, `INK_KV4_GPU_PAGES` (2026-12-05): pin the setup that free VRAM otherwise decides ("Setup pins").

## Tests

All run on the 2080.
- `inkspren-core`: 55 passed (round 1; round 2 doesn't touch it).
- `inkspren-gpu --lib`: 105 passed. That includes `ranked_victims_match_per_miss_scans` (both victim policies) and round 2's `recency_list_matches_ranked_lru`.
- GPU (`--ignored`, with `INK_TEST_IQ2_MODEL`/`INK_TEST_IQ3_MODEL` set): 12 pass. These include:
  - `cuda_hip_kv4_oracle`: round 2 runs it through the per-head cache and the gather kernel, and it checks that some pages are needed by only some heads, plus per-head traffic and hit accounting.
  - `split_selector_matches_fused`.
  - `staging_reuse_waits_for_queued_copies`: round 2 gathers both the pinned and the pageable tier through the gather kernel.
- 7 ignored tests fail as before: they need the Q4 model, `INK_TEST_IMSA`, ROCm-only IQ3 roles, or the W4 head.
- ROCm builds were not compiled here. Round 2 adds two rocmrc calls (`hipHostGetDevicePointer`, and a `stream_synced_slice` guard as the read fence). They're written against rocmrc 0.5.1's API but not built.
- **Round 3:**
  - `inkspren-gpu --lib`: 105 passed. The ignored GPU tests give 12 passes and the same 7 failures as before.
  - `matrix_and_sparse_prefill_agree_with_reversed_singletons` needs `INK_IQ3_EXPERTS=native`. With it set, the test fails with `ExpertKernelFailed` after the layer-0 witness, on the round 2 kernels as well, probably because IQ3 leaves cold banks on 8 GiB. Both kernel versions report the same witness (`relative_rms=1.24194683e-4`).
  - The HIP grouped kernels now also stage their codebook in LDS (up to 8 KB per block). This wasn't compiled for ROCm.
- **Round 4:**
  - `inkspren-gpu --lib`: 107 passed, with two new spill tests (the next-cold-layer table follows the execution order; the down stack is placed aligned at the stage end). `inkspren-core`: 55 passed.
  - Ignored GPU tests: 12 pass and the same 7 failures as before.
  - The copy stream uses `fork`, `new_event`, `record` and `wait`, which rocmrc 0.5.1 also has. ROCm wasn't compiled.
- **Round 5:**
  - `inkspren-gpu --lib`: 107 passed; `inkspren-core`: 55 passed.
  - `cuda_hip_kv4_oracle` now also reruns the cold and hot folds with `INK_FOLD_KB` 1 and 2 and requires the outputs to match the default fold bit for bit. While the multi-row kernels existed, it checked them the same way; they matched too.
  - New ignored GPU test `staged_qk_projection_matches_wmma`: random Q4_K, Q5_K and Q6_K weights and activations, 16 to 640 tokens. The staged kernel must write exactly the words `k_mv_qk_wmma` writes, bit for bit.
  - The staged dense kernel is CUDA only. The key-block fold is shared HIP source, so it changes the ROCm fold as well; ROCm wasn't built.

- **Round 6:** `inkspren-gpu --lib` 107 passed, `inkspren-core` 55 passed. The resident estimate needs real VRAM, so it is covered by the runs above, not by a unit test.
- **Round 7:** `inkspren-gpu --lib` 108 passed (new: `moe_v2_is_default`), `inkspren-core` 55 passed. Bit-identity of the kernels is checked by the micro-benchmark (queue Q12), not by a unit test. The v2 bodies are CUDA only; HIP builds load the v1 bodies under the v2 names. ROCm wasn't built.

## What's left at 322K

- ~~**Prefill width gap at ~65–105K**~~: round 6. The planner's resident estimate left out the cold-cache reserve and the wide arena; 60–105K prompts now prefill at width 768, 1.5–1.6× faster.
- **Width 640 at 322K needs ~412 MiB of spare VRAM.** A fresh server had 389 MiB on 2026-12-04 and ran at 512, which costs 0.6 min ([round 5](#round-5-the-far-page-fold-and-the-k-quant-dense-projections-2026-12-04)).
- **Glossary recall at 322K (lossy).** Both 322K translation items fail by degenerating while they recall glossary entries. `lbv2_66fcffd9…` passes 2 of 4 runs. `lbv2_66fcf8df…` failed in Q2, where the loop detector stopped it after 27,764 tokens of letter-by-letter comparisons ("kabasi" against "kasi"). IQ3_XXS passed both. Candidates are more exact pages per head than 24, or a larger centroid budget. Judge them with `bench/evals.py` on both items over several seeds.
- ~~**Whole pages over PCIe (decode).**~~ Done in round 2: 83 → 1.9 MB per token.
- ~~**MoE prefill GEMMs.**~~ Round 3: 1.4–1.6× prefill, 18.3 → 13.1 min at 322K. What remains in them:
  - iq2_xs and iq2_s have one scale per 16 columns, so each of their octets is still decoded twice.
  - 4-tile jobs decode the weights twice.
  - Weights are fetched with byte loads.
- ~~**Cold expert banks copy serially.**~~ Round 4: 137 → ~27 ms per chunk exposed, 13.1 → 12.0 min at 322K. What remains: the coda's cold banks copy back to back. Two ways to hide the rest:
  - Spread the cold banks between the prelude and the coda, so each copy overlaps resident layers. The loop layers stay resident either way.
  - Copy the next bank's first experts into the free space between the current bank's two stacks.
- **Dense projections** are now the largest kernel category in a prefill chunk (33 %). Round 5 cut the K-quant share 165 → 55 ms per chunk. The Q8_0 kernel (`k_mv_q8_wmma`, ~103 ms per chunk, ~19 TOPS on the largest shape) is next: 64 × 64 tiles, two barriers per 32-column K step, and activations re-quantized in every block.
- **The far-page fold** after round 5: ~138 ms per chunk at 8–16K, and its centroid part still grows with context. The centroid logits could be computed apart from the serial softmax, but each page still needs its own update, so the gain is smaller.
- **The prefill cache policy.** Prefill now moves 5× less data, but its per-head hit rate still falls to ~65 % at 300K. An LRU-vs-scan-resistant comparison needs a prefill trace (the trace knob records decode only).
- **The host sync per visit.** Each of the 8 full-attention visits reads the selector masks back and waits while the host updates the cache. That costs 2.3 ms per decode token at 322K (below). Replaying the trace through CLOCK (second chance), a policy one GPU thread per head can run, gives 89.1 % hits, the same as LRU. So the cache bookkeeping could move onto the GPU without losing hit rate.
- ~~**No CUDA graphs with the KV4 pager**~~ costs nothing measurable. Short-context KV4 decode runs at 61.0 tok/s vs 61.3 for KV8 (400 tokens, greedy). The "52 vs 62" I wrote earlier compared a 31K context with a 200-token one. On this card the whole-decode graph is also off for KV8, because IQ2 expert layers stream from RAM.

### Where the time goes at 322K (ncu, round 2 build)

Kernel time (`gpu__time_duration`) of one 256-row prefill chunk at 300K and four decode tokens at 322,440. ncu takes some VRAM, so the profiled run prefilled at width 256, not 512.

| | Total | MoE | Attention | Dense | Other |
|---|---|---|---|---|---|
| Prefill chunk @300K (256 rows) | 1,202 ms | 720 ms (60 %) | 334 ms (28 %): fold 184, sliding window 76, select 65 | 135 ms (11 %) | 13 ms |
| Decode token @322K | 19.4 ms (wall 21.7 ms) | 6.4 ms (33 %) | 4.9 ms (25 %): sliding window 1.7, fold 1.5, select 0.65, gather 0.58 | 5.9 ms (30 %) | 2.3 ms |

- Prefill is 85 % of the item's wall time, and MoE is 60 % of prefill. The MoE prefill GEMMs reach ~2 % of INT8 peak (`docs/research/GEMINI_REPORT_TRIAGE.md`), so they are the largest lever for long-context wall time too.
- The far-page fold and selector grow linearly with context in both prefill and decode.
- **No CUDA graphs with the KV4 pager.** Decode with `--kv4 sparse` never uses the whole-decode CUDA graph (`can_capture_whole` requires no pager), so it launches ~1,000 kernels per token one by one. That costs short-context KV4 decode as well (52 vs 62 tok/s).
- **The prefill fold** (`k_wht_fold_pages_kv4`) is now the largest attention kernel: ~350 ms per 640-token chunk, about 16 %. It uses no tensor cores.
