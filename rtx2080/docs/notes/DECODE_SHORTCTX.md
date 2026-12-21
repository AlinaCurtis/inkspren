# Short-context decode: MoE gate+up kernels and the cold-expert copy path (2026-12-04)

Lever 8 in `PLAN.md`, first part: the batch-1 MoE gate+up decode kernels (`k_mmvq_gu_*` in `inkspren/crates/inkspren-gpu/src/kernels/routed_mmvq.hip`). Committed as `3f0a5fe` on branch `decode-iq2-perm` (worktree `inkspren-decode/`), and in `cuda-2080` as `6893508` on top of round 5 (`d0b5ac4`). The shared binary was rebuilt with it on 2026-12-04 at 08:43.

**Result:** gate+up drops from **4.46 to 3.23 ms per token (−28 %)**, and the output is bit-identical. Two changes do it:
1. Each warp issues the weight loads of all 4 of its rows before any math, instead of one row at a time.
2. The codebooks get smaller and cheaper to expand: 16-bit IQ2 grid entries expanded with `__byte_perm`, the IQ1_S words built by `__byte_perm`, and tables copied into shared memory with coalesced global loads instead of `__constant__` reads.

The codebook gather itself was *not* the main limiter. The kernel was waiting on DRAM.

**End to end** (`bench/synthetic.sh`, old and new build back to back on 2026-12-04):
- Decode goes from 62.4 to 68.4 tok/s at 160 tokens (+9.6 %) and from 61.3 to 67.4 at 400 tokens (+9.8 %).
- The 12K and 31K needles decode 7–8 % faster. Prefill is unchanged.
- Greedy output is identical: `bench/parity.py` matched 9 of 9 digests, including the KV-spill prompt.

## 1. The grid bytes

Every byte of the three IQ2 grids is 0x08, 0x19 or 0x2b, so an entry is eight levels in {0, 1, 2}. It fits in 16 bits: 2 bits per level, 4× smaller than the `uint64` entries.

| Grid | Entries | 0x08 | 0x19 | 0x2b | Table now → packed |
|---|---|---|---|---|---|
| IQ2_XXS | 256 | 1,127 | 556 | 365 | 2 KB → 512 B |
| IQ2_XS | 512 | 2,114 | 1,142 | 840 | 4 KB → 1 KB |
| IQ2_S | 1,024 | 3,865 | 2,744 | 1,583 | 8 KB → 2 KB |

The IQ2_XXS packed table is exactly llama.cpp's `kgrid_2bit_256`. The IQ1_S grid is already 2 bits per level (levels 0, 1, 2 for −1, 0, +1), 4 KB.

## 2. What limited the old kernel

ncu, `--cache-control none`, default clock control (base clocks), short prompt, decode steps at position 120 (`INK_PROFILE_FROM`). Per launch, averaged over 2 steps:

| Format | Launches per token | Time | DRAM | L1/TEX | Long scoreboard | Short scoreboard | Shared wavefronts per LDS |
|---|---|---|---|---|---|---|---|
| IQ2_XXS | 17 | 88 µs | 33 % | 82 % | 51 % of samples | 10 % | 5.8 (628K conflicts) |
| IQ2_XS | 16 | 93 µs | 35 % | 78 % | 46 % | 10 % | 6.0 |
| IQ2_S | 7 | 117 µs | 30 % | 71 % | 44 % | 10 % | 6.0 |
| IQ1_S | 8 | 82 µs | 28 % | 68 % | 37 % (ALU pipe 60 %) | 8 % | 3.4 |

Times are single-pass ncu runs. The detailed run with replay reads a few µs higher.

- **Global loads, not the codebook.** In IQ2_XXS, 44.5 % of all stall samples sit on the two `PRMT`s that first consume the block's metadata loads. The codebook `LDS.64` holds 1.5 %. Short scoreboard (shared memory) is only ~10 % in every format. The 700K bank conflicts are real (5.8 wavefronts per 64-bit lookup instead of 2), but they are mostly hidden behind the DRAM waits.
- **Why the waits are exposed.** Each warp owns 4 rows (2 passes of 2) and walks the 9 blocks of a row with `#pragma unroll 1`. Inside a block, the second row's loads are only issued after the first row's shuffles. That makes 36 dependent DRAM round trips per warp, with ~4 small loads in flight each. Unrolling doesn't help: ptxas won't move loads across the `__shfl_sync`/`BRA.DIV` and `part == 0` branch boundaries (checked in SASS).
- **The table prologue is expensive too.** Each block copies its codebook from `__constant__` memory with a different address on every lane (`LDC` serializes), 2 to 8 KB per block, 576 blocks per launch.
- **IQ1_S is ALU-heavy.** `iq1_s_word` builds each weight byte with shifts, a multiply and adds (ALU pipe 60 %).

## 3. Variants measured

All variants were built into one binary and chosen with an env var (prototype; the code is saved in the session scratchpad). Each was checked bit for bit against the old kernel (see section 5). Gate+up ms per token = per-launch time × launches per token, single-pass ncu, 4 decode steps at position 50.

Codebook (`CB`):
- 0: the old `uint64` table from `__constant__`.
- 1: 32-bit nibble table, one level per nibble.
- 2: 16-bit table, levels spread to nibbles in registers.
- 3 and 4: 16-bit table replicated across banks (8 KB / 16 KB per block), so lanes that share a bank read different copies.
- 5: the old `uint64` table, but copied from global memory.

Load scheduling (`PF`):
- 0: the old loop.
- 1 and 2: unroll the block loop by 3 or fully, with the scale loads hoisted.
- 3 and 4: loads first, 2 or 4 rows per block step.
- 5 and 6: as 4, plus an L1 or L2 prefetch of the next block.
- 7: as 3, plus an L1 prefetch.

For IQ1_S, `CB 2` means the global-memory table plus the `__byte_perm` expansion.

| Variant | IQ2_XXS | IQ2_XS | IQ2_S | IQ1_S | Gate+up per token | vs old |
|---|---|---|---|---|---|---|
| old (PF 0, CB 0) | 88.5 µs | 92.6 µs | 117.4 µs | 81.9 µs | 4.46 ms | — |
| PF 0, CB 5 (prologue only) | 85.9 | 86.7 | 99.3 | 75.5 | 4.15 ms | −7 % |
| PF 0, CB 1 | 80.1 | 80.9 | 88.2 | 81.9 | 3.93 ms | −12 % |
| PF 0, CB 2 | 79.9 | 81.7 | 87.9 | 81.8 | 3.94 ms | −12 % |
| PF 0, CB 3 (8 KB replicated) | 86.7 | 89.5 | 94.8 | 81.8 | 4.22 ms | −5 % |
| PF 0, CB 4 (16 KB replicated) | 116.4 | 116.9 | 123.1 | 82.0 | 5.37 ms | +20 % |
| PF 1, CB 0 | 86.1 | 87.7 | 108.1 | 77.2 | 4.24 ms | −5 % |
| PF 2, CB 0 | 86.2 | 89.9 | 104.3 | 85.1 | 4.31 ms | −3 % |
| PF 1, CB 2 | 75.9 | 77.6 | 84.8 | 77.3 | 3.74 ms | −16 % |
| PF 3, CB 0 | 84.7 | 88.4 | 109.7 | 76.5 | 4.24 ms | −5 % |
| PF 3, CB 2 | 69.6 | 71.2 | 81.5 | 66.0 | 3.42 ms | −23 % |
| PF 4, CB 0 | 80.8 | 82.9 | 103.3 | 71.7 | 4.00 ms | −10 % |
| PF 4, CB 5 | 80.5 | 78.6 | 92.0 | 67.0 | 3.81 ms | −15 % |
| PF 4, CB 1 | 67.4 | 66.6 | 79.3 | 71.7 | 3.34 ms | −25 % |
| **PF 4, CB 2** | **66.1** | **66.2** | **78.6** | **61.6** | **3.23 ms** | **−28 %** |
| PF 5, CB 2 (L1 prefetch) | 70.6 | 72.2 | 85.8 | 74.3 | 3.55 ms | −21 % |
| PF 6, CB 2 (L2 prefetch) | 70.5 | 72.1 | 85.8 | 74.3 | 3.55 ms | −21 % |
| PF 7, CB 2 | 74.9 | 76.1 | 87.5 | 80.4 | 3.75 ms | −16 % |

Repeat runs of the old kernel and of PF 4/CB 2 agreed within 0.3 %. The PF 4/CB 2 row includes the IQ1_S `__byte_perm` path; with the old IQ1_S word building (still 4 rows, loads first) IQ1_S was 71.9 µs and the total 3.31 ms.

What the table says:
- **The packed codebook and loads-first add up.** The smaller table and cheap expansion matter more once the loads are batched: with 4 rows per step, the `uint64` table from global memory (CB 5) gives 3.81 ms and the 16-bit table gives 3.23 ms.
- **About 60 % of the codebook-only gain is the prologue.** CB 5 alone (−7 %) is mostly IQ2_S, whose 8 KB `__constant__` copy cost ~18 µs per launch.
- **16-bit vs nibble tables:** the same speed. The 16-bit one is half the size, so it stays.
- **Replicated tables lose.** 16 KB per block halves occupancy, and the copy costs more than the conflicts it removes. 8 KB is still slower than the plain 512 B–2 KB table.
- **Prefetching with `prefetch.L1`/`.L2` (`CCTL.E.PF1`) is slower.** Unrolling without regrouping the loads gives little.
- **Registers:** the 4-row kernels use 59–64 registers, so 8 blocks of 128 threads still fit per SM.

## 4. The new kernel (branch `decode-iq2-perm`)

`routed_mmvq.hip`, CUDA only (the HIP path is unchanged):
- `gate_up<F>`: each warp still owns 4 rows. Per 256-column block, it issues the weight loads of all 4 rows (gate and up), then does the codebook expansion, `dp4a` and shuffles. The lane mapping, the integer sums and each row's float accumulation order are unchanged.
- `GuCodebook<F>`, for the IQ2 formats, holds the 16-bit grid in shared memory, filled with 16-byte global loads. Expansion: `__byte_perm` the two bytes into 16-bit lanes, then two shift/mask steps spread the levels to nibbles. The signs become bit 2 of each nibble (three multiply/mask steps). Two `__byte_perm`s against {+8, +25, +43, 0, −8, −25, −43, 0} give the two signed `dp4a` words.
- **IQ1_S:** the grid is copied from global memory. Each word is one `__byte_perm` against {−7, 1, 9} or {−9, −1, 7} (delta +1 or −1).
- **IQ3_XXS** (not in this model) uses the same loop with its old table.
- The previous kernels stay as `k_mmvq_gu_<format>_ref`:
  - the reference for the bit-exactness test;
  - an A/B switch, `INK_MMVQ_GU_REF=1`.
- Tables: `routed_codebooks_packed.h`, generated by `tools/gen_routed_codebooks_packed.py`, which checks every packed entry against the original grid.

## 5. Exactness

- **Kernel level:** a new GPU test, `gate_up_matches_reference` (`--ignored`), runs the new and the reference kernel on random weights for all 2,304 rows of 8 experts in all five formats. It compares the activations bit for bit; ~5M lookups per format cover every table entry. It passes. The prototype version of the test passed for all 92 variant kernels.
- **Greedy parity (`bench/parity.py run --spill`):** the shared binary (`7c212ab`, label `decode-base-1204`) and the new build (`decode-new-1204`) ran back to back, 08:07–08:16. `compare` reports **9/9 identical**:
  - 4 prompts at KV8 and the same 4 at KV4 sparse: three AIME prompts (512 tokens each) and the 16.5K LongBench item (256 tokens);
  - the 48K spill prompt (KV4, `INK_KV_RESERVE_MIB=0`): 2,944 of 3,016 KV pages were in pinned RAM, and both runs had the same expert banks resident.

  Decode speeds in the same runs: AIME 58–60 → 63–65 tok/s; 16.5K KV8 43.3 → 46.0, KV4 49.2 → 52.6; spill prompt 55.7 → 60.2.
- **Synthetic runs:** the generated text of all five `bench/synthetic.sh` cases is byte-identical between the two builds.
- **Side result for `GPU_QUEUE.md` Q5** (the current binary against the 2026-12-03 parity baseline, `b8b62e5`): the same run gives 7/8 against `base` and 4/5 against `base-spill`. Both differences come with a different VRAM-dependent setup, not from this change:
  - KV8 16.5K item: prefill chunk width 768 on 2026-12-03 and 896 today (`w=` in the serve logs). At KV4 the item ran at width 896 on both days, and it matches.
  - The spill prompt: different expert banks resident (cold banks `[19–23]` then, `[19, 20, 21, 23]` now) and a different GPU/RAM page split (958/2,050 then, 72/2,944 now). That is the caveat in `docs/engine/LONGCTX_IQ2.md`: identity checks under spilling only hold back to back.

## 6. End-to-end speed

`bench/synthetic.sh`, 2026-12-04, old build 08:02, new build 08:05, same GPU state. Decode tok/s as the engine reports it (boost clocks):

| Case | Old (`7c212ab`) | New (`decode-iq2-perm`) | Change |
|---|---|---|---|
| Short prompt, 160 tokens | 62.44 | 68.42 | +9.6 % |
| Short prompt, 400 tokens | 61.32 | 67.36 | +9.8 % |
| 12K needle, KV8 | 46.90 | 50.15 | +6.9 % |
| 12K needle, KV4 sparse | 52.31 | 56.19 | +7.4 % |
| 31K needle, KV4 sparse | 51.47 | 55.48 | +7.8 % |
| Prefill: 12K KV8, 12K KV4, 31K KV4 | 557, 601, 560 tok/s | 558, 600, 560 tok/s | unchanged |

- All three needles are recalled with both builds. Raw output: `bench/results/20261204-080250-decode-base-1204/` and `20261204-080503-decode-new-1204/`.
- At 160 tokens, a token now takes 14.6 instead of 16.0 ms: 1.4 ms saved, a little more than the 1.24 ms ncu measured at base clocks.
- At long context the gain is the same ~1.3 ms per token, a smaller share of a longer token.
- **After landing** (the orchestrator, shared binary at `6893508` with round 5, `bench/results/20261204-085152-land-1204-0843/`): 68.41, 67.39, 50.12, 57.11 and 56.56 tok/s in the order of the table. Parity against `7c212ab` was 9/9 identical, and it matches `decode-new-1204` 9/9.

## 7. Where short-prompt decode time goes (refreshed profile)

All kernels, `cuda-2080` @ `7c212ab` (the shared binary), ncu single pass at base clocks, `--cache-control none`, 2 decode steps at position 50. Total **15.29 ms per step**. The new gate+up kernels take 1.24 ms of that away (→ ~14.05 ms). The previous profile was from 2026-12-02.

| Kernel | ms per step | Launches | Share | Lever 8 item |
|---|---|---|---|---|
| `k_mv_q8_dp4a_preq` (+ `_1r`) | 2.95 + 0.42 | 85 + 72 | 22 % | Q8_0 bandwidth |
| `k_mmvq_gu_*` (4 formats) | 4.44 → **3.22** | 48 | 29 % → 23 % | gate_up codebooks (**this work**) |
| `k_mmvq_down_post_q2_0` | 1.09 | 33 | 7 % | Q2_0 down |
| `k_mv_q6k_dp4a_preq` | 0.76 | 30 | 5 % | |
| `k_mv_iq4_xs_dp4a_preq` (output head) | 0.75 | 1 | 5 % | |
| `k_whole_attn` | 0.67 | 42 | 4 % | |
| `k_mmvq_down_post_nvfp4` | 0.59 | 14 | 4 % | |
| `k_mix_b1_attn` | 0.44 | 48 | 3 % | small-kernel fusion |
| `k_quant_x_q8_b1` | 0.41 | 169 | 3 % | quantize fusion |
| `k_mix` | 0.36 | 49 | 2 % | small-kernel fusion |
| `k_mv_q5k_dp4a_preq` | 0.35 | 15 | 2 % | |
| `k_ctrl_norm_b1`, `k_mv_bf16_1r`, `k_topk` | 0.28, 0.22, 0.21 | 24, 48, 48 | 5 % together | small-kernel fusion |

1,922 launches per step (~40 per logical slot). The Q8_0 dense matvec is now the largest single item.

*Correction 2026-12-04 (`docs/research/GEMINI_DECODE_TRIAGE.md`):* the 1,922 launches cover both profiled steps, so a step has 961 (~20 per slot visit). The table's launch counts are per step. In-stream at boost clocks (nsys), Q8_0 runs at 281–368 GB/s, and the cold-expert copies (1.95 ms per token, which ncu doesn't see) outweigh any single kernel gap.

## 8. Recommendation

1. **Merge `decode-iq2-perm` into `cuda-2080` and rebuild the shared binary.** Done on 2026-12-04 (`6893508`, rebuilt at 08:43).
   - The change is speed-only and bit-identical (kernel test and greedy parity).
   - It touches only `routed_mmvq.hip` and `routed_mmvq.rs`, plus the generated `routed_codebooks_packed.h` and its generator. The long-context session's uncommitted round 5 changes other files, so both can go into one rebuild.
   - Keep the `_ref` kernels and `INK_MMVQ_GU_REF=1` until a game session and an eval have run on the new binary; then remove them.
2. **IQ1_S is already covered:** its words are built with `__byte_perm` in the same kernel (82 → 62 µs per launch).
3. **Next in lever 8,** by the profile in section 7:
   - Q8_0 dense matvec, `k_mv_q8_dp4a_preq`: 3.4 ms per token, now the largest item.
   - The rest of gate+up: after this change it's bound by issue and the LSU pipe (issue active 56–64 %, LSU 62–68 %, long scoreboard down to 11–15 %), so the next step is fewer, wider weight loads per lane.
   - Q2_0 down: 1.1 ms.
   - Quantize fusion, `k_quant_x_q8_b1`: 169 launches, 0.4 ms.
4. **The same codebook prologue is still in two other places,** both copying the table from `__constant__` with a different address on every lane:
   - the grouped decode kernels `k_mmvq_grouped_gu_*`;
   - the prefill `CodebookLds::load` in `routed_gu.hip` (lever 3, the long-context session's area).

   The packed 16-bit tables and coalesced global loads should carry over directly.

## Reproduce

```bash
# kernel timing (single pass), inside ./gpu.sh
INK_PROFILE_FROM="50,4" ncu --profile-from-start off --cache-control none --kernel-name regex:k_mmvq_gu_ \
  --metrics gpu__time_duration.sum -o gu inkspren-decode/target/release/inkspren run --greedy --max-tokens 60 --drafter off --prompt "..."
# same binary, old kernels:
INK_MMVQ_GU_REF=1 ...
# bit-exactness test
cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib gate_up_matches_reference -- --ignored
```

# Part 2: the cold-expert copy path (2026-12-04)

Lever 8, items 1–2 from `docs/research/GEMINI_DECODE_TRIAGE.md`. In decode, the expert banks of layers 18–23 (the coda) live in pinned RAM. A 127-slot LRU cache in VRAM holds recent experts, and each miss is copied in on the compute stream (~2 ms per token). Work is on engine branch `decode-expert-copy` (on `cuda-2080` @ `1a226e1`, uncommitted) in `inkspren-decode/`. Raw results: `bench/results/expcopy-20261204-1756/`.

**Summary:**
- **Experiment 1, built and bit-identical:** each cache slot's zero guard is now cleared once, not after every copy. Decode gets ~1.3 % faster (0.15 ms per token).
- **Experiment 2a:** LFU with aging beats LRU by 1.6–4.3 points of hit rate (~0.2–0.4 ms per token). The ideal policy (Belady) would halve the misses.
- **Experiment 2b:** routes predicted from the start of pass 3 are poor, but each cold layer predicts the next one well. A timeline model of prefetching on that basis gives ~0.5–0.65 ms per token, less than the triage's 1–1.5 ms.
- **Experiment 2c, built 2026-12-05, not yet measured on the GPU:** each cold layer now copies the next layer's likely experts early (§13). The A/B is queued as Q10.

## 9. Experiment 1: guard tails once per slot

**Change** (`experts/spill.rs`): kernels read a zero guard past each expert, so the old code issued `copy, memset, copy, memset` for every miss. Now each slot tracks how much of its tail is known to be zero (`guard_to_clear`), and a clear is only needed when a slot takes a smaller expert than it held. The copies queue back to back. A new unit test, `guard_clears_only_bytes_not_known_zero`, checks the bookkeeping byte by byte.

**nsys** (`bench/micro/decode_nsys.sh`, 399 tokens, two runs of each build alternating; ms per token):

| | Old (`1a226e1`) | New |
|---|---|---|
| Wall | 15.386, 15.338 | 15.264, 15.160 |
| Idle memset ↔ copy | 0.254, 0.255 | 0.052, 0.051 |
| Idle copy → copy | — | 0.037, 0.035 |
| Idle readback → copy (host turnaround) | 0.098, 0.064 | 0.153, 0.058 |
| Kernels, copies | 12.60, 1.94 | 12.58, 1.95 |

The memset gaps fall by 0.20 ms. The host turnaround after the routing readback is noisy (0.06–0.15 ms) and stays. Wall time drops 0.15 ms on average.

**`bench/synthetic.sh`** (back to back, decode tok/s):

| Case | Old | New | Change |
|---|---|---|---|
| 160 tokens | 68.14 | 69.05 | +1.3 % |
| 400 tokens | 67.35 | 68.11 | +1.1 % |
| 12K KV8 | 50.22 | 50.95 | +1.5 % |
| 12K KV4 | 57.09 | 57.98 | +1.6 % |
| 31K KV4 | 57.65 | 58.45 | +1.4 % |

Prefill is unchanged, and all three needles are recalled.

**Parity** (`bench/parity.py run --spill`, label `expcopy-new-1204`) against `land-pw-1204`, the reference for `1a226e1`: **9/9 identical**, including the spill prompt.

Left over: a few guard clears remain (memset ↔ copy 0.05 ms), when a slot moves to a smaller expert format. Copying zeros from a pinned buffer instead would save a few hundredths of a ms.

## 10. Experiment 2a: cache policies

**Trace knob:** `INK_EXPERT_TRACE=<path>` writes one record per cold-layer stage call: layer, expert mask, the engine's hits and misses. The format is in `experts/trace.rs`. It only reads, and output is unchanged.

**Replay:** `bench/micro/expert_trace.py policies` replays the trace. Its LRU matches the engine's hit/miss counts on every call. Results at 127 slots, first 20 tokens skipped:

| Policy | Short prompt, 500 tokens: hit rate, misses/token | AIME 2025 #1, 796 tokens |
|---|---|---|
| LRU (engine) | 80.1 %, 9.57 | 74.9 %, 12.07 |
| LFU with aging, half-life 2 tokens | 80.8 %, 9.23 | 76.0 %, 11.52 |
| LFU with aging, half-life 8 tokens | **81.7 %, 8.78** | 79.1 %, 10.03 |
| LFU with aging, half-life 16 tokens | 81.4 %, 8.92 | **79.2 %, 10.00** |
| 21 slots per layer, LRU inside | 80.2 %, 9.52 | 75.4 %, 11.79 |
| Quotas by distinct experts per layer | 80.5 %, 9.38 | 75.8 %, 11.62 |
| Belady (furthest next use; the bound) | 89.8 %, 4.88 | 87.9 %, 5.81 |

- LFU with an 8–16-token half-life saves 0.8–2.1 misses per token, ~0.17–0.43 ms at 0.21 ms per copy (2.59 MB at 12.4 GB/s).
- Quotas don't help.
- Belady's margin (another 4–7 misses per token) can only come from knowing future routes, which is what 2b measures.

## 11. Experiment 2b: predicting the coda's experts

**Trace knob:** `INK_EXPERT_TRACE_X=1` with `INK_CUDA_GRAPH=0` also records each visit's router input and selected experts. It turns off the per-layer decode graphs while tracing; the text matched the graph runs.

**Method:** `bench/micro/expert_trace.py predict` applies a cold layer's router to an earlier visit's input of the same token: `ffn_norm`, the router packed to Q8_0 as the engine does, sigmoid plus `exp_probs_b`, top-k. Applied to the layer's own input, it reproduces the engine's selection on 98.6 % of visits; the rest are near-ties from the engine's quantized input.

Two traces of 300 tokens each (short prompt and AIME). Share of the LRU misses predicted at top-8, with the copies a prefetch would waste (predicted, not used, not cached):

| Predicted from | Short prompt: misses predicted, wasted copies per token | AIME |
|---|---|---|
| L6 pass 3 (pass-3 entry) | 25 %, 29.7 | 29 %, 19.8 |
| L11 pass 3 | 30 %, 19.9 | 28 %, 18.5 |
| L16 pass 3 | 46 %, 18.5 | 45 %, 10.8 |
| L17 pass 3 | 46 %, 19.4 | 48 %, 11.4 |
| Each cold layer → the next cold layer | 71–77 %, ~0.6 per layer | 70–82 %, ~0.6 per layer |

- The wasted copies of the next-layer rows were measured on L22 → L23, the only source with a single target.
- At top-16, the next-layer prediction covers 94–98 % of the next layer's misses, but wastes ~5 copies per layer.
- Pass-3 sources stay at 35–68 % even at top-16, with 40–65 wasted copies per token.

**Timeline model** (`bench/micro/expert_trace.py simulate`): one FIFO copy engine, 0.26 ms of compute per cold layer (the nsys average per slot), 0.21 ms per copy. Prefetches are queued right after a layer's demand copies; the optional L16 pass 3 → L18 prediction is queued 0.5 ms before the coda.

| Variant | Short prompt: coda ms/token (saved), copies/token | AIME |
|---|---|---|
| No prefetch (LRU) | 3.62, 9.9 | 3.82, 10.8 |
| Next-layer top-4 | 3.22 (0.40), 10.0 | 3.35 (0.47), 11.1 |
| Next-layer top-6 | 3.09 (0.53), 10.5 | 3.25 (0.57), 12.1 |
| Next-layer top-8 | 3.15 (0.47), 12.0 | 3.49 (0.33), 14.5 |
| Next-layer top-12 | 4.45 (−0.83), 20.7 | 5.37 (−1.55), 25.6 |
| Next-layer top-6 + L16 pass 3 → L18 | **3.05 (0.57)**, 11.4 | **3.18 (0.65)**, 12.8 |

- The coda's layers are short (~0.26 ms of compute against ~0.34 ms of copies per layer), so there is little compute to hide copies behind.
- Wrong guesses compete with needed copies on the single copy engine. Past top-8 the prefetch loses.
- Not modeled: hits-first (running the hit experts' gate+up while misses copy), host turnaround, and the cache pollution that LFU would reduce.

## 12. Recommendation (cold-expert path)

1. **Land experiment 1:** bit-identical, +1.1–1.6 % decode.
2. **2c:** next-layer prefetch at top-6. Expected ~0.5–0.65 ms per token (~4 %). Prefetching from the pass-3 entry is not worth it. **Built 2026-12-05** without the L16 pass 3 → L18 part, and **measured 2026-12-05: bit-identical, 0.51–0.53 ms per token, +3.2–5.1 % decode** (§13).
3. **Worth combining:** LFU with aging (~0.2–0.4 ms alone; not additive with 2c) and hits-first.
4. **Expected total for the cold-expert path:** ~0.7–1 ms per token, not the 1.5–2.4 ms the triage hoped for.

## 13. Experiment 2c: next-layer prefetch (built 2026-12-05)

**What it does:** while each cold layer 18–22 runs in decode, the next cold layer's experts start copying.
- **Prediction:** two extra small kernels in that layer's visit (`schedule::route`) run the next cold layer's router on this layer's normed FFN input: the Q8_0 matvec, then top-k. The top-6 ids go to a spare `sel_log` entry (`PREDICTED_SEL`). They're read back together with the expert mask the visit already waits for, so there's no extra round trip.
- **Copies:** after this layer's own miss copies, a second stream copies the predicted experts that aren't cached. They go into the least recently used slots this layer doesn't use (`Spill::stage`, `ExpertPrefetch`).
- **Ordering:** the next cold layer's `stage` makes the main stream wait for those copies before it writes the stage or runs its kernels.

**Why the output can't change:**
- Only which experts sit in which cache slots changes. Each layer builds its address table from the cache, and every read of a prefetched slot comes after its copy.
- A prefetch never evicts a slot the running layer uses: those are pinned at the step's tick. Earlier layers have already finished, because the mask read synchronizes the stream.

**How it differs from the model in §11:**
- A predicted expert that's already cached is marked as used, so a prefetch can't evict it.
- There's no L16 pass 3 → L18 prediction. That visit replays a decode graph, and it added only 0.04–0.08 ms in the model.
- It uses its own copy stream, not the prefill one. Only decode uses it.

**Knob:** `INK_EXPERT_PREFETCH=<k>` (default 6; 0 turns it off). With `INKSPREN_TRACE_SPILL=1`, the spill line also prints `prefetched=N (M hit)`.

**Tests:**
- The CPU tests pass: 55 core, and 109 in the GPU crate, including a new one for how prefetch picks slots.
- `bench/micro/nsys_breakdown.py` now also reports the time copies overlap kernels.

### Measured 2026-12-05 (Q10)

GPU queue Q10, `bench/micro/expert_prefetch_ab.sh` on the binary frozen at `bench/results/expfetch-bin/` (sha256 `c5fd943a…`; branch `decode-expert-copy`, so experiment 1 is in both arms). One binary: prefetch off (`INK_EXPERT_PREFETCH=0`) against on. Details in `bench/results/expfetch-20261205-1827/`.

**Result: bit-identical, and decode is 3.2–5.1 % faster. k = 6 stays the default.**

**k sweep** (`INKSPREN_TRACE_SPILL=1`; synthetic prompt 500 tokens, AIME prompt 796 tokens). Every k gave the same text as k = 0 on both prompts.

| k | synthetic tok/s | cache hits | misses per token | H2D MiB per token | prefetches used | AIME tok/s | AIME cache hits |
|---|---|---|---|---|---|---|---|
| 0 | 67.37 | 78.1 % | 10.6 | 26.3 | n/a | 64.22 | 74.0 % |
| 4 | 69.12 | 83.7 % | 7.9 | 26.7 | 98 % | 66.01 | 80.9 % |
| **6** | **69.77** | 87.6 % | 6.0 | 28.0 | 93 % | **66.49** | 85.5 % |
| 8 | 69.35 | 90.8 % | 4.5 | 31.3 | 84 % | 65.58 | 89.1 % |

- **k = 6:** 0.51 ms per token saved on the synthetic prompt (14.84 → 14.33 ms) and 0.53 ms on AIME. §11's model predicted 0.5–0.65 ms.
- **k = 8:** hits more often, but copies 12 % more bytes and wastes 16 % of its prefetches on the one copy engine, so it's slower than k = 6.

**`bench/synthetic.sh`** (`expfetch-off-1205` against `expfetch-on-1205`, decode tok/s):

| Case | off | on | change |
|---|---|---|---|
| 160 tokens | 68.70 | 71.02 | +3.4 % |
| 400 tokens | 67.86 | 70.03 | +3.2 % |
| 12K KV8 | 50.57 | 53.16 | +5.1 % |
| 12K KV4 | 58.03 | 60.49 | +4.2 % |
| 31K KV4 | 57.24 | 60.01 | +4.8 % |

Prefill speed is unchanged (within 0.6 %), and all three recall checks pass.

**nsys:**
- **Off:** wall 15.16 and 15.18 ms per token, busy 14.54 ms, H2D 1.94 ms, and copies overlapping kernels 0.000 ms.
- **On:** both runs completed and were 3.1 % faster under tracing (65.7 → 67.8 tok/s). However, nsys 2023.4.4's importer rejects these captures ("wrong event order"), so there is no breakdown or overlap figure with prefetch on.

**Parity** (`bench/parity.py --spill`):
- **Off against on, back to back:** 9/9 identical; decode +2.0–2.4 tok/s per item.
- **Against `expcopy-new-1204` and `land-pw-1204`:** 6/9 identical. The other 3 are inconclusive: those are the three long prompts, and with that day's free VRAM the engine chose other prefill widths or cold banks for them.

**Verdict:** land 2c with experiment 1. **Landed 2026-12-05** as `3b864f6` in `cuda-2080` (§15). The two together cut ~0.7 ms per token at short context (2c 0.51–0.53 ms, experiment 1 ~0.2 ms). 2c's files don't overlap gate+up v2's (§14), so the branches stack.

# Part 3: gate+up v2 (2026-12-05)

Lever 8, item 3 (`docs/research/GEMINI_DECODE_TRIAGE.md`, experiment 3). Engine branch `decode-gu-v2` in worktree `inkspren-guv2/` (on `cuda-2080` @ `1a226e1`, uncommitted). Binaries frozen at `bench/results/guv2-bin/` with the diff (`gu-v2.diff`).

**Status:** measured 2026-12-05 (Q11): **bit-identical, gate+up 2.58 → 2.11 ms per token in-stream, decode +2.6–3.6 %**. After the A/B the branch keeps only the fastest variant, `r1`, as the default (§14, "Measured"). **Landed 2026-12-05** as `09912d4` in `cuda-2080` (§15).

## 14. One lane per 32-weight group

**Why:** after the 2026-12-04 kernel (§4), gate+up is bound by instruction issue and the load/store pipe, not by DRAM (§8). Today each 32-weight group is split over four lanes, so every row and block costs 2–3 shuffles to add the four parts, plus byte-sized and 16-bit loads per lane. In-stream it runs at ~211 GB/s (2.58 ms per token); dense Q8_0 reaches 281–368 GB/s.

**What v2 changes** (`gate_up_v2` in `routed_mmvq.hip`):
- **Lane = 8 × row + group.** A lane owns a whole 32-weight group: it expands all four octets and sums their integer dot products itself. The block loop has no shuffles.
- **Wider weight loads.** A group's bytes are read as aligned 32-bit words plus one 16-bit word, then funnel-shifted into place. The block scale is one broadcast 16-bit load. Nothing past the group is read.
- **Activation in shared memory.** Each block copies the 72 quantized activation groups (2.6 KB) into shared memory once. A lane reads its group as two 16-byte halves; groups with bit 2 set have their halves swapped, so the eight groups a quarter-warp reads hit different banks.
- **Variants measured** (`INK_MMVQ_GU=<name>`): `r1` and `r2` have 1 or 2 rows per lane (4 or 8 per warp); `r1p` and `r2p` also load the next block's weights before the current block's math. `v1` is the 2026-12-04 kernel and `ref` the one before it. Since the A/B, only `r1` (the default), `v1` and `ref` remain.
- **Registers:** 51–64 for the four formats this model uses, no spills, so 8 blocks of 128 threads still fit per SM. IQ3_XXS `r2` uses 71, but this model has no IQ3_XXS.

**Why it's bit-identical:**
- Integer sums are exact in any order, and the scale formulas are unchanged.
- Each lane's float accumulation is the one v1's part-0 lane does for the same group, in the same block order.
- The final reduction over a row's eight lanes (xor 4, 2, 1) builds the same tree as v1's `simd_sum` over lanes 0, 4, …, 28: offsets 16, 8 and 4 there; offsets 2 and 1 only add +0.0.
- The kernels are built with `--fmad=false`, so no multiply-add contraction can differ.
- `gate_up_matches_reference` now checks every variant against the reference kernel, bit for bit, on random weights for all rows of 8 experts in all five formats.

**Instruction count** (PTX, one block step = 2,048 weights per warp in both kernels):

| Format | v1 instructions | v1 loads + shuffles | v2 `r1` instructions | v2 loads + shuffles |
|---|---|---|---|---|
| IQ2_XXS | 440 | 59 | 307 | 19 |
| IQ2_XS | 489 | 59 | 329 | 21 |
| IQ2_S | 479 | 75 | 329 | 25 |
| IQ1_S | 356 | 51 | 248 | 19 |

About 30 % fewer instructions and a third of the memory and shuffle operations. A rough model puts v2's issue time (~77 SM cycles per warp step) under the DRAM time of its bytes (~98–121 cycles at 448 GB/s). If that holds, gate+up becomes DRAM- and latency-bound: at 300–370 GB/s that's ~1.5–1.8 ms instead of 2.58, saving ~0.8–1.0 ms per token (estimate; Q11 measures it).

### Measured 2026-12-05 (Q11)

GPU queue Q11, `bench/micro/gu_v2_ab.sh` on the binaries frozen at `bench/results/guv2-bin/` (sha256 `5ecd1b02…`, all four variants). Details in `bench/results/guv2-20261205-1845/`.

**Bit-identity:**
- `gate_up_matches_reference` passes: every variant matches the reference kernel bit for bit.
- All seven nsys runs give the same 500-token text. The script printed `TEXT DIFFERS` because nsys appends its report path, which changes every run, to the program's output. The script now compares only the generated text, and these runs were rechecked with that fix.
- Parity, v1 against `r1` back to back: 9/9 identical. v1's digests also match Q10's 9/9.
- Against `land-pw-1204`: 6/9 identical. The other 3 are the same inconclusive long prompts as in Q10 (that day's free VRAM chose other prefill widths or cold banks).

**Kernel time** (nsys, in-stream ms per token):

| Variant | IQ2_XXS | IQ2_XS | IQ2_S | IQ1_S | gate+up | wall |
|---|---|---|---|---|---|---|
| v1 | 0.901 | 0.843 | 0.448 | 0.384 | 2.576 | 15.336 |
| **r1** | **0.705** | **0.730** | **0.368** | **0.307** | **2.110** | **14.859** |
| r1p | 0.703 | 0.740 | 0.368 | 0.312 | 2.123 | 14.879 |
| r2 | 0.747 | 0.785 | 0.451 | 0.320 | 2.303 | 15.066 |
| r2p | 0.806 | 0.888 | 0.567 | 0.349 | 2.610 | 15.375 |

The repeats reproduce to 0.01 ms: v1 2.576 / 15.325, `r1` 2.111 / 14.856. So `r1` saves 0.47 ms per token (gate+up −18 %, wall −3.1 %), and runs at ~258 GB/s in-stream instead of ~211.

**`bench/synthetic.sh`** (`guv2-v1-12051845` against `guv2-r1-12051845`, decode tok/s):

| Case | v1 | r1 | change |
|---|---|---|---|
| 160 tokens | 68.28 | 70.59 | +3.4 % |
| 400 tokens | 67.00 | 69.44 | +3.6 % |
| 12K KV8 | 50.03 | 51.32 | +2.6 % |
| 12K KV4 | 57.13 | 58.82 | +3.0 % |
| 31K KV4 | 56.62 | 58.14 | +2.7 % |

Prefill speed is unchanged, and all three recall checks pass.

**Why it's half the estimate** (0.47 ms against 0.8–1.0):
- Loading the next block first (`r1p`) gains nothing.
- Two rows per lane (`r2`, half as many CTAs) loses, and `r2p` is slower than v1.
- So per-warp load latency, which a deeper pipeline would hide, isn't the limit. The DRAM model in this section was too optimistic: the kernel now runs at ~58 % of the 448 GB/s peak.
- A lead, not measured: each call is 576 CTAs of 4 warps, and the 2080 holds 368 at once (8 per SM). Each call therefore runs 1.57 waves, and the second wave leaves the SMs about half full. v1 has the same grid.

**After the A/B** (source only, worktree `inkspren-guv2/`):
- `r1` is the default.
- `r1p`, `r2` and `r2p` are gone: the `Pf` template parameter and three of the four instantiations.
- `INK_MMVQ_GU=v1|ref|r1` still picks a kernel for A/B runs.
- The `r1` kernel source is unchanged.
- **Checked:** the trimmed branch builds and passes the CPU tests (55 core, 107 in the GPU crate). Its PTX for all 32 kernels left in `routed_mmvq.hip`, `r1` among them, is identical to the measured build's once internal symbol names and block labels are set aside. So Q11's results hold for it. Diff: `bench/results/guv2-bin/gu-v2-r1.diff`.

**Verdict:** land `r1`; landed 2026-12-05 as `09912d4` (§15). It touches only `routed_mmvq.{rs,hip}`, and experiment 1 + 2c (§13) touch other files, so the two branches stack. Together they should save ~1.2 ms per token, ~+8 % short-context decode (~67 → ~72.5 tok/s on the 400-token case). That's an estimate; the two haven't been run together.

# Part 4: landed (2026-12-05)

## 15. In `cuda-2080` and the shared binary

With the user's go-ahead (2026-12-05), both branches were committed, rebased onto `87d4b92`, and fast-forwarded into `cuda-2080`:
- `3b864f6`: experiment 1 + 2c + `INK_EXPERT_TRACE`;
- `09912d4`: gate+up v2 `r1`.

The shared binary was rebuilt at 20:07. Both rebased cleanly (no shared files with `87d4b92` or `811dc05`), and the stacked tree passes the CPU tests (55 core, 110 GPU crate).

**Landing check** (`bench/micro/land_check.sh`, 20:07–20:19). The previous shared binary (`87d4b92`) and the new one ran back to back:
- `gate_up_matches_reference` passes on the new tree.
- Greedy parity `land-dec-1205-old` vs `land-dec-1205`: **9/9 identical**, same setups. The digests are the same as every run in §13 and §14.

**`bench/synthetic.sh`** (decode tok/s):

| Case | `87d4b92` | `09912d4` | change |
|---|---|---|---|
| 160 tokens | 67.85 | 73.59 | +8.5 % |
| 400 tokens | 67.15 | 72.41 | +7.8 % |
| 12K KV8 | 50.01 | 54.43 | +8.8 % |
| 12K KV4 | 57.16 | 62.03 | +8.5 % |
| 31K KV4 | 56.50 | 61.58 | +9.0 % |

- The gain matches the stacked estimate (~1.2 ms per token, ~+8 %), and it is a little larger with long prompts.
- Parity decode is +4.8–8.3 % per item.
- Prefill doesn't change.
- Binaries are kept in `bench/results/land-dec-1205/{old,new}/`, with the new tree's GPU test binary.

**Knobs:**
- `INK_EXPERT_PREFETCH=0` turns the prefetch off.
- `INK_MMVQ_GU=v1` selects the 2026-12-04 gate+up kernel.
- `INK_EXPERT_TRACE=<path>` writes a routing trace.

**What's next on lever 8** (`docs/research/GEMINI_DECODE_TRIAGE.md`, items 4–8; each ~0.2–0.45 ms):
- Q2_0 down;
- quantize fusion;
- IQ3_XXS `k_mv` and K-quant stragglers;
- the Q8_0 engine-vs-replica gap;
- small-kernel fusion.

One lead from §14 is still unmeasured: gate+up runs 1.57 waves per call.

