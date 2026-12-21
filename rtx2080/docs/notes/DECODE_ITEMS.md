# Decode items 4–8 (lever 8), 2026-12-12

Session `Claude-Opus-Inkling-Decode2`. Exact (bit-identical) speed-ups to decode, from lever 8's list in `PLAN.md` (items 4–8, first estimated in `docs/research/GEMINI_DECODE_TRIAGE.md`).

- **Code:** engine worktree `inkspren-decode2/`, branch `decode-items` on `cuda-2080` @ `1e6e365`. **Uncommitted**; landing needs the user's go-ahead.
- **Result:** items 4, 5, 6 and 7 built, each bit-identical. Item 8 is deferred (reasons in "Item 8"). **Decode is 5–7 % faster at every length, prefill unchanged:**
  - `bench/synthetic.sh`, back to back: 400 tokens 72.4 → 77.5 tok/s (+7.1 %), 12K KV4 62.2 → 65.6 (+5.4 %), 31K KV4 61.2 → 64.4 (+5.3 %);
  - 322K (LongBench glossary prompt, KV4 sparse, 2.6 GB of KV spilled to RAM): 55.7 → 58.7 tok/s (+5.4 %);
  - nsys wall per token: short 14.20 → 13.27 ms (−0.93), 12K `--kv4 sparse` 15.72 → 14.82 ms (−0.90).
- **Checks:** `bench/parity.py run --spill` **9/9 identical** to `land-foldtc-1212` (items 4, 6, 7: `decode2-467-1212`; all items: `decode2-final-1212`). Every synthetic, 12K, 31K and 322K text above is identical before and after. Three new GPU tests compare each new kernel bit for bit with the old one; unit tests and GPU oracle tests pass (failures only where a model or GPU isn't here, see "Tests").

## Summary

| Item | What it costs per token (short prompt, before) | What changed | Saved per token | Switch |
|---|---|---|---|---|
| 7: Q8_0 engine vs replica, planes | Q8_0 matvecs 3.23 ms; outproj 26.7 µs per launch vs 22.9 µs for the plain replica | segment table packed into 6 spare header words; epilogue operands read before the dot product | **~0.37 ms** (Q8_0 2.83 → 2.61, Q8_0 1-row 0.40 → 0.34, bf16 0.21 → 0.16, K-quants −0.04) | none (always on) |
| 4: Q2_0 down | Q2_0 down 0.93 ms, NVFP4 down 0.54 ms | down + post with 4 rows per block instead of 2 | **0.27 ms** (Q2_0 0.93 → 0.70, NVFP4 0.54 → 0.50) | `INK_MMVQ_DOWN` (default `r4`; `v1` = old kernel) |
| 6: IQ3_XXS `k_mv` | 0.17 ms (3 launches × 57 µs) | new IQ3_XXS kernel: all loads first, x read as float4 shared by both rows | **0.10 ms** (0.171 → 0.067) | `INK_IQ3_LF` (default on, `0` = old) |
| 6: K-quant stragglers | Q6_K 0.70, Q5_K 0.31, Q4_K 0.19 ms (after item 7) | loads of 2 blocks first, then the same math | **0.18 ms** (Q6_K 0.70 → 0.65, Q5_K 0.31 → 0.24, Q4_K 0.19 → 0.13) | `INK_QK_LF` (default `2`; `0` = old, `3` = 3 blocks) |
| 5: quantize fusion | 174 `k_quant_x_q8_b1` launches, 0.34 ms | the single-block mixes also write the next matvec's quantized input; 48 launches per token gone | **~0.07–0.09 ms** (borderline, see "Item 5") | `INK_MIX_Q8` (default on, `0` = off) |
| 8: small-kernel fusion | see "Item 8" | not done | — | — |

"Saved" is from nsys A/B runs of the same binary with the switch on and off (or the old shared binary), 400 decode steps each. Wall time per token includes host gaps.

## Step 1: the profile

**Method.** nsys in-stream at boost clocks (`--cuda-graph-trace=node`), 400 decode steps in a capture window (`INK_PROFILE_FROM`), on the shared binary (`cuda-2080` @ `1e6e365`). Two sizes:
- **short:** the synthetic prompt (`bench/synthetic.sh`), steps from position 120;
- **12K:** `bench/decode_12k.txt` (needle filler plus an essay question, ~12.2K tokens) with `--kv4 sparse`, steps from position 13,500.

Scripts: `bench/micro/decode_items_nsys.sh` (one profile), `bench/micro/decode_items.py` (per-token table by kernel and grid), `bench/micro/decode_items_ab.sh` (A/B arms; also checks the generated text matches the first arm). Results in `bench/results/decode-items/` (`base/`, `ab1/`–`ab7/`, `final/`).

**Baseline per token:**

| | short | 12K `--kv4 sparse` |
|---|---|---|
| Wall | 14.22 ms | 15.72 ms |
| Kernels | 12.14 ms (976 launches) | 13.11 ms (1,016 launches) |
| Gaps between kernels | 0.39 ms | 0.52 ms |

**The items' buckets (short prompt, ms per token):**

| Item | Kernels | ms |
|---|---|---|
| 7 | `k_mv_q8_dp4a_preq` 2.835 (85 launches), `_1r` 0.401 (77), `k_mv_bf16_1r` 0.208 (48) | 3.44 |
| 4 | `k_mmvq_down_post_q2_0` 0.930 (33 × 28.2 µs), `_nvfp4` 0.541 (14) | 1.47 |
| 6 | `k_mv` (IQ3_XXS) 0.171; `k_mv_q6k` 0.729, `_q5k` 0.320, `_q4k` 0.194 | 1.41 |
| 5 | `k_quant_x_q8_b1` 0.343 (174), `k_mmvq_quantize_situ` 0.102 (48), `k_mmvq_quantize_x` 0.093 (48) | 0.54 |
| 8 | `k_mix_b1_attn` 0.363, `k_mix` 0.299, `k_ctrl_norm_b1` 0.237, `k_topk` 0.198, `k_ffn_norm_router_dp4a` 0.173, `k_ctrl_apply` 0.117, `k_whole_attn_combine` 0.111 | 1.50 |

At 12K the same buckets are within ±0.03 ms; the extra time is `k_attn` (1.38 ms) and the KV4 fold (`k_wht_fold_pages_kv4`, 0.39 ms), which are not in these items. The largest single kernel outside the items is the output head (`k_mv_iq4_xs_dp4a_preq`, 0.64 ms, one launch near bandwidth).

Worked largest first: 7, 4, 6, 5. All items measured ≥ ~0.1 ms except item 8's fusions one by one.

## Item 7: the Q8_0 engine-vs-replica gap

A stand-alone harness (`bench/micro/q8_engine.cu`, which includes the engine's `matvec.hip`) ran the attention output projection (2304 × 3072) through the engine kernel and through a plain replica of its math:

| Variant (µs per launch) | Time |
|---|---|
| replica | 22.9 |
| engine, no epilogue | 25.8 |
| engine, with epilogue (conv + residual) | 28.4 |
| replica with the engine's 1 KB argument pack | 23.0 (not the cause) |
| engine without segment selection / without fallback / without both and the epilogue | 23.6 / 24.2 / 22.2 |

Two causes:
1. **Segment selection.** Each block read the start of up to 12 segments from the 1 KB parameter pack. Those reads touch ~12 constant-cache lines, cold at every launch, and Turing serves them one after another. **Fix:** the six `MvArgs` header words that no CUDA matvec read (`eps`, `post`, `ctr`, `bias_off`, `sel_off`, `wscale`) now hold the 12 segment starts as 16-bit values (`MvArgs::set_seg_starts`); one line instead of twelve. If a start doesn't fit in 16 bits the table is marked invalid and the old per-segment reads run.
2. **The epilogue.** The conv history, taps and residual were read only after the dot product, adding a dependent memory round trip at the end of each warp. **Fix:** lane 0 reads them right after the row check (`mv_epilogue_load`), and `mv_epilogue_store` does the same arithmetic as before.

With both, the engine kernel runs the outproj at 23.6 µs (epilogue on, 1 segment) and a 5-segment pack at 55.9 µs instead of 66.4. In-stream: outproj 26.7 → 23.1 µs per launch, QKV 57.0 → 54.9 µs. The same two fixes went into `k_mv_q8_dp4a_preq_1r` and `k_mv_bf16_1r` (bf16 4.33 → 3.37 µs), and the K-quant kernels get the segment table as well.

## Item 4: Q2_0 down

`k_mmvq_down_post_*` (down projection of the 8 routed experts, then the weighted sum, conv and residual) ran 2 output rows per block: 1,152 blocks, each repeating the route → expert address chain and the activation loads for 2 rows. The new `project_down_post_rows<F, R>` (in `routed_mmvq.hip`) gives each of its 288 threads one (slot, 32-value group), loads the route, address and activations once, and computes R rows; the reduction tree per row is the old one, so the sums are identical. Threads 0..R−1 read their post operands (history, taps, residual) before the loop.

| R (rows per block) | Q2_0 down µs per launch | NVFP4 down | short wall ms/token |
|---|---|---|---|
| 2 (old) | 28.2 | 38.6 | 13.76 |
| **4** | **21.3** | **35.5** | **13.51** |
| 6 | 22.6 | 37.4 | 13.56 |
| 8, 12, 16 | slower | slower | — |

Kernels `k_mmvq_down_post_{iq4_nl,nvfp4,q2_0}_r{4,6,8,12,16}`. `INK_MMVQ_DOWN=r4` (default), `r6`/`r8`/`r12`/`r16`, or `v1` for the old kernel. GPU test `down_post_matches_v1` (random weights in all three formats, stack and table addressing, a valid and an invalid route) compares arena, conv history and the failure flag with v1 bit for bit.

## Item 6: IQ3_XXS and K-quant stragglers

**IQ3_XXS.** Three IQ3_XXS projections per token ran through the generic `k_mv` (57 µs each). A loads-first version alone gave nothing (0.172 → 0.174 ms). ncu showed why: the x vector was read with strided scalar loads, 85 % excess sectors, L1-bound. The new `k_mv_iq3_xxs_lf` loads the codebook into shared memory and all weight words for both rows first, then reads x as two float4 shared by both rows, with each row's `fmaf` order unchanged: **0.171 → 0.067 ms** (57 → 22.4 µs per launch). Used when `k % 256 == 0`, `k ≤ 3072` and the row is 2-byte aligned; `INK_IQ3_LF=0` keeps `k_mv`.

**K-quants.** `k_mv_q{4,5,6}k_dp4a_preq_lf{2,3}` load the headers, quants and x of U = 2 or 3 blocks first, then do the same math in the same order. U = 2 is fastest in-stream (lf3 is close: 13.37 vs 13.35 ms/token):

| | old (after item 7) | lf2 | lf3 |
|---|---|---|---|
| Q6_K | 0.703 | **0.645** | 0.671 |
| Q5_K | 0.309 | **0.243** | 0.234 |
| Q4_K | 0.190 | **0.133** | 0.135 |
| short wall ms/token | 13.51 | **13.35** | 13.37 |

`INK_QK_LF=2` (default), `3`, or `0` for the old kernels. Registers: lf2 95–128, lf3 116–168.

GPU test `decode_matvec_variants_match` runs 14 kernels over multi-segment packs (epilogue on and off, residuals, conv) and compares them bit for bit: `k_mv` vs `k_mv_iq3_xxs_lf`, the K-quant kernels vs their lf2 and lf3 versions, and every kernel with the packed segment table vs the old per-segment reads.

## Item 5: quantize fusion

The dp4a matvecs read their input pre-quantized (Q8 groups of 32: 8 packed words, a scale and a sum), written by a separate `k_quant_x_q8_b1` launch before each matvec group: 174 launches per token, ~2 µs each. Where the producer is a single-block mix (`k_mix` for the FFN when the layer has no loop controller, `k_mix_b1_attn` for attention without messages), the mix now also writes that pre-quantized copy, with the same `quantize_x_subwarp` arithmetic on the float values it just stored; the next `mv_in` uses it and skips its own quantize launch. That removes 48 launches per token. The other producers (controller norms, multi-block kernels, the attention combine) were not worth a fused path each.

How it is wired:
- `MixJob.q8_out` (was `ntok`, which nothing read): bit q asks for output q; the rest is the arena offset of the first slot (a multiple of 64), output q at `+ q · 720` words. It sits in a parameter line the mix reads anyway.
- The scheduler (`Step::mix_prequant`) asks for it only in decode (one token, fast path, dp4a on). It hands `(float offset, slot)` pairs to `Step::prequant`; the next `mv_in` takes them, and any other launch clears them, so a stale copy is never used.
- `mv_in` uses a slot only for an input at that offset with `k = E`; its own slots start after the mix's.

**Two code-generation traps cost most of the time here:**
1. A first version made both mixes slower even with the switch off (k_mix 6.10 → 6.85 µs): the request sat in a 4-int field at bytes 176–191 of the job, a constant-cache line the kernel never read before, read at the very end.
2. The bigger one: the 8-lane shuffles use a computed lane mask (`ink_subwarp_xor<8>`). With one such shuffle in the kernel, ptxas routed **every** shuffle of the mix (its other reductions too) through a call to `__cuda_sm70_shflsync_bfly_p`: 134 calls, kernel code 28 → 49 KB. In the mixes all 32 lanes are active there, so a full-mask width-8 shuffle gives the same values (`sub8_xor<true>`); the quantize code is now one loop after the output loop (`store_preq_outputs`). The SASS (from `nvdisasm`) has no shuffle calls again.

**Result** (short prompt, `bench/results/decode-items/ab7/`): with `INK_MIX_Q8=0` the mixes run as before (k_mix 6.15 vs 6.10 µs). With it on, `k_quant_x_q8_b1` 0.348 → 0.257 ms, gaps 0.389 → 0.371 ms, the two mixes +0.028 ms. **Net: kernels −0.07 ms, wall 13.37 → 13.27 ms per token (−0.09 ms, −0.7 %)**, text identical. At 12K `--kv4 sparse` (`ab8/`): wall 14.90 → 14.83 ms (−0.075 ms), kernels −0.07 ms. This is at the ~0.1 ms bar; it is kept because it is exact, small, and has a switch. GPU test `mix_q8_out_matches_quant_x` checks both mixes' quantized outputs against `k_quant_x_q8_b1` word for word, and that asking for them changes nothing else.

## Item 8: small-kernel fusion (deferred)

Measured candidates, per token (short prompt):
- **Router + top-k:** `k_topk` 0.198 ms (53 × 3.7 µs). Top-k needs all 128 logits, which come from many blocks; a fused version needs a last-block-done counter (atomics, a reset that also works inside captured graphs). Expected gain ~0.05 ms (one launch and gap less per layer).
- **The MoE input quantize** `k_mmvq_quantize_x` 0.093 ms (48 × 1.9 µs): the same pattern as item 5, but in the MoE's own Q8_1 layout and after top-k. It could be written by the FFN mix (layers without a controller) or `k_ffn_norm_router_dp4a` (with one). Expected ~0.07–0.09 ms, like item 5. **The best next candidate.**
- `k_mmvq_quantize_situ` (0.102 ms, after gate/up): needs every gate/up output of the row, a grid-wide dependency; no cheap fusion.
- `k_ctrl_norm_b1` 0.237, `k_ctrl_apply` 0.117, `k_whole_attn_combine` 0.111, `k_ffn_norm_router_dp4a` 0.173: each already one launch per site; speeding them up means rewriting their internals (single-block, latency-bound), with no clear gain found.

Each fusion alone is under ~0.1 ms, and together they are ~0.15–0.2 ms at best, against the larger cost of keeping several fused paths exact. Not done; the MoE input quantize is the one to try first if decode needs more.

## Speed

All on 2026-12-12, GPU at the default 245 W, the shared binary (`1e6e365`, "before") and the worktree build with all items (`inkspren-decode2/target/release/inkspren`, sha256 `4de41e51…`, "after") run back to back. Texts identical in every pair.

**`bench/synthetic.sh`** (`bench/results/20261212-032458-decode-items-base/`, `…-032618-decode-items-new/`):

| Run | Before (tok/s) | After | Change | Prefill before → after |
|---|---|---|---|---|
| 160 tokens | 73.5 | 78.7 | +7.1 % | — |
| 400 tokens | 72.4 | 77.5 | +7.1 % | — |
| 12K KV8 | 54.5 | 57.4 | +5.3 % | 793 → 796 tok/s |
| 12K KV4 sparse | 62.2 | 65.6 | +5.4 % | 1,564 → 1,563 |
| 31K KV4 sparse | 61.2 | 64.4 | +5.3 % | 1,409 → 1,409 |

**322K** (`bench/results/decode-items/final/322k-*.err`; the 322,409-token LongBench glossary item, greedy, KV4 sparse, 256 tokens; 12.7 GiB RAM free at the start, no game running): prefill 1,076.7 → 1,076.2 tok/s (5.0 min), decode **55.7 → 58.7 tok/s (+5.4 %)**.

**nsys, ms per token** (400 steps; `bench/results/decode-items/`):

| | Before | After | Change |
|---|---|---|---|
| short, wall | 14.20 (`ab2`) | 13.27 (`ab7`) | −0.93 (−6.5 %) |
| short, kernels | 12.13 | 11.15 | −0.98 |
| 12K KV4 sparse, wall | 15.72 (`final`) | 14.82 (`final`, `ab8`) | −0.90 (−5.7 %) |
| 12K KV4 sparse, kernels | 13.11 | 12.16 | −0.95 |

The gain is the same ~0.9–1 ms per token at every length (it is all in matvec and MoE-down kernels whose cost doesn't grow with context), so it shrinks in percent as attention grows. Parity runs (`decode2-final-1212`) show the same: decode 69.8 → 73.5, 70.1 → 74.5, 65.7 → 69.7 tok/s on the spill item. Their prefill reads ~1.7 % slower than the 01:59 reference; the back-to-back prefill numbers above show no difference, so that is drift.

## Tests

- **Parity:** `bench/parity.py run --spill`, 9/9 identical to `land-foldtc-1212`, twice: items 4, 6, 7 (`decode2-467-1212`) and all items (`decode2-final-1212`).
- **Unit tests:** `cargo test --release -p inkspren-core --lib` 55 passed; `cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib` 120 passed (27 ignored GPU tests run below).
- **GPU oracle tests** (`-- --ignored`, `INK_TEST_IQ2_MODEL` set; `bench/results/decode-items/final/oracle.log`): 17 passed, including the three new ones (`down_post_matches_v1`, `decode_matvec_variants_match`, `mix_q8_out_matches_quant_x`) and the MMVQ oracles (`integer_oracle_on_device`, `gate_up_matches_reference`, `grouped_down_oracle_on_device`). 10 failed, all for setup reasons: 7 need `INK_TEST_IQ3_MODEL` or `INK_TEST_MODEL` (the IQ3_XXS and Q4 models are not in `models/`) or `INK_TEST_IMSA` (they stop with `NotPresent` or "set INK_TEST_…"), and 2 private-chat tests need a ROCm gfx1201 GPU. These are the known failures in `AGENTS.md`; the list is longer than its seven because no IQ3 model is set here.
- **Text checks in every A/B:** `decode_items_ab.sh` compares each arm's generated text with the first arm's; all matched.

## Switches (all exact; defaults are the fastest)

| Switch | Default | Other values |
|---|---|---|
| `INK_MMVQ_DOWN` | `r4` | `v1` (old 2-row kernel), `r6`, `r8`, `r12`, `r16` |
| `INK_IQ3_LF` | on | `0`: generic `k_mv` |
| `INK_QK_LF` | `2` | `0`: old K-quant kernels, `3` |
| `INK_MIX_Q8` | on | `0`: separate `k_quant_x_q8_b1` |
| item 7 (segment table, epilogue operands first) | always | — |

## Files

Engine (`inkspren-decode2/crates/inkspren-gpu/src/`):
- `kernels/matvec.hip`: segment table in `select_mv_seg`, `MvEpi` helpers, `k_mv_iq3_xxs_lf`, `k_mv_q{4,5,6}k_dp4a_preq_lf{2,3}`.
- `kernels/decode_common.h`: `MvArgs` layout, `quantize_x_subwarp` (moved here, `FullWarp` option), `store_preq_group`, `store_preq_outputs`.
- `kernels/routed_mmvq.hip`: `project_down_post_rows`, the `_r*` down kernels.
- `kernels/state.hip`, `kernels/mix_b1.hip`: the mixes' `q8_out`.
- `model/abi.rs` (`MvArgs::set_seg_starts`, `MixJob.q8_out`), `schedule/mod.rs` (switches, `mix_prequant`, `prequant` hand-off, IQ3 and K-quant selection), `experts/routed_mmvq.rs` (`INK_MMVQ_DOWN`), `model/kernel.rs`, `device/mod.rs` (kernel registration).
- Tests: `experts::routed_mmvq::tests::down_post_matches_v1`, `schedule::packed_dense::tests::{decode_matvec_variants_match, mix_q8_out_matches_quant_x}` (all `#[ignore]`, GPU).

Workspace: `bench/micro/decode_items*.{sh,py}`, `bench/micro/q8_engine.cu`, `bench/decode_12k.txt`.

## Landing (2026-12-12, Claude-Opus-Inkling-Orchestrator)

With the user's go-ahead ("Yes, land it"), the `decode-items` diff was committed as `a4236a7` and fast-forwarded into `cuda-2080`. The shared binary was rebuilt at 03:45, and the old one is kept as `bench/results/bins/inkspren-1e6e365`.

Parity (`bench/parity.py run --spill`, label `land-decode2-1212`, the new reference): 9/9 identical to `land-foldtc-1212`, and 9/9 identical to this session's `decode2-final-1212`.

Decode on the parity prompts, old binary → new:
- short prompts: 67.7–70.2 → 71.8–74.8 tok/s;
- 16.5K KV4: 58.6 → 61.4 tok/s;
- 48K with KV in RAM: 65.7 → 69.6 tok/s.
