# Lever 9: tensor-core far-page fold in KV4-sparse prefill (2026-12-11)

Claude-Opus-Inkling-PrefillFold. Engine worktree `inkspren-foldtc/` (branch `fold-tc` on `cuda-2080` @ `764f4b3`, uncommitted). NLL build `inkspren-foldnll/` (branch `fold-tc-nll`: the same diff plus `bench/graft/nll_mode.patch`, merged by hand where `764f4b3` moved `lib.rs`).

Status: **done, not landed** (2026-12-12 01:30). Landing needs the user's go-ahead.

**Summary.** The fold was 22–33 % of a prefill chunk (gate: 10 % / 8 %). The tensor-core version is ~10× faster per launch and brings it to 3–4 %. Prefill: **+24 % at 15.6K** (1,202 → 1,487 tok/s), **+19 % at 66K**, **+35 % at 320K** (398 → 294 s). Not bit-identical (FP16 probabilities and another summation order), so judged by NLL: **−0.00094 ± 0.00098 nats** pooled over 65,536 tokens at 8K–300K, inside the noise floor, with no growth with context. Deterministic run to run. Decode unchanged. `INK_FOLD_TC=0` gives the old tokens bit for bit.

## 1. What the fold does and what it cost before

In every full-attention visit under `--kv4 sparse`, `k_wht_fold_pages_kv4` computes attention over all KV pages of the 8 full slots:
- exact pages: the near pages (newer than `pos - 1023`) and the 24 far pages the selector picked per 16-row query group and KV head;
- centroids: one pseudo-key (4-bit mean key and value, weight `log(count)`) for every other far page (`accumulate_centroid`).

The scalar kernel runs one CTA per (query row, KV head): 3 query heads, 4 warps over each page's keys, FP32 dot products, online softmax, FP32 value sums. Prefill calls it in 128-row launches: width / 128 per full slot and page range, so 80 per 1,280-row chunk.

Both parts live in one kernel, so nsys can't time them apart. The split below comes from the fold's time per launch at three context positions: the exact part is flat from ~4K on, the centroid part grows with the number of far pages.

## 2. Profile gate (step 1, 2026-12-11 23:45–24:00)

Shared binary (`cuda-2080` @ `764f4b3`), `--kv4 sparse`, default (unpinned) width, nothing else on the GPU, game closed. nsys over 3 prefill chunks per size (`bench/micro/fold_nsys.sh`, prompts cut from `bench/results/graft/docs/novel.txt`; captures and reports in `bench/results/fold-nsys/base_*`). With the chat template the three prompts are 15,601, 65,983 and 319,802 tokens; the sizes below name the files.

| Size (window) | Width | Chunk | Fold per chunk | Fold share | Per 128-row launch |
|---|---|---|---|---|---|
| ~13K (rows 10,240–14,079) | 1,280 | 1,116 ms | 280 ms | **25.1 %** | 3.51 ms |
| ~64K (60,416–61,951) | 512 | 641 ms | 143 ms | **22.3 %** | 4.45 ms |
| ~322K (300,160–302,847) | 896 | 1,339 ms | 441 ms | **33.0 %** | 7.92 ms (7.00 cold range + 0.91 resident range) |

**The gate passes by far** (threshold 10 % at 13K–64K, 8 % at 322K). The fold was the top kernel at every size.

Split into the exact part and the centroid part, from a straight line through the per-launch times against the number of far pages (~87, ~470, ~2,350): the exact part is ~3.3–3.6 ms per 128-row launch (~26 µs per row), centroids add ~1.9–2.5 µs per far page per launch.

| Size | Exact pages, per chunk | Centroids, per chunk |
|---|---|---|
| ~13K | ~264 ms (23.6 %) | ~17 ms (1.5 %) |
| ~64K | ~106 ms (16.5 %) | ~37 ms (5.8 %) |
| ~322K | ~185–200 ms (14–15 %) | ~240–260 ms (18–19 %) |

So at game sizes almost all of the fold is the exact-page part; at 322K the centroids are a bit more than half.

### The same windows with the tensor-core fold

Same captures with `inkspren-foldtc` (TC on, the default there). The widths are the same as above.

| Size | Fold per chunk | Per 128-row launch | Fold speed-up | Chunk | Chunk change |
|---|---|---|---|---|---|
| ~13K | 280 → **30.1 ms** | 3.51 → 0.376 ms | 9.3× | 1,116 → **859 ms** | −23 % |
| ~64K | 143 → **14.3 ms** | 4.45 → 0.446 ms | 10.0× | 641 → **527 ms** | −18 % |
| ~322K | 441 → **38.5 ms** | 7.92 → 0.70 ms (0.53 + 0.17) | 11.5× | 1,339 → **944 ms** | −30 % |

The fold drops to 3–4 % of a chunk. At 322K the page selector (`k_wht_select_score` 185 ms + `k_wht_gather_heads` 40 ms per chunk, 24 %) is now the top kernel.

## 3. The tensor-core kernel (`k_wht_fold_pages_kv4_tc`)

One CTA per (16-row selection group, KV head, query head), 128 threads; grid `(ceil(rows / 16), 8, 3)`, 192 CTAs per 128-row launch.
- **Why per group:** the 16 rows of a selection group read the same exact pages and the same centroids, so each key and value tile is unpacked once for 16 queries instead of once per row, and the products run on `mma.sync`.
- **Work items:** 64-key tiles. Each exact page gives two (its halves); unselected far pages are gathered 64 at a time into centroid tiles. The four warps take items round robin, each with its own online softmax (max, sum, 16 × 128 output in registers), and merge in a fixed order at the end. The merged rows then go through the scalar fold's `resolve_range`, so the partial merging across cold and resident page ranges, and the output transform, are unchanged.
- **QK:** FP16 `mma.sync` m16n8k8 (two per m16n8k16 step), FP32 accumulate. Q comes from `k_wht_query`, which already rounds it to FP16, and a KV4 code `c - 8` is an integer in [-8, 7], so Q and K enter the tensor cores exactly and every product is exact. The key nibbles go to FP16 with one mask, one OR and one subtract per pair (`1024 + c` is exact in FP16). Each lane loads one 16-byte quarter of a key row (the scalar fold's load); the k-dimension order inside the MMA is permuted to match, and Q's fragments use the same order (staged once per CTA in shared memory).
- **Scales and biases:** each key's FP16 scale multiplies its dot after the MMA; the sink is subtracted; centroids add `log(count)` as before.
- **Relative bias** (near pages, distance < 1024): the bias of row r and key k is `rel_r · relbias[pos_r - k]`. For 32 keys at a time the needed distances form a table `bias[r][r - k + 31]` whose column c is one distance for every row, so the table is one small product rel (16 × 16) × relbias rows (16 × 48), done on the tensor cores with each FP32 operand split into FP16 high and low parts (≈22 bits; hi·hi + hi·lo + lo·hi). The last-key bias is added at distance 0.
- **P·V:** the probabilities times each key's value scale go into FP16 (as in the sliding-window kernel, lever 24); value nibbles are paired across two keys with one `prmt` per byte. Each lane reads 8 bytes of each value row it needs. Column n of output tile d is dim 16n + d, so a lane ends up holding a contiguous 32-dim slice of two rows.
- **Masking:** causal (key position ≤ row position), keys past the last appended row (their scales are never read into a product: the logit and the value scale are both selected away), and the padding of a partial last group or centroid tile.
- **Resources:** 168 registers (3 CTAs per SM; ~50 bytes of spills outside the main loop), 19.3 KB shared memory.
- **Scope:** prefill only (rows > 1, KV4, not the verifier's per-row selection). Decode keeps the scalar fold, so decode is untouched. `INK_FOLD_TC=0` keeps the scalar fold for prefill too.

### Why it can't be bit-identical

The scalar fold's logit is a fixed chain of FP32 multiplies and adds (the build uses `--fmad=false`): 32 dims per lane in a set order, then a 4-lane butterfly; its value sums add one key at a time. A tensor-core product forms exact products but accumulates them in its own order and rounding, and the probabilities enter P·V as FP16. Reproducing every intermediate rounding of the scalar chain would serialize the dot again. The INT8 route in the brief doesn't help either: q is FP16, not an integer, so an INT8 product needs q quantized (lossy) or split into several INT8 limbs, and its integer-exact sum still differs from the scalar chain's rounded sum. So the change is judged as a lossy change, with the NLL tool, against a noise floor of ~0.003 nats pooled (`docs/engine/LEVER21_23_EVALS.md`).

## 4. Tests (step 3)

**Unit tests** (CPU, `inkspren-foldtc`): `inkspren-gpu` lib 120 passed, 0 failed, 24 ignored; `inkspren-core` 55 passed, 1 ignored.

**GPU oracle tests** (`--ignored`, 2026-12-11 23:45): 14 passed, 10 failed. All 10 failures need a model or file this machine doesn't have (`INK_TEST_IQ3_MODEL` ×6, `INK_TEST_MODEL` (Q4) ×3, `INK_TEST_IMSA` ×1); none involves the fold. (AGENTS.md lists 7 known failures; the 10 here all stop at a missing model variable (`NotPresent`).)

`cuda_hip_kv4_oracle` now runs the tensor fold next to the scalar fold and checks it against the test's f64 reference:

| Case | Max abs error vs reference | vs scalar fold |
|---|---|---|
| 3 rows across a page boundary, cold windows, sparse | 1.13e-7 | 1.14e-7 |
| per-head cold cache, passes 0 and 1 | 1.09e-7 | 1.10e-7 |
| 37 rows in 3 groups (ragged), one page range | 1.26e-7 (first 3 rows) | 1.45e-7 |
| the same, split into two page ranges | 1.09e-7 | 1.24e-7 |

The reference outputs peak at 3.2e-3, so the error is ~3.5e-5 relative: what FP16 probabilities give (a wrong dim or key mapping would be ~1e-3). The tolerance is 2e-6, the same as the scalar fold's own check.

**Parity** (`bench/parity.py run --spill`, back to back, 2026-12-12 00:00–00:12; labels `foldtc-*-1212`):
- shared binary vs `land-memvram-1211`: 9/9 identical (same driver state as the reference);
- `inkspren-foldtc` with `INK_FOLD_TC=0` vs the shared binary: **9/9 identical**;
- TC on, twice: **9/9 identical to each other** (deterministic);
- TC on vs the shared binary: the 4 KV8 prompts identical; **the 5 KV4 prompts differ** (first difference after 15–353 characters). That is expected: every KV4 prefill goes through the fold, including the near pages of short prompts, so even the AIME prompts (under 1K tokens) change. Decode (one row) keeps the scalar fold.
- Prefill in those runs: 16.5K KV4 prompt 13.96 → 11.26 s (−19 %, width 1,280); 48K spill prompt 78.2 → 69.1 s (−12 %, width 256, KV in RAM). Decode unchanged (58.3 → 58.5, 66.4 → 65.7 tok/s).

Since the tokens change, the change is judged by NLL.

### NLL (2026-12-12 00:30–01:30)

`bench/graft/nll_foldtc.sh`: the `inkspren-foldnll` build, arms `off` (`INK_FOLD_TC=0`) and `tc`, back to back per text; teacher-forced on `novel`, `legal`, `gov`, `code`, four 4,096-token windows each at 8K, 32K, 110K and 300K (65,536 scored tokens per arm); pinned setup of `docs/engine/LEVER21_23_EVALS.md` (width 512, cold banks 18–23, 512 GPU pages, reserve 512 MiB). Results in `bench/results/graft/nll-foldtc-20261212-003030-foldtc/`; report: `nll_report.py <dir> --a off --b tc`.

**Pooled: tc − off = −0.00094 ± 0.00098 nats** (tc better on 50.6 % of tokens). The noise floor (width 256 vs 512) is −0.00277 ± 0.00150.

| Context | Diff (± SE), 4 texts | Same argmax | Mean KL(off‖tc) | Floor `w256`: diff, KL |
|---|---|---|---|---|
| 8K | +0.00019 ± 0.00107 | 97.3 % | 0.0093 | +0.00101, 0.0099 |
| 32K | +0.00197 ± 0.00150 | 96.1 % | 0.0161 | +0.00244, 0.0144 |
| 110K | −0.00031 ± 0.00216 | 93.5 % | 0.0264 | −0.01087, 0.0363 |
| 300K | −0.00560 ± 0.00270 | 92.6 % | 0.0442 | −0.00364, 0.0560 |

By text: code +0.00129 ± 0.00160, gov −0.00025 ± 0.00203, legal −0.00190 ± 0.00175, novel −0.00289 ± 0.00237. Single windows range from −0.0123 (novel 300K) to +0.0063 (gov 32K, 2 SE); the floor's single windows reach −0.0118. KL is at or below the floor's at every context. Unlike the centroid switch-off (+0.0175 at 300K), nothing grows with context. **Verdict: no measurable quality change.**

The NLL runs also time a 304K prefill at width 512: 474–492 s → 379–396 s per text (−19 to −20 %).

## 5. Timings (step 3)

`bench/micro/fold_time.sh` (2026-12-12 00:13–00:31): `inkspren-foldtc` with `INK_FOLD_TC=0` and with TC on, back to back, `./inkspren.sh run --kv4 sparse --max-tokens 1`, width pinned to what the engine picks unpinned at that size. Prompts from `novel.txt` (token counts include the chat template). Logs in `bench/results/fold-time/`.

| Prompt | Width | Scalar fold | Tensor-core fold | Change |
|---|---|---|---|---|
| 15,601 tokens | 1,280 | 1,202 tok/s (13.0 s) | **1,487 tok/s (10.5 s)** | +24 % (−2.5 s) |
| 65,983 tokens | 512 | 840 tok/s (78.5 s) | **1,001 tok/s (65.9 s)** | +19 % (−12.6 s) |
| 319,802 tokens | 896 | 805 tok/s (397.5 s) | **1,088 tok/s (293.8 s)** | +35 % (−104 s) |

The 15.6K and 66K pairs ran twice; the repeats agree within 0.1 %. The 322K pair ran once (the gain is 26 % of the time, far above run-to-run noise).

Parity's prompts agree: 16.5K KV4 −19 %, 48K with KV in RAM (width 256) −12 %.

## 6. What's left

- **Landing** (user's go-ahead): commit `fold-tc` on `cuda-2080` and rebuild the shared binary. TC on would be the default; it changes KV4 tokens (KV8 untouched), so the parity reference has to be re-recorded after landing.
- **The selector is next at long context:** at 322K, `k_wht_select_score` + `k_wht_gather_heads` take 225 ms of a 944 ms chunk (24 %), now the largest item. At 13K–64K it is 1.5–4 %.
- **More from the fold itself is small now:** 30 ms of an 859 ms chunk at 15.6K. The kernel runs at about half of the rough tensor-core bound (~15 ms per 1,280 rows); an INT8 product or fewer register spills could take a few more ms per chunk, i.e. ~1–2 % of prefill.
- **1M not measured.** The fold's share grows with context (centroids), so the gain at 979K is likely at least the 322K one; a run is allowed but wasn't needed for the verdict.

## 7. Files

- `inkspren-foldtc/crates/inkspren-gpu/src/kernels/wht_attention.hip`: `fold_tc` namespace and `k_wht_fold_pages_kv4_tc` (CUDA only).
- `…/src/schedule/mod.rs`: `fold_tensor_cores()` (`INK_FOLD_TC`) and the launch in `fold_with`.
- `…/src/model/kernel.rs`, `…/src/device/mod.rs`: the kernel id and its binding (CUDA builds).
- `…/src/cache/pager/wht/tests.rs`: the KV4 oracle test runs the tensor fold too (3 rows across a page boundary with cold windows, the per-head cold cache, and 37 rows in 3 groups in one or two page ranges).
- `bench/micro/fold_nsys.sh`, `bench/micro/fold_nsys.py`: nsys capture of a few prefill chunks and the fold's share.
- `bench/graft/nll_foldtc.sh`: the NLL runs (arms `off` and `tc` of one binary).
- `bench/micro/fold_time.sh`: prefill timing, `INK_FOLD_TC=0` vs TC on, back to back at a pinned width.
- Prompts for the profile and timing runs: `bench/results/fold-nsys/novel_{13k,64k,322k}.txt` (cut from `bench/results/graft/docs/novel.txt`).

## 8. Landing (2026-12-12, Claude-Opus-Inkling-Orchestrator)

With the user's go-ahead ("Yes, land it"), the `fold-tc` diff was committed as `1e6e365` and fast-forwarded into `cuda-2080`. The shared binary was rebuilt at 01:56, with the tensor-core fold on by default. The old binary is kept as `bench/results/bins/inkspren-764f4b3`.

Parity (`bench/parity.py run --spill`, 01:59–02:05):

- **Default (`land-foldtc-1212`, the new reference):** 9/9 identical to this session's `foldtc-tc-1212` worktree run.
- **`INK_FOLD_TC=0` (`land-foldtc-1212-off`):** 9/9 identical to `foldtc-base-1212` (the shared binary at `764f4b3`).
- **Prefill, old fold against new on the same binary:**
  - 16.5K KV4: 13.94 → 11.17 s.
  - 48K with KV in RAM: 77.47 → 68.88 s.
- **Decode:** unchanged.
