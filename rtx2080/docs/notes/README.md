# Lab notes

The write-ups from our working copy, one per lever (numbered as in our plan), as we wrote them while working: what changed, how it was measured, and what it gained or why it was dropped. Dates are absolute (December 2026). Paths such as `bench/results/…`, `bench/…` scripts and `docs/engine/…` refer to that working copy and aren't part of this repository; the `token_digest` values match only on the same card and setup.

Start with [`../PERFORMANCE.md`](../PERFORMANCE.md) for the overview.

| Note | What |
|---|---|
| [`INKSPREN_STATE_REPORT.md`](INKSPREN_STATE_REPORT.md) | The full technical state, techniques, bottlenecks and open ideas as of 2026-12-03 (predates round 3). |
| [`LONGCTX_IQ2.md`](LONGCTX_IQ2.md) | Long context with KV in system RAM: rounds 1–8, profiles, setup pins, `--kv4 full`, knobs (levers 1–4, 13, 16, 17). |
| [`LONGCTX_BENCHMARKS.md`](LONGCTX_BENCHMARKS.md) | Benchmarks for 500K–1M tokens (MRCR v2, LongBench v2) and the Q7/Q8 results. |
| [`DECODE_SHORTCTX.md`](DECODE_SHORTCTX.md) | Short-context decode: MoE gate+up kernels and the cold-expert copy path (lever 8, items 1–3). |
| [`DECODE_ITEMS.md`](DECODE_ITEMS.md) | Exact decode kernel speed-ups, lever 8 items 4–8. |
| [`DENSE_PREFILL.md`](DENSE_PREFILL.md) | Dense prefill projections (lever 4's leftover), rounds 1 and 2. |
| [`PREFILL_FOLD.md`](PREFILL_FOLD.md) | Tensor-core far-page fold in KV4-sparse prefill (lever 9). |
| [`SLIDING_WINDOW.md`](SLIDING_WINDOW.md) | Flash-style sliding-window attention kernel (lever 24). |
| [`PAGECACHE.md`](PAGECACHE.md) | GPU-side CLOCK decode page cache for spilled KV (lever 6). |
| [`MEMORY_VRAM.md`](MEMORY_VRAM.md) | KV RAM guard, width 640 at 322K, prefill width above 524K; 979K runs (levers 27, 14, 17). |
| [`RECENT_WINDOW.md`](RECENT_WINDOW.md) | An exact recent window under `--kv4 sparse` (lever 21b, not landed). |
| [`KV4_V2.md`](KV4_V2.md) | KV4 format v2: mean-centred keys and a 16-level grid (lever 22, landed off). |
| [`PAGE_SELECT.md`](PAGE_SELECT.md) | KV4 sparse page selection: shared selection and a bigger page budget (levers 18 and 19). |
| [`PAGE_SCORER.md`](PAGE_SCORER.md) | A better KV4 far-page scorer, k-means sketches (lever 28). |
| [`PRECISION_GRAFT.md`](PRECISION_GRAFT.md) | Q8_0 precision graft G2 into the IQ2_XXS GGUF, and the NLL mode of `check` (lever 23). |
| [`LEVER21_23_EVALS.md`](LEVER21_23_EVALS.md) | NLL evals of levers 21a/21b and AIME 2025 of the G2 graft. |
| [`PREFILL_SNAPSHOTS.md`](PREFILL_SNAPSHOTS.md) | Scope of saved prefills for decode-side tests (lever 26, step 1). |
| [`KV_DISK.md`](KV_DISK.md) | KV4 checkpoints to disk, a store that survives serve restarts, save on stop (lever 26). |
| [`RUNAWAY.md`](RUNAWAY.md) | Runaway detection v2–v4 and answer forcing, in the eval client and in serve (lever 25). |
| [`TOKENS.md`](TOKENS.md) | Literal special-token strings in prompts (`serve-literal-specials`). |
| [`EXPERT_ANNEX.md`](EXPERT_ANNEX.md) | A larger expert cache in VRAM that is free while writing, since 2026-12-26 also in long chats. |
| [`REPLY_CHECKPOINT.md`](REPLY_CHECKPOINT.md) | Keep the state after a reply, so the next turn doesn't read it again (lever 31, `--reply-checkpoint`). |
| [`BETTER_CODE.md`](BETTER_CODE.md) | `TCQ9`, a trellis code for the loop's 2-bit `down` tables. The kernels are here; the model file isn't published. |

**Commit names.** The notes name commits of our working copy. Up to `9661f25` they are the same here; the later ones have other names:

| In the notes | Here | What |
|---|---|---|
| `eba6800`, `4e8e12b` | `91df0bd`, `5ac55b7` | fixes in the disk store and the expert cache |
| `15de8f9` | `2964e07` | `--reply-checkpoint` |
| `9345084` | `00efa3e` | whole key and value rows in attention |
| `8641134` | `1d23531` | larger expert cache while writing |
| `a48c4e8` | `52c1556` | gives its VRAM back to other programs |
| `620e12e` | `4c304b2` | ping after 30 s of silence |
| `9b8c9f6` | `bf3dd3e` | follow-up turns read in one piece |
| `a6ef1a7` | `e344320` | `TCQ9` kernels |
| `0528e02` | `71374fa` | larger expert cache in long chats |
