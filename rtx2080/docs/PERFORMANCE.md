# Running a 26B Reasoning Model on an 8 GiB RTX 2080

![Where the model and its memory live, and the levers that made it fast](../img/inkling-2080-memory-levers.png)

## The challenge

Inkling 2 Mini is a ~26B-parameter looped **mixture-of-experts** model: a network split into 128 small experts where only 8 run per token. Its 24 physical layers loop the middle 12 layers 3 times per token to form 48 logical slots; 8 use full attention and 40 use a 1,024-token sliding window. With 2-bit **quantisation** (storing weights in roughly 2 bits instead of 16 to shrink memory at a small accuracy cost), the file is 8.49 GB.

The PC has one 8 GiB RTX 2080 from 2018 (Turing, 46 SMs, 448 GB/s), an 8-core i7-9700K, ~15 GiB of RAM, and PCIe 3.0 x16 (~12.6 GB/s measured). Once buffers and the **KV cache** (saved attention keys and values for earlier tokens, so the model does not re-read the prompt on every new token) are counted, the model exceeds 8 GiB, so part of it lives in system RAM.

Our engine is a CUDA port of inkspren, a fork of erisinky; upstream targets ROCm and Metal. Most of the engineering was done by AI coding agents (Claude Code and Antigravity), directed by this fork's author.

## Headline numbers: where we started and where we are

Speed has two phases: **prefill** processes the prompt in parallel before the first reply token appears, and **decode** generates the reply one token at a time. The first, naïve CUDA port decoded at about 25 tok/s; fixing the most obvious problems took it to 62 tok/s by 2026-12-03. The table compares that build with today's on the same synthetic benchmark (GPU at its default 245 W).

|Case|2026-12-03|2026-12-20|2026-12-26|
|---|---|---|---|
|Decode, short prompt (160 tokens), 8-bit KV cache|62.0 tok/s|77.8 tok/s|78.2 tok/s|
|12K prompt, 8-bit KV cache: prefill / decode|387 / 46.8 tok/s|842 / 57.2 tok/s|841 / 57.3 tok/s|
|12K prompt, 4-bit sparse KV cache: prefill / decode|397 / 50.4 tok/s|1,728 / 64.9 tok/s|1,726 / 77.3 tok/s|
|31K prompt, 4-bit sparse KV cache: prefill / decode|371 / 49.5 tok/s|1,538 / 64.2 tok/s|1,534 / 74.6 tok/s|

With the 4-bit sparse KV cache a short prompt now decodes at 87.6 tok/s (77.8 on 2026-12-21, both through the server). The gains of the last week need that cache; with the 8-bit one nothing changed.

Long-context prompts gained even more:

- **322K-token prompt (LongBench v2):** prefill fell from 27.9 min (2026-12-03) to 10.0 min (2026-12-04). By 2026-12-14 a 320K-token prompt prefilled in 285 s, under 5 minutes.
- **Decode at 322K tokens (KV in RAM):** rose from 23–25 tok/s (2026-12-03) to 58.7 tok/s (2026-12-12) and 61.6 tok/s (2026-12-26).
- **Longest prompt run:** 979K tokens: prefill took 31 minutes, and decode still ran at 50.3 tok/s (2026-12-10).

## What it can do: quality and real work

We measure agentic output in **verified completions per hour**: tasks checked by a test suite or automated grader, divided by total wall time (thinking, tool calls, restarts, and failures included).

|Workload|Result|Context|
|---|---|---|
|AIME 2026 / 2025 (8-bit KV)|27, 28, 29 / 30 and 27, 27 / 30|2026-12-16 to 18 (3-bit upstream: 29/30 both)|
|LongBench v2 (24 items, ≤322K, 4-bit sparse KV)|14, 15, 15 / 24|2026-12-16/17, 3 seeds (3-bit upstream: 15/24)|
|Pi coding panel (35 tasks, 2 attempts, low effort)|64/70 (91 %), 19.1/h, ~3.1 min/pass|2026-12-20, 3.35 h at 115 W|
|Terminal-Bench 2.1 (21 hard tasks, low effort)|13/21, 1.70/h (3.02/h capped at 30 min)|2026-12-20, 7.7 h at 115 W (ref: 11/21)|
|Pokémon Yellow Legacy agent|5.3 s median request (was 30.0 s)|2026-12-14 vs 2026-12-02|

AIME and LongBench v2 match upstream's larger 3-bit model within sampling noise (an earlier AIME 2025 run on 2026-12-04 scored 28/30). On Terminal-Bench 2.1, low effort passed 13 of 21 tasks: 11 passed in the original high-effort run (2026-12-17), and 13 once its five runs that the server had stopped early were redone with tool recovery. Low effort's median attempt took 5.5 min against 16.5 min at high effort, but four long attempts took 5.5 of the 7.7 hours. The Pokémon drop from 30.0 s to 5.3 s combines engine speed-ups with harness changes such as conversation caching, uncapped emulator waits, and smaller screenshots; an earlier 2026-12-09 game with model-written goals earned its first badge in 4h48m–5h12m in-game.

## How we got there: the optimisations

### Fitting a model bigger than the card

The last 6 layers' expert banks (1.87 GiB) live in pinned host RAM, while layers 0–17 and all dense weights stay in VRAM. A 127-slot VRAM expert cache cuts decode host-to-GPU traffic by ~69 % at short context. In prefill, a second CUDA stream overlaps uploading the next cold bank with current-layer compute, cutting 322K prefill from 13.1 to 12.0 min and lifting short prefill from 561 to 647 tok/s (2026-12-03). In decode, each cold layer predicts and prefetches the next layer's top 6 experts on a separate stream, saving 0.51–0.53 ms/token (+3.2–5.1 % decode, 2026-12-05).

Since 2026-12-25 the expert cache also grows into VRAM that is free while a reply is written: 248 more slots after a 12K prompt, 190 after 31K, given back before the next prompt is read. The hit rate rises from 87–89 % to 96.5 %, and decode gets about 15 % faster with identical text. Past ~65K tokens, where KV pages already spill to RAM, it uses the room the page cache would have grown into (up to ~258K tokens). In long chats that gave 5–11 % for turns with about 650 new tokens or more, and nothing measurable for shorter ones (2026-12-26).

### Long context on 8 GiB

The 40 sliding-window slots need a fixed 162 MiB of VRAM. The 8 full-attention slots store their cache as 4-bit pages (~8.3 KB per token), which spill to system RAM once VRAM is full. Tiny 2-bit sketches choose which far pages each attention head reads, and the unselected pages are folded into a compressed summary. Doubling the budget from 24 to 48 far pages brought the model's output distribution 41 % closer to that of an exact cache (by KL divergence), for 1–4 % of speed (2026-12-12). Copying only the attention heads that asked for a page, and evicting the least recently used ones, cut 322K decode PCIe traffic from 83 to 1.9 MB/token (about 4 MB with today's 48 pages), lifting decode from 35.3 to 46.0 tok/s (2026-12-03). Moving page-cache tracking onto the GPU removed a 1.05 ms/token host round trip (+3.1 % at 322K: 53.9 → 55.5 tok/s, 2026-12-06).

A better page scorer (k-means sketches, used by the coding server) gets 94 % of the quality gain of a 96-page budget while still reading 48 pages, for at most 1.1 % of decode speed (2026-12-13). Growing the page summaries in steps instead of doubling them, a RAM guard that retries instead of giving up, and smaller prefill workspaces when memory is tight let wider prefill chunks fit past 524K tokens: the 979K prompt prefilled 35 % faster (42 → 31 min), without running out of memory (2026-12-10).

### Kernels written for Turing

The RTX 2080 has INT8 tensor cores, integer dot products, and matrix-load instructions, but lacks asynchronous shared-memory copies, BF16, and FP8. Crucially, Turing serialises constant-memory reads when warp lanes hit different addresses. Moving quantisation codebooks into shared memory and registers yielded 1.5× faster decode (29.8 → 45.5 tok/s) and 1.3× faster single-chunk prefill (361 → 471 tok/s, 2026-12-03).

In prefill, staging quantised blocks in shared memory with INT8 tensor cores and matrix loads cut dense projection time 22 % and lifted 15.6K-token prefill to 1,627 tok/s (2026-12-14). Rewritten mixture-of-experts kernels ran 2.05–2.2× faster (322K prefill 10.65 → 9.13 min, 2026-12-08). A flash-attention-style sliding-window kernel kept queries, scores, and probabilities in registers—5.6× faster standalone, cutting 322K prefill from 617 to 567 s (2026-12-08). A tensor-core far-page fold ran 9.3–11.5× faster per launch, falling from 22–33 % to 3–4 % of a chunk and speeding up 15.6K prefill 24 % (1,202 → 1,487 tok/s) and 320K 35 % (398 → 294 s, 2026-12-12). In decode, issuing loads before math, giving one lane a 32-weight group, and tightening 8-bit and K-quant kernels—together with expert prefetch—moved short-prompt decode from 62.0 to 77.8 tok/s bit-identically. Reading keys and values as whole rows ahead of their use came next; together with the larger expert cache it took decode after a 12K prompt from 65.9 to 76.8 tok/s (through the server, 2026-12-21 against 2026-12-26).

### Serving agents, not just tokens

The server parks KV prefix checkpoints in RAM—reusing 89–93 % of prompt tokens in coding and ~70 % in Pokémon—and saves coding checkpoints to disk so a 286K-token chat restores after a restart in 2.8 s instead of 264 s (2026-12-13). With `--reply-checkpoint` it also keeps the state after the model's own reply, so the next turn doesn't read that reply again: later turns in coding sessions needed 0.60 s of prefill instead of 1.32 s, 3–4.5 % of the wall time (2026-12-24). Replies can differ slightly from a run without it, so it is off unless you ask for it; `agent-server.sh` turns it on. In the game, smaller screenshots and encoding them on CPU threads while the GPU prefills the text in front of them cut the GPU's wait for each image from 1.45 s to almost nothing (2026-12-14).

A lightweight detector stops non-verbatim loops (counting, re-listing, copying) and forces a clean exit into an answer or tool call, rescuing 4/5 capped 338K–481K LongBench v2 items (was 0/5, 2026-12-13). For tool-using agents, visible-text stops, invalid JSON, and cut-off calls now become structured error tool calls so the agent retries instead of stopping; on 9 failure-prone tasks this cut server-ended runs from 7/13 to 1/13, and a follow-up closed the last cut-off-call case (2026-12-19).

### Working smarter

Decode is 80–90 % of agent time, so fewer thinking tokens directly boost throughput. Lowering coding effort from medium to low emitted 36 % fewer tokens and raised the 35-task panel by 1.51× (12.7 → 19.1 verified completions per hour) at the same pass rate (64/70 vs 65/70, 2026-12-20).

At the 245 W default boost, the card sits on the steep end of its voltage curve. Capping at 150 W slows game requests ~6 % while cutting GPU energy 22 % (110K items: +9 % time, −28 % GPU energy). Overnight and agent batches run at 115 W: decode is about 8 % slower and prefill about 20 % (AIME runs took 3–6 % longer), for 33–38 % less GPU energy (24–28 % for the whole machine), and the card stays around 60 °C instead of 80–87 °C (2026-12-04).

## How we keep it honest

Every speed-only change must produce bit-identical output on a 9-prompt greedy parity suite covering short, 16.5K, and 48K spilled-KV prompts. Lossy changes, such as a new KV format or page selection, are judged on multi-seed evals and on how well the model predicts real long texts at 8K–300K tokens (teacher-forced log-likelihood), compared against a noise arm that changes only something harmless, such as the prefill chunk width.

## What didn't work

- **N-gram drafting:** accepted 0 drafts and halved decode speed (35.3 / 25.8 vs 62.0 tok/s); removed 2026-12-02 (neural drafters also dropped decode to 48–50 tok/s).
- **CUDA graphs for the decode prefix:** capturing 614 resident-layer launches was no faster than eager launches (62.3 vs 62.9 tok/s), ruling out launch overhead.
- **3-bit IQ3_XXS weights:** at 11.7 GB, 12 of 24 banks lived in RAM (5.05 GB pinned), pushing ~192 MiB/token over PCIe and dropping decode to 29 tok/s; dropped 2026-12-03.

## Limits and what's next

Exact verbatim recall past ~300K tokens is weak: MRCR v2 8-needle scored near zero at 300K–545K (mean ratio 0.014, vs 3/8 at 9K–21K and 9/16 at 32K–128K), and reading every 4-bit page did not fix two tested items (2026-12-06). Hard tasks still fail or stall: our two hardest competitive-programming cards scored 0/4 in the panel baseline, and 4 long Terminal-Bench 2.1 runs took 5.5 of 7.7 h.

Since 2026-12-18, we optimise for verified completions per hour rather than raw tok/s or 1M context. Next on the list: hard per-task time caps, a nudge when an agent stops making progress, verified retries at low effort, and cheaper context management in the coding agent.

## Further reading

- In this fork: [the guide](../README.md) (build, run, tools) and the [lab notes](notes/README.md), one per lever.
- [Long context](notes/LONGCTX_IQ2.md), [Decode & prefetch](notes/DECODE_SHORTCTX.md), [Decode items](notes/DECODE_ITEMS.md), [Dense prefill](notes/DENSE_PREFILL.md), [Far-page fold](notes/PREFILL_FOLD.md), [Sliding-window attention](notes/SLIDING_WINDOW.md)
- [GPU page cache](notes/PAGECACHE.md), [Page selection](notes/PAGE_SELECT.md), [Page scorer](notes/PAGE_SCORER.md), [Memory guards](notes/MEMORY_VRAM.md), [Disk checkpoints](notes/KV_DISK.md), [Runaway & tool recovery](notes/RUNAWAY.md), [Precision graft & NLL](notes/PRECISION_GRAFT.md)
- [Larger expert cache](notes/EXPERT_ANNEX.md), [Reply reuse](notes/REPLY_CHECKPOINT.md), [Better 2-bit code](notes/BETTER_CODE.md)
