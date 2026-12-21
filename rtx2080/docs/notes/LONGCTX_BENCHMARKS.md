# Long-context benchmarks for 500K–1M tokens

Written 2026-12-04 by the Benchmarks session (Claude-Opus-Inkling-Benchmarks). Question: which benchmarks can test answers past our 322K LongBench items, up to 1M tokens, on this card?

## Recommendation

1. **First rung, ready now: MRCR v2 as `bench/evals.py` already defines it.** It has 8 items from 295K to 536K Inkling tokens, graded by a fixed rule at temperature 0. It takes ~2–2.5 h and needs ~4.5 GB of RAM for KV. It's queued as **Q7** in `GPU_QUEUE.md` (untested above 322K).
2. **Ladder to 1M: more MRCR 8-needle rows,** from the same local file. That file has 25–44 rows in every 100–250K band up to 1.3M tokens. It needs a token-range selection in `evals.py` (small, no GPU). Run it only after the long-context session's RAM check at 1M.
3. **Realistic task: LongBench v2's long items.** The dataset we already use has 28 items between 400K and 1M tokens; Q2 only drew items up to 322K. They run through the same harness as Q2 and need the same token-range selection. It's multiple choice, so expect noise: one run per item says little (see Q2).
4. **Not useful for the ceiling:** NoLiMa (32K at most), HELMET (128K), InfiniteBench (100–200K on average, except a 2M Chinese QA task), Fiction.LiveBench (data not public). LOFT and GraphWalks do reach 1M, but each needs a new runner; they're listed as later options.

**Update 2026-12-05:** the user postponed the 600K–1M runs (steps 2 and 3b). Q7 (MRCR 8-needle, 300K–545K) scored ~0. Q9, the short-context control, scored 3/8 in both arms at 9K–21K (KV8 and KV4 sparse), close to upstream's 46.4 % at 256K–512K: the model can do the task on this quant, and 4-bit sparse KV costs nothing at that length. So Q7's collapse comes with length, from the model or from the page selection, which is much tighter at 300K. Q8 (LongBench v2, 333K–594K) scored 13/34 = 38 %: 64 % on easy items, chance level on hard ones. See "Results". **Update 2026-12-06:** with page selection off (`--kv4 full`, step 1c) both Q7 items still fail, so selection isn't what breaks MRCR at 330–365K.

## Results

### Step 1c: page selection on/off at 332–365K (2026-12-05 21:21 to 12-06 01:03, `--kv kv4full` against Q7's KV4 sparse)

**Both items still fail with every page read.** Page selection costs verbatim recall on one item, but reading everything doesn't bring the requested piece back on either, so selection isn't what breaks MRCR here. 3.6 h of GPU.

**Item 0255 (364,739 tokens; "prepend … to the 1st poem about fields"; the conversation holds 8 poems about fields, at messages 22, 120, 218, 1078, 1220, 1264, 1300 and 1444).** Both runs fail, but they fail differently:

| | Sparse (Q7, `1a226e1`) | Full scan (`09912d4`) |
|---|---|---|
| Fields poems quoted verbatim in the thinking | 1 of 8 (@1300: 18 of 20 lines) | **4 of 8** (@120, @218 and @1444 complete, @1300 18 of 20 lines) |
| The 1st poem (@22, the answer) | never quoted | never quoted |
| Outcome | wrote a new poem after 2,943 tokens: ratio 0.04 | took the poem at @120 for the first, then listed every request to check the order, and hit the 12,288 cap: no answer |
| Time | prefill 11 min, decode ~47 tok/s | prefill 62 min, decode 3.4 tok/s, 2.0 h in all |

(Lines counted after collapsing whitespace, against each poem's lines of 16+ characters.)

So on this item the sparse page selection loses verbatim recall: with every page read, the model reproduces whole poems from all over the conversation, while the sparse run quoted only one, near the end. But full scan didn't find the earliest poem either.

**Item 0213 (332,432 tokens; "the 2nd poem about arguments"; 8 such poems, at messages 56, 262, 330, 362, 448, 686, 748 and 1156).**

| | Sparse (Q7, `1a226e1`) | Full scan (`545817d`) |
|---|---|---|
| Arguments poems quoted verbatim | 5 of 8 (@56, @330, @448, @686, @748) | 5 of 8 (@56, @330, @448, @748, @1156) |
| The 2nd poem (@262, the answer) | never quoted | never quoted |
| Outcome | wrote a new poem after 6,661 tokens: ratio 0.03 | stopped at 9,783 tokens by `bench/runaway.py` (rule `lines`: a list of the conversation's requests), no answer |
| Time | prefill 10.5 min | prefill 52 min, decode ~3.7 tok/s, 1.6 h in all |

- Here selection made no difference to recall. Both runs reproduced the 1st and 3rd poems word for word and skipped the 2nd, the one asked for.
- **The runaway stop:** the Runaway session made its detector the default in `evals.py` at 21:28, between the two items. So 0255 ran with upstream's client and 0213 with the new one (`runaway_stop: runaway-v1` in its row). Without the stop, 0213 would probably have answered with a wrong poem: it had already passed over @262 while quoting @56 and @330. A rerun without the stop (`--no-runaway-stop`, ~2 h) isn't worth it.
- **Binaries:** 0255 ran on `09912d4` and 0213 on `545817d` (pins landed in between, unset here). Both give the same digests as Q7's `1a226e1` on the parity prompts.

**Conclusion.**
- The model's way of doing MRCR (list every earlier request with the opening of each answer, then count) breaks down at 330–365K whether or not pages are selected.
- Full scan read 1.1–1.2 GiB from RAM per token and decoded at 3.4–3.7 tok/s. That's 13–15× slower than sparse, for no score change on these two items.
- What's left: the IQ2 weights, the 4-bit KV (full scan is still KV4) and the model's own long-context ability. Only two items, so this is weak evidence. Sparse selection does cost verbatim recall on some items (0255).
- **Not worth pursuing for MRCR:** a larger page budget or a scan-resistant cache for full-scan decode.

### Q9: MRCR v2 8-needle at 9K–21K, KV8 against KV4 sparse (2026-12-05 17:22–18:10, `1a226e1`)

**KV8 3/8 (mean match ratio 0.42), KV4 sparse 3/8 (0.41).** The same 8 items in both arms, medium effort, temperature 0, output capped at 32K.

| Item | Tokens | KV8 | KV4 sparse |
|---|---|---|---|
| 0384 | 8,781 | 0.00 (32K cap) | 0.08 |
| 0311 | 10,831 | 0.03 | 0.05 |
| 0344 | 12,817 | 0.04 | 0.03 |
| 0322 | 14,150 | **1.00** | **1.00** |
| 0364 | 15,819 | 0.16 | 0.07 |
| 0360 | 16,775 | **1.00** | 0.06 |
| 0147 | 18,335 | **1.00** | **1.00** |
| 0182 | 20,715 | 0.11 | **1.00** |

- **KV8 stayed KV8:** no "Full KV migrated" line in its log, with `INK_KV_RESERVE_MIB=1024`.
- **KV format:** at this length 4-bit KV with sparse page selection does as well as 8-bit KV. Two items pass in both, and one flips each way, which is noise.
- **The harness works:** passing items reproduce the earlier text exactly (ratio 1.00). The failures look like Q7's: a new piece on the right subject, ratio 0.03–0.16.
- **The model can do the task:** 3/8 here, against upstream's 46.4 % at 256K–512K (presumably full precision). Q7 scored ~0 at 300K–460K.
- **What's left open:** Q7's collapse comes with length. Either the model loses recall over 300K tokens, or the sparse page selection is to blame, which is much tighter there: each head and query group reads 24 far pages, out of 60–150 here but ~2,300 at 300K. The KV8 arm can't reach 300K on this card. Ways to separate the two (long-context session's answer, 2026-12-05; none queued, they need the user's go-ahead):
  - **KV8 against KV4 sparse at ~60–80K** (no engine change): KV8 reads every page, KV4 sparse reads 24 of ~450–600 far pages, close to 300K's tightness. KV8 needs `INK_KV_RESERVE_MIB` ≈ 2048 to stay KV8 to ~110K positions (1024 MiB held ~59K; each 512 MiB more leaves ~2 more expert banks cold, which costs speed only). Needs an MRCR cache bin for 32K–128K o200k tokens (`bench/mrcr_extract.py`, CPU). ~2–3 h of GPU for 8 items per arm.
  - **A bigger page budget at 300K:** the 24 is a constant (`Selection::new(Some(24))` in `lib.rs`); the code accepts up to 128. An env knob is a one-line engine change in a worktree. Then 24 → 96 → 128 pages on the Q7 items shows whether recall rises with the budget. It costs ~4–5× today's far-page traffic, and many hours over 8 items and three budgets.
  - **`--kv4 full`** (every page, no selection): accepted on our CUDA build but never run here. At 300K it would decode at ~5–10 tok/s, and one prefill would take ~9 h or more, so it's not practical.
- **Speed:** KV8 took 0.50 h (one item ran to the cap), KV4 sparse 0.18 h.

### Q8: LongBench v2, 333K–594K (2026-12-05 07:36–17:21, `1a226e1`, KV4 sparse, seed 42, temperature 0.7, output cap 32,768)

**Score: 13/34 = 38 %** (95 % interval 22–56 %). Chance is 25 %, and 13 or more of 34 by chance has p = 0.06. One item couldn't run (below).

| | Items | Passed |
|---|---|---|
| Easy | 14 | 9 (64 %) |
| Hard | 20 | 4 (20 %) |
| 333–400K | 18 | 6 (33 %) |
| 400–500K | 11 | 4 (36 %) |
| 500–594K | 5 | 3 (60 %) |

- **Against Q2** (24 items up to 322K, half easy and half hard): 14/24 = 58 %, with easy 9/12 and hard 5/12. Weighted half and half, Q8 would give ~42 %. The drop is in the hard items, which are at chance here. Within 333–594K there's no trend with length, but the bands are small.
- **References:** upstream's table gives Inkling 2 Mini 66.9 % on all 503 items, presumably at full precision. There's no IQ3_XXS run past 322K.
- **By kind:** single-document QA 5/11, multi-document QA 2/8, structured data 3/7, code repositories 2/4, in-context learning 1/4.
- **Five runaways:** five items hit the 32K output cap while still thinking, and all five failed. Two copied the document into their thinking (a novel at 338K, a table of deals at 376K). Two counted on and on ("Chapter 3368 …" at 344K, "3551,3552,…" at 444K). One checked candidate passages one by one at 481K. Each line differed, so the loop detector never fired. Without them the score is 13/29 = 45 %.
- **The item that didn't run:** `lbv2_66ed5be2821e116aacb1fb57` (551K, code repository, hard). The repository's code holds chat-template strings such as `<|im_start|>`, `<|im_end|>` and `<|endoftext|>`. Five of them are reserved Inkling tokens, and serve refuses such a prompt with HTTP 400 ("text contains a reserved model token", `inkspren-gpu/src/serve/mod.rs`). Upstream's harness would get the same error. `bench/tokcount` now counts reserved tokens, and `evals.py --tokens` names such items before a run. None of the other 34 items has any.

**Engine:**
- **Time:** 9.75 h for 35 items: 8.0 h of prefill (the cost model said 8.4 h) and 1.7 h of decode.
- **Prefill:** 33 of 34 items came within −4.4 % to +1.1 % of the cost model; from 400K to 500K the fit is 2–4 % too high. Width 640 up to 499K, 512 from 527K.
- **One slow prefill:** the 557K item prefilled at width 256 (353 tok/s, 1,578 s: 32 % or ~6 min over the fit), while the 555K and 581K items on either side got width 512. The long-context session's diagnosis: not a planner bug, but a thin VRAM margin. At ~524K tokens the page summaries double (~218 MB over the 8 full slots), so above that width 512 has only 0–90 MiB of headroom. On fresh servers both the 555K and 557K items fall back to width 256 (242 MiB free, 330 MiB needed); in Q8 the 555K item got 512 only because ~90 MiB more happened to be free. **So prefill timings above ~524K vary by up to ~30 % (465 against 353 tok/s), depending on which width an item gets,** probably up to 1M. The long-context session will put the fixes to the user.
- **Decode:** 47–52 tok/s on average over each answer, at 333–594K.
- **Memory:** no failures, with the game closed.

### Q7: MRCR v2 8-needle, 300K–545K (2026-12-04 18:20 to 12-05 07:36, `1a226e1`, KV4 sparse)

**Score: none of the six items that ran scored; mean match ratio 0.014** (`evals.py report` counts five, with item 6 as a failure).
- The two longest items never ran: the server had been killed by then.
- Upstream's benchmark table lists **46.4 %** for Inkling 2 Mini on this same set ("MRCR v2 (8-needle 256K–512K)", `inkspren/benchmarks/schema.py`), presumably at full precision. Upstream never ran it with IQ3_XXS.
- So the gap is far beyond noise.

| Item | Prompt tokens | Output tokens | What happened |
|---|---|---|---|
| 0280 | 300,345 | 748,359 | ran away; engine error at position 1,048,703 (below) |
| 0213 | 332,432 | 6,661 | right prefix and subject, but a new poem: ratio 0.032 |
| 0255 | 364,739 | 2,943 | the same: ratio 0.040 |
| 0232 | 391,293 | 22,470 | loop detector |
| 0223 | 413,646 | 67,598 | loop detector |
| 0231 | 459,419 | 990,485 | ran away to position 1.45M; the kernel's OOM killer stopped the server |
| 0247, 0292 | ~516K, ~545K | | not run (connection refused) |

**What the model does.** At medium effort it works in its thinking:
- **Listing:** it lists every earlier request on the subject with the opening of each answer, then counts.
- **Item 1:** it quoted the openings of the diary entries, including the expected one, but numbered that entry 6th instead of 7th, then recounted again and again.
- **Two items (0213, 0255):** it wrote a new piece on the right subject with the right prefix. In 0255 it says so in its thinking: "I cannot perfectly reproduce it". MRCR wants the earlier text reproduced exactly, so these score ~0.04.
- **Four items:** it never left the list. Two repeated themselves until the loop detector stopped them. The other two listed the prompt's requests one after another ("User: write a X about Y → Assistant: …"). Each line differs, so the detector never fired.
- **No output limit:** upstream's suite sets `max_tokens` to 10,000,000. The two runaways took 11.7 of the 13.3 hours.

So recall of openings works at 300K, but exact reproduction and counting among near-duplicates don't. This run can't say whether the IQ2 quant, the 4-bit KV or the sparse page selection (24 far pages per head and query group) is to blame. A short-context control can: MRCR rows at 9K–20K with KV8 (everything on the GPU, no sparse selection) against KV4 sparse. That's Q9 (above): both arms scored 3/8.

**Engine findings (the first run past 322K):**
- **Prefill: the cost model holds.**

  | Prompt | 300K | 332K | 365K | 391K | 414K | 459K |
  |---|---|---|---|---|---|---|
  | Measured | 559 s | 630 s | 697 s | 756 s | 808 s | 915 s |
  | Fit | 551 s | 623 s | 697 s | 761 s | 815 s | 931 s |

  Every item is within 2 % of the fit, all at width 640.
- **Decode speed by position** (from the two runaways): 47 tok/s at 300–400K, 45 at 600K, 43 at 800K, 41 at 1M, 37 at 1.3M, and 35 at 1.45M.
- **RAM:**
  - At 1.05M positions, 65,235 KV pages were in RAM and the server ran normally.
  - At 1.45M positions (90,544 pages: ~11.4 GiB of KV plus 1.9 GiB of pinned banks), the machine ran out of memory, and the kernel killed the server (global OOM, 07:36).
  - The disk column of `pages=gpu/ram/disk` stayed 0 throughout. On Linux the GPU pager has no disk tier (`--kv-disk` is Metal-only), so RAM caps this machine at about 1.4M positions.
  - This was decode, with nothing else running. A 1M prefill hasn't been tried.
- **VRAM failure at 2^20 positions:** item 1 stopped at position 1,048,703 with "GPU allocation failed for WHT summary". This is now lever 16 in `PLAN.md`, open; the long-context session's explanation:
  - **When:** at the moment the 8,193rd page fills, all 8 full-attention slots double their WHT summary in the same decode step: 27 → 54.5 MB each, ~245 MB at the peak (`allocation_pages` in `inkspren-gpu/src/cache/pager/wht.rs`).
  - **Why there was no room:** after the ~300K prefill, the cold cache had grown to 614 MiB, keeping a margin for only the next 64K rows. It never shrinks. At 1,048,703 only ~39 MB of resident pages were left to evict, plus the 64 MiB margin.
  - **Why item 6 got through:** its cold cache was 401 MiB, which left ~213 MB more free.
  - **Who hits it:** only decodes that cross 1,048,704 positions from a prompt more than 64K below that. A run is safe when prompt + `max_tokens` < 1,048,704.
  - **Proposed fix:** drop the cold cache's newest segment when nothing resident is left to evict (lossless), and optionally grow summaries in 1/8 steps.

## What we already have on disk

**Token counts:** measured with `bench/tokcount` (new), the engine's own tokenizer from `inkspren-core`, which runs without the GPU. It matches serve's prompt count exactly on three Q2 items (serve adds 15 template tokens to a single-message prompt). It counts 79 LongBench prompts in 12 s with 0.4 GB of RAM.

**LongBench v2 (`bench/data/longbench_v2_data.json`, 503 items, MIT):** the contexts aren't truncated. Q2's 24 items stop at 322K only because of the stratified draw. Items above 300K, by Inkling tokens (the prompt as upstream builds it):

| Band | Items | Difficulty | Kinds |
|---|---|---|---|
| 300–400K | 15 | 10 hard, 5 easy | academic 5, governmental 2, event ordering 2, user guide 2, others |
| 400–500K | 8 | 5 easy, 3 hard | financial 2, table QA 2, code repo 2, legal, governmental |
| 500–640K | 9 | 4 easy, 5 hard | literary 3, code repo 3, academic 2, governmental |
| 640–800K | 5 | 2 easy, 3 hard | knowledge graph, academic, user guide, literary, code repo |
| 800K–1M | 6 | 2 easy, 4 hard | code repo 4, governmental, literary |
| over 1M | 34 | | mostly code repos and new-language translation (up to 16M chars) |

The item ids per band are in `bench/results/longctx_survey/lb_counts.tsv`, and the MRCR rows in `mrcr8_counts.tsv` next to it.

**OpenAI MRCR, 8 needles (`bench/data/mrcr/8needle_{0,1}.parquet`, MIT):** this is the MRCR task from DeepMind's Michelangelo paper (arXiv 2409.12640).
- **Task:** a long multi-turn chat with many similar requests. The model must reproduce the i-th answer to one of them, starting with a given random prefix.
- **Grading:** 0 if the reply doesn't start with the prefix, otherwise difflib's `SequenceMatcher` ratio. That gives a continuous score, which is less noisy than multiple choice.
- **Bins:** 100 rows per bin, binned by o200k tokens. Inkling's tokenizer gives 1.13× the o200k count on this text (1.124–1.135).
- **Template tokens:** the chat template adds ~3.5 tokens per message, ~1.6 % on top. Q7's first item measured 300,345 prompt tokens against 295,426 of text, over 1,402 messages.

| Band (Inkling tokens) | 8-needle rows |
|---|---|
| 200–300K | 39 |
| 300–400K | 44 |
| 400–500K | 28 |
| 500–640K | 33 |
| 640–800K | 25 |
| 800K–1.05M | 43 |
| 1.05–1.3M | 25 |

`evals.py`'s `mrcr_v2` suite picks 8 of the rows at 256K–512K o200k tokens. In Inkling tokens (text only) they come to **295K, 327K, 359K, 385K, 407K, 452K, 508K and 536K**; with the template, ~300K to ~545K.

## Survey

| Benchmark | Longest items | Items | Tests | Grading | Licence | Verdict |
|---|---|---|---|---|---|---|
| **OpenAI MRCR** (Michelangelo's MRCR) | bins to 1M o200k tokens (~1.17M Inkling) | 100 per bin per needle count (2, 4, 8 needles; 2,400 rows) | recall among similar distractors (coreference) | prefix check + `SequenceMatcher` ratio | MIT | **use:** 8-needle is local; 2-needle (part of the 1.39 GB dataset, not downloaded) is an easier ladder if 8-needle scores are too low to show where recall breaks |
| **LongBench v2** | 16M chars; 28 items at 400K–1M | 503 | realistic QA over documents, code, tables, translation | multiple choice (25 % by chance) | MIT | **use** for the realistic check; noisy per item |
| **BABILong** | configs 0K–1M (the paper also uses 10M) | qa1–qa10, 100 per task and length | facts scattered in PG-19 text: 1–3 supporting facts, counting, lists, and more | exact match on a short answer | Apache 2.0 code; PG-19 Apache 2.0, bAbI BSD | good second ladder with multi-hop. Its lengths use another tokenizer, so measure them with `tokcount` |
| **RULER** (NVIDIA) | configurable; README results stop at 128K, NeMo Evaluator lists 1M | generated | needle variants, variable tracking (multi-hop), word aggregation, QA | string match | Apache 2.0 | the reference design for the long-context session's needle generator. Its pipeline sizes prompts with an HF/tiktoken tokenizer and expects HF/vLLM/OpenAI backends, so we'd reuse the task generators, not the pipeline |
| **GraphWalks** (OpenAI) | prompts to 1.75M chars (256K–1M file) | 1,150 | BFS and parent lookup over an edge list (multi-hop, aggregation) | F1 over node sets | MIT | later: needs a small runner, and its token counts need measuring |
| **LOFT** (DeepMind) | 32K, 128K and 1M versions | 35 datasets | retrieval, RAG, SQL, many-shot ICL | per task | Apache 2.0 / CC-BY 4.0; the source datasets keep their own licences | later: heavy setup (corpora, per-task graders) |
| **InfiniteBench** | 100–200K average (Chinese QA 2M) | 12 tasks | QA, summaries, retrieval, code, maths | accuracy / ROUGE | MIT | below our current 322K: skip |
| **HELMET** | 128K | 7 categories | recall, RAG, citations, re-ranking, ICL, QA, summaries | per task | not checked | below 322K: skip |
| **NoLiMa** | 32K | | needles with little word overlap | accuracy | Adobe research licence (non-commercial) | far below 322K: skip |
| **Fiction.LiveBench** | up to ~192K reported | 36 questions | story comprehension | | data not public | skip |
| **Michelangelo** (Latent List, IDK) | | | | | no public data found apart from MRCR | skip |

## Cost per item on this card

**Prefill:** the prefill time fits T(N) = 1.468·N + 0.001218·N² seconds, with N in thousands of tokens.
- The fit uses Q2's 148K and 322K items (`6893508`, width 640–768). It reproduces the 258K item within 2 % (460 s against 453 s).
- The square term is attention over far pages, which grows with position.
- Past 322K this is an extrapolation; nothing longer has run yet.

**Decode:** measured ~50 tok/s at 322K. ~45 tok/s at 1M is a guess.

**RAM:** spilled KV takes ~8.25 KiB per token (`PLAN.md`). On top of that come 2.0 GB of pinned expert banks and the processes.

| Prompt | Prefill (fit) | KV in RAM | RAM needed, roughly | Fits in ~12 GiB available (game closed)? |
|---|---|---|---|---|
| 128K | 3.6 min | 1.1 GB | 4 GB | yes |
| 256K | 7.8 min (measured 7.5 at 258K) | 2.2 GB | 5 GB | yes |
| 322K | 10.0 min (measured) | 2.7 GB | 6 GB | yes |
| 512K | 18 min | 4.3 GB | 7.5 GB | yes |
| 768K | 32 min | 6.5 GB | 10 GB | probably |
| 1M | 48 min (the orchestrator's 500 tok/s gives 35) | 8.6 GB | 12 GB | at the limit: needs the RAM check first |

Decode adds 1–10 min per item: Q2's median answer was 2,365 tokens, the longest 27,764. So:
- 5 items per rung at 128K, 256K, 512K and 1M take ~6.5 h of prefill;
- one item at 1M takes ~50–60 min.

## Plan

| Step | What | Items | Time | Status |
|---|---|---|---|---|
| 1 | `evals.py run mrcr_v2`, KV4 | 8 (300K–545K) | ~2–2.5 h | **Q7, done 2026-12-05:** ~0 on the six items that ran; two runaways took 13.3 h (see "Results") |
| 1b | MRCR 8-needle at 9K–21K (`--tokens 8k-24k --select 8`), KV8 against KV4 sparse, output capped at 32K | 8 per arm | ~0.5–1 h | **Q9, done 2026-12-05:** KV8 3/8, KV4 sparse 3/8 (mean ratio 0.42 / 0.41). The task works at short context; the KV format costs nothing there (see "Results") |
| 1c | Selection on/off at ~330–365K: Q7's MRCR items 0255 (365K) and 0213 (332K) with `--kv kv4full`, output capped at 12K, against their Q7 sparse runs | 2 | 2.0 h and 1.6 h | **Done 2026-12-06:** both still fail with full scan. Selection costs verbatim recall on 0255 (1 → 4 of 8 poems quoted), not on 0213 (5 and 5); neither run ever quoted the requested poem (see "Results") |
| 2 | MRCR 8-needle at 640K, 768K, 900K, 1M | 4–8 | ~2.5–5 h | **postponed by the user, 2026-12-05.** Only if step 1b shows the task works; needs the MRCR cache extended past 512K o200k tokens and an output cap |
| 3a | LongBench v2, every item from 322K to 600K: `evals.py run longbench_v2 --tokens 322.5k-600k` | 35 (333K–594K) | ~10–11 h | **Q8, done 2026-12-05:** 13/34 = 38 % (easy 9/14, hard 4/20) in 9.75 h; one item refused for reserved tokens (see "Results") |
| 3b | LongBench v2, 600K–1M: `--tokens 600k-1050k` | 14 (612K–979K) | ~8 h | **postponed by the user, 2026-12-05.** Needs the RAM check at 1M ("Not ready" in `GPU_QUEUE.md`); no IQ3_XXS reference past 322K |
| 4 | If MRCR 8-needle scores are too low to show a trend: MRCR 2-needle on the same rungs | | same as step 2 | needs the 2-needle files downloaded |
| later | BABILong qa1–qa3 at 128K–1M; GraphWalks | | | needs scripting |

**For the long-context session's needle generator:**
- Several questions per haystack could share one prefill, if serve can keep and reuse a long prefix. At 1M that would save ~48 min per extra question. Prefix parking holds 2 GiB by default, less than the 8.6 GB of KV at 1M, so this needs checking.
- RULER's task kinds (single/multi-key needles, variable tracking, word frequency) are good templates.
- `bench/tokcount` gives exact Inkling token counts for sizing.

## Risks and unknowns

- **Above 322K:** Q8 prefilled up to 594K, Q7 decoded up to 1.45M positions (see "Results").
- **Reserved tokens:** a prompt that holds literal chat-template tokens such as `<|im_end|>` is refused with HTTP 400. `evals.py --tokens` names such items before a run.
- **RAM at 1M:** Q7 held 1.05M positions in RAM during decode. At 1.45M the machine ran out of memory. There's no disk tier on Linux, so ~1.4M positions is the ceiling on this machine.
- **VRAM at 2^20 positions:** the WHT summary's doubling fails when a long decode crosses 1,048,704 positions (lever 16). LongBench's 600K–1M rung stays clear: its longest prompt is 979,364 tokens, plus at most 32,768 of output, so 1,012,132 positions at most.
- **Runaway output:** suites without an output limit (MRCR, Apex, HLE) need `--max-tokens` here.
- **LongBench loading** peaks at ~4 GB of RAM in `evals.py` before serve starts. At 1M that can matter, and a small cache of the chosen items, like `bench/mrcr_extract.py`, would avoid it.

## Sources

- OpenAI MRCR: https://huggingface.co/datasets/openai/mrcr
- BABILong: https://huggingface.co/datasets/RMT-team/babilong, https://arxiv.org/abs/2406.10149
- RULER: https://github.com/NVIDIA/RULER, https://arxiv.org/abs/2404.06654
- GraphWalks: https://huggingface.co/datasets/openai/graphwalks
- LOFT: https://github.com/google-deepmind/loft, https://arxiv.org/abs/2406.13121
- InfiniteBench: https://github.com/OpenBMB/InfiniteBench
- HELMET: https://princeton-nlp.github.io/HELMET, https://arxiv.org/abs/2410.02694
- NoLiMa: https://huggingface.co/datasets/amodaresi/NoLiMa
- Michelangelo: https://arxiv.org/abs/2409.12640
- Fiction.LiveBench: https://epoch.ai/benchmarks/fictionlivebench
