# Expert annex: a larger expert cache in spare VRAM (2026-12-24)

Status: **tested 2026-12-25, all bars met: writing ~15 % faster, same text.** Landed 2026-12-25 07:30 (`8641134`), always on; `INK_EXPERT_ANNEX_MIB=0` switches it off. Orchestrator. Built in `inkspren-annex/`, landed from `inkspren-land/`; diff and binary in `bench/results/annex/`.

## 1. Why

The experts of layers 18–23 live in RAM. While writing, a 390 MiB buffer in VRAM holds 127 of these 768 experts; each one that is missing is copied over PCIe (~0.21 ms). That is 10–12 copies per token.

**Ceiling test** (`bench/micro/guest_banks.sh`, 12K tokens, 400 tokens written, two rounds, 245 W): whole expert banks kept in VRAM instead of RAM.

| Banks in RAM | Decode | Prefill |
|---|---|---|
| 6 (today) | 65.2 / 65.1 tok/s | 1,719 / 1,724 tok/s |
| 5 | 69.7 / 69.8 (+7 %) | 1,412 (−18 %) |
| 4 | 72.2 / 72.4 (**+11 %**) | 771 (−55 %) |
| 3 | doesn't fit | – |

Prefill suffers because it needs the same VRAM for its wide arena. So the memory must be given back before each prefill.

**Better use of the same memory:** more cache slots instead of whole banks. Copies per token, replayed from saved traces (`bench/results/expcopy-20261204-1756/`, first 20 tokens skipped):

| Setup | Extra VRAM | Prompt 1 | Prompt 2 |
|---|---|---|---|
| 127 slots (today) | – | 9.7 | 12.2 |
| 127 slots, two banks in VRAM | ~640 MiB | 3.1 | 3.2 |
| 250 slots | ~380 MiB | 3.5 | 3.9 |
| 330 slots | ~620 MiB | 1.8 | 2.1 |
| 380 slots | ~780 MiB | 1.2 | 1.4 |

The larger cache also fills itself within about 50 tokens; whole banks would first need a 53 ms copy.

**Room:** during the coding runs of `hardnow`, 921 MiB of VRAM were free at the median (17 min sampled; 5 % of samples under 667 MiB, least 215).

## 2. How it works

- **Install:** at the first decode step of a turn, when only one request is active, a second buffer adds slots to the same LRU cache. The kernels read experts through an address table, so no kernel changes.
- **Size:** free VRAM, minus the 192 MiB the engine always keeps free, minus what the KV cache needs for the next 4,096 tokens. After those it is sized again. If KV pages have spilled to RAM: section 5 (since 2026-12-26; before, there was no annex then).
- **Give back:** before every prefill, a restore, a second request, and at the end of the turn.
- **Same output:** the memory planner counts the annex as free VRAM (`Device::physical_headroom`). KV placement and prefill widths are therefore decided as if it weren't there.
- **Switch:** `INK_EXPERT_ANNEX_MIB`, the most it may take; default 1,024, 0 turns it off. Only for `--kv4 sparse`, which both servers use.
- **Log:** `[experts] event=annex pos=… slots=… mib=… spare_mib=… elapsed_ms=…`, once per turn.

**Second opinion:** Opus 5.5 checked the plan (`bench/results/annex/opus55-answer.md`). The faults it warned of were already avoided by the design: no release when only the other weight format counts as reclaimable, stale address table, early copies still in flight, free VRAM read while the annex exists. Not followed: several blocks instead of one, so that the rest stays warm when the size changes; that happens only every 4,096 tokens.

## 3. Test

`bench/micro/annex.sh`, ~20 min, runs in the GPU job `engine-checks`. Bars, set before the run:

- **Exact:** same text in every pair of runs, parity 9/9 against `land-1224-1343`, same token digests through the server.
- **Speed:** decode after 12K tokens at least 6 % faster in both rounds; no test more than 1 % slower.
- **Room:** prefill at most 2 % slower; no allocation error, also with two conversations at once.

**Expected [estimate]:** ~1.8 ms less of 15.4 ms per token, about +13 %. Writing is 88–93 % of the model's time in coding runs and 62 % in the game.

**Result, 2026-12-25, 03:21–03:31, 245 W: all bars met.**

| Test | Without | With | |
|---|---|---|---|
| Decode after 12K tokens | 66.0 / 66.0 tok/s | 75.6 / 76.0 | **+14.6 / +15.1 %** |
| Decode after 31K tokens | 64.7 / 64.8 | 74.2 / 74.2 | **+14.6 / +14.5 %** |
| Prefill of these prompts | | | −0.1 to +0.2 % |
| Coding server, 10 turns of one conversation | 67.8 | 76.3 | +12.6 %, same digests |
| Parity, short prompts in 4-bit KV | 72.2–74.7 | 81.3–86.0 | +13 to +15 % |
| Parity, 8-bit KV and KV spilled to RAM | 51.7–73.8 | 51.6–73.5 | no change: no spare VRAM |

- **Exact:** same text in all pairs, parity 9/9.
- **Together with the new attention kernel** (`land-1225`, 04:36–04:43, `bench/micro/land_1225.sh`): decode after 12K 65.7 → 78.6 and 65.5 → 78.0 tok/s (**+19.6 / +19.0 %**), prefill +0.4 / 0.0 %, same text; short prompts 72.2–74.7 → 84.3–87.8; 16K prompt 61.2 → 75.4; KV spilled to RAM 68.5 → 70.7. Parity 9/9, full-precision KV same text, all seven closed-loop scenarios ok. Waits for the user's yes to land.
- **Room:** 248 extra slots after 12K, 190 after 31K, 250–267 through the server. Building it takes 4–10 ms. The hit rate goes from 87–89 % to 96.5 %.
- **Two conversations at once:** no errors, and no gain, because the annex only exists while a single one is active. One of the ten replies differed. Not the annex's doing: the two requests of that turn arrived in the other order, which splits the prompts differently, and no annex existed yet at that point.

## 4. Next idea: shorter waits before replies

Opus 5.5's suggestion. A short prefill (17–512 tokens) spends ~160 ms copying all six banks. If the annex stayed between turns, the address table could point straight at the experts it holds, and only the rest would be copied. Estimate: 80–100 ms less per short read.

**Low ceiling, so not next (2026-12-25):** the 76 runs of `hardnow` made 735 requests in 171 minutes. 90 ms less on every one is ~66 s, or 0.6 % of the time [estimate]. The game sends more short requests per hour, so it could gain more there; not worked out yet.

## 5. Keep the annex in long chats (landed 2026-12-26, `0528e02`)

As soon as KV pages have spilled to RAM (from ~65K tokens), there is no annex. The cold KV cache takes the spare VRAM instead (`grow_cold_cache`): in the coding server at 99K tokens it grew to 613 MiB. Below that, the annex shrinks as the KV grows.

`bench/micro/long_annex.sh`, shared program `a6ef1a7`, TCQ9 file, 400 tokens, one run each, 245 W (`bench/results/longannex/`):

| Prompt | Extra expert slots | Decode |
|---|---|---|
| 12K | 238 | 77.0 tok/s |
| 48K | 135 | 73.6 |
| 60K | 102 | 72.9 |
| 76K, KV spilled | **none**; cold KV cache 541 MiB | **65.0** |
| 76K, two expert banks held in VRAM, nearly all KV in RAM, cold KV cache 264 MiB | – | 69.5 (+7 %) |

- **The drop at the spill is 11 %.** The last row is a rough ceiling test without new code: it has a colder KV cache than the real thing would (5.5 MiB of pages copied per token instead of 0.5) and still wins. Its prefill is slow (729 instead of 1,360 tok/s), so banks are not the way; slots are, as in section 1.
- **Why it should pay:** in saved server logs, pages copied from RAM come to 0.02–0.15 MiB per token at 50K–150K and 0.5–6 MiB at 150K–250K, under 0.5 ms. Missing experts cost ~10 copies of 3 MiB per token, ~2 ms.
- **Idea:** with KV pages in RAM, the cold cache keeps its first 2,048 pages (264 MiB), and what it would grow by goes to the annex, ~90–110 slots. The cold cache only holds copies, so the text should stay the same [to be checked]. The split may have to depend on the length, because longer chats need more pages.
- **Expected [estimate]:** +7 to +10 % decode at 65K–130K, less towards 250K. Writing past 65K tokens is 53 % of the model's time in our five long sessions, 16 % in the SWE-bench runs and ~0 % in the short coding tasks. That makes ~4 %, ~1.3 % and nothing overall.
- **Later, maybe:** at 45K–65K spill a little earlier on purpose, to keep more slots.

### The built version (branch `long-annex`, worktree `inkspren-longannex/`)

- **The loan** (`Lent` in `cache/pager/wht/cold.rs`): from 2,048 pages on, the growth of the cold cache is only counted, and the annex gets those bytes. Every memory decision (KV placement, eviction, prefill widths, the next growth) counts the loan as used, as if the cache had really grown.
- **Given back:** newest first when KV metadata needs room; as real frames past 262,144 tokens, where a prefill piece can want more than 2,048 pages of a head.
- **Switch:** `INK_LONG_ANNEX=<tokens>`, default 262144; 0 turns it off.
- **Only while one request decodes without a drafter.** With two active requests new growth is real again and an existing loan lies idle.
- **No kernel is touched.** The diff was reviewed twice before the first GPU run (2026-12-26, `bench/results/longannex/review*`). All findings below are fixed:
  - Opus 5.5: the counting is sound; seven gaps in rare cases. A failed give-back lost the loan, KV metadata could need the room before the annex had left, the order of real and lent growth could mix, and the size of an address table depended on how many frames were lent. The rest cost speed only.
  - Carbon, on those fixes: an annex could stay for some steps after a second request came in; steps with a drafter never renewed the loan; without the sparse selection (`--kv4` other than `sparse`) decode could want more pages than the kept frames; two ways in which the annex never came back within a reply; no give-back past 262K tokens with two requests.

**Bars, set before the GPU run** (`bench/micro/long_annex_test.py`, one chat from 60K to 245K tokens on the coding server, greedy):

| | Bar |
|---|---|
| Text | the same in every turn: new program with the switch off, with it on, and today's shared program; `bench/parity.py --spill` the same as the shared program back to back |
| Writing at 70K–135K | at least 5 % faster in every turn |
| Any turn | at most 1 % slower |
| Reading, all turns | at most 2 % slower |
| Second request, or another program taking the VRAM, in the middle of a reply | no error, no annex while two are active |

**First run, 2026-12-26, 18:46–19:17** (`bench/results/longannex/ab-nostore/`, program `e0531882`; the test server had its checkpoint store off, like our benchmarks):

- **Text:** the same in all 10 turns, for all three programs. Reading speed is the same.
- **Speed: no gain.** From 74K tokens on, decode was 61–65 tok/s with and without the change. There was nothing to lend.
- **Why:** each follow-up turn restores the chat from RAM, and the restore fills the VRAM with old KV pages (~4,100 pages, 530 MiB). Only a chat read from scratch leaves room, as in my measurement above. In our long sessions that is 2 % of what is written past 65K tokens (15K of 773K tokens), so the estimate of ~4 % overall was wrong for this setup.
- **The everyday coding server is different:** with its store on, a restore leaves room for the next prefill ([KV_DISK.md](KV_DISK.md), fix (c)), and decode can use that room afterwards. The second run tests that, with the same bars.
- **Mistakes in the test script,** corrected for the second run: a leftover helper process blocked the parity run of the shared program, and one closed-loop scenario lacked its replay build.

**Second run, 2026-12-26, 19:48–20:18** (`bench/results/longannex/ab/`, same program, checkpoint store on as in everyday use):

| Bar | Result |
|---|---|
| Same text | met: 10 of 10 turns in all three programs; `bench/parity.py --spill` 9 of 9 the same as the shared program |
| At least 5 % faster in every turn at 70K–135K | **missed by the short follow-ups**: +8.0, +9.8 and +10.6 % after a long read, but +5.1, +4.8 and −0.6 % after ~440, ~430 and ~290 new tokens |
| No turn over 1 % slower | met; at 154K–221K +7.3 to +7.9 % |
| Reading at most 2 % slower | met: 296.2 against 295.5 s |
| Second request, other program | met: no error, no annex while two are active; the annex goes when the other program takes the VRAM |

- **The size of the gain depends on how much is new in a turn.** A restore keeps VRAM free for the next prefill, sized by its new tokens (`restore_arena_bytes`), and that is all decode has to work with. At ~440 new tokens it gave 38 slots, at ~290 none, after a long read 78–122.
- Closed loop on the server: all seven scenarios ok. GPU test of the cold cache with a loan: 4 of 4.

**Typical agent steps, 2026-12-26, 20:20–20:26** (`long_annex_test.py --steps`, `ab/steps.json`; one chat at 74K–87K tokens, 300 tokens per reply, switch off against on, one run each; same text in all 13 turns):

| New tokens in the step | Extra expert slots | Decode |
|---|---|---|
| 108–321 | 0 | −0.8 to −0.3 % (noise) |
| 464 | 34 | +3.7 % |
| 648–870 | 53–70 | +5.4 to +6.4 % |
| 1.1K–2.8K | 65–83 | +6.2 to +8.0 % |
| 74K, first read | 106 | +9.1 % |

- **What it is worth [estimate]:** these gains, applied to the decode time past 65K tokens in our five long sessions by the size of each step, save 2–3 % of a session's time. Tasks that stay under 65K tokens gain nothing.
- **Only with the checkpoint store on,** as in `coding-server.sh`. The benchmarks and the game run without it and gain almost nothing.

**Past the limit, 2026-12-26, before landing** (same script; same text and no error in every turn):

- **`--past`:** a chat from 256K to 276K tokens, seven turns. +7.4 % at 256K, then no annex and the same speed as before (0.0 to +0.6 %). Every reply starts by asking for room for 4,096 more tokens, so lending already ends at ~258K; no reply had to give anything back on the way.
- **`--long-reply`:** therefore one reply of 5,000 tokens at 74K, with the limit at its default and at 80,000 tokens. Default: 106 slots, sized again after 4,096 tokens, 65.7 → 73.0 tok/s (+11 %). Limit 80,000: lent, then given back in the middle of the reply, 71.3 tok/s.

**Landed 2026-12-26 21:32** (`0528e02`). The installed file: parity 9/9 with `--spill` against `a6ef1a7` (`land-1226-shared`), and the first four turns of the `--steps` chat with the same text and slots as in the test.
