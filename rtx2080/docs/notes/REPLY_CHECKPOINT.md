# Lever 31: keep the reply `serve` just generated

Claude-Opus-Inkling-ReplyCheckpoint, 2026-12-23. Engine worktree `inkspren-replyckpt/`, branch `reply-checkpoint` on `9661f25`. Tools in `bench/replyckpt/`, results in `bench/results/replyckpt/`.

## 1. Summary

**Landed 2026-12-24 and on in `coding-server.sh` since then (section 10), after the check for coding passed: 31 of 31 always-solved tasks with the flag on (section 8).**

- **Gain:** 3–4.5 % of wall time in Pi sessions. Later turns need 0.60 s of prefill instead of 1.32 s; prefill falls from 10.5 % to 7.3 % of wall time (section 8).
- **Switched off, nothing changes:** 9/9 parity outputs are identical.
- **Switched on, replies can change**, so it is a lossy change. Continuing from the decoded state costs no more than numerical noise. The history also changes, because the prompt keeps what the model really wrote; that goes slightly beyond noise, about equally in both directions, with no sign that replies get worse (section 7).
- **It works** with KV4 sparse, KV8, parking in RAM, the disk store, forced answers and tool recovery, and costs no other conversation its checkpoint (section 6).
- **Side finding:** `serve` escapes `<`, `>`, `&` and `'` in tool calls, most likely against the format the model was trained on (section 9).

GPU time used: 2.9 h.

## 2. The question

`serve` saves one checkpoint per request, at the end of the prompt (rounded down to 128 tokens). The model's reply is decoded after it, and the state it leaves is thrown away. The next turn of an agent session restores the prompt-end checkpoint and prefills the reply again, followed by the new tool results. `AGENTIC_HARNESS.md` ("Prompt cache reuse in the minimal-prompt runs") had noted this and not pursued it.

## 3. The ceiling (CPU, from saved serve logs)

`python3 bench/replyckpt/ceiling.py <pi results>...`. Prefill cost fits 0.14–0.39 s per request plus 0.87–1.0 ms per token.

| Runs | Prefill, share of wall time | Previous reply prefilled again | Rounding to 128 tokens | Ceiling |
|---|---|---|---|---|
| `pi-eff-low1/2` (70 runs, 485 requests, 12,062 s) | 12.0 % | 550,198 tokens, 40 % of all prefilled tokens, 4.57 % of wall | 0.84 % | **5.4 %** |
| `pi-eff-med1/2` (18,450 s) | 10.8 % | 4.29 % | 0.60 % | 4.9 % |
| `pi-base1/2` (18,631 s) | 10.5 % | 3.56 % | 0.52 % | 4.1 % |
| pokemon-army (2 runs) | 9.4 % | 3.99 % | 0.26 % | 4.2 % |
| wizards (3 runs) | 10.8 % | 5.91 % | 1.41 % | 7.3 % |

The ceiling assumes that every reply can be reused and that saving it costs nothing.

## 4. Does the reply come back as the same tokens?

A checkpoint is only usable if the next prompt starts with exactly its tokens. `serve` logs a digest of every generated token, so this can be checked offline: `replies.py` joins the Pi transcripts with the logs, `replymatch` renders each reply the way `serve` renders the next prompt and compares digests (1,968 replies).

| Rendering that gives the generated tokens | Replies | Tokens |
|---|---|---|
| today's | 762 (38.7 %) | 32.9 % |
| today's, but `<`, `>`, `&`, `'` and non-ASCII written plainly in tool calls | 910 (46.2 %) | 32.6 % |
| a mix of escaped and plain characters | 87 (4.4 %) | 7.8 % |
| none (another token split; includes runaway stops and capped replies) | 209 (10.6 %) | 26.7 % |

With today's rendering only a third of the reply tokens could be reused, about 1.8 % of wall time, under the 2 % bar. No rendering rule covers the rest: the model writes some characters both ways, and a sampled token split need not be the tokenizer's own. So `serve` has to remember the tokens it generated.

## 5. What was built: `--reply-checkpoint`

Off by default (`INKSPREN__REPLY_CHECKPOINT`), `serve` with `--active-requests` above 1 (the default is 3).

- **A memory of generated tokens** (`serve/replies.rs`). For each finished reply it stores the generated tokens under a key made of every token before the reply and the reply's canonical rendering. When a later prompt renders the same assistant turn at the same place, the generated tokens are put there instead. The text is the same; only the token split and the JSON escapes differ. Limit 8M tokens (32 MiB), oldest out first.
- **A checkpoint after the reply** (`Parking::publish_reply`). It is taken after the client has its answer, so the turn itself isn't slower. It covers the prompt and every generated token except the final end-of-sampling token, which was never run through the model; the next prompt supplies it.
- **It doesn't push out anything more useful.** The prompt-end checkpoint stays as the fallback for a client that changed the reply. Without free room, the reply checkpoint takes the place of its own request's prompt-end checkpoint, and otherwise it is skipped (`event=skip_reply`). When room is needed later, prompt-end checkpoints that a reply checkpoint extends go first (`reason=extended_by_reply`), so no other conversation loses its only checkpoint to them. The next turn's checkpoint replaces the reply checkpoint, and it never becomes an anchor.
- **Disk store** (`--parking-store`): the reply checkpoint is written instead of the prompt-end one it extends. After a restart, `serve` reads the generated tokens back from the stored prompts.
- **Not kept:** replies that were cut off or capped, and replies that `--tool-recovery` repaired, because the client gets the repaired form. Forced answers (`--answer-forcing`) that end cleanly are kept.

Log lines: `[reply] event=keep request=… prompt=… gen=… renders_same=0|1 saved=0|1 remembered=N elapsed_ms=…` and `event=skip reason=repaired`.

## 6. Checks

- **Flag off, nothing changes.** `bench/parity.py` with KV8, KV4 and KV4 with spill: 9/9 outputs identical to `land-toolrec-1219`, at the same speed (`replyckpt-off-1223`; the final build with the eviction fix: `replyckpt-off-final`, 2026-12-24).
- **CPU tests:** `inkspren-gpu` 223 passed, `inkspren-core` 57, `inkspren-serve` 50. CLI: 22 passed, 2 failed; those two are the known failures on CUDA builds (`docs/engine/RUNAWAY.md`).

- **Multi-turn sessions against the real server**, all passed on the final build (`closedloop.py`: greedy, canned tool results, replies sent back as Pi does):

| Scenario | Result |
|---|---|
| RAM parking, two conversations in turns, KV4 sparse | every kept reply is reused on the next turn |
| The same with KV8 | same |
| Disk store, server restarted between two turns | the first turn after the restart starts from the stored reply |
| Forced answers (thinking cut after 40 tokens) | 3 of 3 forced replies kept and reused |
| `--tool-recovery` repairs a broken call (forced with the replay build) | not kept; the next turn starts from the prompt-end checkpoint, as today |
| 700 MiB of parking RAM, two conversations | no turn reuses less than with the flag off |
| A client that doesn't send the thinking back | every turn reuses what it does today |

A reply that isn't streamed has no thinking block in its JSON, so a client that doesn't stream gets no gain from the flag. Pi streams.

## 7. It is a lossy change

The output can change with the flag on. In the greedy sessions above, the replies differ from the second turn on. There are two causes:

1. **The history holds other tokens.** The prompt keeps what the model wrote instead of `serve`'s rendering of it (section 4).
2. **The state was decoded, not prefilled.** Different kernels, and KV4 sparse picks its far pages per query in decode but per group of queries in prefill. `chat` has always continued from decoded state; `serve` never did.

**Method.** `replay.py` sends the recorded requests of 5 Pi sessions again (59 replies, 62,388 tokens, prompts of 5K–103K) and forces the recorded reply tokens, so every arm scores the same tokens. `nllcmp.py` compares the NLL per token, leaving out each session's first reply (it is identical in every arm except the noise arm); the intervals are bootstrapped over replies. The arms: the flag off, the flag on, the generated tokens in the history but prefilled again (`INK_REPLY_NO_CAPTURE`), and a noise arm (flag off, `INK_PREFILL_WIDTH=256`). The instrumentation is `bench/replyckpt/replay.patch`; it isn't part of the branch.

Replies written with today's `serve`, flag off as the reference (leaving out each session's first reply):

| Arm | ΔNLL per token, all | Without `<` `>` `&` `'` | Greedy choice differs |
|---|---|---|---|
| noise | +0.0007 [−0.0007, +0.0023] | +0.0006 [−0.0008, +0.0021] | 2.0 % |
| other history, prefilled | +0.0070 [+0.0038, +0.0118] | +0.0026 [+0.0012, +0.0045] | 1.4 % |
| **flag on** | +0.0078 [+0.0045, +0.0127] | +0.0034 [+0.0018, +0.0054] | 2.1 % |
| flag on, against "other history, prefilled" | +0.0008 [+0.0002, +0.0015] | +0.0008 [+0.0001, +0.0014] | 1.8 % |

**The text has a home advantage.** On average, a reply sampled under one setup is a little less likely under any other, better or worse. So the same test was run in reverse: the six flag-on sessions of section 8 (43 replies, 30,802 tokens, every one an exact token match), with the flag on as the reference:

| Arm | ΔNLL per token, all | Without `<` `>` `&` `'` | Greedy choice differs |
|---|---|---|---|
| noise (flag on, prefill width 256) | +0.0057 [+0.0036, +0.0075] | +0.0059 [+0.0037, +0.0077] | 1.7 % |
| same history, prefilled instead of decoded | +0.0067 [+0.0044, +0.0085] | +0.0069 [+0.0045, +0.0087] | 1.8 % |
| **today's `serve`** (flag off) | +0.0097 [+0.0076, +0.0123] | +0.0089 [+0.0067, +0.0111] | 2.0 % |
| today's, against "same history, prefilled" | +0.0030 [+0.0014, +0.0059] | +0.0021 [+0.0008, +0.0041] | 1.9 % |

The noise is eight times larger here, most likely because these replays repeat the original run exactly, so any numerical change leaves home. In the forward set that holds only for the two sessions replayed from their first turn; the other three start in the middle, where the replay has already left the original run. Split that way (without `<` `>` `&` `'`):

| Written with | Sessions | Noise | The other version |
|---|---|---|---|
| today's | from the first turn (2) | +0.0051 | flag on: +0.0096 |
| today's | from the middle (3) | −0.0009 | flag on: +0.0013 |
| flag on | from the first turn (6) | +0.0059 | today's: +0.0089 |

**What this says:**

- **The decoded state is noise.** It costs as much as the noise arm in both directions (+0.0008 against +0.0007; +0.0067 against +0.0057).
- **The changed history goes beyond noise, by about 0.002–0.005 per token, and about equally in both directions.** The model writes slightly differently; nothing says that it writes worse. For scale: our 2-bit weights are 0.051 away from the near-original reference (`LOOP_PRECISION.md`).
- **The visible part of that is the escapes.** Today's history teaches the model to write `\u003c` itself: 229 of 1,372 such characters in the recorded replies, 13 of 912 in the flag-off panel, 0 of 1,351 in the flag-on panel. Including them, the flag looks worse on today's replies (+0.0198 in the two exact sessions), because it expects ` <<` where the recorded reply writes ` \u003c\u003c`.
- **What it can't say:** whether replies get better or worse. Forced replay only measures how far apart the two versions are. The tasks say no difference so far (6 of 6 solved in both arms), but that is a small sample.

## 8. Gain

**Pi panel** (`panel.sh`, 2026-12-23): six tasks (scheduler, invoice, minimark, rotate-sh, todo-cli, semver) with the flag off and on in alternating order, effort low, minimal prompt.

| | Off | On |
|---|---|---|
| Requests | 37 | 43 |
| Prefill per later turn | 1.32 s | **0.60 s** |
| Prefilled tokens per later turn, by task | 1,152–1,988 | 220–685 |
| Prefill, share of wall time | 10.5 % (62 s) | **7.3 %** (43 s) |
| Wall time | 586 s | 586 s |
| Verified | 6 of 6 | 6 of 6 |

The replies are sampled, so the two arms take different numbers of turns, and six tasks can't show a 3 % difference in wall time directly. The saving therefore comes from the prefill times: 3.2 % of wall time from the totals, 4.5 % if each of the 37 later turns saves the 0.72 s difference. The ceiling computed from the flag-off runs of this panel is 3.3 %, from the 70 low-effort runs of section 3 it is 5.4 %.

**Forced replay** (section 7, the same tokens in both arms, no tool time): prefill 181 → 124 s, on later turns 94 → 37 s; all requests together 1,341 → 1,274 s (−5.0 %).

**The 31 always-solved panel tasks** (`rc-speedset`, 2026-12-24, combined build, 115 W), once with the flag on, against the two saved low-effort runs (`eff-low1/2`):

| | Off (62 runs) | On (31 runs) |
|---|---|---|
| Solved | 62 of 62 | **31 of 31** |
| Prefill per later turn | 1.70 s, 1,615 new tokens | **0.97 s**, 711 new tokens |
| Prefill of later turns, share of wall time | 10.2 % | **6.2 %** |
| Turns per run | 5.8 | 5.4 |
| Generated tokens per run | 3,573 | 3,475 |
| Replies kept | – | 136 of 136, 92 ms each |

Time per task ×0.97 (95 % interval 0.86–1.11): no clear difference, as expected for a gain of about 4 %. The rule set beforehand was that no task may fail twice in a row; none failed at all.

**Cost.** Saving a reply takes 90–110 ms after the client has its answer. The next turn isn't delayed: the time a later turn spends outside prefill and decode is 145 ms with the flag on and 156 ms with it off. In the replay, where the next request comes at once, turns after replies of under 64 tokens don't get slower either, so there is no minimum length. A waiting conversation holds one more checkpoint in RAM (180–530 MB) as long as there is room.

## 9. Side finding: tool calls are escaped in the prompt

`json_string` in `serve/tool_codec.rs` writes `<`, `>`, `&`, `'` and all non-ASCII characters in tool calls and tool declarations as `\u003c`-style escapes, after Jinja's HTML-safe `tojson`. Chat templates are normally rendered by `transformers`, which replaces that filter because it escapes HTML characters ([`chat_template_utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/utils/chat_template_utils.py), read 2026-12-24: `json.dumps(x, ensure_ascii=False, …)`). The GGUF's template also passes `sort_keys`, which only that version accepts. So `serve` most likely shows the model a format it wasn't trained on.

The model mostly writes these characters plainly (section 4), but once its history shows escapes, it starts to copy them, and in one recorded session it was confused by its own mangled heredoc. With `--reply-checkpoint` the replies in the history are already plain; the tool declarations aren't. Writing both plainly for everyone is a separate, lossy change that needs its own A/B.

## 10. Landing

**Landed 2026-12-24 as `15de8f9`, off in the binary.** In the shared binary since 13:46, together with the engine review's fixes: parity 9/9 identical, all 7 scenarios of the gate pass.

**On in `coding-server.sh` since 2026-12-24 13:47.** `INKSPREN__REPLY_CHECKPOINT=false` turns it off. Builds from before `15de8f9` refuse to start with the setting, so the launcher looks into the binary and leaves it out for them. The Pokémon server doesn't use it.

**For benchmarks:** everything that starts `coding-server.sh` (`bench/pi_task.sh`, `bench/sota/`) now runs with it. To compare with runs from before, set `INKSPREN__REPLY_CHECKPOINT=false`; `bench/polyglot_screen.sh` does.

## 11. Check on the harder tasks (2026-12-24: passed, both stay on)

**Why:** section 8 used only tasks that are always solved. The plain-character test (`TOOL_JSON.md`), which shows the model its replies in the same plain form, solved 23 of 38 harder tasks against 27 expected. That can be chance, but reply reuse should be checked there too.

**Run:** the 38 tasks of `bench/panel_hard.toml`, two attempts each, 245 W, with today's defaults for coding: shared binary `15de8f9`, reply reuse on, finish check on. Label `hardnow`, about 3 h:

```bash
FINISH=1 INKSPREN__REPLY_CHECKPOINT=true LABEL=hardnow bench/polyglot_screen.sh 200 2
```

Compared with the 76 screening attempts: old binary, both off, 54 of 76 solved. Two equal setups typically differ by about 5 passes here.

| Solved of 76 | Meaning |
|---|---|
| 50 or more | No sign of harm: keep both on. These runs become the baseline for later changes. |
| 45 to 49 | Unclear: run the old setup again side by side before deciding. |
| 44 or fewer | Recommend to the user to switch reply reuse off until it's clear which part does it. |

It can't tell the two changes apart, and it can't show a gain of fewer than about 10 passes.

**Result (18:57–21:57, `bench/replyckpt/hardnow_report.py`): 51 of 76, so both stay on.** These runs are the baseline for later changes.

| | Before (screening) | Today's setup |
|---|---|---|
| Solved | 54 of 76 | 51 of 76 |
| – group `solved` / `sometimes` / `never` | 42/42, 12/24, 0/10 | 40/42, 9/24, 2/10 |
| Time | 171 min | 171 min |
| Solved per hour | 18.9 | 17.9 |
| Tokens written | 570,000 | 572,000 |
| Requests | 652 | 735 |
| Reading prompts | 17 min | 10 min |

- **The difference of 3 is within chance** (about 5 between equal setups). The groups were picked by the old attempts, so `solved` can only fall and `never` can only rise.
- **No gain here either.** Reply reuse saved 7 minutes of reading, and the finish check's extra requests used them up. The 19 tasks solved all four times took 1.14 times as long (1.02 to 1.28).
- **The finish check earned its place on Terminal-Bench** (15 of 18 against 12, `docs/workloads/FAILED_RUNS.md`), where results can be checked by running them. On these exercises with hidden tests it shows no benefit.

## 12. Follow-up turns in one piece (built and tested 2026-12-24: all bars met, small gain, landed 2026-12-25 as `9b8c9f6`)

**What the saved logs show** (`bench/micro/prefill_ceiling.py` and the serve logs of the flag-on runs):

- With reply reuse on, 331 of 457 later turns were still prefilled in two pieces: up to the save point near the prompt end (a multiple of 256 tokens), then the 0–255 tokens after it.
- A piece costs about 0.3–0.4 s however short it is. Saving the state costs another 0.1 s.
- That adds about 0.35 s to each of those turns, an estimated 2–4 % of the model's time in agent runs. (The test below measured 0.6–1.4 %.)

**The idea:** a turn that continues from a reply's checkpoint normally leaves one of its own, and the next turn starts there. Its prompt-end checkpoint is only the fallback for a reply that isn't kept or that the client changes. So it doesn't need one on every turn.

**What was built** (worktree `inkspren-onepiece/`, branch `one-piece-turns` on `15de8f9`, uncommitted; diff in `bench/results/onepiece/`): such a turn skips its prompt-end checkpoint and is prefilled in one piece, unless

- the last saved prompt end would be more than 8,192 tokens behind (`INK_PROMPT_END_EVERY`; 0 = as today),
- the turn reads more than 4,096 new tokens, or
- a prefix shared with other conversations isn't saved yet.

It only applies with `--reply-checkpoint`. The game doesn't use that, so nothing changes there. The output can change slightly, as with any other prefill width. The unit tests pass, three of them new.

**Fixed after Carbon's review (21:28, before any GPU run):** when the cache is full, a conversation's outdated prompt end should go first. With turns in one piece it no longer counted as outdated, because a later reply rather than a later prompt end had replaced it.

**Test:** `bench/replyckpt/onepiece.sh`, about 65 min, GPU job `onepiece`. It uses the binaries of section 13 with `INK_LATE_CAPTURE=0`. Same program with 0 against 8,192 on the recorded sessions of section 7, plus all closed-loop scenarios. Bars, set before the run: every scenario works; prefill of these turns at least 20 % less in both replays; NLL no worse than the noise arm of section 7, and a different greedy choice in at most 2.5 % of tokens.

**Result (22:05–23:11, log `bench/results/gpu/20261224-220521-onepiece.log`): all bars met.**

| | `reverse` (43 turns) | `full` (59 turns) |
|---|---|---|
| Turns now read in one piece | 18 | 24 |
| Their prefill (bar −20 %) | 0.743 → 0.569 s (−23 %) | 0.758 → 0.557 s (−27 %) |
| Whole session | −1.4 % | −0.6 % |
| NLL per token (noise arm: +0.0057 [+0.0036, +0.0075]) | +0.0042 [+0.0025, +0.0060] | −0.0001 [−0.0008, +0.0006] |
| Greedy choice differs (bar 2.5 %) | 1.5 % | 1.0 % |

- **Works:** all seven closed-loop scenarios ok. (Corrected 2026-12-25: `ram` and `tight` compared the flag with itself in this run; repeated with the flag really off, both ok. See `ENGINE_REVIEW.md`, "All four changes together".)
- **The gain is smaller than estimated:** fewer turns qualify (4 of 10), and each saves 0.17–0.20 s instead of 0.35 s, because a longer single piece costs more than the first of two.
- **Decision waits for section 13,** which aims at the same time on every turn. If that passes, this one adds little; if not, this one is worth landing.

## 13. Saving the prompt end in passing (built 2026-12-24, test queued)

Section 12 leaves out most prompt-end checkpoints, but only with reply reuse. This change keeps them all and removes the stop itself, so it also helps the game and the first turn of a conversation.

**What a short read costs** (saved logs of `hardnow`): 13 tokens 176 ms, 47: 259, 117: 325, 224: 387, 512: 447, 1,024: 667, 2,048: 1,364. That is about 200 ms fixed plus 0.45 ms per token. The 0–255 tokens after the save point pay the fixed part a second time.

**How it works:** the prefill runs past the save point, and what later rows overwrite is copied to host memory on the way:

- the inputs of the K, V, attention and MoE convolutions at the three rows before the save point, for all 48 slots;
- each sliding slot's ring of 1,024 rows, after committing only the rows before the save point.

Token ids and full KV4 pages never change once written, so they are read afterwards. No kernel is new or changed.

**When it applies:** KV4 sparse with FP16 sliding rings (both servers' default), save point at 1,024 or later and at least 16 rows into the chunk, no images, no drafter. Otherwise the prefill stops as before. `INK_LATE_CAPTURE=0` switches it off. It keeps ~164 MiB of page-locked host memory once used.

**What it could earn** [estimate]: ~0.32 s per request. That is about 5 % of the model's time in the Pokémon game, where reading takes 28–45 % of it, and about 2 % in coding runs, partly the same gain as section 12.

**State:** same worktree and branch as section 12, uncommitted; diff, new files and binaries (built 21:31, with the fixes below) in `bench/results/latecap/`. 230 unit tests pass. Nothing has run on the GPU yet.

**Carbon's review of the design** (2026-12-24, `bench/results/latecap/carbon-answer.md`), all followed:

- **A real fault, fixed:** the save point stayed armed if a prefill didn't use it up. With two requests at once, or after a cancelled one, a state could have been saved with another conversation's sliding window in it, or the copy could have read past its buffer. The save point now holds for one prefill call only, and only if at least 16 rows of that call come before it.
- **Gaps in the GPU test, closed:** 10 cases now, including prompts over 8K (page selection active), pages spilled to RAM, narrow chunks, starts off the page grid, an interleaved request and a cancelled one. The page sketches are compared too, and the test runs with both page scorers.
- **Gaps in the closed-loop test, closed:** `promptstore` (saved in passing, written to disk, read by a restarted server) and `pair` (two conversations at once).

**Its idea for the ~200 ms fixed part, not built:** about 159 ms of it is copying the six expert banks from RAM. Two or three of those banks could stay in spare VRAM, given back when KV needs the room, and the copies could start earlier and from 16 rows instead of 128. Carbon estimates 80–125 ms per read; by my count that is ~0.7 % of coding time and ~1.5 % of the game. Banks in VRAM also speed up writing: +11 % with two of them, measured the same evening. That became its own change, a larger expert cache in spare VRAM: [`EXPERT_ANNEX.md`](EXPERT_ANNEX.md).

**First run, 2026-12-25 09:24: stopped after 9 s by its first check.** With and without the copy, the answer and the end state were bit-identical, but the saved state changed when other text followed the save point. Two explanations: later text leaks into the state (a fault), or rounding, because the kernels group the rows of a whole chunk, later ones included. Then today's program would do the same. The check couldn't tell them apart, so it now does (built 09:27, queued again as `latecap`):

- rows before the save point that are still there at the end of the prompt must equal the copy bit for bit;
- another tail must change these rows exactly as much as it does in today's program, without any copy;
- no single vector may change more than twice as much as the worst one between two stopped prefills. A leak would show as a few vectors that are completely different.

This replaces "doesn't depend on later text" in the first bar below. The bar was changed after a failed run; if one of the three fails, the change is dropped.

**Second run, 2026-12-25 11:23: the three checks passed in the first seven of ten cases, then case 8 stopped with an error of the test itself.** It asked for a save point at row 4,416, but save points lie on multiples of 128, so the engine refused it, as it should. Corrected to 4,480, bars unchanged, started again (`bench/results/latecap/rebuild_and_queue.sh`). In all seven, rows before the save point equal the copy bit for bit, and another tail changes exactly as many vectors as in today's program (e.g. 95.2 % of them, worst 1.82, both ways): it was rounding, not a leak.

**Third run, 2026-12-25 11:28: nine of ten cases passed, the tenth failed the third check. Dropped by the rule above, unless the user decides otherwise.** Case 10 (save point 8,448, most pages in RAM): one vector changes by 0.93 with another tail, and the bar was twice the worst change between two stopped prefills, which was exactly 0 there.
- **What speaks for a faulty yardstick, not a fault:** the two stopped prefills came out bit-identical in this case only, so any change at all would have failed. Today's program changes the same 28.5 % of the vectors with the same worst case (0.93, 163 vectors over 0.5), and the first two checks passed.
- **Why it is dropped all the same:** the bar had already been changed once after a failed run, and the rule for a second failure was set before this one.
- **Never reached:** the k-means scorer, the closed-loop scenarios, speed and quality. What it would earn is still an estimate.
- **What takes its place:** section 12 (follow-up turns in one piece), which met all its bars; smaller gain, landed on 2026-12-25.

**Test:** `bench/replyckpt/latecap.sh`, about 80 min, GPU job `latecap`. Bars, set before the run:

- **Exactness:** the answer with and without the copy is bit-identical, the saved state doesn't depend on later text, and it is as close to a stopped prefill's state as two stopped ones are to each other (`cache/late_tests.rs`).
- **Works:** every closed-loop scenario ok.
- **Speed:** at least 0.25 s less prefill and saving per turn, and at least 80 % of these turns saved in passing.
- **Quality:** turns resumed from such states, with reply reuse off as in the game: NLL no worse than the noise arm of section 7, different greedy choice in at most 2.5 % of tokens.
