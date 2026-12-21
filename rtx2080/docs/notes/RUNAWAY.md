# Runaway detection

Claude-Opus-Inkling-Runaway, 2026-12-05, 06 and 08. Code: `bench/runaway.py` (detector, streaming client, offline replay),
`bench/runaway_corpus.py` (rebuilds streams from serve logs), `bench/runaway_labels.json` (the labelled runaways).

## Summary

- **Problem.** Upstream's loop check (`_detect_verbatim_loop` in `inkspren/benchmarks/engine/run_eval_suites.py`)
  only sees *verbatim* repeats. Q7 and Q8 ran into runaways that weren't verbatim: template lines with changing
  fillers, counting, and long copies of the prompt. Q7's MRCR items 0280 and 0231 ran to 748K and 990K tokens
  (a crash at 1.05M positions, an OOM kill at 1.45M); five Q8 items thought until the 32K cap.
- **Detector.** Four rules on the streamed text (thinking and answer): `loop` (upstream's check, unchanged),
  `count`, `lines` and `copy`. About 12 µs per token on the CPU; the prompt index takes 0.9 s and ~4 MiB for a
  2.2M-character prompt.
- **Offline replay** over every saved eval stream (112 requests from Q1, Q2, Q6, Q7, Q8, Q9):
  **13 of 13 runaways stopped, 0 of 62 passing items touched**, 1 of 37 failed-or-capped items stopped (it failed
  anyway). Seven of the ten non-verbatim runaways stop 900–3,400 tokens after onset; three Q8 items stop late
  (below).
- **Eval client.** `bench/evals.py` uses it by default since 2026-12-05 (`stop_reason` `runaway_abort`, the rule in
  `notes` and `metrics.runaway`, `runaway_stop: runaway-v2` in the row's config; rows from before 2026-12-06 02:00
  say `runaway-v1`). `--no-runaway-stop` gives upstream's client.
- **Serve.** `serve --runaway-stop` (off by default) does the same inside the engine, on branch `runaway-stop`
  (not in the shared binary). It matches the Python on all 112 streams, ends a runaway like `max_tokens`, and
  keeps parity 9/9.
- **Live checks:** Q9's MRCR 0384 ran away again (2026-12-06); the eval client and serve each stopped it at
  7.5K tokens (158 s instead of ~15 min to the cap). In Benchmarks' full-scan A/B (2026-12-05) the client stopped
  MRCR 0213 at 9,783 tokens (`lines`, a request list).
- **Known false stop (Q17/Q18, 2026-12-06):** on MRCR chats of 72K-88K tokens the model lists every user turn in
  its thinking, and `lines` cut that listing. Q18 reran the 5 cut KV4-sparse runs without the stop: 0218 passes
  (1.000), the other 4 fail or hit the cap. See "Limits".
- **v3 (2026-12-08, opt-in: `INK_RUNAWAY_VERSION=v3`; v2 stays the default):** `lines` and `copy` also check
  whether the model is still moving forward through the prompt. Over all 175 saved streams: **18 of 19 runaways
  stopped (v2: 18), 0 of 73 passing items (v2: 1, MRCR 0218), 0 of 83 other items (v2: 9)**; the short corpus is
  unchanged at 13/13 and 0/62. It stops the long-chat runaways later than v2 (5.5K-10K tokens instead of 2-3K).
  See "v3: prompt progress".
- **Answer forcing** (end the thinking and let the model answer instead of returning nothing): a serve-side plan,
  not built. See "Answer forcing: plan".
- **Saved GPU time**, had it run then: Q7 ~1.8M tokens (~11 h), Q8 ~83K tokens (~28 min), Q9 ~30K tokens (~8 min).

## v3: prompt progress (2026-12-08)

Lever 25 (`PLAN.md`), from Gemini pack 04 (`docs/research/GEMINI_PACKS_TRIAGE.md`, "04";
`docs/research/gemini_packs/answers/04-cot-runaway-intervention-and-answer-forcing.md`, section 2). Opt-in:
`INK_RUNAWAY_VERSION=v3` for `bench/evals.py` (rows then say `runaway_stop: runaway-v3`), `--version v3` for the
replay. v2 stays the default until v3 is adopted, and the engine port (`serve --runaway-stop`) has v2 only.

**The problem.** v2's `lines` and `copy` look only at the output: a long templated list of copied lines, or a long
stretch of copied text. They can't tell a model walking through the prompt once from one going round again.

**What v3 measures.** Every output word trigram that occurs in the prompt at most 8 times is a *quote* (more often
is boilerplate, such as `write short essay`). Its *pass* is how often the model quoted that trigram before, divided
by how often the prompt holds it, so quoting all 8 places a request occurs is still the first pass. Quotes less than
64 words after the last counted one are local re-reading and don't count.

| Rule | v3 change |
|---|---|
| `lines` | v2's conditions, plus: at least 75 % of the window's quotes are third-pass quotes (a list going round a third time), or the window holds fewer than 40 quotes (a list not drawn from the prompt) |
| `copy` | v2's novelty condition, plus either a **document dump** (≥ 80 % of the window's quotes new, and ≥ 90 % of them in one region of the prompt, gaps ≤ 60 words) or **copying again** (≥ 75 % third-pass quotes) |
| `ordinal` (new) | a run of ≥ 10 consecutively numbered lines (`12.`, `Row 27`, `Chapter 12`) reaches a number above max(50, 1.5 × units + 20); units = user turns, or the largest line number in the prompt |
| `loop`, `count` | unchanged |

**Why not Gemini's design as written.** Gemini proposes a high-water mark (the furthest prompt position quoted) and
a bitset of 64-token prompt blocks; fire when the mark stalls and ≤ 12 % of recent hits land in new blocks. On our
streams that signal was weak. A list line quotes a different piece of each turn each time (the request, then the
start of the answer), so MRCR 0239's re-listing still hit ~80 % "new" blocks. And a request that occurs 8 times
makes it ambiguous which occurrence is meant. Counting passes per trigram is exact and needs no blocks. A
*second* pass also turned out to be legitimate: **0218 recounts its list once and passes**. So v3 fires on the
third pass, where Gemini's design fires on the second. Gemini's other numbers, checked:
- its 1.25 × units ordinal limit cuts LB 66ed24c5 (a passing item that numbered up to "Chapter 100?" of 63);
- its contiguous-run copy rule (≥ 600-1,200 tokens) fires on two passing LongBench answers that quote ~710 words
  of the document in one run, yet misses LB 66f2a80d, which copies line by line;
- the "6-8 quoted poems" behind Q17's two `copy` stops aren't what those streams show (below).

**Data.** All 175 saved streams (every `bench/results/evals/*.serve.err` except the smoke tests): the 112 of v2's
replay, Q17 (24, each cut at its v2 stop), Q18 (5), and 34 later ones (Q16 T1, Benchmarks' full-scan A/B, Q19's
LoopCD A/B, the 2026-12-06 live checks, short 512-token caps). Six new runaways are labelled by reading:
- Q18 0239, 0247, 0240: re-listing; 0239 numbers to 398 for 186 requests;
- Q19 KV8 0384, both arms: past the chat's 16 turns, and a recount paragraph repeating every ~865 tokens;
- Q19 0344: recounts 6 songs and copies them again until the cap.

`bench/runaway_corpus.py prompts` now also writes `<task>.meta.json` (`user_turns`) for the ordinal rule.

| Streams | Runaways stopped v2 / v3 | Passing items stopped v2 / v3 | Other (failed, capped) stopped v2 / v3 |
|---|---|---|---|
| Short corpus (Q1, Q2, Q6-Q9), 112 | 13/13 / **13/13** | 0/62 / **0/62** | 1/37 / 0/37 |
| Q17, cut at the v2 stops, 24 | — | 0/2 / 0/2 | 1/22 / 0/22 |
| Q18 (no stop), 5 | 3/3 / 3/3 | 1/1 / **0/1** | 1/1 / 0/1 |
| Later runs, 34 | 2/3 / 2/3 | 0/8 / 0/8 | 6/23 / 0/23 |

| Runaway | Pattern | Onset | v2 stops at | v3 stops at | Ran to |
|---|---|---|---|---|---|
| MRCR 0280 (Q7) | request list going round | 1,045 | `lines` 2,119 | `lines` 5,456 | 748,359 |
| MRCR 0231 (Q7) | copies the conversation | 3,695 | `copy` 4,696 | `lines` 10,049 | 990,484 |
| MRCR 0232 (Q7) | request list | 1,319 | `lines` 3,242 | `lines` 6,759 | 22,470 |
| MRCR 0223 (Q7) | request list | 514 | `lines` 2,192 | `lines` 6,806 | 67,598 |
| MRCR 0384 KV8 (Q9) | numbered past the 16 turns | 2,223 | `lines` 3,115 | `ordinal` 2,647 | 32,768 |
| MRCR 0239 (Q18) | re-lists ~37 requests, numbered to 398 | 5,636 | `lines` 2,914 | `lines` 8,332 | 12,288 |
| MRCR 0247 (Q18) | re-lists part of the chat | 3,600 | `lines` 2,189 | `lines` 6,796 | 12,288 |
| MRCR 0240 (Q18) | re-reads the same entries | 3,163 | `lines` 2,892 | `lines` 7,240 | 12,288 |
| MRCR 0384 (Q19, LoopCD on) | numbered past the 16 turns | 2,331 | `lines` 3,115 | `ordinal` 2,648 | 12,288 |
| MRCR 0384 (Q19, LoopCD off) | recount paragraph every ~865 tokens | 7,187 | `copy` 11,048 | `copy` 11,048 | 12,288 |
| MRCR 0344 (Q19, LoopCD off) | recounts and re-copies 6 songs, varied wording | 3,086 | — | — | 12,288 |
| LB 66ebd55f | `Chapter N` counting | 2,871 | `count` 4,367 | `count` 4,367 | 32,768 |
| LB 66f3a311 | `Row N: ... Exclude.` | 435 | `lines` 28,775 | `ordinal` 8,512 | 32,768 |
| LB 66f2a46d | review list, then counting | 197 | `count` 29,873 | `ordinal` 5,767 | 32,768 |
| LB 66f2a80d | copies the document | 1,041 | `copy` 4,383 | `copy` 4,383 | 32,768 |
| LB 67246d0e | telegraphic copy | 2,006 | `copy` 13,355 | `copy` 13,355 | 32,768 |
| LB 670cf52a, 66fcf8df, 66fcffd9 | verbatim loops | | `loop` | `loop`, same tokens | |

- **0218 passes under v3.** Its list recount peaks at 0.37 third-pass quotes against the 0.75 limit. The two
  first-pass runs that end by themselves (0356) or keep listing a chat of 823 turns to the cap (0255) go on too.
- **The second-pass runaways** (0239, 0247, 0240) stop 2,700-4,100 tokens after their onset, when the list goes
  round a third time.
- **The stricter option** `--set LOOP_THIRD=0.5` stops the MRCR list runaways 560-1,140 tokens earlier (0231: 4,600
  earlier). It also stops Q17's KV8 0270 at its v2 stop, the two 2026-12-06 live checks of 0384 at 7,514, and Q7
  0213, which ended by itself. Still 0 of 73 passing items. 0.75 is the default because a loop can recover (LB
  66ed24c5 did and passed), and 700 tokens cost about 13 s of decode.
- **Q17's 18 stops.** A Q17 stream ends at its v2 stop, so the replay only shows v3 doesn't stop as early as v2
  did. The window's third-pass share at the cut tells how close v3 is:
  - 15 of the 18 sit at 0.00-0.36 (first-pass listings), far from 0.75;
  - three are not first-pass listings. **KV8 0270** copies the same first three posts five times and never reaches
    posts 4-6 (0.93 in the `lines` window; v3 would likely stop it soon after the cut). **KV4-full 0247** copies
    the first cake poem in full about four times ("Wait, I need to be careful. Let me re-read") (0.71).
    **KV8 0239** is on its third or fourth full recount of the request list (0.67). The two `copy` stops are
    these re-copies, not "6-8 quoted poems". 0270 passes under KV4 sparse, so whether they would have recovered is
    unknown.
- **Missed by both:** MRCR 0344, a recount with varied wording that never forms a templated list or a low-novelty
  window. A non-verbatim cycle rule (lines repeated at least twice before make up 65 % of the last 36, while the
  quotes stall) catches it at 4,643. But it also fires on a passing item (MRCR 0360, at 3.7K tokens in both KV8
  runs) and on runs that ended by themselves, so v3 leaves it out.
- **Not kept:** v2's `copy` also stops low novelty that comes from the model repeating its own text. On the corpus
  no runaway needs it: a branch for it fired only on 0240, 300 tokens before `lines`. Verbatim repeats stay with `loop`.

**Margins.**
- `lines` / `copy` third-pass share: the only passing item that ever meets v2's `lines` or `copy` conditions is
  0218, which peaks at 0.37 against 0.75.
- `copy` document dump: 0218's quotes are 0.25 in one region, against 0.9. The two dumps reach 0.97-0.99.
- `ordinal`: closest is LB 66ed24c5 at 0.87 of its limit (100 against 114.5). It passed, but it was looping
  ("Chapter 87? ... Chapter 99?" cycling three summaries) before it recovered. Next is a passing LongBench answer
  with a 35-item list against the floor of 50 (0.70).
- Results don't depend on how the stream is cut into pieces: 4-character pieces (one token is ~4 characters, as
  live) give the same stops as 16 within 4 tokens.

**Cost (Python, i7-9700K).** The replay feeds 1.02M tokens in 16.8 s under v3 against 15.0 s under v2 (+12 %).
The prompt index now keeps where each trigram occurs: 1.7 s and 23 MiB for the largest prompt (1.95M characters,
MRCR 0231), against 1.3 s and 14 MiB before. It is built once per request; v2 uses the same index and gives the
same stops as before on all 175 streams.

**Before v3 becomes the default** (Benchmarks' call, since it changes the eval client):
- the two near cases (KV4-full 0247, KV8 0239) show where v3's line is; a rerun of Q17's KV8 and KV4-full arms
  with v3 would show whether any of the 18 is still stopped;
- the serve port (`runaway.rs`) needs v3 too, with a new cross-check, before `serve --runaway-stop` lands.

## Answer forcing: plan (serve side, not built)

Lever 25's second half: on a runaway stop or at the token cap, end the thinking and let the model answer, instead
of returning nothing. Gemini guesses 2-3 of Q8's 5 capped LongBench items could be saved; that's untested.

**The token.** The model writes `<|message_model|><|content_thinking|>...<|content_text|>answer` in one message.
`serve` already switches sections on `protocol.thinking` / `protocol.text` (`serve/mod.rs`), and the renderer
(`renderer.rs`) ends the thinking on `<|content_text|>`. So forcing the single token `<|content_text|>` is the
model's own transition. No `<|end_message|>` or new `<|message_model|>`.

**Where it goes** (branch `runaway-stop`). A decode step offers `session.pending` (sampled, not yet fed) to the
token callback, then `decode_forward` feeds it and samples the next one into `pending` (`lib.rs`, `advance_body`).
So:
1. When the stop fires (or the cap comes near, below) while the section is thinking, the callback returns "go on"
   and sets `force_text`, instead of returning `Ok(false)`.
2. After that step's forward, the serve loop sets `session.pending = Some(protocol.text)` before the next step.
   This replaces the sampled token. The model then sees `<|content_text|>` as its next input, and the decoder
   opens the text block as usual.
3. The detector is turned off for the rest of the turn, and the turn gets an answer budget.
4. Both serve loops need it: `concurrent.rs` (`Phase::Decode`) and the serial `Serial::infer` in `mod.rs`. If the
   section is already text, a stop ends the turn as it does now.

**At the cap.** To leave room for an answer, the thinking may use `max_tokens - answer_budget`; then the same
forcing happens. This changes what `max_tokens` means, so it's opt-in.

**Switches**, off by default: `--answer-forcing` and `--answer-budget N` (default 1,024: MRCR answers are 200-700+
tokens; LongBench needs ~20). Log line: `[runaway] event=answer_forced request=... reason=stop|cap gen=...`.
The reply ends with its own `stop_reason` (`end_turn`, or `max_tokens` if the answer budget runs out).

**The eval client.** It stops on its own detector first, so a forcing run uses `--no-runaway-stop` with
`--serve-arg=--runaway-stop --serve-arg=--answer-forcing`. To tell forced answers apart in the rows, the client
would read a marker: an extra field in `message_delta`, or the log line. That is a change to `bench/evals.py`,
so Benchmarks decides.

**Later options, not in the first version:**
- a wrap-up sentence inside the thinking before the token (Gemini's "I have reached my reasoning limit ...") as an
  A/B arm;
- cutting the loop tail out of the KV before answering. The global layers' 4-tap K/V convolutions mean the last
  3 tokens of conv state must be restored too.

**Checks, after a go-ahead** (all GPU through `./gpu.sh`):
1. Parity 9/9 with the switches on (nothing runs away in the parity prompts, so the output must stay bit-identical)
   and off.
2. Live on short items first: Q9 KV8 0384 (8.8K prompt, stops at ~2.6K under v3) and Q18 0239, 0247, 0240 (78-88K;
   ~10 min each to the cap in Q18). Score the forced answers.
3. Then Q8's 5 capped LongBench items (338-481K prompt tokens; 21-27 min each in Q8 with 32K of decode, about half
   that with an early stop). Gemini's 2-3 of 5 is the claim to test.

This needs the v3 port in `runaway.rs` first (or runs with v2's serve stop), and the user's go-ahead for engine
work and GPU time.

## What the detector measures (v2)

- **Words**: runs of letters and digits, case- and width-folded, curly quotes and dashes straightened; each CJK
  character is one word; ~60 function words ("a", "the", "his", ...) are dropped. Literal `\uXXXX` escapes in the
  prompt are decoded (some LongBench prompts are JSON-escaped). Dropping function words makes "telegraphic" copies
  (`Melissa told Aiden never read`) match the prompt.
- **Coverage**: a word is covered when it lies in a run of 3 consecutive words that also occurs in the prompt or
  earlier in the output. *Novelty* = the uncovered fraction. Two tracks: digits kept (for `copy`, so math working
  with new numbers stays novel) and digit runs folded to `0` (for `lines`, so `Row 27:` matches `Row 28:`).

| Rule | Fires when | Catches |
|---|---|---|
| `loop` | upstream's verbatim check (a unit repeated back to back) | plain loops |
| `count` | the tail, every digit run folded to `0`, is periodic over ≥ 4,000 characters | `Chapter 3368 ... Chapter 3369 ...`, `1973,1974,1975,...` |
| `lines` | the lines in the last 1,200 words: ≥ 40 lines, ≥ 90 % of their words in copied lines (≥ 75 % covered), ≥ 5 % covered only by earlier output, ≥ 85 % in templated lines (6-character prefix or suffix shared by ≥ 5 distinct lines) | `- User: "write a X about Y" -> ...`, `Row 27: ... Exclude.` |
| `copy` | novelty over the last 2,000 words ≤ 0.06 | copying the document, often telegraphically |

Checks run every 96 characters (upstream's interval); `lines` checks at each newline.

## Data

`bench/runaway_corpus.py dump` rebuilds each request's stream from the `serve --serve-log-tokens` logs in
`bench/results/evals/` and attaches its eval row; progress lines (`gen=N`) map characters to tokens.

| Log | Eval | Passing | Failed or capped | Runaways |
|---|---|---|---|---|
| `eval_aime_2025_iq2_xxs_kv8` | Q1 | 28 | 2 | 0 |
| `eval_longbench_v2_iq2_xxs_kv4` (+ `_s7`, `_s11`) | Q2, Q6 | 15 | 8 | 3 (`loop_abort`) |
| `eval_longbench_v2_iq2_xxs_kv4_t322k-600k` | Q8 | 13 | 16 | 5 (32K cap) |
| `eval_mrcr_v2_iq2_xxs_kv4` | Q7 | 0 | 2 | 4 |
| `eval_mrcr_v2_iq2_xxs_kv{4,8}_t8k-24k-cap32k` | Q9 | 6 | 9 | 1 (32K cap) |

- **Runaways** (13) were labelled by reading each stream; the label holds the pattern and where it starts
  (`bench/runaway_labels.json`).
- **Healthy** = every passing item (62). It includes long AIME working (up to 39K tokens), LongBench answers that
  quote the document, and Q8-015, which copies a gene-ontology table from the prompt verbatim.
- **Gray** = failed or capped but not a runaway (37): wrong answers, short MRCR misses, AIME-15 at its 64K cap.
- Not covered: code, and game outputs (the game logs don't keep the token stream).

## Results (defaults, `runaway-v2`)

Tokens are output tokens (thinking + answer) when the rule fires; onset is where the label says the runaway starts.

| Item | Eval | Pattern | Rule | Stops at | Onset | Ran to |
|---|---|---|---|---|---|---|
| MRCR 0280 | Q7 | `- User: "write a ..."` list of the conversation | `lines` | 2,119 | 1,045 | 748,359 (crash) |
| MRCR 0231 | Q7 | copies the conversation | `copy` | 4,696 | 3,695 | 990,484 (OOM kill) |
| MRCR 0232 | Q7 | request list | `lines` | 3,242 | 1,319 | 22,470 (`loop_abort`) |
| MRCR 0223 | Q7 | request list | `lines` | 2,192 | 514 | 67,598 (`loop_abort`) |
| MRCR 0384 KV8 | Q9 | request list | `lines` | 3,115 | 2,223 | 32,768 (cap) |
| LB 66ebd55f | Q8 | `Chapter N ...` table of contents | `count` | 4,367 | 2,871 | 32,768 (cap) |
| LB 66f2a80d | Q8 | copies the document | `copy` | 4,383 | 1,041 | 32,768 (cap) |
| LB 67246d0e | Q8 | telegraphic copy | `copy` | 13,355 | 2,006 | 32,768 (cap) |
| LB 66f3a311 | Q8 | `Row N: ... Exclude.` one row at a time | `lines` | 28,775 | 435 | 32,768 (cap) |
| LB 66f2a46d | Q8 | review list with mangled IDs, then counting | `count` | 29,873 | 197 | 32,768 (cap) |
| LB 670cf52a | Q2 | telegraphic copy | `loop` | 12,339 | 509 | 12,348 (`loop_abort`) |
| LB 66fcf8df | Q2 | letter-by-letter checking | `loop` | 27,779 | — | 27,787 (`loop_abort`) |
| LB 66fcffd9 seed 11 | Q6 | short loop | `loop` | 1,386 | 1,325 | 1,404 (`loop_abort`) |

- **False positives**: none among the 62 passing items. Among the gray items, MRCR 0213 (Q7, failed, ended by
  itself at 6,661 tokens) is stopped at 4,899 by `copy`: it was copying the conversation too.
- **Margins** (how close the healthy set comes):
  - `copy`: lowest healthy novelty 0.087 (Q8-013, an answer quoting the document) against the 0.06 limit.
  - `lines`: the closest healthy stream (Q8-015's verbatim table) reaches 0.86 of the joint limits. The self-only
    share is what keeps such tables out: passing items that copy a table from the prompt reach at most 0.01, the
    runaway lists 0.07–0.30; the limit is 0.05. Without it, Q8-015 fires (and the gray Q8-019).
  - `count`: Q8-032 (a passing item that recites a 50-chapter cycle, then recovers) fires at a 1,500-character span
    and is clear at 2,500; the limit is 4,000. AIME-14 (gray) also clears it.

## Changes

- **`runaway-v2` (2026-12-06):** `LINES_SELF` 0.10 → 0.05. The first replay built MRCR prompts by joining the
  messages with nothing between them (as `evals.py`'s token counter does), while the client joins them with
  newlines. With the client's text the prompt covers more of a request list, the self-only share of MRCR 0280
  drops to 0.07–0.10, and v1 stopped it only at 27,047 tokens, not 3,159. The same happened live: v1 stopped
  0213's full-scan run at 9,783 tokens, where v2 would stop at 3,847 (and 0255, run without the stop, at 3,914
  instead of its 12,288 cap). `bench/runaway_corpus.py prompts` now writes the client's text, and every number
  here is from that. Nothing else changed: 13/13, 0/62, and the live Q9 stream stops at the same token.

## Limits

- Telegraphic copies are slow to catch (LB 67246d0e at 13K) or missed (LB 670cf52a; upstream's loop check caught
  it at 12K).
- Two Q8 runaways are caught only near the 32K cap: checking table rows one by one with varied wording (66f3a311),
  and reviewing a list whose IDs the model mangles (66f2a46d). Both look like slow, legitimate work for a long time.
- The healthy set has no code and no game outputs; long code that repeats a template (tables, test cases) could
  trip `lines` or `count`. The eval client is the only user so far, so this matters only for the serve-side stop.
- **Long chats (Q17/Q18, 2026-12-06).** On MRCR chats of 72K-88K tokens the model often lists every user turn
  in its thinking (150-200 lines). `lines` sees a long, templated, copied list and stops it: 18 of 24 Q17 runs
  (16 `lines`, 2 `copy`). Q18 reran the 5 KV4-sparse runs it cut, without the stop: **0218 passes** (1.000 after
  9,683 tokens; cut at 2,111), 0356 answers wrong, 0239 and 0247 list the chat a second time until the 12,288 cap,
  and 0240 re-reads entries until the cap. Offline replay of the Q18 streams agrees (0218 at 2,117) and shows the
  threshold isn't the cause: v1's `LINES_SELF` 0.10 also cuts 0218, at 3,226. The self-only share (0.09-0.36)
  comes from the list's own scaffolding words ("user asks for"), not from repeats. Fix idea, not built: count
  prompt trigrams already emitted earlier, so a first pass through the chat goes on and only a second pass (or
  re-reading) stops; or a much longer window. Needs a replay over the Q17/Q18 streams before `serve --runaway-stop`
  lands. Traces: `bench/results/evals/eval_mrcr_v2_iq2_xxs_kv4_t2b-kv4{,-nostop}.serve.err`; write-up in
  `docs/research/LONGCTX_RECALL_RESEARCH.md`, section 7. **v3 (2026-12-08) is that fix:** see "v3: prompt progress".
- The rules stop the request. Ending the thinking and forcing an answer instead might rescue some items; that is a
  lossy change and would need `bench/evals.py` runs (plan: "Answer forcing: plan").

## Serve-side stop (`serve --runaway-stop`, off by default)

Engine branch `runaway-stop` in the worktree `inkspren-runaway/`, on `cuda-2080` @ `545817d`; uncommitted, not in
the shared binary. Built there (`inkspren-runaway/target/release/inkspren`) and checked on the GPU, 2026-12-06.

- **Code:** `crates/inkspren-gpu/src/serve/runaway.rs` is a port of `bench/runaway.py` (same rules and thresholds,
  `runaway-v2`). `concurrent.rs` (the default serve loop) and `mod.rs` (`--active-requests 1`) feed it every
  thinking and text token; tool-call bodies are skipped. `quantum::decode`'s token callback now says whether to go
  on, so a hit ends the turn after that token, exactly the way `max_tokens` does.
- **What a client sees:** `stop_reason: "max_tokens"` with fewer output tokens than it asked for. A new stop reason
  would have been clearer, but the game's client rejects unknown ones (`llm/service.py` accepts only `end_turn`,
  `tool_use`, `max_tokens` and `stop_sequence`).
- **Log:** `[runaway] event=armed request=... prompt_tokens=... index_ms=...` when decoding starts (the prompt
  index is built from the whole rendered prompt: system prompt, template and tools included), and
  `[runaway] event=stop request=... rule=... gen=... chars=... words=... detail=...` on a hit.
- **Switches:** `--runaway-stop`, `INKSPREN__RUNAWAY_STOP=true` or `runaway_stop` in the config file. With
  `bench/evals.py`: `--serve-arg=--runaway-stop`.
- **Same answers as the Python:** the ignored test `serve::runaway::tests::matches_python_replay` feeds all 112
  corpus streams to the port: 112/112 give the same rule at the same character and word count as `bench/runaway.py`
  (`bench/runaway.py cases ... --out DIR`, then `INK_TEST_RUNAWAY_CASES=DIR/cases.json`). It takes 1.4 s for
  ~40 MB of text. Seven unit tests cover the rules, folding and split UTF-8. Rechecked after the v2 change: 112/112.
- **Cost:** building the prompt index took 42 ms for a 48K-token prompt (0.7 ms for 8.8K); the per-token check
  didn't move decode speed (parity timings below).
- **Before turning it on for the game:** game outputs aren't in the healthy set (the game logs keep no token
  stream), and the game's prompts hold earlier turns, so long answers that repeat earlier ones count as copies.
  Replay a logged game session with `--serve-log-tokens` first.

## GPU check (2026-12-06, `bench/micro/runaway_check.sh`, 14 min)

The item: Q9's KV8 runaway, MRCR 0384 (8,781 prompt tokens). In Q9 it listed the conversation's requests until the
32,768-token cap (15 min of decode). On today's binary its output differs from Q9's after 243 characters, but it
runs away again, this time by copying the conversation.

| Run | Binary | Stopped by | Rule | Stopped at | Wall |
|---|---|---|---|---|---|
| 1. eval client stop | shared (`545817d`) | `bench/evals.py` (`runaway_abort`) | `copy` | 7,516 tokens | 158 s |
| 2. serve stop, client stop off | `runaway-stop` | serve (`[runaway] event=stop`), client sees `max_tokens` | `copy` | 7,518 tokens | 158 s |

- Both stopped at the same place (33,425 characters, 3,405 words), so serve and client see the same text. In run 2
  serve retired the request as `complete` with 7,518 tokens and the client got a normal reply with
  `stop_reason: max_tokens`.
- When the client hangs up, serve cancels the request (`outcome=cancelled`; seen in the Q2 and Q7 logs after
  upstream's `loop_abort`). In run 1 the eval tool shut serve down right after, as it does after a suite's last task.
- **Parity:** the shared binary, then the `runaway-stop` binary with `INKSPREN__RUNAWAY_STOP=true`, back to back
  (`runaway-base-1206`, `runaway-on-1206`): **9/9 identical**. Nothing fired; every request logged `event=armed`.
- After the check, two changes, not rerun on the GPU: the stop line is now printed after that step's token log, so
  it can't land inside the logged text (`bench/runaway_corpus.py` also skips `[runaway]` lines), and `runaway-v2`
  lowers one threshold. Replayed under v2, the live Q9 stream stops at the same token (`copy`, 7,514).

## Reproduce

```bash
python3 bench/runaway_corpus.py dump bench/results/evals/eval_{aime_2025_iq2_xxs_kv8,longbench_v2_iq2_xxs_kv4,longbench_v2_iq2_xxs_kv4_s7,longbench_v2_iq2_xxs_kv4_s11,longbench_v2_iq2_xxs_kv4_t322k-600k,mrcr_v2_iq2_xxs_kv4,mrcr_v2_iq2_xxs_kv4_t8k-24k-cap32k,mrcr_v2_iq2_xxs_kv8_t8k-24k-cap32k}.serve.err --out /tmp/runaway/corpus
```

```bash
python3 bench/runaway_corpus.py prompts /tmp/runaway/corpus --out /tmp/runaway/prompts
```

```bash
python3 bench/runaway.py replay /tmp/runaway/corpus --prompts /tmp/runaway/prompts --labels bench/runaway_labels.json
```

The replay takes ~40 s. `--only SUBSTR`, `--rules loop,copy`, `--set COPY_NOVELTY=0.05` and `-v` help with tuning.

v3, over every saved stream (the labels file holds all 19 runaways; the prompts step also writes `<task>.meta.json`):

```bash
python3 bench/runaway_corpus.py dump $(ls bench/results/evals/*.serve.err | grep -v smoke) --out /tmp/runaway/all
```

```bash
python3 bench/runaway_corpus.py prompts /tmp/runaway/all --out /tmp/runaway/all-prompts
```

```bash
python3 bench/runaway.py replay /tmp/runaway/all --prompts /tmp/runaway/all-prompts --labels bench/runaway_labels.json --version v3
```

`--version v2` gives v2 over the same streams (~50 s each).

The Rust port against the Python (CPU, in `inkspren-runaway/`, after `source ../toolchain/env.sh`):

```bash
python3 bench/runaway.py cases /tmp/runaway/corpus --prompts /tmp/runaway/prompts --out /tmp/runaway/cases
```

```bash
INK_TEST_RUNAWAY_CASES=/tmp/runaway/cases/cases.json cargo test --release --no-default-features --features cuda,iq3,q4,serve -p inkspren-gpu --lib serve::runaway -- --include-ignored
```

The GPU check: `GPU_WHO=<you> ./gpu.sh run runaway-check -- bench/micro/runaway_check.sh`.

## Engine work (Neon, 2026-12-10)

`Antigravity-Gemini-4-Neon-Inkling-RunawayEngine` ported detector v3 and implemented opt-in answer forcing in `inkspren-runaway/` (branch `runaway-stop`), leaving all changes uncommitted and without touching `inkspren/target/release` or `bench/{evals,parity,runaway}.py`.

### Rebase and backup

- Before editing, saved the `545817d` diff and `runaway.rs` to `bench/results/runaway-engine/before/` (`runaway-stop.diff`, `runaway.rs`, `state.txt`).
- Rebased the uncommitted `runaway-stop` changes onto `cuda-2080` (`b48fabd`, which enables flash SWA prefill by default) with zero file conflicts.

### What changed, file by file (`inkspren-runaway/`)

- `crates/inkspren-core/src/runtime.rs`, `crates/inkspren-core/src/lib.rs`: replaced `ConcurrencyOptions.runaway_stop: bool` with `RunawayStop` (`Off`, `V2`, `V3`, default `Off`), and added `answer_forcing: bool` (default `false`) and `answer_budget: usize` (default `1024`).
- `src/cli/startup.rs`, `src/cli/mod.rs`, `src/cli/tests.rs`, `docs/cli.md`: added `RunawayStopArg` (`--runaway-stop off|v2|v3`, default `off`), `--answer-forcing`, and `--answer-budget N` (`1..=1_048_576`, default `1024`), wired them through `COMMAND_SETTINGS`/`SETTING_FIELDS`/`ignored`/`startup_options`, documented them, and added `runaway_stop_and_answer_forcing_flags_parse_and_validate`.
- `crates/inkspren-gpu/src/serve/runaway.rs`:
  - Added `Version::{V2, V3}`, `Occurrences` (`One`, `Many`, `Overflow` above `QUOTE_MAXOCC = 8`) in `PromptIndex`, and `match_ord` (`_ORD` / `_ORD_LINE` parity, `units` computed from `user_turns` and prompt ordinal lines).
  - Ported v3 `Detector::quote` (per-occurrence pass tracking, `QUOTE_RECENT = 64`, `RUN_GAP = 8`, `RUN_JUMP = 40`), `check_ordinal` (`ORD_MIN = 50`, `ORD_FACTOR = 1.5`, `ORD_SLACK = 20`, `ORD_STREAK = 10`), v3 `lines` gating (`LINES_QUOTES_MIN = 40`, `LOOP_THIRD = 0.75`), and v3 `copy` gating (`COPY_NEW = 0.8`, `COPY_CONC = 0.9`, `COPY_MERGE = 60`, `LOOP_THIRD = 0.75`).
  - Added 4 v3 unit tests and updated `matches_python_replay` to accept optional `version` and `user_turns` fields while staying backward-compatible with `bench/runaway.py cases`.
- `crates/inkspren-gpu/src/serve/concurrent.rs`, `crates/inkspren-gpu/src/serve/mod.rs`:
  - Added shared helpers (`runaway_version`, `user_turn_count`, `prompt_text_from_tokens` inserting `\n` on `protocol.end_message`).
  - Updated `Phase::Decode` in `concurrent.rs` (and `Scheduler::grow_charge` via `effective_max`) and converted `Serial::infer` in `mod.rs` to an `advance_decode` loop so both paths support `v2`/`v3` arming (`[runaway] event=armed ... rules=... user_turns=... units=...`) and `--answer-forcing`.
  - On a hit while in thinking (`reason=stop`) or when thinking reaches `max_tokens - answer_budget - 1` (`reason=cap`), sets `session.pending = Some(protocol.text)` and `session.engine.set_tokens(session.pos, &[protocol.text])`, disables the detector, caps `effective_max` to `(gen + 1 + answer_budget).min(max_tokens)`, and logs `[runaway] event=answer_forced request=... reason=stop|cap gen=... budget=...`.
- `crates/inkspren-gpu/src/serve/tool_codec.rs`: added `forced_text_token_switches_directly_from_thinking_to_text` verifying direct `Frame::Thinking` → `Frame::Text` transition on `<|content_text|>`.

### Replay agreement (Python vs Rust)

- Dumped all non-smoke saved eval streams (`bench/runaway_corpus.py dump` + `prompts`): **305 streams** across **110 tasks**.
- Generated v2 and v3 reference case files via `bench/results/runaway-engine/gen_cases.py` and ran `serve::runaway::tests::matches_python_replay`:
  - `runaway-v2`: **305 cases, 0 differ** (52 hits; `2.89 s`).
  - `runaway-v3`: **305 cases, 0 differ** (29 hits; `3.11 s`).
  - `bench/runaway.py cases` compatibility check on the 3 dumped Q18 live streams: **3 cases, 0 differ** (`0.04 s`).

### Gates (CPU tests & parity)

All CPU tests ran after the final edit:
- `cargo test --release -p inkspren-core --lib`: **55 passed, 0 failed** (1 ignored).
- `cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib`: **116 passed, 0 failed** (23 ignored).
- `cargo test --release --no-default-features --features cuda,iq3,q4,serve -p inkspren-gpu --lib`: **186 passed, 0 failed** (28 ignored).
- `cargo test --release --no-default-features --features cuda,iq3,q4,serve -p inkspren --bin inkspren cli::tests`: **11 passed, 2 failed** (the 2 known CUDA `multistream` failures noted in `AGENTS.md`).
- Parity (`bench/parity.py run --spill`):
  - `runaway-v3-off-1210` vs `land-swadef-1208`: 7/9 identical + 2 `SETUP` from free VRAM (`kv4/lbv2_66f78...` width `[896] -> [1024]`, `kv4-spill/lbv2_66f59...` cold banks `[19, 20, 21, 23] -> [20, 21, 22, 23]`).
  - Back-to-back against the shared binary `shared-1210` (`inkspren/target/release/inkspren` @ `b48fabd`):
    - `shared-1210` vs `runaway-v3-off-1210`: **9/9 identical**.
    - `shared-1210` vs `runaway-v3-on-1210` (`INKSPREN__RUNAWAY_STOP=v3 INKSPREN__ANSWER_FORCING=true`): **9/9 identical**; all 12 requests logged `event=armed ... rules=runaway-v3` (48K prompt indexed in `4.2 ms`), 0 stops, 0 forced answers.

### GPU checks (~30 min total via `./gpu.sh run`)

| Check / Item | Setup | Outcome | Output / `[runaway]` events |
|---|---|---|---|
| MRCR `0384` (8.8K, KV8, cap 32K) — 3 arms | client v3 (`runaway-v3-client-1210`), serve v3 (`runaway-v3-serve-1210`), serve v3 + forcing (`runaway-v3-force-1210`) | On `b48fabd`, `0384` no longer runs away; all 3 finished naturally (`end_turn`, `ratio=0.077`, `62 s`) | `2,756` tokens, 0 stops, 0 forced answers |
| MRCR `0384` cap-forcing (concurrent vs serial) | `--max-tokens 2048 --answer-forcing --answer-budget 512 --no-runaway-stop` (`runaway-cap-conc-1210`, `runaway-cap-serial-1210`) | Both forced cleanly at cap (`max_tokens`, `48 s` each), identical output | `event=answer_forced reason=cap gen=1535 budget=512`, `out=2048`, `think_chars=6936`, `2,498` text chars |
| Q18 `0239` (78.4K, KV4, cap 12,288) | `--runaway-stop=v3 --answer-forcing --no-runaway-stop` (`runaway-q18-force-1210`) | Hit cap before 75 % third-pass threshold (`300 s`, `score=0.0`) | `event=armed ... units=187 index_ms=7.3`; `event=answer_forced reason=cap gen=11263 budget=1024`; `out=12288`, `3,783` text chars |
| Q18 `0247` (83.0K, KV4, cap 12,288) | same | Hit cap (`304 s`, `score=0.0`) | `event=armed ... units=192 index_ms=11.1`; `event=answer_forced reason=cap gen=11263 budget=1024`; `out=12288`, `3,793` text chars |
| Q18 `0240` (88.4K, KV4, cap 12,288) | same | Stopped by v3 `lines` and answer-forced (`264 s`, `score=0.0`) | `event=armed ... units=196 index_ms=11.0`; `event=stop rule=lines gen=8223 ... (87 third-pass)`; `event=answer_forced reason=stop gen=8223 budget=1024`; `out=9248`, `3,999` text chars |

Replaying the dumped `runaway-q18-force-1210.serve.err` through `bench/runaway.py replay --version v3` agrees on all 3 Q18 items (`0240` fires `lines` at `8,226` interpolated tokens; `0239` and `0247` do not fire before `11,263`).

**Answer forcing observation:** Injecting the single `<|content_text|>` token transitions the decoder cleanly into visible text in all 5 forced runs (no empty replies, no immediate `<|end_message|>`, no re-entry into `<|content_thinking|>`). On free-form MRCR prompts interrupted mid-list (`0240`) or mid-verse (`0247`), the model continued the list/verse in the visible text block rather than summarizing an answer.

### Left before landing

1. `Claude-Opus-Inkling-Runaway` review of `inkspren-runaway/` (`git -C inkspren-runaway diff`) and `bench/results/runaway-engine/REPORT.md`.
2. Optional GPU test of Q8's 5 capped LongBench v2 items (`338K–481K`, ~1–1.5 h) with `--runaway-stop=v3 --answer-forcing` to measure MCQ salvage rate (and whether a wrap-up phrase or KV rollback helps on non-MCQ tasks).
3. Decide on `bench/evals.py` v3 default + forced-answer logging, and land onto `cuda-2080` + rebuild `inkspren/target/release` when approved by the user.

---

## Second look (Carbon, 2026-12-13)

`Antigravity-Gemini-4-Carbon-Inkling-RunawayReview` moved Neon's lever 25 work onto `cuda-2080` (`1d827c9`, lever 26) in a new worktree `inkspren-runaway2/` (branch `runaway-review`), leaving `inkspren-runaway/` untouched as reference and saving Neon's state to `bench/results/runaway-review/before/`.

### Bugs found and fixed in `inkspren-runaway2/`

1. **Answer forcing protocol boundary & tool-aware continuation (`serve/runaway.rs`, `lib.rs`):** Inkling 2 Mini closes `<|content_thinking|>` with the 3-token sequence `<|end_message|><|message_model|><|content_text|>`, not bare `<|content_text|>`. Injecting only `<|content_text|>` caused the model to continue its interrupted list or verse inside the visible text block on free-form prompts. Replaced raw pending injection with `AnswerForcer`:
   - Without tools (`!decoder.has_tools()`): injects `<|end_message|><|message_model|><|content_text|>` (3 tokens; keeps budget accounting intact by subtracting those tokens from `think_cap`).
   - With tools declared (`decoder.has_tools()`): injects `<|end_message|><|message_model|>` and applies a one-step ban on `<|content_thinking|>` via `Engine::next_ban: Option<u32>` in `Session::choose`, letting the model emit either `<|content_text|>` or `<|call|>` (tool call). Also fixed `Session::choose` to write `self.engine.set_tokens(self.pos, &[tok])?` when `sampler.greedy()` so greedy token tape stays consistent with banned steps.
   - Added opt-in `--answer-forcing-cue` (`answer_forcing_cue: bool`, default off; `FORCING_CUE = "\n\nI have spent enough time thinking and must stop here to give my final answer directly."`).
2. **Post-tool-call HTTP 500 guard (`serve/tool_codec.rs`):** `AnswerForcer::can_trigger` refuses forcing whenever `decoder.has_calls()` is true (exposing `Section`, `section()`, `has_calls()`, `has_tools()`, and verified by unit test `protocol_boundary_and_tool_aware_forcing_decode_cleanly`), avoiding `"text after a tool call"` HTTP 500 errors if a cap triggers after a tool call block has started.
3. **Section tracking desync (`serve/concurrent.rs`, `serve/mod.rs`):** Removed the separate `runaway_section: u8` tracker and read `decoder.section()` directly; runaway detection now feeds only `Section::Thinking | Section::Text` and answer forcing only triggers inside `Section::Thinking`.
4. **Pending-token & room guards (`serve/runaway.rs`):** `AnswerForcer::trigger` never overwrites `tk.eos`, skips injection when `pending == Some(protocol.text)`, preserves `pending == Some(protocol.end_message)` when no cue is appended, and verifies `pos + total_transition < pos_limit` and `gen_tokens + total_transition < max_tokens` before emitting transition tokens.
5. **Lever 26 save-on-stop & concurrency merge (`serve/concurrent.rs`, `serve/mod.rs`):** Merged Neon's runaway/forcing changes cleanly with lever 26's `StopGuard`, `run_on_stoppable`, `stop.requested()`, `keep_captured`, parked checkpoint publishing on stop, `Scheduler::shutdown`, and `Scheduler::grow_charge` using `request.effective_max`.
6. **PromptIndex CPU cost & lazy indexing (`serve/runaway.rs`, `serve/mod.rs`):**
   - Streamed `PromptIndex::new` through a 2-word sliding window (removing the temporary `Vec<(u64, u64, bool)>` allocation, adding `index.raw.reserve(text.len() / 8)`) and preallocated `Vec::with_capacity(tokens.len() * 4)` in `prompt_text_from_tokens`.
   - Added `LazyDetector`, which runs `loop` and `count` from token 0 and defers constructing `PromptIndex` until `LAZY_INDEX_WORDS = 400` output content words or `ord_tripped` > `ORD_MIN = 50`, then replays the exact buffered token byte slices. Bit-identical to eager `Detector` across all 325 replay streams.
   - Micro-benchmark (`bench_prompt_index_13k_128k`): `13K` (`67,845` chars, `12` units) builds in `1.03 ms`; `128K` (`676,974` chars, `12` units) builds in `22.86 ms`; `lazy_detector` on a normal 150-word (`~250`-token) turn completes in `62.0 us` total (`0 ms` prompt indexing).

### Improvements, offline replay, and recommendations

All changes are opt-in and off by default; `v2` and `v3` semantics are unchanged.

| Improvement | Switch / Default | Offline 325-stream & micro evidence | Live GPU evidence | Recommendation |
|---|---|---|---|---|
| 3-token boundary + tool-aware forcing | Automatic when `--answer-forcing` is set | Unit test `protocol_boundary_and_tool_aware_forcing_decode_cleanly` | Q18 `0240`: `score=0.0 -> 0.9991` **PASS** (`out=8,460`, `end_turn`); Q18 `0247`: cleanly stopped & refused instead of continuing verse (`score=0.0`, `end_turn`); tool test: `HTTP 200`, `stop_reason=tool_use`, `press_buttons` | **Keep (recommended)** — fixes continuation bug and makes forcing safe with tools |
| `--answer-forcing-cue` | `--answer-forcing-cue` (default off) | Append short wrap-up text after boundary | Q18 `0240`: same `0.9991` **PASS** (`out=8,478`); `0247`: `score=0.0` clean refusal (`out=9,253` vs `9,242` off) | **Keep opt-in (off by default)** — 3-token protocol boundary alone already achieves the behaviour gain |
| `LazyDetector` + streamed `PromptIndex::new` | Automatic under `v2`/`v3`/`v4` | `325/325` exact match vs eager `Detector`; `62.0 us` for 150 words; `1.03 ms` @ 13K, `22.86 ms` @ 128K | Live Pokémon (`runaway2-poke`): only `3/46` turns crossed threshold and built `PromptIndex` (`1.2–10.8 ms`) | **Keep (recommended)** — eliminates per-request indexing on normal agentic turns |
| `v4` (`V4_LOOP_THIRD = 0.55` + `requote`) | `--runaway-stop v4` / `INK_RUNAWAY_VERSION=v4` (`RunawayStop::V4`, `Version::V4`, default off) | **325 streams** (`bench/runaway_corpus.py`, 19 degen / 142 pass / 164 gray): `v2` 18/19 degen, 5/142 pass (3/140 non-forced), 35/164 gray (`14.5 us/tok`); `v3` 18/19 degen, 2/142 pass (0/140 non-forced), 13/164 gray (`17.2 us/tok`); `v4` **19/19 degen** (catches MRCR `0344` @ `5,379` tok via `requote`), **2/142 pass (0/140 non-forced**; min healthy novelty at `f3 >= 0.75` over `1,200` words is `0.138` vs threshold `0.10`), 32/164 gray (`20.3 us/tok`); cuts 7 long-chat stops by `458–4,572` tok; 0/15 Q17 first-pass listings touched | MRCR `0344` (`kv8`, `--loopcd off`): caught by `v4` (`rule=copy`, `gen=9,800`, `novelty=0.037`) and answer-forced (`out=10,175`, `end_turn`, `score=0.0337` — clean switch to visible song); live Pokémon (`runaway2-poke`): `0/46` fired | **Land opt-in (`v4` off by default)** — catches `0344` and stops runaways earlier offline without hitting non-forced healthy streams or Pokémon; validate on longer `v4` eval runs before replacing `v3` as recommended default |

### Verification gates (all post-edit except `runaway_tool_force_check.py` log-assert fix)

- **Release build:** `cargo build --release --no-default-features --features cuda,iq3,q4,serve -p inkspren` in `inkspren-runaway2/` succeeded.
- **CPU tests (`inkspren-runaway2/`):**
  - `cargo test --release -p inkspren-core --lib`: **55 passed, 0 failed** (`1` ignored).
  - `cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib`: **121 passed, 0 failed** (`29` ignored).
  - `cargo test --release --no-default-features --features cuda,iq3,q4,serve -p inkspren-gpu --lib`: **200 passed, 0 failed** (`35` ignored).
  - `cargo test --release --no-default-features --features cuda,iq3,q4,serve -p inkspren --bin inkspren cli::tests`: **11 passed, 2 failed** (only the 2 known CUDA `multistream` failures: `serve_settings_and_their_command_scope`, `warnings_are_typed_records_by_origin_backend_and_fallback`).
- **Python vs Rust parity (`matches_python_replay` over all 325 saved streams, eager & lazy):** `v2` **0/325 differ** (`6.39 s`), `v3` **0/325 differ** (`8.43 s`), `v4` **0/325 differ** (`8.31 s`). (Fixed harness chunking to slice on `chars` rather than bytes so UTF-8 splits never shift `since_check` boundaries.)
- **GPU parity (`bench/parity.py run --spill`):**
  - Switches off (`runaway2-off-1213`): **9/9 identical** to `land-kvdisk-1213` and **9/9 identical** to `land-scorer-1213`.
  - Switches on (`runaway2-v3on-1213`, `INKSPREN__RUNAWAY_STOP=v3 INKSPREN__ANSWER_FORCING=true`): **9/9 identical** to `runaway2-off-1213`; `12/12` `event=armed`, `0` `event=indexed`, `0` stops.
- **GPU bounded checks (~30 min total via `./gpu.sh run`):**
  - **Q18 `0240`/`0247` (`review-q18-3tok`, `v3` + `--answer-forcing`):** `0247` stopped `copy` `gen=9,158` -> `answer_forced reason=stop`, `out=9,242`, `end_turn`, clean refusal; `0240` stopped `lines` `gen=7,744` -> `answer_forced reason=stop`, `out=8,460`, `end_turn`, **PASS (`score=0.9991`)**.
  - **Q18 `0240`/`0247` with cue (`review-q18-cue`):** `0247` `out=9,253`, `end_turn`, clean refusal; `0240` **PASS (`score=0.9991`, `out=8,478`)**.
  - **MRCR `0344` (`review-0344-v4`, `kv8`, `--loopcd off`, `v4` + `--answer-forcing`):** stopped `copy` `gen=9,800` -> `answer_forced reason=stop`, `out=10,175`, `end_turn`.
  - **MRCR `0384` cap-forcing concurrent vs serial (`review-cap-conc` vs `review-cap-serial`, `max_tokens=2,048`, `--answer-forcing --answer-budget=512`):** both forced at `gen=1,533` (`1,533 + 3 + 512 = 2,048`) and ended cleanly on `end_turn` (`out=1,708` conc, `out=1,597` serial). Unlike `1210` (where both got `available=754/788 MiB` and picked `widths=[1152, 512]`), `conc` (`available=800 MiB`) picked `widths=[1152, 512]` while `serial` (`available=834 MiB`) picked `widths=[1280, 640]`, shifting greedy prefill reduction before `gen=1,533`.
  - **Tool-aware forcing smoke check (`bench/micro/runaway_tool_force_check.py`, `max_tokens=256`, `--answer-forcing --answer-budget 128`):** `HTTP 200 OK` (`in=340`, `out=189`), `event=answer_forced ... reason=cap gen=126 budget=128`, exited cleanly with `stop_reason=tool_use`, `tools=['press_buttons']`, `0` `[tool-codec]` errors.
  - **8-min bounded Pokémon live check (`runaway2-poke`, `bench/pokemon.sh 8`, `SERVE_ARGS="--runaway-stop v3 --answer-forcing --answer-budget 512 --serve-log-tokens"`):** `47` seen, `46` completed (`46 complete`, `1 cancelled` on 8-min shutdown), prompt median `14,979` tok (`max 16,153`), generated median `224` (`p90 798`, total `16,197`), `0` `[tool-codec]` errors, `0` stops; `LazyDetector` built `PromptIndex` on only `3/46` turns (`1.2–10.8 ms`); offline replay of the 46 turns fired `0/46` on `v2`, `v3`, and `v4`.

### Agentic findings & proposed launcher settings

- **Historical agentic logs:** Across `7,702` historical Pokémon `serve.err` requests, `106 (1.38%) >= 2,000` tokens, `40 (0.52%) >= 3,000` tokens, `25 >= 4,000`, and `23 == 4,096` (`inkspren_max_tokens` default = `4,096`), matching `22` `pydantic_ai.exceptions.UnexpectedModelBehavior: Model token limit (4096) exceeded before any response was generated` crashes in `bench/results/*poke*/game.out`. (Those Pokémon logs had `log_tokens=False`.) Pi coding smoke (`bench/results/agentic-smoke/`, 6 turns, `5,203–8,584` input tok, `65–862` output tok) exercised thinking + `toolCall` + text with `0` errors.
- **Why forcing helps Pokémon directly:** With `max_tokens=4096` in the game client and `--answer-forcing --answer-budget 512`, `think_cap` caps thinking at ~`3,581` tokens and uses tool-aware `<|end_message|><|message_model|>` + thinking ban so the agent still emits a text reply or tool call instead of crashing the turn at `4,096`.
- **Proposed launcher additions (not applied to the launchers yet):**
  - **`pokemon-server.sh`:** `--runaway-stop v3 --answer-forcing --answer-budget 512`
  - **`coding-server.sh`:** `--runaway-stop v3 --answer-forcing --answer-budget 1024` (65,536 `max_tokens`; lazy indexing keeps normal 13K–128K coding turns at `~62 us` overhead unless a turn exceeds `400` content words)

### v4 GPU validation & landing (Carbon, 2026-12-13)

Following the user's go-ahead to validate `v4` thoroughly on GPU, set defaults, and land into `cuda-2080`:

1. **Rebase & eval harness integration (`bench/evals.py`, `bench/runaway.py`):**
   - Rebased `runaway-review` cleanly onto `cuda-2080` (`eca31ce`, lever 28).
   - Added `SERVE_STOP` and `SERVE_FORCED` parsing in `bench/evals.py` (`metrics.serve_runaway`, `metrics.answer_forced`, `notes`), and taught `RW.post_message` (`check_thinking=False`, `verbatim_only`) not to abort the HTTP stream on `thinking_delta` when serve-side `--answer-forcing` is active (fixing `forcing-1210` `lbv2_67246d0ebb02136c067d75f0`, where the client killed the stream on `loop_abort` right as serve triggered `answer_forced`).
2. **7th bug discovered on GPU and fixed (`Thinking -> Text` section reset):**
   - On MRCR `8k-24k` (`v4force-8k24k-1213_cap32k`), `mrcr8_8needle_1_0384` found the exact target essay (`ratio=0.8591`), but `requote` truncated the visible essay two paragraphs before the end because `Detector` carried `Section::Thinking`'s two quote passes across `<|content_text|>` into `Section::Text`.
   - Added `LazyDetector::on_section` (`Detector::reset_output`) in `serve/runaway.rs` (wired in `serve/concurrent.rs` and `serve/mod.rs`, covered by unit test `reset_output_on_thinking_to_text_preserves_legitimate_visible_quote`) and `RunawayDetector.reset_output` in `bench/runaway.py` `post_message`. Output windows and quote counters now reset once on the `Thinking -> Text` transition while reusing the already-built `PromptIndex` (`0 ms` re-indexing).
   - Re-running `0384` (`v4force-0384fix-1213_cap32k`) scored **PASS (`ratio=1.000`, `out=8,309`, `end_turn`)**.
3. **Full `v4` + `--answer-forcing` GPU benchmark results:**
   - **Parity with `v4` + forcing on (`runaway2-v4on-1213` vs `land-scorer-1213`):** **9/9 identical**.
   - **MRCR `8k-24k` KV4 (`8` tasks, `v4force-8k24k-1213_cap32k` + `v4force-0384fix-1213_cap32k`):** **`4/8 = 50.0%` (`mean_score=0.5280`)** vs baseline `t8k-24k-cap32k` `3/8 = 37.5%` (`0.41`); `8/8` `end_turn`, `0` false stops (`0384`, `0322`, `0147`, `0182` all `1.000`; `0344` caught by `requote@8993` and forced cleanly to `end_turn`).
   - **MRCR `70k-95k` Q18 KV4 (`5` tasks, `q18-v4force-1213`, cap `12,288`):** **`2/5 = 40.0%` (`mean_score=0.4548`)**, `5/5` `end_turn` (`0356` `1.000` PASS untouched at `7,651` tok; `0240` stopped `lines@7744` & rescued to **`0.9991` PASS**; `0247` caught by `requote@3951` — `5,207` tok earlier than `v3`; `0218` caught at `lines@4031` after looping past turn `172` to fake turn `213`).
   - **Q8's 5 capped LongBench v2 tasks (`338K–481K` KV4, `v4force-1213`):** **`4/5 = 80.0%` PASSED** (up from `0/5` unforced in Q8 and `2/5 = 40.0%` in `forcing-1210`), `5/5` `end_turn` (`58,141` total output tok, `51.7 min` wall vs `67.2 min` in `forcing-1210`):
     - `lbv2_67246d0ebb02136c067d75f0` (`338K`): `serve_stop (loop@12083)` -> `answer_forced` -> **`D` PASS** (`out=12,095`, `end_turn`).
     - `lbv2_66ebd55f5a08c7b9b35e0698` (`344K`): natural **`A` PASS** (`out=1,634`, `end_turn`).
     - `lbv2_66f3a311821e116aacb2de19` (`376K`): `answer_forced (cap@31741)` -> clean MCQ `C` vs `B` (`out=31,753`, `end_turn`).
     - `lbv2_66f2a46d821e116aacb2a41a` (`444K`): `serve_stop (ordinal@9269)` -> `answer_forced` -> **`B` PASS** (`out=9,281`, `end_turn`).
     - `lbv2_66f2a80d821e116aacb2a760` (`481K`): natural **`A` PASS** (`out=3,378`, `end_turn`).
4. **Landed (`cd7d368` in `cuda-2080`) & defaults enabled (2026-12-13):**
   - Fast-forwarded `inkspren/` (`cuda-2080`) to `cd7d368` (bare engine flags stay `off` by default) and rebuilt `inkspren/target/release/inkspren` (`sha256: 07bf48b9b7935d7e`, saved as `bench/results/bins/inkspren-cd7d368`; previous shared binary kept as `bench/results/bins/inkspren-eca31ce`).
   - **Shared-binary gates:** `land-runaway-1213` (switches off) **9/9 identical** to `land-scorer-1213`; `land-runaway-v4on-1213` (`v4` + forcing on) **9/9 identical** to `land-runaway-1213`; CPU tests `55/55` core, `202/202` gpu+serve; ignored GPU tests `20 passed, 10 failed` (the 10 known `NotPresent` cases).
   - **Launcher & eval defaults:**
     - `pokemon-server.sh`: `INKSPREN__RUNAWAY_STOP=v4`, `INKSPREN__ANSWER_FORCING=true`, `INKSPREN__ANSWER_BUDGET=512`.
     - `coding-server.sh`: `INKSPREN__RUNAWAY_STOP=v4`, `INKSPREN__ANSWER_FORCING=true`, `INKSPREN__ANSWER_BUDGET=1024`.
     - `bench/runaway.py` (used by `bench/evals.py`): default `VERSION = V4` (`INK_RUNAWAY_VERSION=v2|v3` selects older rules).
   - **Live agentic verification on landed binary + launchers:**
     - **Pi coding (`bench/results/runaway-review/run_pi_v4_smoke.sh` against `./coding-server.sh`):** **9/9 unit tests passed** in `23.60 s` (`3/3` `complete`, `1,288 tok/s` prefill, `64.0 tok/s` decode, `0` indexed, `2` store checkpoints saved on `SIGTERM`).
     - **Pokémon (`bench/results/20261213-192739-land-v4-poke`, `bench/pokemon.sh 8` against `./pokemon-server.sh`):** `51` seen, `50` completed (`50 complete`, `1 cancelled` on shutdown; `1,411 tok/s` prefill, `63.9 tok/s` decode), `50/50` armed, **`0/50` indexed** (`0.0 ms` prompt-index cost), `0` `[tool-codec]` errors, `0` `UnexpectedModelBehavior`, `0/50` false stops.

## Agent runs: the stop must not end them (`--tool-recovery`, PLAN.md step 2, 2026-12-19)

Claude-Opus-Inkling-Orchestrator. Branch `tool-recovery` (`9661f25`, on `cuda-2080` @ `6440e63`), pushed as `inkspren/tool-recovery`. **Landed 2026-12-19** (user: "Yes"): `cuda-2080` fast-forwarded to `9661f25`; off in the binary, **on in `coding-server.sh` with answer budget 8,192** (`INKSPREN__TOOL_RECOVERY=false` turns it off); `pokemon-server.sh` unchanged. Harbor runs get it only through `BENCH_EXTRA_FLAGS`.

**Why runs ended.** Pi (`agentic/pi`, `pi-agent-core` `agent-loop.js`; `pi-coding-agent` `agent-session.js`) ends a run on any reply without a tool call, and treats a `max_tokens` reply below its own `maxTokens` (32,768) as a context overflow: it compacts the session, retries once, and ends the run if the retry is cut off too ("Truncated response recovery failed after one compact-and-retry attempt"). Three ways the server produced such replies:
- **Answer budget used up inside a tool call** (panel baseline, 2026-12-19): 18 forced answers in the 70 runs. 14 ended in a tool call; 4 used the whole 1,024-token budget (`spent=1026`: 2 transition tokens + 1,024), all while writing a tool call (the visible text was 82–2,292 characters). serve drops a call cut off at the cap (`Decoder::finish(capped)`), so Pi got text only with `max_tokens`. Each cost a compaction and a retry (Army attempt 2 twice); two in a row ended Wizards attempt 2.
- **The stop fired in the visible text** (Terminal-Bench 2.1 reference, 2026-12-17, `--runaway-stop v4` without forcing): all 5 runs it ended had looped in visible text after (or instead of) thinking, e.g. a board drawn again and again, "Let me just reconsider…", copies of a file. Forcing only acts in thinking, so the reply ended as `max_tokens` and Pi stopped.
- **A tool call that isn't valid JSON** (baseline, semver attempt 2): the closing quote escaped one level too many. serve returned the raw JSON as text (`[tool-codec] recovering unparseable tool call as text`), and Pi ended the run with a syntax error left in the file. Pi already turns malformed arguments from other providers into a failed call ("Invalid arguments for tool …", `pi-ai` `parseToolCallArguments`), but serve never sent it a call.

**The change** (`--tool-recovery`, `INKSPREN__TOOL_RECOVERY`; off by default; only for requests that declare tools):
- **A stop in the visible text opens a tool call:** `AnswerForcer::open_call` injects `<|end_message|><|message_model|><|content_invoke_tool_json|>` (or keeps the model's own `end_message`/`invoke` if it was about to write it), turns the detector off and gives the call `--answer-budget` tokens. Log: `[runaway] event=answer_forced … reason=call`. If the model was ending the turn anyway, or there's no room, the reply ends as before. A stop in thinking still forces an answer (then text or a call), but the answer is now watched by a fresh detector (`AnswerForcer::keeps_detector`), so if it loops, a call is opened too; without `--tool-recovery` the detector stops after forcing, as before. Found in the smoke test: at effort `none` the model still thinks, the stop fired there, and the forced answer repeated the same line until the 1,024-token budget ran out (`max_tokens`).
- **An unparseable call goes back as a call:** `tool_codec::error_call` returns a call to the same tool (name from the call header, or read from the start of the JSON) with input `{"error": "This tool call could not be read (not valid JSON: …), so nothing was run. Send the call again with valid JSON arguments.", "text": "<raw JSON>"}`. Pi's tools all have required arguments, so Pi reports "Validation failed for tool …" with those arguments, and nothing runs. Without a name it stays text; `--strict-tool-json` still fails the request.
- **Answer budget for agents:** 1,024 → 8,192 for the coding server (a config value, no engine change), so a forced call that writes a file fits. The thinking cap at Pi's 32,768 becomes 24,574 tokens.

**Checks so far:** CPU tests `inkspren-gpu` (serve) 213 pass (2 new: `tool_recovery_opens_a_call_after_a_stop_in_text`, `tool_recovery_returns_unparseable_tool_json_as_a_call_with_the_error`); `inkspren-core` 57 pass; the CLI tests pass except the 2 known `multistream` failures. GPU smoke test `bench/micro/tool_recovery_check.py` (the model's loop breakers off, greedy, so a loop builds up) **passed** (Q27, `bench/results/toolrec-smoke/`): with a `bash` tool the model looped in thinking, forcing started an answer, the answer looped, serve opened a call, and the model's call was `python3` printing the 400 lines (`stop_reason` tool_use); without tools the reply ended as before. Parity with the switch off (`toolrec-off-1219`, `--spill`): **9/9 identical** to `land-imgbudget-1215`.

**A/B, Pi half (Q28, 2026-12-19, 115 W):** the 4 panel tasks with baseline misses (Wizards, Army, sb-1003d, semver), 2 attempts each, `inkspren-toolrec/` with `--tool-recovery` and budget 8,192 (`bench/results/*-pi-toolrec-*`).
- **Mechanics: no run ended on the server.** All 8 runs ended by Pi's own choice or at the cap; no reply ended as `max_tokens` (baseline on these tasks: 4 replies, one run ended as a runaway); no overflow compaction (2 threshold compactions in Wizards, as usual).
- **The new paths fired rarely.** 7 forced answers (Army 1, Wizards 6), all ended in a tool call. The longest used 882 tokens, so the 8,192 budget was never needed. One forced answer looped in text for 5,659 tokens (~100 s) until the fresh detector caught it and opened a call (Wizards attempt 2): the call was a broken heredoc, the tool error came back, and the run went on for 14 more turns. No unparseable call came up (the old repair fixed one malformed JSON).
- **The thinking cap moves:** with budget 8,192 a reply that reaches 24,574 tokens is forced to answer (`reason=cap`); it happened twice, and both answers were tool calls within 733 tokens.
- **Passes: 5/8 vs 2/8**, 2.10 vs 0.78 completions per hour on these tasks (`completions.py compare`, B − A +1.31, 95 % interval +0.18 to +17.07). Most of that is not the change: the tasks were picked for their misses, so they regress to the mean, and semver and sb-1003d passed 4/4 without needing the new paths. Army attempt 1 passed at its 30-minute cap (check passed, same rule as Harbor); Army attempt 2 ended by itself with 4/5 hidden tests; Wizards hit its cap both times (0/3), as in the baseline.

**A/B, Terminal-Bench half (Q28b, 2026-12-19, 115 W):** the 5 Terminal-Bench 2.1 tasks the stop ended on 2026-12-17, one attempt each, effort high, Harbor 0.28.0 and the same dataset commit as the reference (`terminal_bench_v2_1_kv4_sparse_high_20261219_122309`).
- **2/5 passed** (reference 0/5): cobol-modernization (31 min, at the time limit, check passed) and compile-compcert (40 min, ended by itself). chess-best-move ended by itself with a wrong answer (20 min); db-wal-recovery hit the time limit after the model had destroyed the WAL with its own checkpoint (31 min).
- **The new paths did the work here:** 25 forced answers, 13 of them calls opened by the stop (`reason=call`), 12 after a stop in thinking. In the reference all 5 runs ended at their first stop in visible text.
- **One hole left: a loop inside the opened call.** In circuit-fibsqrt (83 min, reference 25 min) the model had looped on the same design question for an hour; the stop opened a call, and the model wrote its loop into it (`cat > plan.txt << 'EOF'` with the same reasoning). The detector is off inside the call, the 8,192-token budget ran out, serve dropped the capped call (`Decoder::finish(capped)`), and Pi ended on the `max_tokens` reply.

**Both halves (`completions.py compare`, 9 tasks):** the server ended 1 of 13 runs (arm A on the same tasks: 7, 6 by the stop and 1 by a broken call). 7/13 passed vs 2/13; 1.21 vs 0.44 verified completions per hour on these tasks (B − A +0.76, 95 % interval +0.18 to +2.14). The tasks were picked for their misses, so the pass gain overstates the change; the mechanics result is the solid part.

**Closing the hole (2026-12-19, same branch):** with `--tool-recovery`, a call cut off at the token limit (the answer budget or `max_tokens`) now goes back as a call to the same tool, like an unparseable one: input `{"error": "This tool call was cut off after N characters, at the reply's token limit, so nothing was run. Send a shorter call; write a long file in several parts.", "text": "<first 1,000 characters>"}`, and the reply ends as `tool_use` (`Decoder::recover_cut_call`, called by `Protocol::reply` before `finish`). Calls closed before it stay. Without a name it is dropped as before. The cost of a loop inside a call stays bounded by the budget (8,192 tokens, ~2.5 min); a detector inside calls could cut it sooner, but file contents legitimately repeat, so that is left for later. CPU tests: `inkspren-gpu` 214 pass (new: `tool_recovery_returns_a_call_cut_off_at_the_cap_as_a_call_with_the_error`), `inkspren-serve` 50 pass. GPU smoke test (Q29, `bench/results/toolrec-smoke2/`) **passed**: its first part repeated Q27 token for token; in the new part a one-call reply (539 tokens) sent again with `max_tokens` 509 ended as `tool_use` with the cut-off error instead of `max_tokens`. Not yet run on agent tasks.
