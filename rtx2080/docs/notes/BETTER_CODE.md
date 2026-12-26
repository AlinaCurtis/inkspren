# A better 2-bit code for the loop's `down` tables, and bits per expert

2026-12-25. `Claude-Opus-Inkling-BetterCode`. Started after the look inside Neutrino-2 (our note `SMALLER_MODELS.md` (not in this repository), "How Neutrino-2 got so small, and what we can use"). It builds on our note `LOOP_PRECISION.md` (not in this repository) (lever 30): the exact 4-bit weights for the same eight tables cut the KL by 29 % on model-written and 14 % on natural text, but cost 729 MiB. That is the upper limit here.

**Result**

| Part | Verdict |
|---|---|
| 1. Better code for the eight tables | **Passes.** Our own trellis code brings our file closer to the original: KL −19 % on model-written and −8 % on natural text, for 4.5 MiB more VRAM. The kernels are within the speed bar and in the shared program. |
| Long texts, 8K to 300K tokens | **No harm.** The true next word is predicted a little better than with our present file (−0.005 ±0.001 nats per token). Part of that is probably luck; see the noise arm. |
| 2. Bits per expert | **Fails.** At the same size it is worse than the even spread (+9 % KL on model-written text). |

- **Agent tasks (2026-12-25): 24 of 66 solved, against 25 of 66 with our present file.** No sign of harm, no measurable gain ("Agent tasks", below).
- **What was measured before that:** the distance to the original (15,336 tokens, up to 10,500 tokens of context) and the next-word loss in four long texts (65,536 tokens, up to 304K).
- **Landed:** the kernels, in the shared program since 2026-12-25 17:47 (`a6ef1a7`). The file with the new tables is our default since then. It isn't published, and Unsloth's file gives the same output as before.

**Questions**

1. Can the eight 2-bit loop `down` tables (layers 6, 7, 10, 12–16) get closer to the original at about the same size?
2. Does it help to give important experts more bits and the rest fewer, at the same total size?

## Bars, written down on 2026-12-25 at 07:56, before the first KL run

Measure and texts as in lever 30: KL to the near-original reference on 9,192 model-written and 6,144 natural tokens (`bench/loopprec/arm.sh`), paired with `s2-base` (our file: 0.0513 and 0.0603). ± is the standard error over blocks of 128 tokens. All arms keep layers 0–5 and 18–23 in RAM, as in lever 30.

**Part 1, a code that needs a new kernel** goes on to a prototype only if all of these hold:

1. Model-written KL falls by at least **10 %** and by more than 3 standard errors.
2. Natural KL falls by at least **5 %** and by more than 2 standard errors.
3. At most **48 MiB** more VRAM for all eight tables together.
4. It beats the best candidate that needs no new kernel by at least 5 points on model-written text and by more than 2 standard errors. Otherwise the simpler one wins.

**A candidate in our present format** (no new kernel, same size and speed), as in lever 30, section 9: model-written KL falls by at least 5 % and more than 2 standard errors, and natural KL doesn't rise by more than 2.

**Prototype of the kernel:** decode at all five lengths and prefill at 12K and 31K at most 3 % slower than the shared binary (`8641134`).

**Part 2, bits per expert,** against the even spread of the same code at the same number of bytes: model-written KL at least 5 % lower and by more than 2 standard errors, natural KL not higher by more than 2. Otherwise the even spread wins, because experts of different sizes make the engine more complicated.

**Extra rounding:** candidates in a new format are decoded and stored as NVFP4 in the test file. What that adds is measured on the weights and by one control arm: our own Q2_0 tables stored as NVFP4 have to match `s2-base` within 2 standard errors.

## Part 1: how the new code works

**Trellis code, our own.** Each group of four neighbouring weights gets 9 bits (2.25 bits per weight). To read a group, the kernel takes its 9 bits plus the 7 bits before them, mixes these 16 bits into a 12-bit row number and looks up four INT8 numbers in one table of 4,096 rows (16 KB). Because neighbouring groups share bits, the encoder can choose among many more combinations than 9 bits alone would allow.

- **The table is ours:** trained on normally distributed random numbers (`bench/bettercode/encoder.py`, `train`). Nothing comes from Fermion's files.
- **Order:** the bits run down 32 output rows of a four-input strip and join up at the end, so every block of 32 rows (36 bytes) can be read by itself.
- **Size:** one 16-bit scale per output row, 2.264 bits per weight. That is +0.6 MiB per table, **+4.5 MiB for all eight** (bar: 48).
- **Error feedback:** the encoder rounds one strip after the other and corrects the remaining strips for the error it has made, weighted by the inputs the expert really sees. The inputs were recorded on 17 texts; 7 other texts check the result. None of them is a scored text.

**Simpler candidates:** the present `Q2_0` format with error feedback (no new kernel), and the public IQ2_XS scheme with blocks of 128 (2.31 bits, table lookup much like in our `gate_up` tables).

## Errors measured before the KL runs

**On normally distributed numbers** (share of the energy lost):

| Code | Bits per weight | Error |
|---|---|---|
| Limit for any code | 2.25 | 0.044 |
| **Trellis, 4,096 rows** | 2.25 | **0.053** |
| Trellis, 1,024 rows | 2.25 | 0.059 |
| The same table size without a trellis | 2.25 | 0.109 |
| Trellis, 6 bits per group | 1.50 | 0.137 |

Our `Q2_0` tables lose 0.135–0.149 at 2.25 bits, so the trellis code reaches today's error with 1.5 bits.

**On our real experts.** Error of the table's output on texts the encoder hasn't seen (share of the output's energy, mean of four experts per layer). Measured with 7 of the 17 encoder texts and 4 of the 7 check texts; the final files use all 17.

| Encoding | Bits per weight | Layer 6 | Layer 12 | Layer 16 |
|---|---|---|---|---|
| Our present tables | 2.25 | 0.116 | 0.127 | 0.137 |
| `Q2_0` with our own scale search, no feedback | 2.25 | 0.114 | 0.123 | 0.142 |
| `Q2_0` + error feedback (no new kernel) | 2.25 | 0.094 | 0.111 | 0.116 |
| IQ2_XS scheme, blocks of 128, with feedback | 2.31 | 0.075 | 0.085 | 0.092 |
| Trellis, no feedback | 2.264 | 0.048 | 0.052 | 0.062 |
| **Trellis + error feedback** | 2.264 | **0.038** | **0.046** | **0.046** |
| The same, rotated first | 2.264 | 0.037 | 0.045 | 0.045 |
| Trellis + feedback, stored as NVFP4 in the test file | (4.5) | 0.043 | 0.052 | 0.052 |

- **The test file makes the trellis code look worse than it is:** storing it as NVFP4 adds 0.005–0.006, about 13 % of its error. For `Q2_0` weights it adds 0.0006, because four levels fit well into a 4-bit type.
- **Rotating the weights first is left out.** It gains 2–3 % and would cost extra work in the kernel.
- **The feedback needs enough text.** With 2 texts it gained 5 % on unseen text, with 7 it gained 11–25 %. The encoder therefore assumes some unknown input in every direction (`REL=0.5`; 0.3 to 1.0 give the same).
- **Final files, all 17 encoder texts, all experts** (test files as NVFP4, range over the eight layers; not comparable with the table above, which averages four experts per layer): trellis 0.030–0.040, IQ2_XS scheme 0.075–0.084, `Q2_0` with feedback 0.069–0.087.
- **IQ2_S, blocks of 128,** reaches 0.056 on layer 6 but needs over 2.56 bits, about +106 MiB for the eight tables. That breaks the 48 MiB bar.

## Part 1: KL results (2026-12-25, 11:02–11:22)

**The trellis code passes all four bars. The simpler candidates don't.**

| Arm | Model-written KL (0.0513) | Natural KL (0.0603) | Extra VRAM | Verdict |
|---|---|---|---|---|
| Control: our tables stored as NVFP4 | +0.1 % (±0.0009) | +0.4 % (±0.0003) | – | matches, so the test method holds |
| `Q2_0` + error feedback | −3.4 % (0.8 SE) | +1.2 % (0.8 SE) | 0 | **fails** (needed −5 %, > 2 SE) |
| IQ2_XS scheme, blocks of 128 | −13.4 % (5.3 SE) | −4.5 % (3.0 SE) | ~+20 MiB | **fails**, just short on natural text (needed −5 %) |
| **Trellis, 2.264 bits** | **−21.0 %** (7.2 SE) | **−8.3 %** (5.6 SE) | +4.5 MiB | **passes** |
| Limit: exact 4-bit tables (lever 30) | −28.8 % | −13.6 % | +729 MiB | too big |

- **Bar 4:** the trellis code is 18 points better on model-written text than the best candidate without a new kernel (−0.0090 ±0.0015, 6 SE).
- It brings 73 % of what the exact 4-bit tables bring on model-written text and 61 % on natural text.
- **The error feedback adds only a little.** The same code without any texts reaches −17.6 % and −6.2 % and would also have passed bars 1 to 3. With feedback the KL is 4 % (1.3 SE) and 2 % (1.9 SE) lower. (`bettercode-feedback.txt`)
- **Prediction of natural text** (NLL) improves by 0.005 ±0.003 with the test file and 0.003 ±0.003 with the real format. That is too small to be sure of; the exact 4-bit tables gain 0.007 ±0.002.
- Full tables: `bench/results/loopprec/reports/bettercode-part1.txt`.

## Part 2: how the bits are spread

An expert's importance is the energy of its output on the encoder's 17 texts: its gate weight squared times the size of what it puts out. Experts get 1.75 to 2.75 bits (7 to 11 bits per group, mean exactly 9), so that the summed error is smallest at the same number of bytes. The table stays 4,096 rows for every rate.

**Calculated on unseen text, before the KL run** (error against the even spread, layers 6 / 12 / 16):

| Bits per group | Error |
|---|---|
| 8–10 | ×0.88 / 0.88 / 0.82 |
| **7–11 (chosen)** | **×0.82 / 0.82 / 0.71** |
| 6–12 | ×0.79 / 0.78 / 0.63 |

- An expert's importance on the encoder's texts and on the others agrees well (correlation ~0.9).
- The important experts are also the ones used most, so each token reads 5–7 % more bytes from these tables.

## Part 2: KL result (2026-12-25, 11:47–11:52)

**Fails, and clearly: at the same size, the uneven spread is worse than the even one.**

| Against the even spread (trellis, 9 bits per group everywhere) | Change | Bar |
|---|---|---|
| Model-written KL | **+8.8 %** (+0.0036 ±0.0007, 5 SE worse) | −5 % |
| Natural KL | +0.8 % (±0.0007) | not worse by > 2 SE |

- Against our present tables the uneven spread still gains 14.0 % and 7.6 %, but the even one gains 21.0 % and 8.3 %.
- **The calculation was misleading.** The summed output error did fall as predicted (for example from 0.0327 to 0.0273 in layer 6), but the KL rose. My explanation, not tested: the sum is dominated by tokens with large outputs, while a rarely used expert matters just as much for the tokens that do use it.
- **Not tried:** an importance measured per token instead of summed. It would have to beat this result by over 13 points and would still need several rates in the kernel, so I left it.
- Full tables: `bench/results/loopprec/reports/bettercode-part2.txt`.

## Kernel prototype (started 2026-12-25)

Worktree `inkspren-bettercode/` (branch `better-code` on `8641134`, uncommitted). The kernels get their own file, `routed_tcq.hip`.

- **Limits from the bars:** the 24 loop launches take 0.51 ms of 12.8 ms per token today, so they may take up to 0.89 ms. In prefill the loop's `down` work is ~24 ms of a ~610 ms chunk of 512 tokens, so it may take up to 1.75 times as long.
- **Packed format:** `bench/bettercode/pack.py` turns the encoder's output into the real 2.264-bit tables. Checked on layer 6: every table row comes back unchanged.
- **Benchmark outside the engine:** `bench/bettercode/down_bench.cu` runs today's kernels and the new ones on the real weights of layer 6 with real expert choices, and compares the results with sums from the CPU.

### Speed, first round (2026-12-25, 11:45–12:06)

**Within the limit everywhere.** Outside the engine, real weights of layer 6:

| Kernel | Today (`Q2_0`) | Trellis |
|---|---|---|
| Decode, per launch | 21.0 µs | 27.0 µs (+0.14 ms per token for 24 launches) |
| Prefill, 512 tokens, per visit | 0.98 ms | 1.00 ms |
| Experts with fewer than 8 tokens in the chunk, per visit | 0.59 ms | 0.29 ms |

In the engine, average of two alternating runs of `bench/synthetic.sh` (`bench/bettercode/speed.sh`), our file on the shared program against the real trellis file on the prototype. The texts differ, because the weights do:

| Run | Decode, tok/s | Prefill, tok/s |
|---|---|---|
| 160 tokens | 77.5 → 76.9 (−0.9 %) | – |
| 400 tokens | 77.0 → 75.1 (**−2.4 %**) | – |
| 12K, KV8 | 57.1 → 56.9 (−0.3 %) | 841 → 845 (+0.6 %) |
| 12K, KV4 | 77.0 → 76.0 (−1.2 %) | 1,721 → 1,679 (**−2.5 %**) |
| 31K, KV4 | 74.2 → 73.8 (−0.6 %) | 1,529 → 1,545 (+1.0 %) |

- Every kernel's output matches sums computed on the CPU (largest relative error 3·10⁻⁷). With our present file, the prototype writes the same text as the shared program (one short prompt).
- **What limits decode is the table lookup:** without it the kernel takes 20.9 µs, without reading codes 24.5 µs.

### KL with the real format (2026-12-25, 12:06–12:16)

The first KL run used a test file with the decoded weights in 4 bits. This one reads the real 2.264-bit tables with the new kernels (`bench/bettercode/kl_real.sh`):

| File | Model-written KL (0.0513) | Natural KL (0.0603) |
|---|---|---|
| Test file on the old program | −21.0 % | −8.3 % |
| Test file on the prototype (control) | −21.0 % | −8.3 % |
| **Real format on the prototype** | **−19.4 %** (−0.0100 ±0.0015) | **−8.3 %** (−0.0050 ±0.0009) |

- **All bars of part 1 still hold.** The real format isn't better than the test file, although it skips one rounding step. The two differ by 1.6 standard errors on model-written text, so this may be chance.
- Table: `bench/results/loopprec/reports/bettercode-real.txt`.

### Speed, second round (after Carbon's review)

| Kernel | Today (`Q2_0`) | First version | Now |
|---|---|---|---|
| Decode, per launch | 21.0 µs | 27.1 µs | **23.0 µs** (+0.05 ms per token) |
| Prefill, 512 tokens, per visit | 0.937 ms | 0.953 ms | **0.944 ms** |

- Sum, layer output and history are bit-identical to the first version (three launches in a row).
- **One condition:** the decode kernel collects part of its sums in a fixed place in VRAM. Two decode launches must not run at the same time. The CUDA build has one decode stream, so this holds today.

**In the engine (2026-12-25, `bench/bettercode/final.sh`, finished 13:06): the speed bar (at most 3 % slower everywhere) holds.** Average of two alternating runs, our file on the shared program against the trellis file on the prototype:

| Run | Decode, tok/s | Prefill, tok/s |
|---|---|---|
| 160 tokens | 77.6 → 77.6 (0.0 %) | – |
| 400 tokens | 77.0 → 75.6 (**−1.8 %**) | – |
| 12K, KV8 | 56.7 → 57.0 (+0.5 %) | 839 → 843 (+0.5 %) |
| 12K, KV4 | 77.1 → 76.4 (−0.9 %) | 1,722 → 1,677 (**−2.6 %**) |
| 31K, KV4 | 74.1 → 74.5 (+0.5 %) | 1,528 → 1,545 (+1.1 %) |

- The weights differ, so the texts and the expert choices do too. That moves decode by more than the kernel's +0.05 ms per token (0.4 %).
- The −2.6 % in prefill at 12K came up in both rounds of tests, while 31K is slightly faster. I don't know why; the kernel itself costs 1–4 % of a part that is only ~4 % of the prefill time.
- **Output checks:** the trellis file writes the same two texts as with the first kernels. With our present file the prototype gives the same tokens as the shared program on 9 of 9 prompts (`bench/parity.py`, 48K spill prompt included).

## What Carbon and Opus 5.5 said

All questions and answers are in `bench/results/bettercode/ask/`.

**First round: the code itself** (both, before the encoder was fixed)

| Question | Opus 5.5 | Carbon | What we did |
|---|---|---|---|
| Direction of the bit stream | down the output rows: exact feedback, one input register for 32 rows | along the inputs, 128 at a time | down the rows; along them the feedback would be weaker |
| Joining the stream's ends | right | – | done |
| Table of 16 KB in shared memory | right | fits | done |
| Rotation | not needed | wants it | measured: 2–3 %, left out |
| Assumed unknown input | check on held-out text | scale it per input | measured: per input is slightly worse than the same for all |
| Test file's extra rounding | – | expects it to matter, suggests IQ4_NL | measured: 13 % for the trellis code; our engine reads only `Q2_0` and NVFP4 for `down` |
| Bits per expert | costs speed | only two or three rates | tested as part 2 |
| Decode time of the 24 loop launches (today ~0.51 ms per token) | 0.40–0.50 ms | 0.58–0.70 ms | measured: 0.65 ms at first, 0.55 ms after the second review |

**Second round: the kernel plan** (both, before writing it)

- **Both agreed on:** the table in shared memory, one copy per block; sums combined inside a warp by shuffles; whole numbers turned into floats by a bit trick; in prefill, each lane reads its own code words.
- **Followed from Opus 5.5:** 32 output rows per block, the ninth word of each strip stored apart, 256-thread blocks in prefill where two rows share one shift.
- **Followed from Carbon:** the four left-over groups of all slots go to a ninth warp; loading one strip ahead.
- **Tried and slower:** 16 rows per block (Carbon, 30.1 µs against 27.0), two or three strips ahead in the first version (28.2 and 29.1), blocks in prefill that stay and keep their table (Opus 5.5, 5–28 % slower).
- **Not tried:** Carbon's groups in chunks of eight and its three-zone layout.

**Third round: the written and measured kernels** (Carbon, before calling them finished)

| Idea | Expected | Measured | Kept |
|---|---|---|---|
| Decode: one block per SM and all 648 pieces of work spread evenly, instead of 72 blocks on 46 SMs | −2.3 to −3.0 µs | −3.7 µs with one strip ahead | **yes** |
| Decode: unroll the loop, load the ninth words together, load the table first | −0.8 to −1.1 µs on top | with two strips ahead −0.4 µs more | **yes** |
| Decode: fewer barriers at the end | −0.3 to −0.5 µs | part of the first row; the new version needs only one | **yes** |
| Prefill: write two output rows at once | −15 to −25 µs per visit | −9 µs | **yes** |
| Prefill: fewer registers, unrolled inner loop | −15 to −20 µs | 0 to −4 µs, nothing on top of the row above | no |
| My own ideas (second table, sorted table, split table, shared reads, 8 rows per block) | no gain or slower | not tried, its reasons convinced me | no |

Carbon sees the floor for this format at about 22 µs per launch. We are at 23.0.

**Known gap:** the inputs were recorded with our 2-bit file running, not with the original. That is what the experts will see, but Carbon would have recorded them from the original.

## Long-context check: bars, written down on 2026-12-25 at 12:45, before the first run

**Question:** do the new tables hold up in long texts? The KL test ends at 10,500 tokens.

**Method,** as for the page-selection levers (`PAGE_SELECT.md`, "NLL at 8K–300K"): the engine reads four real texts (novel, tax statute, government handbook, code) and scores the true next word in windows of 4,096 tokens after 8K, 32K, 110K and 300K. That makes 65,536 scored tokens. KV as on the coding server (`--kv4 sparse`, k-means scorer), prefill width 512, 512 KV4 pages on the GPU.

| Arm | What | Texts |
|---|---|---|
| `base` | our present file | all four |
| `tcq` | the real trellis file, same program with the faster kernels | all four |
| `w256` (noise) | our present file, prefill width 256 | novel and code; lever 19 ran all four (−0.0016 ±0.0010) |

Differences are `tcq` − `base` in nats per token; below zero is better. SE comes from blocks of 128 tokens.

**No harm** (needed before the default file may change), all three:

1. All 65,536 tokens together: not higher by more than 2 SE, and not by more than 0.003.
2. The windows at 110K and 300K together: the same.
3. No single length higher by more than 3 SE.

**A gain counts as shown** only if all tokens together are lower by more than 2 SE **and** by more than 0.003, the noise floor of this test. On short natural texts the gain was 0.003 ±0.003, and the exact 4-bit tables gained 0.007. So "no harm, gain not shown" is a likely result.

If a bar for no harm fails, I recommend against the new default file, whatever the KL says.

**Overlap:** the encoder's 24 texts share no run of 16 tokens with the novel, the statute and the handbook, and one with the code text.

### Results (2026-12-25, four GPU jobs between 13:06 and 15:55)

**No harm: all three bars hold.** `tcq` − `base` in nats per token, below zero is better:

| Bar | Difference | Holds |
|---|---|---|
| 1. All 65,536 tokens | −0.0050 ±0.0011 | yes |
| 2. 110K and 300K together | −0.0055 ±0.0018 | yes |
| 3. Each length: 8K | −0.0040 ±0.0017 | yes |
| 32K | −0.0051 ±0.0021 | yes |
| 110K | −0.0067 ±0.0025 | yes |
| 300K | −0.0042 ±0.0026 | yes |
| Gain: lower by more than 2 SE and by more than 0.003 | −0.0050, 4.5 SE | yes, as written |

By text: novel −0.0097 ±0.0027, handbook −0.0055 ±0.0022, code −0.0025 ±0.0020, statute −0.0024 ±0.0021. Of the 16 windows, 15 are lower; the statute at 300K is level (+0.0002 ±0.0049).

**How much of the gain is real? Less than the bar suggests.** The noise arm changes only the prefill width, and it came out lower too:

| Novel and code only, 32,768 tokens | Difference |
|---|---|
| Noise arm − `base` | −0.0032 ±0.0012 |
| `tcq` − `base` | −0.0061 ±0.0017 |
| `tcq` − noise arm | −0.0029 ±0.0016 (1.8 SE) |

- **I set the bar for a gain too low.** I assumed noise of up to 0.003, and the noise arm alone moved by that much. Earlier runs gave −0.0016 ±0.0010 (lever 19) and −0.0028 ±0.0015 (lever 22). So `base` at width 512 may be slightly unlucky on these texts, or width 256 slightly better.
- **My reading:** no harm is well supported. A gain of about 0.003 is likely but not proven. It fits the short natural texts (−0.003 ±0.003), and the exact 4-bit tables gained 0.007 there.
- **The gain doesn't grow with length,** unlike lever 19's: that one improved the choice of KV pages, this one only the experts.

**Prefill over 304K tokens** (one run per arm, scoring included, `base` always first): 416 → 411 s, 414 → 407 s, 418 → 412 s and 394 → 391 s. The trellis file is 0.7 to 1.8 % faster in all four, so the −2.6 % at 12K doesn't come back in long texts.

Report: `bench/bettercode/longctx_judge.py bench/results/bettercode/longctx`.

## Agent tasks: bars, written down on 2026-12-25 at 18:10, before the first run

`bench/bettercode/tasks.sh`, label `tcq6`: the new file on the 33 tasks of the baseline `base6` (groups `sometimes` and `never` of panel version 6), twice each, about 3 h. Same setup as `base6`. The shared binary is newer (`a6ef1a7` instead of `8641134`); `INK_PROMPT_END_EVERY=0` switches off its only change that can alter replies, so only the model file differs.

`base6` solved 25 of 66 in 3.13 h. Two sets of 66 runs with the same file differ by about ±4.5 solved runs (1 SD), so the test can only find a clear difference:

| Solved | Meaning |
|---|---|
| 34 or more | a real gain |
| 21 to 33 | no sign of harm; the KL and long-text results decide |
| 17 to 20 | unclear: two more attempts with **both** files before anyone decides |
| 16 or fewer | worse: the present file stays |

Also needed: no server error, and at most 25 % more time for the 66 runs.

### Result (2026-12-25, 18:08 to 20:51)

**24 of 66 solved, against 25 of 66 with our present file: no sign of harm, and no measurable gain.** By the bars above, the KL and long-text results decide, and they favour the new file.

| | Present file (`base6`) | New file (`tcq6`) |
|---|---|---|
| Solved | 25 of 66 (38 %, 26–52 %) | 24 of 66 (36 %, 23–50 %) |
| Group `sometimes` | 23 of 40 | 21 of 40 |
| Group `never` | 2 of 26 | 3 of 26 |
| Time for all runs | 3.13 h | 2.58 h |
| Solved per hour | 7.98 (4.56–13.82) | 9.30 (5.15–15.65) |
| Runs that hit the 10-minute limit | 5 | 3 |
| Tokens written | 728K | 613K |
| Writing speed | 77.2 tok/s | 77.4 tok/s |
| Replies forced to end by the runaway guard | 3 | 0 |

- **Pass rate:** −2 points, 95 % interval −14 to +11. **Per hour:** +1.31, interval −1.50 to +4.33. The shorter time comes from fewer tokens and fewer runs at the limit, not from a faster program, so it may be luck.
- **Both other conditions hold:** no server error in 690 requests, and 18 % less time instead of more.
- **Checked:** all 66 runs loaded the new file (6,078,840,960 bytes of weights on the card) and used the program `a6ef1a7`.
- **What this can't show:** a loss or gain smaller than about ten points. Pokémon and chats above 100K tokens weren't part of it.
