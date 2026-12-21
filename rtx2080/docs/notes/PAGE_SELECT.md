# Levers 18 and 19: KV4 sparse page selection

**Summary (2026-12-12).** Two switches, both off by default, in engine worktree `inkspren-pagesel/` (branch `page-select` on `cuda-2080` @ `c7e13ce`, uncommitted):
- `INK_KV4_TOP=<n>` (lever 19): how many far pages each KV head and query group reads exactly. Unset: 24, today's budget.
- `INK_KV4_SHARE_SELECT` (lever 18): a later pass of a looped layer reuses an earlier pass's page selection. `all`: passes 2 and 3 reuse pass 1 (the lever as briefed). `pass3`: only pass 3 reuses pass 2.

Results:
- **Off is unchanged:** parity 9/9 identical to `land-kv4v2-1212`.
- **Both switches work** in prefill and decode, with pages on the GPU and in RAM (GPU page cache), in the default mode's KV8 → KV4 migration and in serve's park/restore (exact).
- **Lever 18 as briefed fails.** Passes 2 and 3 reading pass 1's pick raise their attention error by 14–29 %; KL to an exact cache rises 28 % (interval 15–43 %). The `pass3` variant is invisible to the model (KL ×1.00) but saves only 2 of 8 selections: under 1 % at 16–64K, 4.1 % of prefill and 1.0 % of decode at 322K.
- **Lever 19 is the biggest quality gain any lossy lever has shown here.** TOP 48 cuts KL to an exact cache by 41 % (interval 32–49 %) and is closer on all 7 prompts; TOP 96 by 58 %. NLL at 8K–300K: −0.0127 nats for TOP 48 and −0.0214 for TOP 96, against −0.0016 for the noise arm, growing with length (TOP 48 at 300K: −0.024). Speed: TOP 48 costs about 1 % at 16–64K and 3–4 % at 322K; TOP 96 2–3 % and 10–11 %.
- **The repeat bonus does nothing** for quality (±1 %); it only raises page reuse between tokens. Not built.
- **Recommendation:** make TOP 48 the default (recall check Q24 queued); drop lever 18 as briefed; keep `pass3` as a switch, off by default; drop the repeat bonus.

Agent: Claude-Opus-Inkling-PageSelect.

## 1. The loop passes are slots 11/29/41 and 17/35/47

The brief (and the first version of the offline script) took slots 11/23/35 as layer 11's passes and 17/29/41 as layer 17's. The engine's traversal (`inkspren-core/src/traversal.rs`) numbers them differently:
- Slots 0–23 are physical layers 0–23 (pass 1 of the loop runs as slots 6–17). Passes 2 and 3 of layers 6–17 are slots 24–35 and 36–47.
- Execution order: slots 0–17, then 24–47, then 18–23 (the coda).
- So **layer 11 = slots 11, 29, 41; layer 17 = slots 17, 35, 47**; slot 5 is layer 5 and slot 23 is layer 23 (the coda, run last).
- The dumped keys agree: the mean |cos| between keys of the same row and head is 0.75–0.89 within {11, 29, 41} and 0.83–0.91 within {17, 35, 47}, and 0.07 for every other pair.

The 8 selections per token run in the order 5, 11, 17, 29, 35, 41, 47, 23. Only an earlier pass can lead, so sharing can only go pass 1 → 2, 3 (`all`) or pass 2 → 3 (`pass3`).

## 2. Offline gate (step 1)

**Method** (`bench/pagesel/offline.py`, CPU only). It reuses lever 22's dumps of real FP16 keys, values and pre-scaled queries of all 8 full-attention slots after a prefill of real text (`bench/results/kv4v2/dump-novel-{16k,64k}`), plus a new 256K dump of the same novel (`bench/results/pagesel/dump-novel-256k`, 8.3 GB, 24 min of GPU) and a 16K dump at prefill width 256 (the noise yardstick). The page format stays KV4 v1, as the engine stores it; only the choice of pages changes:
- Exact attention against decode-style KV4 sparse attention: pages after `far` (the newest ~1K rows) read in full; selected far pages read in full; the other far pages folded as their 4-bit centroid with mass ln 128, as in the engine.
- Selection as in the engine: the WHT2 sketch score (max over the 3 query heads and 8 sub-blocks of q·sketch·scale − sink), top T per KV head, ties to the lower page.
- Queries: ~1,000 per slot (rows every 32/128/512 positions over the whole prompt, plus the last 512 consecutive rows), all 24 heads.
- Metrics: attention-output error Σ|ô−o|²/Σ|o|², KL over the sink and pages, and the share of the far attention mass that lands on selected pages. Pooled as the geometric mean over slots of the ratio to today's selection.
- Checked against lever 22's script: same error and KL for today's selection on the same queries (1.941e-02 / 0.4766 on slot 5, 16K).

Variants:
- `own:T`: each slot's own pick, T pages (`own:24` is today).
- `first:24`: lever 18 as briefed, passes 2 and 3 use pass 1's scores. `p3:24`: only pass 3 uses pass 2's. `prev:24`: each later pass uses the pass before it.
- `mid:24`, `max3:24`: non-causal references (pass 2's pick for all three passes; the max of the three passes' scores).
- `oracle:24`: the 24 pages with the most exact attention mass, the best any scorer could do with 24 pages. `full`: every page read (the 4-bit floor).
- `rep:B`: +B (logit units) for pages picked on the previous row, on the 512 consecutive rows. `rep:1:1:48`: the same with T = 48.
- `g16`: prefill-style, the consecutive rows in 16-row groups (max score over the group, far from the 512-row chunk start); `g16first` with pass-1 sharing.

**Results, the 4 later-pass slots (29, 35, 41, 47)**, error ratio / KL ratio / far mass captured:

| Variant | 16K | 64K | 256K |
|---|---|---|---|
| `own:24` (today) | 1 / 1 / 0.685 | 1 / 1 / 0.409 | 1 / 1 / 0.223 |
| `first:24` (lever 18) | 1.140 / 1.102 / 0.652 | 1.288 / 1.113 / 0.336 | 1.244 / 1.051 / 0.155 |
| `prev:24` | 1.100 / 1.073 / 0.662 | 1.193 / 1.077 / 0.361 | 1.170 / 1.039 / 0.176 |
| `p3:24` | 1.036 / 1.028 / 0.676 | 1.050 / 1.023 / 0.394 | 1.062 / 1.016 / 0.205 |
| `mid:24` (non-causal) | — | 1.050 / 1.023 / 0.394 | 1.062 / 1.016 / 0.205 |
| `max3:24` (non-causal) | — | 1.128 / 1.048 / 0.375 | — |

**Results, all 8 slots:**

| Variant | 16K | 64K | 256K |
|---|---|---|---|
| `own:24` (today) | 1 / 1 / 0.673 | 1 / 1 / 0.357 | 1 / 1 / 0.183 |
| `first:24` (lever 18) | 1.068 / 1.050 | 1.135 / 1.055 | 1.115 / 1.025 |
| `own:32` | — | 0.845 / 0.933 / 0.412 | 0.889 / 0.984 / 0.213 |
| **`own:48`** | **0.558** / 0.429 / 0.879 | **0.646** / 0.820 / 0.499 | **0.739** / 0.950 / 0.264 |
| `own:64` | — | 0.525 / 0.727 / 0.565 | 0.640 / 0.917 / 0.305 |
| `own:96` | — | 0.381 / 0.579 / 0.665 | 0.513 / 0.855 / 0.371 |
| `first:48` | — | 0.737 / 0.880 / 0.464 | 0.835 / 0.992 / 0.224 |
| `p3:48` | — | — | 0.766 / 0.963 / 0.254 |
| `oracle:24` | — | 0.528 / 0.634 / 0.502 | 0.579 / 0.700 / 0.336 |
| `full` | 0.407 / 0.029 / 1 | 0.141 / 0.019 / 1 | 0.076 / 0.020 / 1 |
| `rep:0.5` | — | 0.992 / 0.997 | 0.997 / 1.000 |
| `rep:1` | — | 0.996 / 0.999 | 1.002 / 1.000 |
| `rep:2` | — | 1.044 / 1.013 | — |
| `rep:1:1:48` (vs `own:24`) | — | 0.651 / 0.854 | 0.759 / 0.975 |
| `g16:24` (prefill-style) | — | 1.258 / 1.070 | 1.218 / 1.013 |
| `g16first:24` | — | 1.368 / 1.108 | 1.284 / 1.018 |

All tables: `bench/results/pagesel/gate-tables.md`; per slot: `off-novel-*.txt`.

**The noise yardstick.** The same 16K text dumped at prefill width 256 instead of 512 (a harmless change) moves today's per-slot error by at most ±4 % (geometric mean −1.3 %) and KL by at most ±3 % (`bench/pagesel/yardstick.py`).

What the gate showed:
- **Lever 18 as briefed fails the stop rule.** Passes 2 and 3 reading pass 1's pick raise their error by 14 % (16K), 29 % (64K) and 24 % (256K), 3–7× the yardstick, and capture 5–30 % less far mass. Pass 1's attention differs too much from passes 2 and 3 (key cosine 0.75–0.83 between passes 1 and 3, 0.89–0.91 between 2 and 3).
- **Which pass should lead:** pass 2 is the best single leader (`mid`, +5–6 %), better than the max of all three passes (`max3`, +13 %). But only pass 1 runs before pass 2, so pass 2 can lead only pass 3: that is `pass3`. On slot 41 (layer 11, pass 3) it costs +10 % (16K), +18 % (64K) and +20 % (256K); on slot 47 (layer 17) +4 %, +3 % and +6 %. Over all 8 slots +2–3 %, inside the yardstick's per-slot range but systematic.
- **Lever 19 passes easily.** TOP 48 cuts the error by 44 % (16K), 35 % (64K) and 26 % (256K); the stop rule asked for 20 %. TOP 96: 62 % at 64K, 49 % at 256K. The gain shrinks with length because the attention mass spreads over more pages: at 256K today's 24 pages catch only 18 % of the far mass.
- **Selection is almost the whole error at long context.** Reading every page cuts the error to 0.08× at 256K (0.41× at 16K). The scorer leaves a lot: the 24 best pages by true mass (`oracle:24`) match 64 pages picked by sketch at 64K and beat them at 256K. Better sketches would be another lever.
- **The repeat bonus does nothing for quality** (±1 % at +0.5 and +1, +4 % at +2; an EMA is worse). It raises the overlap with the previous token's pick (at 64K: 0.42 → 0.53 at +0.5 and 0.63 at +1; with T = 48: 0.50 → 0.70), so it could only help the page cache. With TOP 48 and +1, about as many new pages per token are read as with TOP 24 today. **Not built**; worth it only if TOP 48's decode cost comes from page misses (section 6).
- **Prefill selects worse than decode:** 16-row groups sharing one pick, with `far` fixed at the chunk start, give +22–26 % error over decode-style picks. Sharing adds about the same there as in decode.

## 3. What the switches do (step 2)

`bench/pagesel/pagesel.patch` (6 files, +276/−32):

| Switch | Values | Effect |
|---|---|---|
| `INK_KV4_TOP` | unset or empty: 24; 1–128 | far pages per KV head and query group, in `--kv4 sparse` and the migration mode; a snapshot keeps its own |
| `INK_KV4_SHARE_SELECT` | unset, `0`, empty: off; `1` or `all`; `pass3` | which looped passes reuse an earlier pass's selection |
| anything else | | panic at the first selection |

**TOP.** `Selection::new` takes `kv4_top()` instead of 24 in both places (`--kv4 sparse`, migration). The kernels already took `top` as an argument and handle up to 128 (`sp::max_top`); the GPU page cache path takes up to 128 per head (`MAX_GPU_SELECT_PER_HEAD`). The cache log line shows the value.

**Sharing.** Prefill runs the 8 slots layer by layer, each over a chunk in 128-row tiles, so a leader's masks for every tile of a chunk must survive until its followers run. So:
- The selector arguments get a mask pointer (`SparseArgs.masks`). Zero (switch off, or a slot that selects alone): the masks sit after the scores in the selector scratch, as before. Nonzero: in a small pass-shared store, `[looped layer][16 tiles][8 groups][8 KV heads][words]` (32 KiB per tile at 322K, ~1 MiB in all).
- A leader (pass 1 under `all`, pass 2 under `pass3`) scores and picks as usual, but writes its masks into the store entry of its tile (keyed by the tile's first row), stamped with (first row, rows, scratch generation).
- A follower whose entry has the same stamp skips the score and top-k kernels and points its fold, fetch and page-cache lookup at the leader's masks. With any mismatch (a chunk of more than 16 tiles, a reallocated scratch) it selects alone, so it is never wrong; this never happened in the checks below.
- The GPU page-cache lookup (`k_wht_cache_lookup`) gets the mask base and pitch instead of computing them from the scratch layout; with the switch off the values are the same.
- Log lines: `cache: INK_KV4_SHARE_SELECT: …` at start, and `N selections reused from an earlier pass, M made alone` when the selector is dropped.

With both switches unset, the only change on the GPU is 8 more bytes in three argument structs.

## 4. Checks

**Builds** (`inkspren-pagesel/target/`): `inkspren-pagesel` (the switches) and `inkspren-pagesel-nll` (+ `bench/graft/nll_mode.patch`, for KL, forced tokens and NLL).

**Tests.** CPU: `inkspren-core` 55 passed, `inkspren-gpu` 121 passed (one new: `share_roles_follow_the_traversal`). GPU oracle tests (`gputests-1212.log`): 19 pass, 10 fail, the same 10 as the `cuda-2080` baseline.

**Switches unset: parity 9/9 identical** to `land-kv4v2-1212` (`pagesel-off-1212`, same setups; timings 0–4 % slower because the offline analysis was using the CPU).

**Switches on** (`bench/pagesel/smoke.sh`, `cover_job.sh`; `bench/results/pagesel/smoke-1212/`, `ram-1212/`, `mig-1212/`):
- 16.5K, pages on the GPU: TOP 48, 128, `all`, `pass3` and TOP 48 + `pass3` give sane text; `all` reused 636 selections and `pass3` 318, none made alone.
- 16.5K with 256 KV4 pages pinned on the GPU (101 MiB in RAM, decode through the GPU page cache): all six arms sane; `all` reused 892, none alone.
- Default KV8 mode, 68K novel (migrates at row 32,000): every arm migrated and printed its switch line after the migration; `all` reused 2,152, `pass3` 1,076, none alone. KL to the switch-off arm with the same tokens: TOP 48 0.012, TOP 128 0.020, `all` 0.0074, `pass3` 0.0016.
- **Serve park/restore** (`bench/results/park/pagesel-park-*-1212.*`; 16.5K twice per server, width 256, 256 MiB parking): in every arm (off, TOP 48, `all`, TOP 48 + `pass3`) the repeat restored 2,816 rows (196 MB) from RAM and gave the first request's digest (off `2407596be230b8a3`, the same as lever 22's off arm; TOP 48 `26e9dce87feb1a8e`; `all` `bd8904a685f31ed1`; TOP 48 + `pass3` `5b7b1dbfdd94b533`). Sharing reused every follower selection after the restore too.

## 5. Quality

### Teacher-forced KL against an exact cache

`bench/pagesel/kl_ab.sh` (as levers 21b and 22 did it): per prompt, an exact arm (`--kv-exact`) decodes 256 tokens greedily; the KV4 sparse arms replay them in one pinned setup (width 512, cold banks 18–23, 512 GPU pages). Same 7 LongBench prompts of 11–38K. Ratio of mean KL to the off arm, with a block-bootstrap 95 % interval (`bench/kv4v2/kl_paired.py`). Results: `bench/results/pagesel/kl-1212/`.

| Prompt (tokens) | KL off | TOP 48 | TOP 96 | `all` | `pass3` | TOP 48 + `pass3` |
|---|---|---|---|---|---|---|
| `66f37eb9` (11.1K) | 0.0240 | 0.45 | 0.35 | 1.22 | 0.93 | 0.48 |
| `66f78ecf` (16.5K) | 0.0378 | 0.37 | 0.23 | 1.08 | 1.00 | 0.36 |
| `66f55d66` (17.7K) | 0.0190 | 0.83 | 0.76 | 1.60 | 0.99 | 0.79 |
| `66ed2c87` (18.0K) | 0.0070 | 0.93 | 0.73 | 2.58 | 1.52 | 1.43 |
| `66ec3a46` (25.9K) | 0.0070 | 0.41 | 0.28 | 0.85 | 0.83 | 0.41 |
| `6708a096` (35.3K) | 0.0320 | 0.85 | 0.55 | 1.29 | 0.98 | 0.84 |
| `671b08c8` (37.8K) | 0.0638 | 0.54 | 0.38 | 1.22 | 1.00 | 0.54 |
| **pooled** (1,792 steps) | **0.0272** | **0.585 (0.51–0.68)** | **0.423 (0.36–0.50)** | **1.278 (1.15–1.43)** | **0.998 (0.94–1.06)** | **0.600 (0.51–0.71)** |
| steps closer than off | | 1,118 | 1,191 | 746 | 877 | 1,117 |

- **TOP 48 is clearly closer to the exact cache**: −41 %, lower on all 7 prompts, closer on 62 % of steps. TOP 96: −58 %. For scale: lever 22 gave −8 % (not significant) and lever 21b −17 %.
- **`all` is clearly worse**: +28 %, worse on 6 of 7 prompts. This confirms the gate.
- **`pass3` is invisible**: ×1.00. With TOP 48 it doesn't take back TOP 48's gain (0.600 against 0.585).
- The off arm repeats lever 22's off arm (0.0272 pooled; 0.0378 on `66f78ecf`), as parity predicts.

### NLL at 8K–300K

`bench/pagesel/nll_ab.sh` (lever 22's method): the NLL build reads four real texts (a novel, a tax statute, a government handbook, a code repository) and scores the true next token in 4,096-row windows ending at 8K, 32K, 110K and 300K, `--kv4 sparse`, width 512, cold banks 18–23. The noise arm `w256` changes only the prefill width (256 instead of 512), which changes the arithmetic but not the method. Difference = arm − off; negative = the arm predicts the real text better; standard errors from 128-token blocks (`bench/graft/nll_report.py`). Results: `bench/results/pagesel/nll-20261212-201441-1212/`, report `nll-report-1212.txt`.

| Arm | 8K | 32K | 110K | 300K | pooled (65,536 tokens) | tokens better |
|---|---|---|---|---|---|---|
| `w256` (noise) | +0.0003 ± 0.0011 | −0.0020 ± 0.0016 | −0.0027 ± 0.0024 | −0.0020 ± 0.0027 | −0.0016 ± 0.0010 | 49.5 % |
| **TOP 48** | −0.0018 ± 0.0012 | −0.0086 ± 0.0017 | −0.0160 ± 0.0025 | −0.0242 ± 0.0031 | **−0.0127 ± 0.0011** | 50.6 % |
| **TOP 96** | −0.0009 ± 0.0013 | −0.0135 ± 0.0023 | −0.0311 ± 0.0033 | −0.0402 ± 0.0038 | **−0.0214 ± 0.0014** | 52.1 % |

(Mean of the 4 texts, nats per token.)

- **TOP 48 lowers NLL by 8× the noise arm** (−0.0127 against −0.0016), on 15 of 16 windows (the exception: code at 8K, +0.0009 ± 0.0025). The gain grows with length: 8K −0.002, 32K −0.009, 110K −0.016, 300K −0.024. Top-1 accuracy rises at 300K on every text (novel 52.3 → 53.0 %, gov 79.2 → 80.1 %).
- **TOP 96 doubles it again at 110K and up** (300K −0.040; gov −0.056, novel −0.062).
- For scale: lever 22 (`docs/engine/KV4_V2.md`) gave −0.0038 ± 0.0012 with no growth with length; its noise arm gave −0.0028 ± 0.0015 on two texts. Nothing lossy measured here has moved NLL this much.
- `all` and `pass3` were not run here: KL already showed `all` worse and `pass3` the same as off.

## 6. Speed

`bench/pagesel/speed_forced.sh`: `--kv4 sparse`, drafter off, unpinned (as a user runs it), CPU idle (the offline analysis paused). One greedy run of the off arm writes its 256 tokens; every arm replays them, so decode speed compares the same text. 16.5K and 64K: two rounds, the rounds agree within 0.3 %. 322K (`lbv2_66fcffd9`, 2.6 GB of KV4 pages in RAM, read through the GPU page cache): one run per arm, the token-writing run as `off`. Results: `bench/results/pagesel/speed-1212/`, `speed322-1212/`.

| Prompt | off: prefill / decode (tok/s) | TOP 48 | TOP 96 | `all` | `pass3` |
|---|---|---|---|---|---|
| `66f78ecf` (16.5K, pages on the GPU) | 1,595 / 61.31 | −0.9 % / −0.3 % | −1.7 % / −1.8 % | +0.6 % / +0.6 % | +0.3 % / +0.3 % |
| `novel64k` (68.1K, pages on the GPU) | 1,040 / 66.02 | −1.0 % / −1.1 % | −2.8 % / −3.2 % | +1.3 % / +0.5 % | +0.6 % / +0.4 % |
| `66fcffd9` (322K, pages in RAM) | 1,130 / 58.56 | −3.7 % / −3.3 % | −10.2 % / −10.6 % | +7.6 % / +1.9 % | +4.1 % / +1.0 % |

- **TOP 48 is cheap at game and coding sizes** (about 1 % at 16–64K) and costs 3–4 % at 322K: +11 s of prefill and +0.6 ms per token.
- **TOP 96 costs about 3× TOP 48**, in line with the pages it adds (72 against 24): 2–3 % at 64K, 10–11 % at 322K (+33 s prefill, +2.0 ms per token).
- **Sharing saves what the selector costs:** at 322K `all` saves 20 s of prefill (7.6 %), `pass3` 11 s (4.1 %); at 16–64K under 1.5 %. Decode gains 1–2 % at 322K.
- **TOP 48 + `pass3` at 322K** (one more run, same tokens): 1,118 / 57.28 tok/s, −1.0 % prefill and −2.2 % decode against off; 5,434 selections reused, none alone.
- **`pass3` about pays for TOP 48 at 322K** (+4.1 % against −3.7 % prefill; +1.0 % against −3.3 % decode). At 16–64K it covers a third of TOP 48's ~1 %.
- Sharing logged every follower selection as reused (`all` 10,964 at 322K, `pass3` 5,482), none made alone.
- The pinned KL runs agree where the CPU was idle (the 25.9–37.8K prompts): TOP 48 −0.8 to −1.2 % prefill and −0.3 to −0.8 % decode; TOP 96 −1.6 to −2.6 % and −2.5 to −3.0 %. Peak VRAM is the same in every arm (sharing +0–2 MiB).

## 7. Recommendation

**Lever 19, TOP 48: make it the default** (`INK_KV4_TOP` stays as the switch; `INK_KV4_TOP=24` gives today's behaviour).
- The gain is clear on every measure: offline attention error −26 to −44 %, KL to an exact cache −41 % (interval 32–49 %, all 7 prompts), NLL −0.0127 nats pooled (8× the noise arm), and −0.024 at 300K.
- The cost is small where the main goal works (16–64K: about 1 %) and 3–4 % at 322K.
- It changes greedy tokens, so new parity references are needed after landing.
- **Recall check, queued as Q24** (`GPU_QUEUE.md`, 1 h 40 min): the 322K glossary item, 4 seeds per arm. It was left out of this series to stay under ~5 h of GPU. A recall loss from reading more pages exactly is unlikely; Q24 confirms it rather than gates it. **Dropped 2026-12-19** (user): with TOP 48 already the default on KL and NLL evidence, 4 seeds on one item couldn't change the decision.
- TOP 96 gains about 1.7× as much (NLL −0.021, 300K −0.040; KL −58 %) but costs 10–11 % at 322K and 2–3 % at 64K. Worth it for long-context work where quality matters more than speed; as a switch only. TOP 64 was not measured on the GPU (offline it falls between 48 and 96: −36 to −48 % error).

**Lever 18 as briefed (`all`): drop.** Pass 1's pick is wrong for passes 2 and 3: KL +28 %, so NLL was not run. It saves 7.6 % of prefill at 322K, under 1.5 % at 16–64K.

**Lever 18, `pass3` variant: land as a switch, off by default** (with lever 19's patch; they share the code). Quality looks the same (KL ×1.00, interval 0.94–1.06), but it saves under 1 % at game and coding sizes; the gain is long prefills (+4.1 % at 322K). Offline it raises slot 41's error 10–20 %, so default-on would need an NLL run first. Dropping it instead removes most of the patch (the shared mask store, the mask pointer and the skipped selector launches), leaving lever 19 a few lines; the orchestrator can choose.

**Repeat bonus: drop.** No quality gain offline (±1 %). It only raises page reuse between tokens, and TOP 48's decode cost with pages in RAM is 3.3 % at 322K, so little is left for it to win back.

**Next lever this points to:** the sketch scorer. At 256K, today's 24 pages catch 18 % of the far attention mass, and the 24 best pages by true mass (`oracle:24`) would beat 64 pages picked by sketch. A better scorer (more sketch bits, or a second pass that re-ranks ~96 candidates with the 4-bit keys) could give TOP 96's quality at TOP 24–48's cost.

## 8. Files

- Engine: worktree `inkspren-pagesel/`, branch `page-select` on `c7e13ce`, uncommitted; the diff is also `bench/pagesel/pagesel.patch`. Binaries `target/inkspren-pagesel`, `target/inkspren-pagesel-nll`.
- Scripts (`bench/pagesel/`): `offline.py` (the gate), `summary.py`, `yardstick.py`, `dump_job.sh` (dumps, with lever 22's dump build), `check_job.sh` (GPU tests, parity, smoke), `smoke.sh`, `cover_job.sh` (pages in RAM, migration, park/restore), `kl_ab.sh`, `nll_ab.sh`, `speed_forced.sh`, `arms.sh`, `chain1.sh`, `chain2.sh`. Python scripts need numpy: `tests/ai-plays-pokemon/.venv/bin/python3 -I`.
- Results: `bench/results/pagesel/`, 22 GB in all: the 256K dump `dump-novel-256k` (8.3 GB) and the NLL logit dumps `nll-20261212-201441-1212/` (13 GB) can be deleted once nobody needs to re-run the reports; the 16K width-256 dump is 0.7 GB; everything else 2 MB. Lever 22's dumps in `bench/results/kv4v2/` were only read.
- GPU time: 4 h 4 min (dumps 26 min, tests and parity 5, coverage 23, KL 30, speed 16.5K/64K 17, speed 322K 24 + 4, NLL 116). Q24 would add up to 1 h 40 min.

## 9. Landing (2026-12-12)

- The user had TOP 48 landed as the default before the Q24 recall check: commit `c297c34` on `cuda-2080` (the session's diff plus the default 24 → 48), shared binary rebuilt 22:59. `INK_KV4_SHARE_SELECT` is in the commit, off by default. Old binary kept as `bench/results/bins/inkspren-c7e13ce`.
- Parity on the rebuilt binary:
  - Default (`land-top48-1212`): 7/9 identical to `land-kv4v2-1212`. The two long KV4 prompts differ, as expected; KV8 and short prompts don't. 16.5K KV4: prefill 10.60 → 10.68 s, decode unchanged. 48K with KV in RAM: prefill 66.3 → 67.2 s, decode 69.8 → 68.7 tok/s, 769 → 949 MiB read from RAM.
  - `INK_KV4_TOP=24` (`land-top48-t24-1212`): 9/9 identical to `land-kv4v2-1212`.
- GPU tests: the same 10 known failures as before.
- Q24 (`GPU_QUEUE.md`) now runs on the shared binary with `INK_KV4_TOP=24` and `48` set explicitly. (Dropped 2026-12-19, never run.)

