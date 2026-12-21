# Lever 21 and Lever 23 Evaluations (2026-12-09)

Evaluations of lever 21b (`INK_KV4_RECENT=1`), lever 21a (`INK_WHT_NO_CENTROIDS=1`), and lever 23 (precision graft G2 on AIME 2025), run by `Antigravity-Gemini-4-Neon-Inkling-Eval` on `2026-12-09`.

## Summary and verdicts

- **Lever 21b (`INK_KV4_RECENT=1` — FP16 recent window under `--kv4 sparse`): not clearly outside the noise floor; keep off by default.**
  Across 65,536 tokens (4 texts × 4 contexts at 8K–300K), the pooled NLL difference against `off` is **−0.00341 ± 0.00103 nats** (top-1 `0.6984 → 0.6987`, KL `0.0116 → 0.0404`). Changing only the prefill width from 512 to 256 (`w256`, a harmless arithmetic noise floor) shifts NLL by **−0.00277 ± 0.00150 nats** pooled across `novel` + `code` (`−0.00506 ± 0.00250` on `novel` alone, up to `−0.0118` in a single 4K window) with KL `0.0099 → 0.0560`. Because lever 21b sits inside that floor while slowing 304K prefills by **5.0–5.9%** and using **+40 MiB** of VRAM, the NLL data does not justify turning it on by default.

- **Lever 21a (`INK_WHT_NO_CENTROIDS=1` — centroid fold off): clearly worse than `off`; keep the centroid fold on.**
  Across the same 65,536 tokens, turning off the centroid fold worsens NLL by **+0.00716 ± 0.00128 nats** pooled (5.6 SE above zero, opposite sign to `w256`, `centoff` better on only `42.5%` of tokens). Crucially, the loss grows monotonically with context length as unselected far pages accumulate: `+0.00077 ± 0.00103` at 8K, `+0.00286 ± 0.00182` at 32K, `+0.00746 ± 0.00270` at 110K, and **+0.01753 ± 0.00382 nats** at 300K (up to `+0.02996` nats / KL `0.1072` on `novel` 300K). Although skipping the fold speeds 304K prefills by **5.5–6.9%**, it measurably degrades long-context predictions outside the noise floor.

- **Lever 23 (precision graft G2 vs base on AIME 2025): no score gain, and does NOT reproduce MRCR's −38% shorter outputs.**
  On 30 AIME 2025 problems (KV8, temperature `0.7`, seed `42`, cap `65,536`, `INK_COLD_BANKS=18-23`), base scored **28/30 (93.3%)** and G2 scored **27/30 (90.0%)** (2 base-only passes, 1 G2-only pass; exact McNemar `p = 1.000`). Paired output length was essentially unchanged and slightly higher with G2: **338,135 → 357,748 total tokens (+5.8%)**, median `5,642 → 5,578`, median per-task `G2/base` ratio **1.08** (`1.079`), geometric mean `1.026`, shorter on `12/30` items (on the 26 items passing in both arms: `+3.7%` total, median ratio `1.079`, shorter `10/26`).

---

## 1. Build and gates (Step 1)

Combined worktree `inkspren-nlleval/` (branch `nll-eval` on `cuda-2080` @ `b48fabd`), applying three uncommitted diffs with no conflicts and all switches off by default:
- `git -C inkspren-graft diff` (`lib.rs`, `schedule/mod.rs`: `check` NLL readout mode and `--kv4` support).
- `bench/results/recent/kv4-recent.diff` (`cache/pager/wht.rs`, `lib.rs`, `schedule/mod.rs`: `INK_KV4_RECENT=1`).
- `git -C inkspren-centoff diff` (`cache/pager/wht.rs`, `kernels/wht_attention.hip`: `INK_WHT_NO_CENTROIDS=1`).

Built with `--no-default-features --features cuda,iq3,q4,serve` (binary sha256 prefix `fa3c6a8dc36fd949`).

- **CPU unit tests:** `inkspren-core` **55/55** passed (1 ignored); `inkspren-gpu` **116/116** passed (23 ignored).
- **Gate 1 (parity, switches unset):** `bench/parity.py run --spill --label nlleval-off-1209` vs `land-swadef-1208` gave `7/9 identical` + `2 SETUP` (`kv4/lbv2_66f78ecf` widths `[896] → [1024]`, `kv4-spill/lbv2_66f599ef` cold banks `[19, 20, 21, 23] → [20, 21, 22, 23]`) because the card had 40 MiB more free VRAM (`vram_used_before_mib` `50` vs `90` MiB). Re-running the shared `b48fabd` binary back-to-back (`shared-swadef-1209` vs `nlleval-off-1209`) gave **9/9 identical** with matching setups and digests.
- **Gate 2 (NLL readout reproduction):** `bench/graft/nll.sh gate-code` (`code-base` at `8K/32K/110K`, `bench/results/graft/nll-20261209-035825-gate-code/`) produced `code-base.nll` and `code-base.nll.lp32` **byte-identical** (`cmp` exit 0) to `bench/results/graft/nll-20261209-011025-g2/`.

---

## 2. Teacher-forced NLL for levers 21b and 21a (Step 2)

### Method

All runs used `bench/graft/nll_switches.sh` with the base model (`models/Inkling-2-Mini-UD-IQ2_XXS.gguf`), `inkspren-nlleval/target/release/inkspren`, `--kv4 sparse`, and pinned setup (`INK_PREFILL_WIDTH=512` except `w256` at `256`, `INK_COLD_BANKS=18-23`, `INK_KV4_GPU_PAGES=512`, `INK_KV_RESERVE_MIB=512`, `INK_NLL_DUMP_ROWS=256`).

All four token files in `bench/results/graft/docs/` already exceed 450K tokens (`novel` 617,359, `legal` 452,308, `gov` 555,020, `code` 858,368). Every run prefilled to `rows_end = 304,095`, scoring four 4,096-token windows per text (`8192:4096,32768:4096,110000:4096,300000:4096`, 16,384 scored tokens per text, 65,536 tokens per arm). Results directory: `bench/results/graft/nll-switches-20261209-040142-21ab/`.

Verification across all 13 runs:
- Zero `pinned setup not held` warnings in any `.err` log.
- `recent` logs all reported `INK_KV4_RECENT=1: newest 1280 full-attention rows stay FP16 (8 slots, 40.0 MiB)`; free VRAM before wide arena dropped from `463` to `423 MiB`, still fitting `width 512` (`need(512)=321 MiB`).
- `centoff` logs all reported `KV4 sparse: centroid fold off (INK_WHT_NO_CENTROIDS=1)`.
- `novel-off` reproduced `nll-20261209-011025-g2/novel-base` to every printed digit across all 4 windows; `legal/gov/code-off` matched `nll-20261209-011025-g2` identically at `8K` and `32K` (and within `0.0007` at `110K`, where `rows_end=304095` uses a `395 MiB` reserve vs `316 MiB` at `rows_end=114095`).
- `MemAvailable` stayed between `10 GiB` (mid-prefill) and `12.2–13.2 GiB` (between runs).

### Noise floor: prefill width 256 vs 512 (`w256`)

Combining `novel` (from `bench/results/graft/nll-20261209-011025-g2/novel-{base,base_w256}`, `docs/engine/PRECISION_GRAFT.md` §6a) and `code` (this run, `code-{off,w256}`), over 32,768 scored tokens:

| Text | Context | NLL off | NLL w256 | Diff (± SE) | Top-1 off / w256 | Same argmax | KL(off‖w256) |
|---|---|---|---|---|---|---|---|
| novel | 8K | 1.66527 | 1.66417 | −0.00110 ± 0.00235 | 0.6218 / 0.6189 | 96.41 % | 0.01130 |
| novel | 32K | 2.46231 | 2.46251 | +0.00020 ± 0.00260 | 0.5159 / 0.5117 | 94.46 % | 0.01880 |
| novel | 110K | 2.02090 | 2.00910 | −0.01180 ± 0.00644 | 0.5410 / 0.5442 | 89.31 % | 0.05294 |
| novel | 300K | 2.06654 | 2.05902 | −0.00753 ± 0.00680 | 0.5269 / 0.5198 | 87.72 % | 0.06536 |
| code | 8K | 0.43574 | 0.43885 | +0.00312 ± 0.00318 | 0.8821 / 0.8818 | 98.10 % | 0.00846 |
| code | 32K | 0.38300 | 0.38767 | +0.00468 ± 0.00253 | 0.9026 / 0.8984 | 97.92 % | 0.01002 |
| code | 110K | 0.75640 | 0.74646 | −0.00994 ± 0.00379 | 0.8235 / 0.8247 | 95.26 % | 0.01975 |
| code | 300K | 1.02523 | 1.02547 | +0.00024 ± 0.00373 | 0.6758 / 0.6772 | 95.26 % | 0.04666 |
| **novel pooled** | 16,384 | — | — | **−0.00506 ± 0.00250** | — | 91.98 % | 0.03710 |
| **code pooled** | 16,384 | — | — | **−0.00048 ± 0.00167** | — | 96.64 % | 0.02122 |
| **combined pooled** | **32,768** | — | — | **−0.00277 ± 0.00150** | 0.6862 / 0.6846 | **94.31 %** | **0.02916** |

Combined `w256` by context: `8K` `+0.00101 ± 0.00198` (KL `0.00988`), `32K` `+0.00244 ± 0.00181` (KL `0.01441`), `110K` `−0.01087 ± 0.00374` (KL `0.03634`), `300K` `−0.00364 ± 0.00388` (KL `0.05601`). Single 4K windows shift by up to `−0.0118` nats (`novel` 110K) and `−0.0099` nats (`code` 110K) from harmless FP reordering alone.

### Lever 21b (`INK_KV4_RECENT=1`) vs `off`

| Text | Context | NLL off | NLL recent | Diff (± SE) | Top-1 off / recent | Same argmax | KL(off‖recent) |
|---|---|---|---|---|---|---|---|
| novel | 8K | 1.66527 | 1.66164 | −0.00363 ± 0.00170 | 0.6218 / 0.6204 | 96.36 % | 0.01012 |
| novel | 32K | 2.46231 | 2.45787 | −0.00444 ± 0.00292 | 0.5159 / 0.5142 | 94.31 % | 0.02243 |
| novel | 110K | 2.02090 | 2.01431 | −0.00659 ± 0.00747 | 0.5410 / 0.5432 | 89.75 % | 0.05073 |
| novel | 300K | 2.06654 | 2.05927 | −0.00727 ± 0.00630 | 0.5269 / 0.5208 | 87.60 % | 0.06413 |
| legal | 8K | 1.52685 | 1.52135 | −0.00550 ± 0.00209 | 0.6414 / 0.6416 | 96.90 % | 0.00813 |
| legal | 32K | 1.21030 | 1.20499 | −0.00531 ± 0.00273 | 0.6938 / 0.6931 | 94.68 % | 0.01288 |
| legal | 110K | 2.03550 | 2.02741 | −0.00810 ± 0.00412 | 0.5698 / 0.5693 | 93.19 % | 0.02146 |
| legal | 300K | 1.57362 | 1.57312 | −0.00049 ± 0.00593 | 0.6406 / 0.6423 | 92.77 % | 0.04778 |
| gov | 8K | 0.94306 | 0.94586 | +0.00279 ± 0.00231 | 0.7400 / 0.7397 | 96.80 % | 0.02060 |
| gov | 32K | 0.76749 | 0.77325 | +0.00575 ± 0.00251 | 0.7971 / 0.7981 | 96.44 % | 0.03310 |
| gov | 110K | 0.69868 | 0.69465 | −0.00403 ± 0.00494 | 0.8149 / 0.8174 | 95.00 % | 0.01518 |
| gov | 300K | 0.78038 | 0.76969 | −0.01069 ± 0.00548 | 0.7866 / 0.7927 | 94.31 % | 0.02879 |
| code | 8K | 0.43574 | 0.43434 | −0.00140 ± 0.00215 | 0.8821 / 0.8833 | 98.12 % | 0.00763 |
| code | 32K | 0.38300 | 0.38304 | +0.00005 ± 0.00266 | 0.9026 / 0.9014 | 98.10 % | 0.00996 |
| code | 110K | 0.75640 | 0.75109 | −0.00531 ± 0.00370 | 0.8235 / 0.8228 | 95.43 % | 0.01357 |
| code | 300K | 1.02523 | 1.02490 | −0.00033 ± 0.00316 | 0.6758 / 0.6782 | 95.73 % | 0.02082 |

Pooled by context (16,384 tokens each) and overall (65,536 tokens):

| Context | Tokens | Diff (± SE) | Top-1 off → recent | Same argmax | Mean KL(off‖recent) |
|---|---|---|---|---|---|
| 8K | 16,384 | −0.00193 ± 0.00104 | 0.7213 → 0.7213 | 97.05 % | 0.01162 |
| 32K | 16,384 | −0.00099 ± 0.00136 | 0.7274 → 0.7267 | 95.88 % | 0.01959 |
| 110K | 16,384 | −0.00601 ± 0.00263 | 0.6873 → 0.6882 | 93.34 % | 0.02524 |
| 300K | 16,384 | −0.00469 ± 0.00268 | 0.6575 → 0.6585 | 92.60 % | 0.04038 |
| **All** | **65,536** | **−0.00341 ± 0.00103** | **0.6984 → 0.6987** | **94.72 %** | **0.02421** |

- `recent` is better on `50.6%` of tokens overall.
- **Comparison to noise floor:** The pooled difference (`−0.00341 ± 0.00103`) overlaps both the combined `w256` floor (`−0.00277 ± 0.00150`) and the `novel`-only floor (`−0.00506 ± 0.00250`), every single window stays within `[−0.0107, +0.0058]` nats, and KL (`0.012 → 0.040`) is no larger than `w256` (`0.010 → 0.056`). So lever 21b is **not clearly outside the noise floor** here.

### Lever 21a (`INK_WHT_NO_CENTROIDS=1`) vs `off`

| Text | Context | NLL off | NLL centoff | Diff (± SE) | Top-1 off / centoff | Same argmax | KL(off‖centoff) |
|---|---|---|---|---|---|---|---|
| novel | 8K | 1.66527 | 1.66434 | −0.00093 ± 0.00191 | 0.6218 / 0.6196 | 96.41 % | 0.00803 |
| novel | 32K | 2.46231 | 2.46135 | −0.00096 ± 0.00360 | 0.5159 / 0.5139 | 93.90 % | 0.03052 |
| novel | 110K | 2.02090 | 2.03158 | +0.01067 ± 0.00784 | 0.5410 / 0.5359 | 87.06 % | 0.07385 |
| novel | 300K | 2.06654 | 2.09650 | +0.02996 ± 0.00939 | 0.5269 / 0.5188 | 83.59 % | 0.10721 |
| legal | 8K | 1.52685 | 1.52739 | +0.00054 ± 0.00198 | 0.6414 / 0.6414 | 97.09 % | 0.00460 |
| legal | 32K | 1.21030 | 1.21100 | +0.00070 ± 0.00388 | 0.6938 / 0.6963 | 93.60 % | 0.01346 |
| legal | 110K | 2.03550 | 2.04731 | +0.01181 ± 0.00398 | 0.5698 / 0.5693 | 90.97 % | 0.03589 |
| legal | 300K | 1.57362 | 1.59591 | +0.02230 ± 0.00742 | 0.6406 / 0.6345 | 89.84 % | 0.08730 |
| gov | 8K | 0.94306 | 0.94125 | −0.00181 ± 0.00211 | 0.7400 / 0.7412 | 97.07 % | 0.01965 |
| gov | 32K | 0.76749 | 0.77720 | +0.00971 ± 0.00371 | 0.7971 / 0.7939 | 95.87 % | 0.02402 |
| gov | 110K | 0.69868 | 0.70706 | +0.00838 ± 0.00459 | 0.8149 / 0.8149 | 94.68 % | 0.01971 |
| gov | 300K | 0.78038 | 0.79645 | +0.01607 ± 0.00830 | 0.7866 / 0.7866 | 92.92 % | 0.04487 |
| code | 8K | 0.43574 | 0.44101 | +0.00527 ± 0.00224 | 0.8821 / 0.8831 | 98.24 % | 0.00597 |
| code | 32K | 0.38300 | 0.38500 | +0.00200 ± 0.00330 | 0.9026 / 0.9006 | 97.85 % | 0.01057 |
| code | 110K | 0.75640 | 0.75539 | −0.00101 ± 0.00428 | 0.8235 / 0.8218 | 94.41 % | 0.02078 |
| code | 300K | 1.02523 | 1.02703 | +0.00180 ± 0.00460 | 0.6758 / 0.6746 | 93.43 % | 0.03713 |

Pooled by context (16,384 tokens each) and overall (65,536 tokens):

| Context | Tokens | Diff (± SE) | Top-1 off → centoff | Same argmax | Mean KL(off‖centoff) |
|---|---|---|---|---|---|
| 8K | 16,384 | +0.00077 ± 0.00103 | 0.7213 → 0.7213 | 97.20 % | 0.00956 |
| 32K | 16,384 | +0.00286 ± 0.00182 | 0.7274 → 0.7262 | 95.31 % | 0.01964 |
| 110K | 16,384 | +0.00746 ± 0.00270 | 0.6873 → 0.6855 | 91.78 % | 0.03756 |
| 300K | 16,384 | **+0.01753 ± 0.00382** | 0.6575 → 0.6536 | 89.95 % | 0.06913 |
| **All** | **65,536** | **+0.00716 ± 0.00128** | **0.6984 → 0.6967** | **93.56 %** | **0.03397** |

- `centoff` is better on only `42.5%` of tokens overall.
- **Comparison to noise floor:** At `+0.00716 ± 0.00128` nats pooled (5.6 SE worse, opposite sign to `w256`) and `+0.01753 ± 0.00382` at 300K (`novel` 300K `+0.0300`, `legal` 300K `+0.0223`, `gov` 300K `+0.0161`), lever 21a is **clearly worse** and clearly outside the noise floor.

### Prefill + readout times (304,095 tokens per run)

| Text | `off` (w512) | `recent` (w512) | `centoff` (w512) | `w256` (w256) |
|---|---|---|---|---|
| novel | 501.1 s (wall 504.9 s) | 526.4 s (+5.0 %, wall 532.7 s) | 466.7 s (−6.9 %, wall 471.8 s) | 666.6 s (+34.5 % in `g2` dir) |
| legal | 492.5 s (wall 496.3 s) | 521.5 s (+5.9 %, wall 525.9 s) | 464.7 s (−5.6 %, wall 468.5 s) | — |
| gov | 497.1 s (wall 501.5 s) | 525.5 s (+5.7 %, wall 529.3 s) | 467.7 s (−5.9 %, wall 471.8 s) | — |
| code | 479.8 s (wall 483.6 s) | 508.0 s (+5.9 %, wall 512.7 s) | 453.3 s (−5.5 %, wall 457.8 s) | 639.0 s (+33.2 %, wall 643.4 s) |

---

## 3. AIME 2025: base against G2 (Step 3)

### Setup and log checks

Run with `bench/evals.py run aime_2025 --kv kv8 --seed 42 --env INK_COLD_BANKS=18-23` using the shared binary `inkspren/target/release/inkspren` (`b48fabd`), effort `medium`, temperature `0.7`, `max_tokens = 65,536`, 30 items:
- **Base (`--tag graft-base`):** `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` — serve log verified `6074123392 packed IQ2 weight bytes resident, cold expert banks [18, 19, 20, 21, 22, 23] (pinned)`, `0` `pinned setup not held`, `4` `Full KV migrated` events (all at row `29,120`).
- **G2 (`--tag graft-g2`):** `models/Inkling-2-Mini-UD-IQ2_XXS-G2.gguf` — serve log verified `6089710976 packed IQ2 weight bytes resident, cold expert banks [18, 19, 20, 21, 22, 23] (pinned)` (+14.87 MiB), `0` `pinned setup not held`, `4` `Full KV migrated` events (1 at row `29,120`, 3 at row `27,392`).

### Scores, flips, and paired output tokens

| Metric | Base (`graft-base`) | G2 (`graft-g2`) | Difference / ratio |
|---|---|---|---|
| Passed | **28/30 (93.3%)** | **27/30 (90.0%)** | −1 (McNemar exact `p = 1.000`) |
| Flips | 2 only base (`aime_2025_28`, `aime_2025_30`) | 1 only G2 (`aime_2025_15`) | 3 discordant of 30 |
| Total output tokens (30 items) | 338,135 | 357,748 | **+5.8 %** |
| Mean / median output tokens | 11,271 / 5,642 | 11,925 / 5,578 | paired median `G2/base` **1.08** (geomean `1.026`) |
| Shorter vs longer items | — | — | G2 shorter on **12/30**, longer on **18/30** |
| Both-pass subset (26 items) | 158,842 total | 164,767 total | **+3.7 %** (median ratio `1.079`, geomean `1.019`, shorter `10/26`) |
| Task wall / throughput | 5,695.4 s (1.58 h), 59.4 tok/s | 5,975.0 s (1.66 h), 59.9 tok/s | +280 s |

**Answer to MRCR comparison (`docs/engine/PRECISION_GRAFT.md` §7):** On 8 MRCR chats, G2 wrote 38% fewer output tokens; **AIME 2025 does not show that effect** — G2 wrote `+5.8%` more tokens overall (`+3.7%` on the 26 shared passes, median per-task ratio `1.08`).

### Non-passing / capped / runaway items

| Item | Arm | Result | Stop reason | Output tokens | Wall | Notes |
|---|---|---|---|---|---|---|
| `aime_2025_14` | base | FAIL (`got=''`, `exp='60'`) | `max_tokens` | 65,536 | 1,120 s | Hit 65K cap |
| `aime_2025_14` | G2 | FAIL (`got=''`, `exp='60'`) | `runaway_abort` | 29,527 | 531 s | `lines`: 61 lines, `0.85` templated (`q_a=0*` / `t=0.0.`) |
| `aime_2025_15` | base | FAIL (`got='441'`, `exp='735'`) | `end_turn` | 50,770 | 873 s | Wrong final answer; G2 passed in 38,128 tokens |
| `aime_2025_28` | G2 | FAIL (`got=''`, `exp='248'`) | `max_tokens` | 65,536 | 1,107 s | Hit 65K cap; base passed in 33,237 tokens |
| `aime_2025_30` | G2 | FAIL (`got=''`, `exp='240'`) | `loop_abort` | 59,790 | 1,001 s | `loop_abort: '? 1,'`; base passed in 29,750 tokens |

---

## 4. GPU time and files (2026-12-09)

All GPU runs executed via `./gpu.sh run` at the default `245 W` power limit (logged in `.gpu/history.log` and `bench/results/gpu/`):

| Job | Time (`.gpu/history.log`) | Exact wall | Notes |
|---|---|---|---|
| `parity-nlleval-off` | 3 min | 3 m 15 s | `nlleval-off-1209` vs `land-swadef-1208` |
| `parity-shared-1209` | 3 min | 3 m 12 s | `shared-swadef-1209` vs `nlleval-off-1209`: 9/9 identical |
| `nll-gate-code` | 3 min | 3 m 11 s | `code-base` byte-identical to `nll-20261209-011025-g2` |
| `nll-lever21ab` | 110 min | 1 h 50 m 01 s | 13 runs (4 texts × 3 arms + `code-w256`) |
| `aime-graft-base` | 95 min | 1 h 35 m 04 s | 30/30 ok (`28/30`) |
| `aime-graft-g2` | 99 min | 1 h 39 m 43 s | 30/30 ok (`27/30`) |
| **Total** | **313 min (5 h 13 min)** | **5 h 14 m 26 s** | — |

Files created/written:
- Engine worktree: `inkspren-nlleval/` (branch `nll-eval` on `b48fabd`, uncommitted, listed in `.gitignore`).
- Scripts: `bench/graft/nll_switches.sh`, `bench/graft/nll_switches_summary.py`.
- Results:
  - `bench/results/parity/nlleval-off-1209.*`, `bench/results/parity/shared-swadef-1209.*`
  - `bench/results/graft/nll-20261209-035825-gate-code/`
  - `bench/results/graft/nll-switches-20261209-040142-21ab/`
  - `bench/results/evals/eval_aime_2025_iq2_xxs_kv8_graft-{base,g2}.{jsonl,serve.err}`
