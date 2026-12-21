# Lever 22: KV4 format v2 (mean-centred keys, 16-level grid)

**Summary (2026-12-12).** `INK_KV4_V2` changes the 4-bit WHT pages of KV4: all 16 code levels with a slightly clipped step ("grid"), and keys stored minus a fixed per-model mean key, with q·μ folded into the attention sink ("centring"). `1` turns on both, `grid` or `center` one.
- **Off is unchanged:** parity 9/9 identical to `land-dense-1212`.
- **On works:** `--kv4 sparse` prefill and decode, spilled pages, the GPU page cache, sketches, summaries and centroids, the default mode's KV8 → KV4 migration, and serve's park/restore (exact). GPU tests pass (same 10 known failures as `cuda-2080`).
- **No speed cost:** with the same tokens, prefill and decode stay within ±0.4 % at 11–64K, and prefill to 304K within 0.1 %. VRAM: +32 KiB.
- **Each page is more accurate:** on real keys and values, the attention error falls 26–29 % when every page is read.
- **The model barely notices:** under sparse selection the unselected pages dominate the error. KL to an exact cache is −8 % (interval −20 % to +5 %) on 7 prompts of 11–38K. NLL at 8K–300K is −0.0038 ± 0.0012 nats, the size of a harmless change. Centring adds nothing measurable over the grid.
- **Recommendation: don't make it the default** (section 5).

Agent: Claude-Opus-Inkling-KV4v2. Engine worktree `inkspren-kv4v2/`, branch `kv4-v2` on `cuda-2080` @ `2dcbfb7`, uncommitted. Switch: `INK_KV4_V2` (default off).

## 1. The idea and where the 1.76× comes from

Lever 22 proposed two changes to the 4-bit WHT pages of `--kv4 sparse`:
- **Mean-centred keys.** Subtract a per-head mean key μ from every key before it is quantized, and fold the constant q·μ into the attention sink, so attention is unchanged apart from the quantization error.
- **A 16-level clipped grid.** v1 uses 15 levels (codes −7..7, scale = max/7) and never clips. A grid that uses all 16 codes and clips the largest values a little has a lower mean squared error.

**Upstream's 1.76×** is in `inkspren/docs/technical_report.html` (the WHT KV section and its ablation table). What it measured:
- A live 48-layer ablation on the Metal GPU, Q4_K_M model, 4,096-token prompt, 16 decode steps, KL against the exact cache.
- Codec WHT-K3V2: **3-bit** Lloyd-Max keys and **2-bit** values, top-8 of 48 far pages (16.7 % read).
- "DC key mean subtraction cut KL by 1.76× (0.0319 → 0.0181)". The mean held 24–37 % of the key energy (49.6 % at slot 0, head 0).
- μ was calibrated from the first n tokens of the same prompt (`k_compute_k_dc_mean` in `inkspren-metal/src/kernels/batch_opt.metal`); the sink fold is `eff_sink = sink − dot(q_scaled, μ)` in `k_kvprep_wht_write`.

So the 1.76× is for a coarser codec (3-bit keys, 8 of 48 pages) on a short prompt. Our KV4 has 4-bit keys and reads 24 far pages, so we expected less. The same report's 4-bit table already shows uniform → WHT Lloyd-Max going from KL 0.0164 to 0.0115.

## 2. Offline gate (step 1)

**Method** (`bench/kv4v2/offline.py`). A dump build (`bench/kv4v2/dump_nll.patch`, `INK_KV4_DUMP`) writes the real FP16 keys, values and pre-scaled queries of the 8 full-attention slots after a prefill of real text: a novel (the first ~16K and ~64K tokens of `novel64k.txt`) and Rust source code. The script quantizes them on the CPU with the engine's own sign hash, WHT-128 and 128-row page layout, and compares each variant with exact attention for 256 sampled query rows × 24 heads per slot:
- **full:** every page read (like `--kv4 full`);
- **sparse:** decode-style selection: 2-bit sketches, top-24 far pages per KV head, centroids for the rest, the newest 1,024 rows exact (like `--kv4 sparse` in decode).

Metrics: attention-output error (Σ|ô−o|² / Σ|o|²) and KL of the attention weights (sink + keys, or sink + pages). Results are pooled over the 8 slots as a geometric mean of the ratios to v1.

**16K novel, ratio to v1 (lower is better):**

| Variant | Output error, full | Output error, sparse | KL, full |
|---|---|---|---|
| grid, mid-rise (codes ±0.5..±7.5, scale 0.88·max/7.5) | 0.795 | 0.851 | 0.752 |
| grid, integer (codes −8..7, scale 0.88·max(max/7, −min/8)) | 0.810 | 0.864 | 0.773 |
| centre on the prompt's own first 1,024 rows | 0.963 | 0.990 | — |
| **centre on another text's μ + integer grid (built)** | **0.726** | **0.834** | **0.660** |
| centre on another text's μ + mid-rise grid | 0.695 | 0.823 | 0.634 |
| centre on the prompt's own full mean + integer grid (oracle) | 0.683 | 0.783 | — |
| centre per page (each page its own mean) | 0.685 | 0.789 | — |
| centre keys and values + mid-rise grid | 0.704 | 0.816 | — |
| centre + 5-bit keys, 3-bit values (same bytes) | 0.989 | 0.914 | 0.175 |
| keys exact (values v1) | 0.253 | 0.647 | — |
| values exact (keys v1) | 0.717 | 0.873 | — |

**16K code** (7 slots pooled; μ from the novel): centre + integer grid 0.747 / 0.834 / KL 0.684; centre on the own first 1,024 rows 1.000.

**Check with the engine's table** (`tab-*.txt`): the same simulation with the mean-key table the switch ships (§3; calibrated on three other texts) and both grid scales. Ratio to v1; full error / sparse error / full KL:

| Text | Grid only (fit scale) | Built: table μ + fit grid | First version: table μ + 0.88·max/7.5 | Oracle: own full mean + grid | Keys exact |
|---|---|---|---|---|---|
| novel 16K | 0.810 / 0.864 / 0.773 | **0.743 / 0.862 / 0.682** | 0.803 / 0.870 / 0.699 | 0.721 / 0.779 / 0.587 ¹ | — |
| code 16K | 0.810 / 0.852 / 0.770 | **0.713 / 0.816 / 0.635** | 0.750 / 0.824 / 0.648 | 0.689 / 0.786 / 0.555 ¹ | — |
| novel 64K | 0.823 / 0.910 / 0.774 | **0.734 / 0.892 / 0.670** | — | 0.646 / 0.838 / 0.548 | 0.214 / 0.846 |
| code 64K | 0.815 / 0.902 / 0.774 | **0.722 / 0.863 / 0.651** | — | 0.659 / 0.820 / 0.567 | 0.246 / 0.770 |

¹ with the 0.88·max/7.5 grid.

What the gate showed:
- **The gate passed:** the best buildable variant cuts the output error by 27 % (full) and 17 % (sparse), above the 15 % bar.
- **The grid is the larger part**, and it's free: an encoder-only change.
- **Centring on the prompt's own first 1,024 rows gives almost nothing**, and on code nothing at all: the first rows of a prompt are not typical of the rest. On the novel, that mean holds 8–18 % of the key energy; on code it is ~0 or negative (it adds error). The mean over the whole prompt holds 20–31 % (close to upstream's 24–37 %).
- **A mean from other texts works.** A μ from Rust code, used on the novel, holds 3–15 % of the energy and gives most of the oracle's gain. Much of the mean key is a property of the model, not of the prompt: the per-text means differ from their average by 0.5–0.7 of its norm, yet the average still removes energy on unseen text.
- **5-bit keys + 3-bit values** (same bytes) cuts key error ~5× but triples value error. With every page read the output error is unchanged (0.989); with sparse selection it is 0.914; attention-weight KL falls a lot (0.175×). It loses to centring + grid on the output, so it was not built.
- **Key error matters more under selection**: exact keys alone would cut the sparse error to 0.647×; exact values alone to 0.873×.

MSE sweeps (`sweep_alpha.py`, `sweep_int16*.py`, on rotated keys and values): mid-rise is best at α ≈ 0.88 (0.755× v1's MSE); the integer grid reaches 0.779× with the fit scale and 0.788× with 0.88·max|x|/7.5. The MSE hides a bigger difference in attention error between those two scales (§3).

## 3. What the switch does (step 2)

`INK_KV4_V2` with any KV4 mode (`--kv4 sparse`, `--kv4 full`, the migration of the default mode, serve):

| Value | Effect |
|---|---|
| unset, `0`, empty | v1, unchanged |
| `1` or `on` | both: grid and centring |
| `grid` | the 16-level grid only |
| `center` | centring only |
| anything else | panic when the KV4 pool starts |

**Grid.** Codes −8..7, and the step fits the row's one-sided extremes: scale = 0.88·max(max/7, −min/8) (`grid16_clip` in `wht_pool.h`), so whichever end is larger clips by 12 %. It costs one wave max, as v1's max|x| does. Decoding stays (c − 8)·scale, so no reader changes: page reads, the tensor-core fold, sketches, centroids and the cold-page paths all decode as before. A mid-rise grid would be ~3 points better but needs a decoder change in three places (`pool::unpack`, `kv4_code`, `code_pair`) and the sketch code.
- **First version, replaced.** The switch first used scale = 0.88·max|x|/7.5, which clips the positive end by 18 % and the negative by 6 %. Its MSE was almost the same, but the offline check with the engine's table showed it gives back ~10 points of the attention-error gain (16K novel, first three slots: full error 0.80–0.84× of v1 instead of 0.71–0.78×). Its teacher-forced KL on 4 prompts was 0.86× of off (interval 0.70–1.11; `kl-1212a`). It was replaced by the fit scale before the runs below.

**Centring on a fixed table.** The mean keys are a per-model table, `kv4_mean_keys.bin` (8 visits × 8 KV heads × 128 FP32, 32 KiB, compiled into the binary). It was calibrated on 16K-token dumps of three texts (the Kalamang grammar book, Rust source, a LongBench dialogue) with `bench/kv4v2/mean_keys.py`, none of which are in the test set. At start-up the engine applies the same sign hash and WHT to it and uploads it (32 KiB of VRAM, only when centring is on).
- Encoders subtract μ from the rotated key before packing: `append_row` (prefill and decode) and `k_wht_import_page` (the migration and imports).
- `k_wht_query` subtracts q·μ from the sink of each query head (q is already scaled by τ/√128). Every WHT page reader runs after it and reads the sink from the arena, so for them q·(k − μ) − (sink − q·μ) = q·k − sink. The exact recent rows of the hybrid path (migration mode) run before it with the original sink and keys, so the merge is consistent.
- Summaries, sketches and centroids are computed from the stored (centred) codes, so selection sees centred keys; the score's sink term is the adjusted one, so scores are on the same scale.

**Before μ is fixed, and short prompts.** With a fixed table there is no warm-up: every row is centred from row 0, so prompts under 1K tokens are handled like any other. The brief's plan (μ from the prompt's first ~1K tokens) was dropped because the offline gate showed it gives almost nothing (§2).

**Serve park/restore.** The pages hold centred codes; a snapshot records `v2`, and restoring it into a pool with a different setting panics (it is a process-wide switch, so this can't happen in one server).

**Not covered:** the cartridge reader (`cartridge.rs`, `decode_wht_kv4_page_rows`) decodes WHT pages back to FP16 and would need to add μ back to keys. Its feature (`cartridge`) requires ROCm, so it isn't built on CUDA.

**Log line:** `cache: KV4 v2 (INK_KV4_V2): 16-level clipped grid, keys centred on fixed mean keys` after the KV4 cache line, and after "Full KV migrated" in the migration mode.

The diff is 11 files, +303/−29 (`bench/kv4v2/kv4v2.patch`), plus a GPU test, `cuda_hip_kv4_v2_encode`: the grid and centred encoder against a CPU reference, and the sink shift against q·μ.

## 4. Checks (step 3)

**Builds** (`inkspren-kv4v2/target/`): `inkspren-kv4v2` (the switch alone) and `inkspren-kv4v2-nll` (the switch + `nll_mode.patch`, for KL and NLL; `bench/kv4v2/kv4v2_nll.patch`).

**Tests** (final build). CPU: `inkspren-core` 55 passed (1 ignored), `inkspren-gpu` 120 passed (29 ignored). GPU oracle tests (`--ignored`, `gputests-1212b.log`): 19 pass, 10 fail; the 10 are the same failures as the `cuda-2080` baseline (`bench/results/gpu/20261212-053353-dense-oracle-all.log`: chat private-mode tests, imsa, expert spill/grouped/matrix, exact IQ3/Q4/roles, verify_graph W4). The new `cuda_hip_kv4_v2_encode` and `cuda_hip_kv4_oracle` pass.

**Switch off: parity 9/9 identical** to `land-dense-1212`, for both builds (`kv4v2-off-1212` with the first grid, `kv4v2-off-1212b` final). One setup note: KV4 pages on the GPU 72 → 65 in the spill row, tokens identical; timings the same.

**Switch on, smoke** (`bench/results/kv4v2/smoke/`): a short prompt and 16.5K, sane output, log line present.

**Serve park/restore** (`bench/kv4v2/park.sh`, as lever 21b checked it): the 16.5K prompt twice per server, every KV4 page on the GPU, width 256, a 256 MiB parking budget. In both arms the repeat restored 2,816 rows (196 MB) from RAM, prefilled the rest and gave the first request's digest: off `2407596be230b8a3` twice, on `eebc8e45ebf880f2` twice (`bench/results/park/kv4v2-park-{off,on}-1212b.*`). Restored centred pages and summaries read back exactly. (`park_reuse.py` itself exits 1: its verdict looks for a log line this build doesn't print and expects a full-prefix restore; the serve log's `cache-read … reused=2816 restored_bytes=195992576` shows the restore.)

**Migration mode** (the default KV8 mode, which moves the full slots to KV4 sparse with a KV8 recent ring when VRAM runs out; `bench/kv4v2/mig_check.sh`, `mig68-1212b/`). The 68K novel prompt, width 256, switch off and then on replaying the same tokens. Both arms migrated at row 32,000 ("Full KV migrated … KV8 recent from 30976"); the on arm logged its KV4 v2 line after the migration. KL(off ‖ on) per step: mean 0.015, median 0.005, max 0.14, top-1 the same on 247 of 256 steps. That is the size of the switch's effect under `--kv4 sparse`; a wrong merge of the exact ring (uncentred keys, original sink) with centred pages would diverge far more. Output sane. At 38K and 48K the KV8 cache still fit, so no migration happened and the arms were identical (`kl-mig-1212b`, `kl-mig48-1212b`).

### Teacher-forced KL against an exact cache

`bench/kv4v2/kl_ab.sh` (as lever 21b did it): per prompt, an exact arm (`--kv-exact`, dense FP16) decodes 256 tokens greedily; three `--kv4 sparse` arms of one binary replay them: `off` (v1), `grid` (`INK_KV4_V2=grid`) and `on` (`INK_KV4_V2=1`, grid + centring). One pinned setup (width 512, cold banks 18–23, 512 GPU pages), so arms differ only by the switch. KL(exact ‖ arm) per step, paired, with a block-bootstrap 95 % interval (`kl_paired.py`). Same 7 LongBench prompts as `docs/engine/RECENT_WINDOW.md`. Results: `bench/results/kv4v2/kl-1212b/`.

| Prompt (tokens) | KL off | KL grid | KL on | on/off (95 % interval) | grid/off (95 % interval) |
|---|---|---|---|---|---|
| `66f37eb9` (11.1K) | 0.0240 | 0.0226 | 0.0260 | 1.08 (0.74–1.49) | 0.94 (0.74–1.40) |
| `66f78ecf` (16.5K) | 0.0378 | 0.0193 | 0.0266 | 0.70 (0.55–1.15) | 0.51 (0.40–0.72) |
| `66f55d66` (17.7K) | 0.0190 | 0.0220 | 0.0234 | 1.23 (1.03–1.55) | 1.16 (0.99–1.35) |
| `66ed2c87` (18.0K) | 0.0070 | 0.0099 | 0.0107 | 1.53 (1.02–2.73) | 1.42 (0.94–2.30) |
| `66ec3a46` (25.9K) | 0.0070 | 0.0050 | 0.0055 | 0.79 (0.44–1.19) | 0.71 (0.24–1.12) |
| `6708a096` (35.3K) | 0.0320 | 0.0367 | 0.0356 | 1.11 (0.85–1.42) | 1.15 (0.93–1.44) |
| `671b08c8` (37.8K) | 0.0638 | 0.0574 | 0.0470 | 0.74 (0.63–0.86) | 0.90 (0.71–1.18) |
| **pooled** | **0.0272** | **0.0247** | **0.0250** | **0.92 (0.80–1.05)** | **0.91 (0.78–1.04)** |

- **No clear gain.** Both arms are ~8–9 % closer to the exact cache pooled, but the intervals include no change; each arm is better on 3–4 prompts and worse on the others. Top-1 agreement with the exact arm: off 1,718, grid 1,708, on 1,716 of 1,792 steps.
- **Centring adds nothing measurable on top of the grid:** on/grid 1.01 (0.90–1.16).
- For scale: lever 21b's exact recent window measured 0.83 (0.65–0.99) on 6 of these prompts. The format change moves the model less than that.
- The first grid (0.88·max|x|/7.5, both changes on) gave 0.86 (0.70–1.11) on the first 4 prompts (`kl-1212a`); on those 4 the final build gives 0.99. Both are inside each other's noise.
- The KL off arm repeats bit for bit across the two builds (same per-step values), as the parity runs predict.

Why the offline gain doesn't show: the gate's attention-output error falls 26–29 % with every page read, but only 14–18 % under sparse selection at 16K and 11–14 % at 64K, and at 64K even exact keys would cut the sparse error by only 15–23 %. With 24 of the far pages read, most of KV4 sparse's error comes from the pages it doesn't select, not from the 4-bit codes. A ~15 % smaller attention error per full-attention slot is below what 7 × 256 decode steps can resolve.

### NLL at 8K–300K

`bench/kv4v2/nll_ab.sh` (as `docs/engine/LEVER21_23_EVALS.md` did it): `check --reference` with the NLL readout on the four texts of `bench/results/graft/docs/` (novel, legal, gov, code; none is in the mean-key calibration set), one prefill to 304,095 rows per arm, four scored 4,096-token windows at 8K, 32K, 110K and 300K, `--kv4 sparse`, pinned setup (width 512, cold banks 18–23, 512 GPU pages, 512 MiB reserve). Three arms of one binary, back to back per text: `off`, `on`, `grid`. 65,536 scored tokens per arm; no "pinned setup not held" warning; every `on`/`grid` log has its KV4 v2 line. Results: `bench/results/kv4v2/nll-20261212-143331-1212b/` (`nll_report.py`).

| Text | Context | NLL off | on − off (± SE) | grid − off (± SE) | KL(off ‖ on) |
|---|---|---|---|---|---|
| novel | 8K | 1.66416 | −0.00166 ± 0.00183 | +0.00004 ± 0.00270 | 0.013 |
| novel | 32K | 2.46545 | −0.01308 ± 0.00426 | −0.00922 ± 0.00349 | 0.028 |
| novel | 110K | 2.01962 | −0.00915 ± 0.00675 | −0.01497 ± 0.00499 | 0.077 |
| novel | 300K | 2.05423 | −0.00838 ± 0.00829 | +0.00566 ± 0.00922 | 0.085 |
| legal | 8K | 1.52547 | −0.00216 ± 0.00306 | +0.00055 ± 0.00227 | 0.013 |
| legal | 32K | 1.20648 | −0.00547 ± 0.00401 | +0.00126 ± 0.00460 | 0.021 |
| legal | 110K | 2.03617 | −0.00791 ± 0.00437 | −0.01190 ± 0.00416 | 0.037 |
| legal | 300K | 1.57054 | −0.00273 ± 0.00598 | −0.00263 ± 0.00547 | 0.066 |
| gov | 8K | 0.94573 | −0.00362 ± 0.00317 | −0.00767 ± 0.00238 | 0.019 |
| gov | 32K | 0.77378 | −0.00409 ± 0.00500 | −0.00405 ± 0.00353 | 0.027 |
| gov | 110K | 0.69733 | +0.00538 ± 0.00410 | −0.00137 ± 0.00422 | 0.018 |
| gov | 300K | 0.77178 | −0.00841 ± 0.00584 | +0.00669 ± 0.00528 | 0.041 |
| code | 8K | 0.43634 | −0.00148 ± 0.00267 | −0.00329 ± 0.00228 | 0.006 |
| code | 32K | 0.38525 | +0.00118 ± 0.00305 | −0.00469 ± 0.00301 | 0.012 |
| code | 110K | 0.75712 | −0.00387 ± 0.00384 | −0.00522 ± 0.00446 | 0.015 |
| code | 300K | 1.02682 | +0.00522 ± 0.00335 | −0.00043 ± 0.00312 | 0.046 |
| **pooled** | **65,536 tokens** | — | **−0.00376 ± 0.00116** | **−0.00320 ± 0.00110** | — |

- **Both arms lower NLL a little**: `on` −0.0038 nats (lower in 13 of 16 windows, better on 51.0 % of tokens), `grid` −0.0032 (11 of 16, 50.3 %). By context (`on`, mean of the 4 texts): 8K −0.0022, 32K −0.0054, 110K −0.0039, 300K −0.0036; no growth with length.
- **That is the size of the noise floor.** A harmless change (prefill width 512 → 256) moved pooled NLL by −0.0028 ± 0.0015 on novel and code, with the same pattern (novel −0.005, code ~0); on those two texts `on` gives −0.0039 and `grid` −0.0040. Lever 21b's −0.0034 ± 0.0010 was judged inside this floor. The switch also moves the predictions about as much as that harmless change does (KL(off ‖ on) 0.006–0.085, rising with length; `w256`: 0.008–0.065).
- **Centring adds nothing measurable on top of the grid**: `on` − `grid` = −0.0006.
- **Same cost**: prefill plus readout to 304K took 1,523.7 s summed over the four texts with `off`, 1,522.8 s with `on`, 1,518.8 s with `grid`.

### Speed

**Same tokens** (the KL runs: 7 prompts of 11–38K, pinned setup, the arms replay the exact arm's 256 tokens, run back to back): prefill and decode with the switch on are within ±0.4 % of off on every prompt (prefill −0.2 to +0.1 %, decode −0.2 to +0.4 %); grid only, the same. At 64K (`speed_forced.sh`, unpinned, both arms replay one v1 run's tokens, twice): prefill 1,040.0 / 1,039.6 → 1,039.6 / 1,039.6 tok/s, decode 66.08 / 66.07 → 66.12 / 66.11 tok/s (`speedf-1212b/`).

**As a user runs it** (`bench/kv4v2/speed.sh`: `--kv4 sparse`, drafter off, unpinned, greedy, 256 tokens, off/on alternating twice; `bench/results/kv4v2/speed-1212b/`):

| Prompt | Prefill off → on (tok/s) | Decode off → on (tok/s) |
|---|---|---|
| `needle_12k` (12.1K, game size) | 1,662 / 1,661 → 1,660 / 1,661 | 66.1 / 66.3 → 67.0 / 67.0 ¹ |
| `66f78ecf` (16.5K) | 1,594 / 1,596 → 1,595 / 1,595 | 61.2 / 61.3 → 61.4 / 61.3 |
| `novel64k` (68.1K) | 1,032 / 1,040 → 1,040 / 1,040 | 66.1 / 66.1 → 64.5 / 64.5 ² |

¹ off stops at 226 tokens, on runs to 256. ² The arms generate different text here; with the same tokens (above) decode is 66.1 tok/s in both arms, so the gap comes from the text, not the switch.

**322K** (`lbv2_66fcffd9`, one run per arm, RAM allowing; `speed322-1212b/`): prefill 1,121.9 → 1,134.6 tok/s, decode 58.53 → 58.51 tok/s; 2.6 GB of KV4 pages in RAM, read through the GPU page cache; both outputs sane. **To 304K with the same input** (the NLL runs, pinned): prefill plus readout summed over four texts 1,523.7 s off, 1,522.8 s on, 1,518.8 s grid.

## 5. Recommendation

**Don't make it the default.** Keep the branch unlanded, with the diff saved, as lever 21b was.
- **It works and costs nothing.** Off is bit-identical (parity 9/9). On passes the GPU tests and park/restore, and prefill and decode speed are unchanged with the same tokens (±0.4 % at 11–38K, ±0.1 % at 64K, ±0.1 % summed prefill to 304K). VRAM: +32 KiB.
- **Each page is clearly more accurate:** offline, the attention error falls 26–29 % with every page read.
- **The model barely notices:** under `--kv4 sparse`, most of the error comes from the pages that aren't selected, so the gain shrinks to 11–18 % of the attention error. At the model level, KL to an exact cache is −8 % (interval −20 % to +5 %) and NLL is −0.0038 ± 0.0012 nats. That is the same size as a harmless prefill-width change (−0.0028 ± 0.0015) and as lever 21b, which was judged inside the noise floor.
- **Centring adds nothing measurable on top of the grid**, in KL (on/grid 1.01) and NLL (−0.0006). It also brings a calibrated table, a sink fold and a ROCm-only path (cartridges) that would need μ added back. The 1.76× upstream figure doesn't carry over: it was for 3-bit keys, 2-bit values and 8 of 48 pages, with μ from the same prompt; here μ from the prompt's own first 1K rows does almost nothing.
- **Turning it on changes every KV4 output**, so KV4 baselines (parity labels, game and eval comparisons) would all need re-recording, for a gain we can't separate from noise.

If the user wants the small, free, unproven gain anyway, use the grid alone (`INK_KV4_V2=grid`): it matches the full switch in KL and NLL, and the code is a few lines in one encoder.

What would change this:
1. **A noise-averaged NLL test:** both arms at two prefill widths (256 and 512), ~1 h 45 min of GPU. If `grid` stays ~0.003 nats lower across both widths while the width change alone averages out, the gain is real. It would still be small.
2. **Changing the format for another reason.** If lever 20 (3-bit far values) or another page-format change lands, include the 16-level key grid in it at no extra cost.

**For other levers:**
- **Value precision matters less than key precision under selection.** Exact values would cut the sparse attention error by only 5–13 %; exact keys, by 15–35 %. That supports lever 20 (3-bit values), and `offline.py` can test it before any engine work.
- **Selection dominates the error at long context.** At 64K, exact keys only cut the sparse error by 15–23 %. Better selection (more pages, better sketches) is where KV4 sparse quality could still grow.

## 6. Files

- Engine: worktree `inkspren-kv4v2/`, branch `kv4-v2` on `2dcbfb7`, uncommitted; the diff is also in `bench/kv4v2/kv4v2.patch` (binary, includes the table). Table copy: `bench/kv4v2/kv4_mean_keys.bin`.
- Scripts (`bench/kv4v2/`): `dump.sh` + `dump_nll.patch` (K/V dumps), `offline.py` (the gate), `sweep_alpha.py`, `sweep_int16.py`, `sweep_int16b.py`, `pool_txt.py`, `mean_keys.py` (the table), `kl_ab.sh` + `kl_paired.py` (KL; `KV_ARGS=""` for the default mode), `nll_ab.sh` (NLL), `speed.sh`, `speed_forced.sh` and `speed_job.sh` (speed; the last pauses the offline analysis), `park.sh`, `mig_check.sh`, `smoke.sh`, `chain.sh` (the whole GPU check series). Python scripts need numpy: `tests/ai-plays-pokemon/.venv/bin/python3 -I`.
- Results: `bench/results/kv4v2/` (~17 GB; the dumps `dump-*`, 8 GB, and the NLL run's logit dumps, 9 GB, can be deleted once nobody needs them): dumps `dump-*`; offline outputs `off-*.txt`, `tab-*.txt`; KL `kl-1212a/` (first grid), `kl-1212b/`; migration `kl-mig-1212b/`, `kl-mig48-1212b/`, `mig68-1212b/`; NLL `nll-20261212-143331-1212b/`; speed `speed-1212b/`, `speedf-1212b/`, `speed322-1212b/`; `smoke/`; `gputests-1212b.log`. Also `bench/results/parity/kv4v2-off-1212{,b}.*` and `bench/results/park/kv4v2-park-{off,on}-1212b.*`.
- GPU time: ~3 h 5 min in 17 jobs (K/V dumps 19 min, parity 2 × 3 min, KL 27 min (first grid, stopped) + 17 min, speed 6 + 6 + 9 min, park 2 min, migration checks 4 + 9 + 5 min, NLL 76 min, GPU tests ~1 min).

## 7. Landing (2026-12-12)

- The user had the switch landed **off by default**: commit `c7e13ce` on `cuda-2080` (fast-forward from `kv4-v2`), shared binary rebuilt 16:43. Old binary kept as `bench/results/bins/inkspren-2dcbfb7`.
- Parity on the rebuilt binary (`land-kv4v2-1212`, the new reference): 9/9 identical to `land-dense-1212` and to this session's `kv4v2-off-1212b` (one setup note: 72 → 65 KV4 pages on the GPU, tokens identical).
- `INK_KV4_V2=1`, `grid` or `center` stay available for later tests; nothing changes while it's unset.
