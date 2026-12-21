# Lever 24, Phase 1: Turing (`sm_75`) Sliding-Window Attention Micro-Benchmark

**Agent:** `Antigravity-Gemini-4-Neon-Inkling-SlidingWindow`  
**Date:** 2026-12-08  
**Harness:** [`bench/micro/swa_flash.cu`](../../bench/micro/swa_flash.cu), [`bench/micro/swa_flash.sh`](../../bench/micro/swa_flash.sh)  
**Real-dump worktree (read-only capture only):** `inkspren-swaflash/` (branch `swa-flash`, uncommitted)  
**Saved outputs:** [`bench/results/swa-micro/20261208-055513/`](../../bench/results/swa-micro/20261208-055513/), [`bench/results/swa-micro/20261208-055518-ncu/ncu.txt`](../../bench/results/swa-micro/20261208-055518-ncu/ncu.txt)

---

## 1. Active Variant & Dispatch Findings

In a 322K `--kv4 sparse` prefill on CUDA:

1. **KV format:** `cache_encoding()` in `inkspren/crates/inkspren-gpu/src/lib.rs` returns `Encoding::Fp16` whenever `--kv4` is active (`default_auto_sparse_kv8` returns `false`, and `report_policy` logs `KV4 full-attention K/V, FP16 sliding`). Thus the sliding-window layers run **plain FP16 `swa_tensor_attention`** (`tensor_attention.hip` compiled with `-DINK_SWA_TENSOR`, no `-DINK_KV8`, no `-DINK_PREFILL_GRAPH`).
2. **Prefill graphs:** `build.rs` compiles `prefill_graph_*` modules only for `rocm && iq3`; CUDA does not use prefill graphs.
3. **Sub-chunking (`5 × 128` vs `1 × 640`):** In `inkspren/crates/inkspren-gpu/src/schedule/mod.rs`, ROCm sets attention prefill width to `EXT = 1024` for `tensor_wide` sliding-window visits (1 launch of 640 tokens), whereas CUDA hardcodes `width = ATTENTION_PREFILL_WIDTH = 128` (`FullAttentionArgs::tau` is a fixed `float tau[128]` array and `cuda_tensor_attention.h` indexes `chunk.tau[start + q]`). Consequently, a 640-row visit in today's CUDA engine executes **5 launches of `k_swa_attn_tensor` with `tokens = 128`** (interleaved with `SwaKvPrepare` and `SwaKvCommit`), even though `tau` is always `1.0f` on sliding-window layers.
4. **Accounting note (`139.8 ms` vs `164 ms`):** The micro-benchmark times pure attention launches (`5 × 128` = `3.495 ms/visit`, `139.81 ms` over 40 visits). The `164 ms` chunk bucket in [`docs/engine/LONGCTX_IQ2.md`](LONGCTX_IQ2.md) also includes `SwaKvPrepare` + `SwaKvCommit` and chunk-level GPU clock behavior.

---

## 2. Kernel Design (`k_swa_flash`)

The new kernel in [`bench/micro/swa_flash.cu`](../../bench/micro/swa_flash.cu) adapts the register-fused Turing `sm_75` PTX-MMA design (`fattn-mma-f16.cuh` + the ROCm branch of `tensor_attention.hip`) to Inkling's sliding-window numerics:

- **Native GQA 3:1 grouping:** Grid `(ceil(tokens * 3 / (WARPS * 16)), NKV)` with `WARPS = 4` (`128` threads, `BM = 64` Q-rows/CTA, `240` CTAs at `tokens = 640`, `2` CTAs/SM across `46` SMs). Every K/V row is loaded from global memory once per 3 Q-heads (3× less KV bandwidth) and shared across `BM = 64` Q-rows (vs `QTile = 16` in `cuda_tensor_attention.h`).
- **Register-resident `Q`, `S`, `P`, `O`:**
  - Prologue clips `Q`, premultiplies by `log2(e) * rsqrt(128)`, and packs into `q_reg[16][2]` (`32` regs/thread). Computes the exact FP32 diagonal `diag_dot[r] = sum_d (q_f32[d] * k_own_f32[d]) * log2(e)`.
  - `QK^T` loads `K` from XOR-swizzled SMEM (`kv_swiz(row, chunk16) = chunk16 ^ (row & 7)`) via `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and accumulates into register-resident `S[NT][2][2]` using `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`.
  - Online softmax starts with the zero-logit sink (`peak[r] = sink[r] * log2(e)`, `mass[r] = 1.0f`), uses `ex2.approx.ftz.f32` and 4-lane `__shfl_xor_sync` reductions, and packs `P * PScale` (`PScale = 2048.0f`) directly into `p_reg[NT][2]` (`half2`) — already in the `m16n8k8` A-operand register layout with zero SMEM `prob` staging.
  - Boundary tiles mask `key > q_pos` and `q_pos - key >= EXT`, substitute exact `diag_dot` on `key == q_pos`, zero `p_reg` at the diagonal, broadcast `diag_w`, and add `diag_w * v_own_f32` directly to `out_f32`. Interior tiles (`kb + BN - 1 < tile_pos_min && tile_pos_max - kb < EXT`) skip all masks and diagonal branches.
  - `PV` loads `V` from the reused XOR-swizzled SMEM buffer via `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (no SMEM transpose on store) and accumulates into `out_f32[16][2][2]` (`64` FP32 regs/thread).
- **Relative-position bias (`NREL = 16`) and bank-conflict elimination:**
  - Inkling's `relbias` is Toeplitz (`bias[q_pos - key][16]`), so different `(q_pos, key)` pairs index different rows of `bias`; it cannot be factored into an outer-product MMA without expanding `[BM × BN]` in SMEM.
  - Padding `smem.rel_q` to stride `20` floats (`80 B`, 20 banks/row) and `smem.bias_f32` to stride `20` floats (or `bias_f16` to stride `24` halfs = `48 B`) eliminates the severe 4-way/8-way SMEM bank conflicts observed in initial `ncu` runs (`4.26M -> 138–230K`, ~20–30× reduction).
- **Software-pipelined `V` prefetch (`PREFETCH_V = true`):** Issues global `uint4` loads for `V` into registers (`v_pref`) before `QK^T` so global `V` latency overlaps with `QK^T` Tensor Core math and softmax.

---

## 3. Timings (640-row visit at `pos = 300000`, `25` reps, rotated cold L2)

Workload per visit: `8.556 GFLOPs` (`8.053` QK+PV + `0.503` rel-bias). Median over 25 reps (5 warm-up) with 8× rotated KV rings (`32 MiB`) + explicit L2 flush between reps ([`bench.txt`](../../bench/results/swa-micro/20261208-055513/bench.txt)):

| Kernel | `REL_MODE` | Mode | Med ms/visit | Min ms/visit | ×40 ms/chunk | TFLOPS | Speedup vs `old` |
|---|---|---|---:|---:|---:|---:|---:|
| `old_k_swa_attn_tensor` | FP32 global | `5×128` | **3.495** | 3.416 | **139.81** | 2.45 | 1.00× |
| `f32_ldg_4w_bn64` | FP32 `__ldg` | `1×640` | 1.215 | 1.197 | 48.60 | 7.04 | 2.88× |
| `f32_ldg_4w_bn64_pipeV` | FP32 `__ldg` | `1×640` | 1.467 | 1.440 | 58.68 | 5.83 | 2.38× |
| **`f32_smem_4w_bn64_pipeV`** | **FP32 SMEM (exact)** | **`1×640`** | **0.624** | **0.616** | **24.98** | **13.70** | **5.60×** |
| **`f32_smem_4w_bn64_pipeV`** | **FP32 SMEM (exact)** | **`5×128`** | **0.989** | **0.984** | **39.57** | **8.65** | **3.53×** |
| `f32_smem_4w_bn32_pipeV` | FP32 SMEM (exact) | `1×640` | 0.659 | 0.652 | 26.38 | 12.97 | 5.30× |
| `f32_smem_4w_bn32_pipeV` | FP32 SMEM (exact) | `5×128` | 1.058 | 1.046 | 42.31 | 8.09 | 3.30× |
| `f16s_f32acc_4w_bn64` | FP16 SMEM + FP32 dot | `1×640` | 0.622 | 0.615 | 24.86 | 13.77 | 5.62× |
| `f16s_f32acc_4w_bn64` | FP16 SMEM + FP32 dot | `5×128` | 0.997 | 0.991 | 39.90 | 8.58 | 3.50× |
| `v8_4w_bn64_f16hfma` *(ablation)* | FP16 SMEM + FP16 `__hfma2` | `1×640` | 0.561 | 0.553 | 22.45 | 15.25 | 6.23× |
| `v5_4w_bn64_f16pv` *(ablation)* | FP16 rel + FP16 PV acc | `1×640` | 0.580 | 0.573 | 23.18 | 14.76 | 6.03× |

**Winner: `f32_smem_4w_bn64_pipeV`** — `0.624 ms/visit` (`24.98 ms` ×40, **5.60×**) in `1×640` wide mode, and `0.989 ms/visit` (`39.57 ms` ×40, **3.53×**) in `5×128` drop-in mode. Both exceed the ≥3× Phase 2 speed bar.

---

## 4. Closeness vs FP32 Reference (Synthetic & Real Dumps)

Measured against a full-FP32 GPU reference (`k_swa_ref_fp32`) on:
1. Synthetic 640-row visit (`pos = 300000`)
2. Real engine dump 1: `swa_visit_0_pos1024.bin` (`pos = 1024`, `tokens = 128`, `--kv4 sparse --profile fast`)
3. Real engine dump 2: `swa_visit_19_pos1152.bin` (`pos = 1152`, `tokens = 128`, `--kv4 sparse --profile fast`)

| Kernel | Synth `max_abs` | Synth `rel_l2` | Real `pos=1024` `max_abs` (vs old) | Real `pos=1024` `rel_l2` (vs old) | Real `pos=1152` `max_abs` (vs old) | Real `pos=1152` `rel_l2` (vs old) |
|---|---:|---:|---:|---:|---:|---:|
| `old_k_swa_attn_tensor` | 1.391e-05 | 2.200e-04 | 2.280e-04 (1.00×) | 7.947e-05 (1.00×) | 4.423e-04 (1.00×) | 6.677e-05 (1.00×) |
| **`f32_smem_4w_bn64_pipeV`** | **1.386e-05** | **2.202e-04** | **2.581e-04 (1.13×)** | **8.253e-05 (1.04×)** | **4.649e-04 (1.05×)** | **6.652e-05 (1.00×)** |
| `f32_smem_4w_bn32_pipeV` | 1.386e-05 | 2.199e-04 | 2.581e-04 (1.13×) | 8.196e-05 (1.03×) | 4.649e-04 (1.05×) | 6.536e-05 (0.98×) |
| `f16s_f32acc_4w_bn64` | 1.287e-05 | 2.212e-04 | 2.581e-04 (1.13×) | 8.253e-05 (1.04×) | 4.649e-04 (1.05×) | 6.652e-05 (1.00×) |
| `v8_4w_bn64_f16hfma` *(ablation)* | 1.436e-05 | 2.264e-04 | 1.906e-03 (8.36×) | 4.581e-04 (5.76×) | 4.206e-03 (9.51×) | 3.066e-04 (4.59×) |
| `v5_4w_bn64_f16pv` *(ablation)* | 2.109e-04 | 1.710e-03 | 4.412e-03 (19.35×) | 9.955e-04 (12.53×) | 1.174e-02 (26.55×) | 1.088e-03 (16.29×) |

**Key precision finding:** Real model activations exposed that computing `r_vec` (`rel_q * log2(e)`) and the rel-bias dot product in FP16 (`__hfma2`, `v8`) degrades real-activation `max_abs` by **8.4–9.5×** and `rel_l2` by **4.6–5.8×** (and FP16 PV accumulation `v5` degrades by **19–27×**), even though synthetic data hid the issue (`1.03×`). Keeping `rel_q` and the dot product in FP32 (`f32_smem_4w_bn64_pipeV`) keeps error at **1.05–1.13× `max_abs`** and **1.00–1.04× `rel_l2`** on real activations — comfortably inside the ~2× Phase 2 bar.

---

## 5. Compiler & `ncu --cache-control none` Metrics

From `ptxas_old.log`, `ptxas_new.log`, and [`ncu.txt`](../../bench/results/swa-micro/20261208-055518-ncu/ncu.txt):

| Kernel | Regs/thr | Stack / Spills | SMEM/block | Achieved Occ. (`warps_active`) | Tensor Cycles Active | `mio_throttle` | SMEM Bank Conflicts |
|---|---:|---|---:|---:|---:|---:|---:|
| `old_k_swa_attn_tensor` (`128` thr) | 130 | 920 B stack, 0 spills | 24.70 KB | 23.58% | 3.20% | 10.44% | 5,352,214 |
| `f32_ldg_4w_bn64_pipeV` (`128` thr) | 255 | 8 B stack, 8 B / 8 B | 21.63 KB | 23.23% | 9.39% | 3.96% | 42,591 |
| **`f32_smem_4w_bn64_pipeV`** (`128` thr) | **255** | **0 B / 0 B / 0 B** | **28.51 KB** | **22.62%** | **17.03%** | **7.93%** | **229,773** |
| `f32_smem_4w_bn32_pipeV` (`128` thr) | 224 | 0 B / 0 B / 0 B | 17.76 KB | 23.54% | 15.62% | 8.10% | 247,484 |
| `f16s_f32acc_4w_bn64` (`128` thr) | 239 | 0 B / 0 B / 0 B | 25.76 KB | 24.20% | 18.61% | 1.99% | 137,757 |
| `v8_4w_bn64_f16hfma` (`128` thr) | 245 | 0 B / 0 B / 0 B | 25.76 KB | 23.09% | 19.58% | 4.96% | 146,315 |

*(Note: on GeForce Turing, `HMMA.1688.F32` runs at half the `HMMA.1688.F16` rate, so `50%` on `sm__pipe_tensor_cycles_active` is 100% of FP32-accumulate Tensor Core peak; `17.03%`–`18.61%` corresponds to `34%`–`37%` of FP32-accumulate peak.)*

---

## 6. Problems Encountered

1. **Toeplitz relative bias:** Because `bias[q_pos - key][16]` depends on both query and key position, it cannot be factored into an outer-product MMA directly. Staging the active distance window in padded FP32 SMEM (`[MAX_REL_ROWS][20]`) kept rel-bias zero-spill and exact without global L1/L2 hoisting spills.
2. **SMEM bank conflicts on unpadded `rel_q` / `bias_f16`:** Initial `rel_q[BM][16]` (64 B stride) and `bias_f16[MAX_REL_ROWS][16]` (32 B stride) caused 4.26M bank conflicts in `ncu`; padding strides to 20 floats / 24 halfs cut conflicts ~20–30× (`4.26M -> 138–230K`).
3. **Old kernel `tau[128]` bound:** `FullAttentionArgs::tau` has length `128`, so the old kernel cannot be launched with `tokens > 128` (comparing fairly requires `5 × 128` for `old`).
4. **FP16 rel-bias / FP16 PV precision loss on real activations:** Synthetic unit-scale inputs masked an 8–10× `max_abs` error in FP16 `__hfma2` rel-bias (and 19–27× in FP16 PV) that showed up immediately on real engine dumps. Switching to `f32_smem_4w_bn64_pipeV` fixed accuracy to `1.00–1.13×` of `old`.

---

## 7. Phase 2 Checklist

Phase 1 passes the bar comfortably (**5.60×** at `1×640` / **3.53×** at `5×128`, **1.00–1.13×** real-activation error vs `old`). Recommended Phase 2 work:

1. **Wide SWA dispatch on CUDA (`1×640` vs `5×128`):** Lifting `width = EXT` for sliding-window visits on CUDA (matching ROCm in `schedule/mod.rs`, since `tau = 1.0f` for SWA and doesn't need `tau[640]`, plus wiring `SwaKvPreparePar` / `SwaKvCsUpdate`) unlocks `25.0 ms` (`5.60×`) instead of `39.6 ms` (`3.53×`) per chunk.
2. **Other variants:**
   - `kv8_swa_tensor_attention` (`-DINK_KV8`, used when `--kv8` or default auto-sparse without `--kv4` is active): load raw `int8` K/V + scale into SMEM and dequantize during `ldmatrix` / register prep (or reuse the FP16 SMEM path with dequant on global->SMEM store).
   - Non-SWA `k_full_attn_tensor` (short/mid contexts where full attention doesn't spill to WHT paged attention; needs `tau[q]` per row).
3. **Prefill-graph path:** Currently ROCm-only (`build.rs`); no CUDA prefill graph path exists today, though `k_swa_flash` uses fixed SMEM and static grid/block dimensions so it is graph-safe if CUDA prefill graphs are added later.
4. **Tolerance check:** Since summation order changes, verify end-to-end with logit KL against `old` plus a full `bench/parity.py` run (expect tiny FP rounding deltas on boundary tokens, check downstream greedy stability) and `bench/evals.py` if any digests shift.
5. **Cold-bank copy overlap check (critical):** Shrinking the SWA bucket from `140–164 ms` down to `25–40 ms` removes `~100–139 ms` of compute shadow in layers `0..41` while `~1.9 GiB` of cold expert banks (`18..23`) stream over PCIe Gen3 x16 (coda already shows `~27 ms` exposed). Before landing Phase 2, test a dummy-skip or `0.625 ms` sleep placeholder on one profiled 640-row plateau chunk with `nsys` to measure how much cold-bank wait becomes exposed.

---

# Phase 2: Engine Integration & End-to-End Verification (2026-12-08)

## 1. Implementation & Switches (`inkspren-swaflash/`, branch `swa-flash`)

`f32_smem_4w_bn64_pipeV` is wired into the engine worktree `inkspren-swaflash/` as `k_swa_attn_flash` (`__launch_bounds__(128, 2)`, `254` registers, `28,464 B` SMEM, **0** stack frame, **0** spill stores, **0** spill loads under `build.rs` flags `--fmad=false`) behind two opt-in environment switches:

- **`INK_SWA_FLASH=1`**: dispatches `KernelId::SwaAttnFlash` (`k_swa_attn_flash`) on CUDA for FP16-history sliding-window prefill visits (`!encoding.is_kv8()`, i.e., `--kv4 sparse`). Under KV8 (`--kv8`), it logs `[inkspren] CUDA SWA: INK_SWA_FLASH=1 ignored under KV8 (falling back to old kernel)` and falls back to `k_swa_attn_tensor`.
- **`INK_SWA_WIDE=1`** (active only together with `INK_SWA_FLASH=1`): widens the sliding-window chunk width on CUDA to `EXT` (`1024`, e.g., `1×640` or `1×512` instead of `5×128` / `4×128`) in `attention_output_chunk`, matching ROCm's wide path while keeping `grouped_attention`'s 128-row `tau`/`partition`/`nsplit` loops bypassed for CUDA flash SWA (`par_kv = false` preserved so `SwaKvPrepare` still writes normalized FP32 `k`/`v` to the arena for diagonal chunks). Full-attention layers remain on width `128` and the old kernel.
- **Zero-op when unset:** both switches default off. When unset, the binary logs no SWA switch line and executes today's exact `k_swa_attn_tensor` schedule and `128`-row chunking. When set, `report_policy` prints one stderr line at startup (`[inkspren] CUDA SWA: flash kernel enabled (INK_SWA_FLASH=1)` or `flash kernel + wide launch enabled (INK_SWA_FLASH=1 INK_SWA_WIDE=1)`).

## 2. Checks

### Check 1 — CPU Tests

- Command: `cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib`
- Result: **115 passed, 0 failed, 23 ignored** (`cargo build --release --no-default-features --features cuda,iq3,q4,serve -p inkspren` clean, zero warnings).

### Check 2 — Switches-Unset Gate (`9/9`)

- `bench/parity.py run --label swaflash-unset-1208-1240 --spill --bin inkspren-swaflash/target/release/inkspren` vs `land-pagecache-1206`: **7/9 identical; 2 SETUP** (`kv8/lbv2_66f78ecfbb02136c067c2f12` widths `[768] -> [896]`, `kv4-spill/lbv2_66f599ef821e116aacb34099` cold banks `[19..23] -> [19,20,21,23]`, GPU pages `920 -> 65` from free-VRAM difference across days).
- Back-to-back rerun of shared `inkspren/target/release/inkspren` (`shared-1208-1245`, sha `948c9c592188f14a`) vs `swaflash-unset-1208-1240`: **9/9 identical**.

### Check 3 — Switches-On Parity (`INK_SWA_FLASH=1`, `INK_SWA_FLASH=1 INK_SWA_WIDE=1`)

| Suite / Prompt | `unset` vs `FLASH` | `unset` vs `WIDE` | `FLASH` vs `WIDE` | Prefill `unset → FLASH → WIDE` |
|---|---|---|---|---|
| `kv8/*` (4/4 prompts) | identical | identical | identical | fallback active; e.g. `28.49 → 28.26 → 28.18 s` |
| `kv4/aime_2025_01`, `02`, `2026_01` (3/3 short) | identical | identical | identical | `0.40/1.36/0.58 s` |
| `kv4/lbv2_66f78ecfbb02136c067c2f12` | differs at char `15` of `1,206/1,159` (~1%) | differs at char `15` | **identical** (`af810d3f73350c71`) | `22.45 → 20.27 → 19.94 s` |
| `kv4-spill/lbv2_66f599ef821e116aacb34099` | SETUP (GPU pages `65 → 72`), coherent | SETUP (`65 → 72`), coherent | **identical** (`a70096c4d39da394`) | `109.03 → 101.01 → 100.86 s` |

- `FLASH` and `WIDE` produced **9/9 identical** greedy digests against each other.
- On `kv4/lbv2_66f78ecfbb02136c067c2f12`, text remained completely coherent after diverging at char 15 (`unset`: `"We need answer based on document. Need carefully parse."` vs `FLASH`/`WIDE`: `"We need answer multiple choice based on document. Need "`).

### Check 4 — Teacher-Forced Logit KL (`bench/results/swa-phase2/kl_summary.txt`)

Measured over 64 teacher-forced decode steps (prompt tokens forced identically via `INK_DUMP_TOKENS` / `INK_FORCE_TOKENS`, raw `.logits` read via `INK_DUMP_LOGITS`, then deleted) at `INK_PREFILL_WIDTH=640 INK_COLD_BANKS=18-23`:

| Prompt & Comparison | Steps | Mean KL | Max KL | Top-1 Diff |
|---|---|---|---|---|
| `bench/needle_31k.txt` (`old` vs `WIDE`) | 64 | `6.405764e-03` | `9.101409e-02` | `2/64` (`3.1%`) |
| `bench/needle_31k.txt` (`old` vs `FLASH`) | 64 | `6.405764e-03` | `9.101409e-02` | `2/64` (`3.1%`) |
| `bench/needle_110k.txt` (`old` vs `WIDE`) | 64 | `5.846224e-03` | `8.146925e-02` | `1/64` (`1.6%`) |

### Check 5 — Long-Context Prefill Speed (110K & 322K)

**110K needle (`bench/needle_110k.txt`, `109,342` prompt tokens, `--kv4 sparse --temp 0 --seed 1 --drafter off --max-tokens 160`, `INK_PREFILL_WIDTH=640 INK_COLD_BANKS=18-23`):**

| Arm | Prefill Speed | Prefill Time | Δ Total (ms/chunk, ~171 chunks) | Decode Speed | Passkey `HELIOTROPE-42` |
|---|---|---|---|---|---|
| `old` (switches unset) | `640.3 tok/s` | `170.77 s` | baseline | `59.95 tok/s` | Recalled |
| `FLASH` (`INK_SWA_FLASH=1`) | `702.1 tok/s` | `155.74 s` | **−15.03 s** (`−88.0 ms/chunk`) | `59.78 tok/s` | Recalled |
| `WIDE` (`INK_SWA_FLASH=1 INK_SWA_WIDE=1`) | `711.8 tok/s` | `153.61 s` | **−17.15 s** (`−100.4 ms/chunk`) | `59.82 tok/s` | Recalled |

**322K LongBench v2 (`lbv2_66fcffd9bb02136c067c94c5`, `322,409` prompt tokens, `seed 11`, `INK_PREFILL_WIDTH=512 INK_COLD_BANKS=18-23 INK_KV4_GPU_PAGES=512`):**

| Arm & Tag | `prefill_us` | Prefill Time | Prefill Speed | Δ Total (ms/chunk, ~630 chunks) | `--max-tokens` / Outcome |
|---|---|---|---|---|---|
| `old` (`swaflash-322k-old`) | `617,370,375` | `617.37 s` | `522.2 tok/s` | baseline | `256` / `max_tokens` (`prefill` arm) |
| `WIDE` (`swaflash-322k-new`) | `566,593,208` | `566.59 s` | `569.0 tok/s` | **−50.78 s** (`−80.6 ms/chunk`, **+8.96%**) | `8,192` / `max_tokens` (`FAIL`, `got=''`, `exp='D'`) |

- On `swaflash-322k-new`, decode (`54.8–56.8 tok/s`, `decode_us = 148.18 s`, `wall = 715.40 s`) produced coherent Kalamang grammar analysis (`thinking_chars=25,038`) converging on `D` (`"So D likely"`, `"So D."`) before exhausting `max_tokens=8192` mid-verification prior to emitting the final letter (consistent with prior `seed 11` runs on this item where `t1-on` needed `8,031` tokens to emit `D`).
- Both `old` and `new` hit the non-fatal `[inkspren] pinned setup not held: INK_KV4_GPU_PAGES=512: 511 device pages at row 262272 (KV metadata took the VRAM of a pinned page)` line identically (matching prior `pc-p1` / `centoff-322k-off` / `t1` runs with `INK_KV4_GPU_PAGES=512`), while holding `widths=[512]`.

### Check 6 — Cold-Bank Copy Overlap (`nsys` Plateau Trace)

Real prefill realized **87–88%** of stand-alone micro-benchmark kernel savings (`−100.4 ms/chunk` vs `−114.8 ms` wide at `640`, `−88.0 ms/chunk` vs `−100.2 ms` drop-in at `640`, and `−80.6 ms/chunk` vs `~−91.9 ms` scaled at `512`).

Capturing 3 plateau `640`-row chunks (`INK_PROFILE_FROM="3200,3"` on `bench/needle_31k.txt`, `INK_PREFILL_WIDTH=640 INK_COLD_BANKS=18-23`) with `nsys` (`bench/results/swa-phase2/nsys/summary.txt`) pinpoints the remaining `~11–14 ms/chunk`:

| Metric (per 640-row plateau chunk) | `old` (`5×128`) | `wide` (`1×640`) | Δ (`wide - old`) |
|---|---|---|---|
| Total GPU span | `904.97 ms` | `801.08 ms` | **−103.89 ms/chunk** |
| Kernel union (`6,046 → 4,606` launches) | `879.59 ms` | `764.67 ms` | **−114.92 ms/chunk** |
| SWA kernel sum (`600 → 120` launches) | `142.19 ms` | `25.46 ms` | **−116.73 ms/chunk (`5.58×`)** |
| H2D memcpy union (`1,914.4 MiB`, `57` ops) | `159.31 ms` | `158.75 ms` | `−0.56 ms/chunk` |
| **Exposed H2D (no kernel running)** | `24.05 ms` | `35.35 ms` | **+11.30 ms/chunk** |
| Overlapped H2D | `135.26 ms` | `123.40 ms` | `−11.86 ms/chunk` |
| GPU idle (neither K nor H2D) | `1.33 ms` | `1.05 ms` | `−0.28 ms/chunk` |

Shrinking the SWA kernels in layers `18–23` removed `~11.3 ms/chunk` of compute shadow over the cold-bank PCIe transfers (`24.05 → 35.35 ms/chunk` exposed H2D), leaving `−103.89 ms/chunk` net GPU speedup (`90.4%` of kernel savings).

## 3. Files Changed (`inkspren-swaflash/`)

- `crates/inkspren-gpu/src/kernels/cuda_tensor_attention.h`: `swa_flash_f32_smem_pipev` (`#if defined(INK_SWA_TENSOR) && !defined(INK_KV8)`).
- `crates/inkspren-gpu/src/kernels/tensor_attention.hip`: exports `k_swa_attn_flash`.
- `crates/inkspren-gpu/src/model/kernel.rs`: adds `KernelId::SwaAttnFlash => "k_swa_attn_flash"`.
- `crates/inkspren-gpu/src/device/mod.rs`: binds `KernelId::SwaAttnFlash` for CUDA non-KV8 builds (also retains Phase 1 `INK_DUMP_SWA_DIR` hook, off when unset).
- `crates/inkspren-gpu/src/schedule/mod.rs`: `swa_flash_enabled()`, `swa_wide_enabled()`, `log_swa_switches`, wide `EXT` chunk width on CUDA when `INK_SWA_WIDE=1`, and `SwaAttnFlash` dispatch.
- `crates/inkspren-gpu/src/lib.rs`: startup switch logging in `report_policy` plus env-gated `logits_trace` (`INK_DUMP_LOGITS`, `INK_DUMP_TOKENS`, `INK_FORCE_TOKENS`, zero-op when unset).

## 4. Landing Recommendation

Recommend **landing behind the opt-in switches (`INK_SWA_FLASH` / `INK_SWA_WIDE` off by default)** once `INK_DUMP_SWA_DIR` / `logits_trace` cleanup (or retention decision) is settled: the unset path is **9/9 bit-identical** to `inkspren/target/release`, while `INK_SWA_FLASH=1 INK_SWA_WIDE=1` cuts 110K prefill by `17.15 s` (`−100.4 ms/chunk`) and 322K prefill by `50.78 s` (`−80.6 ms/chunk`) with `~6e-3` KL and `1.6–3.1%` top-1 diff. Keep defaults off until a multi-task `bench/evals.py` run confirms full-suite LongBench v2 / MRCR v2 accuracy with higher token cap (`lbv2_66fcffd9bb02136c067c94c5` hit `max_tokens=8192` on seed 11).

## 5. Landing prep (Claude-Opus-Inkling-Orchestrator, 2026-12-08)

**Review.** I read the whole engine diff in `inkspren-swaflash/`.
- With both switches unset, every changed branch takes the old path: same kernel, same width of 128, same `tau` fill.
- The new kernel is only added. The old `tensor_attention` code is unchanged; I put back the indentation of its last loop, which Neon had shifted without changing the code.
- KV8 always uses the old kernel and prints one line saying so.
- The wide path also requires `query_start <= positions.start`, which keeps it off the `prepare_full_kv` path. ROCm doesn't have that condition. It is a safe restriction.

**Cleanup.** I took out the debug hooks, so the landing holds only the kernel and the two switches:
- `INK_DUMP_SWA_DIR`: `Device::dump_swa_inputs` and its call in the sliding-window launch.
- `logits_trace`: `INK_DUMP_LOGITS`, `INK_DUMP_TOKENS` and `INK_FORCE_TOKENS` in `lib.rs`.
- The teacher-forced logit tool is kept as `bench/micro/logits_trace.patch`, with notes on how to use it, for KL checks of later lossy changes. Neon's full diff, hooks included, is at `bench/results/swa-phase2/neon-worktree-full.diff`.
- The landing diff: 6 files, +543/−10. Most of it is the new kernel in `cuda_tensor_attention.h`; the rest is in `schedule/mod.rs`, `device/mod.rs`, `tensor_attention.hip`, `kernel.rs` and one line in `lib.rs`.

**Checks on the cleaned tree** (`3e5784d` + diff, binary sha `ab55283d4dd7cffb`):
- Build: clean, with no warnings from the new code. CPU tests: 115 passed, 0 failed.
- GPU gate (`swa-land-gate`, 12 min), all runs back to back:
  - shared binary against the cleaned tree with the switches unset: **9/9 identical**;
  - cleaned tree with both switches on against Neon's run of 12:48: **9/9 identical**, so the cleanup didn't change the kernel's output;
  - the serve logs show the switch line (and the KV8 fallback line under `--kv8`).
- With the switches on, the parity prompts prefill faster: 16.5K KV4 22.5 → 19.9 s, and the 48K spill prompt 108 → 101 s.

**Landing would mean:**
- commit on `swa-flash`, then fast-forward `cuda-2080` (still at `3e5784d`, so no conflicts);
- rebuild `inkspren/target/release` while nothing runs from it;
- parity of the rebuilt binary against the old one (9/9 expected, since the switches are off by default).

**Still open after landing:**
- Turning the switches on by default needs a quality check with more than one sample. The only 322K run with them on hit its 8,192-token cap. This item is a coin flip at that budget.

**Landed 2026-12-08** (user: "Yes, land it"): commit `8b8bd67` on `swa-flash`, fast-forwarded into `cuda-2080`. The shared binary `inkspren/target/release/inkspren` was rebuilt at 14:21; the old one is kept as `bench/results/bins/inkspren-3e5784d`. Parity of the old against the rebuilt binary, back to back: **9/9 identical** (`land-swaflash-1208-old` against `land-swaflash-1208`). `land-swaflash-1208` is the new parity reference. Nothing is pushed. The worktree `inkspren-swaflash/` is merged and can be removed.

## 6. Quality check for turning it on by default (GPU queue Q21, 2026-12-08)

`bench/micro/swaflash_quality.sh` ran on the shared binary `4e9d3b0` with both switches on, and the serve logs show the switch line. The "off" arm is earlier runs: with the switches off, the shared binary gives the same tokens as those runs' builds. All runs are KV4 sparse, greedy, without the runaway stop, with a 12,288-token cap.

| Set | Off | On | Items that changed |
|---|---|---|---|
| MRCR 9K–21K (Q9's 8 chats) | 3/8, mean 0.411 | **3/8, mean 0.413** | `0_0182` 1.000 → 0.123; `1_0384` 0.077 → 0.998 |
| MRCR 72K–88K (T2b's 8 chats) | 2/8, mean 0.266 | **0/8, mean 0.025** | `1_0218` 1.000 → 0 (cap); `1_0270` 0.999 → 0 (cap); the other 6 stay near 0 (mean 0.022 off, 0.033 on) |

- **Short chats:** no difference shown. One item flips each way.
- **Long chats:** both off-arm passes are lost and none is gained. The same two items also failed when the centroid fold was turned off (Q20, a much larger change).
  - `1_0218` only passed in the off arm after 9,683 tokens, once the runaway stop was turned off.
  - So these two passes may flip under any small change of the arithmetic. Eight items can't tell that apart from real harm: two losses out of two flips happen 1 time in 4 by chance.
- **Decision for now:** the switches stay **off by default**. They remain a speed option (~50 s at 322K).
- **What would settle it:** a control on the 72K–88K set with the switches off, but with a change that alters the arithmetic and nothing else (e.g. `INK_PREFILL_WIDTH=256` instead of 512; the width changes the tokens), ~60 min.
  - If `1_0218` and `1_0270` also fail there, the Q21 loss is within noise.
  - More chats at 80K in both arms would help too, but cost ~1 h per 8 chats per arm.

**Control (GPU queue Q22, 2026-12-08):** T2b's 8 chats at 72K–88K with the switches **off** but prefill width 256 instead of 512. That change alters only the arithmetic. Result: **0/8, mean 0.008**. `1_0218` and `1_0270` fail here too, both running to the cap.

| Item | off, w512 (Q17/Q18) | on, w512 (Q21) | off, w256 (Q22) |
|---|---|---|---|
| `1_0218` | **1.000** | 0 (cap) | 0 (cap) |
| `1_0270` | **0.999** | 0 (cap) | 0 (cap) |
| the other 6, mean | 0.022 | 0.033 | 0.011 |
| pass | 2/8 | 0/8 | 0/8 |

- **The two 80K passes are fragile.** They depend on the exact arithmetic of one run, so Q21's loss is within noise.
- **Nothing shows harm.** The short chats were even, the error against FP32 is unchanged, and the teacher-forced KL is ~6e-3. By Q21's rule, the switches **can become the default**. That is an engine change (default values, a rebuild, and a new parity reference, since long KV4 prompts give different tokens) and waits for the user's go-ahead.
- **Lesson:** 8 greedy MRCR chats at 80K can't judge small lossy changes; one item flipping is noise. For such changes, use the teacher-forced KL (`bench/micro/logits_trace.patch`) or many more items.

## 7. On by default (2026-12-08)

The user gave the go-ahead after Q22 ("Yes, make it default").

- **Change:** commit `b48fabd` on branch `swa-default`, fast-forwarded into `cuda-2080`. Only `schedule/mod.rs` changes:
  - both switches are on unless set to `0`: `INK_SWA_FLASH=0` brings back the old kernel, and `INK_SWA_WIDE=0` the 128-row tiles;
  - KV8 still uses the old kernel;
  - on KV4, startup logs one `CUDA SWA:` line naming the active choice. Section 1 of phase 2 ("both switches default off") describes the state before this change.
- **Checks on the worktree build, before landing** (`bench/parity.py --spill`):
  - default against Neon's switches-on run `land-swa-wide-1208-1406`: **9/9 identical** (`swadef-on-1208`);
  - `INK_SWA_FLASH=0` against the old default `land-moe-1208`: **9/9 identical** (`swadef-off-1208`).
- **Landing:** the old shared binary is kept as `bench/results/bins/inkspren-4e9d3b0`, and the shared binary was rebuilt at 23:19. Its parity run `land-swadef-1208` matches `swadef-on-1208` 9/9 and is the new parity reference.
- **What changes for others:**
  - Long KV4 prompts give different tokens than before 23:19 (31K and 48K parity prompts: new digests). KV8 and short prompts are unchanged.
  - Prefill on the parity prompts: 31K KV4 18.0 → 15.4 s; 48K spilled 83.5 → 76.7 s.
  - The 110K and 322K times on top of MoE v2 were not measured again. Phase 2 measured −17 s and −50 s on the build before MoE v2.
- **Clean-up:** `inkspren-swaflash/` and its branches `swa-flash` and `swa-default` are merged and can be removed. Nothing is pushed.
