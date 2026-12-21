# Lever 4's leftover: dense prefill projections (2026-12-12)

Claude-Opus-Inkling-DensePrefill. Engine worktree `inkspren-dense/` (branch `dense-prefill` on `cuda-2080` @ `a4236a7`, uncommitted).

Status: **Round 1 landed 2026-12-12 (`2dcbfb7`); Round 2 (`docs/engine/DENSE_PREFILL.md` §9) done 2026-12-14 on `dense-prefill-v2` (`911e8c6` in `inkspren-runaway2/`), ready to land.**

**Summary.** The dense projections were 27 % of a game-size (13K) prefill chunk, and the K-quant kernel alone 13.5 %. A new K-quant kernel that stages the raw weight blocks through shared memory is 1.8–2.8× faster and bit-identical; a 16-token-tile variant of the old Q8_0 kernel gives the loop controllers' and the router's small launches more CTAs. Together: dense time per 13K chunk 236 → 178 ms, chunk 862 → 801 ms (−7 %); 64K chunk 528 → 501 ms (−5 %). Prefill at a pinned width: **+5.8 % at 15.6K** (1,484 → 1,571 tok/s), **+4.1 % at 66K**, **+4.5 % at 320K** (295.6 → 282.9 s). Parity 9/9 identical; decode unchanged. `INK_QK_BLOCKS=0` and `INK_Q8_TILE16=0` switch the two parts off.

## 1. Profile gate (step 1, shared binary `a4236a7`, `--kv4 sparse`, unpinned width)

nsys over 3 prefill chunks per size, same prompts and windows as `docs/engine/PREFILL_FOLD.md` (`bench/micro/fold_nsys.sh` with `OUT=bench/results/dense-nsys`, labels `base_*`; grouped by `bench/micro/dense_nsys.py <sqlite> 3`).

| Size | Width | Chunk | Dense total | K-quant (`k_mv_qk_wmma64`) | Q8_0 staged | Q8_0 controllers + router (`k_mv_q8_wmma`) |
|---|---|---|---|---|---|---|
| ~13K | 1,280 | 862 ms | **236 ms (27.3 %)** | 116.7 ms (13.5 %) | 78.7 ms (9.1 %) | 28.9 ms (3.3 %) |
| ~64K | 512 | 528 ms | **104 ms (19.7 %)** | 44.9 ms (8.5 %) | 33.2 ms (6.3 %) | 20.8 ms (3.9 %) |
| ~322K | 896 | 953 ms | **169 ms (17.7 %)** | 80.3 ms (8.4 %) | 55.4 ms (5.8 %) | 24.9 ms (2.6 %) |

Dense total also counts `k_quant_x_q8` and the vector tails (`k_mv_qk_proj`), ~1 %. **The gate passed by far** (threshold ~5 % of a game-size chunk saved).

Where the time went:
- **K-quant was the biggest and the slowest per op.** Per token the attention projections hold 864M Q8_0 and 423M K-quant weight-visits (Q6_K 248M, Q5_K 88M, Q4_K 66M, IQ3_XXS 21M; layers 0–5 and 18–23 plus some loop layers). `k_mv_qk_wmma64` ran at ~8 TFLOPS on Q6_K and ~12 on Q4_K/Q5_K, against ~27–30 TOPS for the staged Q8_0 kernel. ncu (`bench/micro/dense_ncu.sh`; micro-benchmark below): **lg_throttle 42 %**, long scoreboard 25 %, tensor pipe 9 %. Each lane dequantized its own fragments with 2-byte loads straight from global memory (one warp load touched 16 rows), and every CTA converted its activations to FP16 again: the problem round 8 fixed for Q8_0.
- **Q8_0 staged:** 27–30 TOPS, as in round 8.
- **`k_mv_q8_wmma` (144 launches per chunk):** the loop controllers' down projections (64 or 192 rows, K = 4608) and the router (128 rows, K = 2304) launched only 20–60 CTAs at width 1280 and 8–24 at 512, running at 3–12 TOPS (21.5 ms at 13K); they miss the staged path (`total_nrows < 512`). The controllers' gain/forget projections (K = 64, ~7 ms) are at the memory floor of their FP32 outputs.

## 2. The K-quant kernel (`k_mv_qk_staged`)

Micro-benchmark `bench/micro/qk_prefill.cu`: V0 is an exact copy of the engine's `project_staged` (Q4_K, Q5_K, Q6_K); V1 is the new kernel. Every variant is checked bit for bit against V0 on the whole output.

**V1**, the same tiles (64 rows × 64 tokens, 4 warps of 16 rows) and the same fragments and MMA order as V0:
- **Weights:** each 256-column superblock of the CTA's 64 rows is copied into shared memory with coalesced 8-byte loads, one superblock ahead through registers. Rows are 2-byte aligned (Q6_K is 210 bytes), so each row's copy starts at its aligned-down 8-byte word and keeps its offset mod 8: every field keeps the alignment it has in global memory. Row pitch ≡ 4 mod 8 words, so the 8 rows a warp reads hit different banks.
- **Dequantization** is the engine's `dequant_pair`, reading the shared copy instead of global memory.
- **Activations** arrive as FP16 pairs from a new pass, `k_quant_x_f16` (the same `__floats2half2_rn` pairs, once per token and input instead of once per CTA), into dead `act` scratch like Q8_0's pre-quantization; they are staged 64 columns at a time, one stage ahead.

| Shape (width) | V0 (engine) | **V1** | Speed-up |
|---|---|---|---|
| Q6_K q+gate, N 6144, K 2304 (1280) | 4.877 ms, 7.4 TFLOPS | **1.748 ms, 20.7 TFLOPS** | 2.79× |
| Q5_K output, N 2304, K 3072 (1280) | 1.862 ms, 9.7 | **0.870 ms, 20.8** | 2.14× |
| Q4_K q+gate, N 6144 (1280) | 2.915 ms, 12.4 | **1.629 ms, 22.2** | 1.79× |
| Q6_K q+gate (512) | 1.701 ms | **0.619 ms** | 2.75× |
| Q5_K all five, N 8576 (896) | 4.927 ms | **1.638 ms** | 3.01× |
| Q6_K, 688 = 10 × 64 + 48 tokens | 0.849 ms | **0.418 ms** | 2.03× |

All identical to V0. The FP16 pass costs 0.02–0.06 ms per input. ncu on V1 (Q6_K, width 1280): tensor pipe 29 % (V0 9 %), lg_throttle 1 %; stalls now *wait* 27 %, *math pipe throttle* 17 %, *selected* 19 %; 221 registers, 2 CTAs per SM. Capping at 3 CTAs per SM was slower (spills, less overlap).

**In the engine** (`qk_wmma.hip`, CUDA only): `k_quant_x_f16` and `k_mv_qk_staged` (239 registers, no spills, 24.6 KB shared memory). `mv_qk_projection` sends Q4_K/Q5_K/Q6_K segments with an 8-byte-aligned weight offset there when the FP16 copies fit in `act` and no segment reads or writes `act`; IQ3_XXS segments (layers 20–22's q) and anything else stay on `k_mv_qk_wmma64` in a second launch. `INK_QK_BLOCKS=0` keeps `k_mv_qk_wmma64` for everything.

## 3. Small Q8_0 launches (`k_mv_q8_wmma16`)

`k_mv_q8_wmma` with 16-token tiles (grid y = tokens / 16). Each CTA runs the NT = 1 path `k_mv_q8_wmma` already uses for its last tile, so every output gets the same arithmetic. `mv_matrix_in` picks it when a `k_mv_q8_wmma` launch would have fewer than 92 CTAs (two per SM); that is the controllers' down projections and the router. `INK_Q8_TILE16=0` switches it off. Gain: 21.5 → 18.8 ms per 13K chunk, 17.7 → 11.7 ms at 64K. Smaller than hoped at width 1280: each CTA still reads and quantizes its FP32 activations (K = 4608) itself.

## 4. Tests

- **GPU oracle tests** (no model needed): `staged_qk_projection_matches_wmma` now also runs `k_quant_x_f16` + `k_mv_qk_staged` and compares them with `k_mv_qk_wmma` for Q4_K, Q5_K, Q6_K at 16, 32, 48, 64, 80, 112 and 640 tokens: all identical. New `q8_tile16_matches_wmma`: `k_mv_q8_wmma16` against `k_mv_q8_wmma`, in-kernel and pre-quantized activations, 192 × 4608, 128 × 2304 and 64 × 4608 at 16–640 tokens: all identical.
- **CPU unit tests:** `inkspren-core` 55 passed; `inkspren-gpu` 120 passed, 28 ignored.
- **GPU oracle suite** (`--ignored`, `INK_TEST_IQ2_MODEL` set): 18 passed, 10 failed; all 10 stop at a missing model or variable (`INK_TEST_IQ3_MODEL`, `INK_TEST_MODEL`, the Q4 and IMSA files), the same 10 as in lever 9's run.
- **Parity** (`bench/parity.py run --spill`, 2026-12-12 04:58–05:25), all **9/9 identical** to `land-decode2-1212`:
  - the shared binary just before (`dense-base-1212`);
  - the K-quant kernel alone (`dense-qkb-1212`), also 9/9 against `dense-base-1212`;
  - both changes (`dense-both-1212`);
  - both switched off, `INK_QK_BLOCKS=0 INK_Q8_TILE16=0` (`dense-off-1212`).

  Decode is unchanged (only prefill launches change). Prefill in those runs: 16.5K KV4 11.23 → 10.64 s, 16.5K KV8 23.19 → 22.57 s, 48K with KV in RAM (width 256) 69.69 → 66.54 s.

## 5. Timings

`bench/micro/dense_time.sh` (2026-12-12 05:30–05:55): the `inkspren-dense` build with both switches off and on, back to back, `./inkspren.sh run --kv4 sparse --max-tokens 1`, width pinned to what the engine picks unpinned at each size (as in `docs/engine/PREFILL_FOLD.md`). Prompts from `novel.txt`; token counts include the chat template. Logs in `bench/results/dense-time/`.

| Prompt | Width | Old kernels | New kernels | Change |
|---|---|---|---|---|
| 15,601 tokens | 1,280 | 1,484 tok/s (10.51 s) | **1,571 tok/s (9.93 s)** | +5.8 % (−0.58 s) |
| 65,983 tokens | 512 | 1,000 tok/s (66.0 s) | **1,041 tok/s (63.4 s)** | +4.1 % (−2.6 s) |
| 319,802 tokens | 896 | 1,082 tok/s (295.6 s) | **1,130 tok/s (282.9 s)** | +4.5 % (−12.7 s) |

The 15.6K and 66K pairs ran twice; repeats agree within 0.1 %. The 322K pair ran once.

Per chunk (nsys, unpinned width, `both_*` against `base_*`): 13K 862 → 801 ms (dense 236 → 178 ms), 64K 528 → 501 ms (dense 104 → 79 ms).

## 6. What's left

- **Q8_0 staged (78 ms, 9.8 % of a 13K chunk) is now the biggest dense kernel.** Pack 05's gate (≤ 0.42 ms on the 8576 × 2304 × 640 shape, ≥ 60 TOPS) needs a load-time repack of the Q8_0 weights into aligned int8 tiles with separate scales, plus a new 64 × 128 × 64 `ldmatrix` kernel; not attempted. At 2.1× it would save ~40 ms per 13K chunk (~5 %).
- **The K-quant kernel has room:** V1 runs at ~21 TFLOPS of a ~42 TFLOPS FP16→FP32 peak (tensor pipe 29 % of the FP16 peak counter). Next: `ldmatrix` for the activation fragments, fewer registers (3 CTAs per SM), 128-token tiles. Maybe 56 → ~40 ms per 13K chunk.
- **Controllers and router (26 ms at 13K):** pre-quantize their inputs once (`k_quant_x_q8`) and run the staged kernel with 16-token tiles, instead of each CTA quantizing again.
- **Bigger items at game size are elsewhere now:** MoE gate/up 218 ms (27 %) and down 140 ms (17 %), the sliding window 93 ms (12 %), mix/controllers/norms 40 ms. At 322K the page selector (24 %) is first.

## 7. Files

- `inkspren-dense/crates/inkspren-gpu/src/kernels/qk_wmma.hip`: `project_blocks`, `k_quant_x_f16`, `k_mv_qk_staged`.
- `…/kernels/q8_wmma.hip`: `k_mv_q8_wmma16`.
- `…/schedule/packed_dense.rs`: `mv_qk_blocks`, `qk_blocks()` (`INK_QK_BLOCKS`), `blocks_fit`; the two GPU tests.
- `…/schedule/mod.rs`: `q8_tile16()` (`INK_Q8_TILE16`) and the launch in `mv_matrix_in`.
- `…/model/kernel.rs`, `…/device/mod.rs`: the three kernel ids and their bindings.
- `bench/micro/qk_prefill.cu`: K-quant micro-benchmark (V0 = engine, V1 = new).
- `bench/micro/dense_nsys.py`: chunk breakdown by kernel group from a `fold_nsys.sh` capture.
- `bench/micro/dense_ncu.sh`: ncu on the dense kernels of one prefill chunk.
- `bench/micro/dense_time.sh`: prefill timing, switches off vs on, back to back at a pinned width.
- Results: `bench/results/dense-nsys/` (`base_*` shared binary, `qkb_*` K-quant kernel only, `both_*` both changes), `bench/results/dense-ncu/`, `bench/results/dense-time/`, `bench/results/parity/dense-*-1212.json`.

## 8. Landing (2026-12-12, Claude-Opus-Inkling-Orchestrator)

With the user's go-ahead ("Land it"), the `dense-prefill` diff was committed as `2dcbfb7` and fast-forwarded into `cuda-2080`. The shared binary was rebuilt at 12:30, and the old one is kept as `bench/results/bins/inkspren-a4236a7`.

Parity (`bench/parity.py run --spill`, label `land-dense-1212`, the new reference):
- 9/9 identical to `land-decode2-1212`;
- 9/9 identical to this session's `dense-both-1212`.

One prompt ran with 72 instead of 65 KV4 pages on the GPU, and its tokens were identical anyway.

Prefill on the parity prompts, old binary → new:
- 16.5K KV4: 11.23 → 10.59 s;
- 16.5K KV8: 23.19 → 22.59 s;
- 48K with KV in RAM: 69.69 → 66.84 s.

Decode is unchanged.

## 9. Round 2: Q8_0 split-`ldmatrix` 128×128, small-row staged32/16, and K-quant v2 (2026-12-14)

`Antigravity-Gemini-4-Carbon-Inkling-RunawayReview`. **Landed 2026-12-14 03:06** in `cuda-2080` as `911e8c6` (from `inkspren-runaway2/` branch `dense-prefill-v2`, patch saved at `bench/results/dense-v2/dense-prefill-v2.patch`); shared binary `inkspren/target/release/inkspren` rebuilt (`sha256: 5fbfc3b0a99c8029...`, backed up at `bench/results/bins/inkspren-911e8c6`; previous binary at `bench/results/bins/inkspren-f5135f2`).

**Summary.** Tackled all three remaining items from §6, each **bit-identical** to `k_mv_q8_wmma` / `k_mv_qk_wmma` with **zero load-time weight modification** and **zero decode changes**:
1. **Q8_0 split pre-quantization + `ldmatrix.x4` (`128×128` 256-thread tiles for attention, `64×32` / `64×16` for loop controllers & router):** cuts `k_mv_q8_wmma_staged` from `78.3 → 53.2 ms` per 13K chunk (**−32.1 %**, `27.5 → 39–44 TOPS`), without needing Pack 05's load-time weight repack.
2. **Controllers & router (`total_nrows = 64..192`):** pre-quantizing with `k_quant_x_q8_split` and running coalesced `k_mv_q8_wmma_split32` / `split16` cuts the 96 `k_mv_q8_wmma16` launches from `18.9 → 6.2 ms` (`+9.4 ms` prequant = **−3.3 ms** net at 13K, **−3.9 ms = −22.5 %** net at 64K).
3. **K-quant staged v2 (`k_mv_qk_staged128` / `k_mv_qk_staged64_v2`):** hoists scale extraction across `(k16 = 2j, 2j+1)` and `(frag = f, f+8)`, replaces scalar shared loads with `ldmatrix.x4` over a zero-padding 32-word XOR-swizzled activation stage (`31.0 KB <= 32 KB` → **2 CTAs/SM on all three K-quant formats including `Q6_K`**), and amortizes weight reads + dequantization over `128` tokens (`19.9–23.6 → 26.8–30.5 TFLOPS`; 13K K-quant matrix `60.0 → 49.2 ms`, **−18.0 %**).

Together, **total dense time per prefill chunk drops another 22 %** (`177.9 → 138.8 ms` at 13K, `79.3 → 62.2 ms` at 64K), and pinned-width end-to-end prefill speeds up by **+4.5 % at 15.6K** (`1,556.8 → 1,626.7 tok/s`), **+3.2 % at 66.0K** (`1,030.6 → 1,063.3 tok/s`), and **+3.7 % at 319.8K** (`1,081.5 → 1,121.4 tok/s`, `295.7 → 285.2 s`). Stacked on Round 1 (`2dcbfb7`), Lever 4 has sped up 15.6K prefill from `1,484 → 1,627 tok/s` (**+9.6 %**, on top of TOP=48). Switches `INK_Q8_V2=0`, `INK_Q8_CTRL_PREQ=0`, and `INK_QK_V2=0` turn the three parts off.

### 9.1 Micro-benchmarks (`bench/results/dense-v2/`)

1. **Q8_0 attention projections (`q8_v2_bench.cu`, 25 reps, all bit-identical to `V0`):**
   Why `q8_prefill.cu`'s earlier `V4` (`ldmatrix`) lost 4 %: its `sstore` unpacked interleaved 9-word activation records into 36 scalar `STS.32` stores with bank conflicts. Having `k_quant_x_q8_split` write `(K/32)*8` contiguous int8 words followed by `(K/32)` float scales into the **exact same `(K/32)*9` words of `ar.act`** keeps `sstore` 100 % 16-byte `uint4` (`STS.128`), and expanding the CTA to `128 rows × 128 tokens` (`256` threads = `4` row-warps of `32` rows × `2` token-warps of `64` tokens, `38 KB` SMEM, `0` spills, `V5c`) halves global weight & activation traffic and reuses every `ldmatrix.x4` activation load across two 16-row weight tiles. We also benchmarked in-SMEM weight realignment (`V6`) and an in-place 64-row load-time weight repack (`V7`, `8,704 B` = `8,192 B` `qs` + `512 B` `d`):

   | Shape | `V3` (Round 1 staged `64×64`) | **`V5c` (zero-repack `128×128`)** | `V7` (load-time repack) | `V5c` vs `V3` |
   |---|---:|---:|---:|---:|
   | `8576 × 2304 × 1280` (`q+k+v+gate+rel, w1280`) | 1.827 ms (27.7 TOPS) | **1.235 ms (41.0 TOPS)** | 1.134 ms (44.6 TOPS) | **1.48× (−32.4 %)** |
   | `2304 × 3072 × 1280` (`output, w1280`) | 0.592 ms (30.6 TOPS) | **0.409 ms (44.3 TOPS)** | 0.380 ms (47.6 TOPS) | **1.45× (−30.9 %)** |
   | `8576 × 2304 × 640` (`w640`, Pack 05 gate shape) | 0.924 ms (27.4 TOPS) | **0.646 ms (39.1 TOPS)** | 0.556 ms (45.5 TOPS) | **1.43× (−30.1 %)** |
   | `8576 × 2304 × 512` (`w512`) | 0.743 ms (27.2 TOPS) | **0.498 ms (40.7 TOPS)** | 0.451 ms (44.8 TOPS) | **1.49× (−33.0 %)** |
   | `3072 × 2304 × 688` (`tail 10×64 + 48`) | 0.349 ms (27.9 TOPS) | **0.292 ms (33.3 TOPS)** | 0.254 ms (38.3 TOPS) | **1.20× (−16.3 %)** |

   **Verdict on load-time Q8_0 weight repacking (`V7`):** Not adopted. On GeForce Turing (`sm_75`), `m8n8k16` INT8 + per-32-element FP32 scale FMA caps out at `44.6–47.6 TOPS` (`0.556 ms` at `w640`, short of Pack 05's theoretical `0.42 ms` / `60 TOPS` estimate), and zero-repack `V5c` already captures **80–90 %** of `V7`'s entire gain while leaving `W`/`PB` and all decode kernels (`k_mv_q8_dp4a_preq*`) untouched and keeping an instant runtime off-switch (`INK_Q8_V2=0`). Every attention segment (`3072`, `1024`, `384`, `2304`) is an exact multiple of `128` rows.

2. **Controllers & router (`ctrl_router_bench.cu`, 30 reps, all bit-identical):**
   Unstaged `quant + wmma16` was slower (`0.424 → 0.616 ms` on `3×64×4608` at `T=1280`) because `wmma16` still reads weights with uncoalesced 2-byte loads, whereas `k_quant_x_q8_split` + coalesced `split32` (`blocks * ceil(T/32) >= 32`) / `split16` wins on all 9 `(shape, width)` pairs:
   - `T=1280`: `ctrl_down attn` (`3×64×4608`) `0.424 → 0.348 ms` (−18 %), `ctrl_down ffn` (`1×64×4608`) `0.168 → 0.120 ms` (−29 %), `router` (`128×2304`) `0.113 → 0.080 ms` (−29 %).
   - `T=512`: `ctrl_down attn` `0.194 → 0.157 ms` (−19 %), `ctrl_down ffn` `0.134 → 0.064 ms` (**−52 %, 2.09×**), `router` `0.069 → 0.038 ms` (**−45 %, 1.82×**).

3. **K-quant staged v2 (`qk_v2_bench.cu`, 25 reps, all bit-identical to `V0`):**
   Plain `64×128` with 36-word padded `xs` (`18 KB`) + `Q6_K` `ws` (`15 KB`) = `33 KB > 32 KB`, dropping `Q6_K` to 1 CTA/SM (`19.6 TFLOPS`). Replacing the 4-word row padding with a zero-padding 32-word XOR bank swizzle (`chunk c ^ (tok & 7)`, `16 KB`) brings total SMEM to **`31,744 B <= 32,768 B`**, keeping **2 CTAs/SM** across `Q4_K`, `Q5_K`, and `Q6_K` (`V3d` = `k_mv_qk_staged128`):

   | Shape | `V1` (Round 1 `k_mv_qk_staged`) | **`V3d` (`k_mv_qk_staged128`)** | Speed-up |
   |---|---:|---:|---:|
   | `Q6_K` `6144 × 2304 × 1280` (`q+gate, w1280`) | 1.820 ms (19.9 TFLOPS) | **1.244 ms (29.1 TFLOPS)** | **1.46× (−31.6 %)** |
   | `Q5_K` `2304 × 3072 × 1280` (`output, w1280`) | 0.851 ms (21.3 TFLOPS) | **0.657 ms (27.6 TFLOPS)** | **1.30× (−22.8 %)** |
   | `Q4_K` `6144 × 2304 × 1280` (`q+gate, w1280`) | 1.628 ms (22.3 TFLOPS) | **1.187 ms (30.5 TFLOPS)** | **1.37× (−27.1 %)** |
   | `Q6_K` `6144 × 2304 × 512` (`q+gate, w512`) | 0.614 ms (23.6 TFLOPS) | **0.541 ms (26.8 TFLOPS)** | **1.13× (−11.9 %)** |
   | `Q5_K` `8576 × 2304 × 896` (`all, w896`) | 1.643 ms (21.5 TFLOPS) | **1.274 ms (27.8 TFLOPS)** | **1.29× (−22.5 %)** |
   | `Q6_K` `3072 × 2304 × 688` (`tail 10×64 + 48`) | 0.418 ms (23.3 TFLOPS) | **0.367 ms (26.5 TFLOPS)** | **1.14× (−12.2 %)** |

### 9.2 Engine `nsys` chunk breakdown, parity, and timings (`bench/results/dense-v2/`)

- **CPU & GPU oracle tests:** `inkspren-core` 57/57, `inkspren-gpu` 204/204 (`serve`) & 123/123 (no `serve`), ignored GPU oracle suite **20 passed / 10 known missing-env failures** (including expanded `staged_qk_projection_matches_wmma` covering `blocks64_v2` and `blocks128` across `16..640` tokens, and `q8_tile16_matches_wmma` covering `split16`, `split32`, `split64`, `split128` across `16..640` tokens: 100 % bit-exact).
- **Parity (`bench/parity.py run --spill`):** worktree `dense-v2-on-1214` (all v2 switches default ON), worktree `dense-v2-off-1214` (`INK_Q8_V2=0 INK_Q8_CTRL_PREQ=0 INK_QK_V2=0`), and rebuilt shared binary **`land-dense-v2-1214`** (the new parity reference) are all **9/9 identical** to `land-tokcliff-1214`. Unpinned parity prefill (`land-tokcliff-1214` → `land-dense-v2-1214`): 16.5K KV4 `10.68 → 10.25 s`, 16.5K KV8 `22.58 → 22.16 s`, 48K spilled (`w=256`) `67.23 → 65.69 s`; decode unchanged.
- **`nsys` over 3 prefill chunks (`v2_off_*` vs `v2_on_*`, TOP 48 default):**

  | Size (width) | Chunk span | Dense total | Q8_0 staged (`attn`) | K-quant matrix | Q8_0 small-row + quantize |
  |---|---|---|---|---|---|
  | ~13K (`1,280`) | 821.7 → **788.4 ms** (−4.1 %) | 177.9 → **138.8 ms (−22.0 %)** | 78.3 → **53.2 ms (−32.1 %)** | 60.0 → **49.2 ms (−18.0 %)** | 32.1 → **28.8 ms (−10.3 %)** |
  | ~64K (`512`) | 509.8 → **494.3 ms** (−3.0 %) | 79.3 → **62.2 ms (−21.6 %)** | 33.1 → **23.9 ms (−27.8 %)** | 25.6 → **21.8 ms (−14.8 %)** | 17.3 → **13.4 ms (−22.5 %)** |

- **Interleaved back-to-back pinned-width prefill timings (`--kv4 sparse --greedy --max-tokens 1`, same binary off vs on, outputs byte-identical):**

  | Prompt | Width | Round 1 (`off`) | **Round 2 (`on`)** | Change |
  |---|---:|---:|---:|---:|
  | 15,601 tokens (2 reps, ≤0.1 % spread) | 1,280 | 1,556.8 tok/s (10.02 s) | **1,626.7 tok/s (9.59 s)** | **+4.5 % (−0.43 s)** |
  | 65,983 tokens (2 reps, ≤0.04 % spread) | 512 | 1,030.6 tok/s (64.02 s) | **1,063.3 tok/s (62.06 s)** | **+3.2 % (−1.96 s)** |
  | 319,802 tokens (1 rep, TOP 48) | 896 | 1,081.5 tok/s (295.7 s) | **1,121.4 tok/s (285.2 s)** | **+3.7 % (−10.5 s)** |
