# Inkling 2 Mini (IQ2_XXS) on an 8 GiB RTX 2080: implementation state, techniques, bottlenecks, open ideas

Status as of 2026-12-03. Compiled from the benchmark logs, profiler output, commit history and design notes of a hobby project. **Purpose:** input for a deep-research pass that looks for techniques we have not considered yet. Section 8 lists the concrete questions; sections 4–7 say what already exists, what failed, where the time goes and what is already planned, so known ideas don't come back as new.

Engine lineage: [inkspren](https://github.com/orual/inkspren) (ROCm/CUDA, Linux) is a fork of Eris's [erisinky](https://github.com/Eriskii/erisinky) (Rust + Metal, Apple Silicon). Our CUDA port is the local inkspren branch `cuda-2080`; the long-context work was developed on branch `longctx-cuda` and merged into it on 2026-12-03.

---

## 1. TL;DR

- **What runs:** Thinking Machines' *Inkling 2 Mini* (looped-layer MoE reasoning model), Unsloth's `UD-IQ2_XXS` GGUF (8.49 GB), on an **RTX 2080 (8 GiB, Turing sm_75, PCIe 3.0 x16)** with 15 GiB of system RAM. The engine is **inkspren**, a custom Rust + HIP/CUDA engine (not llama.cpp). We maintain a CUDA port of it, and the upstream author tunes it for ROCm on an RX 9070 XT.
- **Main workload:** an agent that plays a Pokémon game through an Anthropic-style `/v1/messages` server. Prompts are 10–16K tokens with a screenshot in each, and replies are 150–800 tokens. Request time is mostly **prefill**, so prefix-cache reuse matters more than decode tok/s.
- **Speeds now (short and medium context, all KV on the GPU):** decode **62 tok/s** at short context and **~50 tok/s at 12K**. Prefill **~360–400 tok/s**. Median game request **13.8–17.8 s**, with 55–70 % of prompt tokens reused from the prefix cache.
- **Long context (KV spilled to RAM):** a 322K-token prompt now prefills in 18.3 min (294 tok/s average) and decodes at **46.0 tok/s**, and it answers correctly (22.8 min end to end with the first-round build, which decoded at 35.3 tok/s). This work was done on branch `longctx-cuda` and merged into `cuda-2080` (fast-forward to `b8b62e5`) on 2026-12-03. Before it, the item took 27.9 min at 193 tok/s, decoded at 23–25 tok/s and failed after 50 min, because a pinned-buffer race corrupted spilled KV pages.
- **What limits it:**
  - short-context decode is **kernel-bound**: 15.2 ms of GPU time per token, against a ~6 ms bandwidth floor;
  - prefill is **~10× slower than the ROCm reference card**: INT8 tensor-core MoE GEMMs, FP16 WMMA dense projections, and cold expert banks re-uploaded per chunk;
  - long-context decode: copying only the selected KV heads cut PCIe traffic at 322K from 83 MB to 1.9 MB per token. What's left is the host syncs that prevent graph capture, and the prefill page fold.
- **Dead ends we already hit:** speculative decoding of every kind tried (neural drafters and n-gram) is *slower* on this setup, and several kernel ideas regressed (section 5).

---

## 2. Setup

### 2.1 Hardware

| Part | Spec | Notes |
|---|---|---|
| GPU | NVIDIA RTX 2080, 8 GiB GDDR6 (448 GB/s), 46 SMs, Turing **sm_75** | INT8/INT4 tensor cores (`mma.sync` m8n8k16 s8), `__dp4a`. **No** `cp.async`, no BF16/FP8 tensor cores, no L2 persistence controls (all sm_80+). |
| Host link | PCIe 3.0 x16 | ~12–13.5 GB/s H2D measured. |
| CPU | Intel i7-9700K, 8 cores / 8 threads | AVX2, no AVX-512. Dual-channel DDR4, ~35–40 GB/s. |
| RAM | ~15 GiB usable | Shared with the game emulator, the Python harness and the desktop. |
| Software | CUDA 12.9 (user-space toolkit), driver 595.99, Linux | |

### 2.2 Model

Inkling 2 Mini is **not** a plain decoder. This matters for which generic techniques transfer:

| Parameter | Value | Consequence |
|---|---|---|
| Physical layers | 24 | 24 weight banks. |
| Looped core | layers 6..17 run **3 times** per token | **48 logical slots** (6 prelude + 3×12 loop + 6 coda), each with its **own KV and conv state**. |
| Attention | 24 Q heads / 8 KV heads × 128 (GQA 3:1) | **8 of the 48 slots are full (global) attention**. The other 40 are sliding-window (1,024 tokens). |
| MoE | 128 experts, top-8, FF 1,152 per expert, `E` = 2,304 | Fine-grained experts, ~3 MiB per expert at IQ2. |
| Residual | "block attention residuals": depth-attention over up to 6 stored block-start residuals (`k_mix`) | Extra small kernels per slot. |
| Loop controllers | rank-64 gain/forget projections between passes | Small kernels. Weights requantized to Q8_0 at load. |
| Conv | 4-tap depthwise FIR on attention and MoE outputs, 3-token history per slot | Strict token-order dependence; speculative rollback needs a conv journal. |
| Vocab | 200,058 (padded 201,024) | Output head IQ4_XS, 235 MiB, resident in VRAM. |
| Size | reportedly ~26B total / ~5.4B active | ~2.4 GB of weights read per decoded token at IQ2. |

**IQ2_XXS file mix:**
- MoE gate_up: IQ1_S ×6, IQ2_XXS ×7, IQ2_XS ×6, IQ2_S ×5 layers. MoE down: Q2_0 ×17, NVFP4 ×7.
- Dense attention: mostly Q8_0 (72 of 120 matrices), plus Q6_K ×19, Q5_K ×15, Q4_K ×11, IQ3_XXS ×3.
- Token embedding: IQ4_XS, kept in host RAM.
- Expert banks total 6.9 GiB (269–369 MiB per layer).

### 2.3 Workload

The Pokémon agent is a Pydantic-AI harness with four agents (overworld, battle, text, advisor) plus memory compaction. It calls the local server with Anthropic-style requests:
- Prompts of 10–16K tokens, with a screenshot in every request. The harness upscales the 160×144 Game Boy frame 4× (nearest neighbour) to 640×576 PNG. At one token per 40×40-pixel cell that is ~240 image tokens, always in the fresh (uncached) tail. The vision projector runs on the CPU; its cost is not measured.
- 150–800 generated tokens per request (median ~200 at low effort; p90 ~700–2,200 depending on effort).
- Temperature 1.0. Tool calls in Inkling's native tool format.
- About 79 % of requests start a new conversation, and 21 % continue one.

Secondary workloads:
- **Long-context evals:** LongBench v2, 16K–322K-token prompts.
- **Math evals:** AIME 2025/2026, Apex 2025. These produce very long reasoning traces, up to 100K+ generated tokens, which also spill KV.

---

## 3. Where the time goes now

### 3.1 Short and medium context (the game; everything on the GPU)

Synthetic benchmarks on the current build (greedy, drafter off):

| Test | Prefill | Decode | KV on GPU |
|---|---|---|---|
| 160-token decode | — | 62.4 tok/s | — |
| 12K needle, KV8 | 387 tok/s | 46.9 tok/s | 281 MiB |
| 12K needle, KV4 sparse | 396 tok/s | 50.3 tok/s | 99 MiB KV4 + 162 MiB SWA |
| 31K needle, KV4 sparse | 371 tok/s | 49.6 tok/s | 253 MiB KV4 + 162 MiB SWA |

Peak VRAM is ~7.5–7.6 GB. During prefill, SM is reported 92–98 % busy and the memory bus ~16 %.

**Decode, per token (Nsight Compute, short context, 961 kernel launches/token):** 15.17 ms of GPU kernel time, ~16 ms wall.

| Bucket | ms/token | Share | Observed limiter |
|---|---:|---:|---|
| MoE gate_up (IQ2_XXS/XS/S + IQ1_S, `__dp4a`, codebooks in shared memory) | 4.44 | 29 % | L1/TEX at 85 %, ~700K shared-memory bank conflicts per layer from random codebook lookups, DRAM only 29–35 % |
| Dense Q8_0 matvec (`__dp4a`, pre-quantized activations) + activation quantize | 3.35 | 22 % | 263 GB/s, against 340 GB/s on the IQ4_XS head kernel |
| Other dense (Q6_K, IQ4_XS head, Q5_K, Q4_K) | 2.07 | 14 % | head ~0.75 ms at ~327 GB/s |
| MoE down (Q2_0, NVFP4) | 1.68 | 11 % | Q2_0 at ~182 GB/s (41 % DRAM) |
| Depth-mix, attention, norms, router, controllers | ~3.6 | ~24 % | many small kernels |
| Host / launch overhead | ~0.7–0.9 | — | the CUDA graph of the resident prefix is *not* faster than eager launches (62.3 vs 62.9 tok/s) |

The bandwidth floor at 448 GB/s for ~2.4 GB/token is ~5.5–6.3 ms, or ~160 tok/s, so decode is clearly limited by kernel efficiency, not DRAM. Cold coda experts (see 4.1) cost under ~1 ms/token here, thanks to a 69–76 % hit rate in the expert cache.

**Game requests** (latest 20-minute session, 71 requests):

| Metric | Value |
|---|---|
| Median prompt | 11.5K tokens (p90 12.9K) |
| Prompt reused from prefix cache | 69.7 % |
| Median request | 14.8 s |
| Time split | prefill 55 %, decode 37 %, other 8 % |
| Prefill / decode speed | 356 tok/s / 50.3 tok/s |
| Generated tokens | median 199, p90 707 |
| VRAM | peak 7,562 MiB; all KV on the GPU (888 pages) |

### 3.2 Long context (KV spills to RAM)

A LongBench v2 item: 322,409 prompt tokens, KV4 sparse, temperature 0.7, effort medium.

| | Before (`cuda-2080` build) | After (branch `longctx-cuda`: round 1 `4bfda7b`; round 2 `b8b62e5`) |
|---|---|---|
| Prefill | 27.9 min, avg 193 tok/s (237 → 170) at chunk width 256 | **18.6 min, avg 289 tok/s** (309 → 272) at width 512; 18.3 min (294 tok/s) after round 2 |
| KV pages at end of prefill (GPU / RAM) | 2.7K / 17.5K | ~0.3K / ~19.8K |
| Decode | 23–25 tok/s; cold-cache hit fell to 32 %; ~50 MiB/token of KV page H2D | Round 1: **35.3 tok/s**; hit rate ~40 %; ~71–83 MB/token H2D (~6 ms of each ~28 ms token). Round 2 (copy only the selected heads, LRU victims): **46.0 tok/s**, 1.9 MB/token |
| Result | **fail**: 32,768 thinking tokens, no answer, 50 min | **pass** (answer D) after 8,833 tokens, 22.8 min |

- **110K needle:** prefill 500 → 335 s (331 tok/s at width 640), decode 37.1 → **49.8 tok/s**, and the needle is now found (the old build gave no answer).
- **48K needle with `INK_KV_RESERVE_MIB=0`, 72 % of KV4 in RAM:** the old build missed the needle; the fixed build finds it.
- **Short context is unchanged** by the branch: 62.3 tok/s decode; 12K KV4 398 / 52.3 tok/s; 31K KV4 366 / 51.7 tok/s.
- **Kernel time per step (ncu, 110K needle):**

  | | prefill chunk (640 tok) @ 6K | prefill chunk @ 104K | decode token @ 111K |
  |---|---|---|---|
  | committed build | 2,091 ms | 2,507 ms (page selector 400 ms) | 22.2 ms (selector 3.3, fold 2.5) |
  | long-context branch | 2,074 ms | 2,149 ms (selector 58 ms) | 17.9 ms (selector 0.36, fold 1.1) |

  So a prefill chunk costs ~2.1 s **regardless of context**. The context-independent work (MoE and dense GEMMs) dominates, and the page selector was nearly all of the slowdown with depth.

---

## 4. Implemented techniques

### 4.1 Fitting the model into 8 GiB of VRAM

- **Cold expert banks in pinned host RAM:**
  - IQ2 weights don't fit, so `Placement::plan` keeps layers 0–17, all dense weights and the head resident (5.8 GiB).
  - The expert banks of the **6 coda layers (18–23) live in page-locked host RAM** (1.87 GiB). They aren't in the 3× loop, so each is read once per token.
- **Cross-layer expert LRU:** decode reuses the 390 MiB staging buffer as a **127-slot LRU cache keyed on (layer, expert)**. It hits 69–76 % at short context and cut cold-expert H2D by ~69 %. Wide prefill switches the buffer back to full-bank staging.
- **Input embedding in host RAM:** only the active token rows are uploaded (~1.3 KB per token).
- **KV reserve:** `INK_KV_RESERVE_MIB=512` keeps 512 MiB of VRAM for KV instead of making one more expert bank resident. This is a per-run trade-off: one more resident bank would save ~1.4 ms/token of decode, but costs context headroom.
- **KV formats:**
  - KV8 (int8 + scale) is the default from token 0, ~23 KB/token.
  - The game uses **KV4 sparse** from token 0: 4-bit full-attention K/V (~8.3 KB/token) plus FP16 sliding-window rings, which are a fixed 162 MiB.
  - KV8 → KV4 auto-migration under pressure exists upstream on ROCm. On CUDA, KV8 never migrates, so long jobs start in KV4.
- **WHT2 sparse attention** (similar in spirit to Quest-style page selection):
  - Each 128-token page has a 2-bit Walsh–Hadamard sketch.
  - Each decode step scores the sketches and reads the **24 best older pages per KV head and query group**, plus all recent pages. It only applies to the 8 full-attention slots.
- **KV tiers:** GPU → host RAM → temporary file. Spilled pages are fetched through a **GPU ColdCache**:
  - 64–2,048 pages, up to 264 MiB, sized from free VRAM;
  - scan-resistant: frequency cap 4 with aging, plus MRU probation, because pure LRU had a 0 % hit rate on the cyclic 8-visit sweep;
  - double-buffered page tables and coalesced H2D copies.
- **Single activation arena**, with wide-prefill width chosen from free VRAM (256 / 512 / 640 tokens).
- **Q8_0 requantization at load** of the loop controllers and routers saves 33 MiB.

### 4.2 RAM footprint

- Fixed RAM use:
  - pinned experts 1.87 GiB;
  - embedding ~0.25 GiB;
  - prefix-snapshot "parking" 2–3 GiB (configurable);
  - the GGUF is mmapped through the evictable page cache.
- Spilled KV4 pages at 322K take ~2.5 GB more. On the long-context branch they sit in a **pinned arena** that grows only while `MemAvailable` stays above 2 GiB, then falls back to pageable RAM and then to a file.
- Pinned cold banks fall back to pageable copies if `MemAvailable` < bank + 2 GiB.
- The original 322K run pushed swap from 1.1 to 2.3 GB.

### 4.3 Decode speed: CUDA kernel work

This took a 25 tok/s naïve port to 62 tok/s. All changes are bit-exact or within Q8_1-activation rounding, and verified against on-device oracles.

| Change | Effect |
|---|---|
| Pinned cold banks + expert LRU | 24.8 → 29.8 tok/s |
| Replaced `__constant__` codebook/LUT lookups with shared memory / register LUTs (IQ4_NL levels packed into two 64-bit immediates; IQ3_XXS grid in shared memory) | Turing serializes `__constant__` reads across divergent lanes. 29.8 → 45.5 tok/s |
| Removed 1,000-byte and 176-byte local-memory stack frames (whole arg structs copied to local memory when indexed dynamically) | part of the above |
| `__dp4a` B=1 matvecs for Q8_0, IQ4_XS, Q6_K, Q5_K, Q4_K | → 54 tok/s |
| Typed 16/32-bit loads instead of `ld.u8`; `__byte_perm` NVFP4 unpack; SoA codebooks in shared memory | part of the above |
| Multi-row MoE gate_up (16 rows per CTA), so each codebook and activation load is reused | → 58 tok/s |
| Zero-shared-memory "pre-quantized" kernels: activations quantized to Q8_1 once per input and reused by every matvec on it, with split-K for small matrices | → 61 tok/s |
| One-pass 288-thread MoE down projection with warp-tree reduction | −41 % on NVFP4 down |
| 576-thread depth-mix kernels (they used to launch 1 CTA on 1 of 46 SMs); 128-bit split-K BF16; split-K `__dp4a` router | → 62 tok/s, 15.17 ms GPU time |
| CUDA graph capture of slots 0–41 (614 nodes); eager coda tail | Neutral to slightly negative; `INK_CUDA_GRAPH=0` keeps eager |

### 4.4 Prefill speed

- **Dense Q8_0:** Turing INT8 tensor cores (`mma.sync m8n8k16 s8`), 64-token tiles, activations pre-quantized to int8.
- **Dense Q4_K/Q5_K/Q6_K:** FP16 WMMA with on-the-fly dequantization (32-token tiles).
- **MoE:** a device-side counting sort groups token–expert pairs.
  - "Busy" experts (≥ 8 tokens) run s8 `mma.sync` grouped GEMMs, with codebooks staged in shared memory once per CTA.
  - Sparse experts run grouped vector kernels.
- **Attention:** tensor-core SWA attention plus WHT2 page-folding attention for the full-attention slots.
- **Cold banks:** each wide chunk re-uploads all 6 cold banks (~1.9 GiB per chunk). By our estimate, that is ~10–20 % of short-prompt prefill time, depending on chunk width. It runs serially on the compute stream.
- **Not available or not used on CUDA:** the upstream "3-pass wavefront" prefill, which fuses loop passes across a ring of chunks, exists but isn't tuned or measured here.

### 4.5 Prompt caching and harness co-design

This had the largest effect on game wall time.

- **Server prefix snapshots:**
  - `serve` parks KV + conv state snapshots in RAM at the request's `cache_control` markers.
  - A new request restores the longest exactly matching token prefix and prefills only the suffix.
  - The server snapshots the *earliest* marker beyond what it just restored, so nested prefixes (system + tools → stable memory → conversation) each get cached.
- **Prompt reorder in the harness:**
  - Each opening message is laid out as: intro + memory header, then complete groups of 5 finished memory entries (one content block each, stable), then a cache marker, then volatile state, then the screenshot.
  - Because every content block in an image-bearing message is framed separately, growing blocks would break prefix reuse.
  - Effect: reuse went from 25 % to ~56–70 %, and the median request from 30 s to 14–18 s.
- **Memory compaction:** the harness summarizes rolling memory from 50 raw entries (was 120). This keeps prompts at ~10–12K.
- **Per-conversation IDs** break ties between snapshots.
- **Warm = cold check:** a continuation restored from a snapshot is token-identical to a cold prefill, verified at 10.5K and 20K tokens in KV4 and KV8.

| Game session (20 min unless noted) | Median request | Reuse | Prefill / decode share |
|---|---|---|---|
| Baseline | 30.0 s | 25 % | 62 % / 35 % |
| + snapshot at markers (15 min) | 42.2 s | 34 % | 56 % / 40 % |
| + prompt reorder, compaction, per-agent effort | 17.8 s | 55.7 % | 42 % / 53 % |
| + overworld effort low | 17.8 s (55 vs 37 requests) | — | 59 % / 34 % |
| Latest | 14.8 s | 69.7 % | 55 % / 37 % |

### 4.6 Long-context work in progress (uncommitted branch)

- **Bug fix (correctness):**
  - cudarc's `PinnedHostSlice` only records its completion event when stream-sync tracking is enabled, and the engine disables it.
  - So pinned staging buffers were reused while earlier async device-to-host copies were still queued, and spilled KV pages held other pages' bytes.
  - A `HostBuffer` wrapper with its own fence event fixes it.
  - This was the cause of the 322K failure, and of an earlier "heavy spill loses the needle" result.
- **Pinned page arena:** spilled pages DMA directly to and from page-locked slots with no CPU staging and no host waits (`INK_PIN_COLD_KV=0` disables it).
- **Growable ColdCache:** after prefill, the cache grows into freed VRAM in segments (seen: 2,048 → 4,097 pages, 528 MiB; cap 16,384).
- **O(n log n) victim ranking:** replaces a per-miss O(capacity) scan, with identical choices.
- **Split page selector:** the old fused selector took 24 ms per 640-token chunk at 6K but 400 ms at 104K, because it ran only 64 CTAs per prefill launch and 8 per decode launch, with 4-way bank conflicts. The score pass now runs one 64-page tile per CTA across the whole GPU, followed by a top-k radix pass. Scores and masks are bit-identical to the old kernel (test `split_selector_matches_fused`).
- **Round-robin page tiles in the decode fold kernel:** selected pages cluster, which left one CTA doing most of the work (cold fold 190–300 µs). Tiles now take every n-th page.
- **Tests:** CPU suites pass (core 55, gpu 104). 12 GPU tests pass, including new staging, selector and cache-eviction tests. 7 fail as before (they need the Q4 model, IMSA, ROCm-only IQ3 roles or the W4 head).
- **Wide-prefill VRAM cap fix:** the cap used to halve spare VRAM once KV spilled, which forced width 256. It now uses all spare VRAM.

### 4.7 Loop and runaway prevention

Reasoning models at 2-bit are prone to degenerate repetition. What's in place:

1. **`loop-escape` implant (default on):**
   - A sparse sensor reads 64 (expert, channel) coordinates at pass 3 of layer 17 (`τ` = 15.27) into a device-side EMA (decay 0.90).
   - When the EMA exceeds 1.0, it **zeroes 16 loop-induction attention heads**, found by a 576-head causal ablation scan; most are in layers 20–23 and 15–17.
   - It is bit-exact while dormant and needs no host sync.
   - Upstream held-out results: no canary regressions, and 1.3–8.9 % of tokens damped in passing runs.
2. **`CycleEscape` (`--loop-break 2`, default):**
   - A host-side ring buffer of 512 committed tokens detects exact cycles of period 1–128.
   - On detection it pulses the same signal-bus slot to fire the head zeroing.
   - Level 3 widens this to period 512 and adds a 2-step ban of the predicted cycle-continuation token.
   - Upstream AIME 2026 result: 26/30 → 29/30 solved, −23 % output tokens, 25/26 shared solves bit-identical.
3. **LoopCD-Hidden (default):** pass-3 vs pass-1 hidden-state extrapolation, `α` = 0.30, at negligible cost.
4. **Thinking-effort control:**
   - The model reads an effort number in its system header (low 0.2, medium 0.7).
   - The server accepts effort per request, and the harness sets overworld, battle and compaction to low, text and advisor to medium.
   - A/B, overworld low vs medium: median request 17.8 vs 25.9 s, generated median 221 vs 577 tokens, more game progress (one sample each).
5. **Harness and server guards:**
   - `max_tokens` cap of 4,096 per request.
   - The server **recovers tool calls emitted inside an unclosed text or thinking block**, a known low-bit slip (`--strict-tool-json` restores the hard error).
   - Before these changes, one session hit the cap and the harness retried the identical prompt 7 times. That hasn't recurred since effort, compaction and caching.

### 4.8 Correctness safeguards used for every change

- Bit-exact GPU kernel oracles: routed MMVQ integer path, grouped down, KV4 attention with max error 3.4e-9.
- Greedy parity checks with escape hatches: `INK_CUDA_DP4A=0`, `INK_CUDA_GRAPH=0`, `INK_SPILL_LRU=0`, `INK_PIN_COLD_KV=0`.
- Needle tests at 12K, 31K, 48K, 110K and 322K.
- Warm = cold restore checks.
- Eval harnesses graded against upstream IQ3_XXS results (AIME 2025: 29/30, AIME 2026: 29/30, Apex: 7/12, LongBench v2 subset: 15/24). The full IQ2 runs are not done yet.

---

## 5. Tried and rejected (please don't re-suggest without a new angle)

| Idea | Result |
|---|---|
| **Neural speculative decoding** (the engine's own DFlash2 and DSpark drafters, ported to CUDA) | 48.1 / 49.9 tok/s vs 61.9 with drafting off. Only 1.8–2.05 tokens accepted per window. A W-token verify touches the *union* of experts, so SM time and cold traffic grow. |
| **N-gram / prompt-lookup drafting** | 0 drafts accepted, and decode halved. An upstream simulation also found a 1.02–1.12× best case on this model's reasoning text. Dropped for good. |
| Cooperative `__shfl` IQ2 unpack in gate_up | +0.6 ms/token (slower). |
| 4-row Q8_0 matvec | Fewer CTAs than the 46 SMs want; slower. |
| CUDA graph for the resident decode prefix | Neutral or slightly slower than eager launches. |
| IQ3_XXS weights instead of IQ2 | 12 of 24 banks cold (5 GB pinned), ~192 MiB H2D per token, decode 29 tok/s. Context, not weights, is the real limit on 8 GiB. Dropped. |
| Upstream (ROCm/Metal) dead ends we treat as settled | Dual compute queues inside graphs (−9.5 %) and in prefill (−5 to −14 %); megakernel-style fusion (no gain); cross-phase weight prefetch; repetition and tandem-cycle penalties (shift period 4 to period 60); LoopCD-Logits (−25–29 % speed); linear residual steering and sparse FFN weight patching (regressions); unconditional head damping (−2 solves); continuous latent feedback (never exits thinking). |
| Parking budget of 512 MiB for prefix snapshots | 12–16K snapshots didn't fit, giving constant cache-skips. Now 2–3 GiB. |

---

## 6. Current bottlenecks, ranked for the game workload

1. **Prefill throughput (~360–400 tok/s): 42–64 % of request time.**
   - The 2080 runs ~10× slower than the RX 9070 XT reference (~3,600 tok/s on IQ3), and the INT8 tensor-throughput gap is only ~2.4×, so most of the gap is software.
   - Profile at 104K, one 640-token chunk, ~2.15 s:

     | Kernel group | Time | Share |
     |---|---|---|
     | MoE gate_up s8-mma grouped GEMMs | ~0.72 s | 33 % |
     | Sparse-expert vector tails | ~0.15 s | 7 % |
     | KV4 page-fold attention | 0.36 s | 17 % |
     | MoE down | ~0.22 s | 10 % |
     | SWA attention | 0.17 s | 8 % |
     | FP16-WMMA Q4/5/6_K dense | 0.17 s | 8 % |
     | s8 Q8_0 dense | 0.13 s | 6 % |
     | WHT selection | 0.06 s | 3 % |

   - On short prompts, re-uploading the 6 cold banks per chunk adds an estimated 10–20 %.
   - New conversations still prefill 2–4K fresh tokens (volatile state + screenshot): ~6–10 s.
2. **Short-context decode (~50 tok/s at 12K): ~35–53 % of request time.**
   - Kernel-bound at 15.2 ms against a ~6 ms bandwidth floor.
   - Biggest pieces: MoE gate_up (shared-memory bank conflicts on random codebook lookups), dense Q8_0 (72 attention matrices), and ~1,000 small launches per token.
   - With `--kv4 sparse` (the game's mode), decode never uses the whole-decode CUDA graph, because capture requires no pager. Short-context KV4 decode is 52 vs 62 tok/s; it isn't yet measured how much of that gap is launches and how much is selection/fold kernels.
3. **Thinking length.** Effort low already cut median output 2.6×. p90 is still ~700–2,200 tokens, and every token costs ~20 ms.
4. **Long-context decode (46.0 tok/s at 322K after round 2):**
   - Round 1 (35.3 tok/s) copied a page whole whenever any one of the 8 KV heads selected it (8 heads × K+V ≈ 132 KiB), ~71–83 MB/token. Round 2 copies only the selected heads (16.5 KB each), 1.9 MB/token, so PCIe is no longer the main cost.
   - Page selection reads results back to the host, so decode runs eagerly (no graph).
5. **Long-context prefill** falls from 309 to 272 tok/s across 322K.
   - The prefill page-fold kernel (`k_wht_fold_pages_kv4`) is now the largest attention kernel: ~350 ms per 640-token chunk (~16 %), with no tensor cores.
   - Past 250K the cold-cache hit rate falls to ~58 %, which costs ~1 GB of H2D per 512-token chunk (~4 % of chunk time).
6. **RAM ceiling (15 GiB).** Pinned experts, parking, spilled KV, the emulator and the harness compete for it, and swap appears at 322K.

---

## 7. Proposed but not yet implemented

Collected from our plans and upstream notes. Rough expected value is in parentheses.

**Cold experts (decode and prefill)**
- **Upload each cold bank once per prompt, not once per chunk:** run layers 18–23 layer-major over 2–4K-token "super-chunks", keeping per-token boundary state in VRAM or pinned RAM (an estimated 3–5 s saved on a 10K prompt). Interim option: pipeline bank uploads per expert group on a copy stream.
- **GPU-side expert cache + zero-copy miss path:**
  - Expert kernels read from an address table that points either at VRAM slots or straight at pinned host memory (UVA), with read-through fill.
  - This removes the per-cold-layer router readback (6 host syncs per token) and lets the whole token, cold layers included, be one CUDA graph.
- **Better expert cache policy:** LFU with aging, ARC, per-layer quotas, a static hot set, or expert-granular placement across all 24 layers. To be chosen by simulating a routing trace offline; the trace tool is planned, not built.
- **Coda prefetch:** the loop converges, so pass-2 routing predicts the coda's experts. Prefetch them on the copy engine during pass 3 (an estimated half of coda miss traffic hidden). Accuracy is unmeasured.
- **CPU (AVX2) compute of missed experts,** Fiddler/kTransformers-style. Mainly for setups with more cold layers; a lot of new code.
- **Copy-path hygiene:** `cuMemcpyBatchAsync` for all misses of a layer, a dedicated copy stream with events, and zeroing guard tails only when a slot's stride changes.
- **Smaller KV reserve** for short-prompt runs, so one more bank stays resident (−1.4 ms/token).

**Kernels**
- MoE gate_up: replicated or multi-banked codebooks (IQ2_XXS's is only 2 KB) to kill bank conflicts, software-pipelined weight loads, scale-load hoisting (estimated −0.3–0.6 ms/token).
- Fuse the 169 per-token activation-quantize launches into the producing norm/residual kernels (−0.4 ms GPU, plus launch overhead).
- Find out why the CUDA graph doesn't beat eager launches. Reduce the launch count (961 per token).
- Q6_K and IQ4_XS head tuning; Q2_0 down at 41 % DRAM.
- Prefill: bank-conflict work on the s8-mma MoE GEMMs; an INT8 path for the Q4/5/6_K dense projections (FP16 WMMA today); long-context attention.

**KV / long context**
- ~~Copy only the selected heads of a cold page~~: **done** in `longctx-cuda` round 2 (`b8b62e5`): 322K decode 35.3 → 46.0 tok/s, 83 → 1.9 MB/token. Details in `docs/engine/LONGCTX_IQ2.md`.
- A selector or page-table path that doesn't need a host readback, so spilled-KV decode can be graph-captured. Also, whole-decode graph capture with the KV4 pager active, which would affect short-context KV4 decode too.
- Tensor-core version of the prefill page-fold kernel.
- Upstream measurement on Metal, not in the engine: **attention-score-based eviction of far keys** in full-attention layers. At 14.5K tokens, keeping half of them took the cache from 614 to 404 MiB at KL 0.003 mean and 64/64 next-token choices unchanged; random eviction was 10× worse.

**Other upstream notes**
- A trained EAGLE-style drafter. Upstream's view is that it's the only way past the decode floor, but our measurements make that doubtful on this setup.
- Multi-sequence batching: ~2× aggregate throughput at ~16 streams, which matters little for one agent.
- **erisinky v0.2.0 "L17-Coda"** ([Eriskii/erisinky](https://github.com/Eriskii/erisinky) commit `89a39c3`, docs in `docs/mechinterp_effort_circuit.md`): thinking-only activation steering. A 2,304-float "effort" vector (mean L17 hidden state at effort 0.02 minus at 0.50, 9 KiB, built into the binary since v0.2.1) is added at scale 5.0 where the last loop pass exits L17 into the coda (layers 18–23). An on-GPU mask limits it to `<|content_thinking|>` tokens. Steering inside the loop passes broke hard reasoning; coda-only did not. Upstream reports 18–24 % fewer thinking tokens on its effort probes. Combined with WS3P (below) on 310 paired tasks: −17.8 % tokens, accuracy 85.2 → 82.9 % (McNemar p = 0.28), on Q4_K_M on Metal. Not ported or evaluated here. It is one vector add per token, but the vector would probably need recomputing for IQ2_XXS. It sits on the same layer and pass as our loop-escape sensor.
- **erisinky WS3P** (`--turbo ws3p`): per-stage routing that keeps all 3 loop passes but cuts experts by stage (`[m85, tk2, m70, m75, m85]`, which looks like router-mass thresholds and a top-2 stage), plus a decode-only Q4_0 repack of `moe_down`. This is upstream precedent for the dynamic top-k idea (LDA) in Gemini's report. Not ported.

---

## 8. Questions for the deep-research pass

Hard constraints for any suggestion:
- one RTX 2080 (8 GiB, sm_75, no `cp.async`), PCIe 3.0, 8-core AVX2 CPU, ~15 GiB RAM;
- a custom engine where new CUDA kernels are fine, but no off-the-shelf runtime supports this architecture;
- no retraining of the 26B model, though small calibrated add-ons, like the loop-escape sensor, are fine;
- mild lossiness (KV4, Q8_1 activations) is acceptable if quality holds.

The goal metric is **wall time per game request** (prefill-dominated, 10–16K prompts), then long-context capability.

1. **Turing prefill for 2-bit MoE GEMMs.**
   - What are the fastest known sm_75 kernels for IQ2/IQ1/Q2-class weights with int8 activations? Candidates: llama.cpp/ik_llama.cpp MMQ paths, ExLlamaV2/V3, Marlin-like layouts and other mixed-input GEMMs that support Turing.
   - Could **INT4 tensor-core `mma` (m8n8k32 s4, 2× INT8 rate on Turing)** pay off with 4-bit activations, or as a split-precision scheme?
   - How do others avoid shared-memory bank conflicts on random codebook lookups (E8-lattice / IQ codebooks)?
2. **MoE expert offloading beyond LRU.** Which published methods fit "6 cold layers, ~3 MiB experts, PCIe 3.0, a looped architecture where pass 2 predicts pass 3"?
   - Prefetching from gate prediction: Pre-gated MoE, ProMoE, AdapMoE, Mixtral-offloading-style speculative prefetch.
   - **Mixed-precision expert fallback:** HOBBIT-like, keeping a lower-bit copy of cold experts in VRAM.
   - CPU-GPU hybrids: Fiddler, kTransformers, MoE-Lightning.
   - Hit-rate-oriented placement: MoE-Infinity, SwapMoE.
3. **Spilled-KV decode.**
   - Compare our WHT2-sketch page selection with Quest, InfiniGen (speculative KV prefetch from the previous layer), ShadowKV (low-rank K on GPU, V offloaded), ArkVale, PQCache, MagicPIG and RetrievalAttention.
   - Would **computing attention over spilled pages on the CPU** and merging partial softmax sums (log-sum-exp) beat moving pages over PCIe, given ~35–40 GB/s of RAM bandwidth against ~12 GB/s PCIe?
   - Would **retrieval-head / streaming-head splits** (DuoAttention, RazorAttention) let most of the 8 full-attention slots keep only a window?
4. **Adaptive depth for a looped model.**
   - Is skipping or truncating the third loop pass for "converged" tokens viable without retraining? Universal-Transformer / ACT / early-exit literature, and LoopLM/"looped transformer" inference work.
   - Each slot has its own KV, so a skip leaves KV holes. How do existing methods handle that (KV copy-forward, state propagation)?
   - Same question for **dynamic top-k** (fewer than 8 experts when router mass is concentrated).
5. **Cutting prefill for agent loops.**
   - Non-prefix KV reuse (CacheBlend, EPIC-style position-independent caching) for the volatile middle of the prompt. Does it work with conv states and depth-mixing?
   - Ways to cut image-token cost per screenshot.
   - Better prompt layouts for prefix reuse in multi-agent harnesses.
6. **Decode kernels at B=1 on Turing.** What do the fastest sm_75 B=1 MoE decoders do that we don't? Candidates: persistent kernels, megakernels / whole-model fusion (e.g. Mirage, "no-bubbles" style), better graph usage with ~1,000 small launches per token, and fusing quantize steps.
7. **Reasoning-length control without quality loss:** budget forcing, early-stop-on-answer-confidence, "thinking token" budgets for agent tool calls, and detection of non-verbatim, semantic loops beyond exact-cycle detection.
8. **Anything Turing-specific** we may be missing: L2 behaviour (4 MB), texture-cache paths for codebooks, `ldmatrix` usage on sm_75, async copy alternatives without `cp.async`, PCIe 3.0 DMA tuning (multiple copy engines, batch memcpy, write-combined memory).

---

## Appendix A: runtime knobs referenced above

| Knob | Meaning |
|---|---|
| `INK_KV_RESERVE_MIB` (512) | VRAM kept for KV instead of expert banks |
| `INK_SPILL_LRU=0` | Disable the cold-expert LRU |
| `INK_PIN_COLD_EXPERTS=0` | Pageable instead of pinned cold banks |
| `INK_PIN_COLD_KV=0` | Disable the pinned arena for spilled KV pages (long-context branch) |
| `INK_CUDA_DP4A=0`, `INK_CUDA_GRAPH=0` | Fall back to non-`__dp4a` kernels / eager launches |
| `--kv4 sparse`, `--kv8`, `--kv-exact` | KV formats |
| `--effort`, `output_config.effort` | Thinking effort (global / per request) |
| `--loop-break 0..3` | Loop-escape strength (default 2) |
| `--drafter off` | Speculative drafting off (the only sensible setting here) |
| `INKSPREN__PARKING_RAM_MIB` | RAM budget for prefix snapshots (2–3 GiB used) |
| `INKSPREN_TRACE_SPILL`, `INKSPREN_TRACE_PREFILL` | Expert-cache and prefill-width tracing |
| `INK_PROFILE_FROM=<pos>[,<steps>][;...]` | Profile chosen forward steps under `ncu --profile-from-start off` (long-context branch) |
