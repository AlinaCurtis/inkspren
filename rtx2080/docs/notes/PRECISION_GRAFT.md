# Precision graft (lever 23): bundle G2

Claude-Opus-Inkling-Graft, 2026-12-08/09. Background: `docs/research/GEMINI_PACKS_TRIAGE.md` section 03, `docs/research/gemini_packs/03-hybrid-gguf-surgical-precision-upgrade.md` and its answer.

## Short version

- **Built:** `models/Inkling-2-Mini-UD-IQ2_XXS-G2.gguf`. Layer 23's six attention matrices, plus `attn_q`/`attn_rel` of layer 5 and `attn_q` of layer 17, are now Q8_0, copied byte for byte from `ggml-org/Inkling-2-Mini-GGUF` (Q8_0). That is the same checkpoint: the F32 tensors are byte-identical, and its Q8_0 equals the reference encoding of Unsloth's BF16. Layer 17's `attn_rel` was already Q8_0.
- **Verified:** the other 735 tensors are byte-identical; the base file is untouched (its hash matches Unsloth's).
- **Engine:** no change needed. Every attention slot accepts Q8_0, and decode and prefill pick kernels per tensor.
- **Cost:** +14.86 MiB of VRAM out of free VRAM. No expert bank goes cold, and the expert cache is unchanged. Short-prompt decode −0.3 %; 12K–110K speed within noise.
- **Quality:** teacher-forced NLL over 53K tokens of four real texts (a novel, an academic handbook, a tax statute, a code repository) at 8K, 32K, 110K and 300K: **no difference** (G2 − base = +0.00004 ± 0.001 nats). G2 shifts the predictions exactly as much as a harmless prefill-width change does. MRCR 9K–21K: 1/8 → 2/8, which is noise for 8 chats.
- **Verdict:** cheap and harmless, but no gain shown. Not the default. G5 not recommended on this evidence.

## 1. What G2 changes

Nine tensors go to Q8_0, copied byte for byte from a public Q8_0 GGUF of the same checkpoint. Everything else stays byte-identical.

| Tensor | Now | Weight error now | Q8_0 error | Bytes |
|---|---|---|---|---|
| `blk.23.attn_q` | Q4_K | 8.02 % | 0.58 % | +3.37 MiB |
| `blk.23.attn_gate` | Q4_K | 7.83 % | 0.56 % | +3.37 MiB |
| `blk.23.attn_k` | Q5_K | 4.19 % | 0.62 % | +0.84 MiB |
| `blk.23.attn_v` | Q5_K | 4.12 % | 0.57 % | +0.84 MiB |
| `blk.23.attn_output` | Q5_K | 3.97 % | 0.54 % | +2.53 MiB |
| `blk.23.attn_rel` | Q4_K | 8.02 % | 0.60 % | +0.42 MiB |
| `blk.5.attn_q` | Q6_K | 1.87 % | 0.56 % | +1.63 MiB |
| `blk.5.attn_rel` | Q6_K | 1.92 % | 0.59 % | +0.20 MiB |
| `blk.17.attn_q` | Q6_K | 1.88 % | 0.56 % | +1.63 MiB |
| **Total** | | | | **+14.86 MiB** |

"Weight error" is the relative RMS error of the dequantized tensor against the BF16 original (‖deq − bf16‖ / ‖bf16‖), from Unsloth's UD-Q8_K_XL, which stores these tensors in BF16. `blk.17.attn_rel` is already Q8_0 (0.63 %) and is left alone; `blk.17.attn_gate` is Q6_K but not part of G2.

## 2. Engine check: no change needed

- **Loading.** The IQ2_XXS file binds through `RuntimeFormat::MixedIq` (`model/runtime_model.rs`, picked because `token_embd` and `output` are IQ4_XS). Its dense binder `iq3::mixed_dense` accepts Q8_0 in every attention role (Q, gate, K, V, output, rel), plus Q4_K/Q5_K/Q6_K (and IQ3_XXS for Q). Shapes are checked per role, types per tensor.
- **Decode.** Each matvec segment carries its own `wtype` (`Step::seg`), and the decode projection splits segments by type (Q8_0, IQ4_XS, Q6_K, Q5_K, Q4_K, BF16) before launching (`schedule/mod.rs`, around the `push_dp4a` loop).
- **Prefill.** `attention_projection_tiles` sends Q8_0 segments to `mv_q8_projection` (with `k_mv_q8_wmma_staged`) and K-quants to `mv_qk_projection`; the output projection picks the same way. The ROCm wavefront path does too.
- These slots already hold Q8_0 in other layers (layer 11 is all Q8_0), so G2 only uses kernels that run today.
- **`token_embd` (optional, not done).** The input embedding stays in host RAM (startup line: "input embedding in RAM"); rows are gathered on the host and uploaded per token or chunk. A Q8_0 copy would cost +235 MiB of RAM and no VRAM, but it needs engine work: the format is chosen from the (embedding, output) type pair, so (Q8_0, IQ4_XS) is rejected at load; `embedding()` requires IQ4_XS for this format; the embed kernels exist only for Q4_K and IQ4_XS (`Embed`, `EmbedIq4Xs` and their batch versions); `load_verify_graph` asserts the type. Left out of G2.

## 3. Donor and checkpoint identity

- **Our file** is Unsloth's current `Inkling-2-Mini-UD-IQ2_XXS.gguf`: its SHA-256 matches the LFS hash on `unsloth/Inkling-2-Mini-GGUF` (`2f953a44…07c544`, 8,486,237,632 bytes; repo revision `8078d14`).
- **Donor:** `ggml-org/Inkling-2-Mini-GGUF`, file `Inkling-2-Mini-Q8_0.gguf` (27.8 GB, LFS `d57542f8…2f45da`, repo revision `0bdc580`). Same architecture (`inkling2_loop`), and all 704 of its tensors exist in ours with identical names and shapes. It lacks only our 40 per-expert `.scale` tensors (its experts are plain Q8_0).
- **Same checkpoint:** 20 F32 tensors (layer 23's norms, clips, convs, rel bias and the 1.2 MB router, `output_norm`, `token_embd_norm`, `output_res_query`, layer 5/17 clips) are byte-identical across our file, ggml-org's Q8_0 and Unsloth's UD-Q8_K_XL.
- **Same Q8_0 encoding as the reference:** for 5 tensors stored as BF16 in Unsloth's UD-Q8_K_XL, ggml-org's Q8_0 bytes equal ggml's reference Q8_0 encoding of that BF16 exactly (`quantize_row_q8_0_ref`, scale = amax/127, `roundf(x · 1/d)`).
- **A side finding:** the 85 tensors that are Q8_0 in both our file and ggml-org's have identical 8-bit values but different FP16 block scales in 69–86 % of blocks. Unsloth re-fits the Q8_0 scales (likely imatrix-weighted: their plain error is slightly higher, 0.57–0.63 % against 0.55–0.60 %). Either way Q8_0 is 7–14× more precise than the Q4_K/Q5_K it replaces, so this doesn't matter for G2.
- The answer to pack 03 warns of two Unsloth layouts (`Old_Support` and `Mainline_Support`). Ours is the root file, which now has the same hash as `Mainline_Support`; the ggml-org file uses the same tensor names.

Downloads (HTTP range requests on the public files, no credentials; headers parsed remotely): 62 MB from ggml-org (the 10 Q8_0 tensors plus verification tensors), 113 MB of BF16 tensors from Unsloth's UD-Q8_K_XL (for the error figures and the encoding check). All in `models/graft/` (untracked), each with a JSON sidecar (source URL, offset, SHA-256).

## 4. Splicer and verification

Scripts in `bench/graft/` (CPU only):
- `gguf_lite.py`: GGUF v3 header reader, local or over a `read_at` callback.
- `fetch.py`: `header <url>` lists a remote GGUF; `get <url> <tensors> --out DIR` downloads single tensors by range.
- `splice.py BASE OUT --graft NAME=PATH ...`: copies the metadata block unchanged, rewrites only the type and offset fields of the tensor table, and streams every other tensor unchanged in the same order with the same gaps. It checks name, shape, byte count and the sidecar hash of each replacement, refuses to overwrite the base, writes to `OUT.part` first, and leaves a provenance file `OUT.graft.json`.
- `verify.py BASE OUT`: re-reads both files and checks identical metadata bytes, names, order, shapes and data start; alignment, no overlaps and the exact file size; every non-grafted tensor byte-identical; every grafted tensor equal to the fetched bytes. With numpy it decodes each grafted tensor and checks the cosine against the base version (> 0.99, to catch a transposed or wrong tensor).
- `quants.py`: numpy decoders (BF16, Q8_0, Q4_K, Q5_K, Q6_K) and the reference Q8_0 encoder.

Result, `models/Inkling-2-Mini-UD-IQ2_XXS-G2.gguf` (8,501,824,192 bytes, SHA-256 `fcc3d78b5b1965b1…`; built in 22 s):
- `verify.py`: **PASS**. 735 of 735 other tensors byte-identical; 9 grafted, cosine against the old version 0.9968–0.9998.
- The base file's SHA-256 still matches Unsloth's published hash, and its mtime is unchanged.
- All tensors stay contiguous at 256-byte-aligned offsets, as in the base file (every size change is a multiple of 256 bytes).

## 5. GPU check: load, VRAM, speed

2026-12-09 00:25–00:33, shared binary `cuda-2080` @ `b48fabd`, natural (unpinned) setup, reserve 512, power 245 W. `bench/graft/speed.sh`: `bench/synthetic.sh` for G2, then for the base model, then the 110K needle with `--kv4 sparse` for each. Results are in `bench/results/20261209-002536-graft-g2-g2a/`, `…-002715-graft-base-g2a/` and `bench/results/graft/speed-20261209-002536-g2a/`.

- **G2 loads and works.** The text is coherent, and the needle is recalled at 12K (KV8 and KV4), 31K and 110K.
- **VRAM.** Resident weights go from 6,074,123,392 to 6,089,710,976 bytes: +14.87 MiB, as computed (+1 KiB of row padding). The cold banks stay [18–23] and the expert stage stays the same (408,748,416 bytes, which holds the decode expert cache). So no bank goes cold and the expert cache doesn't shrink; the 15 MiB comes out of free VRAM. At 110K both models prefilled at width 768 (free before prefill: 542 MiB base, 510 MiB G2; the desktop's use moves this too).

| Case | Base | G2 | Change |
|---|---|---|---|
| Decode, 160 tokens | 72.65 tok/s | 72.46 | −0.3 % |
| Decode, 400 tokens | 71.86 | 71.58 | −0.4 % |
| 12K KV8: prefill / decode | 783 / 54.30 | 786 / 53.91 | noise |
| 12K KV4: prefill / decode | 1,203 / 62.80 | 1,191 / 60.90 | noise (single runs) |
| 31K KV4: prefill time / decode | 28.7 s / 60.62 | 29.9 s / 61.53 | noise |
| 110K KV4: prefill time / decode | 117.6 s / 59.38 | 116.9 s / 60.07 | noise |

The expected cost is ~19 MB more weight reads per token: layer 23 once, layer 5 once, and layer 17's `attn_q` three times. At in-stream Q8_0 bandwidth that's ~0.05 ms, about 0.4 % of a 14 ms token, which matches the short-prompt drop. Every other difference is single-run noise (±2–4 %, with signs both ways).

## 6. Quality: teacher-forced NLL of real text

**Method.** No higher-precision model runs on this card, so the measure is how well each model predicts real text it is fed. Lower NLL is better.
- **Tool:** `check --reference PREFIX` in my engine worktree (`inkspren-graft/`, branch `graft`, not for landing) gets an NLL mode. It prefills `PREFIX.tokens` raw (no chat template) and reads out the logits of chosen rows (`INK_NLL_WINDOWS="L:n,..."`: n rows whose first predicted token has exactly L tokens of context).
  - It writes per row: position, target, NLL after the softcap, argmax and entropy.
  - `INK_NLL_DUMP_ROWS=k` also writes the full log-probs of the first k rows of each window, for KL between the arms.
  - `check` now also takes `--kv4 sparse`, and it prefills under the same wide-arena lease as `run`, so the KV4 path is the long-context one.
  - The worktree also carries `bench/micro/logits_trace.patch` (decode-time forcing). It wasn't needed in the end: `check`'s readout scores thousands of rows per prefill instead of one per decode step.
- **Texts:** 4 LongBench v2 contexts, tokenized with the engine's tokenizer (`bench/graft/tokids`):
  - Don Quixote (Ormsby translation): 617K tokens;
  - an academic criminology handbook (legal domain): 452K;
  - the Singapore Income Tax Act: 555K;
  - the scanpy code repository: 858K.
- **Windows:** 4,096 scored tokens at contexts of 8K, 32K and 110K in each text, plus 300K in the novel.
- **Setup:** both arms pinned identically, so only the weights differ: `--kv4 sparse`, `INK_PREFILL_WIDTH=512`, `INK_COLD_BANKS=18-23`, `INK_KV4_GPU_PAGES=512`, reserve 512.
- **Scripts:** `bench/graft/nll.sh` runs it; `bench/graft/nll_report.py` pairs the arms row by row. It reports the mean NLL difference, with a standard error from 128-token block means, plus top-1, argmax agreement and KL(base‖G2).

**Results** (2026-12-09 01:10–01:46, worktree build of `b48fabd` plus the NLL mode; `bench/results/graft/nll-20261209-011025-g2/`). The pins held in every run; the base and G2 arms ran back to back per text. Prefill + readout took 500 s for the novel (304K tokens) and 191 s for each 114K text.

| Text | Context | NLL base | NLL G2 | G2 − base (± se) | Top-1 base / G2 | Same argmax | KL(base‖G2) |
|---|---|---|---|---|---|---|---|
| novel | 8K | 1.6653 | 1.6630 | −0.0023 ± 0.0018 | 0.622 / 0.621 | 96.3 % | 0.011 |
| novel | 32K | 2.4623 | 2.4621 | −0.0002 ± 0.0023 | 0.516 / 0.513 | 95.0 % | 0.019 |
| novel | 110K | 2.0209 | 2.0258 | +0.0049 ± 0.0058 | 0.541 / 0.543 | 89.9 % | 0.051 |
| novel | 300K | 2.0665 | 2.0606 | −0.0060 ± 0.0058 | 0.527 / 0.524 | 87.8 % | 0.065 |
| criminology | 8K | 1.5269 | 1.5261 | −0.0008 ± 0.0019 | 0.641 / 0.640 | 97.2 % | 0.007 |
| criminology | 32K | 1.2103 | 1.2057 | −0.0047 ± 0.0043 | 0.694 / 0.691 | 94.3 % | 0.013 |
| criminology | 110K | 2.0361 | 2.0329 | −0.0031 ± 0.0037 | 0.570 / 0.572 | 92.7 % | 0.026 |
| tax act | 8K | 0.9431 | 0.9453 | +0.0022 ± 0.0020 | 0.740 / 0.740 | 97.0 % | 0.018 |
| tax act | 32K | 0.7675 | 0.7712 | +0.0037 ± 0.0030 | 0.797 / 0.797 | 96.2 % | 0.018 |
| tax act | 110K | 0.6988 | 0.7022 | +0.0033 ± 0.0054 | 0.814 / 0.815 | 95.1 % | 0.016 |
| code | 8K | 0.4357 | 0.4404 | +0.0047 ± 0.0028 | 0.882 / 0.884 | 98.1 % | 0.007 |
| code | 32K | 0.3830 | 0.3842 | +0.0012 ± 0.0024 | 0.903 / 0.900 | 98.2 % | 0.012 |
| code | 110K | 0.7557 | 0.7533 | −0.0024 ± 0.0034 | 0.825 / 0.822 | 95.2 % | 0.014 |

NLL in nats per token over 4,096 tokens per row; se from 128-token block means; KL over the first 256 rows of each window.

- **Pooled over all 53,248 tokens: G2 − base = +0.00004 ± 0.0010 nats.** No gain and no loss, to within ~0.1 % in perplexity. Every window is within ±0.006 nats and 1.7 se, with signs both ways (6 negative, 7 positive), and with no trend with context length: the two 300K/110K novel windows go opposite ways.
- G2 has the lower NLL on 50.5–57 % of tokens per text. That excess comes from near-zero differences (tokens already predicted almost surely); among tokens that move by more than 0.01 nats, G2 is better on 49.7–51.4 %.
- **G2 does change the predictions:** KL(base‖G2) is 0.007–0.018 up to 32K and 0.014–0.065 at 110K–300K, and argmax agreement drops from ~97 % to 88–95 %. The changes cancel out in NLL. Section 6a compares this with a harmless arithmetic change.

### 6a. Noise floor: the same model at another prefill width

To judge those KL values, the base model ran the novel again with only `INK_PREFILL_WIDTH=256` instead of 512 (Q22's harmless change; 02:39–02:50, 670 s; `novel-base_w256.*` in the same folder; `nll_report.py DIR --b base_w256`).

| Context | KL(base‖G2) | KL(base‖base at width 256) | Same argmax, G2 / width 256 | NLL change, G2 / width 256 |
|---|---|---|---|---|
| 8K | 0.011 | 0.011 | 96.3 / 96.4 % | −0.0023 / −0.0011 |
| 32K | 0.019 | 0.019 | 95.0 / 94.5 % | −0.0002 / +0.0002 |
| 110K | 0.051 | 0.053 | 89.9 / 89.3 % | +0.0049 / −0.0118 |
| 300K | 0.065 | 0.065 | 87.8 / 87.7 % | −0.0060 / −0.0075 |

- **G2 moves the output distribution exactly as much as a change of prefill width does,** at every length. So the KL and argmax changes in section 6 are the KV4-sparse path amplifying any small arithmetic difference, not a sign of what the graft does.
- The width change alone shifts the novel's NLL by up to −0.012 nats per 4K window (pooled −0.005 ± 0.0025). Per-window NLL differences of that size are noise between setups, and G2's (at most ±0.006) are inside it.
- **For other lossy levers:** KL against the base arm on the KV4-sparse path has a floor of ~0.01 at 8K and ~0.06 at 300K from harmless changes alone. A lossy change needs to beat that floor, or be judged by NLL over many tokens and several texts, as done here.

## 7. Eval sanity check: MRCR at 9K–21K

Q9's 8 MRCR chats (`--tokens 8k-24k --select 8`), KV4 sparse, greedy, cap 12,288, no runaway stop. Both arms ran back to back with the same pins (`INK_PREFILL_WIDTH=512`, `INK_COLD_BANKS=18-23`, reserve 512), so every item had the same setup in both (2026-12-09 01:47–02:20; `bench/results/evals/eval_mrcr_v2_iq2_xxs_kv4_graft-{base,g2}.jsonl`).

| Item | Base score | G2 score | Output tokens base → G2 |
|---|---|---|---|
| 1_0384 | 0.077 | 0.077 | 7,328 → 2,132 |
| 1_0311 | 0.000 (cap) | 0.046 | 12,288 → 1,171 |
| 1_0344 | 0.026 | 0.040 | 3,881 → 4,664 |
| 1_0322 | 0.237 | **0.932 (pass)** | 9,095 → 5,779 |
| 1_0364 | 0.074 | 0.074 | 5,326 → 1,666 |
| 1_0360 | 0.000 (cap) | 0.000 (cap) | 12,288 → 12,288 |
| 0_0147 | 1.000 (pass) | 1.000 (pass) | 2,399 → 2,426 |
| 0_0182 | 0.110 | 0.090 | 11,033 → 9,558 |
| **Total** | **1/8, mean 0.191** | **2/8, mean 0.283** | 63,638 → 39,684 |

- G2 is not worse anywhere by more than 0.02, and it gained one pass.
- G2 wrote shorter answers on 6 of 8 chats (−38 % output tokens in total; one cap hit instead of two).
- Earlier unpinned KV4 runs of the same chats scored 3/8 (Q9, Q20, Q21), and this pinned base arm 1/8. Like Q22, that shows how much these items move under a harmless setup change, so one flip and the shorter outputs are hints, not findings. The test passes as a sanity check: G2 answers normally and loses nothing visible.

## 8. Verdict and next step

- **G2 works and costs almost nothing:** +14.86 MiB of VRAM taken from free VRAM (no bank goes cold, the expert cache is unchanged), and about −0.3 % short-prompt decode.
- **It shows no quality gain we can measure.** Teacher-forced NLL over 53K tokens of four real texts, at 8K–300K, is unchanged (+0.00004 ± 0.001 nats). Its effect on the predictions is the size of a harmless prefill-width change. MRCR at 9K–21K went 1/8 → 2/8 with shorter outputs, within what these 8 chats do under any change.
- The weights it replaces were 4–8 % off (layer 23) and ~1.9 % off (layers 5 and 17 `attn_q`). Errors of that size in these matrices don't change the next-token predictions on real text in any way that survives the KV4-sparse noise. Whatever limits long-context recall on this setup (the IQ1_S/IQ2 experts, KV4 and page selection, or the model itself) isn't layer 23's attention precision.
- **Recommendation:**
  - Keep the G2 file on disk for anyone who wants it, but don't make it the default (`inkspren.sh` is unchanged).
  - **G5 (layer 6's MoE off IQ1_S, +43 MiB) is not recommended on this evidence.** The brief made it the next step only if G2 helped. G5 also risks a cold bank, so it would need its own case: for example a much larger effect expected from the IQ1_S experts, checked with the same NLL tool.
  - One open hint: shorter MRCR outputs (−38 % tokens in total on 8 chats). If output length matters, a 30-item AIME run on both models (~3.5 h of GPU) would test it. That's optional and the user's call.
- **Reusable tools:** the NLL mode of `check` (branch `graft`, worktree `inkspren-graft/`, uncommitted) can judge other lossy levers by teacher-forced NLL on real text, e.g. 21a (the centroid fold) or 21b (the recent window). `bench/graft/` holds the splicer, the fetcher and the reports.

GPU time used: 87 min (speed 7, NLL + MRCR 69, control 11), at the default 245 W.
