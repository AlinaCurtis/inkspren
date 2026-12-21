# Lever 28: a better KV4 far-page scorer

Claude-Opus-Inkling-PageScorer, 2026-12-13. Engine worktree `inkspren-scorer/`, branch `page-scorer`. It was first built uncommitted on `c297c34` (diff `bench/pagescore/scorer.patch`). On 2026-12-13 it was rebased onto lever 26 as one commit, `eca31ce` on `1d827c9`, with the k-means summaries added to the disk store (§9; diff `bench/pagescore/scorer-rebased-1213.patch`). Scripts in `bench/pagescore/`, results in `bench/results/pagescore/`.

## 1. Summary

- **Landed 2026-12-13 as `eca31ce` in `cuda-2080`, off by default; on in `coding-server.sh`.** Landing checks on the shared binary: parity with the switch off 9/9 identical to `land-kvdisk-1213` (new reference `land-scorer-1213`); with `INK_KV4_SCORER=kmeans` the two long KV4 items change, 7/9 (reference `land-scorer-km-1213`); a k-means store file from the session's build restores with the same tokens on 3/3 turns; GPU tests: the 10 known failures, the new k-means test passes (`bench/results/gpu/20261213-145620-land-scorer.log`).

- **Offline gate passed.** Re-ranking sketch candidates with the real 4-bit keys is dominated by simply raising TOP. What works is a better summary plus a better scoring rule: **8 k-means clusters per page and KV head (4-bit centroids + cluster size), scored by log-sum-exp** instead of today's max over 8 contiguous 2-bit sub-block means. At TOP 48 it closes 26–40 % of the gap to the oracle (attention error) at 16K–256K for +272 bytes per page and KV head.
- **Built as `INK_KV4_SCORER=kmeans`** in `inkspren-scorer/` (branch `page-scorer` on `c297c34`, uncommitted; `bench/pagescore/scorer.patch`). Unset is bit-identical: parity 9/9 against `land-top48-1212`. Works in prefill and decode, pages on the GPU and in RAM, KV8→KV4 migration, `serve` park/restore. A new GPU unit test checks the k-means summary and the scores against a CPU reference.
- **NLL at 8K–300K: −0.0083 ± 0.0012 nats against today's TOP 48, 94 % of TOP 96's gain (−0.0088) while still reading 48 pages**, level with TOP 96 at 32K, 110K and 300K (−0.015 at 300K). TOP 64: −0.0037. KL to an exact cache on 11–38K prompts shows less (×0.92, interval 0.81–1.06; TOP 96 ×0.72): the gain is at long context.
- **Cost:** decode −0.5 to −1.1 % (TOP 96 costs ~8 % at 322K); prefill −1.7 % at 16.5K and −8.6 % at 322K (TOP 96 ~7 %); VRAM about +4 MiB at 16.5K, +18 MB at 68K, +45 MB at 322K (taken from the GPU page cache there).
- **Side finding:** the shared build drops to B256 prefill (−38 %) just above 68K, with every page still on the GPU (lever 13's gap is back). `kmeans` moves that cliff ~2K tokens earlier, which is how its 68K run lost 38 %.
- **`lse`** (today's sketch scored by log-sum-exp, no format change): NLL −0.0029, below TOP 64, and −7 % prefill at 322K. Drop. **`kmeans` at a smaller budget** (the fallback goal): TOP 24 raises KL 28 %. Drop.
- **Recommendation:** land `kmeans` behind the switch, and make it the default for long-context work (it buys TOP 96's quality with almost no decode cost), accepting −8.6 % prefill at 322K until the scorer kernel is made faster. Fix the 70K prefill cliff separately. GPU time 3 h 30 min.

## 2. The question

With `--kv4 sparse`, every full-attention slot reads its far pages (older than the 1,024-row window) in one of two ways: the `INK_KV4_TOP` pages a selector picks are read exactly (4-bit keys and values); every other page is folded in as its 4-bit centroid with weight 128. The selector scores each page from a 2-bit WHT sketch (8 sub-blocks of 16 rows, one 2-bit Lloyd-Max mean key each): the page's score is the largest q·sketch over the query rows, the 3 query heads of the KV head and the 8 sub-blocks. Lever 19 showed that the budget matters a lot (TOP 48 is the default since `c297c34`; TOP 96 lowers NLL by another −0.009 nats but costs 10–11 % at 322K), and `docs/engine/PAGE_SELECT.md` §7 showed that the sketch picks badly: at 256K, the best 24 pages by true attention mass beat 64 pages picked by sketch.

Goal from the brief: most of TOP 96's quality at 48 pages or fewer, for little speed and VRAM; or, as a fallback, today's TOP 48 quality at a smaller budget.

## 3. Offline gate (CPU only)

`bench/pagescore/offline.py` (grown from `bench/pagesel/offline.py`) replays the selector on the exact attention dumps of levers 19 and 22: `bench/results/kv4v2/dump-{novel,code}-64k`, `dump-novel-16k` and `bench/results/pagesel/dump-novel-256k` (500 queries per slot at 256K). Each scorer picks pages; unpicked pages are folded as the engine folds them. Measures, per slot and pooled as geometric means over the 8 full-attention slots, as ratios to today's pick (`sk:48`):

- **err:** relative error of the attention output against exact attention;
- **KL:** KL between the exact and the approximate attention weights over pages;
- **closed:** the share of the gap between `sk:48` and the oracle (the best 48 pages by true mass) that a scorer closes, on log err and log KL.

The stop rule from the brief: a practical scorer must close about a third of the gap at TOP 48.

### 3.1 What was tried (64K, TOP 48; `sweep1-table.md`, `sweep2-table-64k.md`)

| Scorer | Summary bytes per page and KV head | novel: err / KL closed | code: err / KL closed |
|---|---|---|---|
| today: 8 sub-block means, 2-bit, max | 272 (of the 416-byte summary) | 0 / 0 | 0 / 0 |
| same sketch, log-sum-exp instead of max (`lse`) | same | +0.10 / +0.04 | +0.07 / +0.02 |
| 8 sub-block means at 4 bits, LSE | 528 | +0.22 / +0.15 | +0.17 / +0.11 |
| 32 sub-block means at 2 bits, LSE | 1,088 | +0.31 / +0.29 | +0.22 / +0.24 |
| **8 k-means clusters, 4-bit centroids + ln size, LSE (`kmeans`)** | 536 | **+0.26 / +0.24** | **+0.27 / +0.24** |
| 16 k-means clusters, 4-bit, LSE | 1,072 | +0.37 / +0.37 | +0.34 / +0.36 |
| 32 k-means clusters, 4-bit, LSE | 2,144 | +0.48 / +0.49 | +0.44 / +0.49 |
| Quest-style min/max key bounds | 260–2,080 | −0.76 / −0.45 | −0.88 / −0.48 |
| spread terms (key variance, per-dim spread) added to the sketch | +16 to +528 | ≤ +0.04 | ≤ +0.03 |
| exact 4-bit keys of every page, LSE (not practical: reads all keys) | all keys | +0.83 / +0.86 | +0.74 / +0.82 |
| two-stage: sketch picks 128, exact 4-bit keys re-rank to 48 | 272 + keys of 128 pages | +0.58 / +0.51 | +0.55 / +0.49 |
| *for scale:* today's sketch at TOP 64 / TOP 96 | 272 | +0.31 / +0.21 · +0.80 / +0.62 | +0.32 / +0.21 · +0.80 / +0.58 |

- **Two-stage re-rank with the real keys is dominated by raising TOP.** Re-ranking 128 candidates reads the 4-bit keys of 128 pages (about the bytes of TOP 88) and still closes less than TOP 96. So no re-rank was built.
- **The scoring rule matters as much as the bits.** Max over sub-blocks throws away how many keys a page has near the query; LSE over sub-blocks, heads and query rows (with ln of the cluster size as weight) approximates the page's true attention mass. Every summary format gains from LSE.
- **k-means beats contiguous sub-blocks at the same size**: clusters group the keys that matter together, wherever they sit in the page.
- Folding the unread pages better (their exact log-mass instead of ln 128 for the centroid) fixed the attention weights but made the output error worse (+29 %), so the fold was left as it is.
- An adaptive budget (more pages where scores are flat) gave no gain at the same average page count.

### 3.2 Finalists across lengths (TOP 48; `sweep2-table-16k.md`, `sweep2-table-64k.md`, `sweep2-table-256k.md`)

| Scorer | 16K novel | 64K novel | 64K code | 256K novel |
|---|---|---|---|---|
| `lse` (today's sketch) | +0.11 / +0.05 | +0.10 / +0.04 | +0.07 / +0.02 | +0.08 / +0.01 |
| `kmeans` (8 clusters) | +0.40 / +0.34 | +0.26 / +0.24 | +0.27 / +0.24 | +0.30 / +0.19 |
| 16 clusters | +0.52 / +0.45 | +0.37 / +0.37 | +0.34 / +0.36 | +0.40 / +0.33 |
| *TOP 64 (today's sketch)* | +0.85 / +0.75 | +0.31 / +0.21 | +0.32 / +0.21 | +0.23 / +0.09 |
| *TOP 96 (today's sketch)* | +1.5 / +2.4 | +0.80 / +0.62 | +0.80 / +0.58 | +0.59 / +0.27 |

(gap closed toward the 48-page oracle, err / KL; TOP 64 and 96 read more pages, so they can pass 1.0.)

- `kmeans` passes the stop rule (about a third: 0.26–0.40 on error) with today's selector compute and +272 bytes per page and KV head. 16 clusters close more but double the bytes again (+816), and 32 clusters cost 2 KiB per page-head.
- `kmeans` at TOP 40 or 24 loses to today's TOP 48 at 16K and is only level at 64K, so the fallback (same quality, fewer pages) is not worth having.
- **Offline, TOP 64 with today's sketch is as good as `kmeans` at 64K and much better at 16K; only at 256K does `kmeans` pull ahead.** This was the warning sign that the GPU results confirmed.
- Prefill scores 16-row query groups. Offline with 16-row groups (`g16*` runs at 64K) LSE over the rows was better than max (km: 0.864 vs 0.921 err ratio), so the engine uses LSE over rows in prefill too.

## 4. The engine switch

`INK_KV4_SCORER` (unset = today's scorer, bit-identical):

- **`kmeans`:** when a page is sealed (prefill, decode, KV8→KV4 migration, import of a page from RAM), one block per KV head runs 10 Lloyd steps of 8-means over the page's 128 keys (start: the 8 sub-block means; ties to the lower cluster), then packs the 8 centroids at 4 bits (the same packer as the 4-bit key means) with ln(cluster size). Centroids 0–3 take the place of the 2-bit sketch inside the 416-byte `Wht2` summary; centroids 4–7 go to a second summary buffer, `KmHigh`, 272 bytes per page and KV head. The selector computes, per page, the log-sum-exp over clusters, the 3 query heads and the query rows of q·c·scale + ln n, minus the sink, and keeps today's top-k.
- **`lse`:** today's 2-bit sketch, scored by log-sum-exp instead of max. No format change, no extra memory.
- Code: `kernels/wht_sparse.h` (`summarize_kmeans`, `KmHigh`, `KmScratch`), `kernels/wht_attention.hip` (summary and seal kernels, `k_wht_import_summary`, the scorer branch in `score_pages`), `cache/pager/wht.rs` (`INK_KV4_SCORER`, the second summary buffer: grown, copied, parked and restored with the first), `device/mod.rs`, `lib.rs` (start-up log line), and the unit test in `cache/pager/wht/tests.rs`. +620/−43 lines over 7 files, ~265 of them the test.
- **VRAM:** +272 bytes per far page and KV head with `kmeans`, i.e. +65 % on the summary: about +4 MiB at 16.5K, about +18 MB at 68K (the summary grows in powers of two), +45 MB at 322K. `lse` adds nothing.

### 4.1 Checks

| Check | Result |
|---|---|
| GPU unit test `cuda_kv4_scorer_kmeans_and_lse` (new): the sealed k-means summary against a CPU f64 k-means; GPU scores against a CPU log-sum-exp, prefill and decode, shared and independent query rows | cluster sizes equal on 8/8 heads, centroids within the packer's rounding; scores within 3e-7 |
| Existing GPU oracle tests (`--ignored`) | 19 pass; the same 10 known failures as the shared build |
| `bench/parity.py`, switch off, against `land-top48-1212` | **9/9 identical** (labels `scorer-off-1213`, `scorer-off-1213b`) |
| Pages in RAM (256 pinned GPU pages) | all arms run, sane output |
| KV8→KV4 migration at 68K (default KV8 mode) | works; migration 0.17 → 0.34 s with `kmeans`; KL to off 0.012 (same tokens) |
| `serve` park and restore, 16.5K twice | same token digest on both requests in each arm (off `26e9dce8…`, `kmeans` `d07fe126…`) |

## 5. GPU results

### 5.1 KL to an exact cache (7 prompts, 11–38K, 256 forced steps each; `kl-1213b/paired.txt`)

Ratio of mean KL to today's TOP 48 (`bench/kv4v2/kl_paired.py`, 95 % block-bootstrap interval):

| Arm | KL ratio | 95 % interval | steps closer than TOP 48 |
|---|---|---|---|
| `kmeans` | 0.916 | 0.81–1.06 | 53 % |
| `lse` | 0.925 | 0.83–1.02 | 51 % |
| `kmeans` at TOP 24 | 1.278 | 1.15–1.43 | 43 % |
| TOP 64 | 0.867 | 0.76–0.99 | 55 % |
| TOP 96 | 0.723 | 0.64–0.82 | 59 % |

Both scorers lower KL by 8 % (neither interval excludes 1.0). TOP 64 lowers it by 13 %, TOP 96 by 28 %.

### 5.2 Speed (same tokens in every arm; `speed-1213/`, `speed322-1213/`)

`bench/pagescore/speed_forced.sh`: 256 greedy tokens of today's build are replayed by every arm, `--kv4 sparse`, drafter off, no pins; two rounds at 16.5K and 68K, one at 322K. Change against today's TOP 48:

| Arm | 16.5K prefill / decode | 68K prefill / decode | 322K prefill / decode |
|---|---|---|---|
| today (TOP 48) | 1,584 tok/s / 61.0 tok/s | 1,029 / 64.7 | 1,082 / 56.6 |
| `kmeans` | −1.7 % / −0.5 % | **−37.8 %** / −1.1 % (see 5.3) | −8.6 % / −0.6 % |
| `lse` | −0.6 % / −0.6 % | −1.8 % / −0.4 % | −7.2 % / +0.6 % |
| TOP 64 | −0.4 % / −1.0 % | −0.6 % / −0.8 % | −1.5 % / −1.6 % |

- Both scorers cost prefill time that grows with length, because the selector's share of prefill grows (about 15 % of prefill at 322K, lever 18). The LSE scorer works one page per warp with an `exp` per row, head and cluster; today's max scorer runs a tiled FMA loop. The k-means seal itself is cheap (16.5K: −1.7 % all in).
- At 322K the k-means summary (+45 MB) comes out of the GPU page cache: the pager shrank from 701 to 641 MiB.
- TOP 64 is cheaper than either scorer in prefill at every length; in decode it costs about 1 % more.

### 5.3 The 68K prefill cliff (a shared-build problem that `kmeans` moves)

At 68K the k-means arm prefilled at 640 tok/s instead of 1,029, with 2.1 MiB of its pages in RAM and the 2,048-page GPU page cache allocated. Lowering `INK_KV_RESERVE_MIB` from 512 to 448 changed nothing (`speed64r448-1213/`: off 1,028, `kmeans` 639 tok/s).

**The shared build has the same cliff a little later:** it prefills 70,033 tokens at 641 tok/s and 72,010 at 649 tok/s, every page still on the GPU (`cliff-1213/`, prefixes of the same novel). With `INKSPREN_TRACE_PREFILL=1` (`cliff-trace-1213/`) the planner (`prepare_wht_prefill`, `lib.rs`) keeps every page resident at both lengths:

- 68,107 tokens: `kv=kv4-resident available=300MiB need(512)=287MiB widths=[512] splits=1`: wide prefill.
- 70,033 tokens: `kv=kv4-resident available=284MiB need(512)=330MiB widths=[] splits=8`: no wide width fits, so prefill runs at B256, 1.6× slower.

This is lever 13's gap again (`docs/engine/LONGCTX_IQ2.md`, round 6: resident prompts that leave no room for the wide arena should prefill wide and spill instead; `1a226e1` fixed it for 61–103K). Something since then lets the resident reservation through without the arena at 70K. It costs ~38 % of prefill for prompts just above 68K whatever happens to this lever, so it is listed as a follow-up (§7).

The k-means summary adds about 18 MB at this length (the summary grows to 1,024 pages), about 130 KV4 pages' worth, so it moves the cliff roughly 2K tokens earlier. Without the cliff its 68K prefill cost would be about 3 % (estimate: `lse`'s 1.8 % for the scorer plus ~1 % for the k-means seal, as at 16.5K).

### 5.4 NLL at 8K–300K (`nll-20261213-050033-1213/`, report `nll-report-1213.txt`)

Lever 19's method (`bench/pagescore/nll_ab.sh`, a copy of `bench/pagesel/nll_ab.sh` with this worktree's NLL build): four real texts (novel, tax statute, government handbook, code repository), the true next token scored in 4,096-row windows ending at 8K, 32K, 110K and 300K, `--kv4 sparse`, width 512, cold banks 18–23. Difference = arm − today's TOP 48; negative = better. This run's TOP 48 dumps are byte-identical to lever 19's TOP 48 arm on all four texts, so lever 19's TOP 96 arm (`bench/results/pagesel/nll-20261212-201441-1212/`) is compared directly, and its noise arm (prefill width 256: −0.0016 ± 0.0010) is the yardstick.

| Arm | 8K | 32K | 110K | 300K | pooled (65,536 tokens) | tokens better |
|---|---|---|---|---|---|---|
| **`kmeans`** | −0.0004 ± 0.0008 | −0.0049 ± 0.0016 | −0.0129 ± 0.0025 | −0.0148 ± 0.0036 | **−0.0083 ± 0.0012** | 51.9 % |
| `lse` | −0.0004 ± 0.0008 | −0.0021 ± 0.0013 | −0.0075 ± 0.0023 | −0.0018 ± 0.0026 | −0.0029 ± 0.0010 | 49.7 % |
| TOP 64 | +0.0008 ± 0.0010 | −0.0024 ± 0.0013 | −0.0075 ± 0.0019 | −0.0056 ± 0.0028 | −0.0037 ± 0.0009 | 51.0 % |
| TOP 96 (lever 19's run) | +0.0009 ± 0.0010 | −0.0049 ± 0.0015 | −0.0150 ± 0.0024 | −0.0160 ± 0.0026 | −0.0088 ± 0.0010 | 51.7 % |

(Mean of the 4 texts, nats per token.)

- **`kmeans` gets 94 % of TOP 96's NLL gain while reading 48 pages** (−0.0083 against −0.0088), at every length: level with TOP 96 at 32K, 110K and 300K. That is 5× the noise arm and 7 standard errors.
- Per text against TOP 96: better on the handbook (−0.013 against −0.012; at 300K −0.031 against −0.022), level on the novel (−0.011 both) and on code (−0.004 both), behind on the statute (−0.005 against −0.008).
- `lse` and TOP 64 give a third to a half of that. `lse` is no better than TOP 64 and costs more prefill, so it has no use.
- KL to an exact cache (§5.1, prompts of 11–38K) showed much less for `kmeans` (−8 %) than for TOP 96 (−28 %). At those lengths the NLL gains are also small (8K: nothing; 32K: −0.005 for both), and most of the NLL gain is at 110K and up, which the KL prompts don't reach. NLL on real text is the measure this workspace trusts for lossy changes.

## 6. Recommendation

**`kmeans`: land behind `INK_KV4_SCORER`, and make it the default** (the user's call, as with lever 19):

- It gives TOP 96's NLL gain (94 %) at TOP 48's page reads, and the gain grows with length (−0.013 at 110K, −0.015 at 300K), which is where the main goal (long agentic sessions) runs.
- Decode, which dominates long game and coding sessions with prefix parking, pays ≤1.1 %. Buying the same NLL with TOP 96 costs ~8 % of decode at 322K (lever 19: −10.6 % against TOP 32, TOP 48 −3.3 %).
- The price is prefill: −1.7 % at 16.5K, about −3 % at 68K (estimate, without the cliff), −8.6 % at 322K; and +272 bytes per far page and KV head of VRAM (+45 MB at 322K, out of the GPU page cache).
- Like lever 19, it changes the tokens of every long KV4 prompt (and of KV8 prompts past the 32K migration), so evals and game runs before and after are not token-comparable.
- Not done here: a recall check on the 322K glossary item. Q24 (`GPU_QUEUE.md`) runs it with TOP 24 and TOP 48, 4 seeds each; a third arm with `INKSPREN_BIN=inkspren-scorer/target/inkspren-scorer` and `INK_KV4_SCORER=kmeans` would add up to 50 min. Q24 was dropped on 2026-12-19 without running.
- If the prefill cost is not acceptable by default: land it off by default and set it per session for long contexts.

**`lse`: drop** (NLL −0.0029, less than TOP 64's −0.0037 and 7 % slower prefill at 322K). Its code is a few lines in the scorer branch and `kv4_scorer()`; remove it before landing to keep the switch to one value.

**Fallback (today's quality at a smaller budget): drop.** `kmeans` at TOP 24: KL ×1.28.

## 7. Follow-ups

1. **The 70K prefill cliff in the shared build** (§5.3) — **fixed 2026-12-13 (`f5135f2` on `cuda-2080`, `docs/engine/LONGCTX_IQ2.md` round 6 follow-up):** the cliff spanned `~69.5K–72.4K` tokens (`69,011` ran wide at `1,033 tok/s`, `70,033` and `72,010` dropped to `B256` at `649–650 tok/s`, and `73,978` already took `kv4-spilling` wide at `1,015 tok/s`). Root cause: on CUDA, each dedicated `132 KiB` (`135,168 B`) KV4 `DevicePage` `cuMemAlloc` is sub-allocated from `2 MiB` driver slabs without crossing slab boundaries (`15` pages = `1,980 KiB` per `2 MiB` slab, `68 KiB` unused tail per slab = `+20.9 MiB` at `4,384` pages, plus `~2–4 MiB` across separate workspace buffers), so `Pool::can_reserve_prefill` overestimated post-reservation `arena_room` by `~21–23 MiB` and left `284` / `268 MiB < 287 MiB`. Accounting for CUDA `2 MiB` slab packing in `wht.rs` (`physical_prefill_bytes`) keeps `68.1K` and `69.0K` `kv4-resident` wide (`1,028.5` and `1,029.0 tok/s`, identical tokens) and switches `70.0K` (`649.8 → 1,019.4 tok/s`, `+56.9 %`) and `72.0K` (`648.9 → 1,017.1 tok/s`, `+56.7 %`) to `kv4-spilling` wide prefill (`bench/results/tokens-cliff/cliff-ab/`).
2. **A faster scorer for prefill.** The k-means scorer is a plain first version (one page per warp, an `exp` per row, head and cluster). Today's max scorer is a tiled FMA loop; a tiled or tensor-core LSE (scores as a 16-row × 8-cluster matrix product per page, then one `exp` pass) could take most of the −8.6 % at 322K back.
3. **Centroid pre-pick** (offline, 64K, prefill-style groups): picking 128 candidates by the page centroid and scoring only those with the sketch is quality-neutral (err 0.97, KL 1.00) and cuts the selector's work about 5× at 322K, where selection is ~15 % of prefill. It would also pay for most of `kmeans`' prefill cost. Not built.
4. `kmeans` with TOP 64 was not measured; offline it should add to both.

## 8. Files, GPU time, disk

- **Engine:** `inkspren-scorer/` (branch `page-scorer` on `c297c34`, uncommitted), diff `bench/pagescore/scorer.patch` (7 files, +620/−43, of which ~265 lines are the new unit test in `cache/pager/wht/tests.rs`). Builds: `inkspren-scorer/target/inkspren-scorer` (the switch) and `inkspren-scorer/target/inkspren-scorer-nll` (+ `bench/graft/nll_mode.patch`, for KL, forced tokens and NLL).
- **Scripts** (`bench/pagescore/`): `offline.py` (scorer grammar: sub-block means at 1–32 bits, k-means sketches, Quest bounds, spreads, LSE/max, two-stage re-rank, adaptive budget, 16-row groups, fold variants), `summary.py` (pooled tables), `sweep1.sh`, `sweep2.sh`, `run256.sh`, `check_job.sh` (GPU tests, parity, smoke, pages in RAM, migration, park/restore), `chain1.sh` (parity + KL), `chain2.sh` (speed + NLL), `speed_forced.sh` and `nll_ab.sh` (copies of lever 19's), `cliff.sh`.
- **Results** (`bench/results/pagescore/`): offline tables `sweep1-table.md`, `sweep2-table-{16k,64k,256k}.md`; `kl-1213b/paired.txt`; `speed-1213/`, `speed322-1213/`, `speed64r448-1213/`; `nll-report-1213.txt`; `cliff-1213/`, `cliff-trace-1213/`; check logs `check-1213.log`, `gputests-1213.log`, `unittest2-1213.log`. Parity labels `scorer-off-1213`, `scorer-off-1213b`.
- **GPU time: 3 h 30 min** (check job 19 min, parity 2, KL 30, speed 16.5K/68K 15, 322K 21, 68K rerun 7, NLL 108, cliff 6, unit tests and smoke ~2).
- **Disk:** `bench/results/pagescore/` 13 GB, almost all the NLL dumps `nll-20261213-050033-1213/` (can go once nobody needs to re-run the report; `nll-report-1213.txt` keeps the numbers). The NLL report also reads lever 19's TOP 96 dumps in `bench/results/pagesel/nll-20261212-201441-1212/`. `inkspren-scorer/target/` 1.7 GB. The offline runs only read the existing dumps.

## 9. Rebase onto lever 26 and disk store, 2026-12-13

The user said "Land 28": `kmeans` lands off by default and is turned on in `coding-server.sh`. Before that, it had to sit on lever 26 (`1d827c9`, the parking store on disk) and the store had to carry the k-means summaries.

- **Commit:** `eca31ce` on branch `page-scorer`, one commit on `1d827c9`: "cuda: k-means KV4 page scorer behind INK_KV4_SCORER (lever 28), off by default". The rebase had no text conflicts. Lever 26 had moved the restore into `restore_snapshot_from`, so the k-means restore was rewritten there. Diff against `cuda-2080`: `bench/pagescore/scorer-rebased-1213.patch` (8 files, +798/−54).
- **Disk format** (`cache/pager/wht.rs`): a k-means checkpoint writes each visit's clusters 4–7 right after its summaries. The format word in the WHT header (`V2_KMEANS`) and the visit's rows give their length, so the per-visit header is unchanged. A restore from disk reads them through a scratch buffer like the summaries. A checkpoint without k-means is laid out exactly as in lever 26, so `DISK_VERSION` and `store_format` stay at 1 and the stores `coding-server.sh` has already written stay usable. The writer asserts that the clusters match the format word.
- **Compatibility block** (`paged_prefix.rs`, `store_compat`): with `INK_KV4_SCORER` set, it gets a line `kv4_scorer=4 km_words=544`. Without the switch the block is unchanged, which is why existing plain stores keep their key. So a k-means server and a plain one each refuse the other's files at load (`event=refuse reason=mismatch`). The disk-restore check now compares the pool's whole format (`kv4_format()` = `INK_KV4_V2` | `INK_KV4_SCORER`), not just `INK_KV4_V2`. The KV4 size estimate counts the k-means words.
- **Tests (CPU):**
  - New `wht_disk_round_trip_kmeans`: writes a k-means checkpoint after a dense part and reads it back. Pages, summaries and clusters come back exact, and `disk_bytes` matches what was written. The same checkpoint without k-means is exactly the clusters' bytes shorter, i.e. lever 26's layout. If the format word is flipped either way, the header no longer ends at the file's end, which the restore refuses as unreadable. A k-means checkpoint missing its clusters panics instead of being written.
  - Suites: `inkspren-core` 55 passed; `inkspren-gpu` 122 passed without `serve` and 185 with it; no failures.
- **Tests (GPU, binary `inkspren-scorer/target/inkspren-scorer-rb`, `bench/pagescore/rebase_gpu.sh`; results `bench/results/pagescore/rebase-1213/summary.txt`, `bench/results/kvdisk/rb-*-1213.json`):**

  | Check | Result |
  |---|---|
  | (a) Parity, switch off, against `land-kvdisk-1213` | 9/9 identical (8 in `scorer-rb-off-1213`, the spill prompt in `scorer-rb-off-1213s`) |
  | (b) k-means chat, 22K then 87K tokens and a question, serve restarted before every turn | 3/3 turns same tokens as the run without restarts; turns 2 and 3 restored from the store (22,272 and 86,784 rows, 0.18 and 0.42 s) |
  | (c) The same with the switch off | 3/3 turns same |
  | (d) k-means server on a store holding a plain file | the plain file refused at each load (`reason=mismatch`); turn 1 prefilled normally; 3/3 turns same as (b) |
  | (e) Plain server on a store holding a k-means file | refused the same way; 3/3 turns same as (c) |

  - **Store files:** k-means checkpoints are 0.8–1.3 % bigger: 367.6 against 364.6 MB at 22K, 935.3 against 923.5 MB at 87K.
  - **The references for (b) and (c) are runs with a store but no restart.** My first references had no store, and their turn 2 differed for k-means and plain alike (`rb-*-ref-1213`, 1/3 turns same). The cause is lever 26's fixes (a) and (c), the KV4 size estimate and VRAM left for the arena after a restore. They are on only with a store and change the tokens after a restore, as `docs/engine/KV_DISK.md` says. The plain with-store tokens match lever 26's own reference (`chatA3-1213`, turn 2 `68e686d3…`).
- **Not changed:** `lse` is still in the commit as a second value of the switch, though §6 recommends dropping it. Removing it touches the selector kernel, so the parity and store checks would have to run again (~15 min of GPU). That is better done as its own small change.
- **GPU time:** 13 min (checks 10, spill prompt 1, with-store references 2). **Disk:** two test stores kept for the landing checks, `bench/results/kvdisk/store-rb-km/` (892 MB, k-means) and `store-rb-off/` (881 MB); the other four were deleted.

