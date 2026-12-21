# Lever 21b: a precise recent window under `--kv4 sparse`

**Summary (2026-12-09).** `INK_KV4_RECENT=1` keeps the newest 1,280 rows of each full-attention slot exact (FP16) under `--kv4 sparse`; older rows stay 4-bit WHT pages with the same page selection.
- **Off is unchanged:** parity 9/9 identical to `land-swadef-1208`.
- **On works:** short prompts, 16.5K, 31K, 48K spilled, 110K, 322K, and serve's park/restore (exact).
- **Quality:** KL to an exact FP16 cache 17 % lower on 6 LongBench prompts of 11–38K (95 % interval 0.65–0.99 of off); lower on 7 of 9 prompts in all. Small in absolute terms.
- **Cost:** +40 MiB VRAM, prefill −6 to −8 %, decode −2 to −3 %, at every length.
- **Recommendation: don't make it the default yet** (section 4).

Agent: Claude-Opus-Inkling-RecentKV8. Engine worktree `inkspren-recent/`, branch `kv4-recent` on `cuda-2080` @ `b48fabd`. Switch: `INK_KV4_RECENT=1` (default off).

## 1. Route (2026-12-09)

**Chosen: (a), give explicit `--kv4 sparse` a recent ring from row 0.**

What the code shows (corrects the brief in two places):
- **The KV8 → KV4 migration already runs on CUDA.** `configure_sparse_migration` (`lib.rs`) turns `auto_sparse` on for the default mode (no `--kv4`, no `--kv8`) on CUDA too; only the cartridge entry point `Native::open_with_mode` is ROCm-only. The AIME KV8 eval log (2026-12-04) has three "Full KV migrated … KV8 recent from 28800" lines, in decode. So route (b) is not a switch for `--kv4 sparse`: it is the default KV8 mode, which keeps everything dense KV8 (SWA too) until VRAM runs out.
- **The ring is FP16, not KV8.** Under `--kv4` the cache encoding is FP16 for every slot (the sliding-window rings use it, and lever 24's flash kernel needs it). A KV8 ring for the full slots alone would need a second encoding in the cache geometry. FP16 is the more precise choice; it costs 1,280 rows × 4 KiB × 8 slots = **40 MiB** of VRAM instead of the brief's ~16 MiB.

Why (a) is simpler and safer:
- The hybrid attention path (exact partials over the ring, sparse fold over far pages, merge) is generic scheduler code (`wht_attention`), already used by the migration mode, and the snapshot code already handles `has_recent`.
- Only three things are new: allocate the ring and turn the pool's recent mode on in `start_pager`; handle the first ~1,150 rows, where no far page exists yet (the migration never reaches that case: it starts at row 1,280 or later); count the ring in serve's snapshot estimate.
- Pages, selection (24 far pages per head and query group) and the centroid fold stay the same. The switch changes only the precision of the newest ~1,024–1,151 rows of the 8 full-attention slots: FP16 instead of 4-bit WHT.
- Route (b) would change the SWA precision (KV8), turn off the flash SWA kernel, and switch to sparse only when VRAM runs out (at 16–48K the KV would stay dense KV8): a different mode, not a precise tail.

## 2. What the switch does (branch `kv4-recent`, uncommitted)

`INK_KV4_RECENT=1` with `--kv4 sparse` (ignored with `--kv4 full`, which has no page selection; the migration mode is untouched):
- **Ring.** `start_pager` resizes the full-attention planes to `RECENT_ROWS` = 1,280 rows (EXT + 2 pages) per slot and turns on the pool's recent mode (`enable_recent`). Row `r` lives at ring row `r % 1280`, in FP16.
- **Attention** (the existing hybrid path in `wht_attention`): the rows newer than `far_pages(pos) × 128` (the newest 1,024–1,151 rows, plus the chunk itself) are read exactly from the ring; older rows are WHT pages, selected and folded as before (24 pages per head and query group, centroids for the rest); the two partials are merged once. A ring page becomes a WHT page (`import_until`) just before the ring overwrites it.
- **First ~1,150 rows:** no far page exists yet, so the hybrid merge kernel has nothing to merge with. New: that case runs plain dense paged attention over the ring (`PagedAttnFinish`). The migration mode never reaches it (it starts at row 1,280 or later). So prompts and chats shorter than ~1,150 tokens are now exact FP16 in KV4 mode.
- **Serve snapshots:** the existing `has_recent` path captures the ring with the dense state and restores it. New: serve's pre-prefill size estimate counts the ring (≤ 40 MiB).
- **Log line:** `cache: INK_KV4_RECENT=1: newest 1280 full-attention rows stay FP16 (8 slots, 40.0 MiB)`.
- With the switch unset nothing changes: every new line is behind the switch or behind a ring with no far page, which only the switch creates.

Not changed, and why: prefill planning. With the ring on, pages are made during prefill, so the planner can't reserve them ahead the way the off path does, and the wide arena can't borrow the cold-cache reserve. A "resident" plan for the ring path was tried and dropped: its reserve (pages + their cold-cache share, ~345 MiB at 16.5K) came out larger than the spilling plan's (293 MiB).

## 3. Checks (2026-12-09)

**Builds:** `inkspren-recent/target/inkspren-kv4recent` (the switch alone; `b48fabd` + the diff in §2) and `…/inkspren-kv4recent-kl` (the same + `bench/micro/logits_trace.patch`). CPU tests: `inkspren-core` 55/55, `inkspren-gpu` 116/116 (23 ignored).

**Parity gate, switch unset** (`bench/micro/recent_parity.sh`, labels `recent-off-1209a`): **9/9 identical** to `land-swadef-1208`, same setups and timings.

**Switch on, parity prompts** (`recent-on-1209a`, unpinned, as a user would run it): all 5 KV4 prompts ran without errors. Tokens differ, as they should.
- 3 short AIME prompts (~100–200 tokens + 512 out): every row stays in the ring, so these are exact FP16 now; speed the same (69.6–68.0 vs 70.2–68.7 tok/s).
- 16.5K: **prefill 15.4 → 18.9 s**: the planner chose width 640 instead of 896 (the ring path can't take the resident plan, §2), and the window's own work (below). Decode 58.1 → 57.4 tok/s.
- 48K spilled (`INK_KV_RESERVE_MIB=0`): prefill 77.3 → 81.3 s (+5 %), decode 65.0 → 63.3 tok/s; more pages stayed on the GPU (65 → 446) and less KV went over PCIe (775 → 341 MiB).

### Teacher-forced KL against an exact reference

`bench/micro/recent_ab.sh`: for each prompt, an exact arm (`--kv-exact`: dense FP16 KV, raw-paged to RAM where it doesn't fit) decodes 256 tokens greedily and writes them; KV4 sparse with the switch off and on replay the same tokens. Off and on share one pinned setup (width 512, cold banks 18–23, 512 GPU pages), so they differ only by the switch. KL(exact ‖ arm) per step, in nats (`bench/micro/kl_compare.py`); results in `bench/results/recent/kl-1209a/`.

| Prompt | Arm | Mean KL | Median | p90 | Max | Top-1 = exact |
|---|---|---|---|---|---|---|
| 16.5K LongBench (`lbv2_66f78ecf`) | off | 0.0189 | 4.0e-5 | 0.043 | 0.57 | 250/256 |
| | **on** | **0.0137** | 2.8e-5 | 0.032 | 0.37 | 250/256 |
| 31K needle (`needle_31k.txt`) | off | 0.0145 | 2.2e-3 | 0.039 | 0.24 | 245/256 |
| | on | 0.0164 | 1.6e-3 | 0.033 | 0.86 | 247/256 |
| 48K LongBench (`lbv2_66f599ef`) | off | 0.0270 | 6.1e-6 | 0.062 | 1.09 | 241/256 |
| | **on** | **0.0252** | 5.2e-6 | 0.057 | 0.60 | 244/256 |

- The window moves KV4 sparse toward the exact cache on the median and p90 of all three prompts, and on top-1 for two of them (+3, +2 steps). The mean improves on two of three: −28 % at 16.5K, −7 % at 48K; on the 31K needle a single step (0.86) outweighs it.
- The mean is carried by a few steps (mean ≫ median), so 256 steps on one prompt are noisy; hence the paired batch below.
- The gain shrinks with length, as expected: the window is fixed at ~1.1K rows while the error from the far pages grows.

### Cost, same pinned setup

| Prompt | Prefill off → on | Decode off → on | Peak VRAM off → on |
|---|---|---|---|
| 16.5K | 862.8 → 804.3 tok/s (−6.8 %) | 56.85 → 56.13 (−1.3 %) | 7,430 → 7,468 MiB |
| 31K needle | 881.9 → 812.0 (−7.9 %) | 60.18 → 58.72 (−2.4 %) | 7,436 → 7,474 MiB |
| 48K | 839.3 → 776.3 (−7.5 %) | 57.82 → 56.27 (−2.7 %) | 7,442 → 7,482 MiB |

- VRAM: +38–40 MiB, the ring. The engine reports 200 vs 162 MiB of dense K/V.
- Prefill −7–8 %: each 128-row chunk of each full slot now runs exact attention over the ~1.1–1.3K ring rows with the scalar paged-attention kernels (`PagedAttnHistory`/`Current`, no tensor cores), plus the ring → page conversion and the merge. The off path folds those rows as KV4 pages with the fold kernel it runs anyway.
- Decode −1.3 to −2.7 %: the same exact pass over ~1.1K FP16 rows per full slot per token, plus the merge.

### Long prompts, switch off against on (no exact reference fits)

Same tool and pinned setup; the off arm decodes greedily, the on arm replays its tokens (`bench/results/recent/kl-1209b/`).

| Prompt | Prefill off → on | Decode off → on | Peak VRAM | KL(off ‖ on) mean / median / max | Top-1 same |
|---|---|---|---|---|---|
| 110K needle | 811.5 → 753.1 tok/s (134.7 → 145.2 s, −7.2 %) | 59.68 → 57.89 (−3.0 %) | 7,482 → 7,500 MiB | 0.014 / 0.0043 / 0.16 | 245/256 |
| 322K glossary prompt (`lbv2_66fcffd9`) | 677.9 → 637.4 tok/s (475.6 → 505.8 s, −6.0 %) | 55.48 → 53.79 (−3.0 %) | 7,544 → 7,584 MiB | 0.091 / 0.0068 / 2.51 | 234/256 |

- Both run without errors; at 110K the passkey (`HELIOTROPE-42`) shows up in the thinking.
- At 16–110K the switch moves the next-token distribution about as much as KV4 itself does at those lengths (KL(off ‖ on) 0.011–0.014 at 16.5K, 31K, 48K and 110K). At 322K it moves it ~6× more (0.091; top-1 changes on 22 of 256 steps). Without an exact reference at 322K this shows sensitivity, not direction.

### Eval sanity check: the 322K glossary item, switch on

`bench/evals.py run longbench_v2 --tasks lbv2_66fcffd9… --seed 11 --max-tokens 8192`, Q16's pinned setup, `INK_KV4_RECENT=1` (`eval_longbench_v2_iq2_xxs_kv4_s11_recent-on-1209b`): **no answer**. The thinking found the right glossary entries (`kademor`, `emun`) and then copied the glossary verbatim until the 8,192-token cap. That is this item's known failure mode (it passed 2 of 4 runs on `6893508`; on the current build, Neon's switches-on run at seed 11 also hit the 8,192 cap). Prefill 507 s, decode ~51.7 tok/s, no errors. One sample: no evidence either way.

### Serve park and restore

First try (`recent-park-{off,on}-1209b`): the 48K prompt twice per server with a 3 GiB parking budget. Serve parked the whole prompt after the first request (`cache-put`) but never restored it, in either arm: a lookup needs a strict extension, and an identical repeat isn't one (the 322K test in `docs/engine/PREFILL_SNAPSHOTS.md` only hit because its budget put the save point mid-prompt). Both arms repeated their own digest (full prefill twice).

Second try (`recent-park-{off,on}-1209c`): 1 GiB budget, width 256, so the save point fell mid-prompt (27,392 rows). Both repeats restored it from RAM (409 MB off, 441 MB on: the ring's 40 MiB minus the 8 pages per slot it replaces) and prefilled the rest in 37–39 s instead of 86–89 s. Neither arm repeated its digest, the control included: after the restore more KV4 pages sat on the GPU (552 vs 512 with the 512-page pin), and the GPU/RAM page split changes the arithmetic. So this setup can't judge exactness.

**Exact check** (`bench/micro/recent_park2.sh`, `recent-park2-{off,on}-1209d`): the 16.5K prompt, every page on the GPU (no page pin), width 256, 256 MiB budget. The save point fell at 2,816 rows, past the ring's wrap point, so the snapshot holds far pages, summaries and a wrapped ring. **Both arms: the repeat restored 2,816 rows from RAM, prefilled the remaining ~13.9K rows, and gave the first request's digest** (off `67e763500df5c9b1` twice; on `c5c3b642640d11f1` twice; restored 196 MB off, 228 MB on). The `has_recent` snapshot path works with the switch.


### Paired batch: 6 more LongBench prompts, 11–38K tokens

Same three arms, prompts picked one per domain from `longbench_v2_data.json` (`bench/micro/recent_more.sh`, `bench/results/recent/kl-1209c/`), scored step by step (`bench/micro/kl_paired.py`; 95 % interval from a block bootstrap over steps, blocks of 16).

| Prompt (tokens, domain) | KL off | KL on | on/off | 95 % interval | Steps where on is closer | Top-1 = exact, off → on |
|---|---|---|---|---|---|---|
| `66f37eb9` (11.1K, multi-doc QA) | 0.0212 | 0.0198 | 0.93 | 0.75–1.18 | 145/256 | 244 → 248 |
| `66f55d66` (17.7K, single-doc QA) | 0.0244 | 0.0203 | 0.83 | 0.66–1.08 | 130/256 | 243 → 248 |
| `66ed2c87` (18.0K, structured data) | 0.0122 | 0.0115 | 0.94 | 0.84–1.09 | 149/256 | 251 → 251 |
| `66ec3a46` (25.9K, in-context learning) | 0.0064 | 0.0066 | 1.03 | 0.71–1.60 | 141/256 | 254 → 255 |
| `6708a096` (35.3K, code repository) | 0.0309 | 0.0253 | 0.82 | 0.66–1.17 | 153/256 | 235 → 238 |
| `671b08c8` (37.8K, dialogue history) | 0.0507 | 0.0371 | 0.73 | 0.35–1.12 | 167/256 | 244 → 240 |
| **pooled** | **0.0243** | **0.0201** | **0.83** | **0.65–0.99** | 885/1,536 | 1,471 → 1,480 |

- **The window brings KV4 sparse closer to the exact cache: KL −17 % pooled**, with an interval that just excludes no change. It's lower on 5 of 6 prompts here and 7 of all 9; closer on 58 % of the steps; top-1 agreement +9 of 1,536.
- Small in absolute terms: KV4 sparse at these lengths is already close to exact (top-1 agrees on ~96 % of steps), and the window fixes only the error of the newest ~1.1K rows.
- Cost on these prompts (pinned): prefill −7.5 to −7.9 %, decode −2.2 to −2.9 %, +38–40 MiB peak VRAM.

## 4. Recommendation

**Keep it off by default for now.**
- The gain is real but small: KL to the exact cache −17 % at 11–48K, top-1 agreement +0.6 %. KV4 sparse is already close to exact at those lengths, and the window only fixes the newest ~1.1K rows.
- The cost lands on every prompt: prefill −7.5 % (prefill speed is the user's priority since 2026-12-05; +30 s at 322K), decode −2.5 %, +40 MiB of VRAM on a card where 322K's width-640 arena already lacks ~20 MiB (lever 14).
- At 322K, the main goal, the switch moves the next-token distribution a lot (KL 0.091 to off), but no exact reference fits there, so the direction is unknown; one eval sample can't tell.
- Short chats (under ~1,150 tokens) become exact FP16 in KV4 mode. That alone is a cheap win, but it doesn't need the whole ring.

What would change that:
1. **A tensor-core ring pass** in prefill: the ring is read by the scalar paged-attention kernels (`PagedAttnHistory`/`Current`); a variant of the tensor paged kernels that writes partials for the merge should remove most of the −7.5 %. The decode cost (~0.4 ms per token: an exact pass over ~1.1K rows plus ~6 launches per full slot) would stay.
2. **A KV8 ring** would halve the VRAM (20 MiB). It needs a second encoding in the cache geometry (full slots KV8, sliding window FP16).
3. **A quality test at 322K that can see a gain**, such as teacher-forced NLL on long documents, or many glossary-item seeds.

If the user wants it for the game (12–31K, where the gain is largest), it can be turned on per server with `INK_KV4_RECENT=1` once landed; each request's prefill gets ~7.5 % slower and its decode ~2.5 % slower.

## 5. Files

- Engine: worktree `inkspren-recent/`, branch `kv4-recent` on `b48fabd`, uncommitted; the diff is also in `bench/results/recent/kv4-recent.diff`. Binaries: `target/inkspren-kv4recent` (switch only, used for parity and serve checks) and `target/inkspren-kv4recent-kl` (+ `logits_trace.patch`, used for the KL runs; the patch is not in the worktree's source).
- Scripts: `bench/micro/recent_parity.sh`, `recent_ab.sh` (teacher-forced arms and cost), `recent_long.sh`, `recent_more.sh`, `recent_park.sh`, `recent_park2.sh`, `kl_compare.py`, `kl_paired.py`. The KL scripts need numpy: run them with `tests/ai-plays-pokemon/.venv/bin/python3`.
- Results: `bench/results/recent/` (`kl-1209a`, `kl-1209b`, `kl-1209c`; prompt files), `bench/results/parity/recent-{off,on}-1209a.*`, `bench/results/park/recent-park*-1209{b,c,d}.*`, `bench/results/evals/eval_longbench_v2_iq2_xxs_kv4_s11_recent-on-1209b.*`.
- GPU time: ~1 h 20 min in five runs (parity 6 min, KL 10 min, long prompts 37 min, paired batch 19 min, park 5 min).
