# Saved prefills for decode-side tests (lever 26): scope

Claude-Opus-Inkling-Orchestrator, 2026-12-08. Scoped from the engine source at `8b8bd67`. No code was changed and no GPU was used.

**Goal:** rerun the decode of a long prompt (the 322K glossary item) without paying its ~10-minute prefill each time. This would make several seeds (lever 15) and decode-side switches (levers 19, 21b, 25) cheap to test. Gemini pack 06 suggested `.ikv` cartridges for this.

## What exists

### 1. Parked prefix checkpoints in `serve` (works on CUDA today)

- **What it copies:** `cache/paged_prefix.rs` captures the KV state at a prompt boundary, and `serve/parking.rs` stores it. With sparse KV4 the checkpoint holds a `WhtSnapshot` (`cache/pager/wht.rs:1222`). That is a **full copy** of every page (cold pages read back from the pinned arena) plus the page summaries. A restore writes the same bytes back, so the restored state should be exact.
- **RAM only for sparse KV4.** `Checkpoint::write_parked` refuses WHT checkpoints ("WHT sparse KV4 checkpoints park in RAM only"). The `--parking-disk*` flags cover dense checkpoints only.
- **Inside one server process only.** A restart loses it.
- **Budget:** `INKSPREN__PARKING_RAM_MIB`. `bench/evals.py` sets 512 and `inkspren.sh` sets 2,048. A 322K snapshot is about 2.7 GB, so it needs ≥ ~3,584. If the snapshot doesn't fit, nothing is captured.
- **RAM at 322K:** live KV in pinned RAM (~2.7 GB), plus the snapshot (~2.7 GB), plus the pinned experts (1.87 GiB), comes to about 7.3 GB. That fits with the game closed (~12 GiB available).

### 2. `.ikv` cartridges (ROCm only today)

- **Gate:** `cartridge = ["rocm"]` in `crates/inkspren-gpu/Cargo.toml` and the workspace `Cargo.toml`. The CLI (`src/cli/cartridge.rs`: `pack`, `pack-dir`, `read`, `verify`) and the serve store (`serve/cartridge_store.rs`, which finds 32-token anchors of stored files inside a request and splices their KV) sit behind it. The engine side (`cartridge.rs`) has 5 ROCm-only spots.
- **Why it's the wrong tool for an exact saved prefill:**
  - **Mode:** a splice only works in the KV8 → KV4 migration mode, which has a recent ring (`splice_cartridge_range` returns `None` otherwise). With our explicit `--kv4 sparse` it falls back to a normal prefill. On CUDA, `Native::open_with_mode` doesn't even turn on `auto_sparse`, because that line is under `cfg(rocm)`.
  - **Context:** `pack` compiles a file's text behind a fixed 8-token sink. The stored rows never saw the chat template that comes before the document in a real request, so the spliced state differs from a live prefill.
  - **Precision:** mounting decodes the stored KV to KV8/FP16 and re-encodes KV4 pages, so the result is not bit-exact.
- **What it is for:** reusing the same document across different requests. We don't need that now.

## Plan, cheapest first

1. **Check that parking works at 322K.** No engine change, one GPU run of ~25 min.
   - Start `serve` with Q16's pinned setup (`INK_PREFILL_WIDTH=512 INK_COLD_BANKS=18-23 INK_KV4_GPU_PAGES=512`), `--kv4 sparse` and `INKSPREN__PARKING_RAM_MIB=3584`.
   - Send the glossary item twice, greedy, with 256 output tokens.
   - **Pass if:**
     - the second request restores from the park (the prefix event says `ram`) and prefills in seconds, not ~10 minutes;
     - both requests give the same tokens;
     - RAM stays clear (watch `free`).
   - **Needs:** a small client, e.g. `bench/micro/park_reuse.py` built on `bench/evals.py`'s `Server` and task loading, as `bench/parity.py` does. `bench/evals.py` itself doesn't change. It starts one server per seed (`--seeds`), so it can't reuse a park.
2. **If 1 passes: cheap repeats of one item.**
   - Without an explicit `--seed`, `serve` mixes the request id into the sampling seed. So N requests to one server are N independent samples, and only the first pays for the prefill. They can't be reproduced by seed number, though.
   - This covers lever 15 (pass rate of the glossary item over many samples) and per-request settings such as the token cap.
3. **Only if switch A/Bs need it: keep snapshots across restarts.**
   - Engine switches are read once at startup, so each arm needs its own server, and the RAM park is lost in between. Two ways around that:
     - **(a)** give WHT checkpoints a disk tier (`write_parked` plus restore from `PageBacking`), kept in a fixed folder keyed by the prompt's tokens. It's exact and works with explicit `--kv4 sparse`. S–M code in `cache/paged_prefix.rs` and `serve/parking.rs`.
     - **(b)** make the switch under test changeable per request, so one server runs both arms from one park. This is simpler for some switches.
4. **Cartridges on CUDA:** not needed for this. Keep them for document reuse later.

## Step 1 results (2026-12-08, `bench/micro/park_reuse.py`, shared binary `8b8bd67`)

Two GPU runs, each sending the 322K glossary item twice to one server, greedy, 256 output tokens. Results are in `bench/results/park/`.

| Run | Setup | Request 1 | Request 2 |
|---|---|---|---|
| `park-1208` | parking 3,584 MiB, width pinned to 512 | full prefill, 617 s | **restored 109,312 rows (1.12 GB) from the park**, then failed: `pinned setup not held: INK_PREFILL_WIDTH: the width-512 arena at row 109312 needs 330 MiB, 313 MiB is free` |
| `park-1208b` | parking 11,264 MiB, width not pinned | full prefill, 614.5 s | **nothing restored**: full prefill, 614.7 s; **same token digest** (`2b6b4caf7bfa4e7e`) |

**What this shows:**
- **The mechanism works on CUDA with sparse KV4.** In the first run, the repeat found the parked checkpoint and restored it.
- **The save point is chosen too early.**
  - `serve/prefix.rs` picks the capture point before the prefill starts, with `plan_capture_after(…, |pos| checkpoint_size(pos))`.
  - At that moment the cache is not sparse yet, so `checkpoint_size` (`cache/paged_prefix.rs:83`) uses the dense estimate of ~32 KiB per row.
  - With 3,584 MiB that allows only ~109K rows, although the real KV4 snapshot is ~10 KiB per row: 1.12 GB for 109K.
- **With a budget big enough for the dense estimate, nothing was published.**
  - The third request saw `revision=0`, so no checkpoint was waiting for it.
  - During request 2, MemAvailable fell to **2.6 GB** (6.2 GB during request 1). That points to snapshots that were captured but never published, and that piled up. This is **not confirmed**: serve logs neither the capture nor the drop.
  - With large parking budgets this is an OOM risk at 322K.
- **After a restore the wide arena may not fit.** The GPU state after request 1 left 313 MiB where width 512 needs 330 MiB. A pinned width then fails the request; an unpinned width falls back to a narrower one.
- **Side result:** two identical greedy requests in one server gave the same tokens, even after the first one's decode had filled the GPU page cache.

**Verdict:** step 1 does not give cheap 322K repeats without engine work. It would need:
1. a capture-size estimate that knows the run will be sparse KV4;
2. finding out why the full-length capture wasn't published, and what held the RAM;
3. a fix for the arena after a restore.

All three are in upstream's parking code, which is intricate. That's S–M work plus GPU checks at 322K, for a gain limited to repeats of single long items.

**Paused** by the user on 2026-12-08 ("Pause it"). To pick it up again, start with points 1–3 above. `bench/micro/park_reuse.py` is ready to rerun the check.
