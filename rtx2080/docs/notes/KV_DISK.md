# KV state to disk (lever 26)

Claude-Opus-Inkling-KVDisk, 2026-12-12 to 2026-12-13. Engine worktree `inkspren-kvdisk/` (branch `kv-disk` on `cuda-2080` @ `c297c34`, committed as `1d827c9`).

**Goal:** a KV4 session's saved state goes to disk and can be restored after a server restart, giving the same tokens as if the server had never stopped.

**Result (2026-12-13): it works. Landed 2026-12-13 as `1d827c9` in `cuda-2080`, with save on stop (section 9); the store is on in `coding-server.sh` only.** Landing checks on the shared binary: parity 9/9 identical to `land-top48-1212` (new reference `land-kvdisk-1213`), SIGTERM save and restore with the same tokens as `savestop-ref22`, GPU tests with the 10 known failures (`bench/results/gpu/20261213-134212-land-kvdisk.log`).
- After a restart, a 286K-token KV4 conversation restores from disk in 2.8 s (first token 3.3 s), instead of a 264 s prefill. The greedy tokens match a run that never restarted, on all 4 turns.
- With the new options unset, `bench/parity.py` is 9/9 identical to `land-top48-1212`.
- Bad files are refused before anything reaches the GPU.
- The three problems from 2026-12-08 are fixed: (a) and (c) only while the store is on, (b) by logging plus an opt-in RAM guard.
- Disk use is about 8.7 MB per 1K tokens plus 172 MB fixed. GPU time was about 57 min.

## 1. What exists (read 2026-12-12)

- `serve` parks a prefix checkpoint per request at the furthest `cache_control` marker (or turn end) that fits the RAM budget (`serve/prefix.rs`, `plan_capture_after`). A later request whose prompt strictly extends a parked prompt restores it and prefills only the rest.
- Storage is `serve/parking.rs` (`Parking`): a RAM tier, plus an optional disk tier (`--parking-disk DIR`) of anonymous `O_TMPFILE` files that vanish when serve exits. Entries demote to disk after `--parking-disk-after` idle seconds or under RAM pressure; without a disk tier, RAM pressure deletes them.
- A sparse-KV4 checkpoint (`paged_prefix.rs` `Checkpoint` with a `WhtSnapshot`) is the dense part (sliding-window KV, conv states, token tape) plus a full copy of every KV4 page and the page summaries. `Checkpoint::write_parked` refuses it ("WHT sparse KV4 checkpoints park in RAM only"), so KV4 has no disk tier, and `restore_checkpoint` restores WHT only from RAM.

## 2. Step-1 problems from 2026-12-08, diagnosed

- **(a) Save point sized with the dense estimate.** Before the prefill starts there is no KV4 pool yet, so `Engine::checkpoint_size` falls back to the dense size (~32 KiB per row). A KV4 checkpoint is ~8.6 KiB per row (8 full slots × 1,056 B, plus 26 B of summaries) plus the fixed sliding-window part. After a restore the pool exists, but `snapshot_bytes()` gives the size at the *restored* position, not at the planned one. Fix: a KV4 estimate (the one `chat` already uses, `estimated_snapshot_bytes`) for any position the pool hasn't reached yet.
- **(b) "Nothing published" with an 11 GiB budget.** The log of `park-1208b` shows `event=cache-put` for both 322K requests, so the full-length capture *was* published. The repeat could not use it: the capture sat at the prompt's last turn end, i.e. the whole prompt, and serve only restores a *strict* prefix of a new prompt (`strict_match`: "we never restore a whole prompt"). An identical repeat never matches; a continuation (prompt + reply + new message) does. The RAM low of 2.6 GB during the repeat is the published 2.7 GB snapshot plus the repeat's own live KV (2.7 GB pinned) plus its own new capture (2.7 GB), plus the pinned experts. Nothing leaked; the budget simply allowed more snapshots than RAM holds. Fixes: log every capture, publish, skip and eviction; an opt-in RAM guard that skips a capture when it would leave less than N MiB available.
- **(c) No room for the prefill arena after a restore.** A restore puts as many restored KV4 pages into VRAM as fit (`restore_snapshot`, `payload_room(free)`), so nothing is left for the wide-prefill arena of the new rows. Run A (2026-12-13, binary before the fix): after a RAM restore of 86,784 rows, the 286K turn planned `available=0MiB widths=[]` and took the narrow path: 356.6 s for 199K new rows.
  - Fix (`Engine::restore_arena_bytes`): a restore leaves room for that arena. If 4,096 or more new rows follow and no width is pinned, all restored pages stay in host RAM (the prefill spills them anyway). For a shorter tail, it keeps the arena for the tail's width free.
  - After the fix: `available=496MiB widths=[768]`, 204.6 s. A first try (keep one width-1024 arena free) gave w512 and 249 s.

## 3. Design

All new behaviour is off unless configured. With the new options unset, output is bit-identical (checked with `bench/parity.py`).

### 3.1 Disk format for KV4 checkpoints

`Checkpoint::write_parked` writes a WHT checkpoint as: the dense part (as today), then a small WHT header (format version, mode, KV4 v2 flags, recent/selection flags, per visit: slot, rows, page count, summary length), then each visit's pages and summaries. `restore_checkpoint` restores it from a `PageBacking`, streaming one page at a time into the device or the pinned cold backing, so a restore never holds a second copy in RAM. This gives KV4 the existing `--parking-disk` tier (overflow goes to anonymous temp files instead of being deleted) and is the payload format of the store below.

### 3.2 Persistent store (opt-in)

`--parking-store DIR` (`INKSPREN__PARKING_STORE`), `--parking-store-mib N` (default 16384), `--parking-store-after S` (default 0).

- **Files:** one file per checkpoint, `DIR/<hash>.ikvs`: a 4 KiB-aligned header, then the payload of 3.1.
- **Header:** magic, format version, payload length, CRC-32 of the payload, CRC-32 of the header, the compatibility block, and the entry's metadata (prompt tokens, image digests, TTL, anchor flag, scope, checkpoint shape).
- **Key:** the file name hashes the compatibility block and the prompt tokens. A stored entry is used only if its compatibility block equals the running server's, byte for byte:
  - model file: SHA-256 over the file length, the GGUF tensor table (name, type, shape, offset), the first and last 4 MiB of the file, and four 4 KiB slices of every tensor;
  - store format version, and the derived layout constants (KV4 page bytes, page rows, summary words);
  - KV mode: cache encoding (FP16/KV8), `--kv4` (none/full/sparse), auto-sparse migration, WHT mode, `INK_KV4_V2` flags;
  - the dense prefix layout (slot shapes) and the conv-state length;
  - guidance (`LoopCD`) and the implant cache key (patches change the state).
  - Not in the key: `INK_KV4_TOP` (selection only; a restored pool uses the running server's value), prefill width, kernel switches (`INK_FOLD_TC`, `INK_SWA_FLASH`, …: same layout, different arithmetic), the binary's commit.
- **Writes:** when serve has no live request, each published checkpoint older than `--parking-store-after` seconds is written once: to `NAME.tmp`, then renamed. Checkpoints cut at a tool call, and ones shorter than their token list, are not written.
  - No fsync: a file cut short by a crash or power loss fails its length or CRC check and is refused.
  - After a write, older files of the same conversation that the new one strictly extends are deleted, unless they are anchors. The conversation is the request's prefix scope (conversation, session, OpenCode or Claude Code headers); requests without one are pruned only by the budget.
  - A write is synchronous: a request that arrives during one waits for it.
- **Budget:** least recently used files (by mtime, touched on every restore) are deleted until a new file fits.
- **Reads:** at each request, if the store holds a compatible strict prefix of the prompt that is longer than anything in parking (RAM or the temp disk tier), it is opened and put into parking as a disk entry. The restore streams it page by page through a small scratch buffer, so no second RAM copy is made.
  - Before the restore writes anything to the GPU, the whole payload's CRC is checked. A bad file is refused with a log line and deleted, and the request prefills normally.
- **Startup:** the folder is scanned on the first request; `*.tmp` leftovers are deleted; files with a bad header or another compatibility block are skipped with a log line (not deleted: another model or mode may use them).

### 3.3 Fixes, and what turns them on

- (a) the KV4 size estimate for capture planning: on with the store. It moves capture points, and a capture splits the prefill, so it changes later turns' tokens (not their quality). That is why it is not on for everyone; see section 6.
- (c) keeping room for the arena after a restore: on with the store.
- (b) logging is always on (stderr only): `[parking] event=plan|capture|capture_skipped|publish|skip_publish|superseded|demote|drop|import|restore` and `[store] event=load|write|refuse|evict|write_failed`, each with its reason and bytes. The RAM guard is `--parking-min-free-mib N` (default 0 = off): it skips a capture that would leave less than N MiB of `MemAvailable`.

### 3.4 Options

| Flag | Env | Default |
|---|---|---|
| `--parking-store DIR` | `INKSPREN__PARKING_STORE` | unset = no store |
| `--parking-store-mib N` | `INKSPREN__PARKING_STORE_MIB` | 16384 |
| `--parking-store-after S` | `INKSPREN__PARKING_STORE_AFTER` | 0 |
| `--parking-min-free-mib N` | `INKSPREN__PARKING_MIN_FREE_MIB` | 0 (off) |

The existing `--parking-disk` tier now takes KV4 checkpoints too (no new flag).


## 4. Tests

Client: `bench/kvdisk/kvdisk.py`, which runs without the game. Greedy decoding (effort none), 96 output tokens per turn, `--kv4 sparse` with `INK_KV4_TOP=48` (serve defaults), and 4 GiB of parking RAM unless noted. It sends `cache_control` on the system block and on the last user block, plus an `x-conversation-id` header. If `MemAvailable` falls below 1.5 GiB, it stops serve. Results and serve logs are in `bench/results/kvdisk/<label>.json` and `.serve.err`.

- `chat`: one conversation over a long document, given in cumulative parts, then a short question. The targets were 30K/100K/300K; the real prompt sizes are 22,289, 86,807 and 286,074 tokens. `--restart` stops serve before every turn after the first, once the log shows the store write.
- `interleave`: two conversations, x and y, over different parts of the document, sent alternately. Parking RAM is 700 MiB, too little for both.
- `bad`: flips one payload byte of a stored file, then adds a copy cut short and a copy with another compatibility block (`kv4_v2=3`, header CRC redone).

Runs, all on the final binary (`7ffe9a24`, 2026-12-13 00:59) unless noted:

| Run | What |
|---|---|
| A3 | `chat` 22K → 87K → 286K → question, store on, no restart |
| B3 | the same, restarting serve before turns 2–4 |
| E1, E2 | one fresh 87K or 286K prefill, restart, a follow-up question (binary `cf3d4bea`, store code as final) |
| C3, C4 | chat x alone, and x and y interleaved; store on, parking RAM 700 MiB |
| G, G2 | C4 without the store, with the temp disk tier; G2 moves entries to disk after 1 s idle |
| D2 | bad files |
| F | RAM guard set to 100 GiB, so every capture is skipped |
| parity | `kvdisk-off-1213b` against `land-top48-1212`, new options unset |

Also: CPU tests (`inkspren-gpu` lib: 181 passed; `inkspren-core`: 55 passed; two new store unit tests, for the round trip, restart, pruning and corruption, and for LRU eviction) and the ignored GPU oracle tests (19 passed, 10 failed: the same 10 known failures as at landing).

## 5. Results

### 5.1 Same tokens

- **Restart:** A3 and B3 give the same digests on all 4 turns (`1a13f75a`, `68e686d3`, `4598a77d`, `f30856a1`). Restarting serve and restoring from the store doesn't change the output.
- **Temp disk tier against RAM:** G2 (restores from `O_TMPFILE` disk) matches G (restores from RAM) on all 6 turns.
- **Interleaving:** chat x gives the same tokens alone (C3) and interleaved (C4) on turns 1–2. Turn 3 differs because C4 made one extra capture, at 31,488, inside that turn's prefill. A capture splits the prefill, and the split changes the digest (as prefill width does). This is not a store error.
- **Options unset:** `bench/parity.py` is 9/9 identical to `land-top48-1212`, on binary `cf3d4bea` and again on the final `7ffe9a24`.

### 5.2 Speed

| Prompt | Fresh prefill | Restore from RAM | Restore from store after restart | First token after restart |
|---|---|---|---|---|
| 22K | 15.1 s | 0.12 s | 0.18 s | — |
| 87K | 69.2 s (E1) | 0.35 s | 0.43 s (E1), 0.48 s (B3) | 1.5 s |
| 286K | 264.0 s (E2) | 1.12 s | 2.75 s (B3), 4.45 s (E2) | 3.3 s (B3), 5.0 s (E2) |

- Serve itself starts in 3–7 s, and the store scan takes 16–24 ms.
- Every restore was measured seconds after the write, with the file still in the page cache. A cold read after a reboot adds the NVMe read of the file (2.6 GB at 286K); that wasn't measured.
- **Writes**, done while serve is idle: 22K 0.2–0.5 s, 87K about 0.5 s (once 1.3 s), 286K 1.1–2.2 s.
- **The turn after a restore**, with 199K new rows after 86,784 restored: 356.6 s before fix (c) (narrow path), 249 s with the first try (w512), 204.6 s final (w768). A fresh 286K prefill takes 264 s (w896).

### 5.3 Disk

| Tokens | File size |
|---|---|
| 22,272 | 364,575,936 B (348 MiB) |
| 86,784 | 923,507,904 B (881 MiB) |
| 285,952 | 2,649,097,408 B (2.47 GiB) |

That is **8.66 MB per 1K tokens** (8 full-attention slots × 1,056 B per row, plus page summaries) **plus about 172 MB fixed** (the sliding-window KV of the 40 windowed slots and the conv states). A Pokémon prompt (~13K tokens) makes a ~285 MB file; a 300K coding session makes 2.6 GB. A conversation with a scope header keeps one file plus its anchors, because older tips are deleted.

### 5.4 RAM

- At 286K, the lowest `MemAvailable` was 5.9 GB in A3 (one server holding the 22K and 87K entries plus the new 2.65 GB capture) and 6.8 GB in B3 (after a restart). That leaves at least 3 GiB spare. PageScorer's jobs may have run at the same time.
- A capture is still a RAM copy first (2.65 GB at 286K), written to disk later. A store restore makes no second RAM copy.
- RAM guard (F): `capture_skipped reason=ram … min_free=…`, and nothing was captured.

### 5.5 Bad files (D2)

- **One flipped payload byte:** `[store] event=refuse reason=payload_crc`. The file is deleted, the turn prefills normally (4.2 s), and the prefix is written again; the next turn restores it in 0.10 s.
- **Cut short:** refused at load: `refuse reason=bad_header … file length differs from its header (cut short?)`.
- **Other compatibility block:** refused at load (`reason=mismatch`) and kept, since another model or mode may use it.

Nothing from a bad file reached the GPU.

### 5.6 Budget, eviction, overflow

- **C4:** 700 MiB of parking RAM can't hold both chats. RAM drops (`drop reason=ram_full_no_disk_tier`) were followed by store imports, and every later turn restored from the store in 0.17–0.18 s.
- **G:** without the store, the same later turns restored an older, shorter entry and prefilled 12–16 s.
- **Store budget:** no GPU run filled the 16 GiB budget. LRU eviction is covered by the unit test only.

### 5.7 Temp disk tier for KV4 (G, G2)

- **G2:** with `--parking-disk-after 1`, entries moved to the `O_TMPFILE` tier and restored from it in 65–120 ms for 14K–37K rows, with the same tokens as RAM restores.
- **G** (default 900 s idle) moved nothing to disk. The second capture of each chat was planned with the old dense estimate (problem a), didn't fit the budget left after the claim's own source entry, and was skipped (`capture_skipped reason=budget`).
- The KV4 estimate is on only with the store; see section 6.

## 6. Limits and open points

1. **(a) is fixed only with the store on.** Making the KV4 estimate the default for KV4 moves capture points: later turns' tokens change, their quality doesn't. That needs a new parity baseline. Without it, KV4 captures after a restore are often skipped (G). Recommended.
2. **Flush at exit:** implemented on 2026-12-13 (see section 9). When `--parking-store` is set, the first `SIGINT` or `SIGTERM` flushes pending checkpoints to disk before exiting; a second signal exits at once.
3. **Write volume.** With `--parking-store-after 0`, every published checkpoint is written. The game publishes one ~285 MB checkpoint per step (~9 s), up to ~100 GB/h of SSD writes. Idle gaps in the game are 8–24 s, so a 60 s delay writes only when the game stops.
4. **Identical prompts don't restore.** Only a strict prefix is restored, as with RAM parking.
5. **Double read.** The CRC check reads the whole file before the restore, and the restore reads it again (from the page cache).
6. **Model fingerprint.** It hashes the tensor table, the first and last 4 MiB and four 4 KiB slices of every tensor (about 10 MB), not all 8 GB (that would cost startup time). Until 2026-12-24 it skipped the slices, so a file edited in place, such as a merged LoRA, passed for the original and got its KV. Checkpoints stored before that are refused, not deleted.
7. **`INK_KV4_TOP` isn't in the key.** A restore uses the running server's value: a different value changes later tokens, but the restore stays valid.

## 7. Launcher changes (made 2026-12-13, with the landing as `1d827c9`)

`pokemon-server.sh` stays as it is (store off; the user's decision: game snapshots are small and turns are short, so RAM parking is enough). Only its stale comment about KV4 and disk was fixed.

`coding-server.sh` turns the store on by default, with `CODING_STORE=0` to turn it off:

```bash
if [ "${CODING_STORE:-1}" != "0" ]; then
  export INKSPREN__PARKING_STORE="${INKSPREN__PARKING_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/inkspren/store/coding}"
  export INKSPREN__PARKING_STORE_MIB="${INKSPREN__PARKING_STORE_MIB:-16384}"
  export INKSPREN__PARKING_STORE_AFTER="${INKSPREN__PARKING_STORE_AFTER:-300}"
  export INKSPREN__PARKING_MIN_FREE_MIB="${INKSPREN__PARKING_MIN_FREE_MIB:-3072}"
fi
```

## 8. Changed files (engine worktree)

- `serve/store.rs` (new): the file format, index, load/refuse, write/prune/LRU, and unit tests.
- `serve/prefix.rs`: store import and persist, restore logging and CRC check, the RAM guard, the KV4 size estimate (`planned_size`).
- `serve/parking.rs`: event logging, disk import, `persist_pending`, live-claim count.
- `serve/mod.rs`: one line (`mod store;`).
- `cache/paged_prefix.rs`: KV4 checkpoints to disk (`write_parked`), the disk restore, `store_compat`, `kv4_checkpoint_estimate`, and the arena room on restore.
- `cache/pager/wht.rs`: the WHT disk format, a streamed restore from disk, and `restore_keep_free`.
- `cache/backing.rs`: offset files and a running CRC.
- `lib.rs`: `restore_arena_bytes`.
- `inkspren-core` `runtime.rs` and `src/cli/{mod,startup}.rs`: the four options.
- `docs/cli.md`: the new flags.
- `Cargo.toml`/`Cargo.lock`: `crc32fast`, which was already in the lock file.

## 9. Save on stop (2026-12-13)

Antigravity-Gemini-4-Neon-Inkling-SaveOnStop, 2026-12-13. Built in `inkspren-kvdisk/` (binary `inkspren-kvdisk/target/inkspren-savestop`, SHA-256 `670bd45c5cd185ce`, updated to `060cac79a0fd921d` with `O_TMPFILE` staging).

### 9.1 What was built

- **Signal handling (`serve/signal.rs`):** installed only when `--parking-store` is set. Without a store, signals keep their default behavior. With a store, a POSIX `sigaction` handler on `SIGINT` and `SIGTERM` writes 1 byte to a self-pipe on the first signal; a dedicated watcher thread triggers `inkspren_serve::Stop`. A second `SIGINT` or `SIGTERM` exits immediately via `_exit(130)`.
- **Stopping new requests (`crates/inkspren-serve/src/lib.rs`):** once `Stop::trigger()` runs, `/v1/models` and `/v1/messages` answer HTTP `503 Service Unavailable`, and queued/waiting jobs that have not started inference are finished with `Failure::Capacity("server shutting down")`.
- **In-flight requests (`serve/concurrent.rs`, `serve/mod.rs`):** both concurrent (`active_requests > 1`, the default) and serial (`active_requests == 1`) loops check `stop.requested()` inside the prefill cancellation check, inside `capture_checkpoint`, and at every token emitted by `decode` / `generate`. An active decode stops at the next token boundary without waiting for completion.
  - **Which checkpoints are kept vs discarded:** a request's checkpoint is kept only if `capture_checkpoint` already finished and populated `claim.candidate` (`Claim::has_candidate()`) before cancellation. In that case, `complete_claim` publishes the candidate to parking so the flush writes it (verified on the 87K live-decode stop test). If the signal arrives during prefill before capture or mid-capture (`capture_checkpoint` returns `Ok(None)`), `claim.has_candidate()` is false and nothing is published or written.
- **Flush (`serve/store.rs`, `serve/parking.rs`, `serve/prefix.rs`):** before exiting with code `0`, `prefix::flush` counts unpublished RAM checkpoints (using the same `store_record` eligibility filter as idle `persist`), prints one plain stderr line (`saving N conversation(s) (<size>) to the store; press Ctrl+C again to quit without saving`, or `stopping; no pending conversations to save to the store`), logs `[store] event=flush_start pending=N bytes=B`, writes every pending entry via `store.write_entry` (ignoring `--parking-store-after`, with pruning and LRU budget), and logs `[store] event=flush_done written=N bytes=B elapsed_ms=T`.
- **Anonymous staging (`serve/store.rs`):** store writes open an anonymous `O_TMPFILE` inode in `self.dir` and link it into place via `linkat("/proc/self/fd/<fd>", ...)` once the payload, CRC, and header are complete (handling `EEXIST` by linking to `.tmp` and renaming, and falling back to `.tmp` + rename if the filesystem rejects `O_TMPFILE`). A double `SIGINT` or crash mid-write therefore leaves zero `.tmp` or partial files on disk; the startup `*.tmp` sweep stays in place for the fallback path.

### 9.2 Tests (2026-12-13)

- **CPU unit tests (all passed):**
  - `inkspren-core --lib`: 55 passed, 1 ignored.
  - `inkspren-serve --lib`: 50 passed (includes new `stop_trigger_returns_503_and_wakes_idle_worker`).
  - `inkspren-gpu --lib` (`cuda,iq3,q4`): 121 passed, 29 ignored.
  - `inkspren-gpu --lib` (`cuda,iq3,q4,serve`): 184 passed, 33 ignored (includes `store::tests::write_entry_distinguishes_written_present_and_skipped`, `store::tests::failed_write_leaves_no_tmp_and_replaces_stale_unindexed_file`, and `parking::tests::flush_pending_ignores_delay_and_marks_persisted`).
- **GPU tests (`bench/kvdisk/kvdisk.py`, `--parking-store-after 300`, ~8 min GPU time, log `bench/results/gpu/20261213-032735-savestop-tests.log`):**
  1. **Save on Ctrl+C (`savestop-sigint` vs `savestop-ref87`, 22K → 87K → question):** 0 store writes before `SIGINT`; `SIGINT` flushed 2 entries (1,288,083,840 B) in `850.8 ms` (`stop_elapsed_s=1.768`, exit code `0`). After restart, turn 3 restored `86,784` rows from `store` in `1.02 s`. Greedy digests matched the no-restart reference on all 3 turns (`1a13f75ad0d4c4d1`, `68e686d3c252a2fb`, `a9184e144510638c`).
  2. **SIGTERM (`savestop-sigterm` vs `savestop-ref22`, 22K → question):** 0 writes before `SIGTERM`; `SIGTERM` flushed 1 entry (364,575,936 B) in `203.7 ms` (`stop_elapsed_s=1.017`, exit code `0`). After restart, turn 2 restored `22,272` rows from `store` in `0.14 s`. Greedy digests matched the no-restart reference on both turns (`1a13f75ad0d4c4d1`, `1bac12c6a5c6f77b`).
  3. **Stop during live generation (`savestop-inflight`, 87K `--max-tokens 256`):** `SIGINT` sent after 3 SSE deltas; `/v1/models` returned `503`; decode stopped at 5 tokens (`gen_tokens=5`); the completed 86,528-row capture was published and flushed (921,286,848 B in `460.5 ms`, `stop_elapsed_s=1.328`, exit code `0`). After restart, turn 2 restored `86,528` rows from `store` in `0.41 s` and generated 256 tokens normally.
  4. **Double Ctrl+C (`savestop-double` before `O_TMPFILE`, and `savestop-double-otmp` after, 87K):**
     - Before `O_TMPFILE`: second `SIGINT` during `.tmp` write exited with code `130` (`0.615 s`), leaving `af0510e47c64a05dec1b32335a3afb10.ikvs.tmp`; restart logged `[store] event=remove reason=unfinished ...`, removed it, and served normally.
     - With `O_TMPFILE` (`060cac79a0fd921d`, log `bench/results/gpu/20261213-040800-savestop-otmp.log`, ~3 min GPU time): second `SIGINT` 30 ms after `flush_start` exited with code `130` (`0.665 s`, no `flush_done`), leaving **0 files** (`files_after_exit={}`) in the store directory; restart loaded 0 entries cleanly and ran normally. Also re-checked 22K `SIGTERM` (`savestop-sigterm-otmp`): wrote `364,575,936 B` in `173.5 ms` via `O_TMPFILE` + `linkat`, restored `22,272` rows in `0.17 s`, matching `savestop-ref22` (`1bac12c6a5c6f77b`).
  5. **No store (`savestop-nostore`):** `SIGINT` exited immediately in `0.565 s` with code `-2`, no flush logged.
- **Parity (`savestop-off-1213` vs `land-top48-1212`, ~3 min GPU time, log `bench/results/gpu/20261213-033543-savestop-parity.log`):** `9/9 identical` with store options unset.
- **Not tested:** the single-active serial loop (`--active-requests 1`) was not exercised separately on GPU (only via `inkspren-serve` unit tests); all GPU runs used the default concurrent scheduler (`active_requests=3`).
