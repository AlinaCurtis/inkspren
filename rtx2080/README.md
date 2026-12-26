# inkspren on an 8 GB RTX 2080: the guide

How to build and run this fork, the settings that matter on a small card, the tools we used to measure
and check every change, and what we learned about CUDA on Turing along the way. The overview of what we
changed and what each change gained is [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md); the per-lever lab
notes are in [`docs/notes/`](docs/notes/README.md).

![Prefill and decode speed against context length](img/inkling-2080-speed.png)

## What you need

- **GPU:** an NVIDIA card of compute capability 7.5 or newer. We tested only one: an RTX 2080 with 8 GB
  (Turing, `sm_75`). The build also compiles for `sm_80`, `86`, `89` and `120`, untested.
- **RAM:** ~15 GiB was enough for 322K-token prompts: the experts of layers 18–23 take 1.9 GiB of pinned
  RAM, the 4-bit KV pages ~8.3 KB per token once VRAM is full, and the server's saved turns 2–4 GiB.
  Close other programs for very long prompts.
- **PCIe:** 3.0 x16 here (12.6 GB/s measured). A slower link slows decode with cold experts and long contexts.
- **Software:** Linux, a CUDA 12 toolkit with `nvcc` (we used 12.9), and a stable Rust toolchain.
- **Disk:** 8.5 GB for the model.

## Build

```sh
cargo build --release --no-default-features --features cuda,iq3,q4,serve -p inkspren
```

- Never build with the default features: they target ROCm and Metal.
- `nvcc` comes from `$NVCC` or the `PATH`. The kernels are compiled for every architecture `nvcc`
  supports from the list above; set `INK_CUDA_ARCHS=sm_75` (or your card's) to build only one.
- Tests: `cargo test --release -p inkspren-core --lib` and
  `cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib`. On CUDA,
  two `cli::tests` fail because they expect a `multistream` subcommand that only ROCm and Metal builds have.

## Run

```sh
rtx2080/inkspren.sh chat
rtx2080/inkspren.sh run --prompt "What is a tide pool?"
rtx2080/inkspren.sh serve --port 8899      # Anthropic-style Messages API at /v1/messages
rtx2080/agent-server.sh                    # the server setup our coding agents use
```

The first run downloads the model, Unsloth's `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8.5 GB), and checks it
against a pinned SHA-256; `INK_ASSET_CACHE` sets where it goes. To use a file you already have, set
`INKSPREN__MODEL=/path/to/model.gguf`. Upstream's [README](../README.md) documents the commands, the
server API and the flags (also [`docs/cli.md`](../docs/cli.md)); every setting can also be given as an
`INKSPREN__<FIELD>` environment variable.

## Settings that matter on this card

`rtx2080/inkspren.sh` sets the first four; flags you pass override them.

| Setting | Our value | Why |
|---|---|---|
| `--kv4 sparse` | on (`RTX2080_KV=default` for the engine's own) | The 8 full-attention slots keep 4-bit KV pages that move to RAM once VRAM is full; the engine's default 8-bit KV prefills 2–4× slower past ~40K tokens on 8 GB. |
| `INK_KV_RESERVE_MIB` | `512` | Keeps 512 MiB of VRAM for KV pages instead of one more resident expert bank. |
| `--drafter` | `off` | The speculative drafters slow the 2-bit model down on this card. |
| `INKSPREN__PARKING_RAM_MIB` | `2048` (serve) | RAM for KV snapshots of earlier turns, so a follow-up request only prefills what is new. |
| `--effort` | `low` for agents | Thinking is most of an agent's time; low gave 1.51× the verified completions per hour of medium at the same pass rate. |
| `INK_KV4_SCORER` | `kmeans` for agents | A better far-page scorer: 94 % of the quality gain of reading 96 pages while reading 48 (`INK_KV4_TOP`, default 48). |
| `--runaway-stop v4`, `--answer-forcing`, `--tool-recovery` | on for agents | End thinking loops with an answer, and hand broken or cut-off tool calls back to the agent instead of ending its run. |
| `--reply-checkpoint` | on for agents | Keeps the state after a reply, so the next turn doesn't read that reply again: 3–4.5 % less wall time in our coding sessions. Works for clients that stream and send the thinking back, as Pi does. Replies can differ slightly. |
| `INK_EXPERT_ANNEX_MIB` | default `1024`, `0` = off | The most VRAM the larger expert cache may use while one request is writing. Same text with and without. |
| `INK_LONG_ANNEX` | default `262144`, `0` = off | Up to how many tokens that larger cache also works once KV pages are in RAM. In a chat it needs the disk store (`--parking-store`, on in `agent-server.sh`). |

More knobs, with what each one changed: the "New knobs" section of
[`docs/notes/LONGCTX_IQ2.md`](docs/notes/LONGCTX_IQ2.md) and the appendix of
[`docs/notes/INKSPREN_STATE_REPORT.md`](docs/notes/INKSPREN_STATE_REPORT.md).

## Tools: measure and check a change

| Tool | What | Time |
|---|---|---|
| `rtx2080/bench/synthetic.sh [label]` | Decode on a short prompt, and a 12K and a 31K needle prompt (8-bit against 4-bit sparse KV, with a recall check) | ~6 min |
| `rtx2080/bench/parity.py run --label X`, `compare A B` | Greedy token digests: a speed-only change must give the same tokens as the build before it | ~5 min |
| `rtx2080/bench/speed_sweep.py --text book.txt` | Prefill and decode against context length through the server, one fresh server per point, to a CSV | ~1 h to 322K |

Each takes `INKSPREN_BIN` (or `--bin`) to test another build, and writes to `rtx2080/bench/results/`.

Our numbers to compare with (RTX 2080 at its default 245 W, engine as on this branch):
- `synthetic.sh`: decode 78.2 tok/s at 160 tokens (8-bit KV); 12K prompt with 8-bit KV 841 tok/s prefill
  and 57.3 decode, with 4-bit sparse KV 1,726 and 77.3; 31K with 4-bit sparse KV 1,534 and 74.6.
- `speed_sweep.py` on one LongBench v2 book: 4-bit sparse prefill peaks at 1,667 tok/s (6.4K tokens)
  and is 1,121 at 322K; decode runs 87.6 tok/s on a short prompt, 76.8 at 12K and 61.6 at 322K.

## How we kept changes honest

- **Speed-only changes** (kernels, cache policies, copy paths, scheduling) must give bit-identical
  tokens: run `parity.py` before and after, under the same conditions. The engine picks its resident
  expert banks and prefill width from the free VRAM it finds, and either choice changes the arithmetic;
  `parity.py compare` reports both, so only compare runs with the same setup.
- **Lossy changes** (KV formats, page selection, routing) are judged on how well the model predicts real
  long texts at 8K–300K tokens (teacher-forced NLL, the `check` command) against a noise arm that changes
  only something harmless, such as the prefill width, and on multi-seed evals. A handful of long-context
  chats misled us more than once.

## CUDA on Turing: lessons that cost us time

- **`__constant__` memory:** Turing serialises constant-memory reads when the lanes of a warp read
  different addresses. Codebook and lookup-table reads belong in shared memory or registers. Fixing this
  was worth 1.5× in decode, and later 1.3× in prefill.
- **Local-memory stack frames:** structs of kernel arguments indexed with a runtime index get copied into
  local memory. Index scalar copies instead.
- **Pinned buffers:** with cudarc's event tracking off, its pinned host buffers don't fence their async
  copies. Reusing one, or reading it on the host, needs an explicit fence (`HostBuffer` and
  `mark_host_read` in `driver/cuda.rs`). Missing fences corrupted spilled KV pages.
- **Launch count isn't the bottleneck:** a CUDA graph of the decode prefix was no faster than eager launches.
- **Things that were slower:** a cooperative `__shfl` IQ2 unpack, a 4-row Q8 matvec, n-gram drafting
  (0 accepted drafts, half the speed) and 3-bit IQ3_XXS weights (12 of 24 expert banks in RAM, 29 tok/s).
- **Profiling:** pass `--cache-control none` to `ncu`; its default flushes caches between kernels and
  inflates the kernels that depend on L2. `INK_PROFILE_FROM=<pos>[,<steps>]` brackets forward steps for
  `ncu --profile-from-start off`.

## Limits

- Tested on one card and one machine. Other cards will pick other expert and width plans from their
  free VRAM; please report what you see.
- Branched from upstream on 2026-12-02 (`0c3db63`); upstream has moved on since, with ROCm and Metal work
  this branch doesn't have.
- Exact recall past ~300K tokens is weak (8-needle MRCR near zero at 300K–545K), and the 4-bit sparse KV
  is lossy by design: see the notes on page selection and the page scorer.
