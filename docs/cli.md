# The inkspren command line

`inkspren` parses its entire command line from a single typed schema (`startup::Cli` in [src/cli/startup.rs](../src/cli/startup.rs)), derived with Figue. That schema defines the help flag, the active `Command` subcommand, two repeatable per-invocation list flags (`--patch` and `--tool-prefix-file`), and a shared `Settings` root (which also holds their configured base lists `patches` and `tool_prefix_files`). Nothing gets rewritten or massaged before parsing: the same schema drives argument parsing, `--help` output, and this reference.

## Commands

| Command | Supported backends | What it does |
|---|---|---|
| `run` | all | Streams a single prompt (`cli_runtime::run`). |
| `chat` | all | Runs an interactive multi-turn chat. Supports `--local-slots` and `--reuse-prefix-tokens` on Linux GPU backends. |
| `serve` | Linux x86_64 (`serve` feature), macOS (`metal`) | Starts the loopback Messages HTTP API on Linux, or the loopback Multi-Stream WebUI on Metal (requires `--adapter`). |
| `bench` | all | Runs a greedy prefill and decode throughput benchmark. |
| `check` | all | Compares logits against a `llama.cpp` reference dump (`--reference PREFIX`). |
| `policy` | all | Evaluates typed policy JSONL through the CPU reference interpreter (`--reference`) or native Linux GPU inference (`-m MODEL`). |
| `multistream` | Linux x86_64 (`rocm`), macOS (`metal`) | Runs a tick script (`--tick-script`) or WebUI (`--webui`) on Linux, or the prompt-driven transcript runner on Metal. |
| `fork-exact` | Linux x86_64 (`serve` + `rocm-iq3`) | Runs two greedy local continuations from a shared prefix (`--model MODEL`, `--plan FILE`; defaults to `KV8`, pass `--kv-exact` for FP16). |
| `cartridge <action>` | all (each action names its backend in `cartridge --help`) | `inspect`, `pack`, `read`, `verify` (ROCm cartridge), `check`, `task-bench`, `harness`, and `tui` (Metal). |
| `debug <action>` | macOS (`metal`) | 18 typed Metal diagnostics (`state`, `bw`, `kbench`, through `vcost`). `routes` and `kvdump` require `--reference`. |
| `batch`, `bench-batch`, `check-batch`, `prof-batch`, `kbatch`, `bench-offload`, `bench-moe-opt`, `bench-256k`, `needle-10m`, `kv-probe`, `kv-share-probe`, `persona-serve`, `persona-check` | macOS (`metal`) | Typed Metal release modes. All require an explicit `--model` and validate arguments before loading anything. |
| `help` | all | Prints the root help text and exits with code `0`. |

Running `<command> --help` shows help scoped to that subcommand and lists the shared settings it uses, while `inkspren --help` lists every setting. Metal-only subcommands don't appear in Linux help and are rejected as unknown commands on Linux.

## Configuration layers

Every shared setting can be provided as a CLI flag, an `INKSPREN__<FIELD>` environment variable in `SCREAMING_SNAKE_CASE`, or a key in a JSONC config file. Higher layers override lower layers as a whole:

1. **Command-line flags.**
2. **Environment variables**, such as `INKSPREN__TEMP=0.7` or `INKSPREN__PARKING_RAM_MIB=1024`. If a text value contains a comma, escape it as `\,`.
3. **Config file**, either `--cfg FILE` or `$XDG_CONFIG_HOME/inkspren/config.jsonc` when present. Passing a missing path to `--cfg` is an error; the default XDG file is optional.
4. **Built-in defaults**, listed in the table below.

Both the environment and config-file layers are strict: unknown `INKSPREN__*` variables and unknown JSONC keys cause an error instead of being ignored. The two list settings compose with their repeatable CLI flags differently by design:

- **`patches` / `--patch`:** A JSONC `"patches": [...]` array (or comma-separated `INKSPREN__PATCHES`) applies *before* any `--patch` CLI repeats in order. Including `off` or `none` in either layer resets the merged list.
- **`tool_prefix_files` / `--tool-prefix-file`:** A JSONC `"tool_prefix_files": [...]` array (or `INKSPREN__TOOL_PREFIX_FILES`) sets the configured authorization list for Linux `serve`; passing any `--tool-prefix-file` CLI repeat replaces that configured list completely instead of merging. On commands other than `serve`, configured `tool_prefix_files` are left unused, while passing `--tool-prefix-file` on the CLI is a usage error.

Two pairs of settings interact by position when both appear in the same layer: `--greedy` vs. `--temp`, and `--file` vs. `--prompt`. Within the same layer, whichever one you write last wins; across different layers, the higher layer always wins.

## Shared settings

Omitted optional settings keep their per-command defaults:

- `--max-tokens` defaults to `16384` for `run`/`chat`, `4096` for `cartridge read`, `128` for `bench`, and the request's own `max_tokens` for `serve`.
- `--temp` defaults to `1.0` for inference commands and `0.4` for the multistream WebUI.
- `--ctx` has no cap when omitted.
- `--port` defaults to `8899` for the Messages server and `8765` for a WebUI.
- Passing an explicit `0` is always preserved.

| Flag | Type | Default | Used by |
|---|---|---|---|
| `--model` | text | `auto` | Inference commands; takes `auto`, a named quant (`iq3`, `iq2`, `q4`), or a local GGUF path. `auto` picks by free VRAM + KV headroom (≥20 GiB: `q4`, ≥13 GiB: `iq3`, ≥10 GiB: `iq2`; under 10 GiB or unknown falls back to `iq3` on IQ3 builds because speculative drafting and growing `KV4` are currently still gated to `iq3`, though `iq2` already supports native kernels and cold-bank staging). |
| `--prompt`, `--file` | text, path | built-in haiku prompt, none | `run`, `bench`, `chat`, and `cartridge read`/`verify`. |
| `--max-tokens` | count | omitted | Inference commands and Metal modes. |
| `--ctx` | count ≥ 64 | omitted | Inference commands (Metal Multi-Stream uses `--max-kv` instead). |
| `--effort`, `--system` | text | `high`, none | Inference commands. |
| `--temp`, `--greedy`, `--top-p`, `--top-k`, `--seed` | f32, flag, f32, count, u64 | omitted, off, `0.95`, `64`, clock | Sampling; `serve` uses these as defaults for requests that omit them. |
| `--hide-thinking`, `--raw`, `--quiet` | flags | off | Output rendering. |
| `--reference` | text | none | `check`, `debug routes`, and `debug kvdump`. |
| `--drafter` | `auto` / `dspark` / `dflash2` / `off` | `auto` | Speculative drafting on `run`, `chat`, `serve`, and ROCm `cartridge read` (`auto` prefers `dflash2`, falling back to `dspark`); `dspark` and `dflash2` require the ROCm IQ3 backend (error elsewhere). |
| `--kv8` | flag | off (auto-enabled on ROCm IQ3 Fast/Hidden) | Lossy 8-bit K/V cache on GPU `run`/`chat`/`serve` and Metal. |
| `--kv-disk` | flag | off | Metal: keeps half of the exact cache on disk; ignored with a warning on Linux GPU backends. |
| `--loopcd` | `hidden` / `off` | `hidden` on GPU `run`/`chat`/`serve` | GPU backends; ignored with a warning on Metal. |
| `--profile` | `fast` / `reference` | `fast` | GPU backends; ignored with a warning on Metal. |
| `--kv-v8-on-spill` | flag | off | GPU `run`/`chat`/`serve`; error on Metal. |
| `--kv4` | `full` / `sparse` | none | ROCm native IQ3 `run`, `chat` (including `/new`, `--local-slots`, and `--reuse-prefix-tokens`), and `serve` (skips exact prefix checkpoint parking while active); error elsewhere. |
| `--kv-exact` | flag | off | ROCm `run`/`chat`/`serve`; error on Metal, redundant warning on CUDA. |
| `--local-slots`, `--reuse-prefix-tokens` | flag, count (multiple of 16) | off, none | GPU `chat`; error on Metal. |
| `--host` | `localhost` or IP | `127.0.0.1` | Linux `serve` bind address (e.g. `172.17.0.1` for Docker bridge or `0.0.0.0`; non-loopback binds still reject browser `Origin`/`Sec-Fetch-Site` headers). |
| `--port` | `0..65535` | omitted | `serve`, and Linux `multistream --webui` (setting `--port` implies `--webui`). |
| `--adapter`, `--max-kv`, `--max-ticks`, `--silence-penalty` | path, count, count, f32 | none, `4096`, omitted (Metal `96`), `0` | `serve` and `multistream` on Metal, and `multistream` on Linux ROCm (`--silence-penalty` is WebUI-only); ignored with a warning by the Linux Messages server. |
| `--tool-prefix-file` (repeatable), `tool_prefix_files` (JSONC/env) | path list | none | Linux `serve` (any CLI `--tool-prefix-file` replaces configured `tool_prefix_files`). |
| `--parking-ram-mib`, `--parking-sessions`, `--parking-device-after`, `--parking-disk`, `--parking-disk-mib`, `--parking-disk-after` | MiB, count, s, path, MiB, s | `512`, `8`, `60`, none, `2048`, `900` | Linux `serve`. |
| `--parking-store`, `--parking-store-mib`, `--parking-store-after`, `--parking-min-free-mib` | path, MiB, s, MiB | none, `16384`, `0`, `0` | Linux `serve`. A checkpoint store that survives restarts: published checkpoints are written to `DIR` once serve is idle and older than `--parking-store-after`, least recently used files are deleted to stay under the budget, and files from another model or KV mode, or with a bad checksum, are refused. `--parking-min-free-mib` skips a capture that would leave less RAM available (0 = off). When `--parking-store` is set, the first `SIGINT` or `SIGTERM` stops new requests, cuts any in-flight request at the next token boundary, flushes pending checkpoints regardless of `--parking-store-after`, and exits with code 0; a second signal exits immediately without saving. |
| `--active-requests`, `--active-kv-mib`, `--active-device-kv-mib`, `--admitted-requests`, `--output-buffer-kib` | counts | `3`, `2048`, headroom, `8`, `64` | Linux `serve`. |
| `--serve-progress-secs`, `--serve-log-tokens`, `--serve-trace` | s, flag, flag | `5`, off, off | Linux `serve` console telemetry (`0` disables periodic progress; `--serve-log-tokens` streams thinking/text/tool tokens to stderr; `--serve-trace` logs per-quantum scheduler telemetry). |
| `--runaway-stop` | `off` / `v2` / `v3` / `v4` | `off` | Linux `serve`: stop a request whose output runs away (verbatim loops, counting, template lines, long copies of the prompt; `v3` adds prompt-progress tracking for `lines`/`copy` plus `ordinal`; `v4` adds `requote` and an earlier third-pass threshold, `crates/inkspren-gpu/src/serve/runaway.rs`). Unless `--answer-forcing` is enabled, the reply ends as if `max_tokens` were reached (`stop_reason: "max_tokens"` with fewer output tokens than asked), and stderr logs `[runaway] event=stop request=... rule=...`. Tool-call bodies are not checked. |
| `--answer-forcing`, `--answer-budget`, `--answer-forcing-cue` | flag, count, flag | off, `1024`, off | Linux `serve`: when `--runaway-stop` fires during thinking, or when thinking reaches `max_tokens - answer_budget`, close thinking with `<|end_message|><|message_model|>` (plus `<|content_text|>` when no tools are declared, or a one-step ban on thinking when tools are declared) and let the model answer (within the reserved budget). `--answer-forcing-cue` prepends a short wrap-up sentence before closing thinking. Stderr logs `[runaway] event=answer_forced request=... reason=stop|cap ...`. |
| `--tool-recovery` | flag | off | Linux `serve`, requests that declare tools (agents such as Pi end a run on a reply without a tool call, and treat a `max_tokens` reply as a context overflow): (1) when `--runaway-stop` fires in the visible text, close the text and open a tool call (`<|end_message|><|message_model|><|content_invoke_tool_json|>`) with `--answer-budget` tokens for it, instead of ending the reply as `max_tokens`; stderr logs `[runaway] event=answer_forced ... reason=call`. (2) a tool call whose JSON can't be parsed is returned as a call to the same tool whose input is `{"error": "This tool call could not be read (...)...", "text": "<the model's raw JSON>"}`, so the agent reports a failed call to the model, instead of as text (needs the tool's name from the call header or the start of the JSON; `--strict-tool-json` still fails the request). Stderr logs `[tool-codec] returning unparseable tool call as a ... call with an error`. (3) a tool call cut off at the token limit (`max_tokens` or the answer budget) is returned the same way, with the error "This tool call was cut off after N characters ..." and the first 1,000 characters, and the reply ends as `tool_use` instead of `max_tokens` (calls closed before it stay); stderr logs `[tool-codec] returning a tool call cut off at the token limit ...`. |
| `--reply-checkpoint` | flag | off | Linux `serve` with `--active-requests` above 1: after each reply that ended by itself, also save the state at its end, so a client that sends the reply back (an agent's next turn) prefills only what is new. The server remembers the generated tokens of its replies (rebuilt from `--parking-store` after a restart) and puts them back where the client's copy of the reply stands, because rendering that copy again often gives other tokens. The checkpoint sits beside the one at the prompt's end and is skipped rather than evicting another conversation's (`[parking] event=skip_reply`). Later tokens can differ from a run without the flag. Replies repaired by `--tool-recovery` or cut at a limit are prefilled as before. Stderr logs `[reply] event=keep|skip request=...`. |
| `--patch` (repeatable), `patches` (JSONC/env), `--no-patch` | text list, flag | none, off | Runtime implants/patches (configured `patches` apply before CLI `--patch` repeats in order). |
| `--loop-break` | `0` / `1` / `2` / `3` | `2` | Closed-loop loop-break strength on GPU `run`/`chat`/`serve`: `0` disables default `loop-escape`; `1` runs the L17 sparse MoE sensor only; `2` (default) adds `CycleEscape` (`p <= 128`) → `TOP16=0.0×`; `3` (opt-in) widens `CycleEscape` to `p <= 512` (2× verbatim repeats for `129..=512`) and adds a 2-step cycle-continuation token ban if the exact same period re-triggers consecutively. |
| `--cfg` | path | none | Explicit JSONC config file. |

## Backend policy

When you explicitly set an option that the active backend doesn't use, `inkspren` warns once on stderr, naming the option as you provided it, which layer it came from, the backend, and the fallback it chose. Unset defaults never trigger warnings.

When an option would change numerical exactness or request an unsupported semantic mode, `inkspren` exits with code `2` instead of warning, so you never silently lose exactness or get a lossy cache you didn't ask for. The full matrix lives in `startup::ignored` and `startup::unsupported`, and unit tests verify it for every backend on any host.

| Setting | Metal | ROCm | CUDA |
|---|---|---|---|
| `--kv-disk` | used | warn: GPU pager keeps exact K/V in its own tiers | warn |
| `--loopcd` | warn: uses native hidden guidance | used | used |
| `--profile` | warn: uses native kernel selection | used | used |
| `--kv-exact` | error (no pager; cache is already exact) | used | warn: CUDA never migrates KV |
| `--kv4` | error | used (native IQ3 `run` / `chat` / `serve`) | error |
| `--kv-v8-on-spill` | error | used | used |
| `--local-slots`, `--reuse-prefix-tokens` | error: GPU chat mode | used (`chat`) | used (`chat`) |
| `--drafter dspark` / `dflash2` | error | used (IQ3 build), else error | error |
| `--adapter`, `--max-kv`, `--max-ticks`, `--silence-penalty` | required by `serve` / `multistream` | warn on `serve` (Messages doesn't use them) | warn |
| `--max-tokens`, `--max-ticks` on `serve` | warn: WebUI starts paused | used | used |
| Linux `serve` budgets on Metal `serve` | warn: WebUI has no Messages scheduler or parking | used | used |
| `--tick-script`, `--layout`, `--scheduling`, `--device` | warn (uses prompt-driven runner, adapter layout, Metal device) | used (`multistream`) | used |
| `--ctx` on `serve` / `multistream` | warn: `--max-kv` sets the key cache | used | used |
| `--prompt`, `--file`, `--system` on `serve` | warn: browser supplies inputs | error on CLI (Messages carries them per request); unused from env/file | error / unused |
| `--effort` on `serve` | warn: browser supplies inputs | used (sets default reasoning effort for served requests) | used |
| `--system`, `--effort` on `multistream` | warn: adapter frames the prompt | used | used |

Passing a command-specific setting on the command line to a command that doesn't accept it is a usage error (for example, `--port is only supported by serve and multistream`). Having that same key in your environment or shared config file is fine—commands that don't need it simply leave it unused.

## Exit codes and diagnostics

- **`0`:** Help output (including running `inkspren` with no command) or a successful run.
- **`2`:** Usage and configuration errors—unknown commands or flags, invalid values, a missing `--cfg` file, unknown environment or config-file keys, missing required arguments (Figue prints scoped help plus a suggested fix), wrong-command flags, and validation failures.
- **`1`:** Runtime failures after parsing succeeds, printed with the underlying OS or I/O cause (for example, `could not read prompt file /nonexistent/x: No such file or directory (os error 2)`).

All parse and configuration diagnostics go to stderr with origin spans and hints, keeping stdout clean for model output.

Under the hood, `figue` 4.0.5 and `facet` 0.46 derive the CLI schema and render diagnostics (so we don't stack extra error-formatting crates like `miette`, `eyre`, or `ariadne` on top). Boundary errors stay `Box<dyn Error>` with `Display` and `source`, and `facet-error` handles structured error types. Warnings and errors never depend on logging, and prompt or config contents are never logged.


## Testing the CLI without a model

You can run the CLI test suite offline without a model or GPU:

```sh
nix develop --command cargo test --locked
```

The integration tests execute the real binary with `INK_OFFLINE=1`, missing model paths, and empty GPU visibility to check help scopes, exit codes, layer precedence, and origin-tagged warnings. You can also spot-check help and error output directly:

```sh
./target/debug/inkspren --help
./target/debug/inkspren serve --help
./target/debug/inkspren cartridge inspect /nonexistent/x.ikv --temp 0.7   # warns on unused shared --temp, prints cause, exits 1
```

## Apple Silicon smoke test

On macOS, you'll need Xcode Command Line Tools and `cargo build --release --locked` (the `metal` feature is enabled by default on macOS). The final two commands also require a local `Q4_K_M` or `IQ3` GGUF and a `.imsa` adapter:

```sh
cargo build --release --locked
./target/release/inkspren --help | less -R            # lists debug and the Metal release modes
./target/release/inkspren debug --help                # 18 typed diagnostics
./target/release/inkspren serve --help                # names --adapter, --port, --max-kv
./target/release/inkspren cartridge inspect some.ikv  # works without a model; shows path + cause on failure
./target/release/inkspren debug state --model /path/to/model.gguf        # runs one real Metal dispatch
./target/release/inkspren serve --model /path/to/model.gguf --adapter /path/to/adapter.imsa --port 8765
```

`debug state` loads the engine once and dumps intermediate model state, while `serve` starts the loopback Multi-Stream WebUI. Both print ignored-setting warnings for any options they don't use (such as `--ctx` on `serve`).
