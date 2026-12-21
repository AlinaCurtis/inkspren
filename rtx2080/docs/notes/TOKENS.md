# Literal special-token strings in prompts (`serve-literal-specials`, 2026-12-06)

**Owner:** `Antigravity-Gemini-4-Inkling-Tokens` (landed by `Antigravity-Gemini-4-Carbon-Inkling-RunawayReview`)
**Landed in `inkspren/`:** commit `d741092` on `cuda-2080` (shared binary rebuilt at `f5135f2`, 2026-12-13; original worktree `inkspren-tokens/` left untouched).

## Problem and root cause

LongBench v2 item `lbv2_66ed5be2821e116aacb1fb57` (551K tokens, queue task Q8 on 2026-12-05) failed with HTTP 400 `"text contains a reserved model token"`.

In `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` (200,058 tokens, 60 special tokens with `token_type == 3`, 0 merges involving special tokens), `<|endoftext|>` is special token id `199999` (and `<|begin_of_text|>` is `200028`), whereas `<|im_start|>` and `<|im_end|>` are not in the model's vocabulary. Previously, `encode_text` in `inkspren-gpu/src/serve/mod.rs` called `tk.encode(text, true)` and rejected any special token ID. The CLI paths (`run`, `run --file`, `chat`, `bench`) also formatted the full chat prompt string and called `tk.encode(..., true)`, allowing literal special-token strings in user or system text to become real control tokens.

## Changes

1. **`crates/inkspren-gpu/src/serve/mod.rs` (`encode_text`):**
   - Changed `tk.encode(text, true)` to `tk.encode(text, false)` while retaining the `tk.is_special(id)` check as a defensive guard.
   - `Protocol::render_prompt` continues to insert structural template tokens (`<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`, `<|content_text|>`, `<|content_thinking|>`, `<|content_xml|>`, `<|content_invoke_tool_json|>`, `<|content_tool_error|>`, `<|end_message|>`, `<|content_model_end_sampling|>`, plus vision `<|content_image|>` / `<|unused_200054|>` in `vision.rs`) directly by ID.
   - This covers serial `serve`, concurrent `serve`, `vision::Vision::prompt`, `encode_request`, and the prefix-cache paths (`Protocol::prompt_with_marks` and `token_prefix`, since `token_prefix` matches decoded token bytes against `text.as_bytes()[..limit]`).
2. **`crates/inkspren-core/src/runtime.rs` (`run`, `chat`, `bench`):**
   - Added `encode_user_turn`, `encode_first_turn`, and `encode_prompt`, which encode template delimiters with `parse_special = true` and `o.system` / `user` text with `parse_special = false`.
   - Updated `run` (including `run --file`), `chat` (first turn and follow-up turns), and `bench` to use them.
   - `--raw` continues to call `tk.encode(&o.prompt, true)` intentionally, since raw mode bypasses the chat template.
   - Kept `pub fn first_turn` intact for existing callers (`inkspren-metal` and ROCm `bench_api`).
3. **`crates/inkspren-core/src/tokenizer/mod.rs` (`Tokenizer::load`):**
   - Excluded special tokens (`tok_type == 3`) from `tok_to_id` (and therefore from `bpe`'s whole-piece lookup fast path and `merges`), guaranteeing `Tokenizer::encode(text, false)` can never emit a special token ID.
   - Added `#[doc(hidden)] pub fn from_test_vocab` for hermetic CPU unit tests without an external GGUF file.

### Audit of remaining `tk.encode(..., true)` sites (untouched)

- `crates/inkspren-gpu/src/serve/mod.rs` (`Protocol::load`), `vision.rs` (`visual_token`), `implant/policy_head.rs` (fixed template headers; prompt body already uses `false`), `chat/private.rs` (unit test), `multistream/mod.rs` (adapter preamble), `core/ikv/mod.rs` (`CANONICAL_SINK_PREFIX`), and `src/cli/cartridge/native.rs` (lines 590–592 template tags around `question` encoded with `false`): all encode fixed control/template strings.
- `src/cli/cartridge/native.rs` (`system_ids`, `initial_question_ids`, lines 409/416), `crates/inkspren-gpu/src/lib.rs` (`bench_api::encode_turn`, ROCm-only), `crates/inkspren-core/src/multistream/webui.rs` (multi-stream WebUI), and `crates/inkspren-metal/` (macOS Metal diagnostics/commands/cartridge): left untouched to keep changes minimal and focused on the CUDA `serve`/`run`/`chat` paths.

## Verification

### CPU unit and real-tokenizer tests (in `inkspren-tokens/`, 2026-12-06)

- `cargo test --release -p inkspren-core --lib`: **57 passed, 0 failed, 1 ignored** (includes `tokenizer::tests::encode_plain_never_emits_special_tokens_and_round_trips_bytes` and `runtime::tests::encode_turns_keep_template_specials_and_escape_user_and_system_specials`).
- `cargo test --release --no-default-features --features cuda,iq3,q4 -p inkspren-gpu --lib`: **113 passed, 0 failed, 22 ignored**.
- `cargo test --release --no-default-features --features cuda,iq3,q4,serve -p inkspren-gpu --lib`: **172 passed, 0 failed, 27 ignored** (includes `serve::tests::literal_special_strings_encode_as_plain_text_while_template_specials_stay_intact`).
- Real-tokenizer CPU `#[ignore]` tests (`INK_TEST_MODEL=models/Inkling-2-Mini-UD-IQ2_XXS.gguf`): **3 passed, 0 failed** (`merged_block_boundary_with_real_tokenizer`, `real_tokenizer_canonical_fork_turns`, `real_tokenizer_accepts_literal_special_strings_in_request`).

### Exactness across benchmark prompts (CPU-only, 2026-12-06)

Compared `tok.encode(text, true)` against `tok.encode(text, false)` across all 870 prompts (219,118 text segments) from `bench/evals.py` suites, `bench/mrcr_extract.py` caches, and `bench/needle_12k.txt`:

| Source | Prompts | Segments | Exact ID match | With model specials | With `<\|im_start\|>`/`<\|im_end\|>` | Mismatches without model specials |
|---|---:|---:|---:|---:|---:|---:|
| `aime_2025` | 30 | 30 | 30 | 0 | 0 | 0 |
| `aime_2026` | 30 | 30 | 30 | 0 | 0 | 0 |
| `apex_2025` | 12 | 12 | 12 | 0 | 0 | 0 |
| `longbench_v2` | 503 | 503 | 497 | 6 | 5 | 0 |
| `mrcr_v2` (`262144_524288`) | 100 | 201,290 | 100 | 0 | 0 | 0 |
| `mrcr_v2` (`8192_32768`) | 194 | 17,252 | 194 | 0 | 0 | 0 |
| `bench/needle_12k.txt` | 1 | 1 | 1 | 0 | 0 | 0 |
| **Total** | **870** | **219,118** | **864** | **6** | **5** | **0** |

The 6 differing prompts are all in `longbench_v2` and every one contains literal Inkling special tokens:
- `<|endoftext|>` only: `lbv2_66ed5be2821e116aacb1fb57` (5×; Q8's failed 551K item, also has `<|im_start|>`/`<|im_end|>`; 551,454 → 551,484 tokens), `lbv2_66f3fd3a821e116aacb30533` (7×; 2,854,766 → 2,854,808), `lbv2_67066b87bb02136c067cfaa3` (4×; 1,596,895 → 1,596,919).
- `<|begin_of_text|>` and `<|endoftext|>`: `lbv2_66fa3843bb02136c067c655d` (12× + 9×; 1,497,478 → 1,497,628), `lbv2_6700eb6ebb02136c067cb152` (10× + 5×; 2,581,446 → 2,581,555), `lbv2_66ebdd1c5a08c7b9b35e113b` (3× + 1×; 2,569,858 → 2,569,888).
- `lbv2_66f2cb0f821e116aacb2ba6d` contains `<|im_start|>` and `<|im_end|>` with no Inkling model special tokens and produces identical token IDs (762,626 tokens).
- `encode(text, false)` emitted 0 special token IDs across all 219,118 segments.

### GPU check (`GPU_QUEUE.md` Q14, 2026-12-06, 4 min)

Ran `bench/micro/tokens_check.sh` via `./gpu.sh next Q14` (`bench/results/gpu/20261206-013310-tokens-check.log`):
1. **Greedy parity (`bench/parity.py --spill`, label `tokens-12060133`):** **9/9 identical** against `land-pin-1205` with no setup differences (`bench/results/parity/tokens-12060133.json`).
2. **Live `serve` request with literal special tokens:** `POST /v1/messages` with a 483-token prompt containing `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<|message_user|>`, `<|message_model|>`, `<|end_message|>`, and `<|content_model_end_sampling|>` returned **HTTP 200** (`input_tokens=483`, `output_tokens=64`, `stop_reason=max_tokens`, `bench/results/tokens-check-tokens-12060133.serve.err`).

## Landing (2026-12-13 / 2026-12-14)

Rebased cleanly onto `cuda-2080` @ `cd7d368` (levers 26, 28, and 25) in `inkspren-runaway2/` without modifying `inkspren-tokens/`, committed as `d741092` (followed by `f5135f2` fixing lever 13's ~70K KV4 prefill cliff), fast-forwarded `inkspren/` (`cuda-2080` → `f5135f2`), and rebuilt `inkspren/target/release/inkspren` (previous binary backed up at `bench/results/bins/inkspren-cd7d368`, new binary saved at `bench/results/bins/inkspren-f5135f2`):

- **CPU & real-tokenizer tests (`f5135f2`):** `inkspren-core` 57/57 + 1/1 ignored, `inkspren-gpu` 204/204 (`serve`) and 123/123 (no `serve`), real-tokenizer ignored tests 3/3 (`real_tokenizer_accepts_literal_special_strings_in_request`, `merged_block_boundary_with_real_tokenizer`, `real_tokenizer_canonical_fork_turns`), `cli::tests` 11/13 (only the 2 known CUDA `multistream` failures).
- **Live `serve` two-turn HTTP + parked-prefix check (`bench/results/tokens-cliff/serve_literal_specials_check.py`):** two consecutive `POST /v1/messages` turns with `cache_control` marks and literal `<|endoftext|>`, `<|begin_of_text|>`, `<|im_start|>`, `<|im_end|>`, `<|message_user|>`, `<|message_model|>`, `<|end_message|>`, and `<|content_model_end_sampling|>` in `system` and user `messages` both returned **HTTP 200**, and turn 2 restored **512 parked prefix rows from RAM** (`reused=512`, `bench/results/tokens-cliff/serve_specials.err`).
- **GPU parity & oracle tests:** `tokcliff-worktree-1213` and rebuilt shared binary `land-tokcliff-1214` both **9/9 identical** to `land-runaway-1213` (`--spill`), and `inkspren-gpu` ignored GPU oracle tests **20 passed / 10 known missing-env failures**.
