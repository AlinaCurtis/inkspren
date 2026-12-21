#!/usr/bin/env bash
# inkspren's CUDA build with the defaults we use on an 8 GB RTX 2080.
#   rtx2080/inkspren.sh chat
#   rtx2080/inkspren.sh run --prompt "..."
#   rtx2080/inkspren.sh serve --port 8080
# Flags you pass override these defaults.
#
# Environment:
#   INKSPREN_BIN     the binary (default: target/release/inkspren of this checkout)
#   INKSPREN__MODEL  a GGUF path, or iq2 (the default): Unsloth's Inkling-2-Mini-UD-IQ2_XXS.gguf,
#                    downloaded once (8.5 GB) and checked against its pinned SHA-256
#   RTX2080_KV       kv4 (default): 4-bit sparse KV for the 8 full-attention slots, spilling to RAM;
#                    default: the engine's own (8-bit KV, moving to 4-bit sparse once VRAM is full)
# Every engine setting is also an INKSPREN__<FIELD> variable; see docs/cli.md.
set -euo pipefail
RTX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$RTX")"

export INKSPREN__MODEL="${INKSPREN__MODEL:-iq2}"
# Keep 512 MiB of VRAM for KV pages instead of one more resident expert bank.
export INK_KV_RESERVE_MIB="${INK_KV_RESERVE_MIB:-512}"
# The speculative drafters slow the 2-bit model down on this card.
export INKSPREN__DRAFTER="${INKSPREN__DRAFTER:-off}"

case "${RTX2080_KV:-kv4}" in
  kv4) export INKSPREN__KV4="${INKSPREN__KV4:-sparse}" ;;
  default) ;;
  *) echo "RTX2080_KV must be kv4 or default (got '${RTX2080_KV}')" >&2; exit 2 ;;
esac

# The subcommand may come after flags, so look for it.
cmd=""
for arg in "$@"; do
  case "$arg" in run|chat|serve|bench|check|policy|cartridge) cmd="$arg"; break ;; esac
done
if [[ "$cmd" == serve ]]; then
  # RAM for KV snapshots of earlier turns, so the next request only prefills what is new.
  export INKSPREN__PARKING_RAM_MIB="${INKSPREN__PARKING_RAM_MIB:-2048}"
fi

exec "${INKSPREN_BIN:-$ROOT/target/release/inkspren}" "$@"
