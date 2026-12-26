#!/usr/bin/env bash
# The server our coding agents use: an Anthropic Messages API at http://127.0.0.1:8899/v1/messages.
#   rtx2080/agent-server.sh [extra serve flags]
# Every default below can be overridden with its environment variable or a flag.
set -euo pipefail
RTX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export INKSPREN__PORT="${INKSPREN__PORT:-8899}"
# Effort low: 1.51x the verified completions per hour of medium on our coding panel, at the same pass rate.
export INKSPREN__EFFORT="${INKSPREN__EFFORT:-low}"
export INKSPREN__MAX_TOKENS="${INKSPREN__MAX_TOKENS:-65536}"
# Parked KV snapshots: RAM budget and the number of conversations kept.
export INKSPREN__PARKING_RAM_MIB="${INKSPREN__PARKING_RAM_MIB:-4096}"
export INKSPREN__PARKING_SESSIONS="${INKSPREN__PARKING_SESSIONS:-64}"
# Snapshots also go to disk after 300 s, so a long chat survives a restart (CODING_STORE=0 turns this off).
if [[ "${CODING_STORE:-1}" != 0 ]]; then
  export INKSPREN__PARKING_STORE="${INKSPREN__PARKING_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/inkspren/store/coding}"
  export INKSPREN__PARKING_STORE_MIB="${INKSPREN__PARKING_STORE_MIB:-16384}"
  export INKSPREN__PARKING_STORE_AFTER="${INKSPREN__PARKING_STORE_AFTER:-300}"
  export INKSPREN__PARKING_MIN_FREE_MIB="${INKSPREN__PARKING_MIN_FREE_MIB:-3072}"
fi
# Stop thinking loops and force an answer; hand broken or cut-off tool calls back to the agent as errors.
export INKSPREN__RUNAWAY_STOP="${INKSPREN__RUNAWAY_STOP:-v4}"
export INKSPREN__ANSWER_FORCING="${INKSPREN__ANSWER_FORCING:-true}"
export INKSPREN__ANSWER_BUDGET="${INKSPREN__ANSWER_BUDGET:-8192}"
export INKSPREN__TOOL_RECOVERY="${INKSPREN__TOOL_RECOVERY:-true}"
# The next turn goes on from the reply just written instead of reading it again: 3-4.5 % less wall time in our
# coding sessions. Replies can differ slightly from a run without it.
export INKSPREN__REPLY_CHECKPOINT="${INKSPREN__REPLY_CHECKPOINT:-true}"
# The k-means page scorer: 94 % of the quality gain of reading 96 far pages, while still reading 48.
export INK_KV4_SCORER="${INK_KV4_SCORER:-kmeans}"

if curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:${INKSPREN__PORT}/v1/models"; then
  echo "Something is already serving on port ${INKSPREN__PORT}; stop it first." >&2
  exit 1
fi
exec "$RTX/inkspren.sh" serve "$@"
