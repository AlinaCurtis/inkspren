#!/usr/bin/env bash
# Quick speed check, ~6 min: decode on a short prompt (160 and 400 tokens), and a 12K and a 31K
# needle-in-a-haystack prompt (8-bit against 4-bit sparse KV, with a recall check).
#   rtx2080/bench/synthetic.sh [label]     -> rtx2080/bench/results/<time>-<label>/summary.txt
# Env: INKSPREN_BIN (default target/release/inkspren), INKSPREN__MODEL (default iq2).
set -euo pipefail
RTX="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(dirname "$RTX")"
LABEL="${1:-synthetic}"
OUT="$RTX/bench/results/$(date +%Y%m%d-%H%M%S)-$LABEL"
mkdir -p "$OUT"
BIN="${INKSPREN_BIN:-$ROOT/target/release/inkspren}"
export INKSPREN__MODEL="${INKSPREN__MODEL:-iq2}"
export INK_KV_RESERVE_MIB="${INK_KV_RESERVE_MIB:-512}"

PROMPT="Give a clear, concise explanation of how PCIe DMA and GPU shared memory reduce stalls in quantized LLM decoding."
NEEDLE="$OUT/needle_31k.txt"
NEEDLE12="$OUT/needle_12k.txt"
for spec in "$NEEDLE:44" "$NEEDLE12:17"; do
python3 - "${spec%:*}" "${spec##*:}" <<'PY'
import sys
filler = ("The coastal weather station recorded steady westerly breezes, mild barometric pressure shifts, and routine tidal tables throughout the autumn survey period. " * 22 + "\n")
text = "".join(filler for _ in range(int(sys.argv[2])))
needle = "\nCRITICAL FIELD LOG: The secret vault passkey is HELIOTROPE-42. Do not forget HELIOTROPE-42.\n"
prompt = text[:len(text)//2] + needle + text[len(text)//2:] + "\nWhat is the secret vault passkey from the CRITICAL FIELD LOG? Reply with just the passkey."
open(sys.argv[1], "w").write(prompt)
PY
done

{
  echo "binary: $BIN"
  sha256sum "$BIN"
  git -C "$ROOT" describe --always --dirty
  nvidia-smi --query-gpu=name,driver_version,memory.used,clocks.max.sm --format=csv,noheader
  date -Iseconds
} > "$OUT/env.txt"

run() {
  local name="$1"; shift
  echo "=== $name" | tee -a "$OUT/summary.txt"
  nvidia-smi dmon -s pucm -d 1 > "$OUT/$name.dmon" 2>&1 &
  local dmon=$!
  local t0; t0=$(date +%s.%N)
  "$BIN" "$@" > "$OUT/$name.out" 2> "$OUT/$name.err" || echo "EXIT=$? ($name)" | tee -a "$OUT/summary.txt"
  local t1; t1=$(date +%s.%N)
  kill "$dmon" 2>/dev/null || true; wait "$dmon" 2>/dev/null || true
  grep -hE '^\[inkspren\] (prompt|decode:|drafter|generation|cache)|paged|FP16 paging' "$OUT/$name.err" | tee -a "$OUT/summary.txt" || true
  awk -v a="$t0" -v b="$t1" 'BEGIN{printf "wall %.1f s\n", b-a}' | tee -a "$OUT/summary.txt"
  # peak VRAM, mean SM and memory-bus use over busy samples (columns found by header name)
  awk '/^# gpu/ {for(i=2;i<=NF;i++) col[$i]=i-1; next} /^#/ {next}
       NF>5 { if ($col["fb"]+0>fb) fb=$col["fb"]+0; if ($col["sm"]+0>10) {sm+=$col["sm"]; mem+=$col["mem"]; n++} }
       END{ if(n) printf "dmon: busy samples %d, mean sm %.0f%%, mean mem-bus %.0f%%, peak fb %d MiB\n", n, sm/n, mem/n, fb }' \
    "$OUT/$name.dmon" | tee -a "$OUT/summary.txt" || true
}

run 160       run --greedy --max-tokens 160 --drafter off --prompt "$PROMPT"
run 400       run --greedy --max-tokens 400 --drafter off --prompt "$PROMPT"
run 12k_kv8   run              --temp 0 --seed 1 --max-tokens 160 --drafter off --file "$NEEDLE12"
run 12k_kv4   run --kv4 sparse --temp 0 --seed 1 --max-tokens 160 --drafter off --file "$NEEDLE12"
run 31k_kv4   run --kv4 sparse --temp 0 --seed 1 --max-tokens 160 --drafter off --file "$NEEDLE"

for n in 12k_kv8 12k_kv4 31k_kv4; do
  printf '%s recall: ' "$n" | tee -a "$OUT/summary.txt"
  if grep -q 'HELIOTROPE-42' "$OUT/$n.out"; then echo OK; else echo MISS; fi | tee -a "$OUT/summary.txt"
done
echo "results: $OUT"
