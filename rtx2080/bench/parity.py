#!/usr/bin/env python3
"""Greedy token digests: did a speed-only change keep the output bit-identical?

  rtx2080/bench/parity.py run --label base [--bin PATH] [--spill]     # ~5 min (~8 with --spill)
  rtx2080/bench/parity.py run --label mychange --bin ../other/target/release/inkspren
  rtx2080/bench/parity.py compare base mychange                       # exit 1 if tokens differ

Each arm starts a fresh `rtx2080/inkspren.sh serve` (seed 42, effort low) and sends every prompt once at
temperature 0, top_k 1. The server logs a digest of the generated tokens; two builds that agree on every
digest produced the same tokens. Arms: `default` (8-bit KV) and `kv4` (4-bit sparse KV). Prompts: three
short questions and a ~18K-token record log; --spill adds a ~53K-token log with INK_KV_RESERVE_MIB=0,
so the 4-bit KV pages live in pinned RAM and the copy paths run too.

The engine sizes two things from the free VRAM it finds: which expert banks stay in RAM, and the prefill
width. Either one changes the arithmetic and so the tokens, so `compare` only calls a mismatch a failure
when both runs had the same setup. Close other GPU programs (a desktop on the same card counts) and
compare runs made under the same conditions.

Results: rtx2080/bench/results/parity/<label>.json and the serve logs beside it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common import DEFAULT_BIN, RESULTS, Server, env_info, request_stats, send, synthetic_text

OUT = RESULTS / "parity"
QUESTION = "\n\nWhich station recorded the highest temperature in the log above, and on which day? Answer briefly."
SHORT = [
    ("divisors", "What is the sum of all positive divisors of 360? Work it out, then give the number.", 384),
    ("fibonacci", "Write a Python function that returns the n-th Fibonacci number in O(log n) time, and explain "
                  "in two sentences why it is fast.", 384),
    ("gpus", "In three sentences, why are GPUs good at matrix multiplication?", 256),
]


def prompts(spill: bool) -> list[tuple[str, str, int, str, dict[str, str]]]:
    """(name, text, max_tokens, arm, extra env)"""
    out = []
    long16 = ("records16k", synthetic_text(52_000) + QUESTION, 256)
    for arm in ("default", "kv4"):
        out += [(n, t, m, arm, {}) for n, t, m in [*SHORT, long16]]
    if spill:
        out.append(("records48k", synthetic_text(156_000, seed=11) + QUESTION, 256, "kv4", {"INK_KV_RESERVE_MIB": "0"}))
    return out


def cmd_run(args: argparse.Namespace) -> int:
    path = OUT / f"{args.label}.json"
    if path.exists():
        sys.exit(f"{path} exists; pick another --label")
    if not args.bin.exists():
        sys.exit(f"binary not found: {args.bin} (build it, or pass --bin)")
    OUT.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, str], list] = {}
    for p in prompts(args.spill):
        groups.setdefault((p[3], json.dumps(p[4], sort_keys=True)), []).append(p)
    results: list[dict[str, Any]] = []
    for (arm, env_key), items in groups.items():
        env = {"RTX2080_KV": arm, **json.loads(env_key)}
        tag = arm + ("-spill" if "INK_KV_RESERVE_MIB" in env else "")
        log = OUT / f"{args.label}.{tag}.serve.err"
        print(f"[parity] {args.label}: arm {tag}", flush=True)
        with Server(log, args.bin, ["--seed", "42", "--effort", "low"], env) as srv:
            for name, text, max_tokens, _, _ in items:
                key = f"{tag}/{name}"
                try:
                    res = send(srv.port, text, max_tokens)
                    res.update(request_stats(log, res["id"]))
                    status = "ok" if res.get("token_digest") else "error"
                except Exception as exc:  # recorded; compare skips errored entries
                    res, status = {"error": f"{type(exc).__name__}: {exc}"[:300]}, "error"
                res.update(key=key, status=status)
                results.append(res)
                if status == "ok":
                    print(f"  {key}: digest {res['token_digest']}, {res['prompt_tokens']} prompt tokens, "
                          f"{res['gen_tokens']} generated, prefill {res['prefill_tok_s']} tok/s, decode "
                          f"{res['decode_tok_s']} tok/s; cold banks {res['setup']['cold_banks']}, widths "
                          f"{res['setup']['widths']}", flush=True)
                else:
                    print(f"  {key}: ERROR {res.get('error') or res.get('outcome')}", flush=True)
    path.write_text(json.dumps({"label": args.label, "env": env_info(args.bin), "results": results}, indent=1))
    print(f"[parity] wrote {path}")
    return 0 if all(r["status"] == "ok" for r in results) else 1


def cmd_compare(args: argparse.Namespace) -> int:
    runs = []
    for label in (args.a, args.b):
        p = OUT / f"{label}.json"
        if not p.exists():
            sys.exit(f"no run {p}")
        runs.append({r["key"]: r for r in json.loads(p.read_text())["results"] if r["status"] == "ok"})
    a, b = runs
    failed = False
    for key in sorted(set(a) & set(b)):
        ra, rb = a[key], b[key]
        if ra["token_digest"] == rb["token_digest"]:
            verdict = "same tokens"
        elif ra.get("setup") != rb.get("setup"):
            verdict = f"differ, but the setup differs too ({ra.get('setup')} vs {rb.get('setup')}): rerun both alike"
        else:
            verdict, failed = "DIFFERENT TOKENS at the same setup", True
        speed = (f"prefill {ra.get('prefill_tok_s')} -> {rb.get('prefill_tok_s')} tok/s, "
                 f"decode {ra.get('decode_tok_s')} -> {rb.get('decode_tok_s')} tok/s")
        print(f"{key:24s} {verdict}; {speed}")
    for key in sorted(set(a) ^ set(b)):
        print(f"{key:24s} only in {'the first' if key in a else 'the second'} run")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    r.add_argument("--spill", action="store_true", help="add a ~53K-token prompt with its KV pages in RAM")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
