#!/usr/bin/env python3
"""Prefill and decode speed against context length, through the server (as agents use it).

  rtx2080/bench/speed_sweep.py --text book.txt [--label NAME] [--sizes "2 8 32 128"] [--arms "kv4 default"]
  -> rtx2080/bench/results/<time>-<label>/results.csv

For each arm and size: a fresh `rtx2080/inkspren.sh serve` (seed 42, effort low), a short warm-up request,
then the first `size` thousand tokens of the text plus a one-line question, at temperature 0 with up to
256 generated tokens. Timings come from the server's own per-request log line. The size is a target: the
text is cut at --chars-per-token characters per token, and the CSV records the real prompt length.

Use a long natural text (several books joined); our chart used one LongBench v2 book, 322K tokens. Without
--text the sweep uses a synthetic record log, which routes experts differently and is only a smoke test.
Arms: kv4 (4-bit sparse KV, our default) and default (the engine's 8-bit KV, moving to 4-bit once VRAM is
full). nvidia-smi dmon runs during each request for peak VRAM and power.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path

from common import DEFAULT_BIN, RESULTS, Server, env_info, request_stats, send, synthetic_text

SHORT = "Give a clear, concise explanation of how PCIe DMA and GPU shared memory reduce stalls in quantized LLM decoding."
QUESTION = "\n\nIn one sentence, what is the text above about?"
COLS = ["arm", "target_k", "prompt_tokens", "prefill_tok_s", "generated", "decode_tok_s", "wall_s", "peak_fb_mib",
        "max_power_w", "widths", "pages_gpu_ram_disk", "error"]


def dmon_peak(path: Path) -> tuple[int, int]:
    fb = pw = 0
    col: dict[str, int] = {}
    for line in path.read_text(errors="replace").splitlines():
        f = line.split()
        if line.startswith("# gpu"):
            col = {n: i - 1 for i, n in enumerate(f)}
            continue
        if line.startswith("#") or len(f) < 6 or not col:
            continue
        try:
            fb, pw = max(fb, int(f[col["fb"]])), max(pw, int(f[col["pwr"]]))
        except (ValueError, KeyError, IndexError):
            pass
    return fb, pw


def point(out: Path, binary: Path, arm: str, k: float, text: str) -> dict:
    name = f"{arm}_{k:g}k"
    log = out / f"{name}.serve.err"
    row: dict = {"arm": arm, "target_k": f"{k:g}", "error": ""}
    try:
        with Server(log, binary, ["--seed", "42", "--effort", "low"],
                    {"RTX2080_KV": arm, "INKSPREN__PARKING_RAM_MIB": "512"}) as srv:
            send(srv.port, "Reply OK.", 16)
            dmon_path = out / f"{name}.dmon"
            with dmon_path.open("w") as fh:
                dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "pucm", "-d", "1"], stdout=fh, stderr=subprocess.STDOUT)
                t0 = time.monotonic()
                try:
                    res = send(srv.port, text, 256)
                finally:
                    wall = time.monotonic() - t0
                    dmon.terminate()
                    dmon.wait()
            st = request_stats(log, res["id"])
            if not st.get("token_digest"):
                raise RuntimeError(st.get("outcome", "no stats"))
            fb, pw = dmon_peak(dmon_path)
            row.update(prompt_tokens=st["prompt_tokens"], prefill_tok_s=st["prefill_tok_s"], generated=st["gen_tokens"],
                       decode_tok_s=st["decode_tok_s"], wall_s=f"{wall:.1f}", peak_fb_mib=fb, max_power_w=pw,
                       widths=" ".join(map(str, st["setup"]["widths"])), pages_gpu_ram_disk=st["pages"] or "")
    except Exception as exc:  # recorded, not fatal: the next point gets a fresh server
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", type=Path, help="a long UTF-8 text (default: a synthetic record log)")
    ap.add_argument("--label", default="sweep")
    ap.add_argument("--sizes", default="0.04 2 8 16 32 48 64 96 128 192 256 322", help="thousands of tokens")
    ap.add_argument("--arms", default="kv4 default")
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    a = ap.parse_args()
    sizes = [float(s) for s in a.sizes.split()]
    need = int(max(sizes) * 1000 * a.chars_per_token)
    text = a.text.read_text(encoding="utf-8", errors="replace") if a.text else synthetic_text(need)
    if len(text) < need:
        print(f"note: the text has {len(text):,} characters; the largest sizes will be cut short")
    out = RESULTS / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.label}"
    out.mkdir(parents=True)
    (out / "env.txt").write_text(env_info(a.bin) + f"text: {a.text or 'synthetic'}\n")
    with (out / "results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLS)
        writer.writeheader()
        print(",".join(COLS), flush=True)
        for arm in a.arms.split():
            for k in sizes:
                prompt = SHORT if k < 1 else text[: int(k * 1000 * a.chars_per_token)] + QUESTION
                row = point(out, a.bin, arm, k, prompt)
                writer.writerow(row)
                fh.flush()
                print(",".join(str(row.get(c, "")) for c in COLS), flush=True)
    print(f"results: {out / 'results.csv'}")


if __name__ == "__main__":
    main()
