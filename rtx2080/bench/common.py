"""Shared helpers for the rtx2080 bench tools: one fresh server per run, a streaming client, the
serve log's per-request line, and a deterministic synthetic text for long prompts."""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

RTX = Path(__file__).resolve().parent.parent          # rtx2080/
ROOT = RTX.parent                                     # the inkspren checkout
LAUNCHER = RTX / "inkspren.sh"
RESULTS = RTX / "bench" / "results"
DEFAULT_BIN = Path(os.environ.get("INKSPREN_BIN", ROOT / "target" / "release" / "inkspren"))
sys.path.insert(0, str(ROOT / "benchmarks" / "engine"))
import run_eval_suites as R  # noqa: E402  (upstream's eval runner: free port, readiness wait)

# serve logs one line per finished request, with a digest of every generated token
RETIRE = re.compile(r"event=retire request=(req_\S+) .*?outcome=(\S+) .*?pos=(\d+) .*?token_digest=([0-9a-f]+)"
                    r".*?gen_tokens=(\d+) prefill_us=(\d+) decode_us=(\d+) request_us=(\d+)")
# The engine sizes two things from the free VRAM it finds, and both change the arithmetic, so the tokens:
# which expert banks stay in RAM (at load) and the prefill width (per prompt). Compare runs only when they match.
BANKS = re.compile(r"cold expert banks \[([^\]]*)\]")
WIDTH = re.compile(r"\[serve\] req=(req_\S+) phase=prefill .*? w=(\d+)\b")
PAGES = re.compile(r"pages=(\d+)/(\d+)/(\d+)")


class Server:
    """`rtx2080/inkspren.sh serve` on a free port, stderr to `log`; stopped on exit."""

    def __init__(self, log: Path, binary: Path, args: list[str], env: dict[str, str] | None = None):
        self.log, self.binary, self.args, self.env = log, binary, args, env or {}
        self.port = 0
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "Server":
        self.port = R.find_free_port()
        cmd = [str(LAUNCHER), "serve", "--port", str(self.port), *self.args]
        env = {**os.environ, "INKSPREN_BIN": str(self.binary), **self.env}
        self._fh = self.log.open("w")
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=self._fh, text=True)
        R.wait_for_server(self.port, self.proc, timeout_s=900.0)
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._fh.close()


def send(port: int, text: str, max_tokens: int) -> dict[str, Any]:
    """One greedy request (temperature 0, top_k 1) through /v1/messages, streamed."""
    body = json.dumps({"model": "inkling-2-mini", "max_tokens": max_tokens, "temperature": 0.0, "top_k": 1,
                       "stream": True, "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages", data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    out: dict[str, Any] = {"id": None, "text": "", "stop_reason": None}
    parts: list[str] = []
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:])
            kind = ev.get("type")
            if kind == "message_start":
                out["id"] = ev["message"]["id"]
            elif kind == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                parts.append(ev["delta"].get("text", ""))
            elif kind == "message_delta":
                out["stop_reason"] = ev.get("delta", {}).get("stop_reason")
            elif kind == "error":
                raise RuntimeError(f"serve error: {ev}")
    out["text"], out["wall_s"] = "".join(parts), round(time.monotonic() - t0, 2)
    return out


def request_stats(log: Path, msg_id: str, timeout_s: float = 10.0) -> dict[str, Any]:
    """Digest, timings and setup of one request, from the serve log (message msg_X is request req_X)."""
    req_id = "req_" + msg_id.removeprefix("msg_")
    deadline = time.monotonic() + timeout_s
    while True:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        banks, widths, pages = None, set(), None
        for line in lines:
            m = BANKS.search(line)
            if m:
                banks = f"[{m.group(1)}]"
            if req_id not in line:
                continue
            m = WIDTH.search(line)
            if m and m.group(1) == req_id:
                widths.add(int(m.group(2)))
            m = PAGES.search(line)
            if m:
                pages = "/".join(m.groups())
            m = RETIRE.search(line)
            if m and m.group(1) == req_id:
                pos, gen, pre, dec = int(m.group(3)), int(m.group(5)), int(m.group(6)), int(m.group(7))
                return {"outcome": m.group(2), "token_digest": m.group(4), "prompt_tokens": pos - gen,
                        "gen_tokens": gen, "prefill_s": round(pre / 1e6, 2),
                        "prefill_tok_s": round((pos - gen) / (pre / 1e6), 1) if pre else None,
                        "decode_tok_s": round(gen / (dec / 1e6), 2) if dec else None,
                        "request_s": round(int(m.group(8)) / 1e6, 2),
                        "setup": {"cold_banks": banks, "widths": sorted(widths)}, "pages": pages}
        if time.monotonic() > deadline:
            return {"outcome": "no retire line", "token_digest": None}
        time.sleep(0.5)


def synthetic_text(n_chars: int, seed: int = 7) -> str:
    """Deterministic, varied filler: daily records from made-up weather stations."""
    rng = random.Random(seed)
    stations = ["Alder Point", "Brightwater", "Cold Harbour", "Dunmore Ridge", "Eastfold", "Fenwick Marsh",
                "Greyhaven", "Hollin Cross", "Iver Bay", "Juniper Flats", "Kestrel Moor", "Larkspur"]
    observers = ["Ada", "Bram", "Cora", "Dev", "Elin", "Faro", "Gus", "Hana", "Ivo", "Juno", "Kai", "Lena"]
    skies = ["clear skies", "thin high cloud", "low overcast", "drizzle", "steady rain", "fog until noon",
             "scattered showers", "a brief hailstorm", "broken cloud", "haze"]
    events = ["a flock of geese heading south", "the tide gauge reading high", "a loose anemometer cup",
              "frost on the instrument shelter", "a ferry delayed by swell", "lightning far to the west",
              "a power cut of twenty minutes", "unusually warm sea water", "the rain gauge overflowing",
              "a rainbow over the harbour", "snow on the far hills", "the barometer falling quickly"]
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    out, size, day = [], 0, 1
    while size < n_chars:
        st = rng.choice(stations)
        line = (f"Day {day}, {st} station: {rng.uniform(-6, 31):.1f} degrees at {rng.randrange(24):02d}:00, "
                f"wind {rng.choice(dirs)} {rng.randrange(0, 70)} km/h, {rng.choice(skies)}, pressure "
                f"{rng.uniform(968, 1042):.0f} hPa. Observer {rng.choice(observers)} noted {rng.choice(events)}.\n")
        out.append(line)
        size += len(line)
        day += rng.random() < 0.3
    return "".join(out)[:n_chars]


def env_info(binary: Path) -> str:
    def run(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
        except OSError:
            return ""
    return "\n".join([f"binary: {binary}", run(["sha256sum", str(binary)]),
                      "git: " + run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"]),
                      run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit,clocks.max.sm",
                           "--format=csv,noheader"]), time.strftime("%FT%T%z")]) + "\n"
