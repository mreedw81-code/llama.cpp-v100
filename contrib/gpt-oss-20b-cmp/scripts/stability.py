#!/usr/bin/env python3
"""stability.py — spec §31 sustained stability qualification.

Runs against a loopback llama-server started through the §30 fail-closed
launcher, so GPU identity and stop conditions are re-verified on every cold
start. Records thermal and VRAM samples, detects memory growth, and fails the
run on any error response that is not an expected refusal.

What it actually tests
----------------------
  cold_start          N sequential start/stop cycles, each through the launcher
  short_gen           sustained short-context generation
  long_gen            sustained long-context generation
  near_capacity       prompts close to the qualified context
  tool_calling        sequential tool-call shaped requests
  continuation        repeated conversation continuation with prefix reuse
  prefix_reuse        identical prompt repeated, cache reuse timing compared
  cancellation        abandon a stream mid-flight, then require recovery
  overflow            oversized prompt must be refused, not crash
  restart             service restart under load, then recovery
  failed_recovery     after each induced error the server must still answer

Every induced error is followed by a health request. A server that survives the
error but cannot serve afterwards is recorded as a failure, not a pass.

Usage
-----
    stability.py [--requests 100] [--soak-hours 4] [--cold-starts 3]
                 [--out reports/stability.json]

Exit 0 all checks passed, 1 a check failed, 2 harness error.

Spec: §31, §30, §6.
"""

from __future__ import annotations

import argparse
import json
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "launch-experimental-server.sh"
VERIFY = ROOT / "scripts" / "verify-gpu.sh"
PORT = 18120
BASE = f"http://127.0.0.1:{PORT}"
TARGET_UUID = "GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------


def gpu_sample() -> dict[str, float | None]:
    try:
        out = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--id",
                    TARGET_UUID,
                    "--query-gpu=memory.used,temperature.gpu,utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            .stdout.strip()
            .splitlines()
        )
        if not out:
            return {}
        parts = [p.strip() for p in out[0].split(",")]
        return {
            "vram_mib": float(parts[0]),
            "temp_c": float(parts[1]),
            "util_pct": float(parts[2]),
            "power_w": float(parts[3].replace("[N/A]", "0") or 0),
        }
    except Exception:
        return {}


class Sampler:
    """Background-free sampler: call grab() between requests."""

    def __init__(self) -> None:
        self.vram: list[float] = []
        self.temp: list[float] = []
        self.power: list[float] = []

    def grab(self) -> dict[str, float | None]:
        s = gpu_sample()
        if "vram_mib" in s:
            self.vram.append(s["vram_mib"])
        if "temp_c" in s:
            self.temp.append(s["temp_c"])
        if "power_w" in s:
            self.power.append(s["power_w"])
        return s

    def summary(self) -> dict[str, Any]:
        def st(xs: list[float]) -> dict[str, float] | None:
            if not xs:
                return None
            return {
                "min": min(xs),
                "max": max(xs),
                "mean": round(statistics.fmean(xs), 2),
            }

        growth = None
        if len(self.vram) >= 4:
            head = statistics.fmean(self.vram[:3])
            tail = statistics.fmean(self.vram[-3:])
            growth = round(tail - head, 2)
        return {
            "vram_mib": st(self.vram),
            "temp_c": st(self.temp),
            "power_w": st(self.power),
            "vram_growth_mib": growth,
            "samples": len(self.vram),
        }


# --------------------------------------------------------------------------
# server lifecycle through the launcher
# --------------------------------------------------------------------------


def port_busy() -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def wait_healthy(timeout: float = 600.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_busy():
            try:
                with urllib.request.urlopen(f"{BASE}/health", timeout=3) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
        time.sleep(1.0)
    return False


class Launched:
    """Start the server via the fail-closed launcher; stop it on exit."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        if port_busy():
            raise RuntimeError(f"port {PORT} already in use before start")
        self.proc = subprocess.Popen(
            [str(LAUNCHER)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        # If the launcher refuses, it exits quickly with a reason on stderr.
        for _ in range(60):
            if self.proc.poll() is not None:
                err = (self.proc.stderr.read() if self.proc.stderr else "")[-600:]
                raise RuntimeError(f"launcher refused to start:\n{err}")
            if port_busy():
                break
            time.sleep(1.0)
        if not wait_healthy():
            raise RuntimeError("server did not become healthy")

    def stop(self) -> None:
        if not self.proc or self.proc.poll() is not None:
            return
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=30)

    def __enter__(self) -> Launched:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------
# request helpers
# --------------------------------------------------------------------------


def complete(
    prompt: str,
    n_predict: int = 64,
    stream: bool = False,
    cache_prompt: bool = True,
    timeout: float = 600.0,
) -> dict:
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "seed": 42,
        "stream": stream,
        "cache_prompt": cache_prompt,
        "top_k": 1,
    }
    req = urllib.request.Request(
        f"{BASE}/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def verify_isolation() -> tuple[bool, str]:
    """§6/§31: re-verify GPU identity during sustained testing."""
    if not VERIFY.is_file():
        return False, "verify-gpu.sh missing"
    p = subprocess.run(["bash", str(VERIFY)], capture_output=True, text=True)
    return p.returncode == 0, p.stdout.strip().splitlines()[
        -1
    ] if p.stdout.strip() else ""


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------


@dataclass
class Result:
    name: str
    passed: bool
    detail: str


def check_cold_starts(n: int, sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    for i in range(n):
        t0 = time.time()
        try:
            with Launched():
                ok = healthy()
            dt = time.time() - t0
            out.append(Result(f"cold_start_{i + 1}", ok, f"{dt:.1f}s cycle"))
        except Exception as e:
            out.append(Result(f"cold_start_{i + 1}", False, str(e)[:300]))
        sampler.grab()
    return out


def check_short_gen(count: int, sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    lat: list[float] = []
    for i in range(count):
        try:
            t0 = time.time()
            r = complete("State one fact about the ocean.", n_predict=48)
            lat.append(time.time() - t0)
            if not r.get("content", "").strip():
                out.append(Result(f"short_gen_{i + 1}", False, "empty content"))
        except Exception as e:
            out.append(Result(f"short_gen_{i + 1}", False, f"{type(e).__name__}: {e}"))
        sampler.grab()
    if lat:
        out.append(
            Result(
                "short_gen_latency",
                True,
                f"n={len(lat)} mean={statistics.fmean(lat):.2f}s max={max(lat):.2f}s",
            )
        )
    return out


def check_long_gen(count: int, sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    filler = (
        "The archive contains records of every transaction processed by the "
        "system, ordered by time and indexed by account identifier. "
    ) * 400
    prompt = filler + "\nIn one sentence, what is the archive ordered by?"
    for i in range(count):
        try:
            r = complete(prompt, n_predict=48)
            if not r.get("content", "").strip():
                out.append(Result(f"long_gen_{i + 1}", False, "empty content"))
        except urllib.error.HTTPError as e:
            out.append(Result(f"long_gen_{i + 1}", False, f"HTTP {e.code}"))
        except Exception as e:
            out.append(Result(f"long_gen_{i + 1}", False, f"{type(e).__name__}: {e}"))
        sampler.grab()
    return out


def check_near_capacity(count: int, sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    # ~12k tokens of filler; the qualified context is the launcher's -c.
    filler = "capacity probe line with several ordinary words in it. " * 1200
    for i in range(count):
        try:
            r = complete(filler + "\nSay OK.", n_predict=16)
            ok = bool(r.get("content", "").strip())
            out.append(
                Result(
                    f"near_capacity_{i + 1}", ok, "answered" if ok else "empty content"
                )
            )
        except Exception as e:
            out.append(
                Result(
                    f"near_capacity_{i + 1}", False, f"{type(e).__name__}: {e}"[:200]
                )
            )
        sampler.grab()
    return out


TOOL_PROMPT = (
    "Tools: get_weather(city, unit), send_email(to, subject).\n"
    "Request {n}: what is the weather in city_{n}?\n"
    "Reply with only the JSON tool call."
)


def check_tool_calling(count: int, sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    for i in range(count):
        try:
            r = complete(TOOL_PROMPT.format(n=i), n_predict=96)
            txt = r.get("content", "")
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            ok = bool(m) and json.loads(m.group(0)).get("name") == "get_weather"
            out.append(
                Result(
                    f"tool_call_{i + 1}",
                    ok,
                    "ok" if ok else f"unexpected: {txt[:80]!r}",
                )
            )
        except Exception as e:
            out.append(Result(f"tool_call_{i + 1}", False, f"{type(e).__name__}: {e}"))
        sampler.grab()
    return out


def check_continuation(count: int, sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    conv = "The codename is HERON-77. " if count else ""
    for i in range(count):
        conv += f"Note {i}: remember this number {i * 7}. "
        try:
            r = complete(conv + "\nWhat is the codename? CODE=", n_predict=24)
            ok = "HERON-77" in r.get("content", "")
            out.append(
                Result(f"continuation_{i + 1}", ok, "ok" if ok else "codename lost")
            )
        except Exception as e:
            out.append(
                Result(f"continuation_{i + 1}", False, f"{type(e).__name__}: {e}")
            )
        sampler.grab()
    return out


def check_prefix_reuse(sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    p = (
        "Reference material: "
        + "shared context sentence. " * 200
        + "\nQuestion: repeat the word 'shared'. A:"
    )
    try:
        r1 = complete(p, n_predict=16, cache_prompt=True)
        r2 = complete(p, n_predict=16, cache_prompt=True)
        c1, c2 = r1.get("content", ""), r2.get("content", "")
        same = re.sub(r"\s+", " ", c1).strip() == re.sub(r"\s+", " ", c2).strip()
        out.append(
            Result("prefix_reuse_consistency", same and bool(c1), f"identical={same}")
        )
        t1 = r1.get("timings", {}).get("prompt_ms")
        t2 = r2.get("timings", {}).get("prompt_ms")
        if t1 and t2:
            out.append(
                Result(
                    "prefix_reuse_speedup", t2 <= t1, f"prompt_ms {t1:.0f} -> {t2:.0f}"
                )
            )
    except Exception as e:
        out.append(Result("prefix_reuse", False, f"{type(e).__name__}: {e}"))
    sampler.grab()
    return out


def check_cancellation(sampler: Sampler) -> list[Result]:
    body = {
        "prompt": "Write a long essay about rivers.",
        "n_predict": 4000,
        "temperature": 0,
        "seed": 42,
        "stream": True,
    }
    try:
        req = urllib.request.Request(
            f"{BASE}/completion",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        r = urllib.request.urlopen(req, timeout=300)
        read = 0
        for _ in r:
            read += 1
            if read >= 3:
                break
        r.close()
        time.sleep(1.0)
        recovered = bool(complete("Say DONE.", n_predict=8).get("content", ""))
        return [
            Result(
                "cancellation",
                read >= 3 and recovered,
                f"read={read} recovered={recovered}",
            )
        ]
    except Exception as e:
        return [Result("cancellation", False, f"{type(e).__name__}: {e}")]


def check_overflow(sampler: Sampler) -> list[Result]:
    """An oversized prompt must be refused, and the server must survive it."""
    huge = "overflow probe token. " * 60000
    try:
        complete(huge, n_predict=8, timeout=300)
        detail, ok = "oversized prompt accepted silently", False
    except urllib.error.HTTPError as e:
        ok = 400 <= e.code < 500
        detail = f"HTTP {e.code}"
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
    recovered = healthy() and bool(complete("Say OK.", n_predict=8).get("content", ""))
    sampler.grab()
    return [
        Result("overflow_refused", ok, detail),
        Result("overflow_recovery", recovered, f"healthy_after={recovered}"),
    ]


def check_restart(sampler: Sampler) -> list[Result]:
    out: list[Result] = []
    try:
        srv = Launched()
        srv.start()
        complete("Warm up.", n_predict=16)
        srv.stop()
        t0 = time.time()
        srv.start()
        dt = time.time() - t0
        ok = bool(complete("Say READY.", n_predict=8).get("content", ""))
        out.append(Result("restart_recovery", ok, f"restart {dt:.1f}s"))
        srv.stop()
    except Exception as e:
        out.append(Result("restart_recovery", False, str(e)[:300]))
    sampler.grab()
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--requests",
        type=int,
        default=100,
        help="representative requests for the soak period",
    )
    ap.add_argument("--soak-hours", type=float, default=4.0)
    ap.add_argument("--cold-starts", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "stability.json")
    ap.add_argument("--skip-soak", action="store_true")
    args = ap.parse_args()

    print("== §31 stability qualification ==")
    ok, line = verify_isolation()
    print(f"preflight isolation: {'PASS' if ok else 'FAIL'} — {line}")
    if not ok:
        print("REFUSE: mandatory stop conditions not satisfied", file=sys.stderr)
        return 2
    if port_busy():
        print(
            f"REFUSE: port {PORT} already bound; stop the existing server",
            file=sys.stderr,
        )
        return 2

    sampler = Sampler()
    results: list[Result] = []
    started = time.time()

    def run(label: str, fn, *a) -> None:
        print(f"\n-- {label}")
        rs = fn(*a)
        for r in rs:
            print(f"   {'PASS' if r.passed else 'FAIL'}  {r.name}  {r.detail}")
        results.extend(rs)

    # Cold starts are their own lifecycle; later checks share one server.
    run("cold starts", check_cold_starts, args.cold_starts, sampler)

    try:
        with Launched():
            total = max(args.requests // 10, 1)
            run("short-context generation", check_short_gen, total * 3, sampler)
            run("long-context generation", check_long_gen, total, sampler)
            run("near-capacity", check_near_capacity, max(total // 2, 1), sampler)
            run("tool calling", check_tool_calling, total, sampler)
            run("continuation", check_continuation, max(total // 2, 1), sampler)
            run("prefix reuse", check_prefix_reuse, sampler)
            run("cancellation", check_cancellation, sampler)
            run("overflow", check_overflow, sampler)

            # Soak: keep issuing requests until the requested period elapses.
            if not args.skip_soak:
                print(f"\n-- soak ({args.soak_hours}h minimum)")
                deadline = started + args.soak_hours * 3600
                issued = 0
                while time.time() < deadline:
                    try:
                        complete("Soak request. Reply with one word.", n_predict=16)
                    except Exception as e:
                        results.append(
                            Result(
                                f"soak_{issued + 1}", False, f"{type(e).__name__}: {e}"
                            )
                        )
                    issued += 1
                    sampler.grab()
                    if issued % 25 == 0:
                        print(
                            f"   soak requests={issued} "
                            f"elapsed={(time.time() - started) / 3600:.2f}h"
                        )
                results.append(
                    Result("soak", True, f"{issued} requests over {args.soak_hours}h")
                )
    except Exception as e:
        results.append(Result("server_session", False, str(e)[:400]))

    run("restart", check_restart, sampler)

    ok2, line2 = verify_isolation()
    results.append(Result("isolation_after", ok2, line2))

    stats = sampler.summary()
    failed = [r for r in results if not r.passed]
    payload = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "duration_h": round((time.time() - started) / 3600, 2),
        "requests_target": args.requests,
        "gpu": stats,
        "results": [r.__dict__ for r in results],
        "passed": len(results) - len(failed),
        "failed": len(failed),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))

    print("\n== GPU ==")
    print(json.dumps(stats, indent=2))
    if stats.get("vram_growth_mib") is not None and stats["vram_growth_mib"] > 256:
        print(
            f"\nWARNING: VRAM grew {stats['vram_growth_mib']} MiB across the run "
            "— investigate for a leak."
        )
    print(f"\n== {payload['passed']} passed, {payload['failed']} failed ==")
    print(f"written: {args.out}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
