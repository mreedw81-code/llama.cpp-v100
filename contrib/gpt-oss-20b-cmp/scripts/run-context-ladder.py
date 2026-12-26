#!/usr/bin/env python3
"""run-context-ladder.py — spec §13 context ladder, measured not assumed.

Walks the context ladder upward with the mandatory Q8_0/Q8_0 + flash-attn
configuration and records, for each size:

  * whether the engine actually allocates that KV cache (a real launch, not a
    promise),
  * peak resident VRAM while the server holds the cache,
  * short-prompt prefill and decode throughput at that context size,
  * a *fill* test that pushes a prompt of approximately (ctx - 64) tokens
    through the model, which is the only way to prove that the full window is
    usable rather than merely allocated.

Why a server and not llama-cli: in this revision llama-cli writes its timings to
/dev/tty, so a redirected run yields no numbers at all. The previous bash
harness grepped for those timings, found nothing, and still recorded every size
as "OK" with n/a throughput and a 1 MiB VRAM reading. That was a false result.
llama-server returns timings as JSON on /completion, so the numbers here are
read directly from the engine.

Spec: §13, §23 (>= 16,384 mandatory, >= 32,768 primary), §28.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "gpt-oss-20b-MXFP4.gguf")
EXPECT_UUID = "GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"
LADDER = [8192, 16384, 32768, 49152, 65536, 98304, 131072]
COMMON = [
    "-ngl",
    "99",
    "-fa",
    "on",
    "-ctk",
    "q8_0",
    "-ctv",
    "q8_0",
    "-sm",
    "none",
    "--parallel",
    "1",
]

FILL_TEXT = (
    "The mixture of experts layer routes each token to a subset of experts and "
    "combines their outputs with the router weights. "
)


def gpu_index() -> str:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for line in out.strip().splitlines():
        idx, uuid = [p.strip() for p in line.split(",")]
        if uuid == EXPECT_UUID:
            return idx
    raise SystemExit("FATAL: authorized target GPU not found — mandatory stop.")


def vram_used(index: str) -> int:
    out = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            index,
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return int(out)


def foreign_procs() -> list[str]:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return [l for l in out.splitlines() if EXPECT_UUID in l]


def post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(port: int, proc: subprocess.Popen, deadline: float) -> str | None:
    """Return None on success, or the failure reason."""
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            return f"server exited ({proc.returncode})"
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return None
        except urllib.error.HTTPError as e:
            if e.code == 503:
                pass  # still loading
            else:
                return f"health HTTP {e.code}"
        except Exception:
            pass
        time.sleep(1.0)
    return "health timeout"


def tokenize(port: int, text: str) -> int:
    try:
        r = post(f"http://127.0.0.1:{port}/tokenize", {"content": text}, timeout=120)
        return len(r.get("tokens", []))
    except Exception:
        return len(text) // 4


def build_fill_prompt(port: int, target_tokens: int) -> str:
    """Grow the repeated text until it tokenizes close to target_tokens."""
    reps = max(1, target_tokens // 24)
    best = FILL_TEXT * reps
    for _ in range(6):
        n = tokenize(port, best)
        if n == 0:
            break
        if abs(n - target_tokens) <= max(16, target_tokens // 100):
            break
        scale = target_tokens / n
        reps = max(1, int(reps * scale))
        best = FILL_TEXT * reps
    return best


def run_size(build: str, ctx: int, port: int, index: str, timeout: float) -> dict:
    row = {
        "ctx": ctx,
        "load": "FAIL",
        "pp": None,
        "tg": None,
        "vram": None,
        "fill": "not attempted",
        "why": "",
    }
    server = os.path.join(build, "bin", "llama-server")
    log = f"/tmp/ladder-ctx{ctx}.log"
    cmd = [
        server,
        "-m",
        MODEL,
        *COMMON,
        "-c",
        str(ctx),
        "-ub",
        "512",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    with open(log, "wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        why = wait_health(port, proc, time.time() + timeout)
        if why:
            row["why"] = why
            tail = subprocess.run(
                ["tail", "-n", "40", log], capture_output=True, text=True
            ).stdout
            for line in tail.splitlines():
                low = line.lower()
                if (
                    "out of memory" in low
                    or "failed to allocate" in low
                    or "cuda error" in low
                    or "error" in low
                ):
                    row["why"] = line.strip()[:120]
            return row

        row["load"] = "OK"
        time.sleep(2.0)  # let the allocator settle before sampling
        row["vram"] = vram_used(index)

        # (1) throughput at this context: 512-token prompt, 64-token decode.
        prompt = build_fill_prompt(port, 512)
        r = post(
            f"http://127.0.0.1:{port}/completion",
            {
                "prompt": prompt,
                "n_predict": 64,
                "temperature": 0,
                "seed": 42,
                "cache_prompt": False,
            },
            timeout=900,
        )
        t = r.get("timings", {})
        row["pp"] = round(t.get("prompt_per_second", 0.0), 2)
        row["tg"] = round(t.get("predicted_per_second", 0.0), 2)
        row["n_prompt"] = t.get("prompt_n")

        # (2) fill test: does the whole window actually work end to end?
        fill = build_fill_prompt(port, ctx - 64)
        try:
            fr = post(
                f"http://127.0.0.1:{port}/completion",
                {
                    "prompt": fill,
                    "n_predict": 8,
                    "temperature": 0,
                    "seed": 42,
                    "cache_prompt": False,
                },
                timeout=1800,
            )
            ft = fr.get("timings", {})
            n_prompt = ft.get("prompt_n", 0)
            n_pred = ft.get("predicted_n", 0)
            if n_prompt and n_pred:
                row["fill"] = (
                    f"OK {n_prompt}+{n_pred} tok "
                    f"pp={round(ft.get('prompt_per_second', 0.0), 1)}"
                )
            else:
                row["fill"] = "no timings"
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:160]
            row["fill"] = f"HTTP {e.code} {body}"
        except Exception as e:
            row["fill"] = f"error {type(e).__name__}"
        return row
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=30)
        for _ in range(30):
            if not foreign_procs():
                break
            time.sleep(2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "build", nargs="?", default=os.path.join(ROOT, "llama.cpp", "build-sm70-mmq")
    )
    ap.add_argument(
        "out", nargs="?", default=os.path.join(ROOT, "reports", "context-ladder.txt")
    )
    ap.add_argument("--port", type=int, default=18130)
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument(
        "--ladder", default=None, help="comma-separated context sizes override"
    )
    args = ap.parse_args()

    ladder = [int(x) for x in args.ladder.split(",")] if args.ladder else LADDER

    if not os.path.exists(os.path.join(args.build, "bin", "llama-server")):
        print(f"FATAL: no llama-server in {args.build}", file=sys.stderr)
        return 1
    index = gpu_index()
    busy = foreign_procs()
    if busy:
        print(
            "FATAL: target GPU already has compute processes — "
            "refusing to measure:\n  " + "\n  ".join(busy),
            file=sys.stderr,
        )
        return 1

    print(
        f"== context ladder (spec §13) ==\nbuild : {args.build}\n"
        f"gpu   : {EXPECT_UUID} (nvidia-smi index {index})\nout   : {args.out}"
    )

    rows = []
    for ctx in ladder:
        print(f"  ctx={ctx:<7} ", end="", flush=True)
        row = run_size(args.build, ctx, args.port, index, args.timeout)
        rows.append(row)
        if row["load"] != "OK":
            print(f"FAIL  {row['why']}")
        else:
            print(
                f"OK    pp={row['pp']} tg={row['tg']} "
                f"vram={row['vram']}MiB fill={row['fill']}"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("# Context ladder — spec §13 (measured via llama-server)\n")
        fh.write(f"# generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        fh.write(f"# host: {os.uname().nodename}   gpu: {EXPECT_UUID}\n")
        fh.write(f"# engine: {args.build}\n")
        fh.write(
            "# config: -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm none "
            "--parallel 1 -ub 512\n"
        )
        fh.write(
            "# pp/tg measured with a ~512-token prompt and 64 generated "
            "tokens, temperature 0.\n"
        )
        fh.write(
            "# fill = end-to-end request whose prompt is ~(ctx-64) tokens; "
            "this is the usable-window proof.\n\n"
        )
        fh.write(
            "| ctx | load | pp512 tok/s | tg64 tok/s | resident VRAM MiB | fill test |\n"
        )
        fh.write("|---|---|---|---|---|---|\n")
        for r in rows:
            pp = "-" if r["pp"] is None else r["pp"]
            tg = "-" if r["tg"] is None else r["tg"]
            vr = "?" if r["vram"] is None else r["vram"]
            extra = r["why"] if r["load"] != "OK" else r["fill"]
            fh.write(f"| {r['ctx']} | {r['load']} | {pp} | {tg} | {vr} | {extra} |\n")

    ok = [r["ctx"] for r in rows if r["load"] == "OK"]
    filled = [
        r["ctx"] for r in rows if r["load"] == "OK" and r["fill"].startswith("OK")
    ]
    fh = open(args.out, "a")
    fh.write("\n## Verdict\n\n")
    fh.write(f"- allocated: {', '.join(map(str, ok)) or 'none'}\n")
    fh.write(
        f"- full-window request succeeded: {', '.join(map(str, filled)) or 'none'}\n"
    )
    usable = max(filled) if filled else 0
    fh.write(f"- maximum usable context: **{usable}**\n")
    fh.write(f"- §23 mandatory floor 16,384: {'PASS' if usable >= 16384 else 'FAIL'}\n")
    fh.write(f"- §23 primary target 32,768: {'PASS' if usable >= 32768 else 'FAIL'}\n")
    fh.write(f"- extended 65,536: {'PASS' if usable >= 65536 else 'shortfall'}\n")
    fh.close()

    print(f"\n== ladder written to {args.out} ==")
    print(f"maximum usable context: {usable}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
