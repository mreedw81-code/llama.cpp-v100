#!/usr/bin/env python3
"""decode-concurrency.py — is batch-1 decode bandwidth-bound or latency-bound?

Spec §20 requires profiling actual runtime execution instead of assuming a
kernel optimisation helps. The measured device numbers so far are:

  * achievable streaming read bandwidth      823.9 GB/s
  * bytes streamed per generated token       2481 MiB  (4 of 32 experts)
  * therefore the DRAM roofline              ~317 tok/s
  * measured decode                           76 tok/s  (24% of roofline)
  * isolated expert gather, real shape        404 GB/s  (49% of roofline)
  * isolated Q8_0 projection, n=1             700 GB/s  (85% of roofline)

The individual kernels are competent, but the composition reaches only a
quarter of DRAM peak. Two explanations remain:

  (a) bandwidth-bound  -> concurrency cannot help; total bytes set the ceiling
  (b) latency/occupancy-bound -> independent work in flight raises aggregate
      throughput almost linearly until DRAM saturates

This script distinguishes them. It serves the model with more than one slot and
issues N simultaneous single-token-stream requests. If aggregate throughput
scales with N, decode is latency-bound: each stream stalls on dependent loads
and cannot fill the memory pipeline alone.

This is a DIAGNOSTIC. The reference and acceptance configuration stays
`--parallel 1`, as §14 mandates; nothing here is a deployment change.

Usage:
    python3 bench/decode-concurrency.py [--slots 4] [--n 128] [--engine DIR]
"""

import argparse
import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "gpt-oss-20b-MXFP4.gguf")
EXPECT_UUID = "GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"

PROMPT = (
    "Write a detailed technical explanation of how a mixture-of-experts "
    "transformer routes tokens to experts, including the router softmax, "
    "the top-k selection, the capacity factor, and the load-balancing "
    "loss. Be thorough."
)


def gpu_index():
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
    raise SystemExit(f"FATAL: target GPU {EXPECT_UUID} not found")


def foreign_procs():
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return [l for l in out.splitlines() if l.strip()]


def post(port, payload, timeout=1800):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(port, proc, deadline_s):
    end = time.time() + deadline_s
    while time.time() < end:
        if proc.poll() is not None:
            raise SystemExit(f"FATAL: server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=5
            ) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, urllib.error.HTTPError, OSError):
            pass
        time.sleep(2)
    raise SystemExit("FATAL: server did not become healthy")


def run_engine(engine, slots, n_predict, port):
    binary = os.path.join(engine, "bin", "llama-server")
    if not os.path.exists(binary):
        raise SystemExit(f"FATAL: no llama-server at {binary}")

    cmd = [
        binary,
        "-m",
        MODEL,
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
        str(slots),
        "-c",
        "4096",
        "-ub",
        "512",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    log = open(f"/tmp/concurrency-{slots}.log", "wb")
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        wait_health(port, proc, 600)
        time.sleep(3)

        # Warm the KV cache and the graph so the first measured token is honest.
        post(
            port,
            {
                "prompt": "hello",
                "n_predict": 4,
                "temperature": 0,
                "cache_prompt": False,
            },
            timeout=600,
        )

        results = {}
        barrier = threading.Barrier(slots + 1)

        def worker(i):
            barrier.wait()
            body = {
                "prompt": PROMPT,
                "n_predict": n_predict,
                "temperature": 0,
                "seed": 42 + i,
                "cache_prompt": False,
            }
            try:
                results[i] = post(port, body)
            except Exception as e:  # noqa: BLE001 - report, do not abort the run
                results[i] = {"error": repr(e)}

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(slots)]
        for t in threads:
            t.start()
        barrier.wait()
        t0 = time.time()
        for t in threads:
            t.join()
        wall = time.time() - t0

        per = []
        total_tok = 0
        for i in range(slots):
            r = results.get(i, {})
            if "error" in r:
                print(f"  slot {i}: ERROR {r['error']}")
                continue
            tm = r.get("timings", {})
            pps = tm.get("predicted_per_second", 0.0)
            cnt = tm.get("predicted_n", 0)
            per.append(pps)
            total_tok += cnt
        return per, total_tok, wall
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        log.close()
        time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--engine", default=os.path.join(ROOT, "llama.cpp", "build-sm70-mmq")
    )
    ap.add_argument("--slots", default="1,2,4,8")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--port", type=int, default=18140)
    args = ap.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECT_UUID:
        raise SystemExit(f"FATAL: CUDA_VISIBLE_DEVICES must be {EXPECT_UUID}")
    if foreign_procs():
        raise SystemExit("FATAL: foreign compute process on GPU — stop and report")

    index = gpu_index()
    print("== decode concurrency probe (spec §20) ==")
    print(f"engine : {args.engine}")
    print(f"gpu    : {EXPECT_UUID} (nvidia-smi index {index})")
    print(f"tokens : {args.n} per stream, temperature 0")
    print("config : -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm none -c 4096 -ub 512")
    print()
    print(f"{'slots':>6s} {'per-stream tok/s':>34s} {'aggregate':>11s} {'scale':>7s}")

    base = None
    rows = []
    for slots in [int(s) for s in args.slots.split(",") if s.strip()]:
        per, total_tok, wall = run_engine(args.engine, slots, args.n, args.port)
        agg = sum(per)
        if base is None:
            base = agg
        scale = agg / base if base else 0.0
        shown = " ".join(f"{p:6.1f}" for p in per) if per else "n/a"
        print(f"{slots:6d} {shown:>34s} {agg:11.1f} {scale:6.2f}x")
        rows.append((slots, agg, scale))

    print()
    print("interpretation:")
    print("  aggregate scaling ~= slots  -> latency/occupancy bound: a single")
    print("                                 token stream cannot fill the memory")
    print("                                 pipeline, independent streams can.")
    print("  aggregate flat              -> bandwidth bound: total bytes per")
    print("                                 token set the ceiling already.")


if __name__ == "__main__":
    main()
