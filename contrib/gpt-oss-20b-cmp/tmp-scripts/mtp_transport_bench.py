import json, sys, time, urllib.request, random, statistics

BASE = "http://127.0.0.1:18097/v1/completions"
label = sys.argv[1] if len(sys.argv) > 1 else "arm"
words = ["kernel", "cache", "tensor", "warp", "smem", "mmq", "dp4a", "volta", "prefill", "decode"]


def mk(n, seed):
    random.seed(seed)
    return " ".join(random.choice(words) for _ in range(n))


def bench(prompt, decode_tokens=512):
    body = {"prompt": prompt, "max_tokens": decode_tokens, "temperature": 0, "seed": 42, "stream": False}
    req = urllib.request.Request(BASE, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    u = resp.get("usage", {})
    tm = resp.get("timings", {}) or {}
    return u.get("prompt_tokens", 0), u.get("completion_tokens", 0), dt, tm


for name, nwords in (("4k", 2754), ("16k", 10000)):
    prefill, decode, acc = [], [], []
    for i in range(3):
        p = mk(nwords, 3000 + i)
        pt, ct, dt, tm = bench(p, 384)
        pm, pd = tm.get("prompt_ms"), tm.get("predicted_ms")
        prefill.append(pt / (pm / 1000) if pm else 0)
        decode.append(ct / (pd / 1000) if pd else 0)
        print(f"  {name} rep{i}: prompt_tok={pt} prefill_tps={prefill[-1]:.2f} decode_tps={decode[-1]:.1f}")
    print(f"{label} {name}: prefill_median={round(statistics.median(prefill),2)} decode_median={round(statistics.median(decode),2)}")
