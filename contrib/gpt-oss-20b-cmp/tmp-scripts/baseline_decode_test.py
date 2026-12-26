import json, time, urllib.request

def chat(prompt, max_tokens=128, temp=0.0):
    body = {"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":temp,"seed":42}
    req = urllib.request.Request("http://127.0.0.1:18097/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    usage = resp.get("usage", {})
    return dt, usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0)

# historical protocol: 128 generated tokens decode measurement
results = []
for i in range(3):
    dt, comp, prompt = chat("Write a short poem about CUDA kernels.", max_tokens=128)
    rate = comp / dt if dt > 0 else 0
    results.append((dt, comp, rate))
    print(f"run{i}: wall={dt:.2f}s completion={comp} rate={rate:.2f} tok/s prompt={prompt}")
