import json
import urllib.request


def get(path):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8181" + path, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except Exception as exc:  # noqa: BLE001
        return getattr(exc, "code", type(exc).__name__), None


status, desc = get("/v1/deployment")
print("=== /v1/deployment ===", status)
if isinstance(desc, dict):
    for key in ("host_id", "model_id", "engine", "stale", "pid", "upstream"):
        print(f"  {key}: {desc.get(key)!r}")

status, body = get("/v1/host/gpus")
print("=== /v1/host/gpus ===", status)
if isinstance(body, dict):
    print("  host_id:", body.get("host_id"))
    gpus = body.get("gpus") or []
    print("  count:", len(gpus))
    for gpu in gpus:
        print(
            "   ",
            gpu.get("index"),
            gpu.get("name"),
            "total=", gpu.get("memory_total_mib"),
            "used=", gpu.get("memory_used_mib"),
            "util=", gpu.get("utilization_percent"),
        )
else:
    print("  body:", body)
