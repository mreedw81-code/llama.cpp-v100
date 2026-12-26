"""Probe C4140 local ports for model server and sidecar surfaces."""
import json
import urllib.request

PORTS = (8081, 8083, 8000, 4100, 8181)
PATHS = ("/v1/models", "/v1/deployment", "/v1/host/gpus")

for port in PORTS:
    for path in PATHS:
        url = "http://127.0.0.1:%d%s" % (port, path)
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                body = resp.read(200).decode("utf-8", "replace")
                body = " ".join(body.split())
                print("%-6d %-16s %s %s" % (port, path, resp.status, body))
        except Exception as exc:  # noqa: BLE001 - probe tool
            code = getattr(exc, "code", None)
            print("%-6d %-16s ERR %s %s" % (port, path, type(exc).__name__, code or exc))
