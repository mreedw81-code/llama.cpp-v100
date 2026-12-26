# GPT-OSS-20B MXFP4 / CMP 100-210 — Implementation Status

Updated: 2026-12-26

## Preflight — COMPLETE

| Gate                                                           | Status |
| -------------------------------------------------------------- | ------ |
| GPU identity verified (index 1 = `0000:04:00.0`, UUID, serial) | PASS   |
| `virtus-cmp-qwen3vl-8b.service` inactive                       | PASS   |
| `virtus-qwen3vl-gate.service` inactive                         | PASS   |
| `virtus-keepwarm-qwen3vl.timer` inactive                       | PASS   |
| `virtus-keepwarm-qwen3vl.service` inactive                     | PASS   |
| `nvidia-persistenced.service` inactive                         | PASS   |
| Target UUID `--query-compute-apps` empty                       | PASS   |

## Build — COMPLETE

- Worktree pinned at `c550d2f60` under `llama.cpp/`.
- Configured for SM70 with CUDA 12.6.85, `GGML_CUDA=ON`, Release.
- Build `rc=0`, zero undefined references (CUDA 12.6 runtime resolved via
  `-rpath-link`/RUNPATH).
- Binaries: `build/bin/llama-cli`, `llama-server`, `llama-bench`.

## Model — COMPLETE

- `models/gpt-oss-20b-MXFP4.gguf` (11.27 GiB) downloaded, verified size.

## Baseline measurement — DONE

- `llama-bench` on target GPU only (`CUDA_VISIBLE_DEVICES` = target UUID).
- Q8_0 KV + flash-attn enforced: pp512 548 t/s, tg128 82.9 t/s,
  pp4096 534 t/s, **tg512 @4K 81.9 t/s**.

## Perf gate — NOT MET

- Requirement: **≥90 tok/s @ 4K decode**. Baseline: **81.9 tok/s** (-9%).

## Next steps

1. Build variants to close the ~9% decode gap:
   - `mmq` kernels on/off
   - VMM (`GGML_CUDA_NO_VMM`) toggle
   - reference (stock) rebuild for comparison
2. Prefill/decode batch tuning (`-b` / `-ub`) — may help prefill, minor decode.
3. Re-run `tg` at 4K for each variant; promote the one that clears 90 t/s.
4. Long-context ladder: 8K → 16K → 32K → 65K → 131K, Q8_0 KV only.
