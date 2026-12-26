# H04 — Qwen3.5 device-native hidden-state transport: report

Date: 2026-12-26
Fork: `/home/dev/src/llama.cpp-cmp-hybrid` (base `8d98299`)
Build: `build-sm70-cuda126` (`CMAKE_CUDA_ARCHITECTURES=70-real`), CUDA 12.6
GPU: authorized `GPU-63b23d63-5592-d47b-8c70-d12542def75b` (CMP 100-210, sm_70)

## 1. What was implemented

Device-native MTP hidden-state transport, so the draft context reads the target's
nextn hidden state directly from a device F32 sink tensor instead of a host
`llama_get_embeddings_nextn_ith` + memcpy round trip.

| File | Change |
|---|---|
| `src/models/qwen35.cpp` | `load_arch_hparams`: `h_nextn_sink_ok = true`. MTP graph: when `params.t_embd_h_src && params.h_src_cols` are set, build `inp->h = ggml_get_rows(t_embd_h_src, h_cols)` on device (mirrors `qwen4exp.cpp`); otherwise fall back to a host input tensor. Null-guarded, so a missing sink degrades to the host path instead of the `GGML_ASSERT` in `qwen4exp` (which compiles out in release). |
| `include/llama.h` | `enum llama_mtp_hidden_transport { HOST=0, DEVICE=1, AUTO=2 }`; `mtp_hidden_transport` field appended to `llama_context_params`. |
| `src/llama-cparams.h` | `enum llama_mtp_hidden_transport mtp_hidden_transport = HOST;` |
| `src/llama-context.cpp` | Copy param; gate sink enable on `ctx_type == MTP && model.h_nextn_sink_ok && transport != HOST`; default param init `HOST`. |
| `common/common.h` | `int mtp_hidden_transport = 0;` in `common_params_speculative`. |
| `common/common.cpp` | `cparams.mtp_hidden_transport = (enum llama_mtp_hidden_transport) params.speculative.mtp_hidden_transport;` |
| `common/arg.cpp` | `--mtp-hidden-transport {host,device,auto}` (+ env `LLAMA_ARG_MTP_HIDDEN_TRANSPORT`). |

Default is `host`, so existing runs are unchanged unless the flag is passed.

## 2. Crash root cause (NOT a code defect)

First smoke tests aborted at warmup:

```
E ggml_cuda_compute_forward: GET_ROWS failed
E CUDA error: no kernel image is available for execution on the device
```

It reproduced with `--mtp-hidden-transport host`, with `GGML_CUDA_DISABLE_GRAPHS=1`,
on a plain no-draft server, and on a freshly rebuilt library — i.e. it was
independent of the new code entirely.

Cause: **device index confusion.** `nvidia-smi` enumerates by PCI bus order, while
the CUDA runtime defaults to `CUDA_DEVICE_ORDER=FASTEST_FIRST`. Under the default
order, `CUDA_VISIBLE_DEVICES=2` resolves to the **Quadro P4000 (sm_61)**, not the
authorized CMP 100-210. An `sm_70`-only library then has no image for `sm_61`.

Measured directly:

| selector | resolved CC |
|---|---|
| `CUDA_VISIBLE_DEVICES=0` | sm_70 |
| `CUDA_VISIBLE_DEVICES=1` | sm_70 |
| `CUDA_VISIBLE_DEVICES=2` | **sm_61** |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2` | sm_70 |
| `CUDA_VISIBLE_DEVICES=GPU-63b23d63-...` (UUID) | sm_70 |

Milestone/`cuobjdump` evidence that the binaries themselves were fine:
`libggml-cuda.so.0` contains only `sm_70` cubins and includes both
`k_get_rows_float<float,float>` (`_Z16k_get_rows_floatIff...`) and
`k_get_rows_float_vec<float>`.

**Correct invocation uses the UUID** (unambiguous, immune to ordering):

```
CUDA_VISIBLE_DEVICES=GPU-63b23d63-5592-d47b-8c70-d12542def75b
```

## 3. Correctness

Server reaches `/health` = `{"status":"ok"}`, generates coherent text
(`"The capital of France is"` -> `' Paris.\n...'`), overall draft acceptance 0.875
(7 accepted / 8 generated) on the warm path.

Cross-arm equivalence: both arms produced **bit-identical** draft acceptance on the
same task (243 accepted / 488 generated, 0.49795; mean len 2.99). Device and host
transport therefore make identical token decisions — the device get_rows yields the
same hidden states as the host copy path.

Note: some synthetic repeats show 0 acceptance (rep tasks where the greedy draft
adds nothing); that is expected and identical in both arms.

## 4. Performance (3 reps, median; `-c 32768`, `-ngl 99`, numactl node 0)

| arm | 4K prefill tok/s | 4K decode tok/s | 16K prefill tok/s | 16K decode tok/s |
|---|---|---|---|---|
| device | 338.85 | 33.75 | 404.77 -> 384.45 | 11.83 |
| host | 338.84 | 33.53 | 404.40 -> 384.21 | 11.82 |

Both arms are within noise (<=0.3 tok/s on prefill). This is the expected outcome:
the transport moves `n_embd x n_tokens` floats per decode step (a few hundred KB),
which is negligible against a 4K/15K-token target prefill. The gain, if any, is in
per-step decode latency and is below measurement noise on this GPU. Context:

| metric | host baseline (previous arms) | this run |
|---|---|---|
| 4K prefill | 336.85 tok/s | 338.84 tok/s |

So no regression, and the device path is at parity.

Decode tok/s is highly variable (11-61) because speculative acceptance varies per
prompt; prefill is the stable comparison metric here.

## 5. Reproduction

```
export LD_LIBRARY_PATH=$PWD/build-sm70-cuda126/bin:/home/dev/cuda-12.6/targets/x86_64-linux/lib:/home/dev/cuda-12.6/lib64
export CUDA_VISIBLE_DEVICES=GPU-63b23d63-5592-d47b-8c70-d12542def75b
numactl --cpunodebind=0 --membind=0 build-sm70-cuda126/bin/llama-server \
  -m /home/dev/models/Qwen3.5-9B-Q4_K_M.gguf \
  --model-draft /home/dev/models/Qwen3.5-9B-MTP-ONLY-Q4_K_M.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.75 \
  --mtp-hidden-transport device \
  -ngl 99 --port 18097 --host 127.0.0.1 -c 32768 --no-webui
```

Benchmark harness: `/tmp/mtp_transport_bench.py <label>`.

## 6. Status

- `--mtp-hidden-transport {host,device,auto}` implemented, default `host`.
- Device path verified correct and numerically equivalent to host.
- Gate verified: host arm skips `enable_h_nextn_sink` entirely, so the legacy path
  is preserved.
- No prefill/decode gain measurable on the CMP 100-210; the transport is a
  per-step overhead reduction only. Feature is available but not a perf win here.
- GPU left clean (authorized card back to 1 MiB; other agent's card untouched).
