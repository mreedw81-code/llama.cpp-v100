# GPT-OSS-20B MXFP4 on Locked CMP 100-210 — Hardware Baseline

Captured: 2026-12-26
Host: `dev-Precision-Tower-7910`

## Target GPU (the only device used)

| Field                     | Value                                      |
| ------------------------- | ------------------------------------------ |
| Name                      | NVIDIA CMP 100-210                         |
| BDF                       | `00000000:04:00.0` (`0000:04:00.0`)        |
| UUID                      | `GPU-01f138bb-3413-fd91-10c9-b91001ac6d70` |
| Serial                    | `0322018090135`                            |
| Compute cap.              | 7.0 (Volta / SM70)                         |
| VRAM total                | 16384 MiB                                  |
| Driver                    | 580.178.04                                 |
| CUDA_VISIBLE_DEVICES gate | UUID above → exposed as **CUDA0** only     |

`llama-bench --list-devices` with that UUID exported shows exactly one device:
`CUDA0: NVIDIA CMP 100-210 (16144 MiB, 15872 MiB free)`.

## Toolchain (as built)

| Component    | Value                                                                                                       |
| ------------ | ----------------------------------------------------------------------------------------------------------- |
| CUDA toolkit | **12.6.3 / 12.6.85** at `/home/dev/cuda-12.6` (SM70-capable)                                                |
| llama.cpp    | `c550d2f60bde72df19fcef1fef627895095b8ba8` (tag `b11096`)                                                   |
| Worktree     | `/home/dev/src/gpt-oss-20b-cmp/llama.cpp`                                                                   |
| Build        | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON -DGGML_NATIVE=OFF` |
| Runtime libs | `libcudart.so.12`, `libcublas.so.12` → `/home/dev/cuda-12.6/lib64` (RUNPATH baked)                          |
| CMake / GCC  | 3.28.3 / 13.3.0                                                                                             |

### Deviations from the assignment

- **CUDA 12.9.86 is not installed on this host.** Only CUDA 13.0 (`/usr/local/cuda`,
  `/usr/local/cuda-13.0`) and CUDA 12.6.3 (`/home/dev/cuda-12.6`, installer
  `cuda_12.6.3_linux.run`) are present. CUDA 13 **dropped SM70**, so it cannot
  target this GPU. Build uses **CUDA 12.6.85**, the newest installed toolkit that
  still supports Volta. Recorded here as a known deviation.
- `LLAMA_USE_PREBUILT_UI=OFF` and `LLAMA_BUILD_UI=OFF`: the bundled web-UI asset
  bundle was partial and its hash-name validation aborted the `ALL` target. The
  UI is irrelevant to benchmarking; server runs with an empty UI table.

## Model

| Field  | Value                                |
| ------ | ------------------------------------ |
| Repo   | `ggml-org/gpt-oss-20b-GGUF`          |
| File   | `gpt-oss-20b-MXFP4.gguf` (11.27 GiB) |
| Params | 20.91 B (MoE, MXFP4)                 |
| Path   | `models/gpt-oss-20b-MXFP4.gguf`      |

## Baseline results (Q8_0 KV, flash-attn on, 1 GPU)

Mandatory runtime flags: `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none`.

| Test   | tok/s | Notes                       |
| ------ | ----: | --------------------------- |
| pp512  | 548.0 | prefill                     |
| tg128  |  82.9 | decode @ short ctx          |
| pp4096 | 534.2 | prefill @ 4K                |
| tg512  |  81.9 | **decode @ 4K — perf gate** |

**Perf gate (≥90 tok/s @ 4K decode): NOT MET at baseline — 81.9 tok/s (-9%).**
Candidate levers for the build-variant experiments: MMQ kernels, VMM toggle,
and prefill/decode batch tuning.
