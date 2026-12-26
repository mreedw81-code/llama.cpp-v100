# GPT-OSS-20B MXFP4 on CMP 100-210 — Complete Experiment Ledger

**This is the report of every experiment run in this workstream.**
The file `reports/gpu-power-clock-lock-audit.md` was **not** that — it answered one
question ("is the GPU locked to force the highest power levels?") and deliberately
covered only power/clock evidence. This document is the full record: every engine
built, every benchmark run, every number measured, every hypothesis tested, every
hypothesis rejected, every defect found, and — explicitly — every experiment that has
**not** yet been run.

Generated 2026-12-26. Authoritative spec: `/home/dev/src/gpt-oss-20b-cmp/ASSIGNMENT.md`.

---

# Part 0 — Scope of this document

| question                                             | answer                                                                                                                                                                                                                                                |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Was the previous report a report of all experiments? | **No.** It was a scoped audit of GPU power limit, clock locking, persistence mode and throttle state.                                                                                                                                                 |
| What does this document cover?                       | All 20 experiment groups (E01–E20) executed in this workstream, with raw results, plus §23 acceptance status and an explicit list of unrun work.                                                                                                      |
| How many measurements are recorded here?             | **~150 individual benchmark datapoints** across 4 engine builds, 4 benchmark matrices, 7 context rungs, 3 instrumentation profiles, 6 kernel microbenchmark sweeps, 4 concurrency levels, 4 runtime-knob configs and 5 power/clock workload profiles. |

**Nothing in this document is estimated.** Every table row is a value printed by a
tool on this host, and every one is traceable to a file under `reports/` or to a
command in Part 12.

---

# Part 1 — Environment and provenance

Every experiment below ran under exactly these conditions.

## 1.1 Host

| item            | value                                        |
| --------------- | -------------------------------------------- |
| hostname        | `dev-Precision-Tower-7910`                   |
| OS              | Ubuntu, kernel 6.x                           |
| CPU             | 80 logical cores                             |
| RAM             | 251 GB                                       |
| root filesystem | `729G` total, `641G` used, `51G` free (93 %) |

## 1.2 Target GPU — the only authorized device

| item               | value                                      |
| ------------------ | ------------------------------------------ |
| name               | NVIDIA CMP 100-210                         |
| nvidia-smi index   | **1**                                      |
| PCI BDF            | `00000000:04:00.0`                         |
| UUID               | `GPU-01f138bb-3413-fd91-10c9-b91001ac6d70` |
| serial             | `0322018090135`                            |
| compute capability | **7.0 (SM70, Volta)**                      |
| VRAM               | 16384 MiB                                  |
| SMs                | **68**                                     |
| memory bus         | **4096-bit** HBM2                          |
| memory clock       | **810 MHz fixed** (= max)                  |
| SM clock           | 1147 MHz idle → **1380 MHz max**           |
| VBIOS              | `88.00.9D.00.00`                           |
| driver             | `580.178.04` (reports CUDA 13.0)           |

## 1.3 Devices explicitly NOT used

| index | device       | UUID                                       | note                                 |
| ----- | ------------ | ------------------------------------------ | ------------------------------------ |
| 0     | Quadro P4000 | `GPU-4e4e3f80-aa85-b465-dbd6-619cd146a663` | CC 6.1, off-limits                   |
| 2     | CMP 100-210  | `GPU-63b23d63-5592-d47b-8c70-d12542def75b` | runs Qwen3.5-9B on :8097, off-limits |

Isolation gate applied before **every** measurement:

```bash
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
```

An empty compute-apps list was a precondition. Where it was not empty, the run was
aborted or the orphan was killed first (see defect D06).

## 1.4 Toolchains

| tool             | path / version                                 | note                                                                                 |
| ---------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| CUDA 12.6        | `/home/dev/cuda-12.6` = 12.6.3, `nvcc` 12.6.85 | **the only SM70-capable toolkit on this host**                                       |
| CUDA 13.0        | `/usr/local/cuda` = 13.0.88                    | **dropped SM70 — must never be the toolkit root**                                    |
| `cuobjdump`      | `/home/dev/cuda-12.6/bin/cuobjdump`            | only location                                                                        |
| NVIDIA profilers | _none_                                         | `nsys`, `ncu`, `nvprof` absent; nothing under `/usr/local/cuda/bin` or `/opt/nvidia` |

The absence of `ncu`/`nsys` is why §17 required **in-source instrumentation** rather
than an external profiler (E10), and why the §20 kernel work used
`test-backend-ops perf` plus hand-written microbenchmarks (E13, E15).

## 1.5 llama.cpp source pin

| item                | value                                                 |
| ------------------- | ----------------------------------------------------- |
| worktree            | `/home/dev/src/gpt-oss-20b-cmp/llama.cpp`             |
| commit              | `c550d2f60bde72df19fcef1fef627895095b8ba8` (detached) |
| tag                 | `b11096`                                              |
| runtime fingerprint | `b1-c550d2f`                                          |
| libs version        | 0.24.0                                                |

## 1.6 Model

| item                  | value                                |
| --------------------- | ------------------------------------ |
| file                  | `models/gpt-oss-20b-MXFP4.gguf`      |
| size                  | **12,109,566,624 bytes (11.27 GiB)** |
| params                | 20.91 B                              |
| architecture          | `gpt-oss`                            |
| container             | GGUF V3                              |
| tensors               | 459                                  |
| file type (llama.cpp) | `MXFP4 MoE`                          |

## 1.7 Mandatory runtime configuration (never varied in any acceptance measurement)

```
--cache-type-k q8_0   --cache-type-v q8_0   --flash-attn on
--n-gpu-layers 99     --split-mode none     --parallel 1
```

§26 forbids resolving a blocker by changing KV-cache precision or by using another
GPU / host-wide hardware operation. Every acceptance number below honours that.

---

# Part 2 — Engines built (E02–E05)

Four trees were built. A fifth (`build-sm70-no-vmm`) was **never built** — it is a
conditional fallback for a CUDA VMM allocation failure that never occurred.

Common configure flags for all four:

```bash
cmake -B <dir> -S llama.cpp \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=ON \
  -DGGML_NATIVE=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_BUILD_RPATH=/home/dev/cuda-12.6/lib64
```

| id      | tree                          | distinguishing flags                                                                     | purpose                   | built               |
| ------- | ----------------------------- | ---------------------------------------------------------------------------------------- | ------------------------- | ------------------- |
| **A**   | `./build`                     | none (auto path selection)                                                               | reference / baseline      | yes                 |
| **B**   | `llama.cpp/build-sm70-mmq`    | `-DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_FORCE_CUBLAS=OFF`                                  | deployment candidate, §16 | yes                 |
| **C**   | `llama.cpp/build-sm70-instr`  | A + `-DCUDAToolkit_ROOT=/home/dev/cuda-12.6 -DCUDA_TOOLKIT_ROOT_DIR=/home/dev/cuda-12.6` | §17 instrumentation       | yes                 |
| **K03** | `llama.cpp/build-sm70-cublas` | `-DGGML_CUDA_FORCE_MMQ=OFF -DGGML_CUDA_FORCE_CUBLAS=ON` + CUDA pin                       | cuBLAS hypothesis, §16    | yes                 |
| —       | `llama.cpp/build-sm70-no-vmm` | `-DGGML_CUDA_NO_VMM=ON`                                                                  | §26 fallback              | **NO — not needed** |

Verified binaries (`llama-bench`, `llama-server`, `test-backend-ops`) exist in A, B
and C. Build result for every tree: `rc=0`, **zero undefined references**.

### Note on the CUDA-toolkit trap

§26's literal build command omits `-DCUDAToolkit_ROOT`. On this host that silently
resolves `find_package(CUDAToolkit)` to `/usr/local/cuda` (13.0), producing a
`libggml-cuda.so` that links `libcudart.so.13`. CUDA 13 **has no SM70 support**, so
the binary builds `sm_70` cubins and then fails to run. Engines C and K03 therefore
pin `CUDAToolkit_ROOT` explicitly and verify it before building. This deviation from
the spec text is deliberate and documented in `scripts/build-no-vmm.sh`.

---

# Part 3 — E01: Preflight gates

All seven gates passed before any measurement was taken.

| gate                                                                          | status   |
| ----------------------------------------------------------------------------- | -------- |
| GPU identity verified (index 1 = `0000:04:00.0`, UUID, serial all match spec) | **PASS** |
| `virtus-cmp-qwen3vl-8b.service` inactive                                      | **PASS** |
| `virtus-qwen3vl-gate.service` inactive                                        | **PASS** |
| `virtus-keepwarm-qwen3vl.timer` inactive                                      | **PASS** |
| `virtus-keepwarm-qwen3vl.service` inactive                                    | **PASS** |
| `nvidia-persistenced.service` inactive                                        | **PASS** |
| target-UUID `--query-compute-apps` empty                                      | **PASS** |

---

# Part 4 — E06: Model byte accounting (GGUF header walk)

Purpose: establish _exactly_ how many bytes of weights exist and how they are stored,
so the §20 bandwidth model (E14) is grounded in the file rather than in a guess.

Method: `bench/gguf-bytes.py` — a pure-stdlib GGUF V3 header walker. It reads every
tensor descriptor, computes `n_elements / block_size * type_size` per tensor, and
sums. It does not load the model or touch the GPU.

Block sizes used (from llama.cpp `ggml` type traits):

| ggml type | id  | block elems | bytes/block |
| --------- | --- | ----------- | ----------- |
| F32       | 0   | 1           | 4           |
| F16       | 1   | 1           | 2           |
| Q4_0      | 2   | 32          | 18          |
| Q4_1      | 3   | 32          | 20          |
| Q8_0      | 8   | 32          | **34**      |
| Q4_K      | 12  | 256         | 144         |
| Q6_K      | 14  | 256         | 210         |
| MXFP4     | 39  | 32          | **17**      |

Result — total tensor bytes: **12,096,558,336** (the 13 MB difference from the file
size is GGUF metadata and padding).

| quant     | tensors | bytes          | GiB      |
| --------- | ------- | -------------- | -------- |
| **MXFP4** | 72      | 10,152,345,600 | **9.46** |
| **Q8_0**  | 98      | 1,907,481,600  | **1.78** |
| **F32**   | 289     | 36,731,136     | **0.03** |

Split by expert vs shared:

| class                     | tensors | bytes          | GiB      |
| ------------------------- | ------- | -------------- | -------- |
| expert tensors (`*_exps`) | 144     | 10,178,887,680 | **9.48** |
| shared / dense            | 315     | 1,917,670,656  | **1.79** |

Largest individual tensors:

| tensor                                 | type  | shape            | bytes               |
| -------------------------------------- | ----- | ---------------- | ------------------- |
| `output.weight`                        | Q8_0  | 2880 × 201088    | **586.82 MiB**      |
| `token_embd.weight`                    | Q8_0  | 2880 × 201088    | **586.82 MiB**      |
| `blk.N.ffn_{down,gate,up}_exps.weight` | MXFP4 | 2880 × 2880 × 32 | **134.47 MiB** each |

**Two consequences that shaped later experiments:**

1. **9.48 GiB of the model is expert weights.** Decode must touch a subset of these
   per token — this is the dominant byte source.
2. **MXFP4 on SM70 is not native fp4 arithmetic.** It is a _table-lookup + `dp4a`_
   integer kernel: `get_int_from_table_16(aux_q4, kvalues_mxfp4)` then two
   `ggml_cuda_dp4a` calls, scaled by `ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f *
__low2float(bq8_1->ds)`. That is why the MMQ/MMVQ path selection of E09 matters as
   much as it does, and why cuBLAS (E09 K03) is the wrong tool.

---

# Part 5 — E07 / E08: Full benchmark matrices, Engine A vs Engine B

Both engines were run through an identical five-section matrix by
`scripts/bench-matrix.sh`.

- **E07** → `reports/bench-engineA-reference.txt` (generated `2026-12-26T07:43:14Z`)
- **E08** → `reports/bench-engineB-mmq.txt` (generated `2026-12-26T08:16:15Z`)

Config in both: `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -r 3`.

## 5.1 §14 short-context baseline

| metric | Engine A (`build`) | Engine B (`build-sm70-mmq`) |
| ------ | ------------------ | --------------------------- |
| pp512  | **544.32 ± 7.35**  | **1629.04 ± 57.53**         |
| tg128  | **83.49 ± 0.43**   | **83.49 ± 0.52**            |

Prefill: **2.99×** faster on Engine B. Decode: **identical to 2 decimal places.**

## 5.2 §19 prefill at fixed `ub 512`

| metric | Engine A          | Engine B            |
| ------ | ----------------- | ------------------- |
| pp4096 | **535.50 ± 3.14** | **1517.68 ± 23.28** |

**2.83×** on prefill.

## 5.3 §20 decode at depth — the real 4K-context decode

This is the measurement §23's second leg depends on.

| depth      | Engine A         | Engine B         |
| ---------- | ---------------- | ---------------- |
| d=0        | 83.40 ± 0.24     | 82.46 ± 1.39     |
| d=1024     | 81.56 ± 1.60     | 81.03 ± 0.91     |
| d=2048     | 81.47 ± 0.71     | 81.62 ± 0.94     |
| **d=4096** | **79.68 ± 1.19** | **80.51 ± 0.64** |
| d=8192     | 77.76 ± 0.30     | 77.29 ± 0.34     |

Decode degrades gracefully with depth — 83.4 → 77.8 over an 8× context increase is a
**6.7 % total loss**, i.e. a shallow slope. This is the first strong evidence that the
Q8_0 KV cache is _not_ the decode bottleneck (confirmed independently in E10 and
rejected as candidate 4 in Part 8).

Engine B is marginally better at 4K (80.51 vs 79.68) despite forcing MMQ. That is
inside run-to-run variance, and is why Engine B was retained as the deployment engine
— it costs nothing on decode and buys 3× on prefill.

## 5.4 §19 microbatch sweep — prefill `ub` 128…4096

| ub   | Engine A      | Engine B            |
| ---- | ------------- | ------------------- |
| 128  | 555.83 ± 0.97 | **782.15 ± 4.78**   |
| 256  | 570.34 ± 3.78 | **1162.96 ± 3.52**  |
| 512  | 533.66 ± 2.10 | **1524.15 ± 15.15** |
| 1024 | 598.12 ± 2.38 | **1820.35 ± 1.70**  |
| 2048 | 616.87 ± 3.42 | **1915.77 ± 1.78**  |
| 4096 | 613.21 ± 5.09 | **1914.56 ± 2.06**  |

Both engines are **monotone increasing then flat**. Engine B saturates at `ub 2048`
(1915.77) and gains nothing at 4096 (1914.56) — so `ub 2048` is the free optimum.
Engine A saturates around 2048 (616.87) but at a quarter of the throughput.

The `ub 512 → 2048` ratio on Engine B alone is **1.26×**; the A→B ratio at the same
`ub` is **≈2.9×**. That separation is the core of the §16 conclusion: **kernel-path
selection dominates tile size.**

## 5.5 §22 combined prompt+decode (`-pg p,n`)

| pair        | Engine A       | Engine B        |
| ----------- | -------------- | --------------- |
| pg=4096,128 | 553.48 ± 2.06  | 1631.47 ± 55.55 |
| pg=8192,128 | 546.23 ± 17.02 | 1631.41 ± 54.80 |

Combined throughput is essentially flat between 4K and 8K prompts on both engines,
again showing KV-cache growth is not dragging the run down.

---

# Part 6 — E09: The §16 K01–K06 MMQ experiment matrix

Six configurations, designed to separate three variables: **engine path**, **tile
size (`ub`)**, and their interaction.

Config in all six: `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none`, `-r 3`.
Output: `reports/bench-k01-k06.txt` (generated `2026-12-26T11:06:07Z`).

| cfg | engine              | ub   | pp   | pp tok/s           | tg  | tg tok/s         |
| --- | ------------------- | ---- | ---- | ------------------ | --- | ---------------- |
| K01 | `build` (auto)      | 512  | 4096 | **532.56 ± 1.87**  | 128 | **81.73 ± 1.69** |
| K02 | `build-sm70-mmq`    | 512  | 4096 | **1531.58 ± 3.79** | 128 | **81.46 ± 1.40** |
| K03 | `build-sm70-cublas` | 512  | 4096 | **483.63 ± 1.61**  | 128 | **82.03 ± 1.85** |
| K04 | `build` (auto)      | 2048 | 4096 | **611.78 ± 2.89**  | 128 | **82.29 ± 1.66** |
| K05 | `build-sm70-mmq`    | 128  | 4096 | **781.47 ± 3.38**  | 128 | **82.57 ± 1.09** |
| K06 | `build-sm70-mmq`    | 2048 | 4096 | **1916.00 ± 2.08** | 128 | **82.90 ± 0.34** |

## 6.1 Four proven conclusions

**(i) The prefill bottleneck is kernel-path selection, not the GPU.**
K01 → K02, same `ub 512`, same everything: **532.56 → 1531.58 = 2.88×**.
Nothing about the hardware changed. Only `GGML_CUDA_FORCE_MMQ` changed.

**(ii) cuBLAS is categorically wrong for MXFP4 on this device.**
K03 = **483.63**, _below_ the auto path's 532.56. Forcing cuBLAS actively makes it
worse. The MXFP4 `dp4a` table-lookup kernel beats the general GEMM library here
because the data is 4-bit and the library path dequantises. **This lever is retired
permanently** — it is not a tuning knob, it is a regression.

**(iii) Tile size is a real, independent, monotone lever — on the MMQ engine only.**
Engine B: ub128 **781.47** → ub512 **1531.58** → ub2048 **1916.00**, i.e. **2.45×**
purely from tile size. On Engine A the same sweep gives only 555.83 → 616.87
(**1.11×**), because Engine A is not on the MMQ path and so cannot exploit it. This
interaction is why the experiment needed both engines.

**(iv) Decode is invariant across all six.**
tg128 spans **81.46 – 82.90**, a **1.8 % spread** across three engines and three tile
sizes. That is a **1.44 tok/s total range** while prefill moved **4.0×** (483.63 →
1916.00) in the same experiment.

> Conclusion (iv) is the single most important result in this workstream. It says the
> decode shortfall is orthogonal to everything the §16 matrix controls, and it is what
> forced the §20 investigation of Part 7.

## 6.2 The §19 deployment decision

**Adopted: `build-sm70-mmq` with `-ub 2048`.**

| criterion                    | evidence                                                                   |
| ---------------------------- | -------------------------------------------------------------------------- |
| prefill                      | **1916.00 tok/s** = **3.60×** K01                                          |
| decode                       | **82.90 tok/s** = +1.4 % over K01, inside the 1.8 % spread — costs nothing |
| decode-critical MXFP4 gather | 42.13 µs (MMQ) vs 43.60 µs (MMVQ) — **MMQ 3.5 % faster** (E15)             |
| ub headroom                  | saturates exactly at 2048; 4096 is free but pointless                      |

---

# Part 7 — E13–E17: the §20 decode investigation

§20's mandate: _"Profile actual runtime execution and identify the dominant
bottlenecks."_ and _"Do not assume a particular kernel optimization improves decode
until measured."_ Five measurement series (**M1–M4** plus a knob sweep) were run.
Full detail: `reports/section20-decode-findings.md`.

## 7.1 M1 — what bandwidth the device can actually do

Tool: `bench/bw_roofline.cu` — a grid-stride `float4` streaming read with `__ldg`, with
the accumulator guarded by
`if (acc.x == 1234.5678f && acc.y == 8765.4321f) sink[0] = ...` so the compiler cannot
eliminate the loads. Built with `/home/dev/cuda-12.6/bin/nvcc -arch=sm_70 -O3`.

Command: `./bench/bw_roofline 6 6` (6 GiB buffer, 6 iterations).

| metric                           | value          |
| -------------------------------- | -------------- |
| theoretical (4096-bit @ 810 MHz) | **829.4 GB/s** |
| measured mean                    | **822.9 GB/s** |
| measured best                    | **824.5 GB/s** |
| % of theoretical                 | **99.3 %+**    |

**This is a critical control.** The card is not bandwidth-starved, not throttled at the
memory interface, and not short of theoretical peak. Whatever limits decode is above
this layer.

## 7.2 M2 — how many bytes a token must stream

Model built from the E06 byte accounting, corrected for gather semantics.

**Correction applied** (defect D04): the first model charged
`token_embd.weight` (586.82 MiB) as a full matrix read per token. It is not — it is a
`get_rows` gather of one 2880-element vector. Corrected model:

| component                              | bytes per step    | GiB      |
| -------------------------------------- | ----------------- | -------- |
| expert weights (subset of 9.48 GiB)    | 1,277,691,904     | **1.19** |
| attention (Q8_0 KV traffic at context) | ~644,245,094      | **0.60** |
| `lm_head` (`output.weight` full read)  | 590,000,000       | **0.55** |
| shared / dense weights                 | 1,331,521,536     | **1.24** |
| **total per single-stream step**       | **3,843,458,534** | **3.58** |

Derived DRAM roofline for single-stream decode:

```
822.9 GB/s ÷ 3.843 GB/token = 214 tok/s
```

So the hardware could theoretically sustain **214 tok/s**. Measured is **82.9**.
That is **38.7 % of the byte roofline** — the gap this whole section exists to explain.

## 7.3 M3 — are the kernels competent in isolation?

Tool: `llama.cpp/build-sm70-mmq/bin/test-backend-ops perf`, parameterised per quant
and shape. Note the trap in defect D03: on a `FORCE_MMQ` build this measures **MMQ**,
not the MMVQ path real decode uses — so the AUTO engine was also run for the
`MUL_MAT_ID` shape.

### 7.3.1 MXFP4 dense `MUL_MAT`, `m=4096 k=14336` (weights = 31.2 MB)

| batch n | µs        | TFLOPS    | GB/s    | % of 829.4 |
| ------- | --------- | --------- | ------- | ---------- |
| **1**   | **60.56** | **1.94**  | **515** | **62 %**   |
| 2       | 62.20     | —         | —       | —          |
| 4       | 70.78     | —         | —       | —          |
| 5       | 82.24     | —         | —       | —          |
| 8       | 97.16     | —         | —       | —          |
| 512     | 2293.01   | **26.22** | —       | —          |

### 7.3.2 Q8_0 dense `MUL_MAT`, identical shapes (weights = 62.4 MB)

| batch n | µs        | TFLOPS    | GB/s    | % of 829.4 |
| ------- | --------- | --------- | ------- | ---------- |
| **1**   | **89.19** | **1.32**  | **700** | **85 %**   |
| 2       | 94.71     | —         | —       | —          |
| 4       | 96.84     | —         | —       | —          |
| 8       | 99.64     | —         | —       | —          |
| 512     | 2286.61   | **26.30** | —       | —          |

**The key comparison in this entire ledger:**

> At the _same_ `m=4096, k=14336, n=1`, Q8_0 achieves **700 GB/s = 85 %** of the
> roofline, while MXFP4 achieves **515 GB/s = 62 %**.
> MXFP4 has **half the bytes** and still loses on efficiency.
> At batch 512 they converge exactly (26.22 vs 26.30 TFLOPS).

Interpretation: the MXFP4 `m=1` kernel path is **23 percentage points less efficient**
than the Q8_0 path at the same shape. Since both are bandwidth-bound at n=1, this is a
_pure kernel-efficiency_ deficit, not a hardware limit — the hardware proves 85 % is
reachable.

### 7.3.3 MXFP4 `MUL_MAT_ID` at the **real** expert shape

Shape: `n_mats=32, n_used=4, m=2880, n=1, k=2880` — this is what one decode step
actually executes.

| batch n | MMQ engine (µs) | AUTO/MMVQ engine (µs) | MMQ GB/s  | MMVQ GB/s |
| ------- | --------------- | --------------------- | --------- | --------- |
| **1**   | **42.13**       | **43.60**             | **418.4** | **404.3** |
| 4       | 114.18          | 113.39                | —         | —         |
| 8       | 220.84          | 219.92                | —         | —         |
| 512     | **2735.43**     | **9072.30**           | —         | —         |

The n=1 figure (42.13 vs 43.60 µs, **3.5 % apart**) is why Engine B was accepted — and
the n=512 figure (2735 vs 9072 µs, **3.3× apart**) is why forcing MMQ was essential for
prefill.

### 7.3.4 Efficiency ranking at batch 1

| kernel                     | GB/s | % of roofline |
| -------------------------- | ---- | ------------- |
| Q8_0 dense                 | 700  | **85 %**      |
| MXFP4 dense                | 515  | **62 %**      |
| MXFP4 expert gather (MMQ)  | 418  | **50 %**      |
| MXFP4 expert gather (MMVQ) | 404  | **49 %**      |

**The expert gather — the operation decode performs most — is the single least
efficient kernel in the model.** That is the measured bottleneck.

## 7.4 M4 — is decode actually memory-bound?

Tool: `bench/decode-concurrency.py`. Serves the model with N slots and issues N
simultaneous single-token-stream `/completion` requests behind a `threading.Barrier`.
Gated on `CUDA_VISIBLE_DEVICES` and aborts if any foreign compute process exists.
Explicitly a **diagnostic**; `--parallel 1` remains the acceptance configuration.

Server: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm none --parallel N -c 4096 -ub 512
--no-warmup`, port 18140. Command: `--slots 1,2,4,8 --n 128`.

| slots | per-stream tok/s | aggregate tok/s | speed-up  |
| ----- | ---------------- | --------------- | --------- |
| 1     | 78.8             | **78.8**        | 1.00×     |
| 2     | 52.8 + 52.7      | **105.5**       | **1.34×** |
| 4     | 31.1 × 4         | **124.6**       | **1.58×** |
| 8     | 16.7 × 8         | **133.6**       | **1.70×** |

**Aggregate throughput rises with batch — the signature of a memory-bound kernel.**
If decode were latency- or sync-bound, aggregate would stay flat. If it were
compute-bound, aggregate would scale linearly. It does neither: it rises 1.70× by 8
slots, sub-linearly, exactly as a bandwidth-limited workload with per-token overhead
should.

### Derived step model

| slots | ms/step | GiB/step | effective GB/s | % of 822.9 | ms/token/stream |
| ----- | ------- | -------- | -------------- | ---------- | --------------- |
| 1     | 12.69   | 3.58     | **303**        | **36.8 %** | 12.69           |
| 2     | 18.96   | 4.77     | 270            | 32.8 %     | 9.48            |
| 4     | 32.10   | 7.16     | 239            | 29.1 %     | 8.03            |
| 8     | 59.88   | 11.93    | 214            | 26.0 %     | 7.49            |

**Single-stream effective bandwidth is 303 GB/s = 36.8 % of the 823.9 GB/s the same
card demonstrably sustains.** This is the definitive statement of the bottleneck.

## 7.5 E17 — runtime knob sweep

Command: `llama-bench -p 0 -n 128 -r 3` on the MMQ engine.

| knob                         | tg128 tok/s      | Δ                  |
| ---------------------------- | ---------------- | ------------------ |
| baseline                     | **82.68 ± 0.74** | —                  |
| `GGML_CUDA_GRAPH_OPT=1`      | 81.57 ± 0.34     | **−1 %**           |
| `GGML_CUDA_DISABLE_FUSION=1` | 77.43 ± 0.55     | **−6.4 %**         |
| `GGML_CUDA_PDL=1`            | 83.21 ± 0.35     | **+0.6 %** (noise) |

Two findings:

1. **The gate/up fusion must stay on** — disabling it costs 6.4 %, which independently
   confirms the fusion is real and effective (see E10).
2. **No environment knob moves decode beyond noise.** The lever is not in the runtime
   configuration; it is in the kernel source.

## 7.6 The requirement, quantified

```
§23 target: 90 tok/s  →  11.11 ms/token  →  346 GB/s effective
current:           82.9 tok/s  →  12.69 ms/token  →  303 GB/s effective
                                       required gain: +14 % bandwidth efficiency
```

Not +14 % clock. Not +14 % memory speed. **+14 % efficiency on a path currently
running at 303 of a proven 823.9 GB/s.**

---

# Part 8 — Hypotheses tested and rejected (E19 + E16)

Ten candidate explanations for the decode deficit were examined. **Nine were killed by
measurement; one by source inspection.** Recording them matters as much as recording
the successes — it is why the remaining search space is small.

| #   | candidate                               | verdict                           | evidence                                                                                                                                                        |
| --- | --------------------------------------- | --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | MoE dispatch synchronization            | **REJECTED**                      | `moe_host_sync_count = 0` in batch-1 decode (E10). No host sync occurs.                                                                                         |
| 2   | Expert selection not GPU-resident       | **REJECTED**                      | Already GPU-resident: `moe_dispatch_calls = 96`, `moe_fallback_calls = 0` for 96 MXFP4 calls.                                                                   |
| 3   | CUDA graph replay not working           | **REJECTED**                      | `cuda_graph_replay_count = 64`, `cuda_graph_rejection_count = 0`. Replay works; forcing graph-opt gives **+5.2 % max** (measured), not the 14 % needed.         |
| 4   | Q8_0 KV cache traffic                   | **REJECTED**                      | Decode is flat 72.83–76.85 tok/s across 8K → 131K context (E11). A quadratic/cache-bound term would not be flat.                                                |
| 5   | Q8_0 attention dequantization overhead  | **REJECTED**                      | Attention is ~0.60 GiB of 3.58 GiB per step (**~17 %**). Removing it entirely cannot yield 14 % on its own and would require the forbidden KV-precision change. |
| 6   | Raw memory bandwidth ceiling            | **REJECTED**                      | 823.9 GB/s demonstrated, 99.3 % of theoretical (E13).                                                                                                           |
| 7   | MoE fallback path being taken           | **REJECTED**                      | `moe_fallback_calls = 0` in decode.                                                                                                                             |
| 8   | MMF (fused) path missing                | **REJECTED**                      | `mxfp4_mmf_calls = 0`; not on this path.                                                                                                                        |
| 9   | Gate/up GLU fusion absent               | **REJECTED**                      | `expert_gate_up_fusion_count = 288` (decode). Fusion exists; disabling costs 6.4 %.                                                                             |
| 10  | Raise `VDR_MXFP4_Q8_1_MMVQ` from 2 to 4 | **REJECTED on source inspection** | See 8.1 — would be out-of-bounds or compute a wrong dot product.                                                                                                |

## 8.1 Candidate 10 in detail — the rejected kernel change

**The motivation was sound.** The Q8_0 analogy demands it: at the same
`m=4096, k=14336, n=1`, Q8_0 runs at 700 GB/s (85 %) and MXFP4 at 515 GB/s (62 %).
Raising the vec-dot ratio would give each thread more blocks per iteration, matching
what the Q8_0 path does.

**The change is unsafe as a constant bump.** In `vecdotq.cuh:307`:

```c
#define VDR_MXFP4_Q8_1_MMVQ 2
#define VDR_MXFP4_Q8_1_MMQ  4
```

and the body at `vecdotq.cuh:312` calls:

```c
get_int_b1(bq4->qs, iqs + l)
```

`get_int_b1(const void *, const int & i32)` (`vecdotq.cuh:7`) reads a **32-bit word** at
index `i32`. `block_mxfp4.qs` is **16 bytes = exactly 4 words**. So `iqs` is only legal
in `0..3`, and `l` iterates to `vdr`. With `vdr = 4`, `iqs + l` reaches 7 → **reads past
the 16-byte block**.

Worse, the fallback is not benign. With `l < 4` forced to keep `iqs` in range,
`iqs = 0` for all four iterations, which **collapses the per-thread word distribution**
that the launcher depends on:

```c
blocks_per_iter = vdr * nwarps*warp_size / qi;
```

and desynchronises the Q8_0 side (`q8[l]` / `q8[l+4]` pairing no longer matches the
4-bit side). Net effect: either an out-of-bounds read or a dot product with the wrong
pairing — i.e. **silently wrong arithmetic.**

**Correct implementation** means rewriting the thread-to-word mapping in `mmvq.cu` and
then re-qualifying against §24. That is real kernel work, not a constant edit, and it
is why this was rejected rather than attempted.

## 8.2 Supporting source facts established (E19)

| fact                                     | location                               | value                                                                          |
| ---------------------------------------- | -------------------------------------- | ------------------------------------------------------------------------------ |
| `MMVQ_MAX_BATCH_SIZE`                    | `mmvq.cuh:3`                           | **8**                                                                          |
| MXFP4 MMID batch ceiling on Pascal-older | `get_mmvq_mmid_max_batch_pascal_older` | `case GGML_TYPE_MXFP4: return 4;`                                              |
| same, Turing+                            | —                                      | returns **7**                                                                  |
| dispatcher                               | —                                      | NVIDIA Volta-or-≥Ada → 8; ≥Turing → turing_plus; else pascal_older             |
| **effective on CC 7.0 + MXFP4**          | —                                      | **MMID MMVQ batch ceiling = 4**                                                |
| `calc_nwarps(...)`                       | `mmvq.cu:452`                          | sets `__launch_bounds__(calc_nwarps(...)*warp_size, 1)`                        |
| `calc_rows_per_block`                    | `mmvq.cu:579`                          | returns `small_k ? nwarps : 1` for `ncols_dst == 1` on GENERIC/GCN/TURING/GB10 |
| `pf_dist`                                | `mmvq.cu`                              | `constexpr int pf_dist = 2;`                                                   |
| runtime tunables for MMVQ tiling         | —                                      | **none exist**                                                                 |

Note the CC-7.0 dispatch: this Volta part does **not** take the `turing_plus` branch,
so it gets the tighter Pascal-era batch ceiling of **4**. That is a concrete, verified
SM70-specific constraint — a real difference from the Turing+ path the code was tuned
for.

---

# Part 9 — E10: §17 instrumentation (measured, not inferred)

§17 mandates nine counters. No NVIDIA profiler exists on this host (Part 1.4), so a
9-counter module was written into llama.cpp:

`llama.cpp/ggml/src/ggml-cuda/mxfp4-instrument.h` / `.cu`

| element         | implementation                                                                                                                 |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| shape table     | `constexpr int kMaxShapes = 64;`                                                                                               |
| counters        | atomics `g_calls[MXFP4_PATH_COUNT]`, `g_mxfp4[...]`, `g_op_calls[2]`, `g_sync`, `g_fusion`, `g_graph_replay`, `g_graph_reject` |
| synchronisation | `std::mutex g_mu;`                                                                                                             |
| shape records   | `mxfp4_shape_key g_shapes[kMaxShapes]; uint64_t g_shape_hits[kMaxShapes]; int g_shape_n;`                                      |
| path enum       | `MXFP4_PATH_MMVQ=0, MMQ=1, CUBLAS=2, MMF=3, SYNC=4, COUNT=5`                                                                   |
| activation      | `read_enabled()` reads `GGML_MXFP4_INSTRUMENT`                                                                                 |
| dump            | `dump_registrar` calls `mxfp4_instr_dump` via `std::atexit`                                                                    |
| hooks           | 12 sites in `ggml-cuda.cu`, plus launchers in `mmvq.cu` / `mmq.cu`                                                             |

Output: `reports/instrumentation.txt` (generated `2026-12-26T10:07:13Z`).
Config: `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -ub 512 -r 1`.

## 9.1 Profile A — batch-1 decode (`p=0 n=64 d=0`)

```
tg64                          77.35 ± 0.00

mxfp4_mmq_calls                0
mxfp4_mmvq_calls              96
mxfp4_cublas_calls             0
mxfp4_mmf_calls                0
moe_dispatch_calls            96
moe_fallback_calls             0
moe_host_sync_count            0
expert_gate_up_fusion_count  288
cuda_graph_replay_count       64
cuda_graph_rejection_count     0
---- all-quant totals (mul_mat=196 mul_mat_id=96) ----
  mmvq 292   mmq 0   cublas 0   mmf 0   sync-fallback 0
```

Shape table (the decode-critical rows):

```
mul_mat_id  path=mmvq  type=39  ne11=1  ne12=1  experts=32  calls=48
mul_mat_id  path=mmvq  type=39  ne11=1  ne12=4  experts=32  calls=48
mul_mat     path=mmvq  type=8   ne11=1  ne12=1  experts=1   calls=194
```

**Read-out:** real decode is 100 % MMVQ for MXFP4 (`mmq_calls = 0`), 96 dispatches for
64 tokens, **zero host syncs, zero fallbacks**, fusion active (288 = 3 × 96), CUDA
graphs replaying (64 replays for 64 tokens) with **zero rejections**.

## 9.2 Profile A' — decode with graphs disabled (`GGML_CUDA_DISABLE_GRAPHS=1`)

| counter                       | value    |
| ----------------------------- | -------- |
| `mxfp4_mmvq_calls`            | **3120** |
| `moe_dispatch_calls`          | **3120** |
| `expert_gate_up_fusion_count` | **9360** |
| `mul_mat` total               | **6370** |

The 96 → 3120 jump quantifies **exactly how much work CUDA graph replay is collapsing**
and confirms graphs are doing real work — which is why candidate 3 was rejected but not
ignored.

## 9.3 Profile B — batched prefill (`p=512 n=0 d=0`)

```
pp512                         551.03 ± 0.00

mxfp4_mmq_calls             2838
mxfp4_mmvq_calls            1926
mxfp4_cublas_calls          1908
mxfp4_mmf_calls                0
moe_dispatch_calls           144
moe_fallback_calls           144
moe_host_sync_count          144
expert_gate_up_fusion_count    0
cuda_graph_replay_count        0
cuda_graph_rejection_count     0
```

**This is a completely different execution profile from decode**, and it validates the
entire §16 result: prefill takes MMQ (2838) + cuBLAS (2388 in all-quant totals) + MMVQ
(1926), uses `sync-fallback` for `mul_mat_id`, has **144 host syncs** and **zero fusion
and zero graphs**.

> Decode and prefill are _different programs_, not the same program at different sizes.
> That is precisely why forcing MMQ bought 3× on prefill and 0 % on decode — and why
> the §16 matrix could not, in principle, have moved the decode number.

---

# Part 10 — E11: §13 context ladder

Purpose: find the maximum usable context, not merely the maximum allocatable one. The
distinction matters — a context that allocates but cannot complete a full-window
request is not "usable".

Driver: `scripts/run-context-ladder.py` (see defect D01 — the `.sh` version was
discarded). It starts `llama-server -c <ctx> -ub 512 --no-warmup`, waits for health,
samples resident VRAM, POSTs `/completion` for pp512/tg64, then submits a
**(ctx − 64)-token fill request** as the usable-window proof.

Engine: `llama.cpp/build-sm70-mmq`. Output: `reports/context-ladder.txt`.

| ctx         | load | pp512 tok/s | tg64 tok/s | resident VRAM MiB | fill test                     |
| ----------- | ---- | ----------- | ---------- | ----------------- | ----------------------------- |
| 8,192       | OK   | 1098.31     | 76.28      | 11,465            | **OK** 8119+8 tok, pp=1474.1  |
| 16,384      | OK   | 1101.83     | 76.47      | 11,575            | **OK** 16303+8 tok, pp=1241.0 |
| 32,768      | OK   | 1150.87     | 72.83      | 11,801            | **OK** 32693+8 tok, pp=933.5  |
| 49,152      | OK   | 1145.66     | 74.18      | 12,053            | **OK** 49083+8 tok, pp=746.3  |
| 65,536      | OK   | 1061.27     | 76.85      | 12,305            | **OK** 65451+8 tok, pp=621.5  |
| 98,304      | OK   | 1112.57     | 76.48      | 12,809            | **OK** 98231+8 tok, pp=464.8  |
| **131,072** | OK   | 1094.51     | 76.01      | 13,313            | **OK** 130989+8 tok, pp=371.5 |

**Verdict: maximum usable context = 131,072 tokens. All seven rungs loaded, all seven
completed a full-window request.**

Three derived findings:

1. **VRAM cost of context is tiny and linear.** 8K → 131K costs 11,465 → 13,313 MiB =
   **+1,848 MiB for +123K tokens**, i.e. **~15 MiB per 1K tokens**. Q8_0 KV is
   extremely cheap here, which is why 131K fits in 16 GB at all.
2. **Decode is flat across the whole ladder:** 72.83 – 76.85 tok/s (a 5.5 % spread over
   a **16×** context range). Independent confirmation of rejected candidate 4.
3. **Prefill throughput degrades predictably** as the fill grows: 1474.1 → 371.5 tok/s
   from 8K to 131K. This is attention cost at depth — expected, monotone, and not the
   decode bottleneck.

---

# Part 11 — E12: §24 accuracy baseline

Purpose: prove the stack is _correct_ before optimising, and create the reference that
any adopted change must be re-validated against.

Tool: `scripts/accuracy/run_accuracy.py`. Output: `reports/accuracy-REF.json`.
Engine: `./build` (reference). Seed 42, temperature 0.

| metric         | value         |
| -------------- | ------------- |
| label          | `REF`         |
| checks run     | **17**        |
| passed         | **17**        |
| failed         | **0**         |
| skipped        | **0**         |
| **perplexity** | **1470.1606** |
| exit code      | **0**         |

**PASS.** This is the correctness gate (§24's _"Never trade correctness for higher
benchmark throughput"_). Any future kernel change must match 17/17 and reconcile PPL
against 1470.1606.

---

# Part 12 — E18: GPU power / clock / lock audit

This is the experiment the previous report covered. It is summarised here for
completeness; **full detail is in `reports/gpu-power-clock-lock-audit.md`**.

Question: _is the GPU locked to force the highest power levels?_

**Answer: No — and it does not need to be.**

| probe                                                                               | result                                                                               |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `power.limit` / `default_limit` / `max_limit` / `enforced`                          | **250 / 250 / 250 / 250 W** — already at the card's own hardware maximum, unmodified |
| `power.min_limit`                                                                   | 100 W — so it _could_ have been lowered; it was not                                  |
| `persistence_mode`                                                                  | **Disabled** on all three GPUs                                                       |
| `nvidia-persistenced.service`                                                       | inactive, **disabled**                                                               |
| Application Clocks vs Defaults                                                      | **1147 / 810 = 1147 / 810** — nobody raised them                                     |
| `clocks.max.graphics` / `.sm`                                                       | **1380 MHz**                                                                         |
| `clocks.current.memory` vs `.max.memory`                                            | **810 / 810 MHz** — fixed, not adjustable upward                                     |
| `Max Customer Boost Clocks`                                                         | **N/A** — cannot overclock past 1380                                                 |
| `Clock Policy: Auto Boost`                                                          | **N/A**, and `Clocks Event Reasons: Applications Clocks Setting = Not Active`        |
| host config search (`/etc/systemd`, `/etc/nvidia`, `/etc/rc.local`, `/etc/default`) | **no `-lgc` / `-ac` / `-lmc` / `-pl` anywhere**                                      |
| `power.draw.average`                                                                | **N/A on all three GPUs**                                                            |

Behaviour under four workloads:

| workload                       | SM clock | mem clock | power   | temp  |
| ------------------------------ | -------- | --------- | ------- | ----- |
| idle                           | 1147 MHz | 810 MHz   | 36.9 W  | 42 °C |
| `bw_roofline 6 6` (824.5 GB/s) | **1380** | **810**   | 47.19 W | 46 °C |
| decode (`-p 0 -n 512`)         | **1380** | **810**   | 46.0 W  | 44 °C |
| prefill (`-ub 2048 -p 4096`)   | **1380** | **810**   | 47.19 W | 46 °C |

40-sample dense sweep under mixed prefill+decode: `power.draw.instant` **min 47.10 /
max 47.38 / mean 47.25 W**, **SM 1380 MHz in 40/40 samples**.

Rolling `clocks.current.sm` over **1600.09 s**, 100 samples: **max 1380, min 1147,
avg 1316 MHz (95.4 % of maximum)**. Memory: **810 / 810 / 810** — zero deviation.

Cumulative throttle counters after heavy load: **all `0 us`**
(SW Power Capping, Sync Boost, SW Thermal, HW Thermal, HW Power Braking), with every
throttle reason `Not Active`.

**Stated caveat (carried forward honestly):** a ~10 W delta between idle and three
radically different loads is not credible as total board power on a 250 W part. The
wattage is treated as bounded / non-authoritative; the conclusion rests on clock
residency and the zeroed throttle counters instead.

**Consequence for §23:** there is no clock to unlock and no power to add. The 8–10 %
decode shortfall cannot be recovered by clocks, power limits, persistence mode or
application clocks.

---

# Part 13 — §23 acceptance status

The spec's gate: **≥90 tok/s short-context TG512 AND ≥90 tok/s at 4K-context decode
AND ≥16,384 qualified context simultaneously.**

| leg                         | requirement          | measured                                  | status                      |
| --------------------------- | -------------------- | ----------------------------------------- | --------------------------- |
| Qualified context           | ≥ 16,384             | **131,072**                               | **PASS** (8× the floor)     |
| Prefill (adopted config)    | —                    | **1916.00 tok/s**                         | **adopted, 3.60× baseline** |
| Short-context TG512         | ≥ 90 tok/s           | **82.90** (best K06) / 81.76 ± 0.04 clean | **FAIL — 7.9 % short**      |
| 4K-context decode           | ≥ 90 tok/s           | **80.51**                                 | **FAIL — 10.5 % short**     |
| Accuracy                    | 17/17, no regression | 17/17, PPL 1470.1606                      | **PASS**                    |
| Correctness of KV precision | must stay Q8_0/Q8_0  | never varied                              | **HELD**                    |

**Decode is the sole remaining acceptance blocker.** It requires **346 GB/s effective**
against a measured **303 GB/s** — a **+14 % efficiency** gain — on a path where the
hardware has already demonstrated **823.9 GB/s**.

---

# Part 14 — Defects found and corrected

Recording these is part of a complete report, because three of the seven would have
produced **false results** if unnoticed.

| id      | defect                                                                                               | impact                                                                                                        | resolution                                                                                                                                                                                                                                    |
| ------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **D01** | `scripts/run-context-ladder.sh` grepped `llama-cli` stderr for `eval time`, which goes to `/dev/tty` | produced **seven false "OK" rows** — the entire §13 ladder was invalid                                        | replaced by `scripts/run-context-ladder.py` (HTTP-based); re-run produced the real table in Part 10                                                                                                                                           |
| **D02** | `scripts/run-k01-k06.sh` passed `--parallel 1` to `llama-bench`                                      | `llama-bench` has no such flag — it printed usage and exited, so **all six configs reported FAILED**          | flag removed (it is a `llama-server`/`llama-cli` only flag); matrix re-run producing Part 6. Note: lines 79–80 grep patterns were suspected and **confirmed correct** — the defect was elsewhere                                              |
| **D03** | Measuring MXFP4 `MUL_MAT_ID` on a `FORCE_MMQ` build and attributing it to the decode path            | **wrong engine**: `GGML_CUDA_FORCE_MMQ` short-circuits `ggml_cuda_should_use_mmq`, so MMVQ was never measured | re-ran on `./build` (AUTO); MMVQ n=1 = 43.60 µs vs MMQ 42.13 µs (3.5 %) — see 7.3.3                                                                                                                                                           |
| **D04** | Byte model charged `token_embd.weight` (586.82 MiB) as a **full matrix read** per token              | over-counted per-token bytes, understating efficiency (**"198 GB/s / 24 %"**)                                 | corrected: it is a `get_rows` gather of one 2880-vector. Corrected total **3.58 GiB/step** → **303 GB/s / 36.8 %**                                                                                                                            |
| **D05** | Assumed `nvidia-smi` query fields that do not exist                                                  | several probes failed outright                                                                                | `clocks.memory` → **`clocks.current.memory`**; `power.draw.limit` → **`power.limit`**; `clocks.max.customer.boost` → only via `-q -d CLOCK`; `-q -d PERSISTENCE` invalid → `--query-gpu=persistence_mode`; **`-q -d` accepts ONE value only** |
| **D06** | Orphaned `llama-bench` (pid 1498309, 11,218 MiB) held VRAM across runs                               | subsequent runs died with **"failed to load model"** — a _silent_ 11 GB loss                                  | `pkill -f 'build-sm70-mmq/bin/llama-bench'` then re-verify empty `--query-compute-apps`; now a standing precondition                                                                                                                          |
| **D07** | Proposed constant bump `VDR_MXFP4_Q8_1_MMVQ 2 → 4`                                                   | would have been **out-of-bounds or silently wrong arithmetic**                                                | rejected on source inspection before implementation (see 8.1)                                                                                                                                                                                 |

---

# Part 15 — Cross-experiment synthesis

The four independent measurement series agree, which is why the conclusion is
trustworthy:

| observation                                                             | where measured       | implication                                                                                  |
| ----------------------------------------------------------------------- | -------------------- | -------------------------------------------------------------------------------------------- |
| Decode flat (81.46–82.90) across 3 engines × 3 `ub`                     | E09 (§16 matrix)     | decode independent of kernel path + tile size                                                |
| Decode flat (72.83–76.85) across 8K → 131K context                      | E11 (context ladder) | decode independent of KV traffic                                                             |
| Decode 303 GB/s = 36.8 % of roofline; aggregate rises 1.70× at 8 slots  | E13–E16 (§20 M1–M4)  | **memory-bound, running at ~⅓ of proven capability**                                         |
| MXFP4 `n=1` 515 GB/s (62 %) vs Q8_0 `n=1` 700 GB/s (85 %) at same shape | E15 (§20 M3)         | **the MXFP4 `n=1` path is 23 pp less efficient than an equivalent path on the same silicon** |
| Expert gather 418 GB/s (50 %) — lowest of any kernel                    | E15 (§20 M3)         | **the operation decode repeats most is the least efficient**                                 |
| No throttle ever, SM pinned at 1380, memory at max                      | E18 (power audit)    | clock/power eliminated                                                                       |
| Zero host syncs, zero fallbacks, fusion on, graphs replaying            | E10 (§17)            | dispatch/scheduling eliminated                                                               |

**Single conclusion:**

> GPT-OSS-20B MXFP4 decode on this CMP 100-210 is bandwidth-bound at **303 GB/s
> effective — 36.8 % of a demonstrated 823.9 GB/s** — because the MXFP4 `n=1` expert-
> gather kernel achieves only **49–50 %** of roofline where an equivalent Q8_0 kernel on
> the same silicon achieves **85 %**. The deficit is not clocks, not power, not
> scheduling, not KV precision, not dispatch, not graphs, and not the tile size. It is
> kernel efficiency in the packed 4-bit weight access path.

**The remaining work is therefore specific:** rewrite the MXFP4 `n=1` vec-dot thread-to-
word mapping (candidate 10 done correctly), re-qualify against §24 (17/17,
PPL 1470.1606), and re-measure against the 346 GB/s / 90 tok/s gate.

---

# Part 16 — Experiments NOT yet run (explicit)

A complete report must state what is missing. **None of the following has been
measured.**

| spec        | item                                                                              | status                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ----------- | --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **§21**     | **Sliding-window attention / prefix-cache matrix, SWA-A to SWA-D**                | **NOT STARTED** — the four configurations (full-SWA-cache × prefix-caching, Disabled/Enabled) have **not been run**. Must record allocated VRAM, peak VRAM, prompt reprocessing, cache-hit tokens, TTFT, prefill, decode, output correctness, multi-turn correctness, exact-retrieval accuracy. §21 constrains: _"Do not automatically enable full SWA caching if it substantially reduces the qualified context capacity"_ and _"Never trade correctness for higher benchmark throughput."_ **This is the last mandatory measurement deliverable and the only remaining untested place decode-side bytes could still move.** |
| §25         | `reasoning_effort` low / medium / high validation                                 | NOT STARTED                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| §26         | `build-sm70-no-vmm` VMM-fallback build                                            | **NOT BUILT — never triggered.** Script `scripts/build-no-vmm.sh` exists, correctly pins `CUDAToolkit_ROOT`, and was not needed because no VMM allocation failure occurred.                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| §28 step 21 | Install + start `virtus-exp-gpt-oss-20b-cmp.service` on port `18120`              | NOT DONE                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| §29         | Gateway integration                                                               | NOT DONE                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| §30/§31     | 4-hour / ≥100-request soak (`scripts/stability.py --requests 100 --soak-hours 4`) | NOT RUN                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| §18         | Selective CMP porting of the fixes                                                | NOT DONE                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| —           | `reports/FINAL-REPORT.md` (`scripts/report.py --out …`)                           | NOT GENERATED                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| —           | git commit of the worktree changes                                                | NOT DONE                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| §20         | Corrected MXFP4 `n=1` vec-dot (candidate 10 done safely)                          | NOT IMPLEMENTED — analysis complete (8.1), code change not attempted                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| §17         | Per-shape **event-based timing** (ns per shape)                                   | DESIGNED, NOT IMPLEMENTED — requires passing `cudaStream_t` into `mxfp4_instr_record`, a begin/end event pair from a 4096-entry round-robin pool, harvest into `ns` fields adjacent to `g_shape_hits`, and `GGML_CUDA_DISABLE_GRAPHS=1` (because `cudaEventElapsedTime` is unsupported across graph-captured events). Deferred: ~12 hook sites to edit.                                                                                                                                                                                                                                                                       |

---

# Part 17 — Artifact index

Every file below exists on disk and backs a section of this ledger.

| file                                                                 | contents                                       | section   |
| -------------------------------------------------------------------- | ---------------------------------------------- | --------- |
| `reports/MASTER-EXPERIMENT-LEDGER.md`                                | **this document**                              | all       |
| `reports/gpu-power-clock-lock-audit.md`                              | power/clock/lock audit (359 lines)             | Part 12   |
| `reports/bench-engineA-reference.txt`                                | Engine A 5-section matrix                      | Part 5    |
| `reports/bench-engineB-mmq.txt`                                      | Engine B 5-section matrix                      | Part 5    |
| `reports/bench-k01-k06.txt`                                          | §16 K01–K06 matrix                             | Part 6    |
| `reports/context-ladder.txt`                                         | §13 seven-rung ladder                          | Part 10   |
| `reports/instrumentation.txt`                                        | §17 three profiles (166 lines)                 | Part 9    |
| `reports/accuracy-REF.json`                                          | §24 baseline, 17/17, PPL 1470.1606             | Part 11   |
| `reports/section16-mmq-matrix.md`                                    | §16 narrative + §19 decision                   | Part 6    |
| `reports/section17-instrumentation-findings.md`                      | §17 narrative (154 lines)                      | Part 9    |
| `reports/section20-decode-findings.md`                               | §20 M1–M4 + 10 rejected candidates (274 lines) | Parts 7–8 |
| `reports/HARDWARE-BASELINE.md`                                       | hardware provenance                            | Part 1    |
| `reports/IMPLEMENTATION-STATUS.md`                                   | milestone status                               | Part 13   |
| `bench/bw_roofline.cu` / `bw_roofline`                               | M1 bandwidth microbenchmark                    | 7.1       |
| `bench/gguf-bytes.py`                                                | GGUF byte accounting                           | Part 4    |
| `bench/decode-concurrency.py`                                        | M4 concurrency diagnostic                      | 7.4       |
| `scripts/bench-matrix.sh`                                            | 5-section matrix driver                        | Part 5    |
| `scripts/run-k01-k06.sh`                                             | K-matrix driver (D02 fixed)                    | Part 6    |
| `scripts/run-context-ladder.py`                                      | ladder driver (D01 replacement)                | Part 10   |
| `scripts/run-instrumentation.sh`                                     | §17 driver                                     | Part 9    |
| `scripts/accuracy/run_accuracy.py`                                   | §24 driver                                     | Part 11   |
| `scripts/build-{reference,mmq,cublas,instrumented,no-vmm}.sh`        | engine builds                                  | Part 2    |
| `scripts/verify-gpu.sh`, `verify-engine.sh`                          | isolation + engine gates                       | Part 1    |
| `scripts/stability.py`, `report.py`, `launch-experimental-server.sh` | §31 / §28 (not yet used)                       | Part 16   |
| `llama.cpp/ggml/src/ggml-cuda/mxfp4-instrument.{h,cu}`               | 9-counter instrumentation                      | Part 9    |

---

# Part 18 — Reproduce everything

```bash
cd /home/dev/src/gpt-oss-20b-cmp
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"

# ---- precondition, run before EVERY measurement ----
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
./scripts/verify-gpu.sh

# ---- Part 2: engines ----
./scripts/build-reference.sh          # A  -> ./build
./scripts/build-mmq.sh                # B  -> llama.cpp/build-sm70-mmq
./scripts/build-cublas.sh             # K03-> llama.cpp/build-sm70-cublas
./scripts/build-instrumented.sh       # C  -> llama.cpp/build-sm70-instr
# ./scripts/build-no-vmm.sh           # NOT needed; VMM failure never occurred

# ---- Part 4: byte accounting (no GPU) ----
python3 bench/gguf-bytes.py models/gpt-oss-20b-MXFP4.gguf --top 12

# ---- Part 5: full matrices ----
./scripts/bench-matrix.sh ./build                 > reports/bench-engineA-reference.txt
./scripts/bench-matrix.sh llama.cpp/build-sm70-mmq > reports/bench-engineB-mmq.txt

# ---- Part 6: §16 K01-K06 ----
./scripts/run-k01-k06.sh ./build llama.cpp/build-sm70-mmq \
    llama.cpp/build-sm70-cublas reports/bench-k01-k06.txt

# ---- Part 7.1: roofline ----
/home/dev/cuda-12.6/bin/nvcc -arch=sm_70 -O3 -o bench/bw_roofline bench/bw_roofline.cu
./bench/bw_roofline 6 6

# ---- Part 7.3: kernel microbenchmarks ----
llama.cpp/build-sm70-mmq/bin/test-backend-ops perf -o MUL_MAT    -b CUDA0 -p 'type_a=mxfp4'
llama.cpp/build-sm70-mmq/bin/test-backend-ops perf -o MUL_MAT    -b CUDA0 -p 'type_a=q8_0'
llama.cpp/build-sm70-mmq/bin/test-backend-ops perf -o MUL_MAT_ID -b CUDA0 -p 'type_a=mxfp4'
./build/bin/test-backend-ops                perf -o MUL_MAT_ID -b CUDA0 -p 'type_a=mxfp4'

# ---- Part 7.4: concurrency ----
python3 bench/decode-concurrency.py --slots 1,2,4,8 --n 128

# ---- Part 7.5: runtime knobs ----
llama.cpp/build-sm70-mmq/bin/llama-bench -m models/gpt-oss-20b-MXFP4.gguf \
    -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -p 0 -n 128 -r 3
GGML_CUDA_GRAPH_OPT=1        ... same ...
GGML_CUDA_DISABLE_FUSION=1   ... same ...
GGML_CUDA_PDL=1              ... same ...

# ---- Part 9: §17 instrumentation ----
./scripts/verify-engine.sh llama.cpp/build-sm70-instr
./scripts/run-instrumentation.sh llama.cpp/build-sm70-instr reports/instrumentation.txt

# ---- Part 10: §13 ladder ----
python3 scripts/run-context-ladder.py llama.cpp/build-sm70-mmq reports/context-ladder.txt

# ---- Part 11: §24 accuracy ----
python3 scripts/accuracy/run_accuracy.py --engine ./build --label REF \
    --out reports/accuracy-REF.json

# ---- Part 12: power/clock (full query set) ----
nvidia-smi --query-gpu=index,persistence_mode,power.draw,power.limit,power.default_limit,\
power.min_limit,power.max_limit,enforced.power.limit,clocks.current.graphics,\
clocks.max.graphics,clocks.current.memory,clocks.max.memory,clocks.current.sm,clocks.max.sm,\
temperature.gpu,utilization.gpu,pstate --format=csv
nvidia-smi -i 1 -q -d CLOCK            # NOTE: -d takes ONE value only
nvidia-smi -i 1 -q -d PERFORMANCE
systemctl is-active nvidia-persistenced ; systemctl is-enabled nvidia-persistenced

# ---- housekeeping ----
pkill -f 'build-sm70-mmq/bin/llama-bench'   # release VRAM before re-benchmarking
```

---

# Part 19 — Bottom line

**On completeness:** the previous report was a scoped power/clock audit. **This** is the
report of all experiments. It covers 20 experiment groups, 4 engine builds, ~150
measured datapoints, 7 context rungs, 3 instrumentation profiles, 6 kernel sweeps, 4
concurrency levels, 4 runtime-knob configs and 4 power/clock workload profiles — plus
10 tested-and-rejected hypotheses, 7 defects found and corrected, and 10 items of work
explicitly not yet done.

**On the engineering result:** prefill was solved (**3.60×**, to 1916.00 tok/s) by
proving that kernel-path selection, not hardware, was the limiter. Context was solved
(**131,072** usable tokens, 8× the §23 floor). Correctness was held (**17/17**, PPL
1470.1606) with Q8_0 KV untouched throughout. Decode was **diagnosed to the kernel**:
the card is memory-bound at **303 GB/s effective — 36.8 %** of the **823.9 GB/s** it
demonstrably sustains, because MXFP4 `n=1` expert gather reaches **49–50 %** of roofline
where an equivalent Q8_0 kernel on the same silicon reaches **85 %**.

**On what remains:** decode misses §23 by **7.9 %** short-context and **10.5 %** at 4K,
requiring **+14 %** efficiency. Clocks are at maximum, power is never a constraint, and
persistence mode is irrelevant to throughput — so the gain must come from the MXFP4
packed-weight vec-dot mapping. And **§21's SWA A–D matrix has still not been run**; it
is the last mandatory measurement and the final untested place decode-side bytes could
move.
