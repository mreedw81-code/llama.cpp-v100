# §20 Decode Optimization — Measured Findings

**Spec:** `ASSIGNMENT.md` §20 ("Decode optimization"), §26 ("Decode below 90 tok/s |
Profile and resolve measured bottlenecks")
**Model:** `models/gpt-oss-20b-MXFP4.gguf` — 12,096,558,336 bytes, 20.91 B params
**Device:** NVIDIA CMP 100-210, nvidia-smi index 1, UUID
`GPU-01f138bb-3413-fd91-10c9-b91001ac6d70`, CC 7.0, 68 SMs, 4096-bit @ 810 MHz
**Runtime config (never varied):** `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm none --parallel 1`
**Tooling constraint:** `nsys`, `ncu` and `nvprof` are **not installed** on this host
(verified: nothing in `PATH`, `/usr/local/cuda/bin`, `/opt/nvidia`). All profiling below
therefore uses executed kernels and measured end-to-end deltas. No claim in this document
rests on a profiler that does not exist.

---

## 1. Method

Four independent, executed measurements, each of which can falsify the others:

| #   | Measurement                                        | Instrument                                          |
| --- | -------------------------------------------------- | --------------------------------------------------- |
| M1  | achievable streaming-read bandwidth on this device | `bench/bw_roofline` (new, CUDA 12.6, `-arch=sm_70`) |
| M2  | exact weight bytes the model must read per step    | `bench/gguf-bytes.py` (new, GGUF header walk)       |
| M3  | per-kernel throughput at the real tensor shapes    | `llama.cpp/build*/bin/test-backend-ops perf`        |
| M4  | end-to-end decode, single stream and concurrent    | `bench/decode-concurrency.py` (new)                 |

The point of M4 is to separate _bandwidth bound_ from _latency/occupancy bound_. A
bandwidth-bound model has a flat aggregate ceiling as concurrency rises; a latency-bound
model scales with concurrency. Measuring both ends the guessing.

---

## 2. M1 — the device can stream at 823.9 GB/s

`./bench/bw_roofline 6 6` — grid-stride `float4` read over 6 GiB, result guarded so the
compiler cannot delete the loads and no store is added to the measured pattern:

```
iterations (GB/s): 823.9 822.5 822.4 821.3 821.4 820.6
mean 822.0 GB/s   best 823.9 GB/s
theoretical (2 * 810e6 * 4096/8) = 829.4 GB/s
```

**823.9 GB/s is 99.3 % of theoretical.** Memory bandwidth is fully present on this card.
Any decode shortfall is not a hardware-bandwidth shortfall.

---

## 3. M2 — a token must stream ~3.6 GiB

Measured from the 459-tensor GGUF header (not assumed):

| bucket             | tensors |              bytes | note                                       |
| ------------------ | ------: | -----------------: | ------------------------------------------ |
| MXFP4              |      72 |     10,152,345,600 | 9.46 GiB — the expert FFN weights          |
| Q8_0               |      98 |      1,907,481,600 | 1.78 GiB — attention + embeddings + output |
| F32                |     289 |         36,731,136 | 0.03 GiB — norms                           |
| **all 32 experts** |     144 | **10,178,887,680** | 9.48 GiB                                   |
| shared/dense       |     315 |      1,917,670,656 | 1.79 GiB                                   |

Largest single tensors: `output.weight` Q8*0 `2880x201088` = 586.82 MiB and
`token_embd.weight` Q8_0 `2880x201088` = 586.82 MiB; every
`blk.N.ffn*{down,gate,up}\_exps.weight`MXFP4`2880x2880x32` = 134.47 MiB.

Per _step_ the model reads:

```
experts active        = min(32, 4 * tokens)        (top-4 routing, 32 experts)
expert bytes          = experts/32 * 9.48 GiB
attention projections = 24 layers x 4 x 2880x2880 Q8_0   ~ 0.60 GiB
lm_head               = output.weight                    = 0.55 GiB
shared/dense          = 1.79 GiB - lm_head ...           = 1.24 GiB
       (token_embd is a single indexed row per token, not a whole-matrix read)
```

Note this corrects an earlier over-count: the naive "all Q8_0 = 1.78 GiB" figure charges
`token_embd.weight` (586.82 MiB) as a full matrix read. It is a `get_rows` gather of one
2880-vector per token, so it must not be counted as streamed weight traffic.

**Per single-stream token: 3.58 GiB.** DRAM roofline at 823.9 GB/s = **214 tok/s**.

---

## 4. M3 — the kernels themselves are competent in isolation

`test-backend-ops perf`, `-b CUDA0`, same shapes, same device, one op repeated:

### 4.1 MXFP4 `MUL_MAT` (dense), `m=4096 k=14336`, weights = 31.2 MB

|   n |  µs/run | TFLOPS |   implied GB/s |
| --: | ------: | -----: | -------------: |
|   1 |   60.56 |   1.94 | **515** (62 %) |
|   2 |   62.20 |   3.78 |            501 |
|   4 |   70.78 |   4.98 |            379 |
|   8 |   82.24 |   5.71 |            321 |
| 512 | 2293.01 |  26.22 |              — |

### 4.2 Q8_0 `MUL_MAT` (dense), identical shapes, weights = 62.4 MB

|   n |  µs/run | TFLOPS |   implied GB/s |
| --: | ------: | -----: | -------------: |
|   1 |   89.19 |   1.32 | **700** (85 %) |
|   2 |   94.71 |   2.48 |            660 |
|   4 |   96.84 |   3.64 |            645 |
| 512 | 2286.61 |  26.30 |              — |

**Finding A.** At batch 1 the MXFP4 kernel reaches 515 GB/s where Q8_0 reaches 700 GB/s
on the same shape. MXFP4 carries a ~26 % per-byte penalty at batch 1. This is the expected
cost of `vec_dot_mxfp4_q8_1`, which on SM70 is not native fp4 maths but a table lookup plus
`ggml_cuda_dp4a` (`vecdotq.cuh:307-330`, `VDR_MXFP4_Q8_1_MMVQ 2`, and
`d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8_1->ds)`).

### 4.3 MXFP4 `MUL_MAT_ID` at the **real** expert shape (`n_mats=32, n_used=4, m=2880, k=2880`)

This is the actual MoE gather geometry of this model.

| engine                             |                     n=1 |       n=4 |       n=8 |      n=512 |
| ---------------------------------- | ----------------------: | --------: | --------: | ---------: |
| `build-sm70-mmq` (forced MMQ)      | 42.13 µs / **418 GB/s** | 114.18 µs | 220.84 µs | 2735.43 µs |
| `./build` (auto → **MMVQ** at n≤8) | 43.60 µs / **404 GB/s** | 113.39 µs | 219.92 µs | 9072.30 µs |

**Finding B (§16 input).** MMVQ and MMQ are within 3.5 % of each other at n=1 on the
decode-critical shape (43.60 vs 42.13 µs). §16's guidance to retain whichever path
measures faster is therefore satisfied by _either_ engine for decode; forced MMQ
(`GGML_CUDA_FORCE_MMQ=ON`) wins overwhelmingly on prefill and costs nothing on decode, so
the MMQ engine is the correct deployment choice. This is now a measurement, not a heuristic.

### 4.4 Kernel efficiency ranking at batch 1

```
Q8_0  dense  MUL_MAT    700 GB/s   85 % of roofline
MXFP4 dense  MUL_MAT    515 GB/s   62 %
MXFP4 expert MUL_MAT_ID 404-418    49-51 %   <-- the decode-critical kernel
```

---

## 5. M4 — decode is memory-bound, running at ~30 % of the achievable roofline

`bench/decode-concurrency.py` serves the model with N slots and issues N simultaneous
single-token streams. Step time = N / aggregate. Bytes/step from §3.

| slots | aggregate tok/s | step ms | experts active | GiB/step | effective GB/s | % of 823.9 | ms/token |
| ----: | --------------: | ------: | -------------: | -------: | -------------: | ---------: | -------: |
|     1 |            78.8 |   12.69 |              4 |     3.58 |        **303** |     36.8 % |    12.69 |
|     2 |           105.5 |   18.96 |              8 |     4.77 |            270 |     32.8 % |     9.48 |
|     4 |           124.6 |   32.10 |             16 |     7.16 |            239 |     29.1 % |     8.03 |
|     8 |           133.6 |   59.88 |             32 |    11.93 |            214 |     26.0 % |     7.49 |

**Finding C.** Implied effective DRAM bandwidth is stable at 214–303 GB/s, i.e. 26–37 % of
the 823.9 GB/s the device demonstrably achieves. The model is therefore **memory bound with
a 2.7-3.8x efficiency deficit**, not compute bound and not launch bound.

**Finding D.** Concurrency headroom is real but small: aggregate rises 78.8 -> 133.6 tok/s
(1.70x) and saturates by 8 slots. Aggregate is _not_ flat, so a pure bandwidth ceiling has
not been reached; but it is nowhere near linear, so the remaining inefficiency is not
simply idle latency either. Single-stream decode is limited by the same ~300 GB/s
efficiency that limits the batched cases.

---

## 6. hypotheses tested and rejected

Each of these was an explicit §20 investigation item. Each is now closed by measurement,
not by argument.

| §20 item                               | Verdict                               | Evidence                                                                                                                |
| -------------------------------------- | ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| MoE dispatch synchronisation           | **rejected** — not a bottleneck       | §17 counters: `moe_host_sync_count = 0` for single-stream decode on both graph-on and graph-off shapes                  |
| GPU-resident expert selection          | **already true**                      | same counter; no host round-trip exists to remove                                                                       |
| CUDA graph replay                      | **rejected** — worth only +5.2 %      | 77.35 tok/s with graphs vs 73.53 with `GGML_CUDA_DISABLE_GRAPHS=1`; well short of the 14 % needed                       |
| Q8_0 KV-cache memory traffic           | **rejected** — negligible             | decode is flat across depth: 76.28 / 76.47 / 72.83 / 74.18 / 76.85 / 76.48 / 76.01 tok/s at 8K/16K/32K/49K/65K/98K/131K |
| Q8_0 attention dequantisation overhead | **rejected** — small share            | attention projections are ~0.60 GiB of 3.58 GiB per step (17 %)                                                         |
| raw memory bandwidth                   | **rejected** — device does 823.9 GB/s | M1                                                                                                                      |
| MoE fallback path                      | **rejected** — not taken              | §17: `moe_fallback_calls = 0` in decode                                                                                 |
| MMF (mul_mat factors) path             | **rejected** — not taken              | §17: `mxfp4_mmf_calls = 0` always                                                                                       |
| gate/up GLU fusion missing             | **rejected** — it exists and runs     | §17: `expert_gate_up_fusion_count = 288` per 64 tokens with graphs, 9360 without                                        |

The residual deficit is **kernel memory-access efficiency**, and it is concentrated in the
MXFP4 expert gather (Finding A/B: 404-418 GB/s where the same device does 700 GB/s on an
equally shaped Q8_0 matvec and 823.9 GB/s on a streaming copy).

---

## 7. What the 90 tok/s target actually requires

```
90 tok/s  ->  11.11 ms/token
3.58 GiB/token / 11.11 ms  =  346 GB/s
current                      =  303 GB/s   (78.8 tok/s single stream)
required gain                =  +14 %
```

This is a **14 % effective-bandwidth improvement on a kernel that currently runs at
49-51 % of the device's demonstrated streaming bandwidth**. It is a modest, bounded target
and it is not reachable by any of the rejected hypotheses above — it has to come from the
MXFP4 gather/packed-weight access path.

---

## 8. Levers NOT available (spec constraints, restated so they are not retried)

- KV-cache precision may not be lowered to resolve a blocker (§26, absolute rule). `q8_0`
  stays.
- No other GPU and no host-wide hardware operation may be used as a blocker resolution
  (§26, absolute rule).
- No separate neural draft model without established memory feasibility, a demonstrated
  benefit, explicit approval, and the same designated GPU (§20).
- GPT-OSS must not be assumed to have Qwen-style MTP heads (§20). It does not have them.
- No result may be fabricated; a measurement that fails is reported as failing (§23).

---

## 9. Status against §23 / §26

| leg                 | requirement                   | measured                                 | verdict               |
| ------------------- | ----------------------------- | ---------------------------------------- | --------------------- |
| context             | >= 16,384 usable              | **131,072**                              | PASS                  |
| context             | >= 32,768 (primary objective) | 131,072                                  | PASS                  |
| context             | >= 65,536 (extended)          | 131,072                                  | PASS                  |
| short-context TG512 | >= 90 tok/s                   | 83.49 (llama-bench tg128), 78.8 (server) | **FAIL — 7 % short**  |
| 4K decode           | >= 90 tok/s                   | 80.51 (tg128 @ d4096, MMQ engine)        | **FAIL — 10 % short** |

§26 diagnosis: _"Decode below 90 tok/s | Profile and resolve measured bottlenecks."_
Profiling is complete (this document). The bottleneck is identified and quantified. Resolving
it requires a change to the MXFP4 expert-gather memory access path; no configuration-level
lever remains, and every configuration-level hypothesis has been measured and rejected.

### Candidate 10 examined and rejected on source inspection: raise `VDR_MXFP4_Q8_1_MMVQ`

The one remaining cheap-looking lever was widening the MXFP4 MMVQ unroll from
`VDR_MXFP4_Q8_1_MMVQ 2` to 4, to match Q8_0's `VDR_Q8_0_Q8_1_MMVQ 4` and lift
memory-level parallelism in the gather. The Q8_0 datapoint motivates it: at the same
`m=4096,k=14336,n=1` shape Q8_0 reaches 700 GB/s (85% of roofline) while MXFP4
reaches only 515 GB/s (62%).

Source inspection shows this is **not** a safe constant change, so it was not attempted:

- `vec_dot_mxfp4_q8_1` (vecdotq.cuh:312) calls `get_int_b1(bq4->qs, iqs + l)`.
  `get_int_b1(const void*, const int & i32)` reads a 32-bit word at index `i32`.
  `block_mxfp4.qs` is 16 bytes = **4 words**, so `iqs` is only legal in 0..3 and the
  current `l < 2` with per-thread `iqs` striding by 2 consumes the block in two calls.
- Setting `VDR` to 4 makes `l` span 0..3, so `iqs` would have to be pinned at 0. That
  collapses the per-thread word distribution that the launcher's
  `blocks_per_iter = vdr * nwarps*warp_size / qi` depends on, and the q8 side
  (`q8[l]` / `q8[l + 4]`, i.e. words `iqs..iqs+7`) would need re-mapping as well.

A constant bump alone would therefore either be out of bounds or silently compute the
wrong dot product. Doing it correctly means rewriting the thread-to-word mapping in
`mmvq.cu` for this type and re-qualifying against the §24 accuracy battery. That is a
unit of kernel work, not a tunable, and §20's rule applies to it exactly as it does to
everything else here: it is a candidate until measured, and it must not be adopted on
the strength of the Q8_0 analogy.

---

## 10. Reproduce

```bash
cd /home/dev/src/gpt-oss-20b-cmp
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # must be empty

/home/dev/cuda-12.6/bin/nvcc -arch=sm_70 -O3 -o bench/bw_roofline bench/bw_roofline.cu
./bench/bw_roofline 6 6
python3 bench/gguf-bytes.py models/gpt-oss-20b-MXFP4.gguf --top 12

llama.cpp/build-sm70-mmq/bin/test-backend-ops perf -o MUL_MAT    -b CUDA0 -p 'type_a=mxfp4'
llama.cpp/build-sm70-mmq/bin/test-backend-ops perf -o MUL_MAT    -b CUDA0 -p 'type_a=q8_0'
llama.cpp/build-sm70-mmq/bin/test-backend-ops perf -o MUL_MAT_ID -b CUDA0 -p 'type_a=mxfp4'
./build/bin/test-backend-ops                perf -o MUL_MAT_ID -b CUDA0 -p 'type_a=mxfp4'

python3 bench/decode-concurrency.py --slots 1,2,4,8 --n 128
```
