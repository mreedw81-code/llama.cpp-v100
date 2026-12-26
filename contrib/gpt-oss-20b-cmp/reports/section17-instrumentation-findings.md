# §17 — Runtime Dispatch Instrumentation: Measured Findings

Generated from `reports/instrumentation.txt`, produced by
`scripts/run-instrumentation.sh` against `llama.cpp/build-sm70-instr`.
All numbers below are read out of the instrumented engine's exit dump. Nothing
in this file is inferred from selection heuristics.

Config for every shape: `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -ub 512 -r 1`,
`CUDA_VISIBLE_DEVICES=GPU-01f138bb-3413-fd91-10c9-b91001ac6d70` (CMP 100-210,
`04:00.0`, CC 7.0).

## Hook placement

The first revision hooked only `ggml_cuda_mul_mat` and `ggml_cuda_mul_mat_id`.
That produced counters that contradicted the observed node graph, because three
layers sat between the counters and the real work:

1. `llama-bench` rejects `--parallel`; the harness silently passed the flag and
   every shape exited 1 without running.
2. CUDA-graph replay re-executes captured kernels without re-entering the
   host-side dispatcher per token, so per-token dispatch counts collapse.
3. This revision lowers gpt-oss MoE to plain `GGML_OP_MUL_MAT` and executes the
   expert gate/up + GLU subgraph through a fusion planner that calls
   `ggml_cuda_mul_mat_vec_q(..., &fusion_data)` directly, bypassing
   `ggml_cuda_mul_mat` entirely (call sites at `ggml-cuda.cu:3800, 3894, 3964,
4003, 4091, 4156`).

Hooks now live at the launchers, which every path must pass through:

| Launcher                    | File                | What it proves                              |
| --------------------------- | ------------------- | ------------------------------------------- |
| `ggml_cuda_mul_mat_vec_q`   | `mmvq.cu:1421`      | MMVQ, including the fused MoE GLU executor  |
| `ggml_cuda_mul_mat_q`       | `mmq.cu:85`         | MMQ                                         |
| `ggml_cuda_mul_mat_cublas`  | `ggml-cuda.cu:1644` | cuBLAS mat-mat                              |
| `ggml_cuda_mul_mat` / `_id` | `ggml-cuda.cu`      | path selection, sync fallback, graph replay |

`MXFP4_PATH_MMF` is compiled in but never taken for MXFP4 on CC 7.0, which is
why `mxfp4_mmf_calls` is 0 in all four shapes.

## Measured dispatch, four shapes

### A — batch-1 decode, CUDA graphs on (`tg64`, 77.35 t/s)

| counter                       | value   |
| ----------------------------- | ------- |
| `mxfp4_mmvq_calls`            | **96**  |
| `mxfp4_mmq_calls`             | 0       |
| `mxfp4_cublas_calls`          | 0       |
| `moe_dispatch_calls`          | 96      |
| `moe_fallback_calls`          | 0       |
| `moe_host_sync_count`         | **0**   |
| `expert_gate_up_fusion_count` | **288** |
| `cuda_graph_replay_count`     | 64      |
| `cuda_graph_rejection_count`  | 0       |

Shapes: `mul_mat_id path=mmvq type=39 ne11=1 ne12=1 experts=32 calls=48` and
`mul_mat_id path=mmvq type=39 ne11=1 ne12=4 experts=32 calls=48`.

Decode is **100% MMVQ** on the MXFP4 experts, reached through the fused GLU
executor. Zero cuBLAS, zero MMQ, zero host synchronisation. One graph replay per
generated token (64 for 64 tokens), zero rejections.

### A' — batch-1 decode, CUDA graphs off (`tg64`, 73.53 t/s)

| counter                       | value    |
| ----------------------------- | -------- |
| `mxfp4_mmvq_calls`            | **3120** |
| `moe_dispatch_calls`          | 3120     |
| `expert_gate_up_fusion_count` | 9360     |
| `moe_host_sync_count`         | 0        |
| `cuda_graph_replay_count`     | 0        |

3120 = 64 tokens × 48.75 MMVQ launches, i.e. ~48.75 expert matmuls per token, and
`9360 = 3120 × 3`. This is the control for A: with graphs on, the 96 recorded
launches are the capture-time cost only and the steady state is replay. It also
shows graphs are worth **77.35 vs 73.53 t/s (+5.2 %)**, so graph replay is
already contributing and is not the source of the decode gap.

### B — batched prefill (`pp512`, 551.03 t/s)

| counter                       | value    |
| ----------------------------- | -------- |
| `mxfp4_mmq_calls`             | **2838** |
| `mxfp4_mmvq_calls`            | 1926     |
| `mxfp4_cublas_calls`          | **1908** |
| `moe_fallback_calls`          | 144      |
| `moe_host_sync_count`         | **144**  |
| `expert_gate_up_fusion_count` | 0        |

Shapes: `mul_mat_id path=sync-fallback type=39 ne11=1 ne12=512 experts=32 calls=96`
and `mul_mat_id path=sync-fallback type=39 ne11=4 ne12=512 experts=32 calls=48`.

Prefill is an **unresolved mix of three engines**, and the MoE falls off the fast
path entirely:

- 1908 MXFP4 dense matmuls are executed by **cuBLAS**, which for a quantized
  `src0` must dequantize to F16/F32 first (`ggml_cuda_mul_mat_cublas` sets
  `compute_type = F16` when `ggml_is_quantized(src0->type)`).
- At `ne12 = 512` the MoE `mul_mat_id` exceeds the MMVQ MMID batch limit —
  `get_mmvq_mmid_max_batch(GGML_TYPE_MXFP4, CC 7.0)` falls to the
  `pascal_older` table, which has no MXFP4 entry and therefore returns
  `MMVQ_MAX_BATCH_SIZE` (8) — and both `ggml_cuda_should_use_mmq` and
  `ggml_cuda_should_use_mmf` decline, so
  `ggml_cuda_mul_mat_id_needs_sync` returns true.
- The sync fallback then runs the **host-sorted expert path**: host-side
  `ids_to_sorted` construction, `cudaStreamSynchronize`, and a
  device→host→device round trip per ubatch (`ggml-cuda.cu:1988`, whose own
  comment reads _"this path should not be reached when recording CUDA graphs,
  because it requires stream synchronization"_).

### C — MoE routing at depth (`tg16 @ d4096`, 75.43 t/s)

| counter                       | value |
| ----------------------------- | ----- |
| `mxfp4_mmq_calls`             | 10692 |
| `mxfp4_mmvq_calls`            | 7362  |
| `mxfp4_cublas_calls`          | 7956  |
| `moe_fallback_calls`          | 576   |
| `moe_host_sync_count`         | 576   |
| `expert_gate_up_fusion_count` | 432   |
| `cuda_graph_replay_count`     | 15    |

Depth decode shows the same split: the 4096-token prefill of the prompt takes
the host-sync MoE path (576 syncs) while the 16 decode steps take the fused MMVQ
path through graph replay (15 replays).

## Conclusions

1. **§16 is confirmed by measurement, not by heuristic.** Forced MMQ is neutral
   for batch-1 decode (83.49 → 83.49 t/s) because decode never selects MMQ; it
   is 3× faster for prefill because prefill is currently dominated by cuBLAS
   dequant matmuls plus the host-sorted MoE sync fallback, both of which
   `GGML_CUDA_FORCE_MMQ` removes.

2. **§20 decode gap is not host overhead.** `moe_host_sync_count = 0` and
   `moe_fallback_calls = 0` for every decode shape. Graph replay is active and
   beneficial. The decode path is a clean MMVQ stream feeding an
   already-replayed graph, so the 77–83 t/s versus the 90 t/s §23 target is
   kernel throughput, not synchronisation and not dispatch. Optimisation effort
   should go to the MMVQ MXFP4 expert kernel and to expert-weight traffic, not
   to removing launches.

3. **§19 prefill gap has an identified, measured cause** and a measured fix
   (forced MMQ, 3.0–3.1×). The remaining question for §19 is whether to force
   MMQ globally or to widen the MXFP4 MMID batch limit so `ne12 > 8` stays on
   the fast path without giving up MMVQ where it wins.

4. **The gpt-oss MoE in this revision is `MUL_MAT`-based, not `MUL_MAT_ID`-based
   in the graph.** The `MUL_MAT_ID 0` count in the node histogram and the
   non-zero `mul_mat_id` counters here are consistent: the graph contains
   `MUL_MAT`, while the CUDA backend's internal expert handling still routes
   through `ggml_cuda_mul_mat_id`. An earlier claim in this effort that "no
   gate/up fusion exists" was wrong — `expert_gate_up_fusion_count` is 288 at
   batch 1 and 9360 without graphs.
