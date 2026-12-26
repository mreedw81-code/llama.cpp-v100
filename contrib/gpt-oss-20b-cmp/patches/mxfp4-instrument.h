#pragma once

// Runtime instrumentation for the GPT-OSS-20B MXFP4 development effort (spec §17).
//
// Purpose: prove which MXFP4 execution path actually runs, instead of inferring it
// from the selection heuristics in ggml_cuda_should_use_mmq() / _mmf() / mmvq limits.
// The counters are incremented at the real dispatch sites in ggml-cuda.cu.
//
// Enable by exporting GGML_MXFP4_INSTRUMENT=1. A summary is written to stderr at
// process exit. When the variable is unset the increment helpers are inlined to a
// predictable-branch no-op and cost effectively nothing.
//
// Installed at the pinned revision c550d2f60bde72df19fcef1fef627895095b8ba8.

#include <cstdint>

// Which quantized mat-mul kernel a call was routed to.
enum mxfp4_path {
    MXFP4_PATH_MMVQ = 0,   // batch-1 / small-batch vector kernel (DP4A)
    MXFP4_PATH_MMQ  = 1,   // integer matrix-matrix kernel (dp4a/tensor-core tiles)
    MXFP4_PATH_CUBLAS = 2, // dequantize + SGEMM
    MXFP4_PATH_MMF  = 3,   // float mat-mul fallback
    MXFP4_PATH_SYNC = 4,   // fallback path that requires a stream synchronization
    MXFP4_PATH_COUNT = 5,
};

struct mxfp4_shape_key {
    int32_t  op;      // 0 = mul_mat, 1 = mul_mat_id (MoE)
    int32_t  path;    // mxfp4_path
    int32_t  type;    // ggml_type of src0, as int
    int64_t  ne11;    // activation columns in
    int64_t  ne12;    // activation rows/batch
    int64_t  ne02;    // experts
};

// Returns true when instrumentation is enabled (GGML_MXFP4_INSTRUMENT is set).
bool mxfp4_instr_enabled();

// Count a fused gate/up (GLU) expert mat-mul, which bypasses ggml_cuda_mul_mat entirely.
void mxfp4_instr_fusion();

// Tell the module the integer value of GGML_TYPE_MXFP4 so per-type counting works
// without this unit including the ggml type headers.
void mxfp4_instr_set_mxfp4_type(int ggml_type_mxfp4);

// Record one mat-mul dispatch. Cheap no-op when disabled.
void mxfp4_instr_record(int op, int path, int type, int64_t ne11, int64_t ne12, int64_t ne02);

// Record a MoE host-synchronization event.
void mxfp4_instr_sync();

// Record a CUDA graph replay or a capture rejection.
void mxfp4_instr_graph_replay();
void mxfp4_instr_graph_reject();

// Emit the accumulated summary to stderr and reset. Called from an atexit handler.
void mxfp4_instr_dump();
