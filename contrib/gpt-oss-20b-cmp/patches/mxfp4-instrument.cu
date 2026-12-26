// Runtime instrumentation for the GPT-OSS-20B MXFP4 development effort (spec §17).
// See mxfp4-instrument.h for the contract.
//
// Installed at the pinned revision c550d2f60bde72df19fcef1fef627895095b8ba8.
// This file adds no kernels, changes no numerics and touches no hot-path data.

#include "mxfp4-instrument.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>

namespace {

constexpr int kMaxShapes = 64;

std::atomic<uint64_t> g_calls[MXFP4_PATH_COUNT];   // all quantized types
std::atomic<uint64_t> g_mxfp4[MXFP4_PATH_COUNT];   // GGML_TYPE_MXFP4 only
std::atomic<uint64_t> g_op_calls[2];               // 0 = mul_mat, 1 = mul_mat_id
std::atomic<uint64_t> g_sync{0};
std::atomic<uint64_t> g_fusion{0};
std::atomic<uint64_t> g_graph_replay{0};
std::atomic<uint64_t> g_graph_reject{0};

std::mutex          g_mu;
mxfp4_shape_key     g_shapes[kMaxShapes];
uint64_t            g_shape_hits[kMaxShapes];
int                 g_shape_n = 0;
// GGML_TYPE_MXFP4 is 39 in this revision; resolved lazily by the caller-supplied
// type value so this unit stays free of ggml headers.
int                 g_mxfp4_type = -1;

bool read_enabled() {
    const char * v = std::getenv("GGML_MXFP4_INSTRUMENT");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) {
        return false;
    }
    return true;
}

bool enabled() {
    static const bool e = read_enabled();
    return e;
}

struct dump_registrar {
    dump_registrar() {
        if (enabled()) {
            std::atexit(mxfp4_instr_dump);
        }
    }
};
dump_registrar g_registrar;

const char * path_name(int p) {
    switch (p) {
        case MXFP4_PATH_MMVQ:  return "mmvq";
        case MXFP4_PATH_MMQ:   return "mmq";
        case MXFP4_PATH_CUBLAS:return "cublas";
        case MXFP4_PATH_MMF:   return "mmf";
        case MXFP4_PATH_SYNC:  return "sync-fallback";
        default:               return "?";
    }
}

} // namespace

void mxfp4_instr_set_mxfp4_type(int ggml_type_mxfp4) {
    g_mxfp4_type = ggml_type_mxfp4;
}

bool mxfp4_instr_enabled() {
    return enabled();
}

void mxfp4_instr_record(int op, int path, int type, int64_t ne11, int64_t ne12, int64_t ne02) {
    if (!enabled() || path < 0 || path >= MXFP4_PATH_COUNT) {
        return;
    }
    g_calls[path].fetch_add(1, std::memory_order_relaxed);
    if (op == 0 || op == 1) {
        g_op_calls[op].fetch_add(1, std::memory_order_relaxed);
    }
    if (g_mxfp4_type >= 0 && type == g_mxfp4_type) {
        g_mxfp4[path].fetch_add(1, std::memory_order_relaxed);
    }

    const mxfp4_shape_key k{op, path, type, ne11, ne12, ne02};
    std::lock_guard<std::mutex> lk(g_mu);
    for (int i = 0; i < g_shape_n; ++i) {
        const mxfp4_shape_key & s = g_shapes[i];
        if (s.op == k.op && s.path == k.path && s.type == k.type &&
            s.ne11 == k.ne11 && s.ne12 == k.ne12 && s.ne02 == k.ne02) {
            g_shape_hits[i]++;
            return;
        }
    }
    if (g_shape_n < kMaxShapes) {
        g_shapes[g_shape_n] = k;
        g_shape_hits[g_shape_n] = 1;
        g_shape_n++;
    }
}

void mxfp4_instr_sync() {
    if (enabled()) {
        g_sync.fetch_add(1, std::memory_order_relaxed);
    }
}

void mxfp4_instr_fusion() {
    if (enabled()) {
        g_fusion.fetch_add(1, std::memory_order_relaxed);
    }
}

void mxfp4_instr_graph_replay() {
    if (enabled()) {
        g_graph_replay.fetch_add(1, std::memory_order_relaxed);
    }
}

void mxfp4_instr_graph_reject() {
    if (enabled()) {
        g_graph_reject.fetch_add(1, std::memory_order_relaxed);
    }
}

void mxfp4_instr_dump() {
    if (!enabled()) {
        return;
    }

    uint64_t calls[MXFP4_PATH_COUNT];
    uint64_t mxfp4[MXFP4_PATH_COUNT];
    for (int i = 0; i < MXFP4_PATH_COUNT; ++i) {
        calls[i] = g_calls[i].load(std::memory_order_relaxed);
        mxfp4[i] = g_mxfp4[i].load(std::memory_order_relaxed);
    }
    const uint64_t mul_mat    = g_op_calls[0].load(std::memory_order_relaxed);
    const uint64_t mul_mat_id = g_op_calls[1].load(std::memory_order_relaxed);

    std::fprintf(stderr, "\n[mxfp4-instrument] ===== runtime dispatch summary =====\n");
    std::fprintf(stderr, "[mxfp4-instrument] mxfp4_mmq_calls      %10llu\n", (unsigned long long) mxfp4[MXFP4_PATH_MMQ]);
    std::fprintf(stderr, "[mxfp4-instrument] mxfp4_mmvq_calls     %10llu\n", (unsigned long long) mxfp4[MXFP4_PATH_MMVQ]);
    std::fprintf(stderr, "[mxfp4-instrument] mxfp4_cublas_calls   %10llu\n", (unsigned long long) mxfp4[MXFP4_PATH_CUBLAS]);
    std::fprintf(stderr, "[mxfp4-instrument] mxfp4_mmf_calls      %10llu\n", (unsigned long long) mxfp4[MXFP4_PATH_MMF]);
    std::fprintf(stderr, "[mxfp4-instrument] moe_dispatch_calls   %10llu\n", (unsigned long long) mul_mat_id);
    std::fprintf(stderr, "[mxfp4-instrument] moe_fallback_calls   %10llu\n", (unsigned long long) mxfp4[MXFP4_PATH_SYNC]);
    std::fprintf(stderr, "[mxfp4-instrument] moe_host_sync_count  %10llu\n", (unsigned long long) g_sync.load(std::memory_order_relaxed));
    std::fprintf(stderr, "[mxfp4-instrument] expert_gate_up_fusion_count %6llu\n", (unsigned long long) g_fusion.load(std::memory_order_relaxed));
    std::fprintf(stderr, "[mxfp4-instrument] cuda_graph_replay_count    %6llu\n", (unsigned long long) g_graph_replay.load(std::memory_order_relaxed));
    std::fprintf(stderr, "[mxfp4-instrument] cuda_graph_rejection_count %6llu\n", (unsigned long long) g_graph_reject.load(std::memory_order_relaxed));
    std::fprintf(stderr, "[mxfp4-instrument] ---- all-quant totals (mul_mat=%llu mul_mat_id=%llu) ----\n",
                 (unsigned long long) mul_mat, (unsigned long long) mul_mat_id);
    for (int i = 0; i < MXFP4_PATH_COUNT; ++i) {
        std::fprintf(stderr, "[mxfp4-instrument]   %-14s %10llu\n", path_name(i), (unsigned long long) calls[i]);
    }

    std::fprintf(stderr, "[mxfp4-instrument] ---- distinct dispatch shapes (top 32 by count) ----\n");
    std::lock_guard<std::mutex> lk(g_mu);
    // Simple selection of the 32 largest; the table is capped at 64 entries.
    bool used[kMaxShapes] = {false};
    for (int top = 0; top < 32; ++top) {
        int best = -1;
        uint64_t best_n = 0;
        for (int i = 0; i < g_shape_n; ++i) {
            if (!used[i] && g_shape_hits[i] > best_n) {
                best_n = g_shape_hits[i];
                best = i;
            }
        }
        if (best < 0) {
            break;
        }
        used[best] = true;
        const mxfp4_shape_key & s = g_shapes[best];
        std::fprintf(stderr,
                     "[mxfp4-instrument]   %-10s path=%-13s type=%-3d ne11=%-6lld ne12=%-5lld experts=%-5lld calls=%llu\n",
                     s.op == 1 ? "mul_mat_id" : "mul_mat",
                     path_name(s.path), s.type,
                     (long long) s.ne11, (long long) s.ne12, (long long) s.ne02,
                     (unsigned long long) g_shape_hits[best]);
    }
    std::fprintf(stderr, "[mxfp4-instrument] ===== end summary =====\n");
}
