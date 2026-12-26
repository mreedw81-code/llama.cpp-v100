#!/usr/bin/env bash
# run-instrumentation.sh — spec §17 dispatch-proof harness.
#
# The spec requires instrumentation of the actual dispatch sites "rather than
# relying solely on selection heuristics". This harness drives the instrumented
# engine through three shapes that must take different paths if the port is
# behaving as expected, and records what the counters say actually happened.
#
#   A. batch-1 decode       (tg over a short prompt)  -> expect MMVQ, not MMQ
#   B. batched prefill      (single large forward)    -> expect MMQ, not MMVQ
#   C. MoE expert routing   (mul_mat_id on the MoE)   -> expect the mul_mat_id
#                                                        counters to be non-zero
#   A' batch-1 decode with CUDA graphs disabled       -> control for A, because
#                                                        graph replay executes
#                                                        captured kernels without
#                                                        re-entering the host
#                                                        dispatcher per token.
#
# Any non-zero exit, or a shape that produced no benchmark result row, is a
# FAILURE. Earlier revisions swallowed bench errors and reported exit 0 for
# shapes that had not run at all; that is fixed here.
#
# Usage: scripts/run-instrumentation.sh [instr-build] [outfile]
#
# Spec: §17, §28.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$ROOT/llama.cpp/build-sm70-instr}"
OUT="${2:-$ROOT/reports/instrumentation.txt}"
MODEL="$ROOT/models/gpt-oss-20b-MXFP4.gguf"
BENCH="$BUILD/bin/llama-bench"
FAILED=0

COUNTERS='mxfp4_mmq_calls|mxfp4_mmvq_calls|mxfp4_cublas_calls|mxfp4_mmf_calls|moe_dispatch_calls|moe_fallback_calls|moe_host_sync_count|expert_gate_up_fusion_count|cuda_graph_replay_count|cuda_graph_rejection_count'

echo "== §17 dispatch instrumentation =="
echo "build : $BUILD"
echo "out   : $OUT"

if ! "$ROOT/scripts/verify-gpu.sh"; then
    echo "FATAL: GPU verification failed — mandatory stop." >&2
    exit 1
fi
if [[ ! -x "$BENCH" ]]; then
    echo "FATAL: no llama-bench in $BUILD (build Engine C first)" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
{
    echo "# §17 dispatch instrumentation — measured, not inferred"
    echo "# generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# host: $(hostname)   gpu: ${CUDA_VISIBLE_DEVICES:-<unset>}"
    echo "# config: -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -ub 512 -r 1"
    echo
} >"$OUT"

# Run one shape under instrumentation and capture the exit dump.
# run_shape <label> <pp> <tg> <depth> [extra env assignments]
run_shape() {
    local label="$1" pp="$2" tg="$3" depth="$4" extra="${5:-}"
    local log rc tests
    log="$(mktemp)"
    echo "-- $label (p=$pp n=$tg d=$depth) ${extra:+[$extra]}"

    env GGML_MXFP4_INSTRUMENT=1 $extra "$BENCH" -m "$MODEL" \
        -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none \
        -p "$pp" -n "$tg" -d "$depth" -ub 512 -r 1 >"$log" 2>&1
    rc=$?

    # A shape only counts as having run if the bench emitted a result row.
    tests=$(grep -cE '^\| gpt-oss' "$log")

    {
        echo "## $label  (p=$pp n=$tg d=$depth, exit $rc, result-rows $tests)"
        [[ -n "$extra" ]] && echo "env: \`$extra\`"
        echo '```'
        grep -E '^\| gpt-oss' "$log" || echo "(no benchmark result row)"
        echo
        grep -E "$COUNTERS|all-quant totals|^\[mxfp4-instrument\]   " "$log" \
            | sed 's/^\[mxfp4-instrument\] //' || echo "(no counter lines found)"
        echo '```'
        echo
    } >>"$OUT"

    grep -E "$COUNTERS" "$log" | sed 's/^\[mxfp4-instrument\] /    /'
    if [[ $rc -ne 0 ]] || [[ "$tests" -eq 0 ]]; then
        echo "    !! SHAPE FAILED (exit $rc, result-rows $tests) — log tail:"
        tail -n 12 "$log" | sed 's/^/       /' | tee -a "$OUT"
        FAILED=1
    fi
    rm -f "$log"
    return 0
}

run_shape "A: batch-1 decode"                     0    64   0
run_shape "B: batched prefill"                    512  0    0
run_shape "C: MoE routing at depth"               0    16   4096
run_shape "A': batch-1 decode, CUDA graphs off"   0    64   0 "GGML_CUDA_DISABLE_GRAPHS=1"

echo
if [[ $FAILED -ne 0 ]]; then
    echo "RESULT: FAIL — one or more shapes did not run. See $OUT" >&2
    exit 1
fi
echo "RESULT: PASS — instrumentation written to $OUT"
