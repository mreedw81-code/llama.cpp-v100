#!/usr/bin/env bash
# run-k01-k06.sh — spec §16 "MMQ experiment matrix".
#
# Six configurations, exactly as the spec names them. Each is a (engine build,
# ub) pair because the MMQ/cuBLAS decision is compile-time in upstream llama.cpp
# while -ub is runtime.
#
#   K01  Automatic   / Q8_0 / Q8_0   -> reference engine,    ub 512
#   K02  Forced MMQ                  -> MMQ engine,          ub 512
#   K03  Forced cuBLAS               -> cuBLAS engine,       ub 512
#   K04  Automatic + optimized ub    -> reference engine,    ub 2048
#   K05  Forced MMQ + small ub       -> MMQ engine,          ub 128
#   K06  Forced MMQ + large ub       -> MMQ engine,          ub 2048
#
# Spec warning, honoured here rather than argued with:
#   "Do not assume forced MMQ will improve batch-one decode. Retain existing
#    MMVQ execution where measured results demonstrate that it is faster."
# So every configuration measures BOTH prefill (pp) and batch-1 decode (tg),
# and the recommendation is chosen from the measured numbers, not from theory.
#
# Usage: scripts/run-k01-k06.sh <ref-build> <mmq-build> <cublas-build> [outfile]
#
# Spec: §16, §19, §28.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REF="${1:-$ROOT/build}"
MMQ="${2:-$ROOT/llama.cpp/build-sm70-mmq}"
CUBLAS="${3:-$ROOT/llama.cpp/build-sm70-cublas}"
OUT="${4:-$ROOT/reports/bench-k01-k06.txt}"
MODEL="$ROOT/models/gpt-oss-20b-MXFP4.gguf"

# Mandatory runtime configuration. Never varied (spec §14).
# NOTE: llama-bench in this revision has no --parallel flag and prints its usage
# instead of benchmarking when one is passed, which silently produced an all-FAILED
# matrix. --parallel is a llama-server/llama-cli flag only. Decode here is batch-1
# by construction, which is exactly what §16 tg128 measures.
COMMON=(-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none)

echo "== K01-K06 MMQ experiment matrix (spec §16) =="
echo "ref    : $REF"
echo "mmq    : $MMQ"
echo "cublas : $CUBLAS"
echo "out    : $OUT"

# The GPU identity gate is mandatory and must run before any binary touches CUDA.
if ! "$ROOT/scripts/verify-gpu.sh"; then
    echo "FATAL: GPU verification failed — mandatory stop." >&2
    exit 1
fi

for e in "$REF" "$MMQ" "$CUBLAS"; do
    if [[ ! -x "$e/bin/llama-bench" ]]; then
        echo "FATAL: no llama-bench in $e" >&2
        exit 1
    fi
done
if [[ ! -f "$MODEL" ]]; then
    echo "FATAL: model not found: $MODEL" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
{
    echo "# K01-K06 MMQ experiment matrix — spec §16"
    echo "# generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# host: $(hostname)   gpu: ${CUDA_VISIBLE_DEVICES:-<unset>}"
    echo "# config: ${COMMON[*]}"
    echo "# note: pp = prefill (batch >1), tg = batch-1 decode. Both measured per config."
    echo
} >"$OUT"

# run_one <label> <engine> <ub> <pp> <tg>
run_one() {
    local label="$1" engine="$2" ub="$3" pp="$4" tg="$5"
    local bin="$engine/bin/llama-bench"
    local raw
    printf '  %-4s %-28s ub=%-5s ' "$label" "$(basename "$engine")" "$ub"
    raw="$("$bin" -m "$MODEL" "${COMMON[@]}" -ub "$ub" -p "$pp" -n "$tg" -r 3 2>&1)"

    # llama-bench prints one table row per test. Pull the value column out.
    local pp_v tg_v
    pp_v="$(printf '%s\n' "$raw" | grep -o 'pp[0-9]* *| *[0-9.]* *± *[0-9.]*' | sed 's/.*| *//' | head -1 || true)"
    tg_v="$(printf '%s\n' "$raw" | grep -o 'tg[0-9]* *| *[0-9.]* *± *[0-9.]*' | sed 's/.*| *//' | head -1 || true)"
    [[ -z "$pp_v" ]] && pp_v="FAILED"
    [[ -z "$tg_v" ]] && tg_v="FAILED"
    echo "pp${pp}: $pp_v   tg${tg}: $tg_v"

    {
        echo "| $label | $(basename "$engine") | $ub | $pp | ${pp_v} | $tg | ${tg_v} |"
    } >>"$OUT"
}

{
    echo "| cfg | engine | ub | pp | pp tok/s | tg | tg tok/s |"
    echo "|---|---|---|---|---|---|---|"
} >>"$OUT"

echo "-- K01 Automatic --"
run_one K01 "$REF"   512  4096 128
echo "-- K02 Forced MMQ --"
run_one K02 "$MMQ"   512  4096 128
echo "-- K03 Forced cuBLAS --"
run_one K03 "$CUBLAS" 512 4096 128
echo "-- K04 Automatic + optimized ub --"
run_one K04 "$REF"   2048 4096 128
echo "-- K05 Forced MMQ + small ub --"
run_one K05 "$MMQ"   128  4096 128
echo "-- K06 Forced MMQ + large ub --"
run_one K06 "$MMQ"   2048 4096 128

echo
echo "== matrix written to $OUT =="
cat "$OUT"
