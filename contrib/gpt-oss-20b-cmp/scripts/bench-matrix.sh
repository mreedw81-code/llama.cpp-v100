#!/usr/bin/env bash
# bench-matrix.sh — Mandatory Q8_0 benchmark matrix (spec §16, §19, §20, §22).
#
# Every measurement uses Q8_0/Q8_0 and the authorized CMP UUID. The script
# REFUSES to run if verify-gpu.sh does not pass (spec §28: "Before every
# experiment step, execute the mandatory GPU identity verification").
#
# Usage:  scripts/bench-matrix.sh [engine-dir] [outfile]
#   engine-dir defaults to ./build  (Engine A, reference)
#   use ./llama.cpp/build-sm70-mmq for Engine B (forced MMQ)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="${1:-$ROOT/build}"
OUT="${2:-$ROOT/reports/bench-$(basename "$ENGINE").txt}"
MODEL="${MODEL:-$ROOT/models/gpt-oss-20b-MXFP4.gguf}"
BENCH="$ENGINE/bin/llama-bench"
TAG="$(basename "$ENGINE")"

[[ -x "$BENCH" ]] || { echo "FATAL: no llama-bench at $BENCH" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "FATAL: no model at $MODEL" >&2; exit 1; }

echo "== Mandatory GPU identity verification =="
"$ROOT/scripts/verify-gpu.sh" >/dev/null || { echo "FATAL: GPU verification failed — mandatory stop." >&2; exit 1; }
echo "PASS"
echo

# Mandatory runtime config (§4). Never varied in this script.
COMMON=(-m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -r 3)

mkdir -p "$(dirname "$OUT")"
{
    echo "# Q8_0 benchmark matrix — engine: $TAG"
    echo "# generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# host: $(hostname)   gpu: $(nvidia-smi --query-gpu=uuid,name --format=csv,noheader -i 1)"
    echo "# config: -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -r 3"
    echo

    echo "## 1. Short-context baseline (spec §14)"
    "$BENCH" "${COMMON[@]}" -p 512 -n 128 2>&1 | grep -E '^\|' | grep -vE '^\| -|model  '
    echo

    echo "## 2. Prefill (spec §19) — fixed ub 512"
    "$BENCH" "${COMMON[@]}" -p 4096 -n 0 2>&1 | grep -E 'pp4096' | grep -vE '^\| -'
    echo

    echo "## 3. Decode at depth (spec §20) — the real 4K-context decode"
    # NOTE: at d=0 llama-bench names the test simply "tg128" (no "@ d0" suffix).
    # Every grep here must tolerate a miss, or `set -e` + `pipefail` kills the run.
    for d in 0 1024 2048 4096 8192; do
        if [[ "$d" == "0" ]]; then pat='tg128 *\|'; else pat="tg128 @ d$d"; fi
        printf '  %-14s ' "d=$d"
        line=$("$BENCH" "${COMMON[@]}" -p 0 -n 128 -d "$d" 2>&1 | grep -E "$pat" | grep -vE '^\| -' || true)
        if [[ -n "$line" ]]; then
            printf '%s\n' "$(grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' <<<"$line" | head -1)"
        else
            printf 'FAILED\n'
        fi
    done
    echo

    echo "## 4. Microbatch sweep (spec §19) — prefill ub 128..4096"
    for ub in 128 256 512 1024 2048 4096; do
        printf '  ub=%-5s ' "$ub"
        v=$("$BENCH" "${COMMON[@]}" -p 4096 -n 0 -ub "$ub" 2>&1 | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1 || true)
        printf '%s\n' "${v:-FAILED}"
    done
    echo

    echo "## 5. Combined prompt+decode (spec §22) — -pg passes p,n pairs directly"
    for pg in "4096,128" "8192,128"; do
        printf '  pg=%-10s ' "$pg"
        v=$("$BENCH" "${COMMON[@]}" -pg "$pg" 2>&1 | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1 || true)
        printf '%s\n' "${v:-FAILED}"
    done
} | tee "$OUT"

echo
echo "Written: $OUT"
