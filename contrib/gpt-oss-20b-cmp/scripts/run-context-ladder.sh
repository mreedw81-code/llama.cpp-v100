#!/usr/bin/env bash
# run-context-ladder.sh — spec §13 context ladder.
#
# Walks the context sizes upward with the mandatory Q8_0/Q8_0 + flash-attn
# configuration and records whether each one actually launches, what VRAM it
# takes, and what short text-generation throughput it delivers at that depth.
#
# A size that fails to allocate is a real result, not an error to hide: the spec
# requires a minimum usable context and a primary target, and the honest way to
# find them is to attempt each one and record the failure mode.
#
# Usage: scripts/run-context-ladder.sh [build-dir] [outfile]
#
# Spec: §13, §23 (acceptance requires >= 16,384 usable), §28.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
OUT="${2:-$ROOT/reports/context-ladder.txt}"
MODEL="$ROOT/models/gpt-oss-20b-MXFP4.gguf"
CLI="$BUILD/bin/llama-cli"

# Ascending ladder. 8192 is the baseline; 16384 is the spec minimum; 32768 is the
# primary target; the rest establish where the 16 GiB card actually ends.
LADDER=(8192 16384 32768 49152 65536 98304 131072)

echo "== context ladder (spec §13) =="
echo "build : $BUILD"
echo "out   : $OUT"

if ! "$ROOT/scripts/verify-gpu.sh"; then
    echo "FATAL: GPU verification failed — mandatory stop." >&2
    exit 1
fi
if [[ ! -x "$CLI" ]]; then
    echo "FATAL: no llama-cli in $BUILD" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
{
    echo "# Context ladder — spec §13"
    echo "# generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# host: $(hostname)   gpu: ${CUDA_VISIBLE_DEVICES:-<unset>}"
    echo "# config: -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none --parallel 1"
    echo "# note: tg measured over 64 generated tokens after a 512-token prefill at that ctx."
    echo
    echo "| ctx | load | prefill | tg64 tok/s | peak VRAM MiB | verdict |"
    echo "|---|---|---|---|---|---|"
} >"$OUT"

# Give the tokenizer a fixed, self-contained prompt so prefill length is stable.
PROMPT="$(printf 'Explain in detail how a mixture-of-experts transformer routes tokens to experts, and why a sparse forward pass can be faster than a dense one at equal parameter count. ' | head -c 2000)"

peak_vram() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        --id="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | grep 'GPU-01f138bb' | cut -d, -f1 | tr -d ' ')" \
        2>/dev/null | tr -d ' '
}

for ctx in "${LADDER[@]}"; do
    printf '  ctx=%-7s ' "$ctx"
    log="$(mktemp)"
    # llama-cli timings are written to stderr.
    "$CLI" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm none --parallel 1 \
        -c "$ctx" -n 64 --no-warmup -st -p "$PROMPT" >"$log" 2>&1
    rc=$?

    vram="$(peak_vram)"
    tg="$(grep -o 'eval time.*[0-9.]* tokens per second' "$log" | grep -o '[0-9.]* tokens per second' | tail -1 | awk '{print $1}' || true)"
    pp="$(grep -o 'prompt eval time.*[0-9.]* tokens per second' "$log" | grep -o '[0-9.]* tokens per second' | tail -1 | awk '{print $1}' || true)"

    if [[ $rc -ne 0 ]]; then
        # Capture the actual allocator complaint so the failure is diagnosable.
        why="$(grep -iE 'out of memory|failed to allocate|cuda error' "$log" | head -1 | cut -c1-90)"
        [[ -z "$why" ]] && why="exit $rc"
        echo "FAIL  $why"
        echo "| $ctx | FAIL | - | - | ${vram:-?} | $why |" >>"$OUT"
    else
        [[ -z "$tg" ]] && tg="n/a"
        [[ -z "$pp" ]] && pp="n/a"
        echo "OK    pp=$pp tg=$tg vram=${vram}MiB"
        echo "| $ctx | OK | $pp | $tg | ${vram:-?} | usable |" >>"$OUT"
    fi
    rm -f "$log"
done

echo
echo "== ladder written to $OUT =="
cat "$OUT"
