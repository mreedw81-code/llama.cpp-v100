#!/usr/bin/env bash
# verify-engine.sh <build-dir> — Verify a built llama.cpp tree (spec §8.4, §28 step 15).
# Confirms binaries exist, CUDA runtime resolves to CUDA 12.6, and sm_70 code is present.
set -uo pipefail

BUILD_DIR="${1:?usage: verify-engine.sh <build-dir>}"
CUDA_ROOT="${CUDA_ROOT:-/home/dev/cuda-12.6}"
rc=0
fail() { printf 'FAIL  %s\n' "$*" >&2; rc=1; }
ok()   { printf 'PASS  %s\n' "$*"; }

echo "== Binaries =="
for b in llama-cli llama-bench llama-server; do
    p="$BUILD_DIR/bin/$b"
    [[ -x "$p" ]] && ok "$b ($(stat -c%s "$p") bytes)" || fail "$b missing at $p"
done

echo
echo "== CUDA shared library =="
# Resolve symlinks: build/bin/libggml-cuda.so -> .so.0 -> .so.<ver> (17-byte links).
lib="$(readlink -f "$BUILD_DIR/bin/libggml-cuda.so" 2>/dev/null || true)"
if [[ -n "$lib" && -f "$lib" ]]; then ok "libggml-cuda: $(basename "$lib") ($(stat -c%s "$lib") bytes)"
else fail "libggml-cuda.so not found in $BUILD_DIR/bin"; lib=""; fi

echo
echo "== libcudart must resolve to CUDA 12.6, not CUDA 13 =="
cli="$BUILD_DIR/bin/llama-cli"
if [[ -x "$cli" ]]; then
    line=$(ldd "$cli" 2>/dev/null | grep libcudart || true)
    if [[ -z "$line" ]]; then
        ok "libcudart not a direct DT_NEEDED of llama-cli (loaded via libggml-cuda)"
    elif echo "$line" | grep -q "$CUDA_ROOT"; then
        ok "$line"
    else
        fail "libcudart resolves outside $CUDA_ROOT -> $line"
    fi
    # The ggml-cuda library is what actually links cudart.
    if [[ -n "${lib:-}" && -e "${lib:-}" ]]; then
        l2=$(ldd "$lib" 2>/dev/null | grep libcudart || true)
        if echo "$l2" | grep -q "$CUDA_ROOT"; then ok "libggml-cuda -> $l2"
        elif [[ -z "$l2" ]]; then ok "libggml-cuda has no libcudart dep"
        else fail "libggml-cuda libcudart outside $CUDA_ROOT -> $l2"; fi
    fi
fi

echo
echo "== sm_70 machine code =="
# cuobjdump is not on the default PATH; the system CUDA is 13.0 (no sm_70).
CUOBJ="$CUDA_ROOT/bin/cuobjdump"
[[ -x "$CUOBJ" ]] || CUOBJ="$(command -v cuobjdump || true)"
if [[ -z "$CUOBJ" ]]; then
    fail "cuobjdump not found (checked $CUDA_ROOT/bin and PATH)"
elif [[ -n "$lib" && -f "$lib" ]]; then
    n=$("$CUOBJ" --list-elf "$lib" 2>/dev/null | grep -c 'sm_70' || true)
    if [[ "${n:-0}" -gt 0 ]]; then ok "$n sm_70 cubin(s) embedded"
    else
        n2=$("$CUOBJ" --list-ptx "$lib" 2>/dev/null | grep -c 'compute_70' || true)
        [[ "${n2:-0}" -gt 0 ]] && ok "$n2 compute_70 PTX embedded" || fail "no sm_70 cubin or compute_70 PTX found"
    fi
fi

echo
[[ $rc -eq 0 ]] && echo "RESULT: PASS" || { echo "RESULT: FAIL" >&2; }
exit $rc
