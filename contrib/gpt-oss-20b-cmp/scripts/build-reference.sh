#!/usr/bin/env bash
# build-reference.sh — Build Engine A (upstream reference) for SM70 on CUDA 12.6.
# Implements spec §8.3 (Build Engine A) and §7.1 (CUDA 12.x requirement).
#
# Rationale for every non-obvious flag is recorded in reports/HARDWARE-BASELINE.md:
#   - CUDA 13.0 dropped sm_70, so the system /usr/local/cuda is unusable here.
#   - llama-ui-assets validation aborts the ALL target when the prebuilt UI dist
#     is partial, so UI build is disabled (the server still runs, empty UI table).
#   - CUDA 12.6 libs are not on the default link path; rpath/rpath-link pin them.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ROOT="${CUDA_ROOT:-/home/dev/cuda-12.6}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
SRC_DIR="${SRC_DIR:-$ROOT/llama.cpp}"
CU="$CUDA_ROOT/lib64"

[[ -x "$CUDA_ROOT/bin/nvcc" ]] || { echo "FATAL: nvcc not found at $CUDA_ROOT/bin/nvcc" >&2; exit 1; }

# Guard: SM70 must be in the generated code list or the build is worthless.
if ! "$CUDA_ROOT/bin/nvcc" --list-gpu-code 2>/dev/null | grep -qw sm_70; then
    echo "FATAL: $CUDA_ROOT/bin/nvcc does not support sm_70 (compute capability 7.0)." >&2
    exit 1
fi

export CUDACXX="$CUDA_ROOT/bin/nvcc"
export CUDAToolkit_ROOT="$CUDA_ROOT"
export PATH="$CUDA_ROOT/bin:$PATH"

echo "== Configuring Engine A (reference) =="
echo "   source    : $SRC_DIR"
echo "   build dir : $BUILD_DIR"
echo "   cuda      : $("$CUDACXX" --version | tail -1)"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$CUDACXX" \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=ON \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DCMAKE_BUILD_RPATH="$CU" \
    -DCMAKE_INSTALL_RPATH="$CU" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$CU -Wl,-rpath,$CU" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,$CU -Wl,-rpath,$CU"

echo "== Building Engine A =="
cmake --build "$BUILD_DIR" -j "$(nproc)"

echo
echo "== Verifying Engine A =="
"$ROOT/scripts/verify-engine.sh" "$BUILD_DIR"
