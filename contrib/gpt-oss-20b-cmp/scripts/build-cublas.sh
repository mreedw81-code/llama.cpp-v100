#!/usr/bin/env bash
# build-cublas.sh — spec §16 K03 engine: forced cuBLAS mat-mul selection.
#
# Identical to the reference engine except that the mat-mul selector is pinned to
# cuBLAS. Used to quantify what the automatic selector and forced MMQ each
# contribute, so the §16 matrix can be read as a controlled comparison.
#
# CUDAToolkit_ROOT is pinned for the same reason as every other engine script:
# without it `find_package(CUDAToolkit)` resolves to /usr/local/cuda (13.0),
# which has no SM70 support, and the binary cannot run on the CMP 100-210.
#
# Spec: §16, §28.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/home/dev/cuda-12.6}"
CU="$CUDA_HOME/lib64"
BUILD_DIR="$ROOT/llama.cpp/build-sm70-cublas"

echo "== Engine: SM70 forced cuBLAS (spec §16 K03) =="
echo "root : $ROOT"
echo "cuda : $CUDA_HOME"
echo "build: $BUILD_DIR"

echo
echo "== toolchain guard =="
"$CUDA_HOME/bin/nvcc" --version | tail -2
if ! "$CUDA_HOME/bin/nvcc" --list-gpu-code 2>/dev/null | grep -qx 'sm_70'; then
    echo "FATAL: $CUDA_HOME/bin/nvcc does not support sm_70. Refusing to build." >&2
    exit 1
fi
echo "PASS  nvcc supports sm_70"

mkdir -p "$BUILD_DIR"
cmake -S "$ROOT/llama.cpp" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DGGML_CUDA_FORCE_MMQ=OFF \
    -DGGML_CUDA_FORCE_CUBLAS=ON \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DLLAMA_CURL=ON \
    -DGGML_NATIVE=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DCMAKE_BUILD_RPATH="$CU" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$CU -Wl,-rpath,$CU" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,$CU -Wl,-rpath,$CU"

if ! grep -q 'CUDAToolkit_BIN_DIR:PATH='"$CUDA_HOME"'/bin' "$BUILD_DIR/CMakeCache.txt"; then
    echo "FATAL: CMake resolved CUDAToolkit outside $CUDA_HOME:" >&2
    grep -E 'CUDAToolkit_(BIN_DIR|NVCC_EXECUTABLE)|FIND_PACKAGE_MESSAGE_DETAILS_CUDAToolkit' \
        "$BUILD_DIR/CMakeCache.txt" >&2
    exit 1
fi
echo "PASS  CUDAToolkit pinned to $CUDA_HOME"

cmake --build "$BUILD_DIR" --parallel 4 --target llama-cli llama-bench llama-server

echo
"$ROOT/scripts/verify-engine.sh" "$BUILD_DIR"
