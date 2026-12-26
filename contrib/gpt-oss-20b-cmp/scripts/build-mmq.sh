#!/usr/bin/env bash
# build-mmq.sh — Build Engine B (forced MMQ) for SM70 on CUDA 12.6.
# Implements spec §16 (Forced-MMQ development).
#
# GGML_CUDA_FORCE_MMQ=ON routes quantized matmul to the MMQ kernels instead of
# cuBLAS. This is a DEVELOPMENT engine: per §16 it must be benchmarked against
# Engine A, and "do not assume forced MMQ will improve batch-one decode."
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ROOT="${CUDA_ROOT:-/home/dev/cuda-12.6}"
BUILD_DIR="${BUILD_DIR:-$ROOT/llama.cpp/build-sm70-mmq}"
SRC_DIR="${SRC_DIR:-$ROOT/llama.cpp}"
CU="$CUDA_ROOT/lib64"

[[ -x "$CUDA_ROOT/bin/nvcc" ]] || { echo "FATAL: nvcc not found at $CUDA_ROOT/bin/nvcc" >&2; exit 1; }

export CUDACXX="$CUDA_ROOT/bin/nvcc"
export CUDAToolkit_ROOT="$CUDA_ROOT"
export PATH="$CUDA_ROOT/bin:$PATH"

echo "== Configuring Engine B (forced MMQ) =="
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$CUDACXX" \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DGGML_CUDA_FORCE_MMQ=ON \
    -DGGML_CUDA_FORCE_CUBLAS=OFF \
    -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=ON \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DCMAKE_BUILD_RPATH="$CU" \
    -DCMAKE_INSTALL_RPATH="$CU" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$CU -Wl,-rpath,$CU" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,$CU -Wl,-rpath,$CU"

echo "== Building Engine B =="
cmake --build "$BUILD_DIR" -j "$(nproc)"

echo
"$ROOT/scripts/verify-engine.sh" "$BUILD_DIR"
