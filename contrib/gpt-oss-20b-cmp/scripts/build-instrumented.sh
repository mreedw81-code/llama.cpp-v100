#!/usr/bin/env bash
# build-instrumented.sh — Engine C: upstream reference + spec §17 runtime instrumentation.
#
# Engine A (./build) is kept byte-for-byte pristine as the Q8_0 baseline, so the
# counters live in their own build tree. No kernel, numeric path, or dispatch
# decision is changed here — only the counting at the existing dispatch sites.
#
# The counters are inert unless GGML_MXFP4_INSTRUMENT is exported; this tree is
# therefore also usable as an unmodified-behaviour reference for A/B comparison.
#
# Spec: §15 (engine configurations), §17 (runtime instrumentation), §28 (build sequence).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/home/dev/cuda-12.6}"
CU="$CUDA_HOME/lib64"
BUILD_DIR="$ROOT/llama.cpp/build-sm70-instr"

echo "== Engine C build (instrumented reference) =="
echo "root     : $ROOT"
echo "cuda     : $CUDA_HOME"
echo "build dir: $BUILD_DIR"

# SM70 is mandatory and CUDA 13 dropped it. Abort rather than silently building
# a binary the locked CMP 100-210 cannot execute.
echo
echo "== toolchain guard =="
"$CUDA_HOME/bin/nvcc" --version | tail -2
if ! "$CUDA_HOME/bin/nvcc" --list-gpu-code 2>/dev/null | grep -qx 'sm_70'; then
    echo "FATAL: $CUDA_HOME/bin/nvcc does not support sm_70. Refusing to build." >&2
    exit 1
fi
echo "PASS  nvcc supports sm_70"

mkdir -p "$BUILD_DIR"
# CUDAToolkit_ROOT is mandatory, not cosmetic. `find_package(CUDAToolkit)` will
# otherwise resolve to /usr/local/cuda (13.0), and the resulting libggml-cuda.so
# links libcudart.so.13. CUDA 13 dropped SM70, so that library cannot run on the
# locked CMP 100-210 even though nvcc emitted sm_70 cubins from the 12.6 compiler.
cmake -S "$ROOT/llama.cpp" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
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

# Refuse to link against anything other than the 12.6 runtime.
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
