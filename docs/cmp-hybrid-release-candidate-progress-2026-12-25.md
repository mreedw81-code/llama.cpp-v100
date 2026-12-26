# CMP hybrid Q4_K release-candidate progress report

Date: 2026-12-25  
Branch: `virtus/cmp-hybrid`  
Status: release-candidate and Q4_K numerical-validation stages complete; deployment not authorized or performed.

No deployment or service changes were made.

## Completed

- Verified tracked source exactly matched commit `8d98299865d8ad2771bb6326ee6a83f3078761ef` at the time of validation.
- Confirmed no remaining tracked diagnostic edits.
- Built a separate CUDA 12.6 SM70 release candidate in `build-sm70-cuda126-release-v2`.
- Corrected an initial CUDA 13 toolkit-selection error by using a fresh build directory with `CUDAToolkit_ROOT=/home/dev/cuda-12.6`.
- Verified the final library links against CUDA/cuBLAS 12.6.
- Ran registered Q4_K `MUL_MAT` cases with normal dispatch and no diagnostic overrides:
  - **172/172 tests passed**
  - **0 failures or CUDA errors**
- Recorded final binary hashes in `artifacts-release-v2-candidate.sha256` in the hybrid source checkout.

Final candidate hashes:

```text
a0a834fae133b78c966928ba4ab3a5f8e8188eba425a36b75c3fcb2c30afa79a  test-backend-ops
dc8acc8dba598c187030e7099e37c15d3c4f353aaaf7e52a092eff7466db3eed  libggml-cuda.so.0.27.0
29a1cc6d7252e78617a8ff78432d43aa2cf676b291ef12b8afa3e3809248b1d9  libggml.so.0.27.0
```

## Remaining release gates

1. **Production dispatch confirmation:** the clean release has no MMQ tracing, so these tests prove numerical correctness but do not independently identify each selected kernel. A separate diagnostic build must confirm normal-shape dispatch without forcing MMQ or disabling repacking.
2. **Device execution:** optionally obtain Nsight Compute evidence for DP4A execution, or explicitly accept the existing kernel/cubin evidence.
3. **Model-level validation:** run the actual Q4_K model at temperature zero, compare outputs byte-for-byte with the known-good baseline, and check PPL/KLD as required by the repository README.
4. **Performance/resources:** perform alternating baseline/candidate measurements for prefill, token generation, GPU memory, and host memory.
5. **Broader regression:** the attempted all-`MUL_MAT` run did not produce a final summary; only the completed **172/172 Q4_K** result is confirmed. Any broader regression scope must be rerun to completion if required.
6. **Target deployment plan:** confirm the production host, service layout, model/configuration, installation procedure, backup, health checks, and tested rollback procedure.
7. **Explicit authorization:** deployment still requires separate approval after these gates pass.
