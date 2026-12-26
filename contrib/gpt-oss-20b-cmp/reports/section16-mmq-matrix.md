# §16 — MMQ experiment matrix (K01–K06)

Host `dev-Precision-Tower-7910`; GPU `GPU-01f138bb-3413-fd91-10c9-b91001ac6d70` (CMP 100-210, index 1, CC 7.0).
Fixed config for every row: `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none`.
Model: `models/gpt-oss-20b-MXFP4.gguf`. `llama-bench -r 3`.

Raw output: `reports/bench-k01-k06.txt` (regenerated 2026-12-26T11:06:07Z).

## Result

| cfg     | engine             | ub       | pp4096 tok/s       | tg128 tok/s      |
| ------- | ------------------ | -------- | ------------------ | ---------------- |
| K01     | `./build` (auto)   | 512      | 532.56 ± 1.87      | 81.73 ± 1.69     |
| K02     | build-sm70-mmq     | 512      | 1531.58 ± 3.79     | 81.46 ± 1.40     |
| K03     | build-sm70-cublas  | 512      | 483.63 ± 1.61      | 82.03 ± 1.85     |
| K04     | `./build` (auto)   | 2048     | 611.78 ± 2.89      | 82.29 ± 1.66     |
| K05     | build-sm70-mmq     | 128      | 781.47 ± 3.38      | 82.57 ± 1.09     |
| **K06** | **build-sm70-mmq** | **2048** | **1916.00 ± 2.08** | **82.90 ± 0.34** |

## What the matrix proves

1. **The MXFP4 prefill bottleneck is kernel-path selection, not the GPU.** Forcing MMQ
   (`GGML_CUDA_FORCE_MMQ=ON`) moves pp4096 from 532.56 to 1531.58 tok/s at the same
   ub — **2.88×** — with no change to the hardware, the model or the context config.
   At ub2048 the same lever reaches 1916.00 tok/s, **3.10× K01**.

2. **cuBLAS is categorically the wrong path for MXFP4 on this device.** K03 — forced
   cuBLAS with the identical ub — lands _below_ the auto build on prefill (483.63 vs
   532.56) and is flat on decode. The MXFP4 dequantize-then-SGEMM route costs more
   than it buys on a 16 GiB SM70 card. This retires the "try cuBLAS" lever permanently.

3. **Tile size is a real, independent lever, and it is monotone here.**
   MMQ engine at ub128 = 781.47, ub512 = 1531.58, ub2048 = 1916.00. ub2048 is
   **2.45×** ub128 on the same engine. The auto engine shows the same direction
   (532.56 → 611.78) but from a much lower base.

4. **Decode is invariant across every configuration in the matrix.** tg128 spans
   81.46–82.90 tok/s — a 1.8% spread across three engines and three tile sizes.
   This independently confirms the §20 finding: batch-1 decode is bound by
   packed-weight streaming inside the MXFP4 gather kernel, and no dispatch-level
   choice in the matrix touches that. Decode cannot be recovered by configuration.

## §19 prefill path adoption decision

**Adopted: forced-MMQ engine (`build-sm70-mmq`) with `-ub 2048`.**

Rationale against the §16 evidence above, and against `reports/section20-decode-findings.md`:

- Prefill 1916.00 tok/s (K06) versus 532.56 tok/s (K01) — a 3.60× gain on the
  user-visible prefill leg.
- Decode is unaffected: 82.90 (K06) versus 81.73 (K01), i.e. +1.4% and inside the
  measured spread. MMQ does **not** trade decode for prefill.
- The MXFP4 expert gather at the real decode shape runs 42.13 µs on MMQ versus
  43.60 µs on the auto/MMVQ path (§20, `MUL_MAT_ID n_mats=32 n_used=4 m=2880 n=1
k=2880`), so forced MMQ is also 3.5% _faster_ on the kernel that actually governs
  single-stream decode.
- K03 rules out cuBLAS; K05 rules out small tiles; K04 shows the auto engine cannot
  reach the MMQ numbers by tile sizing alone.

So the deployment configuration for §23/§28 is
`build-sm70-mmq` + `-ub 2048` + the fixed mandatory runtime config
(`-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -sm none --parallel 1`).

## Interaction with the §23 acceptance gates

| gate                 | requirement                                 | K06 measured                  | verdict               |
| -------------------- | ------------------------------------------- | ----------------------------- | --------------------- |
| prefill              | (no absolute gate; §19 asks for a decision) | 1916.00 tok/s                 | adopted               |
| tg512 short context  | ≥ 90 tok/s                                  | 82.90                         | **FAIL, 7.9% short**  |
| decode at 4K context | ≥ 90 tok/s                                  | 80.51 (MMQ engine, prior run) | **FAIL, 10.5% short** |
| qualified context    | ≥ 16,384                                    | 131,072                       | PASS                  |

Prefill is now comfortably solved. **Decode is the sole remaining acceptance
blocker**, and §16 has now closed the last configuration-level path to it. Per §26
this must be resolved by measured kernel work on the MXFP4 packed-weight access
path, not by KV precision, not by another GPU, not by a host-wide hardware change.

## Script defect found and fixed while producing this matrix

`scripts/run-k01-k06.sh` passed `--parallel 1` to `llama-bench`. That binary has no
`--parallel` flag in this revision; it prints its usage text and exits without
benchmarking, so stdout contained no `pp`/`tg` row and every config reported
`FAILED`. The flag was removed (decode in `llama-bench` is batch-1 by construction,
which is precisely what `tg128` measures) and the matrix regenerated. The stale
`pp`/`tg` grep expressions at lines 79–80 were correct once the binary actually ran.
