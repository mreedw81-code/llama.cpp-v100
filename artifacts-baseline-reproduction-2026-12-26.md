# Baseline reproduction record (H00)

Date: 2026-12-26
Engine: production llama.cpp-v100 build-sm70 (commit 7e60da8 + local host-MTP patch)
GPU: authorized CMP 100-210 UUID GPU-63b23d63-5592-d47b-8c70-d12542def75b PCI 0000:A1:00.0 index 2 serial 0322618076620
Port: 18097 experimental control
Configuration: ctx 130000, batch/ubatch 2048, KV q4_0/q4_0, FA on, MTP draft-mtp depth 4 p-min 0.75 host-mediated

## Measured (cold, unique prompts, temp 0 seed 42)

4K cold prefill: reps 336.5 / 343.7 / 336.9 / 336.8 / 342.1 -> median 336.85 tok/s
16K cold prefill: reps 325.7 / 325.3 / 326.5 / 326.3 / 326.8 -> median 326.29 tok/s
4K decode (512 gen): median 86.39 tok/s (prompt-content dependent; historical 65.40 tok/s protocol differed)

## Historical comparison

| Metric | Historical | Measured median | Delta |
|---|---|---|---|
| 4K cold prefill | 345.04 | 336.85 | -2.4% |
| 16K cold prefill | 326.01 | 326.29 | +0.1% |

H00 gate within 5%: PASS both prefill measurements.
