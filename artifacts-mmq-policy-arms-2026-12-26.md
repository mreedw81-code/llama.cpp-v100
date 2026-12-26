# MMQ policy experiment arms (H01/H02)

Date: 2026-12-26
GPU: authorized CMP 100-210 UUID GPU-63b23d63-5592-d47b-8c70-d12542def75b PCI 0000:A1:00.0 index 2 serial 0322618076620
Engine: hybrid build-sm70-experiment commit 8d98299 (patches 0001+0002 ported)
Protocol: cold unique prompts, 4K prompt tokens ~4096, 512 decode tokens, temp 0 seed 42, 5 reps median

| Arm      | Config                                          | Median 4K prefill tok/s | Delta vs baseline 336.85 | Median decode tok/s | Delta vs 86.39 |
| -------- | ----------------------------------------------- | ----------------------- | ------------------------ | ------------------- | -------------- |
| Baseline | production host MTP (llama.cpp-v100 build-sm70) | 336.85                  | -                        | 86.39               | -              |
| B        | H01 auto host                                   | 336.88                  | +0.01%                   | 89.81               | +4.0%          |
| C        | H01 force host                                  | 337.67                  | +0.24%                   | 88.07               | +1.9%          |
| D        | H02 auto host                                   | 337.40                  | +0.16%                   | 88.36               | +2.3%          |
| E        | H02 force host                                  | 335.72                  | -0.34%                   | 87.17               | +0.9%          |

16K prefill arm C: median 325.43 vs baseline 326.29 (-0.26%)

Conclusion: MMQ policy (auto/force, H01/H02 DP4A configs) does NOT achieve the >=15% prefill improvement gate on this single CMP 100-210 Gen1 x1 workload. Decode differences within noise (+/-4%). No arm rejected for correctness; all served with MTP draft acceptance ~1.0.
