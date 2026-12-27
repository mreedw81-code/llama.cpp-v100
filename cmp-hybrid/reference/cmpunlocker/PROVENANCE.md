# Provenance — Brazzo978/CmpUnlocker-100-210 research corpus

Reference material imported from `https://github.com/Brazzo978/CmpUnlocker-100-210`.
Nothing here is compiled by this checkout. The distribution procedure itself is
already incorporated separately (see below); what is imported here is the
research corpus and the one llama.cpp server patch.

## Source identity

| Field          | Value                                                                              |
| -------------- | ---------------------------------------------------------------------------------- |
| Repository     | `https://github.com/Brazzo978/CmpUnlocker-100-210`                                 |
| Commit         | `627cdfa` — "Index all archived CMP100 research campaigns", 2026-09-25             |
| Root commit    | same commit; the repository has a single commit                                    |
| License        | GPL-2.0 (verbatim `LICENSE` retained)                                              |
| Imported paths | `docs/ tools/ patches/ results/ scripts/ systemd/ src/` plus top-level policy docs |
| Import method  | `git archive 627cdfa -- <paths> \| tar -x`                                         |

The source repository publishes an explicit file allowlist
(`PUBLICATION_BOUNDARY.md`, enforced by `tools/check_public_boundary.py`) and
states that the CUPTI capability probe, the pinned source patch and the
reproduction guide are approved public categories. Only files present in the
public commit were imported. Nothing was taken from a private tree, and the
twelve untracked build artifacts in the author's worktree (`*.o`, `*.ko`,
`*.mod*`, `Module.symvers`, `modules.order`, `*.cmd`) were deliberately excluded —
they are regenerable kernel-module build output, not source.

## Already incorporated elsewhere — do not re-apply

The CMP 100-210 tensor unlock and HBM clock work is already in this checkout:

- `docs/cmp100-tensor-unlock-surgical.md`
- `docs/cmp100-tensor-unlock-console-procedure.md`
- `scripts/cmp100-tensor-unlock-surgical.sh`

That script records the finding that came from this project, at line 220:

> ROOT CAUSE FIX (from CMPUnlocker research): always bypass the 'alias nouveau off'

and `docs/cmp100-tensor-unlock-console-procedure.md` records the same conclusion
from the other direction — the CMPUnlocker hook, the firmware payloads and
`gv100_nouveau_acr_hook` were never the problem; the handoff never completed. The
material imported here does not supersede either statement.

## The one llama.cpp patch

`patches/llama.cpp/0001-server-add-optional-legacy-CUPTI-metric-collector.patch`

Adds an optional legacy CUPTI metric collector to `llama-server`. Seven files,
1049 insertions and 6 deletions:

| File                              | Lines           |
| --------------------------------- | --------------- |
| `tools/server/server-cupti.cpp`   | +936 (new file) |
| `tools/server/server-cupti.h`     | +34 (new file)  |
| `tools/server/server.cpp`         | +44             |
| `tools/server/CMakeLists.txt`     | +21             |
| `tools/server/server-context.cpp` | +10             |
| `tools/server/server-context.h`   | +6              |
| `CMakeLists.txt`                  | +4              |

### Application status — not applied, and why

The patch is **not** applied to this checkout. It was authored against an older
upstream tree and does not apply to the current base: `git apply --check` fails on
`CMakeLists.txt:137`, `tools/server/server-context.cpp:1219` and
`tools/server/server-context.h:110`. A three-way check cannot help because the
pre-image blobs are not in this repository.

What does apply is the part that carries the substance. The two brand-new files
were extracted and checked on their own:

```
$ git apply --check --verbose /tmp/cupti-newfiles.patch
Checking patch tools/server/server-cupti.cpp...
Checking patch tools/server/server-cupti.h...
rc=0
```

So `tools/server/server-cupti.{cpp,h}` can be dropped in as-is, and the four small
integration hunks (`CMakeLists.txt`, `tools/server/CMakeLists.txt`,
`server-context.{cpp,h}`, `server.cpp`) need rebasing by hand against the current
`llama-server` structure. That rebase is not done here and is not assumed.

## Why the corpus is kept

This checkout's open acceptance problem is decode throughput: TG512 measures
82.90 tok/s against a 90 tok/s gate and 4K measures 80.51, both blocked on
achieving about 346 GB/s where 303 GB/s was measured. The imported corpus is
about exactly that layer of the machine:

- `docs/NVML-TELEMETRY-AND-CLOCKS.md` — what can and cannot be read from the card.
- `docs/PCIE-GEN3-AND-WIDTH-RESEARCH.md`, `docs/GEN3-LIMIT.md`,
  `docs/PCIE-RESULTS.md`, `docs/PCIE-X16-1D84-NEGATIVE-2026-09-25.md` — link width
  and generation findings, including the negative result.
- `docs/TOPOLOGY-AND-SM-RESEARCH.md`, `docs/TENSOR-RESULTS.md`,
  `docs/GEMM-STRESS.md` — SM and tensor-core characteristics.
- `docs/LLAMA-CUPTI-LIVE-METRICS.md` — the live-metrics companion to the patch.
- `docs/RESEARCH-CAMPAIGN-INDEX.md` and `docs/RESEARCH-STATUS-2026-09.md` — the
  index and current status of every campaign, negatives included.
- `tools/` — the offline, non-mutating analysis used to produce the above
  (`decode_gv100_stages.py`, `analyze_gr_register_packs.py`,
  `cmp100-sm-topology-readonly.py`, `gemm_stress.py`, `cmp100-nvml-clock-v2.rs`
  and the rest).

## Limitations stated by the author

The project publishes negative results alongside positive ones and constrains
itself to read-only observation and a bounded, volatile HBM clock procedure. The
PCIe x16 linker finding is recorded as a negative. Treat the numbers in
`results/` as that project's measurements on that project's hardware, not as
results reproduced here.

## Deliberately not imported

`src/gv100_nouveau_acr_hook.c` and `src/Makefile` **are** included, because they
are the hook named in this checkout's own unlock documentation and they are
kernel source, not a binary payload. No compiled module, no firmware blob and no
prebuilt llama binary was taken. `.github/`, `.gitattributes` and `.gitignore`
were not imported — they describe that repository's publication workflow, not
anything this checkout uses.
