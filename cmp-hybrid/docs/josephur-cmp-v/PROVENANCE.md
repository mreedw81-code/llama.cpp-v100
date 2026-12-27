# Provenance — Josephur/llama.cmp-v documentation and measurements

This directory is a verbatim import of the documentation and measurement tree of
`https://github.com/Josephur/llama.cmp-v`. It is reference material. Nothing here
is compiled, and nothing here changes the behaviour of this checkout.

## Source identity

| Field                                     | Value                                                   |
| ----------------------------------------- | ------------------------------------------------------- |
| Repository                                | `https://github.com/Josephur/llama.cmp-v`               |
| Documentation site                        | `https://josephur.github.io/llama.cmp-v/`               |
| Upstream base pinned by the author        | `4d9176092d00586775af140581bb0b558ddc4389`              |
| Public source tree recorded by the author | `902c159d30bc3ff45426bc0ca74e38deec3c5d00`              |
| Imported subtree                          | `cmp/` (minus `cmp/patches/`)                           |
| Import method                             | `git archive <tip> cmp/ \| tar -x --strip-components=1` |

The two SHAs above are copied from the author's own `manifest.json`. That file is
vendored unchanged at `cmp-hybrid/patches/manifest.json`.

## Relationship to the patches already vendored here

The eight-patch series is **not** re-imported. It is already present, blob for
blob identical to the author's copy, at `cmp-hybrid/patches/`. Verified by direct
byte comparison of all ten files (eight patches, `README.md`, `manifest.json`):
ten identical, zero differing.

The patch write-ups under `docs/patches/` were kept because they explain intent,
measured effect and known limitations for each patch. That narrative does not
exist anywhere else in this checkout.

## What this import is used for

- `docs/results/2026-09-07-sm70-d256-shared-q.md` and the CSVs and JSON beside it
  carry the author's measured SM70 D256 shared-Q, unit-rescale and unroll-4
  numbers. These are the only independent SM70 data points available for the
  routing decisions this checkout relies on.
- `docs/patches/mmq-dp4a-q4k-q5k.md` documents the short-context-only nature of
  the Q4_K/Q5_K dp4a win: about 33.7 percent at a 4K prompt and 0.09 percent at
  an exact 100K prompt. That is a caution against citing it as a long-context
  gain.
- `docs/hardware.md`, `docs/method.md` and `docs/about.md` record the card, the
  measurement method and the stated limitations of the whole series.

## Limitations stated by the author

The author records that patch application and source equivalence are checked
before compilation, and that those checks establish which source is built. They
do not certify performance or GPU correctness. Runtime telemetry instrumentation
is explicitly excluded from the published series. Treat every number in
`docs/results/` as the author's measurement on the author's card, not as a result
reproduced here.

## What was deliberately not imported

`cmp/patches/` — byte-identical duplicate, already vendored.
Anything outside `cmp/` — the rest of that fork is an unrelated llama.cpp tree.
