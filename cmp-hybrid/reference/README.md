# Reference material

Third-party work incorporated for reference. None of it is compiled and none of it
changes the behaviour of this checkout. Each subtree carries its own
`PROVENANCE.md` recording source repository, commit, licence and what was and was
not taken.

| Directory                 | Source                                      | Why it is here                                                                                             |
| ------------------------- | ------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `cmpunlocker/`            | `Brazzo978/CmpUnlocker-100-210` @ `627cdfa` | CMP 100-210 SM, topology, PCIe and telemetry research; one optional CUPTI metrics patch for `llama-server` |
| `../docs/josephur-cmp-v/` | `Josephur/llama.cmp-v`                      | SM70 D256 shared-Q and dp4a routing measurements plus per-patch write-ups                                  |

The eight-patch series from `Josephur/llama.cmp-v` is vendored, blob-identical, at
`../patches/`, not here. It was not re-imported as a duplicate.

## Standing rules for this directory

- Reference material is never applied automatically to a build.
- A patch recorded here is not an applied patch. Check `git apply --check` against
  the current base before claiming it applies, and record the result in the
  relevant `PROVENANCE.md`.
- Nothing here may be summarised into a performance claim. Numbers are the
  sources' measurements on the sources' hardware.
- Retain each source's licence file. Both imports are GPL-2.0.
