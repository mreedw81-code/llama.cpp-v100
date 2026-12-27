# GPT-OSS-20B MXFP4 — evidence ledger (archived 2026-12-26)

This directory is the **immutable evidence ledger** for the GPT-OSS-20B MXFP4 work.
It is not the working tree.

- **Live, buildable engine tree:** `/home/dev/src/gpt-oss-20b-cmp/llama.cpp`
    - repo `mreedw81-code/gpt-oss-20b-cmp`, branch `virtus/gpt-oss-mxfp4`
    - base `c550d2f60bde72df19fcef1fef627895095b8ba8` (tag `b11096`, `ggml-org/llama.cpp`)
    - restored commit `7cf37e144` — 5 files, 307 insertions (62 modified + 245 new)
- **Harness:** `/home/dev/src/gpt-oss-20b-cmp/{build,scripts,bench,benchmarks,reports,deploy,logs}`
- **Weights:** `/home/dev/models/gpt-oss-20b-MXFP4.gguf` (11.27 GiB, SHA `27cd6c43…35901`),
  symlinked at `models/gpt-oss-20b-MXFP4.gguf`
- **Restore plan and full audit:** `virtus-dev/docs/gpt-oss-20b-restoration-proposal-2026-12-26.md`,
  execution record `virtus-dev/docs/gpt-oss-20b-restoration-executed-2026-12-26.md`

## Why this exists

On 2026-12-26, `merge-plan` Phase P7 deleted `/home/dev/src/gpt-oss-20b-cmp` while the
ASSIGNMENT decode gate was still unmet (81.9 of ≥90 tok/s). The text payload survived
here; the git repository did not, because the tree was a **linked worktree** of
`/home/dev/src/llama.cpp` and the snapshot tar contained no `.git`.

The surviving worktree admin dir — `HEAD` detached at `c550d2f6`, `index` byte-identical
to that commit, `logs`, `ORIG_HEAD` — was the authoritative record of the delta. It was
preserved to
`/home/dev/src/gpt-oss-20b-cmp/reports/original-worktree-git-state/` before anything
could prune the parent repo.

Do not delete this directory. Do not re-archive the live tree because it looks stray.
