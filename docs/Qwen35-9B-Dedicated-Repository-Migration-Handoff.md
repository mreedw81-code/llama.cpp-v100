# Qwen3.5-9B Dedicated Repository Migration — Developer Handoff
Version 2.0 | 2026-12-26

## 1. Completed and remaining
ChatGPT verified source master dbb94ba1bb118240e32c069bf2bfc062c7fe7893 and hybrid 81f9ab2a7e66ee8f677599116843a0ba623a25af, confirmed destination absent from accessible inventory, and revised the reconciliation specification at docs/Qwen35-9B-Hybrid-Engine-Repository-Reconciliation-Completion-Plan.md (commit 1e172ebcc55c457ae3c5432cf4bbab108199423a). This handoff is committed after that revision; use the actual latest source tip, not the earlier SHA, so this document is included. No repository creation, history transfer, archive, GPU operation or service change was performed. Connector lacks repository creation/archive actions. Developer must perform all remaining steps below and the Version 2.0 specification. These documents supersede the old branch-only migration plan.

## 2. Source and destination
Source is one repository, mreedw81-code/llama.cpp-v100, with master and virtus/cmp-hybrid branches; both histories must be preserved. If another source repository is discovered, inventory its unique history and obtain confirmation before archiving it. Do not archive virtus-ide-tool or gpt-oss-20b-cmp. Destination private mreedw81-code/qwen35-9b-cmp, main from master, development from hybrid, default development. Main is stable source reference, not qualified production. Canonical checkout /home/dev/src/qwen35-9b-cmp/llama.cpp; builds, runs, benchmarks, provenance siblings. Existing models and production binaries remain untouched.

## 3. Administrative and preservation preflight
Run gh auth status; gh repo view mreedw81-code/llama.cpp-v100 --json nameWithOwner,isArchived,defaultBranchRef,viewerPermission. Verify authenticated account and write/admin rights. Inspect all local worktrees and dirty files per Q-R1. Preserve local-only commits, stashes, untracked evidence and exact production binaries before migration. Use secure backup directory with sufficient space; no secrets or weights in Git. Check destination with gh repo view; distinguish not found from permission/network errors. If destination already exists, inspect its visibility, refs and unique commits; do not overwrite. Freeze concurrent source writes during snapshot or repeat snapshot and reconcile changes before archive.

## 4. Full-history migration commands
Execute in a fresh, private backup directory (not production checkout). Set shell strict mode. Confirm every command succeeds; stop on error.
```bash
set -euo pipefail
SRC=mreedw81-code/llama.cpp-v100
DST=mreedw81-code/qwen35-9b-cmp
BACKUP="$HOME/archives/qwen35-migration-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -m 700 -p "$BACKUP"
git clone --mirror "https://github.com/$SRC.git" "$BACKUP/source.git"
cd "$BACKUP/source.git"
git fsck --full
git show-ref > "$BACKUP/source-refs.txt"
git bundle create "$BACKUP/source.bundle" --all
git bundle verify "$BACKUP/source.bundle"
sha256sum "$BACKUP/source.bundle" > "$BACKUP/source.bundle.sha256"
MASTER=$(git rev-parse refs/heads/master)
HYBRID=$(git rev-parse refs/heads/virtus/cmp-hybrid)
printf '%s\n' "$MASTER" "$HYBRID" > "$BACKUP/source-heads.txt"
git merge-base --is-ancestor "$MASTER" "$HYBRID"
```
If ancestry fails, stop and reconcile divergence explicitly; do not discard either history. Review source refs for extra branches, tags, notes, LFS and submodules. Preserve all in bundle; if unique additional refs exist, document destination disposition before proceeding. If LFS exists fetch and transfer required objects separately and verify; if submodules exist verify URLs and pinned commits. Git bundle alone does not preserve LFS, uncommitted files, issues or PR metadata. Archive source rather than delete it to retain those records.
Create destination only if confirmed absent:
```bash
gh repo create "$DST" --private --description "Virtus Qwen3.5-9B inference engine optimized for locked NVIDIA CMP 100-210 (Volta SM70)"
git remote add destination "https://github.com/$DST.git"
git push destination refs/heads/master:refs/heads/main
git push destination refs/heads/virtus/cmp-hybrid:refs/heads/development
git push destination --tags
gh repo edit "$DST" --default-branch development
git ls-remote --heads --tags destination > "$BACKUP/destination-refs.txt"
```
Do not use --mirror push: it would create obsolete branch names or push internal refs. Verify exact destination main and development SHA equal captured source heads before any destination commits. Verify all source tags transferred, including annotated tag objects. Create a fresh destination clone, run git fsck --full, compare git rev-parse origin/main^{tree} and origin/development^{tree} with source trees; compare git rev-list counts and commit reachability for both heads. Exact commit SHA equality establishes identical reachable history; retain evidence. Confirm private visibility and default branch via gh repo view "$DST" --json visibility,defaultBranchRef,isArchived. Record source/destination refs and tree hashes in SOURCE-PROVENANCE.md. Do not archive source yet.

## 5. Canonical checkout and reconciliation
Create /home/dev/src/qwen35-9b-cmp/llama.cpp from destination development only if path absent; otherwise inventory and preserve existing files. Set origin to destination and optional read-only upstream remote to actual Volta upstream; never push to upstream. Use separate build directories and leave production checkout intact. Execute Q-R3 through Q-R10 in Version 2.0 plan. Preserve Qwen H04 report and MTP harness from misplaced GPT-OSS directory, coordinate C4140 and GPT-OSS ownership, verify hashes before removing duplicates from destination active tree. Preserve source historical tree. Create VIRTUS-DEVELOPMENT.md, SOURCE-PROVENANCE.md, file map, patch register and validation reports. Correct paths, GPU preflight, NUMA and MTP merge defects. Commit to destination development. Update IDE development documentation and inactive metadata only; no production activation.
Safety: authorized Qwen GPU UUID GPU-63b23d63-5592-d47b-8c70-d12542def75b, BDF A1:00.0, serial 0322618076620, expected NUMA2. No numeric CUDA selection, no other GPU, no tensor unlock, no driver/clocks changes. Service interruptions require explicit authorization and restoration. Preserve Q4_0 K/V, 130000 context, original target/draft and MTP settings. Reproduce matched baseline and validate actual 120000-token prompt, numerical tests, token-level MTP equivalence and rollback. No new performance optimization or production deployment under this assignment.

## 6. Archive only after acceptance
Require all Version 2.0 gates except the archive operation itself to pass; verify GPT-OSS dependency and all local work preserved. Recheck source heads against snapshot. If new unique commits exist, transfer and verify them before archiving. Create annotated final source tags for both branches, push to source and destination, verify peeled SHAs. Add source README notice pointing to destination and record final source tip; if notice changes hybrid head, transfer that final commit into destination history through a reviewed merge or preserve it via a destination archive tag, verifying reachability. Preserve both original source branches. Confirm no production process depends on removing local checkout; do not remove it while in use. Then:
```bash
gh repo edit mreedw81-code/llama.cpp-v100 --description "Archived source history; active Qwen engine: mreedw81-code/qwen35-9b-cmp"
gh repo archive mreedw81-code/llama.cpp-v100 --yes
gh repo view mreedw81-code/llama.cpp-v100 --json isArchived,defaultBranchRef
git ls-remote --heads --tags https://github.com/mreedw81-code/llama.cpp-v100.git
gh repo view mreedw81-code/qwen35-9b-cmp --json isArchived,visibility,defaultBranchRef
```
Require source archived=true, both original branches retained, destination archived=false, private, default development, main/development only. Never delete source repository. If archive permission missing or any gate blocked, retain source active and report exact blocker. No forced cleanup.

## 7. Final report and rollback
Commit completion report to destination development with exact source/destination SHAs, tree hashes, bundle digest, tag verification, file ownership map, local work preservation, build and test logs, baseline comparison, safety and service restoration, IDE commit, archive status and remaining blockers. Mark each gate PASS/FAIL/BLOCKED. Reconciliation complete only when all gates including archive pass. Rollback before archive: keep source unchanged, revert destination/IDE commits normally; do not delete history. After archive, unarchive only with authorization if needed; recover from source refs/bundle. Never change production binary as part of migration. Resume original performance assignment only after verified reconciliation.
