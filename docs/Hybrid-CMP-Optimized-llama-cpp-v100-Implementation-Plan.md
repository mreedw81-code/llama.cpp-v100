# Hybrid CMP-optimized llama.cpp-v100 — Compatibility and Implementation Plan

Date: 2026-12-25
Status: approved for experimental development only; production cutover requires separate authorization.
Target: Virtus Qwen3.5-9B on dev workstation, single CMP 100-210 16 GiB SM70.

## 1. Executive conclusion and source authority

The projects share llama.cpp/GGML/CUDA/GGUF ancestry and are suitable for a selective semantic port. They are not proven merge-compatible. Do not merge entire repositories. The first two CMP patches are narrowly scoped; qualify them with existing host-path MTP before undertaking device-native MTP. No combined build or runtime benchmark has yet been performed.

- Volta upstream: https://github.com/1115714829/llama.cpp-v100
- Exact public Volta base: https://github.com/1115714829/llama.cpp-v100/commit/7e60da8311e34819b336937fd91284bdca317867
- CMP upstream: https://github.com/Josephur/llama.cmp-v
- CMP documentation: https://josephur.github.io/llama.cmp-v/
- Patch manifest: https://github.com/Josephur/llama.cmp-v/blob/HEAD/cmp/patches/manifest.json
- CMP manifest upstream base: 4d9176092d00586775af140581bb0b558ddc4389
- Manifest public source tree: 902c159d30bc3ff45426bc0ca74e38deec3c5d00 (tree, not necessarily commit).
- Fleet sources: [deployment lock](local-cmp-qwen35-9b-final-config.md), [CMP experiment report](local-cmp-qwen35-9b-mtp-tuning-experiment-report.md), [P40 historical report](qwen35-9b-mtp-tuning-experiment-report.md), [service](../deploy/local-quadro/virtus-exp-qwen35-9b.service), [gateway manifest](../fleet-gateway/manifests/models/qwen3.5-9b-exp.yaml), [tensor unlock history](cmp100-tensor-unlock-surgical.md).

The public Volta commit exists; local production additionally includes a host-path MTP patch. Verify local Git remote, ancestry, tracked and untracked changes. The earlier voideditor upstream URL was incorrect. Pin actual CMP commit and patch hashes before porting; HEAD links above are discovery references, not reproducible pins.

### Baseline and rationale

| Item | Value |
|---|---|
| Host/account | dev |
| Target GPU | CMP 100-210, SM70, 16 GiB, BDF 0000:A1:00.0, PCIe Gen1 x1 |
| Other GPUs | vision CMP 0000:04:00.0, display Quadro 0000:03:00.0; leave untouched |
| Target | /home/dev/models/Qwen3.5-9B-Q4_K_M.gguf |
| Draft | /home/dev/models/Qwen3.5-9B-MTP-ONLY-Q4_K_M.gguf |
| Engine | /home/dev/src/llama.cpp-v100/build-sm70/bin/llama-server |
| Service | virtus-exp-qwen35-9b.service, loopback 8097 |
| Active allocated context | 130000 (original repository unit 160000; actual live unit authoritative) |
| Batch / microbatch | 2048 / 2048 |
| KV | q4_0 / q4_0, Flash Attention on |
| MTP | draft-mtp, max depth 4, p-min 0.75, host-mediated |
| Concurrency | 1 |
| Historical cold 4K / 16K prefill | 345.04 / 326.01 tok/s |
| Historical 4K decode | 65.40 tok/s (128 generated tokens) |

CMP project reports single CMP Qwen3.5-9B Q4_K_XL 8192-token prefill 352.61 to 1087.33 tok/s with changed MMQ policy, essentially unchanged generation. Different weights and benchmark; not proof of hybrid speed. Patch 0001 also reports 2.36x at 128K in a six-card configuration; patch 0002 reports +33.7% at 4K and +0.09% at exact 100K. Neither is a decode claim. Prior local MTP-off result 29.43 tok/s, versus 65.4 with host MTP; preserve speculative functionality. Synthetic acceptance 85/85 is not coding quality evidence. Prior benchmark printed wall= throughput mislabeled; use actual elapsed seconds. Previous 32K/64K CMP runs not completed. Do not repeat NUMA experiments, clock changes, dual CMP or firmware unlock.

## 2. Compatibility and patch disposition

| Area | Decision |
|---|---|
| GGUF, SM70, Q4_K | shared architecture, qualify kernels |
| MMQ | Volta has prec_src1 interface and 48 KiB shared-memory guard; preserve |
| MTP | existing host patch required; public Qwen3.5 lacks device sink input |
| CUDA graphs | overlapping implementations; conditional separate port |
| Mask expansion | scheduler and KV interfaces differ; adapt causal path |
| D256 attention | only if active kernel uses it |
| Multi-GPU | exclude |

All reference patches are at https://github.com/Josephur/llama.cmp-v/tree/HEAD/cmp/patches .

| Patch | Disposition |
|---|---|
| 0001-dp4a-mmq-routing.patch | mandatory, runtime selection |
| 0002-volta-q4k-q5k-dp4a.patch | mandatory, host/device configs |
| 0003-parallel-model-load.patch | defer, startup only |
| 0004-mapped-host-bridge.patch | exclude, cross-GPU |
| 0005-research-selectors.patch | selectively port reporting only |
| 0006-prompt-graph-capture-seed.patch | conditional, isolate dependencies |
| 0007-device-side-mask-expansion.patch | later causal-mask port |
| 0008-sm70-d256-shared-q.patch | conditional on actual kernel use |

## 3. Phase 0 / H00 — Preserve production and establish provenance

Use /home/dev/src/llama.cpp-cmp-hybrid as a separate worktree; keep /home/dev/src/llama.cpp-v100 production intact. Create cmp-hybrid/{patches,benchmarks,reports,provenance,scripts} in the worktree.

```bash
PROD=/home/dev/src/llama.cpp-v100
git -C "$PROD" remote -v
git -C "$PROD" rev-parse HEAD
git -C "$PROD" status --short
git -C "$PROD" diff HEAD
git -C "$PROD" ls-files --others --exclude-standard
sha256sum "$PROD/build-sm70/bin/llama-server"
systemctl --user cat virtus-exp-qwen35-9b.service
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.total --format=csv
```

Capture active process command line, runtime library paths, model and draft SHA256, driver/toolkit versions, build cache, service drop-ins and keep-warm status. Store reviewed provenance; redact secrets. Back up untracked source including common/speculative-mtp-host.inc. A worktree does not preserve uncommitted edits. Create a reviewed source-only snapshot commit (prefer an isolated temporary index or separate copy if production checkout must remain untouched); do not commit weights, credentials or binaries. Record snapshot SHA.

```bash
cd /home/dev/src
git clone https://github.com/Josephur/llama.cmp-v.git
git -C llama.cmp-v rev-parse HEAD
git -C llama.cmp-v rev-parse HEAD^{tree}
git -C llama.cmp-v log -1
git -C llama.cpp-v100 worktree add -b virtus/cmp-hybrid \
  /home/dev/src/llama.cpp-cmp-hybrid <verified-production-snapshot-commit>
```

Replace placeholder with actual snapshot SHA; reuse existing directories only after verifying origin and revision. Hash all reference patches and retain manifest. Reproduce original source build and historical 128-token decode protocol plus new 512-token protocol. H00 gate: within 5% of historical metrics or explain discrepancy and establish a new matched control before claims.

GPU isolation: identify by UUID and BDF, expose only target with CUDA_VISIBLE_DEVICES, verify experimental enumeration (normally CUDA0). Do not rely on ordinal. No driver, firmware, clocks, system CUDA, display or vision changes. Use exclusive authorized benchmark windows; stop only target service and its keep-warm timer as needed, record previous timer state, verify target GPU free, install cleanup trap, terminate experimental PID and restore original service/timer and health on all exits. Do not change gateway routing.

## 4. Phase 1 / H01 — Runtime MMQ routing

Source: cmp/patches/0001-dp4a-mmq-routing.patch. Files: common/arg.cpp, ggml/src/ggml-cuda/mmq.cu, tests/test-arg-parser.cpp.

```bash
cd /home/dev/src/llama.cpp-cmp-hybrid
PATCH_DIR=/home/dev/src/llama.cmp-v/cmp/patches
git apply --stat "$PATCH_DIR/0001-dp4a-mmq-routing.patch"
git apply --check "$PATCH_DIR/0001-dp4a-mmq-routing.patch"
```

If check fails, manually port semantics; never force apply or replace whole files. In common_params_parser_init add --cuda-mmq {auto,force,cublas}, mapped to GGML_CUDA_MMQ_MODE and LLAMA_ARG_CUDA_MMQ. Default auto; reject invalid CLI values; CLI precedence documented; set process env before CUDA dispatch initialization. Reuse existing helper if present; otherwise setenv/_putenv_s with error checking. Preserve other arguments.

In mmq.cu ggml_cuda_should_use_mmq (public base ~432), preserve compile-time FORCE_CUBLAS/FORCE_MMQ, ggml_cuda_mmq_supports_type(type), minimum 48 KiB shared memory, architecture availability, Turing path and existing Volta MoE special case. Runtime cublas disables MMQ (not MMVQ), force selects only supported shapes after safety guards; auto retains original heuristics. Preserve prec_src1 behavior. Do not return true unconditionally. Runtime policy is process-wide; restart per arm. Build without compile-time forced dispatch for comparison.

Instrument final launch/dispatch sites with aggregated counts by GPU capability, quant type, shape, activation columns, MMQ/MMVQ/cuBLAS path and fallback cause. A parsed flag alone is not evidence. Add parser tests for all modes, invalid values, environment precedence and unchanged MTP parsing; reset process environment between tests. Confirm actual kernels with profiling or CUDA events and launch counters. Commit independently.

## 5. Phase 2 / H02 — Q4_K/Q5_K DP4A config

Source: cmp/patches/0002-volta-q4k-q5k-dp4a.patch. File ggml/src/ggml-cuda/mmq.cuh. Host ggml_cuda_mmq_get_config ~229 and device constexpr counterpart ~264 in public Volta base. The Volta signature includes ggml_prec prec_src1. Preserve Blackwell/AMD/MUSA/other branches and precision behavior.

Candidate host replacement for existing Volta branch only:

```cpp
const int compiled_arch = ggml_cuda_highest_compiled_arch(cc);
if (compiled_arch >= GGML_CUDA_CC_VOLTA) {
    if (compiled_arch < GGML_CUDA_CC_TURING &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
        return ggml_cuda_mmq_get_config_pascal_dp4a(type, J, fallback);
    }
    return ggml_cuda_mmq_get_config_ampere(type, J, fallback);
}
```

Candidate device branch:

```cpp
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#if __CUDA_ARCH__ < GGML_CUDA_CC_TURING
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        return ggml_cuda_mmq_get_config_pascal_dp4a(type, J, fallback);
    }
#endif
    return ggml_cuda_mmq_get_config_ampere(type, J, fallback);
```

These are candidate source edits, not compiled patches. Verify mmq-config-pascal.cuh, mmq-config-ampere.cuh, mmq.cuh, and actual vector-dot/kernel implementation (resolve names using git ls-files). Verify Q4_K/Q5_K tables, launch dimensions, SRAM layout, activation quantization, scales, prec_src1 and host/device configuration consistency. Check compile-time MMA selection; config-table change alone may not select DP4A. Inspect SASS with cuobjdump/nvdisasm and runtime counters. Preserve batch-one MMVQ. Add focused numerical tests against original GPU and CPU reference for actual shapes, including tails and fallback. Do not accept incorrect logits or invalid memory accesses.

Keep H00 unmodified, H01 routing only, H02 routing + config; H02 auto is not original control because patch 0002 changes config independently.

## 6. Phase 3 / H03 — Build and benchmark initial hybrid

Use existing CUDA 12.6 initially; CMP uses 12.9.2 but toolkit changes are a separate variable. Confirm flags exist and no unused CMake settings.

```bash
cd /home/dev/src/llama.cpp-cmp-hybrid
export CUDA_HOME=/home/dev/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
cmake -S . -B build-sm70 \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_NCCL=OFF \
  -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-sm70 --parallel 4
ldd build-sm70/bin/llama-server
build-sm70/bin/llama-server --version
build-sm70/bin/llama-server --help
```

Ensure experimental dynamic libraries resolve to experimental build. Run focused tests and relevant CTest suites. Experimental launcher (only after target GPU is free):

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/dev/src/llama.cpp-cmp-hybrid
GPU_UUID="$(nvidia-smi --query-gpu=uuid,pci.bus_id --format=csv,noheader |
  awk -F', *' 'tolower($2) ~ /:a1:00\.0$/ {print $1}')"
[[ "$GPU_UUID" =~ ^GPU-[0-9a-fA-F-]+$ ]] || { echo "Target GPU not uniquely identified"; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export LD_LIBRARY_PATH="$ROOT/build-sm70/bin:/home/dev/cuda-12.6/lib64"
exec numactl --cpunodebind=0 --membind=0 "$ROOT/build-sm70/bin/llama-server" \
 --model /home/dev/models/Qwen3.5-9B-Q4_K_M.gguf \
 --spec-draft-model /home/dev/models/Qwen3.5-9B-MTP-ONLY-Q4_K_M.gguf \
 --alias qwen3.5-9b-cmp-hybrid --host 127.0.0.1 --port 18097 \
 --device CUDA0 --split-mode none --main-gpu 0 --fit off --n-gpu-layers 99 \
 --ctx-size 130000 --parallel 1 --batch-size 2048 --ubatch-size 2048 \
 --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --cuda-mmq force \
 --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.75 \
 --jinja --reasoning on --reasoning-format deepseek --reasoning-budget -1 \
 --no-reasoning-preserve \
 --chat-template-kwargs '{"enable_thinking":true,"truncate_history_thinking":true}' \
 --no-webui --metrics
```

Verify GPU enumeration and compare all active production flags, including reasoning-budget-message if present. Do not use this launcher on H00 or any binary lacking new flags. Check health and logs for actual host-path MTP. Experiment matrix: A production original host MTP; B H01 auto host; C H01 force host; D H02 auto host; E H02 force host; F H02 cublas host; G H02 force no MTP; H H02 auto no MTP. Match weights, prompt counts, generation lengths, allocation and cache. Sweep microbatch 256/512/1024/2048/4096 only on winners; ensure batch >= microbatch (raise batch as explicitly separate variable for 4096). Gate: >=15% improvement in both 4K and 16K cold prefill, <=3% decode loss, MTP correct, 130K allocation, no CPU weight offload.

## 7. Phase 4 / H04 — Device-native Qwen3.5 MTP

High-risk architecture work, not direct patch. Public source links (exact base):
- https://github.com/1115714829/llama.cpp-v100/blob/7e60da8/src/models/qwen35.cpp — target hidden output ~209–218; draft input ~698–735; draft norm/head ~830–848.
- https://github.com/1115714829/llama.cpp-v100/blob/7e60da8/src/models/qwen4exp.cpp — capability ~45, target output ~602–606, device input ~645–713.
- https://github.com/1115714829/llama.cpp-v100/blob/7e60da8/common/speculative.cpp — MTP scheduler ~1910–2792; throws at ~2013–2017 if sink initialization fails.
- src/llama-context.cpp: enable_h_nextn_sink ~2034, h_nextn_sink_capture ~2470, h_nextn_sink_get ~2550, h_nextn_sink_col ~2574; llama_context_link_h_nextn ~6128.
- src/llama-graph.cpp: llm_graph_input_embd_h::set_input ~166–235, build_h_nextn_sink ~4122.
- src/llama-graph.h: t_embd_h_src ~876; src/llama-model.h: h_nextn_sink_ok ~707.

Preserve local common/speculative-mtp-host.inc and llama_get_embeddings_nextn_ith control. Add proposed --mtp-hidden-transport {host,device,auto}; default host during development. Device requires verified support or fails explicitly; auto selects before inference, never silently switches in active sequence. Route context setup and scheduler through the selected transport; do not let capability flag alone force device mode. Runtime failure invalidates/restores state before retry.

Qwen3.5 target output is normalized: cur = inpL; cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1); cb(cur,"h_nextn",-1); res->t_h_nextn=cur; then crop. Preserve this representation, dtype and crop semantics. Do not import Qwen4 hyperconnection width or residual math. Ensure graph output retained and sink copy built with correct dependency ordering; inspect build_h_nextn_sink call sites and model graph finalization.

Replace draft hidden input construction (~729–733) with equivalent conditional path, preserving surrounding token/embedding input, normalization, projection, attention, FFN and output head:

```cpp
ggml_tensor * h_embd = nullptr;
if (t_embd_h_src != nullptr) {
    GGML_ASSERT(t_embd_h_src->type == GGML_TYPE_F32);
    GGML_ASSERT(t_embd_h_src->ne[0] == static_cast<int64_t>(hparams.n_embd));
    GGML_ASSERT(h_src_cols != nullptr);
    inp->h_cols = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    inp->h_cols_src = h_src_cols + token_offset;
    ggml_set_input(inp->h_cols);
    h_embd = ggml_get_rows(ctx0, t_embd_h_src, inp->h_cols);
    ggml_set_name(h_embd, "mtp_h_input_device");
} else {
    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");
    h_embd = inp->h;
}
```

Adapt to actual graph/context signatures. Inspect mixed token/embedding batches, masked versus unmasked output rows, pending columns, token_offset, graph reuse checks and draft-ring behavior; support them correctly or reject unsupported modes before execution. Reuse existing sink lifecycle, same-device buffers and backend events. Associate rows with sequence and position; enforce producer/consumer order, bounds, lifetime, rejected row invalidation, reset/slot reuse and ring wraparound. Avoid global cudaDeviceSynchronize except diagnostics. Only after graph works set h_nextn_sink_ok=true in appropriate Qwen3.5 initialization; capability distinct from transport selection.

Correctness: compare exact host/device normalized hidden vectors for identical positions, draft and target logits, token IDs, KV and recurrent state. For depth 4 force accepted prefix 0/1/2/3/4 separately; depth 8 force 0–8 separately. Restore committed sequence then compare continuation to clean target-only replay; test cache reset, slot reuse, long context, graph capture on/off, repeated requests, EOS and partial batches. Force rejection using test harness only, never weaken target verification. Require deterministic greedy equivalence for same math and documented numerical tolerance; separately evaluate stochastic sampling and coding quality. A 4096-wide FP32 vector is 16 KiB; measure actual transfer/synchronization rather than assuming bottleneck.

Instrumentation: hidden_state_d2h_bytes, hidden_state_h2d_bytes, hidden_state_transfer_count, hidden_state_transfer_ms, backend_synchronization_count, draft_execution_ms, verification_execution_ms, rollback_execution_ms, accepted_tokens, committed_tokens. Use CUDA events and monotonic host timing. Gate: correctness, transport reduction, no excessive VRAM increase; retain host if device slower or unstable.

## 8. Phase 5 / H05 and H06 — Verification and adaptive speculation

Microbenchmark actual weight shapes with activation columns 1,2,3,4,5,6,8,12,16,32,64. Compare MMVQ, auto MMQ, CMP DP4A MMQ, cuBLAS. Measure launch/kernel and end-to-end verification; if profiler unavailable use CUDA events and dispatch counts. Keep batch-one target/draft MMVQ; select measured winner for grouped verification; large prompt uses qualified DP4A; unsupported shapes use safe fallback. Static shape/quant threshold table first, autotuning only later. Faster isolated kernel with worse cycle time is rejected.

Proposed flags --mtp-adaptive-depth, --mtp-min-depth 1, --mtp-max-depth 8. Start at 4, EWMA committed tokens / elapsed cycle; test neighboring depths in bounded windows, require meaningful improvement and hysteresis; reset after context replacement; reduce/disable speculation when sustained negative acceleration. Fixed-depth control mandatory; never alter target sampling or verification. Test depths 1/2/3/4/6/8 against same prompts. Investigate ngram-simple, ngram-map-k, ngram-mod where supported, individually then combined MTP: prompt lookup first for repeated code, neural draft fallback, target verifies every token. Confirm actual fork support; implement only if necessary and independently test. Do not blindly combine speculative implementations.

## 9. Phase 6 / H07 — Device attention masks

Source cmp/patches/0007-device-side-mask-expansion.patch. Files ggml/include/ggml-backend.h, ggml/src/ggml-backend.cpp, src/llama-input-mask-hint.h (new), src/llama-kv-cache.cpp, src/llama-memory-hybrid-idx.cpp. Identify llama_kv_cache::set_input_kq_mask and current upload. Port compact visibility hint and scheduler expansion to destination GPU; retain host fallback. Focus causal masks, exclude sparse/indexed Qwen4-specific parts unless actual graph requires them. Add proposed GGML_CUDA_CMP_DEVICE_MASK=0/1, default off until qualified; original patch has no such toggle. Preserve sequence boundaries, cache positions, padding, speculative visibility, cache moves and reset. Compare expanded masks element-by-element, verify logits and rejection. Measure H2D bytes and latency. Reuse buffers and avoid extra workspace. Illustrative FP16 dense mask size = 2 * query count * KV positions; at 2048 x 130000 ~507.8 MiB, ~2.55s at 209 MB/s if fully transferred; not measured overhead, actual shapes/dtypes/reuse may differ.

## 10. Phase 7 / H08 — Conditional graph and attention patches

0006-prompt-graph-capture-seed.patch changes ggml/src/ggml-cuda/common.cuh and ggml-cuda.cu: graph compatibility, executable instantiation, capture and evaluation. Inspect dependencies 0004/0005; extract mechanism only, do not import mapped host bridge. First capture must not incorrectly replay mutable state; ensure original computation executes exactly once, subsequent matching graphs replay safely. Validate changing lengths, pointers, cache layouts and hidden-state buffers; preserve Volta graph lifecycle. Test GGML_CUDA_PROMPT_GRAPH_CAPTURE_SEED=1 only after support verified. Separate commit, default off, retain only measured gain.

0008-sm70-d256-shared-q.patch modifies ggml/src/ggml-cuda/fattn-mma-f16.cuh. Confirm GGUF head dimensions and actual Q4_0 K/V attention dispatch. Skip if inactive. Compare reference numerical output, shared-memory usage and latency. Do not change KV precision just to activate it.

## 11. Phase 8 — Follow-on optimizations

- Shared MTP output projection: verify duplicate allocations (4096 x 248320 ~1.017B params, nominal 4-bit ~485 MiB before metadata). Qwen4 reference uses model.tok_embd ? model : *cparams.model_tgt and model.output ? model : *cparams.model_tgt. Reuse read-only buffers only when values, quantization, dimensions, placement and lifetime identical; preserve scales and ownership. Memory benefit not automatic compute gain.
- Mixed-precision draft: unchanged target, Q4/Q5/Q8 MTP head comparison, record acceptance and cycle latency; no target model substitution.
- N-gram + MTP as above; GPU-side draft sampling only if mathematically equivalent and target sampling preserved.
- Gated DeltaNet fusion: profile causal conv, activation, norm/gate and recurrent state; fuse individual operations, verify numerical state and rollback.
- Persistent prefix caching: attention KV plus valid recurrent snapshots; key by model/quant/template/token prefix and sequence ownership, invalidate on changes. See [gateway prompt routing plan](prefill-optimization/virtus-prompt-structuring-and-sticky-routing.md). Report warm effective speed separately from cold throughput.

## 12. Benchmark protocol / H09 combined candidate

Only combine independently retained changes. Use identical target/draft hashes, actual token counts, allocation 130000, matched sampling/seed (temperature 0, seed 42 for deterministic), same thermal conditions and cache policy. Cold unique non-repeating prompts, cache_prompt false where supported; warm explicitly measure reusable prefix. Prefill max_tokens=1, decode 512 tokens unless specified. Also repeat historical 128-token decode for comparability. Count actual generated tokens and report early EOS separately. Use representative real code edits, refactoring, new algorithm, reasoning, tool calls and multi-turn tasks; synthetic acceptance is not quality. Alternate control/candidate runs; report median, range and failure counts. Record TTFT, raw prefill, decode, wall seconds separately; no rate/time confusion.

| Actual prompt | Prefill reps | Decode tokens | Decode reps |
|---:|---:|---:|---:|
| 1024 | 5 | 512 | 5 |
| 4096 | 5 | 512 | 5 |
| 8192 | 5 | 512 | 5 |
| 16384 | 5 | 512 | 5 |
| 32768 | 3 | 512 | 3 |
| 65536 | 3 | 512 | 3 |
| 98304 | 3 | 256 | 3 |
| 120000 | 3 | 256 | 3 |

Run cold and warm each. Capture raw responses and logs. CSV schema:
```csv
timestamp,experiment_id,engine_commit,patch_set,gpu_uuid,model_hash,draft_hash,allocated_context,prompt_tokens,generated_tokens,batch,ubatch,kv_k,kv_v,mmq_mode,mtp_transport,draft_depth,cache_hit_tokens,prefill_tps,decode_tps,ttft_ms,wall_seconds,drafted_tokens,accepted_tokens,committed_tokens,verification_ms,draft_ms,rollback_ms,d2h_bytes,h2d_bytes,peak_vram_mib,peak_temp_c,status
```
Additionally record power, acceptance by position, exact commands, error messages and GPU residency. Quality suite: baseline vs candidate on same fixed prompts and evaluation rubric; build/test produced code where possible, verify tool names/arguments, streaming, reasoning parser and off/low/high/coder behavior, reasoning budgets, long-context retrieval and multi-turn. No material quality regression; report sample sizes and failures. Define numerical tolerances before evaluating candidates and justify them against same-math control variation.

| Metric | Historical | Minimum production | Primary | Stretch |
|---|---:|---:|---:|---:|
| 4K cold prefill | 345.04 | 600 | 1000 | 1200 |
| 16K cold prefill | 326.01 | 500 | 800 | 950 |
| 4K decode | 65.40 | 75 | 100 | 120 |

All rates tok/s. Targets not predictions. H00 baseline within 5% or explained; H01/H02 actual DP4A and correctness; H03 >=15% prefill each and <=3% decode loss; H04 device transport equivalence and reduction; H05 verified decode gain; H06 representative gain; H07 measured transfer reduction; H08 independent benefit; H09 all gates. Keep prefill wins even if independent decode work fails. For long-context decode use matched control at each length; propose no more than 3% median regression (confirm measurement noise; report all). Do not reduce context or change target to meet gates.

## 13. Blocker register and mandatory remediation

| ID | Blocker | Resolution |
|---|---|---|
| B01 | Local source differs | preserve reviewed snapshot, diff against verified public SHA |
| B02 | Patch context mismatch | manually port semantic hunks; preserve unrelated changes; focused test |
| B03 | Missing API/symbol | find local equivalent via git grep and signatures; adapt caller and callee |
| B04 | CUDA compile failure | isolate first error, source vs toolkit; separate compatible toolkit only if needed, no system changes |
| B05 | NCCL missing | keep NCCL OFF single-GPU |
| B06 | Unsupported SM70 kernel | check compiled arch, supported quant, tile and shared mem; retain fallback |
| B07 | Selector ignored | verify env precedence, compile-time overrides, final dispatch/SASS |
| B08 | MMQ numerical mismatch | check host/device tables, scale, activation layout, tails, precision; reference test |
| B09 | MTP sink init error | restore host mode, inspect capability/context linkage and graph input |
| B10 | MTP acceptance falls | compare normalized hidden vectors, token positions, output head and weights |
| B11 | Rejection corrupts output | restore recurrent/KV state, invalidate stale rows, clean replay; block deployment |
| B12 | Graph capture conflict | disable affected capture, validate pointer lifetime and shape compatibility |
| B13 | OOM | measure weights/KV/workspace/sink allocations, reuse buffers and remove duplication; no context reduction or CPU offload to qualify |
| B14 | Long-context regression | profile mask H2D, attention and recurrent snapshot costs, ring wraparound |
| B15 | Tool-calling failure | restore original template/parser/streaming schema and gateway contract |
| B16 | Thinking failure | preserve reasoning format, budget integration and gateway modes |
| B17 | Benchmark inconsistency | verify tokenizer counts, cache, timings, exact args; repeat matched test |
| B18 | Vision/display interference | abort, restore GPU isolation; never stop other services |
| B19 | Production restart failure | restore original unit/drop-ins/binary/library env and timer, verify logs and health; escalate if restoration fails |
| B20 | No performance gain | retain evidence, revert losing arm, continue independent work |

Additional specific blockers: invalid launch -> identify shape/guard; missing DP4A config -> port minimal dependencies; slow verification -> keep MMVQ; adaptive oscillation -> larger windows and hysteresis; invalid device row -> check bounds/lifetime/events; long context divergence -> check positions/ring; mask mismatch -> element-wise reference and cache visibility; no mask transfer reduction -> verify scheduler bypasses uploads; graph seed dependency -> skip if can't isolate; D256 not used -> skip. For each blocker log exact command, output, reproduction, root-cause hypothesis, corrective diff, test result and disposition. No repeated identical failing commands without changed hypothesis. Ordinary source/compiler/runtime blockers must be investigated and remediated; optional failure does not halt independent phases. Never claim blocked/skipped/untested work is done.

## 14. Deliverables and acceptance

```text
cmp-hybrid/
  README.md
  IMPLEMENTATION-STATUS.md
  SOURCE-PROVENANCE.md
  COMPATIBILITY-MATRIX.md
  BLOCKER-REGISTER.md
  PATCH-PORTING-REPORT.md
  BENCHMARK-REPORT.md
  ACCURACY-REGRESSION-REPORT.md
  PRODUCTION-QUALIFICATION.md
  ROLLBACK-PROCEDURE.md
  benchmarks/run-benchmarks.py
  benchmarks/kernel-benchmarks/
  benchmarks/prompts/
  benchmarks/results.csv
  benchmarks/raw/
  provenance/production-source.diff
  provenance/production-unit.txt
  provenance/source-revisions.json
  provenance/build-environment.txt
  scripts/build-hybrid.sh
  scripts/launch-experimental.sh
  scripts/verify-gpu-isolation.sh
  scripts/restore-production.sh
```

Commit each mechanism and focused tests independently, reference source patch and evidence, preserve upstream MIT notices and attribution. Do not commit credentials, model weights, binaries or unrelated content.

Production acceptance checklist (all mandatory for cutover):
- [ ] Reproduce current control; pin both source revisions and local patch.
- [ ] Prove actual CMP DP4A dispatch.
- [ ] 4K cold prefill >=600, 16K >=500, 4K decode >=75 tok/s.
- [ ] Support allocated 130000 and actual 120000 prompt; no material long-context regression.
- [ ] Speculative zero/partial/full rollback and clean replay correct.
- [ ] Coding accuracy, tool calling, streaming and thinking modes pass.
- [ ] No new CPU weight offloading, OOM, CUDA errors or thermal instability.
- [ ] Vision/display uninterrupted.
- [ ] Restart, health and rollback demonstrated.
- [ ] All source changes, tests and reports committed.

No production promotion without explicit authorization. Candidate not meeting all gates remains experimental. Retain independently successful commits. Final assessment: shared architecture and public revisions confirmed; selective port strongly feasible; direct merge not recommended; combined compilation, correctness and performance not yet verified.

## 15. Local AI agent assignment (copy as prompt)

You are lead CUDA inference-engine developer for Virtus Qwen3.5-9B on dev workstation. Use this entire document as authoritative implementation specification. Execute development, compilation, testing and benchmarking, not merely another proposal. Use the exact verified local Volta source snapshot (public base 7e60da8311e34819b336937fd91284bdca317867 plus host MTP patch) and pinned CMP reference. Preserve original target Q4_K_M, draft, hardware and 130000 context. Use experimental port 18097 and UUID-isolated target BDF 0000:A1:00.0. Never interfere with vision/display or run concurrent production and experimental engines on target.

Execute H00 through H09 and follow-on investigations in dependency order: source provenance and rollback; 0001 routing; 0002 host/device Q4_K/Q5_K tables; actual DP4A and microbatch benchmarking with host MTP; GPU-native Qwen3.5 transport; rollback equivalence; grouped verification; adaptive and n-gram speculation; causal device masks; conditional graph and D256 patches; compatible tensor sharing; combined candidate and full regression. Use selective semantic porting, not unrestricted merge. Preserve prec_src1, guard checks, host/device consistency, normalized Qwen3.5 hidden states and existing host fallback. Do not merely set h_nextn_sink_ok=true or assume compile success proves correctness. Keep each mechanism separately selectable or independently versioned.

Resolve ordinary blockers using Section 13: reproduce, identify root cause, make bounded correction, test, revert unsafe/losing optimization and continue independent work. Do not terminate because a patch cannot cherry-pick. No repeating identical failed calls, hiding errors or declaring untested work done. Escalate only for required permissions, hardware/driver changes, or unrecoverable production restoration. Do not modify firmware, clocks, hardware, drivers, system CUDA, production source/binaries, gateway routing or production unit. Restore service/timer after each exclusive benchmark window; no cutover without authorization.

Historical baseline 345.04/326.01 prefill and 65.40 decode. Minimum final 600/500/75; primary 1000/800/100. Targets not guarantees. Use matched controls, actual prompt counts, separate cold/warm and wall time/rates, full context ladder and real coding tasks. Preserve target verification, KV/recurrent rollback, tool calling, streaming and reasoning budgets. Record exact revisions, builds, runtime flags, token counts, throughput, TTFT, VRAM, transfer and speculation timings, correctness and disposition. Produce Section 14 deliverables; commit source/tests/scripts/reports to hybrid development branch, excluding secrets and weights. Return fastest verified candidate, measured results, remaining blockers, qualification verdict and rollback instructions. Completion means mandatory work qualified or evidence-supported blocker documented after reasonable remediation; no fabricated performance or deployment claims.
