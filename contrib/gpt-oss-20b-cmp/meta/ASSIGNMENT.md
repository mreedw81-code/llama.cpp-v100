# Development Assignment — GPT-OSS-20B MXFP4 on Locked CMP 100-210

## 1. Assignment and authoritative requirements

You are the lead CUDA inference-engine developer responsible for developing, benchmarking, optimizing and qualifying a new GPT-OSS-20B deployment for the Virtus AI fleet.

Use the accompanying **GPT-OSS-20B on Locked CMP 100-210 Development, Deployment and Performance Optimization Plan** as the authoritative implementation specification, except where explicitly superseded by this prompt.

**This prompt supersedes all previous instructions concerning GPU targeting, hardware isolation, experimental scope, KV-cache quantization, context-window implementation, benchmarking, diagnostic procedures and production qualification.**

The exclusive permitted KV-cache quantization is Q8_0 for both K and V caches.

No alternative KV-cache quantizations are authorized for any purpose.

The hardware scope and mandatory GPU isolation requirements defined in Section 6 take precedence over all other instructions in this assignment and the accompanying implementation plan.

You are responsible for executing the development assignment, resolving implementation blockers, performing experiments, optimizing performance, validating correctness and delivering a fully qualified deployment candidate.

Do not terminate the assignment after producing another research proposal.

---

## 2. Mission

Deploy and optimize the original GPT-OSS-20B MXFP4 model on the second locked NVIDIA CMP 100-210 installed in the dev workstation, exclusively targeting the physical GPU identified in Section 6.

### Primary objectives

- Achieve sustained single-request decode throughput of at least 90 tokens/sec.
- Pursue a primary decode objective of 125 tokens/sec.
- Pursue a primary cold prefill objective of 1,000 tokens/sec at a representative 4,096-token prompt.
- Implement Q8_0 exclusively for both K and V caches.
- Qualify at least 16,384 tokens of usable context.
- Pursue a primary context capacity of 32,768 tokens.
- Investigate extended context capacities of 65,536 and 131,072 tokens.
- Maintain complete GPU residency of expert weights.
- Preserve model reasoning, coding and tool-calling capabilities.
- Integrate the qualified model into the Virtus AI fleet.

Do not deploy another Qwen model.

Do not unlock the CMP 100-210.

Do not use CPU expert offloading.

Do not compromise model correctness to obtain higher benchmark results.

---

## 3. Authoritative research references

Research and use the following repositories and documented implementations:

### Primary repositories

- https://github.com/christopherrobertbrooks-tech/volta-gpt-oss
- https://github.com/ggml-org/llama.cpp
- https://github.com/Josephur/llama.cmp-v
- https://huggingface.co/ggml-org/gpt-oss-20b-GGUF
- https://github.com/mreedw81-code/virtus-ide-tool

### Documented implementation references

- https://github.com/christopherrobertbrooks-tech/volta-gpt-oss/blob/main/README.md
- https://github.com/christopherrobertbrooks-tech/volta-gpt-oss/blob/main/upstream-sm70-build-record.md
- https://github.com/christopherrobertbrooks-tech/volta-gpt-oss/blob/main/reasoning-effort.md
- https://github.com/christopherrobertbrooks-tech/volta-gpt-oss/blob/main/vs-bonsai.md

### Known blocker references

- [ggml-org/llama.cpp#29222](https://github.com/ggml-org/llama.cpp/issues/29222)
- [ggml-org/llama.cpp#29224](https://github.com/ggml-org/llama.cpp/pull/29224)
- https://github.com/ggml-org/llama.cpp/discussions/15119
- [ggml-org/llama.cpp#27720](https://github.com/ggml-org/llama.cpp/issues/27720)
- https://github.com/ggml-org/llama.cpp/discussions/18308

Read the complete relevant issue discussions, fixes and implementation records. Do not rely solely on issue titles or search-result summaries.

Verify whether reported problems have already been resolved in the selected source revision.

### Successful reference implementation

| Component | Reference configuration |
|---|---|
| Inference engine | Upstream llama.cpp |
| Commit | c550d2f60 |
| Build | b11096 |
| CUDA toolkit | 12.9.86 |
| GPU | Tesla V100 PCIe 32GB |
| Architecture | SM70 |
| Model | GPT-OSS-20B |
| Model quantization | Original MXFP4 |
| Model file | gpt-oss-20b-MXFP4.gguf |
| Model footprint | Approximately 11.27 GiB |
| Expert residency | GPU-resident |

### Published reference performance

| Benchmark | Published throughput |
|---|---:|
| PP512 | 2,460.97 tok/s |
| PP2048 | 3,940.38 tok/s |
| TG128 | 144.34 tok/s |
| TG128 with large batching | 143.24 tok/s |

These are unrestricted V100 measurements, not locked CMP measurements.

The published reference results are comparative engineering references only. They must not be represented as Q8_0 KV-cache measurements unless the original benchmark configuration independently establishes that fact.

Do not reproduce any reference benchmark using an unauthorized KV-cache quantization.

The volta-gpt-oss repository is a successful deployment reference, not a separate inference engine. Begin development using upstream llama.cpp.

---

## 4. Mandatory deployment configuration

The following requirements are authoritative and non-negotiable.

| Component | Mandatory requirement |
|---|---|
| Target GPU | nvidia-smi GPU 1 — locked CMP 100-210 |
| Target PCI BDF | 0000:04:00.0 |
| Target GPU UUID | GPU-01f138bb-3413-fd91-10c9-b91001ac6d70 |
| Target board serial | 0322018090135 |
| Target llama.cpp device | CUDA0 |
| Physical GPU count | Exactly one — designated target GPU only |
| GPU architecture | SM70 |
| GPU memory | 16 GiB nominal |
| PCIe configuration | Existing native hardware configuration |
| Model | GPT-OSS-20B |
| Model-weight quantization | Original MXFP4 |
| K-cache quantization | Q8_0 exclusively |
| V-cache quantization | Q8_0 exclusively |
| Flash Attention | Enabled and qualified |
| Initial context | 8,192 tokens |
| Minimum qualified context | 16,384 tokens |
| Primary context objective | 32,768 tokens |
| Extended context objective | 65,536 tokens |
| Maximum context objective | 131,072 tokens, subject to feasibility |
| Expert weight residency | 100% GPU |
| Concurrent inference slots | One |
| CPU expert offloading | Prohibited |
| GPU unlocking | Prohibited |
| Alternative KV-cache quantization | Prohibited |
| Automatic KV precision fallback | Prohibited |

Every model execution command must explicitly specify:

```bash
--cache-type-k q8_0 \
--cache-type-v q8_0
```

The standard experimental inference-server configuration must include:

```bash
--cache-type-k q8_0 \
--cache-type-v q8_0 \
--flash-attn on \
--n-gpu-layers 99 \
--split-mode none \
--parallel 1
```

Every model execution must additionally enforce the target GPU isolation requirements defined in Section 6.

Verify the exact flag syntax against the selected executable.

Do not rely on inference-engine defaults for KV-cache precision.

---

## 5. Exclusive Q8_0 KV-cache policy

### 5.1 Absolute quantization restrictions

Q8_0 must be used for both K and V caches throughout:

- Initial model execution.
- Engine qualification.
- Reference benchmarking.
- Performance benchmarking.
- Context-window experimentation.
- Compiler and kernel diagnostics involving model execution.
- Blocker reproduction.
- Accuracy evaluation.
- Numerical validation.
- Flash Attention qualification.
- CUDA graph experiments.
- MMQ and MMVQ experiments.
- Speculative decoding experiments.
- Sliding-window attention experiments.
- Prefix-cache experiments.
- Gateway integration testing.
- Stability testing.
- Production qualification.
- Production operation.

The following are prohibited:

- F16 KV-cache experiments.
- BF16 KV-cache experiments.
- FP8 KV-cache experiments.
- Q4_0 KV-cache experiments.
- Any other alternative KV-cache quantization.
- Mixed-precision K/V-cache experiments.
- Temporary alternative-precision KV-cache diagnostics.
- Automatic fallback to another KV-cache precision.
- Alternative-precision KV-cache accuracy controls.
- Alternative-precision KV-cache performance controls.

**There are no exceptions to this policy.**

Do not retain conflicting experimental arms from previous implementation plans.

Do not execute unauthorized experiments merely because they were included in a previous development document or an upstream reproduction procedure.

### 5.2 Scope of the quantization requirement

The Q8_0-only requirement applies specifically to stored K and V caches.

The original model-weight representation must remain MXFP4.

This requirement does not prohibit the normal internal arithmetic, accumulation precision, activation representation or temporary computation types required by a correct Q8_0 CUDA kernel implementation.

Do not misinterpret the KV-cache requirement as requiring every intermediate mathematical operation to use eight-bit arithmetic.

### 5.3 Memory-management objectives

Q8_0 provides approximately 8.5 effective bits per stored value, including quantization-block scale overhead.

The original GPT-OSS-20B MXFP4 model occupies approximately 11.27 GiB, leaving limited VRAM for runtime allocations.

Optimize the available memory for:

- Q8_0 KV caches.
- CUDA runtime allocations.
- Compute workspaces.
- Attention workspaces.
- Expert routing.
- Output buffers.
- Sampling.
- CUDA graph resources.

Measure actual model, cache and compute-buffer allocations.

Do not substitute theoretical memory calculations for measured residency.

Target at least 512 MiB of practical VRAM headroom under the maximum qualified workload. A smaller margin requires separate sustained stability evidence and explicit approval.

### 5.4 Enforcement requirements

Implement explicit Q8_0 configuration enforcement in the experimental launcher and production service launcher.

The benchmark harness must validate that both requested KV-cache types are Q8_0 before starting an experiment.

The inference service must expose or log sufficient information to verify that the actual allocated K and V caches use Q8_0.

If an engine silently substitutes another cache precision:

1. Terminate the affected experiment.
2. Mark the result invalid.
3. Record the fallback behavior.
4. Identify the source-level cause.
5. Correct the implementation.
6. Repeat the experiment using verified Q8_0/Q8_0.

Do not accept a result from an unauthorized cache configuration.

---

## 6. Hardware and existing service protection

### 6.1 HARD SCOPE RULE: EXPERIMENT GPU TARGET

**ALL experiments in this document run on exactly ONE physical GPU and NO other device.**

The exclusive authorized experiment GPU is:

- **Target GPU:** nvidia-smi GPU 1 — NVIDIA CMP 100-210, PCI bus `0000:04:00.0`, UUID `GPU-01f138bb-3413-fd91-10c9-b91001ac6d70`, board serial `0322018090135`, board P/N `900-1G500-0030-000`, GPU part `1D84-110-A1` (GV100, Volta sm_70), subsystem `10de:12b9`, NUMA node 0, behind root port `00:03.0`.
- This is the card that previously hosted the Qwen3-VL-8B vision serve.

### 6.2 Mandatory GPU scope rules

1. Do NOT run any experiment, benchmark, clock change, tensor-unlock step, or driver operation on GPU 0 (`0000:03:00.0`, Quadro P4000) or GPU 2 (`0000:A1:00.0`, CMP 100-210 serial `0322618076620`). These are off-limits for this entire session, no exceptions.

2. The Quadro P4000 (`03:00.0`) is the display GPU. Do not unload `nvidia_drm`, `nvidia_modeset`, or `nvidia_uvm`; do not stop LightDM; do not unbind or reset `03:00.0`. Doing so blanks the console.

3. The other CMP (`A1:00.0`) runs the Qwen3.5-9B serve on `:8097`. Do not stop it, do not move its workload, and do not target its BDF.

4. Because both CMP cards are indistinguishable by PCI ID (`10de:1d84`) and device name, NEVER select a GPU by name or device ID. Select ONLY by the bus ID `0000:04:00.0`, the UUID `GPU-01f138bb-3413-fd91-10c9-b91001ac6d70`, or the serial `0322018090135`, and verify all three agree before every step.

5. Before each experiment step, run:

   ```bash
   nvidia-smi --query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader
   ```

   Confirm the target UUID is present on `0000:04:00.0`. If the index, bus ID, or UUID has shifted for any reason, STOP and report. Do not proceed on an assumed mapping.

6. Any script or command that accepts a BDF, UUID, CUDA device, or GPU index MUST be pointed at the target card only. Note that llama.cpp CUDA indices skip the Quadro: the target card is llama.cpp **CUDA0**, and CUDA1 is the off-limits `A1:00.0` card. Do not confuse the two numbering schemes.

7. Stop conditions must be satisfied before experiments begin: the vision unit `virtus-cmp-qwen3vl-8b.service`, the NVIDIA persistence service, and the keepwarm timer/unit targeting the vision endpoint must all be confirmed stopped. Verify with `systemctl --user is-active` for the applicable user units, verify the NVIDIA persistence service in its actual systemd scope, and confirm an empty `nvidia-smi --query-compute-apps` result for the target UUID. If any of these is still active, stop and report instead of experimenting.

8. If an experiment requires host-wide actions (driver reload, module unload, clock daemon changes affecting all GPUs), treat it as out of scope and report before proceeding.

These rules are absolute and supersede any conflicting instruction elsewhere in this prompt or the accompanying implementation plan.

### 6.3 Authoritative GPU inventory

Inspect the actual workstation before making any changes.

The expected GPU assignments are:

| nvidia-smi index | PCI address | GPU | Assignment | Experimental scope |
|---|---|---|---|---|
| 0 | 0000:03:00.0 | Quadro P4000 | Display GPU | Strictly prohibited |
| 1 | 0000:04:00.0 | CMP 100-210 | Former Qwen3-VL-8B vision workload | Exclusive experiment GPU |
| 2 | 0000:A1:00.0 | CMP 100-210 | Existing Qwen3.5-9B deployment on port 8097 | Strictly prohibited |

The authoritative target hardware identifiers are:

| Hardware attribute | Required value |
|---|---|
| nvidia-smi index | 1 |
| llama.cpp CUDA device | CUDA0 |
| PCI BDF | 0000:04:00.0 |
| UUID | GPU-01f138bb-3413-fd91-10c9-b91001ac6d70 |
| Board serial | 0322018090135 |
| Board P/N | 900-1G500-0030-000 |
| GPU part | 1D84-110-A1 |
| Architecture | GV100 / Volta SM70 |
| PCI subsystem | 10de:12b9 |
| NUMA node | 0 |
| Root port | 00:03.0 |

Verify these assignments against the live workstation.

Execute read-only hardware and environment inspection:

```bash
nvidia-smi \
  --query-gpu=index,name,uuid,pci.bus_id \
  --format=csv,noheader

nvidia-smi \
  --query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.used \
  --format=csv

nvidia-smi \
  -i GPU-01f138bb-3413-fd91-10c9-b91001ac6d70 \
  --query-gpu=uuid,pci.bus_id,serial \
  --format=csv,noheader

nvidia-smi --query-gpu=driver_version --format=csv

lspci -Dnn | grep -i nvidia

free -h
df -h
uname -a
cat /etc/os-release

gcc --version
g++ --version
cmake --version

systemctl --user list-units --type=service
systemctl --user list-timers
```

Inspect system-level services where applicable.

Identify:

- Target CMP UUID.
- Target CMP PCI BDF.
- Target CMP serial.
- Actual usable VRAM.
- Existing GPU workloads.
- Existing model services.
- Existing keep-warm processes.
- Existing inference ports.
- NVIDIA driver version.
- Installed CUDA toolkits.
- PCIe link characteristics.

Read-only inventory inspection does not authorize experimental execution on any non-target GPU.

### 6.4 Mandatory preflight verification

Implement a dedicated GPU verification script that must execute before every experiment step.

The script must enforce:

```bash
EXPECTED_GPU_INDEX="1"
EXPECTED_GPU_BDF="0000:04:00.0"
EXPECTED_GPU_UUID="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"
EXPECTED_GPU_SERIAL="0322018090135"
```

The verification procedure must:

1. Execute the mandatory GPU inventory command.
2. Confirm the expected GPU index.
3. Confirm the expected PCI BDF.
4. Confirm the expected UUID.
5. Query the target GPU serial.
6. Confirm that the BDF, UUID and serial identify the same physical GPU.
7. Confirm that the GPU index has not changed.
8. Confirm that the protected GPUs retain their expected identities.
9. Terminate with a nonzero exit code if any required check fails.
10. Record verification results in the experiment log.

Normalize equivalent PCI domain formatting, such as `00000000:04:00.0` and `0000:04:00.0`, before comparing BDF values. Do not interpret equivalent formatting as a changed physical address.

Any actual change in the target GPU index, UUID, BDF or serial requires an immediate stop and report.

Do not automatically discover or select a replacement GPU.

Do not continue using cached or assumed hardware mappings.

### 6.5 Mandatory service and process stop conditions

Before experimental execution begins, verify that all required stop conditions have been satisfied.

Check the vision service:

```bash
systemctl --user is-active virtus-cmp-qwen3vl-8b.service
```

Identify the exact existing keepwarm timer and unit targeting the former vision endpoint.

Check their states using:

```bash
systemctl --user is-active <verified-vision-keepwarm-timer>
systemctl --user is-active <verified-vision-keepwarm-service>
```

Identify the NVIDIA persistence service and verify its state in the correct systemd scope.

For a system-level NVIDIA persistence service, use:

```bash
systemctl is-active nvidia-persistenced.service
```

If a differently named or user-scoped persistence service is configured, inspect and verify that actual service instead.

Confirm that:

- The former vision inference service is stopped.
- The vision-specific keepwarm timer is stopped.
- The vision-specific keepwarm service is stopped.
- The NVIDIA persistence service is stopped.
- No compute application is running on the designated target GPU before experimental execution begins.

Verify target GPU compute applications using:

```bash
nvidia-smi \
  -i GPU-01f138bb-3413-fd91-10c9-b91001ac6d70 \
  --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory \
  --format=csv,noheader
```

The target GPU must have no pre-existing compute applications before the initial experimental launch.

If any mandatory stop condition is not satisfied, STOP and report instead of experimenting.

Do not automatically stop an active NVIDIA persistence service or perform host-wide changes to satisfy these conditions.

Do not stop a keepwarm service associated with the protected Qwen3.5-9B deployment.

If the NVIDIA persistence service cannot be confirmed stopped without an out-of-scope host-wide action, report the blocker before proceeding.

Once an authorized experimental model server has been started, subsequent experiment checks may recognize that explicitly identified experimental process. Unexpected or unrelated target-GPU processes remain prohibited.

### 6.6 Mandatory CUDA isolation

Use the exact authorized target UUID:

```bash
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"
```

Every CUDA execution environment must expose exactly one physical GPU to the experimental process.

The authorized GPU must appear as CUDA0 within the isolated experimental process.

Do not confuse:

- nvidia-smi GPU 1 — authorized experiment GPU.
- llama.cpp CUDA0 — authorized experiment GPU.
- nvidia-smi GPU 2 — prohibited Qwen3.5-9B GPU.
- llama.cpp CUDA1 in the existing unisolated llama.cpp mapping — prohibited Qwen3.5-9B GPU.
- nvidia-smi GPU 0 — prohibited Quadro P4000 display GPU.

Never select a GPU using its device name or PCI device ID.

Never rely exclusively on numerical GPU indices.

Every script that launches a CUDA process must verify the target physical UUID, BDF and serial before execution.

If an experimental process detects more than one visible CUDA device, stop the process and report the isolation failure.

### 6.7 Hardware and existing service protection

Do not:

- Unlock either GPU.
- Modify GPU firmware.
- Modify GPU clocks.
- Modify PCIe configuration.
- Replace or reload the NVIDIA driver.
- Change system-wide CUDA installations.
- Unload nvidia_drm.
- Unload nvidia_modeset.
- Unload nvidia_uvm.
- Stop LightDM.
- Unbind or reset the Quadro P4000.
- Stop the existing Qwen3.5 service.
- Move the existing Qwen3.5 workload.
- Target the protected CMP at 0000:A1:00.0.
- Interfere with the display GPU.
- Disrupt unrelated inference services.
- Make host-wide clock daemon changes.
- Change production gateway routing without authorization.

Do not perform experimental operations on the protected GPUs under any circumstances.

Do not restore the former vision service, its keepwarm timer or its keepwarm unit while experimental work is ongoing.

Any restoration following completion of the experimental session must occur only when explicitly authorized and must remain within the hardware scope defined in this section.

Host-wide service changes, driver operations and persistence-service changes are outside the authorized experimental scope and must be reported before proceeding.

---

## 7. Development environment preparation

Create an isolated development workspace.

Proposed structure:

```text
/home/dev/src/gpt-oss-20b-cmp/
├── references/
├── llama.cpp/
├── models/
├── scripts/
├── benchmarks/
│   ├── prompts/
│   ├── raw/
│   └── results/
├── provenance/
└── reports/
```

Use existing shared model storage where appropriate.

Avoid duplicate model downloads.

Capture complete environment provenance before changing the development environment.

### 7.1 CUDA toolkit

Preferred toolkit:

```bash
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

Verify:

```bash
"$CUDA_HOME/bin/nvcc" --version
"$CUDA_HOME/bin/nvcc" --list-gpu-arch
```

Confirm support for compute_70.

CUDA 12.9.86 is the successful reference configuration.

An existing compatible CUDA 12.x toolkit may be evaluated if necessary.

Do not use CUDA 13.x to compile the SM70 engine.

Do not replace existing fleet runtime libraries or the system-wide CUDA symlink.

Compile and execute a minimal SM70 CUDA test before building the inference engine.

Before executing the CUDA test, run the mandatory GPU identity verification and enforce the target UUID isolation defined in Section 6.

Resolve basic CUDA execution failures before proceeding.

Do not resolve CUDA failures through host-wide driver reloads, module unloading or operations affecting protected GPUs.

---

## 8. Reproduce the successful upstream build

### 8.1 Retrieve source repositories

```bash
ROOT=/home/dev/src/gpt-oss-20b-cmp

mkdir -p "$ROOT/references"

git clone \
  https://github.com/christopherrobertbrooks-tech/volta-gpt-oss.git \
  "$ROOT/references/volta-gpt-oss"

git clone \
  https://github.com/Josephur/llama.cmp-v.git \
  "$ROOT/references/llama.cmp-v"

git clone \
  https://github.com/ggml-org/llama.cpp.git \
  "$ROOT/llama.cpp"
```

If directories already exist, inspect and preserve their contents rather than overwriting them.

### 8.2 Pin the successful source revision

```bash
cd "$ROOT/llama.cpp"

git checkout --detach c550d2f60

git rev-parse HEAD

git merge-base --is-ancestor b1c2863e2 HEAD
```

Confirm the ancestor check succeeds.

The selected revision must contain the known SM70 load_ldmatrix compilation fix.

Create a dedicated development branch.

Record the full commit SHA.

### 8.3 Build Engine A

```bash
cmake -S "$ROOT/llama.cpp" \
  -B "$ROOT/llama.cpp/build-sm70-reference" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=70

cmake --build \
  "$ROOT/llama.cpp/build-sm70-reference" \
  --parallel 4
```

If necessary, disable NCCL for the single-GPU build using the appropriate supported build option.

Reduce parallel compilation jobs if host memory becomes a constraint.

Do not introduce source-level performance modifications into the initial reference build.

If Q8_0 attention support requires an additional supported build option, create and document the necessary build configuration. Do not execute the model with another KV-cache precision.

### 8.4 Verify the resulting engine

Verify:

- Successful compilation.
- llama-server binary.
- llama-bench binary.
- Required CUDA libraries.
- SM70 machine code.
- Correct runtime-library resolution.
- Exclusive target GPU visibility.
- Required Q8_0 attention support.

Use ldd and cuobjdump as appropriate.

Record all build commands, compiler versions, configuration flags and executable hashes.

All GPU-based build validation and runtime tests must comply with Section 6.

---

## 9. Download and validate GPT-OSS-20B

Use the authoritative model artifact:

```text
Repository: ggml-org/gpt-oss-20b-GGUF
File: gpt-oss-20b-MXFP4.gguf
```

Download the model using a verified Hugging Face repository revision.

```bash
hf download \
  ggml-org/gpt-oss-20b-GGUF \
  --local-dir "$ROOT/models" \
  --include 'gpt-oss-20b-MXFP4.gguf'
```

Verify the exact filename and repository revision before downloading.

Record:

- Model repository.
- Repository revision.
- File size.
- SHA256.
- Tensor inventory.
- Architecture metadata.
- Maximum model-supported context.
- Quantization distribution.

Preserve the original MXFP4 model weights.

Do not requantize the model.

Do not expand the full model into another weight representation.

Do not substitute a different GPT-OSS checkpoint.

---

## 10. Mandatory initial Q8_0 model execution

The first model execution must use Q8_0 for both K and V caches.

Start at an allocated context of 8,192 tokens with conservative batch and microbatch settings.

Before launching the model:

1. Execute the mandatory GPU identity verification.
2. Confirm the required service stop conditions.
3. Confirm the target GPU has no pre-existing compute applications.
4. Enforce the authorized GPU UUID through CUDA_VISIBLE_DEVICES.
5. Verify that the target GPU is the only visible CUDA device.

Proposed initial configuration:

```bash
BIN="$ROOT/llama.cpp/build-sm70-reference/bin"

MODEL="$ROOT/models/gpt-oss-20b-MXFP4.gguf"

export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"

"$BIN/llama-server" \
  --model "$MODEL" \
  --alias gpt-oss-20b-cmp-exp \
  --host 127.0.0.1 \
  --port 18120 \
  --n-gpu-layers 99 \
  --split-mode none \
  --ctx-size 8192 \
  --parallel 1 \
  --batch-size 1024 \
  --ubatch-size 512 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --jinja \
  --reasoning-effort medium \
  --no-webui \
  --metrics
```

Verify flag syntax and port availability.

Where supported, disable automatic memory fitting if it would silently change context allocation, GPU placement or required execution characteristics.

Verify actual:

- GPU layer placement.
- Expert tensor placement.
- Model-buffer allocation.
- K-cache quantization.
- V-cache quantization.
- KV-buffer allocation.
- Compute-buffer allocation.
- Flash Attention execution.
- Peak VRAM.
- Remaining VRAM.
- Target GPU UUID.
- Exclusive use of the authorized physical GPU.

Do not proceed to higher context capacities until the initial Q8_0 implementation is functional and correct.

---

## 11. Mandatory Q8_0 kernel qualification

Verify that the SM70 CUDA backend correctly supports:

- Q8_0 K-cache allocation and storage.
- Q8_0 V-cache allocation and storage.
- Quantized Flash Attention.
- GPT-OSS full-attention layers.
- GPT-OSS sliding-window attention layers.
- Cache updates during prefill.
- Cache updates during decode.
- Cache position management.
- Long-context attention.
- Multi-turn prefix reuse.
- CUDA graph compatibility where applicable.

Inspect relevant source implementations under:

```text
ggml/src/ggml-cuda/
src/llama-kv-cache.cpp
src/llama-context.cpp
```

Resolve exact paths and function locations against the selected revision.

Investigate:

- Flash Attention dispatch.
- Quantized attention template instantiations.
- SM70 architecture guards.
- Attention head dimensions.
- Q8_0 key and value packing.
- Quantization-scale handling.
- Cache alignment requirements.
- Dequantization operations.
- Sliding-window visibility masks.

If additional build options or kernel instantiations are required, implement or enable the correct SM70-supported path.

Do not bypass CUDA architecture compatibility checks.

Do not introduce unsupported native instructions.

Do not resolve an implementation issue by changing KV-cache precision.

All GPU kernel qualification must execute exclusively on the authorized target GPU and comply with the mandatory preflight verification in Section 6.

---

## 12. Q8_0 blocker-resolution procedure

If Q8_0 execution fails, follow this procedure exclusively.

1. Capture the complete error, command, source revision and runtime configuration.
2. Reproduce the failure using Q8_0/Q8_0 at a smaller diagnostic context.
3. Reduce batch and microbatch sizes where appropriate.
4. Verify actual VRAM allocation and available memory.
5. Verify the requested and actual K/V-cache formats.
6. Inspect the failing CUDA operation.
7. Inspect the selected Flash Attention kernel.
8. Inspect the relevant quantized attention template instantiation.
9. Identify unsupported dimensions, alignment or memory-layout conditions.
10. Inspect Q8_0 K-cache operations independently using operation-level tests.
11. Inspect Q8_0 V-cache operations independently using operation-level tests.
12. Research upstream issues, patches and fixes.
13. Implement a targeted correction.
14. Validate Q8_0 kernel output against an independently calculated mathematical reference.
15. Reexecute Q8_0/Q8_0 model inference.
16. Repeat accuracy, stability and context qualification.
17. Document the final resolution and supporting evidence.

Independent mathematical reference calculations are permitted for kernel unit tests. They must not involve launching the inference model with an unauthorized KV-cache format.

Never change either K-cache or V-cache quantization during blocker isolation.

Do not introduce an alternative-precision diagnostic experiment.

All GPU diagnostics, blocker reproductions, kernel tests and model executions must target the designated CMP exclusively.

Do not attempt to reproduce a target-GPU blocker on the Quadro P4000 or the protected Qwen3.5-9B CMP.

Do not perform host-wide actions to resolve a blocker.

If a correct Q8_0 implementation cannot be achieved, classify the issue as an unresolved mandatory deployment blocker.

Do not conceal the failure through fallback behavior.

---

## 13. Authoritative context-window implementation

### 13.1 Mandatory context experiment matrix

Execute the following experiments in ascending context order.

| ID | Allocated context | K-cache | V-cache | Purpose |
|---|---:|---|---|---|
| M01 | 8,192 | Q8_0 | Q8_0 | Initial functional qualification |
| M02 | 16,384 | Q8_0 | Q8_0 | Minimum deployment capacity |
| M03 | 32,768 | Q8_0 | Q8_0 | Primary deployment capacity |
| M04 | 65,536 | Q8_0 | Q8_0 | Extended-context qualification |
| M05 | 131,072 | Q8_0 | Q8_0 | Maximum-context feasibility |

No alternative cache-precision arms are authorized.

Additional intermediate context capacities may be investigated exclusively using Q8_0/Q8_0.

Useful intermediate capacities include:

```text
12,288
24,576
49,152
98,304
114,688
```

Use these where necessary to identify the practical memory or performance boundary.

Every context experiment must execute exclusively on the authorized target GPU and must be preceded by the mandatory GPU identity verification.

### 13.2 Context qualification requirements

A context window is not qualified merely because the server starts successfully.

For each context capacity, validate:

- Successful model loading.
- Full expert GPU residency.
- Verified Q8_0 K/V allocation.
- Actual representative prompt processing.
- Sustained output generation.
- Near-capacity workloads.
- Information retrieval accuracy.
- Instruction retention.
- Exact source-code retrieval.
- Multi-turn behavior.
- Cache-position correctness.
- Attention-mask correctness.
- Peak VRAM.
- Remaining VRAM.
- Absence of CUDA errors.
- Absence of OOM failures.

Do not execute larger context configurations blindly following an allocation failure.

Determine the actual memory constraint and evaluate safe intermediate capacities.

Do not silently omit an infeasible experiment.

Record the reason and supporting evidence.

### 13.3 Production context selection

The production context must be selected from the fully qualified Q8_0/Q8_0 configurations.

The minimum acceptable deployment context is 16,384 tokens.

The primary target is 32,768 tokens.

The extended target is 65,536 tokens.

Evaluate 131,072 tokens where the model, engine and available hardware memory permit.

Do not automatically select the largest allocatable context.

Select the largest appropriate context that preserves the required performance, stability and correctness characteristics.

A larger context obtained by changing KV-cache precision is prohibited.

A larger context obtained by using another physical GPU or distributing the model across multiple GPUs is prohibited.

---

## 14. Baseline performance benchmarking

Establish the initial reference benchmark using the unmodified upstream engine and Q8_0/Q8_0.

Before each benchmark, execute the mandatory GPU verification procedure defined in Section 6.

Example:

```bash
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"

"$BIN/llama-bench" \
  -m "$MODEL" \
  -ngl 99 \
  -fa 1 \
  -ctk q8_0 \
  -ctv q8_0 \
  -p 512 \
  -n 128 \
  -r 5
```

Then:

```bash
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"

"$BIN/llama-bench" \
  -m "$MODEL" \
  -ngl 99 \
  -fa 1 \
  -ctk q8_0 \
  -ctv q8_0 \
  -b 4096 \
  -ub 2048 \
  -p 2048 \
  -n 128 \
  -r 5
```

Verify the exact llama-bench flags against the pinned executable.

If llama-bench cannot explicitly enforce Q8_0 for both K and V caches, correct the benchmark harness or use an alternative verified server-based benchmark.

Do not execute llama-bench with an unauthorized default cache configuration.

If large batching exceeds available VRAM, document the failure and repeat with an appropriate smaller microbatch.

Do not describe these Q8_0 measurements as exact reproductions of the published V100 benchmark unless all relevant reference settings match.

Record the differences.

All subsequent optimized engines must be compared against the initial Q8_0/Q8_0 upstream baseline.

---

## 15. Independent engine development configurations

Develop and retain independently testable engine configurations.

| Engine | Configuration | Purpose |
|---|---|---|
| A | Unmodified upstream reference | Establish Q8_0 baseline |
| B | Upstream with forced MMQ | Investigate locked CMP quantized execution |
| C | Selective CMP-specific optimizations | Improve identified bottlenecks |
| D | CUDA VMM-disabled build | Resolve allocation incompatibility |
| E | Optional newer SM70-compatible upstream revision | Evaluate subsequent fixes and optimizations |

Every model execution across all engine configurations must use Q8_0/Q8_0.

Every GPU experiment across all engine configurations must execute exclusively on the authorized physical GPU defined in Section 6.

Do not immediately rewrite CUDA kernels.

Do not perform an unrestricted merge of llama.cmp-v into the GPT-OSS engine.

Implement selective source-level changes supported by profiling evidence.

Create independent commits for each optimization.

Maintain a known-working baseline throughout development.

Do not combine unqualified optimizations into a single experimental build.

---

## 16. Forced-MMQ development

Build a separate forced-MMQ engine.

```bash
cmake -S "$ROOT/llama.cpp" \
  -B "$ROOT/llama.cpp/build-sm70-mmq" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FORCE_MMQ=ON \
  -DGGML_CUDA_FORCE_CUBLAS=OFF

cmake --build \
  "$ROOT/llama.cpp/build-sm70-mmq" \
  --parallel 4
```

Compare automatic kernel selection and forced MMQ using identical Q8_0/Q8_0 settings.

Evaluate a separate forced-cuBLAS control only where profiling demonstrates a useful diagnostic purpose and always with Q8_0/Q8_0 caches.

### MMQ experiment matrix

| ID | Kernel policy | K-cache | V-cache |
|---|---|---|---|
| K01 | Automatic | Q8_0 | Q8_0 |
| K02 | Forced MMQ | Q8_0 | Q8_0 |
| K03 | Forced cuBLAS, if useful | Q8_0 | Q8_0 |
| K04 | Automatic with optimized microbatch | Q8_0 | Q8_0 |
| K05 | Forced MMQ with small microbatch | Q8_0 | Q8_0 |
| K06 | Forced MMQ with large microbatch | Q8_0 | Q8_0 |

Do not assume forced MMQ will improve batch-one decode.

Retain existing MMVQ execution where measured results demonstrate that it is faster.

---

## 17. MXFP4 source-level optimization

Investigate the existing CUDA implementation before introducing new kernels.

Relevant verified source locations at the pinned revision include:

```text
ggml/src/ggml-cuda/mmq.cu
ggml/src/ggml-cuda/mmvq.cu
ggml/src/ggml-cuda/ggml-cuda.cu
ggml/src/ggml-cuda/CMakeLists.txt
```

Investigate the following:

- Existing MXFP4 matrix multiplication.
- Existing MXFP4 matrix-vector multiplication.
- DP4A integer execution.
- Indexed MoE matrix dispatch.
- Expert routing.
- Expert gate/up/GLU fusion.
- Host synchronization.
- CUDA graph compatibility.
- GPU-side sampling.
- Packed expert-weight memory access.

Relevant functions include:

```cpp
ggml_cuda_mul_mat_id_needs_sync(...)
ggml_cuda_mul_mat_id(...)
vec_dot_mxfp4_q8_1(...)
```

Verify actual function locations against the source revision.

### Mandatory development rules

- Preserve the MXFP4 block representation.
- Preserve model quantization scales.
- Preserve correct expert selection and weighting.
- Do not enable Blackwell-native FP4 instructions on SM70.
- Do not blindly apply Q4_K/Q5_K kernel modifications to MXFP4.
- Do not remove synchronization requirements without implementing the corresponding correct replacement.
- Do not force CUDA graph capture across unsupported execution paths.

### Runtime instrumentation

Implement instrumentation sufficient to report:

```text
mxfp4_mmq_calls
mxfp4_mmvq_calls
mxfp4_cublas_calls
moe_dispatch_calls
moe_fallback_calls
moe_host_sync_count
expert_gate_up_fusion_count
cuda_graph_replay_count
cuda_graph_rejection_count
```

These are proposed counter names.

Include relevant matrix shapes, quantization types and activation-column counts.

Instrument actual dispatch sites rather than relying solely on selection heuristics.

---

## 18. Selective CMP-specific development

Research the llama.cmp-v project and identify optimizations relevant to GPT-OSS-20B.

Prioritize:

- Runtime MMQ policy selection.
- DP4A execution routing.
- GPU-resident expert dispatch.
- Host synchronization reduction.
- CUDA graph compatibility.
- GPU-native attention-mask expansion.
- Reduced PCIe data movement.

Where a runtime MMQ selector is useful, investigate implementing equivalent controls:

```text
--cuda-mmq auto
--cuda-mmq force
--cuda-mmq cublas
```

Inspect the actual upstream patch and source implementation before porting it.

Preserve supported-quantization checks and architecture guards.

Do not blindly apply patches created for a different upstream source revision.

Do not assume Qwen-specific kernel improvements automatically benefit GPT-OSS.

All ported changes must be evaluated using Q8_0/Q8_0 caches.

---

## 19. Prefill optimization

Investigate:

- Automatic versus forced MMQ.
- MXFP4-specific matrix multiplication.
- DP4A execution paths.
- Batch optimization.
- Microbatch optimization.
- Quantized Flash Attention.
- GPU-resident attention-mask expansion.
- CUDA graph execution.
- MoE expert dispatch.
- Reduced host-to-device transfers.
- Reduced synchronization.

Test microbatch sizes:

```text
128
256
512
1024
2048
4096
```

Maintain batch size greater than or equal to microbatch size.

Introduce additional sizes where profiling identifies a specific opportunity.

Do not execute configurations exceeding available VRAM without a documented feasibility assessment.

Measure the independent impact of each optimization.

All experiments must use Q8_0/Q8_0.

---

## 20. Decode optimization

Investigate:

- MXFP4 MMVQ execution.
- Packed expert-weight memory access.
- GPU-resident expert selection.
- GPU-native expert dispatch.
- MoE dispatch synchronization.
- Existing gate/up/GLU fusion.
- CUDA graph replay.
- GPU-side sampling.
- Q8_0 KV-cache memory traffic.
- Q8_0 attention dequantization overhead.
- Kernel-launch overhead.
- PCIe transfer overhead.
- N-gram speculative decoding.

Do not assume a particular kernel optimization improves decode until measured.

Profile actual runtime execution and identify the dominant bottlenecks.

Test backend sampling where supported.

Verify that it preserves:

- Correct sampling.
- Harmony parsing.
- Streaming output.
- Tool calls.
- Structured output.
- Request cancellation.

Do not assume GPT-OSS contains Qwen-style MTP heads.

Investigate inexpensive n-gram or prompt-lookup speculation where supported by the selected engine.

Require target-model verification of proposed tokens.

Do not introduce a separate neural draft model unless its memory feasibility and performance benefit are established and the change is explicitly approved.

Any authorized neural draft model must execute on the same designated physical GPU. Do not allocate a draft model to either protected GPU.

Distinguish speculative acceptance gains from ordinary target-model decode throughput.

---

## 21. Sliding-window attention and prefix-cache implementation

GPT-OSS uses full-attention and sliding-window attention layers.

Preserve their original visibility semantics.

Investigate:

- Compact SWA allocation.
- Full SWA allocation.
- Prefix caching.
- Partial prefix reuse.
- Repeated conversations.
- Long-context cache-position management.
- Context shifting where supported.
- GPU-native attention-mask generation.

Execute the following matrix:

| ID | Full SWA cache | Prefix caching | K-cache | V-cache |
|---|---|---|---|---|
| SWA-A | Disabled | Disabled | Q8_0 | Q8_0 |
| SWA-B | Disabled | Enabled | Q8_0 | Q8_0 |
| SWA-C | Enabled | Disabled | Q8_0 | Q8_0 |
| SWA-D | Enabled | Enabled | Q8_0 | Q8_0 |

Use a controlled common context that fits every feasible comparison.

Record:

- Allocated VRAM.
- Peak VRAM.
- Prompt reprocessing.
- Cache-hit tokens.
- TTFT.
- Prefill throughput.
- Decode throughput.
- Output correctness.
- Multi-turn correctness.
- Exact retrieval accuracy.

Do not automatically enable full SWA caching if it substantially reduces the qualified context capacity.

If prefix reuse produces incorrect attention state, malformed Harmony output or inconsistent answers, investigate the root cause.

Temporarily disabling unsafe prefix reuse is permitted while implementing a correct solution, provided all model execution continues to use Q8_0/Q8_0.

Never trade correctness for higher benchmark throughput.

---

## 22. Mandatory benchmark matrix

Use actual tokenizer-measured prompt lengths.

Do not treat allocated context as equivalent to actual prompt length.

All tests must use Q8_0 for both caches.

All benchmarks must execute on exactly one physical GPU: the authorized CMP at PCI BDF 0000:04:00.0.

Execute the mandatory GPU identity verification before every benchmark arm.

| Actual prompt tokens | Generated tokens | Minimum repetitions |
|---:|---:|---:|
| 512 | 128 / 512 | 5 |
| 2,048 | 512 | 5 |
| 4,096 | 512 / 2,048 | 5 |
| 8,192 | 512 | 5 |
| 16,384 | 512 / 2,048 | 5 |
| 32,768 | 512 / 2,048 | 3 |
| 65,536 | 512 | 3 |
| 98,304 | 256 / 512 | 3 |
| 120,000 | 256 / 512 | 3 |

Execute only combinations fitting within the allocated context.

Account for:

- System instructions.
- User input.
- Conversation history.
- Tool definitions.
- Chat-template tokens.
- Reasoning tokens.
- Generated answer tokens.

For every qualified context allocation, include a near-capacity workload.

For example, qualification of a 32,768-token context must include a representative prompt and output combination approaching that total capacity.

Do not attempt to process a full 32,768-token prompt plus additional output within a 32,768-token allocation.

### Required measurement categories

Report separately:

- Cold prefill.
- Warm prefill.
- Isolated TG128.
- Sustained TG512.
- Sustained 2,048-token generation.
- Decode at short context.
- Decode at representative long context.
- Time to first token.
- End-to-end task completion time.
- Reasoning-token generation.
- Final-answer generation.
- Speculative decoding performance.
- Peak VRAM.
- Thermal behavior.
- Stability.

Do not combine cached and uncached measurements into one throughput figure.

Do not report aggregate multi-request throughput as single-request decode throughput.

---

## 23. Performance acceptance requirements

| Metric | Minimum | Primary | Stretch |
|---|---:|---:|---:|
| 4K cold prefill | 500 tok/s | 1,000 tok/s | 1,500 tok/s |
| 16K cold prefill | 350 tok/s | 700 tok/s | 1,000 tok/s |
| Short-context sustained TG512 | 90 tok/s | 125 tok/s | 145 tok/s |
| 4K-context sustained decode | 90 tok/s | 110 tok/s | 130 tok/s |
| 16K-context sustained decode | Characterize | 90 tok/s | 110 tok/s |
| Qualified context | 16,384 | 32,768 | 65,536–131,072 |
| K-cache | Q8_0 | Q8_0 | Q8_0 |
| V-cache | Q8_0 | Q8_0 | Q8_0 |
| Expert GPU residency | 100% | 100% | 100% |
| Physical GPU count | 1 | 1 | 1 |

The overarching primary short-context decode objective remains 125 tok/s.

The mandatory minimum sustained single-request decode requirement is 90 tok/s at a representative 4,096-token prompt.

The minimum usable context requirement is 16,384 tokens.

Both requirements must be achieved simultaneously in the same qualified Q8_0/Q8_0 deployment configuration on the single authorized physical GPU.

Do not qualify separate configurations that individually satisfy only one requirement.

For performance qualification:

- Report median throughput.
- Report minimum and maximum throughput.
- Report run-to-run variation.
- Report actual generated-token counts.
- Report actual prompt-token counts.
- Report context allocation.
- Report reasoning effort.
- Report the exact engine configuration.

If a threshold cannot be achieved, report the measured outcome, remaining bottleneck and explicit development recommendations.

Do not fabricate results.

Do not represent engineering estimates as measured performance.

---

## 24. Accuracy and correctness qualification

Establish the unmodified upstream Q8_0/Q8_0 engine as the accuracy and correctness baseline.

All optimized configurations must be compared against this baseline using identical original MXFP4 weights and Q8_0/Q8_0 caches.

Do not execute an alternative-precision KV-cache accuracy control.

Use independently established ground-truth answers, executable test cases and numerical reference calculations where appropriate.

### Required accuracy test categories

| Category | Required validation |
|---|---|
| Coding | Executable code-generation tests |
| Debugging | Identification and correction of known defects |
| Reasoning | Independently verified correct answers |
| Structured output | Valid JSON and schema compliance |
| Tool calling | Correct tool selection and arguments |
| Tool results | Correct interpretation of returned results |
| Long-context retrieval | Accurate retrieval across context positions |
| Exact retrieval | Function signatures, identifiers and code fragments |
| Multi-file reasoning | Relationships between source files |
| Instruction retention | Preservation of earlier requirements |
| Sliding-window attention | Correct attention boundaries |
| Prefix reuse | Correct repeated-conversation behavior |
| Cache positions | Correct position management |
| Context overflow | Explicit and correct handling |
| Streaming | Complete and correctly parsed output |
| Cancellation | Correct termination and resource cleanup |

Use sufficiently varied tests rather than relying on a small number of successful prompts.

Use matched seeds, prompts, sampling parameters and context settings when comparing engine revisions.

Where technically practical, compare logits and token probabilities against the established Q8_0 upstream baseline.

Do not require bit-identical output across independently optimized floating-point implementations unless the operation specifically requires exact equivalence.

Investigate material accuracy regressions.

Revert or correct optimizations producing unacceptable changes.

Do not accept faster inference at the expense of required model capabilities.

---

## 25. GPT-OSS reasoning and Harmony implementation

GPT-OSS requires architecture-specific request and response handling.

Support:

```text
reasoning_effort: low
reasoning_effort: medium
reasoning_effort: high
```

Default to medium reasoning effort.

Use low reasoning effort for suitable mechanical tasks.

Do not assume Qwen's enable_thinking parameter controls GPT-OSS.

Do not represent low reasoning effort as a true reasoning-disabled mode unless independently established.

Validate:

- Harmony chat formatting.
- Analysis-channel handling.
- Final-answer extraction.
- Reasoning-content separation.
- Tool-call parsing.
- Streaming tool-call names.
- Streaming tool-call arguments.
- Multiple tool calls.
- Tool results.
- Subsequent assistant responses.
- JSON validity.
- Finish reasons.
- Token accounting.

Never forward malformed tool-call arguments to local tools.

For empty final content:

1. Inspect finish_reason.
2. Inspect completion-token usage.
3. Determine whether the output budget was exhausted during reasoning.
4. Distinguish truncation from incorrect reasoning.
5. Repeat with a suitable authorized output budget where context capacity permits.

Record finish_reason for every scored response.

A successful model response must not be classified as incorrect solely because reasoning consumed the available output budget before the final channel was generated. Report the result as incomplete or truncated.

All reasoning and Harmony experiments must use Q8_0/Q8_0.

---

## 26. Known blocker-resolution matrix

You are responsible for resolving ordinary compiler, CUDA, source-level, allocation, model-loading, attention, quantization, performance and gateway compatibility blockers.

| Blocker | Required resolution |
|---|---|
| SM70 load_ldmatrix compilation failure | Verify upstream fix b1c2863e2 exists |
| CUDA 13 incompatibility | Use compatible isolated CUDA 12.x |
| Unsupported host compiler | Select a supported compiler |
| Build process killed | Reduce compilation parallelism |
| Missing NCCL | Disable where appropriate for single-GPU execution |
| Missing CUDA libraries | Correct isolated runtime environment |
| CUDA virtual-memory failure | Test a separate VMM-disabled build |
| Q8_0 K-cache failure | Isolate and correct Q8_0 storage or execution |
| Q8_0 V-cache failure | Correct the relevant quantized attention path |
| Unsupported Q8_0 attention combination | Enable or implement the correct SM70 kernel |
| Silent cache precision fallback | Remove fallback and enforce Q8_0 |
| VRAM exhaustion | Optimize context, microbatch and workspace allocation |
| Excessive workspace memory | Profile allocator and compute-buffer requirements |
| CPU expert offloading | Restore complete GPU expert residency |
| Slow prefill | Profile MMQ, DP4A, attention and data transfers |
| Slow decode | Profile MMVQ, routing, synchronization and attention |
| Q8_0 attention bottleneck | Optimize existing Q8_0 execution |
| Accuracy regression | Compare against Q8_0 baseline and ground truth |
| Long-context corruption | Correct attention masks and cache positions |
| Prefix-cache corruption | Correct reuse behavior |
| SWA memory exhaustion | Investigate compact SWA allocation |
| Malformed Harmony output | Correct template, parser or cache behavior |
| Empty final content | Inspect finish reason and output budget |
| CUDA graph failure | Correct underlying graph incompatibility |
| Experimental source patch conflict | Perform selective semantic port |
| Other GPU affected | Stop experimentation immediately and report the scope violation |
| Target GPU index, UUID, BDF or serial mismatch | STOP and report; do not proceed on an assumed mapping |
| Multiple CUDA devices visible | Stop the affected process and correct isolation before proceeding |
| Former vision service still active | STOP and report |
| Vision keepwarm timer or service still active | STOP and report |
| NVIDIA persistence service still active | STOP and report; do not perform host-wide corrective operations |
| Unexpected target-GPU compute process | STOP and report |
| Driver reload required | Out of scope; report before proceeding |
| Kernel module unloading required | Out of scope; report before proceeding |
| Host-wide clock daemon change required | Out of scope; report before proceeding |
| Protected GPU operation required | Prohibited; report blocker |
| Decode below 90 tok/s | Profile and resolve measured bottlenecks |
| Context below 16,384 | Mandatory deployment blocker |
| Context below 32,768 | Primary-objective shortfall |
| Context below 65,536 | Extended-context limitation |
| Q8_0 unsupported | Mandatory development blocker |
| Gateway incompatibility | Implement architecture-specific integration |

Never use another KV-cache precision as a blocker resolution.

Never use another GPU or a host-wide hardware operation as a blocker resolution.

### CUDA VMM fallback build

If the documented allocation failure occurs, create a separate build:

```bash
cmake -S "$ROOT/llama.cpp" \
  -B "$ROOT/llama.cpp/build-sm70-no-vmm" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_NO_VMM=ON

cmake --build \
  "$ROOT/llama.cpp/build-sm70-no-vmm" \
  --parallel 4
```

Execute this engine exclusively using Q8_0/Q8_0.

Keep the original reference build intact.

---

## 27. Blocker ownership and development continuation

Do not stop the entire assignment because an optional experimental optimization fails.

For every ordinary in-scope blocker:

1. Reproduce the problem.
2. Capture supporting evidence.
3. Identify the root cause.
4. Research applicable existing resolutions.
5. Develop a targeted correction.
6. Execute relevant regression tests.
7. Repeat the affected benchmark.
8. Record the final disposition.
9. Continue independent development where possible.

The mandatory stop conditions in Section 6 supersede the ordinary blocker-continuation procedure.

A hardware identity mismatch, prohibited GPU operation, unsatisfied mandatory service stop condition or required host-wide action must not be treated as an ordinary development blocker that the agent is authorized to resolve autonomously.

When a mandatory stop condition is encountered, stop the affected experimental work and report before proceeding.

Maintain the following blocker states:

```text
OPEN
INVESTIGATING
REPRODUCED
ROOT_CAUSE_IDENTIFIED
FIX_IMPLEMENTED
VALIDATION_PENDING
RESOLVED
EXTERNAL_DEPENDENCY
UNRESOLVED
```

Do not mark a blocker resolved solely because a workaround conceals its symptoms.

Do not mark skipped, blocked or untested development as complete.

Do not execute prohibited quantization experiments to bypass a blocker.

Do not execute experiments on a protected GPU to bypass a blocker.

Do not execute out-of-scope host-wide operations to bypass a blocker.

If mandatory Q8_0 support remains unresolved, retain the development work and report that production qualification has failed.

---

## 28. Mandatory execution sequence

Execute development in the following sequence.

1. Inspect workstation hardware and existing services using read-only inspection.
2. Verify the exact authorized target CMP UUID, PCI BDF, serial and expected nvidia-smi index.
3. Verify the protected GPU identities and confirm the hardware mapping has not changed.
4. Confirm the former vision service, NVIDIA persistence service and vision-specific keepwarm timer/unit are stopped.
5. Confirm an empty compute-application inventory for the authorized target UUID.
6. Establish exclusive target-GPU isolation using the exact authorized UUID.
7. Stop and report if any mandatory precondition is not satisfied.
8. Capture hardware and software provenance.
9. Prepare an isolated CUDA 12.x environment.
10. Compile and execute a minimal SM70 CUDA test exclusively on the authorized target GPU.
11. Retrieve authoritative repositories.
12. Pin upstream llama.cpp commit c550d2f60.
13. Verify the SM70 compilation fix.
14. Build the upstream reference engine.
15. Verify runtime libraries and SM70 machine code.
16. Download and verify the original MXFP4 GGUF.
17. Establish full GPU-resident model execution using Q8_0/Q8_0.
18. Validate Q8_0 Flash Attention at 8,192 context.
19. Establish the initial Q8_0 performance baseline.
20. Establish the initial Q8_0 accuracy baseline.
21. Start the experimental loopback inference server.
22. Validate basic chat, Harmony formatting and reasoning controls.
23. Execute the Q8_0-only context-window matrix.
24. Determine the minimum and primary qualified context capacities.
25. Execute batch and microbatch optimization.
26. Build and benchmark the forced-MMQ engine.
27. Instrument actual MXFP4 MMQ and MMVQ execution.
28. Investigate MoE dispatch and expert synchronization.
29. Implement targeted optimizations where justified.
30. Evaluate applicable CMP-specific source changes.
31. Evaluate GPU-side sampling.
32. Evaluate CUDA graph behavior.
33. Evaluate supported n-gram speculation.
34. Investigate device-side attention-mask expansion.
35. Qualify SWA behavior.
36. Qualify prefix caching and multi-turn behavior.
37. Evaluate extended Q8_0 context performance.
38. Combine independently qualified optimizations.
39. Execute the complete Q8_0 performance suite.
40. Execute the complete Q8_0 accuracy suite.
41. Execute stability and near-capacity workload tests.
42. Select the winning Q8_0 configuration.
43. Prepare the architecture-specific Virtus integration.
44. Test gateway compatibility.
45. Prepare reproducible service configuration.
46. Validate rollback procedures within the authorized hardware scope.
47. Complete implementation documentation.
48. Commit qualified changes and supporting evidence.
49. Deliver final qualification results.

Every inference execution in this sequence must use Q8_0/Q8_0.

Every GPU experiment in this sequence must execute exclusively on the authorized target GPU.

Before every experiment step, execute the mandatory GPU identity verification defined in Section 6.

Do not proceed following a mandatory stop condition.

---

## 29. Virtus fleet gateway integration

Inspect the current development branch of the virtus-ide-tool repository.

Research the existing model manifests, deployment services, gateway implementation, reasoning controls, tool-call handling and model-registration workflow.

Relevant previously identified locations include:

```text
fleet-gateway/manifests/models/
fleet-gateway/src/fleet_gateway/
fleet-gateway/tests/
deploy/local-quadro/
deploy/keepwarm/
chatLanguageModels.json
```

Verify actual file names and configuration schemas against the current repository.

Do not assume previous repository layouts remain unchanged.

### Proposed model identity

```text
gpt-oss-20b-cmp
```

### Required model configuration metadata

```text
Model architecture: GPT-OSS-20B
Model weight quantization: MXFP4
K-cache quantization: Q8_0
V-cache quantization: Q8_0
Qualified context window: measured value
Reasoning effort: low / medium / high
GPU residency: full
GPU UUID: GPU-01f138bb-3413-fd91-10c9-b91001ac6d70
GPU PCI BDF: 0000:04:00.0
GPU board serial: 0322018090135
Expected nvidia-smi GPU index: 1
Expected isolated CUDA device: CUDA0
Physical GPU count: 1
```

Do not introduce alternative KV-cache choices in the gateway configuration or deployment UI for this model.

The gateway must not override the mandatory Q8_0 configuration.

The gateway and deployment configuration must not permit this model to execute on either protected GPU.

### Context budgeting

Implement correct context budgeting using:

```text
Available output tokens =
    Qualified context capacity
    - Actual input tokens
    - Required reserved overhead
```

Actual input tokens must include:

- System instructions.
- Developer instructions where applicable.
- User messages.
- Conversation history.
- Tool definitions.
- Tool results.
- Chat-template overhead.

Available output capacity must account for reasoning and final-answer generation.

Do not silently truncate required instructions, tool definitions or critical conversation content.

Advertise the measured qualified context capacity, not an unverified nominal maximum.

### Gateway functional requirements

Ensure the gateway:

- Correctly maps GPT-OSS reasoning effort.
- Separates reasoning and final content.
- Supports streaming.
- Supports tool calls.
- Validates tool-call arguments.
- Preserves correct token accounting.
- Enforces qualified context limits.
- Handles cancellation.
- Handles context overflow.
- Preserves existing fleet functionality.

Do not activate production routing until explicitly authorized.

Gateway integration experiments must not route requests to the protected Qwen3.5-9B service as part of this development assignment.

---

## 30. Experimental and production service configuration

Create a dedicated experimental systemd service and isolated launcher.

Proposed service:

```text
virtus-exp-gpt-oss-20b-cmp.service
```

Proposed port:

```text
18120
```

Verify port availability.

The production candidate configuration should use the measured winning batch, microbatch and context values.

Example primary candidate:

```bash
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"

--model /verified/path/gpt-oss-20b-MXFP4.gguf \
--alias gpt-oss-20b-cmp-exp \
--host 127.0.0.1 \
--port 18120 \
--n-gpu-layers 99 \
--split-mode none \
--ctx-size 32768 \
--parallel 1 \
--batch-size 2048 \
--ubatch-size 512 \
--flash-attn on \
--cache-type-k q8_0 \
--cache-type-v q8_0 \
--jinja \
--reasoning-effort medium \
--no-webui \
--metrics
```

The context, batch and microbatch values are proposed candidates, not qualified results.

The final launcher must:

1. Verify the exact authorized target GPU UUID.
2. Verify the target PCI BDF and board serial.
3. Confirm the expected nvidia-smi GPU index.
4. Execute the mandatory GPU identity verification defined in Section 6.
5. Confirm the mandatory service stop conditions.
6. Confirm the absence of conflicting compute applications on the target GPU.
7. Enforce exclusive target GPU visibility through the exact authorized CUDA_VISIBLE_DEVICES UUID.
8. Verify that exactly one CUDA device is visible and that it is CUDA0.
9. Verify the selected engine binary.
10. Verify the selected model artifact.
11. Select the correct isolated CUDA libraries.
12. Explicitly enforce Q8_0 for K cache.
13. Explicitly enforce Q8_0 for V cache.
14. Apply the measured qualified context.
15. Apply measured batch and microbatch settings.
16. Bind to the authorized interface and port.
17. Detect conflicting service occupancy.
18. Fail explicitly on invalid configuration.
19. Prevent unauthorized cache-precision overrides.
20. Prevent unauthorized GPU-selection overrides.
21. Preserve existing production services.

If the required hardware mapping changes or a mandatory stop condition is not satisfied, the launcher must fail closed and report the problem.

Do not implement automatic selection of a different GPU.

Do not implement automated service restart behavior that bypasses the mandatory preflight checks.

Do not automatically enable the production service.

---

## 31. Stability qualification

Perform sustained stability testing using the final Q8_0/Q8_0 candidate.

Include:

- Repeated cold starts.
- Repeated model loading.
- Sustained short-context generation.
- Sustained long-context generation.
- Repeated near-capacity workloads.
- Sequential tool-calling requests.
- Repeated conversation continuation.
- Prefix-cache reuse.
- Request cancellation.
- Context-overflow handling.
- Service restart.
- Recovery from failed requests.
- Thermal monitoring.
- VRAM monitoring.
- Detection of memory growth.

Perform a sustained soak test with representative fleet workloads.

Use a proposed minimum four-hour soak period and at least 100 representative requests, extending the test where necessary to investigate instability.

Record all errors and resource measurements.

Execute mandatory GPU identity verification before each stability experiment and service restart.

During sustained testing, monitor the target GPU identity and confirm the continued enforcement of exclusive GPU isolation.

If a mandatory hardware scope violation or identity mismatch is detected, terminate the affected experimental workload and report immediately.

Do not qualify a configuration that repeatedly encounters:

- CUDA crashes.
- Illegal memory accesses.
- OOM failures.
- Unbounded memory growth.
- Corrupted responses.
- Invalid tool calls.
- Unexplained service restarts.
- Unauthorized cache fallback.
- Interference with other GPUs.

---

## 32. Required benchmark data

For every experimental arm, capture the following fields:

```csv
experiment_id,engine_commit,build_flags,cuda_version,gpu_uuid,gpu_pci_bdf,gpu_board_serial,nvidia_smi_gpu_index,cuda_device,visible_cuda_device_count,gpu_preflight_status,model_sha256,allocated_context,actual_prompt_tokens,generated_tokens,batch,ubatch,requested_kv_k,requested_kv_v,actual_kv_k,actual_kv_v,kv_buffer_mib,model_buffer_mib,compute_buffer_mib,flash_attention,mmq_policy,swa_full,backend_sampling,speculation,prefill_tps,decode_tps,ttft_ms,wall_seconds,peak_vram_mib,remaining_vram_mib,peak_power_w,peak_temperature_c,cache_hit_tokens,host_sync_count,reasoning_effort,finish_reason,accuracy_result,status
```

The following fields must always contain Q8_0:

```text
requested_kv_k
requested_kv_v
actual_kv_k
actual_kv_v
```

The following GPU identity fields must always contain the corresponding authorized values:

```text
gpu_uuid=GPU-01f138bb-3413-fd91-10c9-b91001ac6d70
gpu_pci_bdf=0000:04:00.0
gpu_board_serial=0322018090135
nvidia_smi_gpu_index=1
cuda_device=CUDA0
visible_cuda_device_count=1
gpu_preflight_status=PASS
```

An experiment producing a different actual KV-cache precision is invalid.

A result where actual cache precision cannot be verified must not be used for final qualification.

An experiment with a mismatched GPU identity, unauthorized GPU participation, multiple visible CUDA devices or failed GPU preflight is invalid and must not be used for final qualification.

Retain:

- Raw benchmark output.
- Complete inference logs.
- Build logs.
- Profiler output.
- Test fixtures.
- Accuracy-test responses.
- Hardware measurements.
- Service configurations.
- Exact execution commands.
- GPU identity verification records.
- Mandatory service stop-condition verification records.
- GPU isolation verification records.

---

## 33. Required development deliverables

Maintain the following documents:

```text
IMPLEMENTATION-STATUS.md
BUILD-REPORT.md
SOURCE-PROVENANCE.md
HARDWARE-BASELINE.md
BLOCKER-REGISTER.md
MXFP4-KERNEL-ANALYSIS.md
Q8-KV-CACHE-QUALIFICATION-REPORT.md
CONTEXT-WINDOW-QUALIFICATION-REPORT.md
QUANTIZED-ATTENTION-ANALYSIS.md
OPTIMIZATION-REPORT.md
BENCHMARK-REPORT.md
ACCURACY-REPORT.md
STABILITY-REPORT.md
GATEWAY-INTEGRATION-REPORT.md
FINAL-QUALIFICATION.md
ROLLBACK-PROCEDURE.md
```

Generate reproducible development scripts:

```text
scripts/
├── verify-gpu.sh
├── verify-experiment-preconditions.sh
├── build-reference.sh
├── build-mmq.sh
├── build-no-vmm.sh
├── validate-q8-configuration.sh
├── launch-experimental.sh
├── launch-qualified.sh
└── restore-services.sh
```

Generate reproducible benchmark and validation harnesses:

```text
benchmarks/
├── run-benchmarks.py
├── run-context-tests.py
├── run-accuracy-tests.py
├── run-tool-call-tests.py
├── run-cache-tests.py
├── run-stability-tests.py
├── prompts/
├── raw/
└── results.csv
```

All model-execution scripts and benchmark harnesses must enforce Q8_0/Q8_0.

All GPU execution scripts and benchmark harnesses must enforce the exact authorized GPU identity and mandatory preflight checks.

The restore-services.sh script must not perform host-wide actions, operate on protected GPUs or automatically restore the former vision workload during the experimental session.

Any service restoration following the experimental session must be explicitly authorized and remain within the hardware scope defined in Section 6.

### Q8_0 qualification report requirements

Report:

- Q8_0 K-cache implementation.
- Q8_0 V-cache implementation.
- Quantized Flash Attention implementation.
- Actual memory allocation.
- Kernel dispatch.
- Source changes.
- Numerical correctness.
- Accuracy results.
- Performance results.
- Stability results.
- Remaining blockers.
- Confirmation that no alternative KV-cache experiments were executed.

### Context qualification report requirements

Explicitly report:

- Maximum allocatable Q8_0 context.
- Maximum successfully processed Q8_0 context.
- Maximum accuracy-qualified Q8_0 context.
- Maximum stability-qualified Q8_0 context.
- Maximum context meeting performance objectives.
- Recommended production context.
- Prefill at each qualified context.
- Decode at each qualified context.
- Peak VRAM.
- Remaining VRAM.
- SWA configuration.
- Prefix-cache configuration.
- Remaining context-related blockers.

### Hardware baseline report requirements

Explicitly report:

- Verified target GPU UUID.
- Verified target PCI BDF.
- Verified target board serial.
- Verified target board P/N.
- Verified GPU part.
- Verified PCI subsystem.
- Verified NUMA node.
- Verified root port.
- Verified nvidia-smi GPU index.
- Verified llama.cpp CUDA device.
- Protected GPU identities.
- Initial service stop-condition results.
- Initial target-GPU compute-process inventory.
- CUDA isolation verification.
- Evidence that experimental execution remained restricted to the authorized physical GPU.
- Any hardware scope violations or mandatory stop conditions encountered.

---

## 34. Mandatory acceptance gates

Do not declare production qualification complete until the mandatory requirements are satisfied.

- [ ] Reference SM70 engine build reproduced.
- [ ] Original GPT-OSS-20B MXFP4 model verified.
- [ ] Target GPU remains locked.
- [ ] Target GPU UUID verified as GPU-01f138bb-3413-fd91-10c9-b91001ac6d70.
- [ ] Target GPU PCI BDF verified as 0000:04:00.0.
- [ ] Target GPU serial verified as 0322018090135.
- [ ] Target nvidia-smi index verified as 1.
- [ ] Target isolated llama.cpp CUDA device verified as CUDA0.
- [ ] Every experiment executed on exactly one authorized physical GPU.
- [ ] Mandatory GPU identity verification executed before every experiment step.
- [ ] Required service stop conditions confirmed before experimental execution.
- [ ] Initial target-GPU compute-process inventory confirmed empty.
- [ ] No experimental operations executed on the Quadro P4000.
- [ ] No experimental operations executed on the protected CMP at 0000:A1:00.0.
- [ ] No prohibited host-wide operations performed.
- [ ] No NVIDIA kernel modules unloaded.
- [ ] LightDM and display GPU operation preserved.
- [ ] No driver reload, GPU reset or prohibited clock changes performed.
- [ ] All expert weights GPU-resident.
- [ ] Q8_0 K-cache execution verified.
- [ ] Q8_0 V-cache execution verified.
- [ ] Quantized Flash Attention correctly executing on SM70.
- [ ] No alternative KV-cache experiments executed.
- [ ] No unauthorized KV-cache fallback.
- [ ] Minimum 16,384-token context fully qualified.
- [ ] Primary 32,768-token context evaluated.
- [ ] Extended 65,536-token context evaluated.
- [ ] Maximum 131,072-token context feasibility evaluated.
- [ ] Sustained 90+ tok/s at representative 4K context.
- [ ] Minimum context and decode requirements achieved by the same configuration.
- [ ] Q8_0 upstream accuracy baseline established.
- [ ] Optimized Q8_0 accuracy validated.
- [ ] Long-context information retrieval validated.
- [ ] Exact source-code retrieval validated.
- [ ] Sliding-window attention correctness validated.
- [ ] Multi-turn prefix-cache correctness validated.
- [ ] No CUDA crashes during qualified workloads.
- [ ] No OOM failures during qualified workloads.
- [ ] Stability soak test completed.
- [ ] Coding accuracy suite passed.
- [ ] Harmony parsing validated.
- [ ] Streaming validated.
- [ ] Tool calling validated.
- [ ] Reasoning-effort mapping validated.
- [ ] Existing Qwen3.5-9B service on port 8097 unaffected.
- [ ] Existing services protected.
- [ ] Gateway integration qualified.
- [ ] Rollback procedure tested within the authorized hardware scope.
- [ ] Final documentation complete.

Distinguish mandatory acceptance gates from primary, extended and stretch performance objectives.

An optional objective may remain unmet if accurately reported and dispositioned.

An unresolved mandatory gate prevents production qualification.

---

## 35. Source control and development governance

Commit source modifications independently with clear descriptions.

Each optimization commit must identify:

- The problem being addressed.
- Relevant source files.
- Implementation changes.
- Expected mechanism of improvement.
- Associated tests.
- Measured performance impact.
- Accuracy impact.
- Stability impact.
- Q8_0 configuration verification.

Do not commit failed experimental code into the qualified implementation unless explicitly retained as an isolated research branch.

Preserve the original upstream reference revision and a known-working experimental build.

Commit the completed integration changes, scripts, tests and documentation to the appropriate development branch of the relevant repository.

Do not publish model weights, credentials, private configuration values or unnecessary large binary artifacts.

Do not overwrite unrelated developer changes.

Do not merge into production branches or activate production deployment without authorization.

---

## 36. Final reporting requirements

Deliver a complete engineering report containing the following.

### Build and implementation

1. Final qualified engine source revision.
2. Exact build configuration.
3. CUDA toolkit and compiler versions.
4. Model artifact and SHA256.
5. Completed source modifications.
6. Actual GPU identity.
7. Actual expert residency.

### Q8_0 qualification

8. Verified Q8_0 K-cache execution.
9. Verified Q8_0 V-cache execution.
10. Verified quantized Flash Attention execution.
11. Actual KV-cache allocations.
12. Confirmation that no alternative KV-cache experiments were executed.
13. Confirmation that no silent cache fallback occurred.

### Performance

14. Whether 90 tok/s minimum sustained decode was achieved.
15. Whether 125 tok/s primary decode was achieved.
16. Whether 1,000 tok/s primary cold prefill was achieved.
17. Decode throughput at each qualified context.
18. Prefill throughput at each qualified context.
19. Individual performance gains from each accepted optimization.
20. Remaining measured performance bottlenecks.

### Context capacity

21. Whether the 16,384-token minimum was achieved.
22. Whether the 32,768-token primary objective was achieved.
23. Whether 65,536 tokens are usable.
24. Whether 131,072 tokens are feasible.
25. Maximum fully qualified context.
26. Recommended production context.
27. Peak VRAM and practical memory headroom.

### Functional qualification

28. Coding accuracy.
29. Reasoning accuracy.
30. Long-context retrieval accuracy.
31. Harmony compatibility.
32. Tool-calling compatibility.
33. Streaming compatibility.
34. Prefix-cache correctness.
35. Stability results.

### Deployment readiness

36. Final recommended engine configuration.
37. Final service launch parameters.
38. Virtus gateway integration status.
39. Outstanding blockers.
40. Explicit remediation requirements.
41. Tested rollback procedure.
42. Production qualification decision.

### Hardware scope compliance

43. Verified target GPU UUID.
44. Verified target GPU PCI BDF.
45. Verified target GPU board serial.
46. Verified target GPU nvidia-smi index and isolated CUDA device.
47. Confirmation that every experiment executed on exactly one authorized physical GPU.
48. Confirmation that mandatory GPU identity verification was performed before every experiment step.
49. Confirmation that all required initial service stop conditions were satisfied.
50. Confirmation that no experimental operations were performed on the Quadro P4000.
51. Confirmation that no experimental operations were performed on the protected CMP at 0000:A1:00.0.
52. Confirmation that the existing Qwen3.5-9B deployment on port 8097 remained unaffected.
53. Confirmation that no prohibited host-wide driver, module, persistence-service or clock operations were performed.
54. Details of any hardware identity mismatch, scope violation or mandatory stop condition encountered.
55. Supporting hardware preflight and isolation verification records.

Use the following final disposition categories:

```text
QUALIFIED
DEVELOPMENT COMPLETE — PRIMARY OBJECTIVES PARTIALLY MET
DEVELOPMENT INCOMPLETE — MANDATORY BLOCKERS REMAIN
NOT QUALIFIED FOR PRODUCTION
```

Support the selected disposition with actual evidence.

Do not claim successful qualification merely because the model loads or produces a high isolated benchmark.

---

## 37. Final binding instruction

**The original MXFP4 model weights and Q8_0/Q8_0 KV caches are fixed requirements throughout this assignment.**

**Q8_0 is the only permitted KV-cache quantization for all development, diagnostics, benchmarking, experimentation, optimization, accuracy testing, stability testing and production qualification.**

No F16, BF16, FP8, Q4_0, mixed-precision or other KV-cache experiments are authorized.

Remove all conflicting cache-precision instructions inherited from earlier development plans.

If Q8_0 presents an implementation, memory, compatibility, correctness or performance problem, resolve that problem while retaining Q8_0 exclusively.

Do not bypass the requirement through an alternative cache format.

Do not sacrifice model correctness, GPU residency or required context capacity to report a successful result.

**All experiments must execute exclusively on nvidia-smi GPU 1, NVIDIA CMP 100-210, PCI BDF 0000:04:00.0, UUID GPU-01f138bb-3413-fd91-10c9-b91001ac6d70, board serial 0322018090135.**

No other physical GPU is authorized for experimental execution.

The Quadro P4000 at 0000:03:00.0 and the CMP 100-210 at 0000:A1:00.0 are strictly off-limits.

Verify the authorized GPU identity before every experiment step.

The former vision service, NVIDIA persistence service and vision-specific keepwarm timer/unit must satisfy the mandatory stop conditions before experiments begin.

If the target GPU mapping changes, a mandatory stop condition is not satisfied, or a proposed action requires a prohibited GPU operation or host-wide change, STOP and report before proceeding.

Do not unload NVIDIA kernel modules, stop LightDM, reload drivers, reset protected GPUs, modify host-wide clock services or interfere with the existing Qwen3.5-9B deployment.

The hardware scope requirements in Section 6 supersede all other development-continuation instructions.

Execute the complete development assignment. Resolve all ordinary development blockers within the authorized scope. Preserve existing fleet services. Deliver reproducible implementation changes and verified engineering evidence.

Do not terminate after producing another proposal.

Do not declare production readiness until the mandatory acceptance gates are satisfied.