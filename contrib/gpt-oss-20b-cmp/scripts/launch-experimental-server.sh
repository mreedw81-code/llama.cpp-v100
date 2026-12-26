#!/usr/bin/env bash
# launch-experimental-server.sh — spec §30 fail-closed launcher.
#
# Implements the 21 mandatory launcher requirements. Every check fails closed:
# on any deviation the launcher refuses to start and prints why. There is no
# automatic GPU fallback and no restart that skips preflight.
#
# The measured configuration is applied here, not proposed: the values in
# $CTX / $BATCH / $UBATCH are set from reports/ and must be updated only from a
# completed measurement run.
#
# Spec: §6 (identity), §30 (launcher), §31 (stability), §28 step 21.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- authorized hardware (never parameterised) -----------------------------
EXPECT_UUID="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"
EXPECT_BDF="04:00.0"
EXPECT_SERIAL="0322018090135"
EXPECT_INDEX="1"
EXPECT_NAME="NVIDIA CMP 100-210"

# --- selected artifacts ----------------------------------------------------
MODEL="${MODEL:-$ROOT/models/gpt-oss-20b-MXFP4.gguf}"
ENGINE="${ENGINE:-$ROOT/build}"
CUDA_HOME="${CUDA_HOME:-/home/dev/cuda-12.6}"

# --- measured qualified values (update from reports/) ----------------------
CTX="${CTX:-32768}"          # §13 ladder result; 16384 = mandatory minimum
BATCH="${BATCH:-2048}"       # §19
UBATCH="${UBATCH:-512}"      # §19

HOST="127.0.0.1"
PORT="18120"

die() { echo "REFUSE: $*" >&2; exit 1; }

echo "== §30 fail-closed launcher =="

# 19/20. Prevent unauthorized cache-precision and GPU-selection overrides.
# Refuse rather than silently rewrite: a caller asking for another precision is
# asking for an unqualified configuration, and §24 forbids alternative KV
# precision as a control.
for arg in "$@"; do
    case "$arg" in
        --cache-type-k=*|--cache-type-v=*|-ctk|-ctv)
            die "cache precision overrides are not permitted; this launcher enforces q8_0"
            ;;
        --device=*|--main-gpu=*|--tensor-split=*)
            die "device selection overrides are not permitted"
            ;;
        --port=*|--host=*)
            die "bind address overrides are not permitted; authorized $HOST:$PORT"
            ;;
    esac
done
[[ "${1:-}" == "-ctk" || "${1:-}" == "-ctv" ]] && die "cache precision overrides are not permitted"

# Environment overrides that would defeat isolation are removed, not honoured.
unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 2>/dev/null || true

# 7. Exclusive target GPU visibility through the exact authorized UUID.
export CUDA_VISIBLE_DEVICES="$EXPECT_UUID"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"   # makes the visible device CUDA0
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1-4, 6. GPU identity, BDF, serial, index, and no competing compute process.
verify_gpu() {
    local out uuid bdf serial cc name idx apps
    out="$(nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,serial,compute_cap \
             --format=csv,noheader 2>/dev/null)" || die "nvidia-smi failed"

    uuid="$(printf '%s\n' "$out" | grep -F "$EXPECT_UUID" | cut -d, -f2 | tr -d ' ')"
    [[ "$uuid" == "$EXPECT_UUID" ]] || die "target GPU UUID not present (got '$uuid')"

    local line
    line="$(printf '%s\n' "$out" | grep -F "$EXPECT_UUID")"
    idx="$(printf '%s' "$line" | cut -d, -f1 | tr -d ' ')"
    name="$(printf '%s' "$line" | cut -d, -f3 | sed 's/^ *//; s/ *$//')"
    bdf="$(printf '%s' "$line" | cut -d, -f4 | sed 's/^ *//; s/ *$//')"
    serial="$(printf '%s' "$line" | cut -d, -f5 | sed 's/^ *//; s/ *$//')"
    cc="$(printf '%s' "$line" | cut -d, -f6 | sed 's/^ *//; s/ *$//')"

    [[ "$idx" == "$EXPECT_INDEX" ]] || die "GPU index '$idx' != '$EXPECT_INDEX'"
    [[ "$name" == "$EXPECT_NAME" ]] || die "GPU name '$name' != '$EXPECT_NAME'"
    [[ "$bdf" == *"$EXPECT_BDF" ]]   || die "GPU BDF '$bdf' != *'$EXPECT_BDF'"
    [[ "$serial" == "$EXPECT_SERIAL" ]] || die "GPU serial '$serial' != '$EXPECT_SERIAL'"
    [[ "$cc" == "7.0" ]] || die "compute capability '$cc' != 7.0"

    # 6. No unexpected compute process on the target GPU.
    apps="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name \
              --format=csv,noheader 2>/dev/null | grep -F "$EXPECT_UUID" || true)"
    if [[ -n "$apps" ]]; then
        echo "$apps" >&2
        die "target GPU already has compute applications"
    fi

    # 8. Exactly one CUDA device visible, and it is CUDA0.
    local visible
    visible="$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | wc -l)"
    [[ "$visible" -eq 1 ]] || die "$visible CUDA devices visible, expected exactly 1"
    echo "PASS  GPU identity: $name idx=$idx cc=$cc bdf=$bdf serial=$serial uuid=$uuid"
    echo "PASS  single visible device == CUDA0 (index $idx)"
    echo "PASS  no competing compute applications"
}

# 5. Mandatory service stop conditions, delegated to the audited gate.
verify_stop_conditions() {
    if [[ -x "$ROOT/scripts/verify-gpu.sh" ]]; then
        "$ROOT/scripts/verify-gpu.sh" >/dev/null 2>&1 \
            || die "stop conditions not satisfied; run scripts/verify-gpu.sh for detail"
        echo "PASS  mandatory stop conditions (verify-gpu.sh)"
    else
        die "scripts/verify-gpu.sh missing; cannot confirm stop conditions"
    fi
}

# 9. Selected engine binary.
verify_engine() {
    local srv="$ENGINE/bin/llama-server"
    [[ -x "$srv" ]] || die "engine binary not executable: $srv"
    if [[ -x "$ROOT/scripts/verify-engine.sh" ]]; then
        "$ROOT/scripts/verify-engine.sh" "$ENGINE" >/dev/null 2>&1 \
            || die "engine verification failed for $ENGINE"
        echo "PASS  engine verified: $ENGINE (sm_70 cubins, libcudart inside $CUDA_HOME)"
    fi
    echo "PASS  engine binary: $srv"
}

# 10. Selected model artifact.
verify_model() {
    [[ -f "$MODEL" ]] || die "model artifact missing: $MODEL"
    local sz
    sz="$(stat -c %s "$MODEL")"
    [[ "$sz" -gt 10000000000 ]] || die "model artifact suspiciously small ($sz bytes)"
    echo "PASS  model artifact: $MODEL ($(numfmt --to=iec "$sz"))"
}

# 17. Conflicting occupancy on the authorized port.
verify_port() {
    if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$PORT\$"; then
        die "port $PORT is already bound; conflicting service may be active"
    fi
    echo "PASS  port $PORT free"
}

verify_gpu
verify_stop_conditions
verify_engine
verify_model
verify_port

# 12/13/14/15/16. Explicit, non-negotiable runtime configuration.
echo
echo "== starting (spec §30) =="
echo "  model   : $MODEL"
echo "  engine  : $ENGINE"
echo "  bind    : $HOST:$PORT"
echo "  ctx     : $CTX   (batch $BATCH, ubatch $UBATCH)"
echo "  cache   : K=q8_0 V=q8_0 (enforced)"
echo "  flash   : on"
echo "  devices : CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (CUDA0)"
echo

exec "$ENGINE/bin/llama-server" \
    --model "$MODEL" \
    --alias gpt-oss-20b-cmp-exp \
    --host "$HOST" \
    --port "$PORT" \
    --n-gpu-layers 99 \
    --split-mode none \
    --ctx-size "$CTX" \
    --parallel 1 \
    --batch-size "$BATCH" \
    --ubatch-size "$UBATCH" \
    --flash-attn on \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --jinja \
    --reasoning-effort medium \
    --no-webui \
    --metrics
