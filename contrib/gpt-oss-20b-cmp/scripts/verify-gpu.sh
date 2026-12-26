#!/usr/bin/env bash
# verify-gpu.sh — Mandatory GPU identity verification (spec §6, §28 step 2/3/6).
# Must be run BEFORE every experiment (spec §28: "Before every experiment step,
# execute the mandatory GPU identity verification defined in Section 6").
#
# Exits non-zero on ANY mismatch. A non-zero exit is a mandatory stop condition.
set -uo pipefail

EXPECT_UUID="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"
# Short form (PCI domain stripped). The full spec value is 00000000:04:00.0.
EXPECT_BDF="04:00.0"
EXPECT_SERIAL="0322018090135"
EXPECT_INDEX="1"
EXPECT_CC="7.0"
EXPECT_NAME="CMP 100-210"

FORBID_UUID_QWEN="GPU-63b23d63-5592-d47b-8c70-d12542def75b"
FORBID_BDF_QUADRO="03:00.0"

rc=0
fail() { printf 'FAIL  %s\n' "$*" >&2; rc=1; }
ok()   { printf 'PASS  %s\n' "$*"; }

# nvidia-smi reports some BDFs with an 8-digit domain (00000000:03:00.0) and
# others with 4 (0000:04:00.0). Normalise everything to the short form.
bdf_norm() { sed -E 's/^[0-9a-fA-F]{4}0000:([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])$/\1/; s/^[0-9a-fA-F]{4}:([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])$/\1/'; }

echo "== Target GPU identity (nvidia-smi index $EXPECT_INDEX) =="
# Trim surrounding whitespace only — do NOT strip inner spaces, the product
# name is "NVIDIA CMP 100-210" and would otherwise never match.
g() { nvidia-smi --query-gpu="$1" --format=csv,noheader -i "$EXPECT_INDEX" 2>/dev/null | head -1 | sed 's/^ *//; s/ *$//'; }

uuid=$(g uuid)
bdf=$(g pci.bus_id | bdf_norm)
serial=$(g serial)
cc=$(g compute_cap)
name=$(g name)

[[ "$uuid"   == "$EXPECT_UUID"   ]] && ok "uuid        $uuid"   || fail "uuid        got='$uuid' want='$EXPECT_UUID'"
[[ "$bdf"    == "$EXPECT_BDF"    ]] && ok "pci.bus_id  $bdf"    || fail "pci.bus_id  got='$bdf' want='$EXPECT_BDF'"
[[ "$serial" == "$EXPECT_SERIAL" ]] && ok "serial      $serial" || fail "serial      got='$serial' want='$EXPECT_SERIAL'"
[[ "$cc"     == "$EXPECT_CC"     ]] && ok "compute_cap $cc"     || fail "compute_cap got='$cc' want='$EXPECT_CC' (SM70 required)"
[[ "$name"   == *"$EXPECT_NAME"* ]] && ok "name        $name"   || fail "name        got='$name' want contains '$EXPECT_NAME'"

echo
echo "== Protected GPUs must still exist and be untouched =="
if nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -qxF "$FORBID_UUID_QWEN"; then
    ok "protected Qwen3.5-9B GPU present ($FORBID_UUID_QWEN)"
else
    fail "protected Qwen3.5-9B GPU MISSING ($FORBID_UUID_QWEN) — hardware mapping changed"
fi

quadro=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' | bdf_norm | grep -xF "$FORBID_BDF_QUADRO" || true)
[[ -n "$quadro" ]] && ok "display Quadro P4000 present ($FORBID_BDF_QUADRO)" \
                   || fail "display Quadro P4000 MISSING ($FORBID_BDF_QUADRO)"

echo
echo "== Target GPU must have no foreign compute applications =="
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null | grep -F "$EXPECT_UUID" || true)
if [[ -z "$apps" ]]; then
    ok "no compute applications on target"
else
    fail "foreign compute applications on target:"; printf '%s\n' "$apps" >&2
fi

echo
echo "== Mandatory service stop conditions (§6.5) =="
for u in nvidia-persistenced.service virtus-vision.service virtus-exp-keepwarm.timer virtus-exp-keepwarm.service; do
    # `systemctl is-active` prints e.g. "inactive" (rc=3) or "unknown"; only the
    # first line is the state. Anything else (active/activating/reloading) fails.
    st=$(systemctl is-active "$u" 2>/dev/null | head -1)
    [[ -z "$st" ]] && st="not-found"
    case "$st" in
        inactive|unknown|not-found|failed) ok "$u is $st" ;;
        *) fail "$u is $st (must be inactive)" ;;
    esac
done

echo
echo "== CUDA isolation environment =="
if [[ "${CUDA_VISIBLE_DEVICES:-}" == "$EXPECT_UUID" ]]; then
    ok "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
else
    fail "CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-<unset>}' must equal '$EXPECT_UUID'"
    echo "      export CUDA_VISIBLE_DEVICES=\"$EXPECT_UUID\"" >&2
fi

echo
if [[ $rc -eq 0 ]]; then
    echo "RESULT: PASS — authorized target verified, isolation ready."
else
    echo "RESULT: FAIL — mandatory stop condition. Do not proceed." >&2
fi
exit $rc
