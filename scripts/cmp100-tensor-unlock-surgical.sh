#!/usr/bin/env bash
# Display-safe tensor unlock for both CMP 100-210 cards.
# Targets 0000:04:00.0 and 0000:a1:00.0. Does not touch 0000:03:00.0.
# Does not unload nvidia, nvidia_drm, nvidia_modeset, or nvidia_uvm.
# Does not stop LightDM. Does not start a llama unit.
# Default is a preflight. The unlock runs only with --apply.
# SPDX-License-Identifier: GPL-2.0-only
set -Eeuo pipefail

DISPLAY=0000:03:00.0
TARGETS=(0000:04:00.0 0000:a1:00.0)
DEV_USER=${CMP100_DEV_USER:-dev}
STATE_DIR=${CMP100_STATE_DIR:-/var/lib/cmp100-unlocker}
LIB_DIR=${CMP100_LIB_DIR:-/usr/lib/cmp100-unlocker}
MANIFEST=$STATE_DIR/manifest.env
FW_FECS=/lib/firmware/nvidia/gv100/gr/fecs_sig.bin
FW_BL=/lib/firmware/nvidia/gv100/acr/bl.bin
FW_UCODE=/lib/firmware/nvidia/gv100/acr/ucode_load.bin
STOCK_FECS=$STATE_DIR/stock/fecs_sig.bin
STOCK_BL=$STATE_DIR/stock/bl.bin
STOCK_UCODE=$STATE_DIR/stock/ucode_load.bin
CUSTOM_FECS=$LIB_DIR/payloads/fecs_sig.candidate-c-504.bin
CUSTOM_BL=$LIB_DIR/payloads/bl.load-candidate-c.bin
CUSTOM_UCODE=$LIB_DIR/payloads/ucode_load.tensor-success-lsb-restore.bin
HOOK=$LIB_DIR/gv100_nouveau_acr_hook.ko
LOGDIR=/var/log/cmp100-tensor-unlock
LOG=$LOGDIR/surgical-$(date -u +%Y%m%dT%H%M%SZ).log
PERSISTENCED_WAS_ACTIVE=0
SUCCESS=0
APPLY=0

usage() {
    printf '%s\n' \
        "usage: sudo $0 [--check] [--apply]" \
        "  --check  preflight only (default)" \
        "  --apply  stop both llama units, then unlock both CMP cards" \
        "Does not unload nvidia_drm, nvidia_modeset, nvidia, or nvidia_uvm."
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --check) APPLY=0 ;;
        --apply) APPLY=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done

if [[ -n ${CMP100_BDFS:-} ]]; then
    printf 'refusing: CMP100_BDFS is ignored; this script always targets both CMP cards\n' >&2
    exit 2
fi

mkdir -p "$LOGDIR"
exec > >(tee -a "$LOG") 2>&1

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() { say "ERROR: $*"; exit 1; }
sha_of() { sha256sum "$1" | awk '{print $1}'; }
assert_sha() {
    local path=$1 expected=$2
    [[ -f $path ]] || die "missing $path"
    [[ $(sha_of "$path") == "$expected" ]] || die "SHA mismatch: $path"
}
driver_of() {
    local link
    link=$(readlink "/sys/bus/pci/devices/$1/driver" 2>/dev/null || true)
    printf '%s' "${link##*/}"
}
user_systemctl() {
    local uid runtime
    uid=$(id -u "$DEV_USER")
    runtime=/run/user/$uid
    [[ -d $runtime ]] || die "no user bus for $DEV_USER at $runtime"
    runuser -u "$DEV_USER" -- env XDG_RUNTIME_DIR="$runtime" systemctl --user "$@"
}
compute_on() {
    local bdf_short=${1#0000:}
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name --format=csv,noheader 2>/dev/null \
        | grep -Fi "$bdf_short" || true
}
wait_nvidia_bdf() {
    local bdf_short=${1#0000:}
    local inventory attempt
    for attempt in $(seq 1 20); do
        inventory=$(timeout 15 nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader 2>/dev/null || true)
        if grep -Fqi "$bdf_short" <<< "$inventory"; then
            return 0
        fi
        sleep 0.5
    done
    return 1
}
restore_stock() {
    cp -f "$STOCK_FECS" "$FW_FECS"
    cp -f "$STOCK_BL" "$FW_BL"
    cp -f "$STOCK_UCODE" "$FW_UCODE"
    sync
}
remove_hook() {
    if [[ -d /sys/module/gv100_nouveau_acr_hook ]]; then
        rmmod gv100_nouveau_acr_hook
    fi
}
rebind_nvidia() {
    local bdf=$1 current
    current=$(driver_of "$bdf")
    if [[ $current == nouveau ]]; then
        printf 'test-hold' > "/sys/bus/pci/devices/$bdf/driver_override" || true
        printf '%s' "$bdf" > /sys/bus/pci/drivers/nouveau/unbind || true
        current=$(driver_of "$bdf")
    fi
    if [[ -z $current ]]; then
        printf 'nvidia' > "/sys/bus/pci/devices/$bdf/driver_override" || true
        printf '%s' "$bdf" > /sys/bus/pci/drivers/nvidia/bind || true
    fi
    if [[ -f /sys/bus/pci/devices/$bdf/driver_override ]]; then
        printf 'nvidia' > "/sys/bus/pci/devices/$bdf/driver_override" || true
    fi
}
map_ok() {
    local row0 row1 row2
    row0=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' '$1=="0" {print tolower($2)}')
    row1=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' '$1=="1" {print tolower($2)}')
    row2=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' '$1=="2" {print tolower($2)}')
    [[ $row0 == 00000000:03:00.0 && $row1 == 00000000:04:00.0 && $row2 == 00000000:a1:00.0 ]]
}
cleanup() {
    local rc=$?
    trap - EXIT
    if (( APPLY == 0 )); then
        exit "$rc"
    fi
    restore_stock || true
    remove_hook || true
    local bdf
    for bdf in "${TARGETS[@]}"; do
        rebind_nvidia "$bdf" || true
    done
    if (( PERSISTENCED_WAS_ACTIVE )); then
        systemctl start nvidia-persistenced 2>/dev/null || true
    fi
    if (( rc != 0 )); then
        say "FAILED (rc=$rc). Firmware restored. Both CMP cards rebound if the driver answered. Inspect $LOG"
        say "Do not start either llama unit until the CUDA map is 03:00.0 / 04:00.0 / a1:00.0."
    fi
    exit "$rc"
}
trap cleanup EXIT

[[ $EUID -eq 0 ]] || die 'run as root'
[[ -r $MANIFEST ]] || die "missing $MANIFEST; run install.sh"
# shellcheck disable=SC1090
source "$MANIFEST"

assert_sha "$STOCK_FECS" "$STOCK_FECS_SHA"
assert_sha "$STOCK_BL" "$STOCK_BL_SHA"
assert_sha "$STOCK_UCODE" "$STOCK_UCODE_SHA"
assert_sha "$CUSTOM_FECS" "$CUSTOM_FECS_SHA"
assert_sha "$CUSTOM_BL" "$CUSTOM_BL_SHA"
assert_sha "$CUSTOM_UCODE" "$CUSTOM_UCODE_SHA"
assert_sha "$HOOK" "$HOOK_SHA"
command -v busybox >/dev/null || die 'busybox missing'
[[ $(<"/sys/bus/pci/devices/$DISPLAY/vendor") == 0x10de ]] || die "$DISPLAY is not NVIDIA"
[[ $(<"/sys/bus/pci/devices/$DISPLAY/device") != 0x1d84 ]] || die "$DISPLAY must not be a CMP 100-210"
[[ $(driver_of "$DISPLAY") == nvidia ]] || die "$DISPLAY must stay bound to nvidia"
for bdf in "${TARGETS[@]}"; do
    [[ $(<"/sys/bus/pci/devices/$bdf/vendor") == 0x10de ]] || die "$bdf vendor mismatch"
    [[ $(<"/sys/bus/pci/devices/$bdf/device") == 0x1d84 ]] || die "$bdf device mismatch"
    [[ $(driver_of "$bdf") == nvidia ]] || die "$bdf must start bound to nvidia"
done
modinfo "$HOOK" | grep -q "vermagic:.*$(uname -r)" || die "hook vermagic does not match $(uname -r)"

say "preflight ok. display=$DISPLAY targets=${TARGETS[*]} apply=$APPLY"
nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv,noheader || true

# ROOT CAUSE CHECKS (added after failure analysis)
if pgrep -x Xorg >/dev/null || pgrep -x xfwm4 >/dev/null; then
    if lsof /dev/nvidia* 2>/dev/null | grep -E 'Xorg|xfwm4|nv-hostengine'; then
        die "Xorg or compositor holds /dev/nvidia* devices. Switch to text console (Ctrl+Alt+F3), stop LightDM, then retry. Unbind will hang with non-zero usage count otherwise."
    fi
fi
if lsmod | grep -q nouveau; then
    say "nouveau already loaded"
else
    # Use the bypass that works around the 'alias nouveau off' in nvidia-graphics-drivers.conf
    modprobe -C /dev/null -n -v nouveau >/dev/null || die "nouveau preflight failed"
fi

if (( APPLY == 0 )); then
    say 'check only. pass --apply to unlock. no driver change made.'
    SUCCESS=1
    exit 0
fi

say 'stopping both llama units'
user_systemctl daemon-reload || true
user_systemctl stop virtus-exp-qwen35-9b.service
user_systemctl stop virtus-cmp-qwen3vl-8b.service
for bdf in "${TARGETS[@]}"; do
    if [[ -n $(compute_on "$bdf") ]]; then
        die "$bdf still has a compute process: $(compute_on "$bdf")"
    fi
done
[[ $(driver_of "$DISPLAY") == nvidia ]] || die 'display driver changed before unbind; aborting'

if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
    PERSISTENCED_WAS_ACTIVE=1
fi
systemctl stop nvidia-persistenced 2>/dev/null || true
if lsmod | awk '$1=="nvidia_drm" || $1=="nvidia_modeset" || $1=="nvidia" {found=1} END {exit !found}'; then
    say 'display stack still loaded; not unloading nvidia_drm, nvidia_modeset, nvidia, or nvidia_uvm'
fi

load_nouveau() {
    if [[ -d /sys/module/nouveau ]]; then
        return 0
    fi
    # ROOT CAUSE FIX (from CMPUnlocker research): always bypass the 'alias nouveau off'
    # in nvidia-graphics-drivers.conf. Use the exact flags validated by the project
    # (modeset=2 noaccel=1 runpm=0) to avoid the ttm/nouveau_ttm_fini Oops on unbind.
    # This loads the full dep chain (drm_gpuvm, ttm, gpu-sched, drm_exec, etc.).
    modprobe -C /dev/null nouveau modeset=2 noaccel=1 runpm=0 || die 'nouveau did not load; no unbind performed'
}
load_nouveau

unlock_one() {
    local bdf=$1 bus_hex bus_dec devdir bar0 tensor_phys baseline
    local before_count after_count boot_line attempt
    bus_hex=${bdf#0000:}
    bus_hex=${bus_hex%%:*}
    bus_dec=$((16#$bus_hex))
    devdir=/sys/bus/pci/devices/$bdf
    bar0=$(awk 'NR==1 {print $1}' "$devdir/resource")
    tensor_phys=$(printf '0x%x' "$((bar0 + 0x409664))")

    say "$bdf: unbind NVIDIA"
    printf 'test-hold' > "$devdir/driver_override"
    if ! printf '%s' "$bdf" > /sys/bus/pci/drivers/nvidia/unbind; then
        printf 'nvidia' > "$devdir/driver_override" || true
        die "$bdf unbind failed. Do not unload modeset."
    fi
    baseline=$(busybox devmem "$tensor_phys" 32)
    say "$bdf: Tensor baseline $baseline"
    if [[ $baseline == 0x00000888 ]]; then
        say "$bdf: already unlocked; rebind only"
        rebind_nvidia "$bdf"
        wait_nvidia_bdf "$bdf" || die "$bdf absent from nvidia-smi after handoff"
        return 0
    fi
    [[ $baseline == 0x00000999 ]] || die "$bdf unexpected Tensor baseline $baseline"

    remove_hook
    insmod "$HOOK" bus="$bus_dec" armed=1 replace_on_return=2 load_test_size=0x5d00
    before_count=$(dmesg | grep -c 'gv100_nouveau_acr_hook: BOOT_RETURN' || true)

    cp -f "$CUSTOM_FECS" "$FW_FECS"
    cp -f "$CUSTOM_BL" "$FW_BL"
    cp -f "$CUSTOM_UCODE" "$FW_UCODE"
    sync

    say "$bdf: boot signed ACR chain through Nouveau"
    printf 'nouveau' > "$devdir/driver_override"
    printf '%s' "$bdf" > /sys/bus/pci/drivers/nouveau/bind
    for attempt in $(seq 1 50); do
        [[ $(driver_of "$bdf") == nouveau ]] && break
        sleep 0.1
    done
    [[ $(driver_of "$bdf") == nouveau ]] || die "$bdf did not bind to Nouveau"
    after_count=$(dmesg | grep -c 'gv100_nouveau_acr_hook: BOOT_RETURN' || true)
    (( after_count > before_count )) || die "$bdf produced no new BOOT_RETURN"
    boot_line=$(dmesg | grep 'gv100_nouveau_acr_hook: BOOT_RETURN' | tail -n 1)
    say "$bdf: $boot_line"
    [[ $boot_line == *'function_rc=0'* ]] || die "$bdf ACR return was not successful"
    [[ $boot_line == *'tensor_409664=0x00000888'* ]] || die "$bdf Tensor register was not unlocked"

    restore_stock
    remove_hook
    say "$bdf: Nouveau unload and NVIDIA handoff"
    printf 'test-hold' > "$devdir/driver_override"
    printf '%s' "$bdf" > /sys/bus/pci/drivers/nouveau/unbind
    [[ $(busybox devmem "$tensor_phys" 32) == 0x00000888 ]] || die "$bdf lost Tensor value before NVIDIA bind"
    rebind_nvidia "$bdf"
    for attempt in $(seq 1 50); do
        [[ $(driver_of "$bdf") == nvidia ]] && break
        sleep 0.1
    done
    [[ $(driver_of "$bdf") == nvidia ]] || die "$bdf did not return to NVIDIA"
    wait_nvidia_bdf "$bdf" || die "$bdf absent from nvidia-smi after handoff"
    say "$bdf: unlock and NVIDIA handoff PASS"
}

for bdf in "${TARGETS[@]}"; do
    unlock_one "$bdf"
done
[[ $(driver_of "$DISPLAY") == nvidia ]] || die "display $DISPLAY left nvidia"
map_ok || die 'CUDA index map is not 03:00.0 / 04:00.0 / a1:00.0. Do not start either llama unit.'

if nvidia-smi -i 1 -lgc 1380,1380 && nvidia-smi -i 2 -lgc 1380,1380; then
    say 'reapplied 1380 MHz lock on both CMP cards'
else
    say 'WARNING: clock lock was not reapplied on both cards.'
fi
SUCCESS=1
say 'PASS. Both CMP cards handed back to nvidia. Firmware restored. No llama unit was started.'
say "log: $LOG"
