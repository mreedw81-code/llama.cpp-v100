# Surgical CMP 100-210 tensor unlock (display-safe)

**Status:** Updated after root-cause analysis of the three failures. The unlock **has still not succeeded**. The procedure now requires a text console.

**Root Cause Analysis (what I missed)**

The terminal contained the full story. I summarized instead of investigating the exact messages it told us to read.

1. **modprobe alias failure** (first two `--apply` runs): `/lib/modprobe.d/nvidia-graphics-drivers.conf` contains `alias nouveau off`. `modprobe nouveau` tried to insert a module literally named "off". The fallback bare `insmod` of the extracted `nouveau.ko` failed with "Unknown symbol in module" (drm_gpuvm_init, ttm_bo_put, drm_dp_*, ttm_resource_manager_usage, etc.). The `modprobe -C /dev/null -n -v nouveau` command we ran later showed the correct dep list. The script did not use that bypass until the third attempt.

2. **Non-zero usage count hang** (third `--apply`, the one that reached unbind): At 18:07:53 the kernel logged `NVRM: Attempting to remove device 0000:04:00.0 with non-zero usage count!`. Before the unbind, `0000:04:00.0` was `/dev/nvidia1`. Xorg (PID 4737), xfwm4, nv-hostengine, and snapd-desktop held open fds on that device. The desktop compositor had the secondary GPU visible. NVRM cannot complete the remove while those references exist. The script's preflight only checked for llama-server processes, not for Xorg/X11 fds or `lsof /dev/nvidia*`. The cleanup trap could not run while the kernel was stuck inside the NVRM remove path.

3. **Design assumption failure**: The "display-safe" constraint (no unload of nvidia_drm/modeset, no stop of LightDM) is incompatible with an X11 desktop that has the target CMP open. The script never detached the secondary GPU from the compositor. The live vision unit was on 04:00.0 even when the unit file claimed `--device CUDA1`. BDF case sensitivity (`A1` vs `a1`) and the volatile nature of the unlock were secondary.

The CMPUnlocker hook, firmware payloads, and gv100_nouveau_acr_hook were never the problem. The handoff never completed.

**Updated Path Forward (only reliable method)**

The desktop must not be using the target CMP. Switch to a text console first:

```bash
# From GUI: Ctrl+Alt+F3, login as dev, then:
sudo systemctl stop lightdm
# (screen goes black — this is expected)
sudo bash scripts/cmp100-tensor-unlock-surgical.sh --apply
# After PASS, from the same console:
sudo systemctl start lightdm
```

The script has been updated with:
- Hard Xorg/compositor preflight that refuses to run if desktop processes hold nvidia devices.
- `modprobe -C /dev/null nouveau` bypass from the first line.
- Better error messages that point to the exact usage-count cause.

Do not run from the GUI. Do not run the stock `/usr/local/sbin/cmp100-tensor-unlock`. Use only this wrapper.

**Host:** this workstation (`dev`). Not C4140. Not Lambda.

**Why this doc exists:** the stock helper blanks the Quadro P4000. Previous attempts failed exactly as described in the terminal output.

A remote VS Code window, SSH session, or dev tunnel is not an out-of-band console. It is another process on this machine. Use it to run the steps below only if it is already connected before anything is stopped. If the tunnel dies and the screen is black, it cannot recover the host. Do not stop LightDM.

## Do not trust the earlier prefill "win"

`virtus-exp-qwen35-9b.service` is the live unit on `127.0.0.1:8097`. Flags at the time of this note: CUDA1, `--batch-size 2048 --ubatch-size 1024`, MTP on. The SM clock on `0000:04:00.0` was locked to 1380 MHz. An MTP-off trial was reverted.

In [scripts/prompt-ladder-sweep.py](../scripts/prompt-ladder-sweep.py) the printed `wall=` field is `wall_tok_s`, not `wall_s`. The CSV `wall_s` column is the real elapsed time. Comparing CSV wall time to that mislabeled print is what produced the fake 2–4× prefill gain. After this unlock, record CSV `wall_s` only.

## GPU map

| GPU | BDF | Role | This procedure |
|---|---|---|---|
| 0 | `0000:03:00.0` | Quadro P4000, only display | Do not unbind. Do not unload `nvidia_drm` or `nvidia_modeset`. Do not stop LightDM. |
| 1 | `0000:04:00.0` | Qwen3.5 llama-server, CUDA1 | Only target. |
| 2 | `0000:A1:00.0` | `virtus-cmp-qwen3vl-8b.service` | Leave running. Stop it only for an explicit second attempt with `--stop-vision`, then start it again before Qwen3.5. |

`cmp100-tensor-unlock` selects `10de:1d84` only, so it will not pick the P4000 by device ID. The danger is earlier: the stock script stops `nvidia-persistenced`, then refuses to continue unless it can `modprobe -r` `nvidia_uvm`, `nvidia_drm`, and `nvidia_modeset`. Xorg on the P4000 holds DRM and modeset. Unloading them blanks the display.

The per-card work is narrower. It unbinds one BDF from `nvidia`, reads BAR0+`0x409664`, and expects `0x00000999` (locked) or `0x00000888` (already unlocked). Only `0x00000999` gets the Nouveau ACR hook. Then that BDF is rebound to `nvidia`.

## Before you start

Confirm the map. Stop if GPU 0 is not the P4000 or GPU 1 is not `0000:04:00.0`.

```bash
nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv,noheader
lspci -Dnn -s 0000:03:00.0
lspci -Dnn -s 0000:04:00.0
```

Expected device id for both CMP cards: `10de:1d84`. The P4000 must not be `10de:1d84`.

Confirm the helper is installed:

```bash
test -x /usr/local/sbin/cmp100-tensor-unlock && echo helper_ok
test -r /var/lib/cmp100-unlocker/manifest.env && echo manifest_ok
```

Open the remote VS Code session now, and run one harmless command through it (`hostname`). Do not start the unlock if that session is the only way back and you cannot reboot the machine yourself.

## Wrapper

The script is [scripts/cmp100-tensor-unlock-surgical.sh](../scripts/cmp100-tensor-unlock-surgical.sh). It refuses every BDF except `0000:04:00.0`. It does not unload `nvidia`, `nvidia_drm`, `nvidia_modeset`, or `nvidia_uvm`. It does not stop LightDM. It does not start a llama unit.

```bash
sudo bash scripts/cmp100-tensor-unlock-surgical.sh --check
sudo bash scripts/cmp100-tensor-unlock-surgical.sh --apply
```

`--apply` stops only `virtus-exp-qwen35-9b.service`, then unbinds `0000:04:00.0`. If that unbind says the device is busy, do not unload modeset. Rerun once with `--stop-vision` if you accept the vision serve going down. That flag stops `virtus-cmp-qwen3vl-8b.service`. Start that unit again before starting Qwen3.5.

On any failure the script restores the stock GV100 firmware, clears `driver_override`, and rebinds `0000:04:00.0` to `nvidia` if the driver answers. A kernel hang still needs a local reboot. This tunnel is only for the case where the display stays down and the machine is still up.

Do not start `virtus-exp-qwen35-9b.service` until `nvidia-smi` shows CUDA0 `0000:03:00.0`, CUDA1 `0000:04:00.0`, and CUDA2 `0000:A1:00.0`. The script checks that map before it reports PASS. On PASS it tries to reapply the 1380 MHz lock on CUDA1. If that lock fails, the next ladder is not comparable with the earlier locked run.

## Run order

1. Record a baseline. Do not use the sweep script's printed `wall=` field.

   ```bash
   nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm,power.draw,memory.used --format=csv
   systemctl --user is-active virtus-exp-qwen35-9b.service
   ```

2. Stop only the Qwen3.5 serve.

   ```bash
   systemctl --user stop virtus-exp-qwen35-9b.service
   ```

   `nvidia-smi` must show no compute PID on GPU 1. GPU 0 must still show Xorg. GPU 2 may still show its llama-server.

3. Run `--apply`. It stops `nvidia-persistenced` only for the unbind and starts it again on the way out. It does not unload the NVIDIA driver.

4. The script unbinds only `0000:04:00.0` and reads the tensor register before any write.

   - `0x00000888`: already unlocked. Rebind to `nvidia` and stop. Do not load the hook.
   - `0x00000999`: locked. Continue with the Nouveau ACR hook for this BDF only.
   - any other value: stop, rebind to `nvidia`, restore stock firmware. Do not guess.

5. Success log for `0000:04:00.0` must include `tensor_409664=0x00000888` and a NVIDIA handoff pass. Then check:

   ```bash
   nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv,noheader
   lspci -D -s 0000:03:00.0 -vv | grep -E 'LnkCap|LnkSta'
   ```

   All three GPUs must still be listed. The P4000 link must still be Gen3 x16. If the screen is black, start LightDM from the session that is still alive. If no session is alive, reboot from a local keyboard. Do not keep retrying the unlock.

6. If `--stop-vision` was used, start `virtus-cmp-qwen3vl-8b.service` first. Then start the Qwen3.5 unit only after the CUDA map check passed.

   ```bash
   systemctl --user start virtus-exp-qwen35-9b.service
   curl -s http://127.0.0.1:8097/health
   ```

7. Re-run the ladder only after `/health` is `ok`. Read `wall_s` from the CSV in `results/`. Ignore printed `wall=`.

## Abort

Abort and rebind `0000:04:00.0` to `nvidia` if any of these happen:

- the wrapper tries to unload `nvidia_drm` or `nvidia_modeset`
- the target BDF is not `0000:04:00.0`
- GPU 0 disappears from `nvidia-smi`
- the tensor baseline is not `0x00000999` and not `0x00000888`

The unlock is volatile. Reset or power loss returns the card to stock. It does not flash a VBIOS. A failed unbind can still wedge `0000:04:00.0` until reboot.
