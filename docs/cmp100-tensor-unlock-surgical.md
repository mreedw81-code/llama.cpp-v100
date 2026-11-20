# Surgical CMP 100-210 tensor unlock (display-safe)

**Status:** procedure only. The unlock has not been run. Do not run `/usr/local/sbin/cmp100-tensor-unlock` as installed.

**Host:** this workstation (`dev`). Not C4140. Not Lambda.

**Why this doc exists:** the stock helper blanks the Quadro P4000. A prior attempt stopped LightDM, then aborted because `nvidia-persistenced` still held `/dev/nvidiactl`. The display returned only because LightDM was started again. The tensor register was not changed.

A remote VS Code window, SSH session, or dev tunnel is not an out-of-band console. It is another process on this machine. Use it to run the steps below only if it is already connected before anything is stopped. If the tunnel dies and the screen is black, it cannot recover the host. Do not stop LightDM.

## Do not trust the earlier prefill "win"

`virtus-exp-qwen35-9b.service` is the live unit on `127.0.0.1:8097`. Flags at the time of this note: CUDA1, `--batch-size 2048 --ubatch-size 1024`, MTP on. The SM clock on `0000:04:00.0` was locked to 1380 MHz. An MTP-off trial was reverted.

In [scripts/prompt-ladder-sweep.py](../scripts/prompt-ladder-sweep.py) the printed `wall=` field is `wall_tok_s`, not `wall_s`. The CSV `wall_s` column is the real elapsed time. Comparing CSV wall time to that mislabeled print is what produced the fake 2–4× prefill gain. After this unlock, record CSV `wall_s` only.

## GPU map

| GPU | BDF | Role | This procedure |
|---|---|---|---|
| 0 | `0000:03:00.0` | Quadro P4000, only display | Do not unbind. Do not unload `nvidia_drm` or `nvidia_modeset`. Do not stop LightDM. |
| 1 | `0000:04:00.0` | Qwen3.5 llama-server, CUDA1 | Only target. |
| 2 | `0000:A1:00.0` | Second llama-server | Leave bound unless unbind of card 1 fails because `nvidia_uvm` is shared. |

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

## Wrapper rules

Do not edit `/usr/local/sbin/cmp100-tensor-unlock` in place. Copy it and change only the copy.

Keep the stock BDF checks, SHA checks, firmware restore, and cleanup. In the copy, delete the loop that unloads `nvidia_drm` and `nvidia_modeset`. Leave `nvidia.ko` loaded. Do not add a LightDM stop. Do not add a PCIe Gen2 step.

Force the target:

```bash
export CMP100_BDFS="0000:04:00.0"
```

If the copy still discovers every `10de:1d84` when that variable is empty, do not run it.

`nvidia_uvm` is shared by both llama-servers. First attempt: stop only the Qwen3.5 unit and unbind only `0000:04:00.0`. If that unbind fails while GPU 2 still holds UVM, stop the second llama-server and retry once. Still do not unload modeset. Still do not touch `0000:03:00.0`.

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

3. Stop `nvidia-persistenced` only for the unbind. The wrapper must start it again on the way out, including on failure. Do not unload the NVIDIA driver.

4. Unbind only `0000:04:00.0`. Read the tensor register before any write.

   - `0x00000888`: already unlocked. Rebind to `nvidia` and stop. Do not load the hook.
   - `0x00000999`: locked. Continue with the Nouveau ACR hook for this BDF only.
   - any other value: stop, rebind to `nvidia`, restore stock firmware. Do not guess.

5. Success log for `0000:04:00.0` must include `tensor_409664=0x00000888` and a NVIDIA handoff pass. Then check:

   ```bash
   nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv,noheader
   lspci -D -s 0000:03:00.0 -vv | grep -E 'LnkCap|LnkSta'
   ```

   All three GPUs must still be listed. The P4000 link must still be Gen3 x16. If the screen is black, start LightDM from the session that is still alive. If no session is alive, reboot from a local keyboard. Do not keep retrying the unlock.

6. Start persistenced if the wrapper did not, then start only the Qwen3.5 unit.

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
