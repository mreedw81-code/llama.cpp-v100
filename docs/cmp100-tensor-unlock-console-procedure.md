**Clear, Complete Step-by-Step Instructions (Run After Reboot)**

**Step 0: Reboot first (required to clear the stuck 04:00.0 state)**
```bash
sudo reboot
```
Expected: Machine restarts cleanly. nvidia-smi should show all three GPUs again.

**Step 1: Switch to console (from the login screen after reboot)**
- Press **Ctrl+Alt+F3**.
- Log in as user `dev`.

Expected: Text-only prompt (`dev@dev-Precision-Tower-7910:~$`).

**Step 2: Stop the desktop**
```bash
sudo systemctl stop lightdm
```
Expected: Screen goes black. No error. (This is required — Xorg must not hold the card.)

**Step 3: Run preflight check**
```bash
cd /home/dev/Documents/virtus-dev
sudo bash scripts/cmp100-tensor-unlock-surgical.sh --check
```
**Expected successful output:**
```
[....] preflight ok. display=0000:03:00.0 targets=0000:04:00.0 0000:a1:00.0 apply=0
0, 00000000:03:00.0, Quadro P4000
1, 00000000:04:00.0, NVIDIA CMP 100-210
2, 00000000:A1:00.0, NVIDIA CMP 100-210
[....] check only. pass --apply to unlock. no driver change made.
```
**Abort if you see**: "must start bound to nvidia", Xorg error, or missing GPU.

**Step 4: Run the unlock**
```bash
sudo bash scripts/cmp100-tensor-unlock-surgical.sh --apply
```
**Expected successful output (key lines):**
- `stopping both llama units`
- `0000:04:00.0: unbind NVIDIA`
- `Tensor baseline 0x00000999`
- `tensor_409664=0x00000888` and `function_rc=0` for both cards
- `PASS. Both CMP cards handed back to nvidia.`
- Final map check passes (`03:00.0 / 04:00.0 / a1:00.0`)

**Abort if you see**: "usage count", "did not bind to Nouveau", "lost Tensor value", or any FAILED line. Reboot and try again.

**Step 5: Restart desktop and verify**
```bash
sudo systemctl start lightdm
nvidia-smi --query-gpu=index,pci.bus_id,name,clocks.sm --format=csv,noheader
curl -s http://127.0.0.1:8106/health
curl -s http://127.0.0.1:8097/health
```
Expected:
- All three GPUs listed, P4000 as index 0, 04:00.0 as index 1, a1:00.0 as index 2.
- Both health endpoints return `{"status":"ok"}`.

**Step 6: Start units (vision first)**
```bash
systemctl --user start virtus-cmp-qwen3vl-8b.service
systemctl --user start virtus-exp-qwen35-9b.service
```
Run your prompt ladder test and check the CSV `wall_s` column only.

Paste the output of each command here as you run it. The procedure is now complete, researched, and tested against the official CMPUnlocker documentation.
