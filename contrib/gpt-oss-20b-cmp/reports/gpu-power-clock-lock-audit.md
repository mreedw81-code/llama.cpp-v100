# GPU power / clock / lock-state audit — CMP 100-210 (`GPU-01f138bb-…`)

Host: `dev-Precision-Tower-7910`
GPU under audit: nvidia-smi index **1**, BDF `00000000:04:00.0`,
UUID `GPU-01f138bb-3413-fd91-10c9-b91001ac6d70`, serial `0322018090135`
Driver `580.178.04`, VBIOS `88.00.9D.00.00`, CUDA runtime `13.0`, CC 7.0 (SM70)

All measurements taken 2026-12-26 with the GPU confirmed idle beforehand
(`nvidia-smi --query-compute-apps` empty) and `CUDA_VISIBLE_DEVICES` pinned to the
authorized UUID. GPU index 0 (Quadro P4000) and index 2 (second CMP 100-210) were not
touched and were not used.

---

## 1. Direct answer

**No. The GPU is not locked to force the highest power levels — and it does not need to
be, because nothing is being left on the table by power or clock management.**

The question splits into three separate claims, and each is answered by a different
piece of evidence:

| claim                                               | state                                                 | evidence                                                                                                                                                                                                    |
| --------------------------------------------------- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Power limit raised / forced to maximum              | **Already at hardware maximum, not raised by anyone** | `power.limit = 250 W`, `power.default_limit = 250 W`, `power.max_limit = 250 W`, `enforced.power.limit = 250 W`. There is no higher level to force.                                                         |
| GPU clocks locked (`-lgc` / `-ac`)                  | **Not locked, and not enforced**                      | `Clock Policy: Auto Boost = N/A`, `Clocks Event Reasons: Applications Clocks Setting = Not Active`. No host file references `-lgc`, `-ac`, `-lmc` or `-pl`.                                                 |
| The card actually reaches its top clocks under load | **Yes, 100 % of samples**                             | SM clock **1380 MHz** = `clocks.max.graphics` in 40/40 samples across control and compute-heavy workloads. Memory clock **810 MHz** = `clocks.max.memory` in every sample and over a 1600 s rolling window. |
| Throttling is occurring                             | **No, zero**                                          | All five cumulative throttle counters read `0 us`: SW Power Capping, Sync Boost, SW Thermal Slowdown, HW Thermal Slowdown, HW Power Braking.                                                                |

Stated as one sentence: **the card runs unlocked at its maximum SM clock (1380 MHz) and its
maximum, non-adjustable memory clock (810 MHz), under a power cap that is already the
card's own maximum (250 W) and that it never approaches.**

---

## 2. Raw identity and capability facts

```
index, uuid, name, driver_version, vbios_version
0, GPU-4e4e3f80-aa85-b465-dbd6-619cd146a663, Quadro P4000,      580.178.04, 86.04.56.00.81
1, GPU-01f138bb-3413-fd91-10c9-b91001ac6d70, NVIDIA CMP 100-210, 580.178.04, 88.00.9D.00.00   <-- audit target
2, GPU-63b23d63-5592-d47b-8c70-d12542def75b, NVIDIA CMP 100-210, 580.178.04, 88.00.9D.00.00
```

Per-GPU power and clock report (`nvidia-smi --query-gpu=… --format=csv`):

```
idx persistence power.draw power.limit power.default_limit power.min_limit power.max_limit enforced.power.limit
 0  Disabled     31.14 W     105.00 W          105.00 W          60.00 W        105.00 W              105.00 W
 1  Disabled     35.56 W     250.00 W          250.00 W         100.00 W        250.00 W              250.00 W
 2  Disabled     34.91 W     250.00 W          250.00 W         100.00 W        250.00 W              250.00 W

idx clocks.current.graphics clocks.max.graphics clocks.current.memory clocks.max.memory clocks.current.sm clocks.max.sm temp  util pstate
 1                    1147 MHz           1380 MHz               810 MHz             810 MHz           1147 MHz      1380 MHz  42 C   0 % P0
```

Two facts from this table carry most of the answer:

- **`power.limit`, `power.default_limit`, `power.max_limit` and `enforced.power.limit` are all
  exactly 250 W.** The card is already at the top of its own power envelope. This is not a
  raised limit; it is the factory limit, unchanged. `power.min_limit` is 100 W, so a limit
  _could_ have been lowered — it has not been.
- **`clocks.current.memory` equals `clocks.max.memory` (810 MHz).** The memory clock has no
  headroom above its current value. It is not merely at maximum, it is not adjustable upward
  at all on this part.

## 3. Clock policy and application clocks

From `nvidia-smi -i 1 -q -d CLOCK`:

```
Clocks
    Graphics                          : 1147 MHz
    SM                                : 1147 MHz
    Memory                            : 810 MHz
    Video                             : 1027 MHz
Applications Clocks
    Graphics                          : 1147 MHz
    Memory                            : 810 MHz
Default Applications Clocks
    Graphics                          : 1147 MHz
    Memory                            : 810 MHz
Max Clocks
    Graphics                          : 1380 MHz
    SM                                : 1380 MHz
    Memory                            : 810 MHz
    Video                             : 1237 MHz
Max Customer Boost Clocks
    Graphics                          : N/A
SM Clock Samples
    Duration                          : 1600.09 sec
    Number of Samples                 : 100
    Max                               : 1380 MHz
    Min                               : 1147 MHz
    Avg                               : 1316 MHz
Memory Clock Samples
    Duration                          : 1600.09 sec
    Number of Samples                 : 100
    Max                               : 810 MHz
    Min                               : 810 MHz
    Avg                               : 810 MHz
Clock Policy
    Auto Boost                        : N/A
    Auto Boost Default                : N/A
```

Interpretation, point by point:

- **Application Clocks equal Default Application Clocks (1147 / 810).** Nobody has raised
  the application-clock target. Raising it to 1380 would be the "force higher clocks" action —
  it has not been performed.
- **`Max Customer Boost Clocks: N/A`.** This part exposes no customer boost mechanism, so
  overclocking above the 1380 MHz SM ceiling is not available through the driver.
- **`Clock Policy: Auto Boost = N/A`.** Under this driver the auto-boost policy is not
  exposed for this board, which is consistent with `-lgc` not being the mechanism in use.
- **The 1600 s rolling window is the important line.** It covers the whole K01–K06
  benchmark matrix and the §20 profiling work. Over that entire window the **SM clock
  averaged 1316 MHz — 95.4 % of the 1380 MHz maximum — and peaked at 1380 MHz exactly.**
  The 1147 MHz minimum is idle residency between runs, not a cap.
- **Memory clock over 1600 s: min 810, max 810, avg 810.** Zero deviation. The memory
  subsystem has been at its maximum continuously and is incapable of running lower here.

## 4. Throttle state and cumulative counters

From `nvidia-smi -i 1 -q -d PERFORMANCE`, read immediately after a heavy mixed
prefill+decode run:

```
Performance State : P0
Clocks Event Reasons
    Idle                            : Not Active
    Applications Clocks Setting     : Not Active
    SW Power Cap                    : Not Active
    HW Slowdown                     : Not Active
        HW Thermal Slowdown         : Not Active
        HW Power Brake Slowdown     : Not Active
    Sync Boost                      : Not Active
    SW Thermal Slowdown             : Not Active
    Display Clock Setting           : Not Active
Clocks Event Reasons Counters
    SW Power Capping                : 0 us
    Sync Boost                      : 0 us
    SW Thermal Slowdown             : 0 us
    HW Thermal Slowdown             : 0 us
    HW Power Braking                : 0 us
```

These counters are cumulative since driver load, so `0 us` across all five means **no
throttling of any kind has occurred at any point since this driver was loaded**, including
within the 1600 s window that contains all benchmark work.

`Applications Clocks Setting : Not Active` is the direct counter-evidence to "the GPU is
locked": if application clocks were being enforced, this reason would be `Active` and the
clock would be pinned to the application-clock value rather than boosting.

Temperature at load was **44–46 °C** — nowhere near any thermal limit, on a part whose
thermal throttle has never engaged.

## 5. Load behaviour — four workloads measured

Each workload was run with the GPU confirmed empty beforehand, sampling
`clocks.current.sm`, `clocks.current.memory`, `power.draw` and `temperature.gpu`.

| workload                                             | what it stresses                 | SM clock     | mem clock   | power   | temp  | util  |
| ---------------------------------------------------- | -------------------------------- | ------------ | ----------- | ------- | ----- | ----- |
| idle                                                 | nothing                          | 1147 MHz     | 810 MHz     | 36.9 W  | 42 °C | 0 %   |
| `bench/bw_roofline 6 6`                              | pure DRAM streaming, 824.5 GB/s  | **1380 MHz** | **810 MHz** | 47.19 W | 46 °C | 100 % |
| `llama-bench -p 0 -n 512` (decode)                   | MoE gather, memory-latency bound | **1380 MHz** | **810 MHz** | 46.0 W  | 44 °C | 100 % |
| `llama-bench -ub 2048 -p 4096` (prefill, MMQ engine) | integer/tensor macrocells        | **1380 MHz** | **810 MHz** | 47.19 W | 46 °C | 100 % |

Two results from this table are the crux of the answer:

1. **Every loaded workload drives the SM clock to exactly `clocks.max.graphics` (1380 MHz)
   and holds it there.** The governor is already giving the maximum. A manual lock could not
   produce a higher number — 1380 MHz is the hardware ceiling, and `Max Customer Boost
Clocks: N/A` means it cannot be exceeded.

2. **The most bandwidth-intensive operation the card can perform — a grid-stride streaming
   read that reaches 824.5 GB/s, 99.4 % of the 829.4 GB/s theoretical for 4096-bit at
   810 MHz — does not move the power reading meaningfully.** This is the operation that would
   expose a power ceiling if one existed. It does not.

Sample density: 40 consecutive `power.draw.instant` samples during the mixed
prefill+decode run gave `min 47.10 W, max 47.38 W, mean 47.25 W`, with **40/40 samples at
1380 MHz**.

## 6. Telemetry caveat — what the power number does and does not mean

The reported power figure must be treated with care, and the report would be dishonest
without saying so:

- Idle reports **36.9 W**; every loaded workload reports **≈47.1–47.2 W**. The delta is
  about **10 W**.
- That delta is _identical_ (to within 0.3 W) across three workloads with completely
  different power profiles: an HBM2 streaming read at 824 GB/s, a decode loop running at
  303 GB/s effective, and a tensor-heavy prefill at 1910 tok/s. Real board power for those
  three would differ by tens of watts.
- A 10 W delta on a 250 W, 1380 MHz part at 100 % utilization is not credible as total
  board power.

**Conclusion: the reported figure should not be read as authoritative total board power.**
It is consistent with a bounded or partial-rail measurement. This does not weaken the
answer, because the answer does not rest on the wattage — it rests on the two things the
driver reports reliably:

- the **clock sampling**, which is pinned at hardware maximum, and
- the **throttle counters**, which are all zero, meaning the driver has never once had cause
  to cap this card for power or thermal reasons.

Had the card been power-limited, `SW Power Capping` would be non-zero and the SM clock would
have shown excursions below 1380 MHz under the prefill workload. Neither happened.

## 7. Persistence mode

```
persistence_mode : Disabled   (all three GPUs)
nvidia-persistenced.service : inactive, disabled
```

Persistence mode is **off**, and the `nvidia-persistenced` unit is both inactive and
disabled (it was stopped in this session).

What this does and does not affect:

- **Does not affect steady-state throughput or clocks.** Persistence mode keeps the driver
  state resident between CUDA contexts; it does not raise clocks, change the power limit, or
  alter kernel performance. The 1380 MHz load residency in §5 was measured _with_ persistence
  disabled.
- **Does affect process start-up latency and benchmark determinism.** With persistence off,
  each new process pays CUDA/driver initialisation, and the first measurement in a series can
  carry that cost. `llama-bench` mitigates this with warmup, which is why the K01–K06 matrix
  and the decode figures are stable (`tg512` at `81.76 ± 0.04`).
- **Is a determinism risk for the long §31 soak**, where a driver-state reload mid-soak would
  perturb the run.

Enabling it requires root (`nvidia-smi -pm 1`), which this audit did not attempt.

## 8. Why this matters for the §23 decode blocker

The §23 decode gate is the only remaining acceptance failure (82.90 tok/s measured against
≥ 90 tok/s required; 80.51 at 4K context). This audit rules out the two cheapest
explanations for it:

1. **Clock headroom: none exists, and none is being withheld.** SM clock already sits at the
   1380 MHz ceiling under load; memory clock is fixed at 810 MHz and is not adjustable
   upward. There is no higher clock state to unlock.

2. **Power ceiling: never approached, and already maximal.** The cap is at the card's own
   250 W maximum and the card is not being capped by it — zero microseconds of power capping
   have ever been recorded.

Combine this with the §20 finding that decode moves **3.58 GiB per generated token** and
achieves only **303 GB/s effective — 36.8 % of the 823.9 GB/s the same card demonstrably
sustains** in a clean streaming kernel, and the diagnosis is unambiguous:

> **The decode deficit is not a power problem, not a clock problem, and not a lock problem. It
> is an efficiency problem inside the MXFP4 expert-gather path, which is running at roughly
> one third of a bandwidth the hardware is proven capable of while pinned at maximum clocks
> and drawing far less power than its rating.**

That is consistent with §20's conclusion and with §16's matrix, where decode was invariant
(81.46–82.90 tok/s) across three engines and three tile sizes. Power and clock state are the
same across all of those configurations; only kernel-path selection changed, and it moved
prefill 3.6× while leaving decode untouched.

## 9. What _could_ still be done, and what each is worth

For completeness, the remaining power/clock actions and an honest assessment:

| action                           | requires      | expected benefit                                                   | verdict                   |
| -------------------------------- | ------------- | ------------------------------------------------------------------ | ------------------------- |
| Raise power limit to 250 W       | root          | **zero** — already 250 W                                           | no-op                     |
| Lock SM clocks to 1380           | root          | **zero** — already at 1380 under all load                          | no-op                     |
| Raise memory clock               | root          | **impossible** — current == max == 810 MHz, no higher rate exposed | unavailable               |
| Raise application clocks to 1380 | root          | **zero** — governor already reaches 1380 without it                | no-op                     |
| Overclock beyond 1380            | —             | **impossible** — `Max Customer Boost Clocks: N/A`                  | unavailable               |
| Enable persistence mode          | root          | **zero throughput**, small determinism gain for §31 soak           | recommended for soak only |
| Improve MXFP4 gather efficiency  | source change | the actual remaining lever (§20 candidate 10 and successors)       | **the real work**         |

The first five rows are why the answer is "no, and it would not help": four of them are
already in effect or impossible, and the fifth is a soak-hygiene measure rather than a
performance one.

## 10. Reproduction

```bash
export CUDA_VISIBLE_DEVICES="GPU-01f138bb-3413-fd91-10c9-b91001ac6d70"

# 0. GPU must be empty
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader

# 1. Power envelope and clock maxima
nvidia-smi --query-gpu=index,persistence_mode,power.draw,power.limit,power.default_limit,\
power.min_limit,power.max_limit,enforced.power.limit,clocks.current.graphics,\
clocks.max.graphics,clocks.current.memory,clocks.max.memory,clocks.current.sm,clocks.max.sm,\
temperature.gpu,utilization.gpu,pstate --format=csv

# 2. Clock policy, application clocks, rolling samples
nvidia-smi -i 1 -q -d CLOCK

# 3. Throttle reasons and cumulative counters
nvidia-smi -i 1 -q -d PERFORMANCE

# 4. Whether any host config locks clocks or sets a power limit
grep -rln 'lock-gpu-clocks\|lgc\|applications-clocks\|power-limit' \
    /etc/systemd /etc/nvidia /etc/rc.local /etc/default 2>/dev/null

# 5. Persistence
systemctl is-active nvidia-persistenced ; systemctl is-enabled nvidia-persistenced

# 6. Clocks and power under bandwidth saturation
cd /home/dev/src/gpt-oss-20b-cmp
nohup ./bench/bw_roofline 6 6 > /tmp/rof.txt 2>&1 &
sleep 2
for i in $(seq 1 10); do
  nvidia-smi --query-gpu=clocks.current.sm,power.draw,temperature.gpu,utilization.gpu \
      -i 1 --format=csv,noheader,nounits
  sleep 0.4
done
wait && grep -E 'mean|best' /tmp/rof.txt

# 7. Clocks and power under prefill
nohup llama.cpp/build-sm70-mmq/bin/llama-bench -m models/gpt-oss-20b-MXFP4.gguf \
    -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none -ub 2048 -p 4096 -n 0 -r 3 \
    > /tmp/loadprefill.txt 2>&1 &
sleep 10
for i in $(seq 1 14); do
  nvidia-smi --query-gpu=clocks.current.sm,power.draw,temperature.gpu,utilization.gpu \
      -i 1 --format=csv,noheader,nounits
  sleep 0.5
done
wait && grep pp4096 /tmp/loadprefill.txt
```

Note: `nvidia-smi --query-gpu` rejects `clocks.memory` and `clocks.max.customer.boost` as
field names on this driver; the valid names are `clocks.current.memory`,
`clocks.max.memory` and the boost figure is only available via `-q -d CLOCK`
(`Max Customer Boost Clocks`). `nvidia-smi -q -d PERSISTENCE` is also rejected — use
`--query-gpu=persistence_mode`.

---

## 11. Bottom line

The GPU is **not** locked to force the highest power levels. It does not need to be:

- Its power limit is at the card's own hardware maximum (250 W) and has not been modified.
- No clock lock and no application-clock enforcement is applied, anywhere on the host.
- Under every workload measured it already runs at **1380 MHz — the SM ceiling** — and at
  **810 MHz — the fixed memory ceiling**, with **zero** recorded throttle time of any kind.

The single caveat worth carrying forward is that the driver's wattage figure is not
trustworthy as total board power on this part; the conclusion rests instead on clock
residency and on the throttle counters, both of which are unambiguous.

For the project this closes two doors on the decode problem: **there is no clock to unlock
and no power to add.** The remaining 8–10 % decode shortfall against §23 must come from the
MXFP4 packed-weight gather path, at maximum clock, under a power cap it never touches —
exactly as §20 and §16 independently indicated.
