<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# cuda-hip-gap-analysis: End-to-End Walkthrough

This walkthrough demonstrates the **cuda-hip-gap-analysis** skill from start to
finish. It assumes the port is already correct (`cuda-hip-unit-testing`) and
already measured (`cuda-hip-benchmarking`). Follow the steps in order.

---

## Prerequisites

| Requirement | Value |
|-------------|-------|
| Skill | `cuda-hip-gap-analysis` (see [skills/cuda-hip-gap-analysis/SKILL.md](../skills/cuda-hip-gap-analysis/SKILL.md)) |
| Port state | Correct (UT-covered) and measured (benchmark numbers in hand) |
| `grid_stride_probe.py` | No GPU or build required — runs statically |
| `reread_probe.py` | No GPU or build required — runs statically |

**Check `reference/refuted-hypotheses.md` before spending a build.** If your
hypothesis has already been tried and found not to be the cost, the entry
says so and saves you a week.

---

## The rule

A gap is not attributed until (1) a *measured ceiling* says the shortfall is
real, (2) an *ablation* says which component carries it, and (3) the
*source-platform test* says the remedy helps only the target. Each of those
three steps has killed a confident, wrong answer the other two let through.

The deliverable is **the gap**, not the wall clock. A change that makes both
vendors faster is a library optimisation, not a porting fix (G7, G15).

---

## Step 0: Name the Target Before Measuring Anything (G20)

Before any probe runs, write down the number the work must beat:

```
Target: the source platform's figure × pass bar
       = <NVIDIA result on your NVIDIA box> × 0.90   (90 % of NVIDIA parity)
```

The target is the **source platform's figure** — not the port's own previous
number. If the port's previous number changed, would the goal change? If not,
it was never the target.

**If a local measurement disagrees with a published upstream figure**, stop only
when the two straddle the bar (G21). If both are failing or both are passing,
the disagreement is irrelevant to the investigation.

---

## Step 1: Check the Noise Floor (G3)

Three of five reported "regressions" in real investigations were inside the
harness's own measurement threshold.

```bash
# Run the same case 20 times without changing anything
for i in $(seq 1 20); do
    ./bench/my_bench --case my_kernel --n 65536 --csv results/noise_"$i".csv
done

# Compute coefficient of variation
python3 - <<'EOF'
import csv, glob, statistics
times = [float(next(csv.DictReader(open(f)))['ms']) for f in sorted(glob.glob('results/noise_*.csv'))]
cv = statistics.stdev(times) / statistics.mean(times)
print(f"mean={statistics.mean(times):.3f} ms  stdev={statistics.stdev(times):.3f}  CV={cv:.1%}")
EOF
```

If the gap you observed falls within the CV, it is not a gap — it is noise.
State the noise floor in the report and confirm the gap exceeds it before
proceeding.

Use `min-of-N` for microsecond-scale kernels (G4): report the minimum across
N runs, not the mean, since a single cold-cache run can dominate the mean.

---

## Step 2: Pick and Name the Baseline (G1)

The baseline is the NVIDIA result the port is compared against. Name the part
explicitly — "NVIDIA" is not a baseline.

```
Baseline: NVIDIA RTX 4090 (sm_89), CUDA 12.x, same input shape (N=65536)
```

**Check whether the gap is visible between two NVIDIA parts** running the same
unported code (G1). If RTX 3090 and RTX 4090 show the same ratio as AMD vs
RTX 4090, the gap is an architectural capability difference — not yours to fix.

**Third-party backend-portable libraries** (e.g. a pure-PyTorch reference
implementation) are reference points, not ports (G2). A gap against a
backend-portable library may not be a porting gap at all.

---

## Step 3: Establish a Measured Ceiling (G5, G6)

Never divide bytes by runtime and call it utilisation. The DRAM STREAM bandwidth
figure is the wrong denominator for anything cache-resident — it reads as
"over the memory limit, therefore hardware" when the kernel is in fact well
under its cache ceiling.

```bash
# Build the stream kernel for the target GPU and measure achievable bandwidth
./bench/my_bench --case stream --n 65536 --csv results/ceiling.csv
```

The stream kernel copies the same working set as the kernel under test,
contiguously, with no computation. Its result is the achievable memory bandwidth
for that working set on that machine — the ceiling the kernel can reach.

Express all kernel times as a percentage of **that platform's own ceiling** —
never as a percentage of the other platform's ceiling (G5).

**Traffic model sanity check (G6):** if your model predicts utilisation >100%
of the ceiling, the model is wrong. Revise it before proceeding.

---

## Step 4: Ablate — Do Not Argue (G9, G10, G11)

Reasoning about a mechanism cannot distinguish a real cost from a real mechanism
that costs nothing. Only measurement can. Build the ablation ladder from the
kernel under test (G9):

| Rung | What it is | What it isolates |
|---|---|---|
| `real` | The kernel as shipped | Baseline |
| `noreduce` | Cross-lane reductions replaced by lane-local; dependency chain preserved | Cost of the reduction |
| `memtwin` | Loads and stores only, chained so passes cannot be collapsed | Cost of the access pattern |
| `stream` | Trivial contiguous copy over the same working set | Achievable bandwidth (ceiling) |

```bash
for rung in real noreduce memtwin stream; do
    ./bench/my_bench --case "$rung" --n 65536 --csv results/"$rung".csv
done
```

Reading the ladder:

```
memtwin << real                  → compute/latency-bound. Cache was never the story.
memtwin ~ real ~ stream ceiling  → at the hardware limit. Nothing to fix.
memtwin ~ real << stream ceiling → software is leaving bandwidth unused.
```

Express each rung as a percentage of that platform's own measured ceiling. The
rung whose cross-vendor ratio is far from the kernel average is the finding (G8).

**Twin-kernel control (G10).** Pick a kernel the target is *fast* at and add it
as a control rung. If the control shows the same ratio as the suspect, the gap
is not specific to the suspect's mechanism.

**Halve a composite construct (G11).** If a rung contains two independent costs
(e.g. a warp reduction plus a memory barrier), split it. The halves price each
independently.

---

## Step 5: Compare Per-Component Cross-Vendor Ratios (G8)

Build a table with one row per rung, two columns per platform:

```
rung        AMD ms   AMD %ceil   NVIDIA ms   NVIDIA %ceil   ratio (AMD/NVIDIA)
real         0.42      61 %         0.28        68 %           1.50×
noreduce     0.40      58 %         0.27        66 %           1.48×
memtwin      0.38      55 %         0.26        63 %           1.46×
stream       0.69     100 %         0.41       100 %           1.68×
```

The rung whose AMD/NVIDIA ratio departs from the kernel average is the
component carrying the gap. In this example all ratios track the stream ceiling
— the gap is architectural bandwidth, not a porting defect (G19).

**Static probes (no GPU needed):**

```bash
# Byte stride between concurrently-resident workgroups — flags inverted layouts
python3 skills/cuda-hip-gap-analysis/scripts/grid_stride_probe.py \
    --grid 256 1 1 --block 128 1 1 --tensor 65536 128 --dtype float32

# Per-thread read count — flags kernels that re-read data the target doesn't cache
python3 skills/cuda-hip-gap-analysis/scripts/reread_probe.py \
    --source my_kernel.hip
```

An inverted grid-to-memory mapping is visible before the kernel is ever run.
If `grid_stride_probe.py` flags a layout, fix it before timing (`cuda-to-hip-porting` S179).

---

## Step 6: Apply the Candidate Fix to the Source Platform Too (G14)

Before landing a fix as a porting correction, build and time it on the source
platform (CUDA / NVIDIA) in the same session:

```bash
# A/B discipline: one session, one config change, control, restore (G13)
# 1. Baseline on both platforms (from Step 4)
# 2. Apply the candidate fix
# 3. Time on AMD (the target)
# 4. Time on NVIDIA (the source platform)
# 5. Restore and confirm baseline reproduced
```

| Fix helps... | Conclusion |
|---|---|
| AMD only | **Porting fix** — land it in the port |
| Both AMD and NVIDIA | **Library optimisation** — send it upstream, keep the port faithful (G15) |
| Neither | The mechanism is not the cost — record in `refuted-hypotheses.md` |

**Exception:** if the code is HIP-only (no CUDA counterpart), G14 holds by
construction. Skip the CUDA build, rewrite, and land it.

---

## Step 7: Check the Catalogue Before Spending a Week (G17–G19)

Some gaps are ISA differences with no port-side remedy. Check
`reference/platform-cost-catalogue.md` first:

| G | Known cost | Evidence |
|---|---|---|
| G17 | Dependent 64-bit indexed loads in a divergent loop cost more instructions | nerfacc |
| G18 | Occupancy far more sensitive to shared memory per block | cuRobo |
| G19 | Vendor-calibrated capability gates (e.g. `fla` wave32 assumption) | FlashKDA |

If your gap matches a catalogue entry, the investigation is closed: report the
platform cost, explain why it is not a porting defect, and move on.

Add a new entry to the catalogue only after measuring it on hardware. A ratio
from someone else's machine is a hypothesis, not a result.

---

## Pattern Quick Reference

| G | Pattern | Seeded from |
|----|---------|-------------|
| G1 | Name the baseline part explicitly | FlashKDA, cuGraph |
| G2 | Backend-portable deps are reference points, not ports | FlashKDA (`fla`) |
| G3 | State the noise floor; confirm the gap exceeds it | cuVSLAM |
| G4 | Min-of-N for microsecond-scale operations | cuVSLAM |
| G5 | Measured ceiling before any "% of peak" claim | FlashKDA, llm.c |
| G6 | Traffic model >100% ceiling is falsified | llm.c |
| G7 | The port metric is the ratio, not the runtime | nerfacc |
| G8 | Per-component cross-vendor ratios; outlier is the finding | nerfacc |
| G9 | Ablation ladder: `real` / `noreduce` / `memtwin` / `stream` | llm.c |
| G10 | Twin-kernel control | symforce/caspar |
| G11 | Price the halves of a composite construct separately | cuRobo `warp_reduce` |
| G12 | Minimal-payload decomposition: machinery vs payload | cuVSLAM |
| G13 | A/B discipline: prove arm built, verify effect, one session, control, restore | FlashKDA, OpenCV contrib |
| G14 | Source-platform test: does the fix help only the target? | nerfacc |
| G15 | Library optimisations go upstream; keep the port faithful | nerfacc |
| G16 | Ship a decoupling knob for every axis a parameter moves | cuRobo `CUROBO_SMEM_BYTES` |
| G17 | Dependent 64-bit indexed loads cost more instructions | nerfacc |
| G18 | Occupancy bound by shared memory, far more sensitive | cuRobo |
| G19 | Vendor-calibrated capability gates | FlashKDA |
| G20 | Name the target before measuring: source figure × pass bar | OpenCV contrib |
| G21 | Local vs published disagreement stops work only when straddling the bar | OpenCV contrib |
| G22 | Prefer the probe scored against the target, not the interesting one | OpenCV contrib |

---

## Troubleshooting

| Problem | Action |
|---------|--------|
| Gap is inside the noise floor | Not a gap — state the CV and move on (G3) |
| Confidence in a mechanism that ablation disproves | Record in `refuted-hypotheses.md`; the mechanism is real but not the cost |
| Fix helps both AMD and NVIDIA | Library optimisation — send upstream, don't land as a porting fix (G15) |
| A/B results disagree across sessions | Clock state changed — pin clocks and re-measure (G13) |
| "% of peak" figure is >100% | Traffic model is wrong — revise it (G6) |
| Gap matches a catalogue entry | Investigation closed — report the platform cost (G17–G19) |

For full attribution methodology and catalogued costs, see:
- [reference/gap-attribution.md](../skills/cuda-hip-gap-analysis/reference/gap-attribution.md)
- [reference/ablation-protocol.md](../skills/cuda-hip-gap-analysis/reference/ablation-protocol.md)
- [reference/platform-cost-catalogue.md](../skills/cuda-hip-gap-analysis/reference/platform-cost-catalogue.md)
- [reference/refuted-hypotheses.md](../skills/cuda-hip-gap-analysis/reference/refuted-hypotheses.md)
