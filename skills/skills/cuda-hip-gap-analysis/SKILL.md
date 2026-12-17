---
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
name: cuda-hip-gap-analysis
version: "0.1.0"
description: >-
  Attributes a cross-vendor GPU performance gap to a cause, for a CUDA-to-HIP
  port that is already correct. Covers choosing and naming the baseline NVIDIA
  part, establishing a measured ceiling before any "% of peak" claim, the
  ablation ladder that separates a bandwidth limit from a software problem, the
  twin-kernel control, the source-platform test that tells a porting fix from a
  library optimisation, and a catalogue of known platform costs whose entries
  exist to close investigations rather than open them. Pairs with
  cuda-hip-benchmarking (how the number is produced) — this skill is what the
  number means. Use when: why is this kernel slower on AMD, cross-vendor
  performance gap, performance gap analysis, kernel is slower after porting,
  attribute a regression, ablation, roofline, memory floor, achievable
  bandwidth, is this a porting defect, baseline GPU selection, noise floor,
  min-of-N, porting fix vs optimisation, HIP port slower than the CUDA
  original.
---

<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# cuda-hip-gap-analysis

A ported kernel is correct and slower than the original. This skill is how you
find out why — and, as often, how you find out that nothing is wrong.

**The rule:** a gap is not attributed until a *measured ceiling* says the
shortfall is real, an *ablation* says which component carries it, and the
*source platform* says the remedy helps only the target. Each of those three
steps has killed a confident, wrong answer that the other two let through.

This is the fourth skill in the set. `cuda-to-hip-porting` changes the code,
`cuda-hip-unit-testing` proves each change is correct, `cuda-hip-benchmarking`
produces a defensible number, and this skill decides what that number means.

---

## Scope bar (read this first)

| This skill DOES | This skill does NOT |
|---|---|
| Attribute a measured gap to a component | Produce the measurement — see `cuda-hip-benchmarking` |
| Separate a porting defect from a platform cost | Claim a mechanism without ablating it |
| Say when a gap is *not* yours to fix | Tune kernels for their own sake |
| Record what was measured and found innocent | Explain the hardware |

The deliverable of a gap investigation is **the gap**, not the wall clock. A
change that makes both vendors faster has delivered nothing to the port, however
good the before/after table looks (G7).

---

## The recurring shape of a wrong answer

Across repeated investigations the same failure recurred: **a mechanism that is
real, correctly described, correctly quantified — and not the cost.**

One LDS occupancy cliff reproduced the compiler's reported occupancy exactly for
every configuration tested, its arithmetic was independently derived and
correct, and its predicted slowdown matched the measured knee almost perfectly.
Closing it moved the clock the **wrong way**.

Occupancy, instruction counts and LDS budgets are *hypotheses*, not
attributions. The only reliable discriminator is ablation: replace the suspect
with something trivial, accept that the results are wrong, and read the clock.

`reference/refuted-hypotheses.md` is the register of what has already been tried
and failed. Read it before spending a build.

---

## Workflow

```
0. NAME THE TARGET (G20)
   The source platform's figure x the pass bar. NOT the port's own previous
   number -- if it changed, would the goal change?
      ↓
1. CHECK THE NOISE FLOOR before investigating anything (G3)
   Three of five reported "regressions" were inside the harness's own threshold
      ↓
2. PICK AND NAME THE BASELINE (G1)
   Is the gap visible between two NVIDIA parts running the same unported code?
   If so it is not yours
      ↓
3. ESTABLISH A MEASURED CEILING (G5, G6)
   Never divide bytes by runtime and call it utilisation
      ↓
4. ABLATE — do not argue (G9, G10, G11)
   Ladder, twin-kernel control, halve the composite construct
   Pick the probe scored against the target, not the interesting one (G22)
      ↓
5. COMPARE PER-COMPONENT RATIOS (G8)
   The component whose cross-vendor ratio is far from the kernel average IS the
   finding
      ↓
6. APPLY THE CANDIDATE FIX TO THE SOURCE PLATFORM TOO (G14)
   Helps only the target → porting fix.  Helps both → library optimisation (G15)
   UNLESS the code is HIP-only -- then G14 holds by construction. Skip the
   build, rewrite, and land it
      ↓
7. CHECK THE CATALOGUE BEFORE SPENDING A WEEK (G17–G19)
   Some gaps are ISA differences with no port-side remedy
```

---

## Pattern index (G series)

Numbered **G1, G2, …**, distinct from the porting skill's S-series, the testing
skill's UT-series and the benchmarking skill's B-series.

### Before you investigate — `reference/gap-attribution.md`

| G | Pattern | Seeded from |
|----|---------|-------------|
| G1 | Baseline selection is a methodological choice; name the part | FlashKDA, cuGraph |
| G2 | Third-party backend-portable deps are reference points, not ports | FlashKDA (`fla`) |
| G3 | State the noise floor, and confirm the gap exceeds it | cuVSLAM (3 of 5 "regressions" did not exist) |
| G4 | Min-of-N for microsecond-scale operations, not one unwarmed mean | cuVSLAM |
| G5 | A measured ceiling before any "% of peak" claim | FlashKDA, llm.c |
| G6 | Traffic accounting: a model needing >100% of a ceiling is falsified | llm.c |
| G7 | The port metric is the ratio, not the runtime | nerfacc |
| G8 | Per-component cross-vendor ratios; the outlier is the finding | nerfacc |
| G20 | **Name the target before measuring anything** — it is the source platform's figure, not the port's previous one | OpenCV contrib |
| G21 | A local-vs-published disagreement stops work only when the two straddle the bar | OpenCV contrib |

### How to attribute — `reference/ablation-protocol.md`

| G | Pattern | Seeded from |
|----|---------|-------------|
| G9 | The ablation ladder: `real` / `noreduce` / `memtwin` / `stream` | llm.c |
| G10 | The twin-kernel control: diff against the kernel the target is *fast* at | symforce/caspar |
| G11 | Price the halves of a composite construct separately | cuRobo `warp_reduce` |
| G12 | The minimal-payload decomposition: machinery vs payload | cuVSLAM graph capture |
| G13 | A/B discipline: prove the arm built, verify it took effect, one session, control, restore | FlashKDA (`fla`), OpenCV contrib |
| G14 | The source-platform test: does the fix help only the target? | nerfacc |
| G15 | Library optimisations go upstream; keep the port faithful | nerfacc |
| G16 | Ship a decoupling knob for every axis a parameter moves | cuRobo `CUROBO_SMEM_BYTES` |
| G22 | Prefer the probe that is scored against the target, not the one that explains a discrepancy | OpenCV contrib |

### Entries that close investigations — `reference/platform-cost-catalogue.md`

| G | Pattern | Seeded from |
|----|---------|-------------|
| G17 | Dependent 64-bit indexed loads in a divergent loop cost more instructions on the target | nerfacc |
| G18 | Occupancy bound by shared memory per block, and far more sensitive to it | cuRobo |
| G19 | Vendor-calibrated capability gates: audit, then measure before blaming | FlashKDA (`fla`) |

---

## Reference

| File | What it covers |
|---|---|
| `reference/gap-attribution.md` | What has to be true before a gap is worth investigating at all |
| `reference/ablation-protocol.md` | How to make a component confess, and what to trust when it does |
| `reference/platform-cost-catalogue.md` | Known platform costs, each with its evidence. These entries **close** investigations |
| `reference/refuted-hypotheses.md` | Measured, failed, recorded. Do not turn any of these into guidance |

## Scripts

| File | What it does |
|---|---|
| `scripts/grid_stride_probe.py` | Byte stride between concurrently-resident workgroups, from a launch config and a tensor layout. Static — no GPU, no build (S179) |
| `scripts/reread_probe.py` | Per-thread read count for each pointer parameter, following local aliases and load helpers. Flags anything read more than once (S180) |

## Cross-references

| Need | See |
|---|---|
| Produce the number in the first place | `cuda-hip-benchmarking` |
| Measure on a shared/APU GPU with a control | `cuda-to-hip-porting` S156 |
| Fix an inverted grid-to-memory mapping | `cuda-to-hip-porting` S179 |
| Fix a kernel that re-reads data the target does not cache | `cuda-to-hip-porting` S180 |
| Non-temporal loads/stores on ROCm, and hipify's `__ldcs` miscompile | `cuda-to-hip-porting` S181 |
| A dependency shim that changed the complexity class, not just the API | `cuda-to-hip-porting` S190 |
| Whether a shim's entry points are benchmarked at all | `cuda-hip-benchmarking` B14 |
| Prove the kernel ran at all before explaining its time | `cuda-hip-benchmarking` B4 |
| Prove a harness can fail | `cuda-hip-unit-testing` UT5 |

---

**Status:** v0.1.0. Authored from change requests raised while benchmarking HIP
ports of embedded GPU workloads against their NVIDIA originals, on a **wave32**
AMD target. The underlying measurements are not published here: the patterns
state the *mechanism* and the method for establishing it, and every entry
expects you to take your own numbers on your own hardware. A ratio measured on
someone else's machine is a hypothesis, not a result.
