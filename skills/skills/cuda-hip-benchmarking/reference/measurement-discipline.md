<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Measurement discipline

What has to be true for a number to be worth quoting, and what has to be written
down beside it.

---

## The shape of a measurement

| Parameter | Value used across these ports | Why |
|---|---|---|
| Warm-up | 10 iterations, discarded | first launch includes module load; cold is reported separately |
| Iterations | 100 | enough to make the median stable on sub-millisecond kernels |
| Repeats | 3 independent process runs | catches per-process effects a loop cannot |
| Statistic | median per run, mean of the three medians | median resists the scheduler; the mean across runs gives a CI |
| Also reported | cold, min, max, 95% CI | cold is the number a one-shot caller actually sees |

Report the **cold** time as well as the steady-state one. They can differ by
several times over, and a caller invoking the kernel once gets the cold number.

---

## Clocks

Pinning `power_dpm_force_performance_level` to `high` needs root, which a
container usually does not have. Do not silently proceed, and do not hard-fail
either — the measurement is still useful, it just carries a caveat:

- Preflight attempts to pin and **fails loudly** by default.
- `BENCH_ALLOW_UNPINNED=1` downgrades it to a warning.
- Either way the state is stamped into `env.txt` as `clocks: UNPINNED`, and that
  string propagates into `summary.md` and `RESULTS.md`.

The point is that a reader cannot pick the number up without the caveat attached.
A caveat that lives only in the commit message is lost on first copy-paste.

---

## On a shared or APU GPU, carry a control

The AMD target shares memory bandwidth with the CPU, and clocks ramp. An A/B taken
minutes apart can show a change that is entirely contention. Keep an unchanged
control case in the same run and compare its movement to the effect you are
claiming — see `cuda-to-hip-porting` S156.

This is what makes a claim like "these cases moved and these did not" defensible:
the unaffected cases held still, in the same run, on the same machine.

---

## Re-measure when the build changes

A shared build script is a shared dependency. A one-line flag change in the
shared benchmark builder moved a substantial fraction of one library's cases,
several of them dramatically, **with no change to that library at all**.

After any change to the shared builder, or to flags, or to the toolchain:

1. Re-run the suite.
2. Diff against the previous run **in the right direction** — results files
   accumulate newest-first, and parsing without accounting for that compares the
   old run against itself and reports "nothing moved" (B7).
3. Update every table that quotes the numbers, including the ones in prose.
4. Record which flags the numbers were taken under.

---

## Reproducibility

Everything needed to re-run must be in the repository:

| Artifact | Contains |
|---|---|
| `cases.tsv` | every case, its binary, its arguments |
| `env.txt` | GPU, ROCm/CUDA version **and build**, driver, clock state, harness sha256, and the commit of every **external** dependency the harness requires (B13) |
| `raw/*.json` | per-repeat raw timings |
| `summary.md` | the generated table for that run |
| `RESULTS.md` | accumulated runs, newest first |

Stamping the **harness sha256** into the output is what lets a later reader tell
whether two runs measured the same code.

This matters because the opposite is so common. Across six libraries —
opencv_contrib, spconv, colmap, k2, nvdiffrast, Open3D — every one advertised
performance numbers that could not be reproduced from the repository: the
harness was absent, the inputs unspecified, or the numbers predated the code.
Treat an upstream claim as a hypothesis.

**And the same can be true of your own repository's figures.** When it is, the
answer is not to keep digging — record "the configuration was never recorded" as
the outcome and score against the target instead (B13, and
`cuda-hip-gap-analysis` G20/G21).

---

## Reporting

State the measurement conditions next to the table, not in a footnote:

> 100 iterations after 10 warmups, median per run, mean over 3 repeats.
> 36 pass, 0 fail. Clocks were **not** pinned.

When two columns come from different conditions, say so plainly. Open3D's CPU
column is a 3-iteration spot run against the GPU column's full suite, because
several CPU cases take a quarter-second each:

> The GPU column is the 3-repeat, 100-iteration suite run; the CPU column is a
> 3-iteration spot run. The CPU figures are the right order of magnitude, not
> four significant digits.

Quote the inconvenient results too. Three of Open3D's 14 CPU-capable cases are
*faster on the CPU*, and saying so is what makes the other eleven credible.
