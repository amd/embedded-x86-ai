# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.

# Skill Card

## Description

Attributes a cross-vendor GPU performance gap to a cause, for a CUDA-to-HIP port
that is already correct and already measured. Covers the G series: naming the
number the work must beat before any probe is run — the source platform's figure
times the pass bar, never the port's own previous measurement, since a
discrepancy between two figures that are both failing changes nothing about the
goal (G20–G22). Establishing a
measured ceiling before any "% of peak" claim, because dividing bytes by runtime
against a DRAM STREAM figure is the wrong denominator for anything cache-resident
and reads as "over the memory limit, therefore hardware" when the kernel is in
fact well under its cache ceiling (G5). Ships `grid_stride_probe.py`, which
computes the byte stride between concurrently-resident workgroups from a launch
configuration and a tensor layout with no GPU and no build, so an inverted
grid-to-memory mapping is visible before a kernel is ever run. Carries a register
of refuted hypotheses — mechanisms that were proposed, measured on real hardware
and found not to be the cost — so a later investigation does not spend a build
re-running them. Completes the set with cuda-to-hip-porting (how the code
changes), cuda-hip-unit-testing (whether each change is correct) and
cuda-hip-benchmarking (what the result costs); this skill is what that cost
means. Use when: why is this kernel slower on AMD, cross-vendor performance gap,
performance gap analysis, kernel is slower after porting, attribute a regression,
ablation, roofline, memory floor, achievable bandwidth, is this a porting defect,
baseline GPU selection, noise floor, min-of-N, porting fix vs optimisation,
HIP port slower than the CUDA original.

## Owner

AMD

## License

MIT

## Status

v0.1.0 — authored from change requests raised while benchmarking HIP ports of
embedded GPU workloads against their NVIDIA originals, on a **wave32** AMD
target. The underlying measurements are not published here. Each pattern states
the mechanism and the method for establishing it, and expects you to take your
own numbers on your own hardware; a ratio measured on someone else's machine is
a hypothesis, not a result. `grid_stride_probe.py` is validated both ways — a
known-bad launch configuration flagged, the prescribed swap clean — and on
malformed input.
