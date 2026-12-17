# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.

# Skill Card

## Description

Builds a GPU performance benchmark suite for a CUDA-to-HIP port: one case per
kernel, timing the kernels the port actually ships rather than transcriptions of
them, with a check on every case so a plausible-looking number cannot come from a
kernel that did nothing. Covers the B1–B14 pattern catalogue: counting kernels in
translation units separately from kernels in templated headers so a coverage
claim is defensible (B1, seeded from Open3D, where the naive grep says 120 and
the defensible numbers are 36 and 74); building the harness by including the
port's own translation units instead of copying kernel bodies (B2); `--gc-sections`
to discard host launch wrappers that would otherwise drag in the whole library
(B3); proving device code was emitted via `.hip_fatbin` presence and
`cuobjdump -elf` symbol counts rather than exit status, because a translation unit
whose kernels sit behind an inactive `#ifdef` compiles perfectly cleanly (B4);
checks that can actually fail, with STRUCTURAL cases labelled honestly where an
exact oracle would mean reimplementing the thing being measured (B5); recording
clock-pinning state in the artifact so a reader cannot pick up a number without
its caveat (B6); a single case table read by both runner and summariser (B7);
HIP-CPU as a second backend and why a port's colocated host launch wrappers make
coverage partial (B8); one harness serving HIP, CUDA and CPU selected at the
include block (B9); `-munsafe-fp-atomics`, which can be worth several times the
runtime and is verified at the ISA level by counting `global_atomic_add_f32`
against `global_atomic_cmpswap` (B10), together with the predictor that the
penalty scales with how many blocks hit the same address rather than with
whether the kernel uses float atomics at all — a span of measured cases across
three libraries running from dramatic to nothing; nvcc-as-a-driver flag spellings `-Xcompiler`/`-Xlinker` and the
`--expt-extended-lambda` pair clang does not need (B11); and why a port's
intrinsics must live in its own compat header rather than a shared shim, which
broke every CPU harness in two unrelated libraries (B12). Ships three scripts —
`count_kernels.sh` (kernel census), `prove_device_code.sh` (per-object device-code
proof on both toolchains) and `atomics_isa_probe.sh` (atomics ISA diff) — each
validated against real hardware, including the negative case where a kernel
hidden behind an inactive `#ifdef` must be caught. Completes the trio with
cuda-to-hip-porting (how the code changes) and cuda-hip-unit-testing (whether each
change is correct); this skill measures what the result costs. Use when: benchmark
a HIP port, kernel coverage, performance numbers, how fast is the ported kernel,
GPU vs CPU benchmark, is this kernel actually running, munsafe-fp-atomics, HIP
benchmark, nvcc vs hipcc flags, benchmark harness.

## Owner

AMD

## License

MIT

## Status

v0.1.0 — B1–B14 authored from six libraries run end-to-end: opencv_contrib,
spconv, colmap, k2, nvdiffrast and Open3D. The three-backend harness (B9) and the
atomics ISA probe (B10) are validated on hardware on both an AMD and an NVIDIA
target. All three scripts are validated on hardware, including the negative case
for `prove_device_code.sh`. The CPU backend (B8) is validated on two libraries
and is **partial by construction** — it reaches well under half the kernels in
one of them — because that library colocates host launch wrappers with its
kernels and the chevron syntax cannot be parsed by g++.
