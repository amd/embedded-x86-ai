# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.

# Skill Card

## Description

Adds a focused regression unit test for every function changed during a
CUDA-to-HIP port, so a human or AI can confirm an edit did not silently break
that function. Scope is deliberately narrow — one test per modified function,
proving that function's numerical behaviour, not a full library test suite. The
oracle is tiered by available hardware: Tier 1 captures golden output on an
NVIDIA reference box and compares against the AMD run; Tier 2 uses a
CPU-reference or invariant oracle that runs on the AMD box alone; Tier 3 is
build-only when no GPU is reachable.
Reference-box credentials are supplied at runtime and never stored. Covers an
initial pattern catalogue UT1–UT5: elementwise/masking kernel via CPU-recomputed
expectation (seeded from a stereo-depth inference pipeline), pipeline output via
valid-set invariant (a depth-segmentation pipeline), reduction via CPU scalar
reference guarding the wave64 half-sum trap (a CUDA reduction sample), and
golden-parity capture (NVIDIA → AMD). Pairs with and cross-references the
cuda-to-hip-porting skill's numerics machinery (S134–S138 tolerance setting,
S137 fp64 oracle, S96 self-check trap, S67 wave-size trap). Use when: unit test,
regression test, per-function test, did my change break it, CUDA-HIP parity,
NVIDIA vs AMD numerical difference, golden output, numerical validation of a
ported kernel, test a modified .hip function, HIP kernel correctness.

## Owner

AMD

## License

MIT

## Status

v0.1.0 — UT1–UT3 (Tier-2 CPU-reference / invariant oracles) authored and grounded
in shipped library tests. UT4 and the Tier-1 NVIDIA↔AMD golden round trip are
pending hardware validation (require simultaneous NVIDIA + the AMD target access).
