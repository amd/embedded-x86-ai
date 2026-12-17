<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# CUDA-to-HIP Skills

This directory contains AI-assisted skills for CUDA to HIP porting and ROCm development.

---

## Skills

| Skill | Version | Series | Description |
|-------|---------|--------|-------------|
| [cuda-to-hip-porting](cuda-to-hip-porting/) | 1.3.0 | **S1–S191** (186 patterns) | How does the code change? Translation, rewrite path, and the fixes behind measured gaps |
| [cuda-hip-unit-testing](cuda-hip-unit-testing/) | 0.1.0 | **UT1–UT9** | Is each change still correct? Per-function oracles and tests that can actually fail |
| [cuda-hip-benchmarking](cuda-hip-benchmarking/) | 0.1.0 | **B1–B14** | What does the result cost? Harness construction and measurement discipline |
| [cuda-hip-gap-analysis](cuda-hip-gap-analysis/) | 0.1.0 | **G1–G22** | What does that cost *mean*? Attributing a cross-vendor gap, and when it is not yours |

Pattern IDs are allocated per series and are **never reused**. `S57`–`S61` are
retired and unallocated, which is why the S-series runs to S191 but counts 186.
The next free numbers are **S192 / UT10 / B15 / G23**.

---

## Usage

Skills are invoked automatically by the AI assistant based on context and keywords, or can be explicitly triggered.

See individual skill `SKILL.md` files for trigger keywords and detailed usage.
