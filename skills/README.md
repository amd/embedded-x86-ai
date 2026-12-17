<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Skills

This folder contains Claude Code skills for AI development with ROCm and Ryzen AI.

## Contents

```
├── skills/
│   ├── cuda-to-hip-porting/    ← port CUDA code to AMD HIP (S1–S191)
│   ├── cuda-hip-unit-testing/  ← prove each change is still correct with per-function tests (UT1–UT9)
│   ├── cuda-hip-benchmarking/  ← build and measure a benchmark suite for the port (B1–B14)
│   └── cuda-hip-gap-analysis/  ← attribute a cross-vendor performance gap (G1–G22)
└── walkthroughs/
    └── cuda-to-hip-porting.md  ← end-to-end walkthrough
```

Each skill answers a different question about the same port: how the code changes, whether each
change is still correct, what the result costs, and what that cost means. They trigger on context
and keywords, or can be named explicitly; see each skill's `SKILL.md` for its trigger keywords.
