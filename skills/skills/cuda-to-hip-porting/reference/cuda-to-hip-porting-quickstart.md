<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# cuda-to-hip-porting: Quickstart

This guide covers the porting-specific details: what results to expect, how to
verify, when to profile, and what to do when hipify is not enough.

For the basic port prompt and an overview of all four skills, start with
[skills/QUICKSTART.md](../../../../QUICKSTART.md).

---

## Step 1 — Open Claude Code and start the port

```bash
cd /path/to/your/cuda/project
claude
```

Use the port prompt from [skills/QUICKSTART.md](../../../../QUICKSTART.md). For
large projects (50+ files), add: *"Process all .cu files in parallel."*

---

## Step 2 — Review what Claude reports

Claude summarizes three numbers. Know what to expect:

| Metric | Typical result | What it means |
|--------|---------------|---------------|
| Files converted | 95–100% | hipify handles almost everything |
| Standalone builds | 5–10% | Only files that contain `main()` link on their own — normal |
| CMake / multi-file builds | 40–50% | The right way to build most projects |

If a file fails to link with "undefined reference to main", that is expected for kernel-only
files — not a gap in the port.

---

## Step 3 — Verify the output matches

Ask Claude to run both the CUDA and HIP binaries and diff the output:

> Run the original CUDA binary and the new HIP binary on the same small input,
> capture both outputs, and show me any differences.

If you only have an AMD machine (no NVIDIA GPU), ask Claude to verify the HIP
output against the CPU reference:

> Run the HIP binary on the AMD GPU and compare the output against the CPU
> reference implementation to confirm correctness.

---

## When to profile first (optional)

If the project is unfamiliar or large, ask Claude to assess it before porting.
This tells you upfront whether the port is straightforward (hipify only) or
whether parts will need a manual rewrite (WMMA, inline PTX, TMA-class kernels).

> Before porting, profile this project with the cuda-to-hip-porting skill and
> tell me: which NVIDIA libraries it uses and their AMD equivalents, which CUDA
> features are present, any blockers that cannot be converted automatically, and
> your difficulty estimate (trivial / moderate / hard / research-grade).

Skip this for simple projects. For anything with 20+ files or unfamiliar
dependencies, the two-minute profile saves a longer debugging session later.

---

## When something goes wrong

**Ask Claude to explain and fix it.** The skill has 186 documented patterns
covering the most common errors. Rather than reading the error yourself, tell Claude:

> This build error appeared — explain what pattern applies and fix it.

If Claude seems stuck, the most reliable recovery prompt is:

> Stop. Re-read the cuda-to-hip-porting skill's reference/api-rewrites.md,
> tell me which recipe applies here, then apply it.

---

## Harder projects: when hipify is not enough

Some CUDA code — CUTLASS/CuTe, TMA-class kernels, inline PTX, WMMA — cannot be
translated by hipify. Claude will tell you if this applies. For those cases, the
port becomes a rewrite of the same algorithm using AMD equivalents (rocWMMA,
explicit LDS, `__syncthreads`). Ask Claude:

> The triage says this file needs a rewrite, not hipify. Use the Track B rewrite
> path in the cuda-to-hip-porting skill to port it.

---

## Going further

For correctness testing, benchmarking, and gap attribution after a successful
port, see [skills/QUICKSTART.md](../../../../QUICKSTART.md).
