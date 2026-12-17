<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Skills Quickstart

Four Claude Code skills for CUDA-to-HIP porting. Each answers a different
question about the same port. Run them in sequence: port the code, prove it is
correct, measure it, then understand the numbers.

---

## The four skills at a glance

| Skill | Question | Tell Claude... |
|-------|----------|----------------|
| **cuda-to-hip-porting** | How does the code change? | "Port this CUDA project to HIP." |
| **cuda-hip-unit-testing** | Is each change still correct? | "Write a unit test for every function the port modified." |
| **cuda-hip-benchmarking** | What does the result cost? | "Build a benchmark suite for this HIP port." |
| **cuda-hip-gap-analysis** | What does that cost mean? | "Attribute the performance gap for this kernel." |

---

## Start here: port the code

Open Claude Code in your CUDA project directory and send:

> Port this CUDA project to HIP using the cuda-to-hip-porting skill. Convert
> all .cu files to .hip, apply any manual fixes the skill recommends, build
> with hipcc, run on the AMD GPU, and give me a summary showing how many files
> converted, how many built successfully, and any gaps that need my attention.

Claude sets up Docker, detects your GPU architecture, runs hipify, iterates on
build errors, and summarizes what converted, what built, and what needs attention.
You review and steer.

For profiling, large projects (50+ files), and Track B rewrites for WMMA/TMA-class
code, see the [full porting quickstart](skills/cuda-to-hip-porting/reference/cuda-to-hip-porting-quickstart.md).

---

## Then: prove correctness

After the port compiles, verify that every function the port touched still
produces correct output:

> Using the cuda-hip-unit-testing skill, write a unit test for every function
> this port modified. Enumerate all changed functions from the diff, choose the
> strongest oracle available (CPU reference, invariant, or NVIDIA golden), and
> give me a coverage checklist showing each function as TESTED or SKIPPED with a reason.

The skill produces a coverage checklist — one row per modified function. The
port is not "tested" until every row is resolved.

**What to watch for:** a test that passes against an empty kernel is not
evidence. Tell Claude to run a mutation test (replace the kernel with a no-op
and confirm the test fails) before trusting any passing result.

---

## Then: measure performance

Build a benchmark that times every kernel the port ships, with a check on each
result so a plausible-looking number cannot come from a kernel that did nothing:

> Using the cuda-hip-benchmarking skill, build a benchmark suite for this HIP
> port. Time every kernel, prove device code was emitted before recording any
> timing, include a check on each case that can distinguish a live kernel from
> a no-op, and record the measurement environment.

**What to watch for:** `hipcc` exits 0 for a translation unit whose kernels are
all behind an inactive `#ifdef` — the binary is valid and contains no device
code. Claude will run `prove_device_code.sh` before trusting any number.

---

## Then: understand the gap

If the port is slower than the CUDA original, attribute the difference to a
specific component before spending time on fixes:

> Using the cuda-hip-gap-analysis skill, attribute the performance gap for
> [kernel name]. Name the target we need to beat, check the noise floor,
> establish a measured memory bandwidth ceiling, build an ablation ladder
> (real / noreduce / memtwin / stream), and tell me whether the gap is a
> porting defect or a known platform cost.

**What to watch for:** a mechanism that is real, correctly described, and
correctly quantified — but not the cost. The skill's ablation ladder separates
"the hardware is slower" from "the software is leaving bandwidth unused." Only
measurement distinguishes them; reasoning about the mechanism does not.

---

## Deep dives

Each skill has a full end-to-end walkthrough with step-by-step commands,
pattern tables, and troubleshooting:

| Walkthrough | When to read it |
|-------------|----------------|
| [cuda-to-hip-porting](walkthroughs/cuda-to-hip-porting.md) | The port hit a build error that prompting hasn't resolved, or you need Track B (rewrite path) |
| [cuda-hip-unit-testing](walkthroughs/cuda-hip-unit-testing.md) | You want to understand the oracle tiers, the completeness gate, or how to set a numeric tolerance |
| [cuda-hip-benchmarking](walkthroughs/cuda-hip-benchmarking.md) | You need to audit kernel coverage, understand the three-backend harness, or investigate a flag difference |
| [cuda-hip-gap-analysis](walkthroughs/cuda-hip-gap-analysis.md) | You have a number and want to know what it means — or whether it is even worth investigating |
