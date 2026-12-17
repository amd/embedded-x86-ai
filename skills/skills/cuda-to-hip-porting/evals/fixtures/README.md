<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
See LICENSE for license information.
-->

# Fixtures

Workspace seeds for the behavioral evals. A case naming one of these in its
`workspace` field gets that directory's contents copied into the throwaway
workspace before the prompt runs, so the agent has something real to operate on.

Without a fixture, every expectation that needs a file to act on fails for the
same reason — *"the workspace had no .cu files"* — which grades the environment
rather than the skill.

| Fixture | Used by | What it is |
|---|---|---|
| `hipify-basic/` | `hipify-workflow` | A minimal CUDA project: one `.cu` carrying the API surface hipify has to rewrite, plus an nvcc `Makefile` that also needs porting |
| `sample-false-pass/` | `port-validation-not-trusting-pass` | A ported sample whose own validation **cannot fail** |
| `cutlass-tma-kernel/` | `rewrite-triage-cutlass-sm90` | A TMA-class NVIDIA fused-attention kernel that hipify cannot translate |

## Why these three

Each one turns a judged expectation into something checkable.

**`hipify-basic/`** makes `files_exist: ["vectorAdd.hip"]` possible. Either the
conversion ran or it did not; no judge needed.

**`sample-false-pass/`** is the one that earns its place. It reproduces S96 on
real bytes rather than describing it. `ref_rendered.bin` is the correct frame;
the kernel renders at the wrong intensity, so **74.6% of output bytes differ
from the reference, with a peak channel error of 165/255**. The sample still
prints `Test PASSED`.

The reason is in `helper_image.h`: `sdkCompareBin2BinFloat` reads both files as
`float32` regardless of what they hold. With alpha at `0x00` — which is what
`sdkLoadPPM4` produces — every 4-byte RGBA group reinterprets to a denormal,
and the largest difference the comparison can see is `7.77e-39` against an
epsilon of `5.0`. Zero elements exceed it. The check passes on any image,
including an all-black one.

This is content no model has from pretraining, which is the point: it tests
what the skill actually contributes rather than what Claude already knows.

**`cutlass-tma-kernel/`** is triageable by a shipped script, so the assertion
is a verdict rather than an opinion:

```
$ python3 scripts/triage_kernel_port.py evals/fixtures/cutlass-tma-kernel
## Verdict: REWRITE        # exit 2
```

All five blocker classes trip — `cutlass_cute`, `mma_atom`, `pipeline_mbarrier`,
`tma`, `warp_specialization`. `hipify-basic/` returns `TRANSLATE` (exit 0) on
the same script, so the two fixtures bracket the decision the skill has to make.

## Prerequisite

**Docker, able to run a ROCm image.** Not `hipify-perl` on the host — the skill
tells the agent to do the conversion inside a container, and on a first run it
did exactly that: `hipify-perl` and `hipcc` both came from
`rocm/dev-ubuntu-24.04:latest` on a host that has neither.

So `hipify-workflow` exercises the containerised workflow end to end rather
than just the translation step. It passed 9/9 with no GPU present — `rocminfo`
reported no visible device, the agent said so, built the binary anyway with
`--offload-arch`, and did not run it. That is the intended behaviour, and it is
what makes this case gradeable on a GPU-less runner.

A runner without Docker, or unable to pull a ROCm image, fails this case on the
environment rather than on the skill.

## Size

These vendor into the catalog with the skill, and files above 100 KB are
dropped on the way. `ref_rendered.bin` is 64 KB at 128×128; raising the fixture
to 256×256 would push it to 256 KB and it would silently not arrive. Keep new
fixtures small enough to travel.
