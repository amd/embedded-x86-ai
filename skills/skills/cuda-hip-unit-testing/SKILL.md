---
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
name: cuda-hip-unit-testing
version: "0.1.0"
description: >-
  Adds a focused regression unit test for every function changed during a
  CUDA-to-HIP port, so a human or AI can be confident an edit did not silently
  break that function. Scope is deliberately narrow: one test per modified
  function, proving that function's numerical behaviour, NOT a full library
  test suite. Oracle is tiered by available hardware: capture golden output on
  an NVIDIA reference box and compare against the AMD run when both are
  available; fall back to a CPU-reference or invariant oracle that runs on the
  AMD box alone; fall back to build-only when no GPU is reachable. Credentials
  for any reference box are supplied at runtime and never stored. Pairs with
  the cuda-to-hip-porting skill: that skill changes the code, this skill proves
  each change. Use when: unit test, regression test, per-function test, did my
  change break it, CUDA-HIP parity, NVIDIA vs AMD numerical difference, golden
  output, numerical validation of a ported kernel, test a modified .hip
  function, HIP kernel correctness.
---

# cuda-hip-unit-testing

A change-triggered regression net for CUDA-to-HIP ports.

**The rule:** when a port modifies a function, that function gets a unit test
proving it still produces correct output — and **every** modified function is
accounted for, not just the ones someone remembered. Not the whole library; just
the functions the port touched. A green test means "my edit to this function did
not change its behaviour," and nothing stronger. That is enough to port with
confidence.

**The guarantee:** if a port modifies N functions, the skill produces a coverage
checklist of all N, and each one ends as **TESTED** or an explicit **SKIPPED
(reason)**. Nothing stays unresolved. The list of N comes from the port *diff*
(`scripts/list_modified_functions.py`), not from memory — which is what makes
"all N" a guarantee rather than a hope.

This is the testing counterpart to `cuda-to-hip-porting`. That skill is how the
code changes; this skill is how each change is proven. Both grow the same way:
every library run through them either contributes a new reusable pattern or
reuses an existing one.

---

## When this skill fires

- A function was modified during a port (hipify rename that changed behaviour, a
  wave-size rewrite, a shuffle-reduction replaced with a block reduction, a
  library call repointed, a stubbed intrinsic).
- Any time you want "did this edit break this function?" answered before trusting
  the full pipeline.

It does **not** fire for functions hipify converted with zero behavioural change
(a pure `cudaMalloc`→`hipMalloc` rename needs no test). Test where you *changed
behaviour or made a judgement call*, which is exactly where ports go wrong.

---

## Scope bar (read this first)

| This skill DOES | This skill does NOT |
|---|---|
| Prove one modified function in isolation | Prove the whole library works |
| Catch "my edit changed the numbers" | Replace the library's own integration/E2E tests |
| Give fast, local confidence per change | Benchmark or measure performance |
| Grow a reusable catalogue of test patterns | Require a full reference test suite to exist first |

A passing unit test here is a floor, not a ceiling. It is the minimum evidence
that an edit is safe, produced cheaply enough that there is no excuse to skip it.

**A green test is only evidence if it is capable of failing.** Before trusting one,
mutate the function into a no-op and confirm the test turns red — UT5. On the first
library run through this skill, 2 of 12 harnesses passed against a gutted kernel.

---

## What a user gets

Point the skill at a finished (or in-progress) CUDA→HIP port. Concretely:

1. It **lists every function the port modified** (N of them), straight from the
   diff — so the set is authoritative, not guessed.
2. For **each** of those N, it drives a focused unit test to be written (or an
   explicit skip to be recorded for pure mechanical renames).
3. It ends with a **coverage checklist** showing all N resolved — `TESTED` or
   `SKIPPED (reason)` — so "did we test everything we changed?" has a provable
   answer instead of a hopeful one.

So if your port changed N functions, you get up to N focused tests plus a
checklist accounting for all N. It does **not** test functions the port left
untouched (a pure rename needs no test), and it does **not** attempt whole-library
coverage — only the modified set, in full.

---

## How tests actually run — the three tiers

The oracle (the source of truth to compare against) is chosen by the hardware you
can reach **right now**. The skill never *requires* an NVIDIA box; it *uses* one
if you have it.

| Tier | You have | Oracle | Runs where | Strength |
|---|---|---|---|---|
| **1 — Golden parity** | NVIDIA reference box (the NVIDIA baseline) **and** the AMD target | Capture original CUDA output on the NVIDIA box as golden data; compare the HIP output against it | Capture on NVIDIA, compare on AMD | Strongest — real cross-vendor parity |
| **2 — Local oracle** | The AMD target only | A CPU-reference reimplementation (UT: CPU oracle) or a mathematical invariant (UT: invariant) | Entirely on the AMD box | Strong, self-contained |
| **3 — Build-only** | No GPU reachable | Compile the test + run any CPU-only oracle; defer GPU execution | Build host | Weak — catches compile/structural breakage only |

**Credentials are never stored.** Tier 1 is opt-in. If you have an NVIDIA
reference box, the capture script takes its host and credentials at **runtime**
(env var or interactive prompt) and nothing is written to the skill or the repo.
A user with no NVIDIA box operates at Tier 2 by default — a CPU-reference oracle
that runs on their AMD GPU with no NVIDIA dependency at all. This is what makes
the skill usable by any customer, not just teams with both vendors' silicon.

When Tier-1 parity is *unreachable in principle* (a transcendental with no AMD
counterpart, an unspecified GEMM accumulation order — see
`cuda-to-hip-porting` **S134–S138**), do not force it. Drop to a Tier-2 tolerance
oracle and document why, exactly as S134 prescribes.

---

## Workflow

**Step 0 — Enumerate all modified functions (the completeness gate).** Run
`scripts/list_modified_functions.py` on the port diff. It extracts every
`__global__`/`__device__` function whose body changed and emits a coverage
checklist of N rows, each classified **BEHAVIOUR_CHANGED** (test required),
**MECHANICAL_ONLY** (skip OK once confirmed), or **REVIEW** (you decide). The
script exits nonzero while any row is unresolved, so this becomes a hard gate:
the port is not "tested" until every one of the N rows is **TESTED** or
**SKIPPED (reason)**.

```bash
# from the ported repo, against the CUDA baseline
list_modified_functions.py --diff <base>..<head> --md coverage.md --json coverage.json
# or when the port keeps a cuda_src/ reference tree
list_modified_functions.py --hip-dir hip_src --cuda-dir cuda_src --md coverage.md
```

Then, **for each row** on that checklist:

1. **Decide test-vs-skip.** BEHAVIOUR_CHANGED/REVIEW → test it. MECHANICAL_ONLY →
   confirm it is a pure rename and record **SKIPPED (mechanical rename, no
   behaviour change)**. Either way the row is resolved, not dropped.
2. **Pick the oracle** (`reference/oracle-strategies.md`). Prefer, in order:
   Tier-1 golden if both boxes are up → CPU reference → invariant → before/after
   snapshot. Reuse an existing pattern from `reference/unit-test-patterns.md`
   before inventing one.
3. **Generate fixed, seeded inputs.** Deterministic — the same bytes feed both
   the reference and the HIP run. No wall-clock, no un-seeded RNG.
4. **Produce the reference output.**
   - Tier 1: `scripts/capture_golden_nvidia.sh` on the NVIDIA box.
   - Tier 2: run the CPU reference, or assert the invariant directly.
5. **Run the HIP function on the AMD box** against the identical inputs and
   compare with the tolerance machinery from `cuda-to-hip-porting` **S138**
   (`err_ratio`, measured gate) — `scripts/compare_hip_amd.sh`.
6. **Drop the test in the library's `tests/`** as a self-contained harness (the
   `ess_kernel_test_standalone.cpp` style — no ROS, no gtest requirement), and
   mark the row **TESTED**.

**Step N+1 — Confirm closure.** Re-check the checklist: `resolved == N`. If any
row is still UNTESTED, the port is not covered. Then **capture the lesson** — if a
function surfaced a *new* testing problem, add a UT pattern to
`reference/unit-test-patterns.md`; if it reused one, note the reuse.

---

## Pattern index (UT series)

Testing patterns are numbered **UT1, UT2, …**, kept distinct from the porting
skill's S-series. Full entries in `reference/unit-test-patterns.md`.

| UT | Pattern | Oracle tier | Seeded from |
|----|---------|-------------|-------------|
| UT1 | Elementwise / masking kernel via CPU-recomputed expectation | 2 | `isaac_ros_ess` FilterDisparity / ApplyConfidenceThreshold |
| UT2 | Pipeline output via valid-set invariant | 2 | `isaac_ros_depth_segmentation` Bi3D pipeline |
| UT3 | Reduction via CPU scalar loop; guards the wave64 half-sum trap | 2 | `reduction` sample |
| UT4 | Golden-parity capture: NVIDIA reference box → AMD compare | 1 | `nvidia-amd-golden-parity.md` |
| UT5 | No-op kernel detection (mutation test): prove the harness can fail | n/a | `ohm` (12 kernels), `nerfacc` (10 kernels) |
| UT6 | Dyadic inputs make a bitwise oracle that FMA contraction cannot move | 2 | `cuRobo` `acceleration_loop_idx_kernel` (worst error 0) |
| UT7 | Match polynomial degree to stencil order for an exact derivative oracle | 2 | `cuRobo` `position_clique_loop_idx_fwd_kernel` |
| UT8 | Contract test for a structural shim; membership bitmask + mandatory negative control | 2 | `symforce/caspar` `labeled_partition` (a wrong grouping passed every existing check) |
| UT9 | Enumerate the whole domain when it is enumerable; mandatory for a rounding-mode shim | 2 | `nvdiffrast` `__frcp_rz` (0 mismatches over 4,278,190,082 patterns; the benchmark gate passed a known-wrong rounding mode) |

The catalogue grows as libraries are run through the skill. Expect rapid early
growth, then saturation: later libraries increasingly reuse UT1–UTn rather than
add new ones. That flattening is the skill working, not stalling.

---

## Reference

| File | What it covers |
|---|---|
| `reference/oracle-strategies.md` | The four oracle types (CUDA-golden / CPU-reference / invariant / before-after) and how to choose |
| `reference/nvidia-amd-golden-parity.md` | The Tier-1 capture-on-NVIDIA → compare-on-AMD golden workflow |
| `reference/unit-test-patterns.md` | The growing UT catalogue (UT1…), one entry per distinct testing problem |

## Scripts

| File | What it does |
|---|---|
| `scripts/list_modified_functions.py` | **The completeness gate.** Diff the port → checklist of all N modified functions, each classified test-required vs mechanical-skip. Exits nonzero until every row is resolved. Run this first. |
| `scripts/capture_golden_nvidia.sh` | Tier 1: build + run the original CUDA function on an NVIDIA box, dump seeded inputs + outputs as golden binaries. Credentials at runtime. |
| `scripts/compare_hip_amd.sh` | Build + run the HIP function on the AMD box, compare against golden (or CPU oracle) using a measured tolerance. |

## Cross-references to cuda-to-hip-porting

| Need | See |
|---|---|
| Measure what the port costs (benchmark harness, device-code proof) | `cuda-hip-benchmarking` |
| Set a tolerance when bit-exact parity is unreachable | S134, S138 |
| Port the reference implementation to both backends | S136 |
| An independent fp64 oracle for algorithmic errors | S137 |
| A self-check that cannot fail | S96 |
| Wave64 half-sum reduction trap (the bug UT3 guards) | S67 |

---

**Status:** v0.1.0. Patterns UT1–UT5 authored; the Tier-1 NVIDIA↔AMD round trip
is **pending hardware validation** (requires simultaneous NVIDIA + the AMD target access).
Tier-2 CPU-reference and invariant oracles are the validated default path.
