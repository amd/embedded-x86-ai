<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# cuda-hip-unit-testing: End-to-End Walkthrough

This walkthrough demonstrates the **cuda-hip-unit-testing** skill from start to
finish. It assumes the port already exists — a directory of `.hip` files produced
by the `cuda-to-hip-porting` skill (or by hand). Follow the steps in order.

---

## Prerequisites

| Requirement | Value |
|-------------|-------|
| Skill | `cuda-hip-unit-testing` (see [skills/cuda-hip-unit-testing/SKILL.md](../skills/cuda-hip-unit-testing/SKILL.md)) |
| Port state | A CUDA-to-HIP port that compiles and links |
| AMD GPU | Required for Tier-2 and Tier-1 test execution |
| NVIDIA box | Optional — needed for Tier-1 golden-parity capture only |
| Python | 3.8+ for `list_modified_functions.py` |

The skill does **not** require an NVIDIA box. Tier-2 (CPU reference / invariant)
runs entirely on the AMD machine. Tier-1 (NVIDIA → AMD golden) is opt-in.

---

## The rule

A port modifies N functions. The skill produces a coverage checklist of all N,
and each row ends as **TESTED** or an explicit **SKIPPED (reason)**. Nothing stays
unresolved. A green test only counts as evidence if it can fail — UT5 is the
no-op mutation that confirms it can.

---

## Step 0: Enumerate All Modified Functions (the Completeness Gate)

This is the first step and the hardest to skip. Run before writing a single test.

```bash
# From the ported repo root, compare HIP port against the CUDA baseline
python3 skills/cuda-hip-unit-testing/scripts/list_modified_functions.py \
    --diff <base-commit>..<head-commit> \
    --md coverage.md \
    --json coverage.json

# If the port keeps a cuda_src/ reference tree alongside hip_src/
python3 skills/cuda-hip-unit-testing/scripts/list_modified_functions.py \
    --hip-dir hip_src --cuda-dir cuda_src \
    --md coverage.md
```

The script exits nonzero while any row is unresolved. Output is a Markdown
checklist with one row per modified function, pre-classified:

| Classification | Meaning | Action |
|---|---|---|
| `BEHAVIOUR_CHANGED` | Body differs beyond mechanical renaming | Test required |
| `MECHANICAL_ONLY` | Pure API rename, no logic change | Skip OK after confirming |
| `REVIEW` | Ambiguous — inspect the diff | Decide and resolve |

**Keep `coverage.md` in the repo.** It is the audit trail that "did we test
everything we changed?" has a provable answer.

---

## Step 1: Decide Test vs Skip for Each Row

Work through `coverage.md` top to bottom. For each row:

- **BEHAVIOUR_CHANGED / REVIEW**: the function gets a test. See Step 2.
- **MECHANICAL_ONLY**: confirm the diff is a pure `cudaMalloc`→`hipMalloc` rename
  with no logic change, then mark it:

```markdown
- [ ] `hipMemcpy2D` — SKIPPED (mechanical rename, no behaviour change)
```

A skipped row is resolved; an untouched row is not. The script cannot distinguish them.

---

## Step 2: Pick the Oracle Tier

For each function that needs a test, choose the strongest oracle your hardware
and the function's math allow.

| Tier | Oracle | Needs | Use when |
|---|---|---|---|
| **1 — CUDA golden** | Capture CUDA output on NVIDIA box; compare HIP output on AMD | NVIDIA box + AMD GPU | Both boxes reachable; function output can be bit-exact or near-exact |
| **2 — CPU reference** | Reimplement the function's math in plain C++; compare on AMD | AMD GPU only | Function logic small enough to re-express on host |
| **2 — Invariant** | Assert a property (sorted, sum conserved, valid-set membership) | AMD GPU only | Exact answer impractical; strong properties exist |
| **3 — Build-only** | Compile the test; defer GPU execution | Build host | No GPU reachable |

See `reference/oracle-strategies.md` for the full decision procedure.

**When Tier-1 parity is unreachable in principle** — a transcendental with no
AMD counterpart, an unspecified GEMM accumulation order — do not force it. Drop
to a Tier-2 tolerance oracle and document why, as `cuda-to-hip-porting` **S134**
prescribes.

---

## Step 3: Generate Fixed, Seeded Inputs

Deterministic inputs are mandatory. The same bytes must feed both the reference
capture and the HIP run, now and six months from now.

```cpp
// Fixed seed — never wall-clock, never un-seeded RNG
std::mt19937 rng(0x1234'5678);
std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

std::vector<float> input(N);
std::generate(input.begin(), input.end(), [&]{ return dist(rng); });
```

For Tier-1: the same seed feeds both the NVIDIA capture and the AMD compare run.
For Tier-2: the same seed feeds both the CPU reference and the GPU run.

---

## Step 4: Produce the Reference Output

### Tier-1: Capture on the NVIDIA box

```bash
# Credentials are supplied at runtime — never stored
export NVIDIA_HOST=your-nvidia-box.example.com
export NVIDIA_USER=yourname

bash skills/cuda-hip-unit-testing/scripts/capture_golden_nvidia.sh \
    --function filter_disparity \
    --seed 0x12345678 \
    --n 65536 \
    --output golden/filter_disparity.bin
```

The script builds the original CUDA function, runs it with the fixed inputs,
and dumps the output as a binary blob to the `--output` path. Store the blob
in `tests/golden/`.

### Tier-2: Run the CPU reference or assert the invariant

```cpp
// CPU reference for an elementwise masking kernel (UT1 pattern)
void filter_disparity_cpu(const float* disp, const float* conf,
                           float* out, int n, float threshold) {
    for (int i = 0; i < n; ++i)
        out[i] = (conf[i] >= threshold) ? disp[i] : 0.0f;
}
```

The CPU reference must not share the kernel's bug. For anything non-trivial,
cross-check it against an independent formulation (`cuda-to-hip-porting` **S137**).

---

## Step 5: Run the HIP Function and Compare

```bash
# Build and run the HIP function on the AMD box; compare against reference
bash skills/cuda-hip-unit-testing/scripts/compare_hip_amd.sh \
    --function filter_disparity \
    --seed 0x12345678 \
    --n 65536 \
    --golden golden/filter_disparity.bin \   # Tier 1
    # or: --cpu-ref filter_disparity_cpu    # Tier 2
    --tol 1e-5                              # from S138 measured gate
```

The tolerance is set from a measured sweep (`cuda-to-hip-porting` **S138**),
not from "whatever makes the test green." Bit-exact parity (`--tol 0`) is
appropriate for integer and simple-float kernels.

**Before trusting a passing test — UT5.** Gut the kernel to a no-op and confirm
the test goes red:

```cpp
// Temporarily stub the kernel
__global__ void filter_disparity_kernel(...) {
    // intentionally empty — UT5 mutation test
}
```

Run the test. If it still passes, the oracle cannot detect an empty kernel and
the test is not evidence. Fix the oracle, then restore the kernel.

---

## Step 6: Drop the Test into the Library and Close the Row

Place each test as a self-contained harness in `tests/`. No ROS, no gtest
framework required — the `ess_kernel_test_standalone.cpp` pattern works:

```cpp
// tests/filter_disparity_test.cpp — standalone, no external framework
#include "hip/hip_runtime.h"
#include "filter_disparity.hip"   // the ported kernel

int main() {
    // ... set up inputs, run kernel, compare, print PASS/FAIL, exit 0/1
}
```

Then mark the row in `coverage.md`:

```markdown
- [x] `filter_disparity_kernel` — TESTED (Tier-2 CPU reference, tol=1e-5, UT1)
```

---

## Step 7: Confirm Closure

Re-run the completeness gate. It should exit 0:

```bash
python3 skills/cuda-hip-unit-testing/scripts/list_modified_functions.py \
    --diff <base>..<head> --json coverage.json
# exit 0 → all N rows resolved
```

If any row is still unresolved, the port is not covered. Only when all N rows
are `TESTED` or `SKIPPED (reason)` is the coverage checklist closed.

**Capture the lesson.** If a function surfaced a new testing problem not in the
catalogue, add a UT entry to `reference/unit-test-patterns.md`. If it reused
an existing pattern, note the reuse — that is the catalogue paying off.

---

## Pattern Quick Reference

| UT | Pattern | Oracle | Seeded from |
|----|---------|--------|-------------|
| UT1 | Elementwise / masking kernel via CPU-recomputed expectation | 2 | `isaac_ros_ess` FilterDisparity / ApplyConfidenceThreshold |
| UT2 | Pipeline output via valid-set invariant | 2 | `isaac_ros_depth_segmentation` Bi3D pipeline |
| UT3 | Reduction via CPU scalar loop; guards the wave64 half-sum trap | 2 | `reduction` sample |
| UT4 | Golden-parity capture: NVIDIA reference → AMD compare | 1 | `nvidia-amd-golden-parity.md` |
| UT5 | No-op kernel detection (mutation test): prove the harness can fail | n/a | `ohm` (12 kernels), `nerfacc` (10 kernels) |
| UT6 | Dyadic inputs make a bitwise oracle FMA contraction cannot move | 2 | `cuRobo` `acceleration_loop_idx_kernel` |
| UT7 | Match polynomial degree to stencil order for exact derivative oracle | 2 | `cuRobo` `position_clique_loop_idx_fwd_kernel` |
| UT8 | Contract test for a structural shim; membership bitmask + negative control | 2 | `symforce/caspar` `labeled_partition` |
| UT9 | Enumerate the whole domain; mandatory for a rounding-mode shim | 2 | `nvdiffrast` `__frcp_rz` |

---

## Troubleshooting

| Problem | Action |
|---------|--------|
| Test passes against an empty kernel | Oracle cannot fail — fix it (UT5) |
| Bit-exact parity unreachable | Expected for transcendentals / GEMM accumulation — set a measured tolerance (S134, S138) |
| CPU reference agrees with a wrong kernel | Cross-check the reference against an independent formulation (S137) |
| `list_modified_functions.py` exits nonzero | Unresolved rows in coverage.md — resolve all N before claiming the port is covered |
| Wave64 reduction gives wrong results | Half-sum trap — see UT3 and `cuda-to-hip-porting` S67 |
| NVIDIA box credentials | Supply at runtime via env var — never store in the repo |

For cross-vendor tolerance machinery, see:
- [reference/oracle-strategies.md](../skills/cuda-hip-unit-testing/reference/oracle-strategies.md)
- [reference/unit-test-patterns.md](../skills/cuda-hip-unit-testing/reference/unit-test-patterns.md)
- [cuda-to-hip-porting reference/numerics-and-validation.md](../skills/cuda-to-hip-porting/reference/numerics-and-validation.md) (S134–S138)
