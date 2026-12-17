<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Unit-test patterns (UT series)

The growing catalogue. Each entry is a *reusable testing problem* discovered
while porting a real library — so the next person testing a similar function
does not reinvent the oracle. Add a new UT only when a library surfaces a
genuinely new testing problem; otherwise reuse an existing one and note the
reuse (reuse is evidence the catalogue covers the space).

Numbering is **UT1, UT2, …**, distinct from the porting skill's S-series.

Each entry: **Trigger** (when it applies) · **Oracle** (which strategy, see
`oracle-strategies.md`) · **Template** (the harness shape) · **Trap** (the
failure mode it guards against) · **Seeded from** (the real port it came from).

---

## UT1 — Elementwise / masking kernel via CPU-recomputed expectation

**Trigger.** A kernel where each output element is a pure function of the
corresponding input element(s) and some scalar parameters — thresholding,
masking, clamping, an elementwise transform. One thread, one pixel, no
cross-thread interaction.

**Oracle.** (b) CPU reference + (c) invariant. For each element, recompute in
plain host C++ what the kernel *should* produce, and assert an exact match. No
NVIDIA box needed; runs Tier 2 on the AMD GPU.

**Template.** Seeded deterministic input (index-derived, not RNG) → run kernel →
copy back → host loop recomputing the per-element rule → exact compare → count
and print PASSED/FAILED. Self-contained `main()`, no gtest, no ROS.

**Trap.** The kernel "works" on uniform input but mishandles edge values. Seed
inputs that deliberately hit every branch — in-range, out-of-range, NaN, inf,
exactly-on-boundary — so the test exercises the predicate, not just the happy
path.

**Seeded from.** `isaac_ros_ess`, `src/filter_disparity.hip.cpp` —
`FilterDisparityKernel` zeroes a pixel iff `!isfinite(d) || d < min_disp ||
d > max_disp`, else leaves it unchanged; `ApplyConfidenceThresholdKernel` zeroes
disparity iff `!isfinite(conf) || conf < threshold`. The shipped harness
`test/ess_kernel_test_standalone.cpp` is the reference implementation of this
pattern: it seeds invalidity by index (`i%7, i%11, i%13, i%17`), then asserts
"invalid → exactly 0.0f" and "valid → exactly equal to input". This is the
gold-standard shape to copy.

---

## UT2 — Pipeline / multi-stage output via valid-set invariant

**Trigger.** The modified function feeds a multi-stage pipeline whose exact
output is impractical to recompute on the host (several kernels, data-dependent
control flow), but whose output values are drawn from a **known discrete set**.

**Oracle.** (c) invariant — assert every output value is a member of the expected
set, rather than recomputing the exact value. Tier 2.

**Template.** Run the pipeline on a controlled input → for each output element,
assert it equals one of the allowed values → optionally histogram the values to
confirm the distribution is plausible (not all one level).

**Trap.** A set-membership check is *weaker* than an exact oracle: a wrong-but-
valid output passes. Strengthen it where you can — add a count/histogram
assertion (e.g. "more than one disparity level is populated") so a kernel that
collapses every pixel to a single valid value is still caught.

**Seeded from.** `isaac_ros_depth_segmentation`,
`hip_src/tests/test_full_pipeline.cpp` — the Bi3D pipeline output is asserted to
be one of `disparityLevels.values` (`i*3`: 0, 3, 6, 9, …), with a per-level
histogram check that levels are actually populated. Use this when a function sits
inside a pipeline you cannot cheaply invert, but whose legal outputs are
enumerable.

---

## UT3 — Reduction via CPU scalar reference (guards the wave64 half-sum)

**Trigger.** A kernel that reduces across threads — sum, max, min, dot product,
histogram accumulation — especially one that was touched by a wave-size fix
(`cuda-to-hip-porting` S67) or uses warp shuffles.

**Oracle.** (b) CPU reference: a plain host scalar loop computing the same
reduction over the same inputs; assert `GPU == CPU` (exact for integers, measured
tolerance for float — reuse `err_ratio` from `cuda-to-hip-porting` S138).

**Template.** Seeded input array → run reduction kernel → single scalar (or small
array) result back → host `for` loop computing the reference reduction → compare.

**Trap — this is the whole point of UT3.** A warp-shuffle reduction whose loop
bound was written for a 32-wide warp (`offset = 16`) silently sums only the lower
32 lanes on a 64-wide wavefront (`cuda-to-hip-porting` S67). The kernel runs, the
result is plausible, and nothing throws. A CPU scalar reference over the full
array is exactly what exposes it: the GPU sum will be wrong by the dropped lanes.
**Seed inputs where the top and bottom halves of each wave differ** (e.g. value =
index), so a half-sum is numerically distinguishable from the full sum — a
constant input would make the bug invisible.

**Seeded from.** `cuda_samples`,
`cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.hip` — the `reduce0..N`
template kernels. This library has **no unit test yet**, so UT3 is also the
worked example of the skill's *generate-a-test-where-none-existed* path, not just
adapting an existing one.

---

## UT4 — Golden-parity capture (NVIDIA reference box → AMD compare)

**Trigger.** A modified function where you want true cross-vendor parity and both
an NVIDIA reference box and the AMD box are reachable — and the op is close
enough to bit-exact for parity to be meaningful (see UT's oracle (a) caveats).

**Oracle.** (a) CUDA golden reference. Capture the original CUDA function's output
on seeded inputs on the NVIDIA box; compare the HIP output against that golden on
the AMD box. Tier 1.

**Template.** Full workflow in `nvidia-amd-golden-parity.md`: deterministic seeded inputs
written to a binary blob → `capture_golden_nvidia.sh` builds+runs the original CUDA
function on the NVIDIA box, dumps inputs+outputs → transfer golden to the AMD box
→ `compare_hip_amd.sh` builds+runs the HIP function on the identical inputs and
compares with a measured tolerance.

**Trap.** Parity is not always reachable (`cuda-to-hip-porting` S134): a
transcendental with no AMD instruction, an unspecified GEMM order. When the
golden diff is large *for structural reasons*, do not loosen the tolerance until
it passes — switch to a documented S134/S138 tolerance bar and record *why*
parity is unreachable. Forcing UT4 onto a non-bit-exact kernel produces either a
meaningless-loose gate or a permanently red test.

**Seeded from.** The design workflow (`nvidia-amd-golden-parity.md`). **Status: the
round trip is pending hardware validation** — it requires simultaneous NVIDIA
and AMD access, which was not available at
authoring time. UT1–UT3 (Tier 2) are the validated default until then.

---

## UT5 — No-op kernel detection (mutation test)

**Trigger.** Any harness you are about to trust — a unit test, a benchmark, a
parity check. Run it once the harness is green, *before* reporting a number from
it. Fires hardest on a port you did not write, where you cannot assume the kernel
bodies survived hipify.

**Oracle.** (d) before/after snapshot, inverted: the reference is *the harness
failing*. Mutate the kernel into a no-op and require the check to turn RED.

**Template.**

```bash
for each kernel:
    inject `return;` immediately after the kernel's opening brace
    rebuild the harness
    run it
    require the output to contain "FAIL"      # PASS here is the defect
    restore the original source
```

Find the brace by walking the parameter list from `__global__ void <name> (` and
matching parentheses — `__global__ void` and the name may be split across lines
(template kernels usually are), so a single-line regex misses them.

**Trap — the one this exists for.** A harness that allocates buffers, launches a
kernel and prints a plausible time proves *nothing* about the kernel. Two
independent failure modes it catches, both observed:

1. **The port shipped empty kernels.** `ohm` landed with all 12 kernels as
   `__global__ void X(...) {}` — 131 lines total, no device code emitted — and
   "compiled successfully" the whole time. (See `cuda-to-hip-porting` S62 for the
   static counterpart: proving the fatbin actually contains instructions.)
2. **The harness's own check cannot fail.** On first run against `ohm`, 2 of 12
   harnesses passed with the kernel gutted. `seedFromOuterRegions` asserted only
   that nothing had been *lost*, which a kernel writing nothing satisfies;
   `migrateResults` counted sentinel values but never required any to be present.
   Both were written in good faith and both would have shipped green.

Case 2 is the important one: it is a defect in *your test*, and no amount of
reading the kernel finds it. Rewrite the check around an assertion a no-op cannot
satisfy — pre-fill outputs with a sentinel and require the sentinel to be gone, or
require a positive count of a value only the kernel can produce.

Run it on **every backend you report from**. A harness can detect a no-op on one
backend and not another.

**What this test does not cover.** Surviving UT5 means the check notices a
*gutted* kernel. It does not mean the check notices a kernel that is subtly
wrong. A gate can pass UT5 and still be structurally blind to the property you
actually care about — UT8 is that failure for a structural primitive, UT9 for a
rounding mode. Both passed an arm that was known-wrong by construction.

**Seeded from.** `ohm` (12 kernels, OpenCL-dialect gputil port) and `nerfacc` (10
kernels, PyTorch extension). Script shape:
`libraries/.../ohm/bench/mutation_test.sh` in the cuda-to-hip-libraries repo.
Cost is one rebuild per kernel, so it is cheap enough to run in CI for a small
kernel set and on demand for a large one.

---

## Adding a new pattern

When a library run surfaces a testing problem none of UT1–UTn covers, append
UT(n+1) with the five fields above, grounded in the real function (cite the
file). When a library reuses an existing UT, you need not add anything — but a
one-line note in that library's test ("oracle: UT1") helps the next person and
keeps the catalogue honest about coverage.


---

## UT6 — Dyadic inputs: a bitwise oracle that FMA contraction cannot move

**Problem.** The natural reference for a sequential kernel is to replay its recurrence on
the CPU. But an expression like

```cpp
vel[h] = vel[h-1] + acc[h] * dt[h];
```

is an FMA candidate. hipcc contracts it into a single fused op; a plain CPU loop does not.
The two then disagree in the low bits and the disagreement **compounds** along the
recurrence. The usual response is to reach for a tolerance — which quietly gives up the
ability to detect a real error of similar size.

**Technique.** Choose inputs on which every operation is *exact* in binary floating point.
Then contraction cannot change the result, because there is nothing to round:

* `dt = 0.5` (a power of two)
* all values multiples of `1/8`
* magnitudes kept far below `2^24`

Products and sums of such values are exactly representable, so fused and unfused arithmetic
agree **bit for bit**, and the gate becomes exact equality with zero tolerance.

Pair it with a second case using realistic non-dyadic data and a double-precision reference
at a stated tolerance, so the exact result is not diluted by the messy one and each is
reported separately.

**Evidence.** cuRobo `acceleration_loop_idx_kernel`, 114,688 points, semi-implicit Euler
over a 64-step horizon: measured worst error **0**, on both the GPU and the HIP-CPU backend.

**When it does not apply.** Kernels whose maths is not closed under dyadic rationals —
anything with a divide by a non-power-of-two, a transcendental, or a reduction whose order
the hardware chooses. Use UT3 or a tolerance set by measurement (S138) there.

---

## UT7 — Match the polynomial degree to the stencil order for an exact derivative oracle

**Problem.** Finite-difference kernels look like they need a tolerance: the stencil is only
an approximation of the derivative, so any smooth test function leaves truncation error, and
you end up guessing a bound that also hides real bugs.

**Technique.** A finite-difference stencil of order *p* is **exact** for polynomials of
degree ≤ *p* — its error term is proportional to a derivative that vanishes. So read the
stencil the kernel actually ships, work out what it is exact for, and feed it exactly that:

| stencil | accurate to | exact for |
|---|---|---|
| `(p3 - p1)/2h` (central 1st) | 2nd order | degree ≤ 2 |
| `(p1 - 2p2 + p3)/h²` (central 2nd) | 2nd order | degree ≤ 3 |
| `(1/12, -2/3, 0, 2/3, -1/12)/h` | 4th order | degree ≤ 4 |
| `(-1/12, 4/3, -5/2, 4/3, -1/12)/h²` | 4th order | degree ≤ 5 |
| `(-1/2, 1, 0, -1, 1/2)/h³` (central 3rd) | 2nd order | degree ≤ 4 |

Pick the **highest** degree all the stencils in use are still exact for: every tap then
contributes (so a wrong coefficient is detectable) while the expected value stays a closed
form.

**Read the branch the build actually takes.** cuRobo's differencing kernel has both a 3-point
and a 5-point path behind `useStencil`, and the launcher defines `USE_STENCIL true`. Deriving
the oracle from the 3-point branch would have produced a wrong expectation for the code that
actually runs.

**Sanity check on the result.** Residual error should scale like the `h^-1`, `h^-2`, `h^-3`
the stencil divides by — that is float round-off being amplified. cuRobo measured
4.8e-07 / 1.7e-05 / 1.2e-03 / 8.8e-03 for position/velocity/acceleration/jerk at `dt = 0.05`,
which is the expected progression. A *flat* error profile across the derivatives would mean
something other than rounding.

**Check only where the stencil applies.** Boundary cells run different code (start/goal
extrapolation). Count and report them separately rather than folding them into the gate.

---

## Choosing check strength: coverage vs depth

Not every harness needs an oracle. Two different jobs get conflated:

* **"Does this kernel still compute the right thing?"** — needs UT1–UT4, UT6, UT7.
* **"How fast is this kernel, and did it actually run?"** — needs far less.

For a **performance** harness, this cheap set is usually enough:

1. **sentinel fill** — pre-fill every output with a value no correct result can produce, and
   require it to be gone. This is what makes UT5 work even for identity-like transforms.
2. **finite** — no NaN/Inf anywhere in the outputs.
3. **determinism** — two launches on identical input must agree bitwise.
4. **a cheap domain invariant** where one exists — e.g. forward kinematics must emit
   unit-norm quaternions (cuRobo: measured max `|q|-1 = 0` over 4096 robots), a permutation
   must be its own inverse, a max-reduction's result must appear in its input.

Plus UT5, so "this harness measures this kernel" stays provable regardless.

Then **say which harness got which**. A README that presents an invariant check and a
closed-form oracle in the same table, with no distinction, invites the weaker one to be read
as a proof. Being explicit about what is *not* covered costs one sentence and is the
difference between a useful artifact and a misleading one.

---

## UT8 — Contract test for a structural shim (and why a numeric check cannot do it)

**Problem.** A port that emulates a *structural* primitive — a partition, a scan, a sort
key, a group membership — has no way to tell a correct emulation from an incorrect one
using the library's own checks.

This is not hypothetical. A timing probe that replaced `cg::labeled_partition` with a plain
`binary_partition` — putting **every lane in the wrong subgroup** — ***passed*** the
benchmark's correctness check. That check is exact sum **conservation**, and conservation
survives a wrong grouping: a whole wave reducing together and adding its total to one target
still moves every unit of mass exactly once. The library's mutation test (UT5), which proves
each harness detects a *gutted* kernel, did not catch it either.

So nothing in the repository could distinguish a correct `labeled_partition` from an
incorrect one, and the port had shipped one for months on that basis.

> **Numeric end-to-end checks do not validate structural primitives.** They validate the
> arithmetic that runs *on top of* the structure. Test the contract itself.

**Technique — the membership bitmask.** For `labeled_partition` the contract is: *two
threads share a subgroup exactly when their labels are equal.* Make the structure
observable by choosing addends that cannot alias:

```cpp
// Each lane reduces (1 << lane) over its own subgroup.
// The addends are distinct powers of two, so the SUM *is* the membership
// bitmask -- recoverable bit for bit, not just in aggregate.
uint32_t mask = reduce(my_subgroup, 1u << lane, plus<uint32_t>());
out[global_lane] = mask;
```

The host recomputes the expectation directly from the labels and compares bit for bit. No
tolerance, no aggregate, no way for a wrong grouping to produce a right answer.

The same trick generalises: give each element a value that identifies it uniquely under the
combining operator, and the operator's output becomes a transcript of the structure.

**The negative control is mandatory.** A test that cannot fail proves nothing — the whole
reason this pattern exists is that the existing checks could not fail. Run it against a
deliberately label-ignoring partition and confirm it fails. In the originating case it
failed **256/256**.

**Prefer a test runnable against the native implementation.** Written against the
backend-selecting header, the same test runs on CUDA, where it exercises the real
`__match_any_sync`. That validates the *test* against the reference implementation before
you trust it to judge the shim — otherwise a bug in the test and a bug in the shim can agree.

**Evidence.** symforce/caspar `bench/partition_test.cpp`: verified a new shim against the old
at label cardinalities 1 / 2 / 7 / 64 / 1024 / 100000, with the label-ignoring negative
control failing every case.

**When to reach for it.** Any shim whose job is to produce a *structure* rather than a
number — see `cuda-to-hip-porting` S183 for the cost side of the same shims, and S185 for
why fixing one copy is not enough.

---

## UT9 — Enumerate the whole domain when the whole domain is enumerable

**Problem.** A shim implementing a *rounding mode* cannot be validated by sampling, and
the usual end-to-end gate may be structurally blind to it.

**Oracle.** (b) CPU reference — but exhaustive rather than sampled.

**Trigger.** Any shim for a missing `float` intrinsic where the port had to reconstruct a
rounding mode: `__frcp_rz` / `_rd` / `_ru`, directed-rounding conversions, a `__fdiv_*`
stand-in. `cuda-to-hip-porting` S189 is the construction; this is how you prove it.

**Technique.** A unary `float` function has 2³² inputs. Check all of them against a
reference; it takes minutes on a CPU with OpenMP and needs no GPU.

```c
#pragma omp parallel for reduction(+:mismatch)
for (long long i = 0; i <= 0xFFFFFFFFLL; i++) {
    uint32_t bits = (uint32_t)i; float x; memcpy(&x, &bits, 4);
    if (isnan(x)) continue;
    /* compare BIT PATTERNS of reference(x) and candidate(x), not values --
       a value compare makes -0.0 and +0.0 agree when they must not */
    ...
}
```

**Why sampling is not good enough, and the reason is structural.** The inputs where two
rounding implementations disagree are precisely those whose exact result sits within an
ulp of a representable boundary. They are a vanishing fraction of the domain and a random
sample will not contain them. Passing a million random inputs tells you almost nothing;
passing all of them tells you everything.

> If a shim's whole input domain is enumerable, enumerate it. "Spot-checked against the
> original" is not a claim about a rounding mode.

**Evidence.** nvdiffrast `frcp_rz_exhaustive.c`: **0 mismatches over 4,278,190,082
non-NaN patterns** for the fp32 reconstruction against the fp64 original. That is a
guarantee, not evidence — and it is what the landed fix's correctness rests on, because
the benchmark's own gate could not see the property at all (see below).

**The gate this replaces could not fail.** The library's texture benchmark checks that a
**constant** texture survives filtering — every filter is a convex combination of texels,
so all outputs must equal the input exactly. A good check for a filtering bug, and
**blind to rounding mode**: the timing-only arm, built with a deliberately *wrong*
rounding mode, also reported `check: PASS`, because with a constant texture every rounding
produces the same convex combination.

> A correctness gate that passes a known-wrong variant is not validating the property you
> care about. Name what the gate covers, and verify what it does not by other means.

That is UT5's lesson arriving from the other direction: UT5 mutates the *kernel* and
requires the check to go red; here the mutation was a *semantic* one the check was
structurally incapable of seeing. A harness can survive UT5 and still be blind.

**Limits.** Enumeration is available for unary `float`. It is not available for `double`
(2⁶⁴), and for a binary `float` operator (2⁶⁴ pairs) it is not available either — there,
fall back to exhaustive enumeration of one argument against a stratified sample of the
other, and say in the output that that is what you did.

*Scope: the instance this was drawn from is one shim, `__frcp_rz`, on a single
AMD target and ROCm build. The `_rd`/`_ru` variants in S189 are derived and were
never built — each needs its own run of this test.*
