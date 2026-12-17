<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Numerics and Validation (S134–S138, S153–S155)

How to establish a correctness bar for a ported kernel when bit-exactness against
the CUDA path is not reachable — and how to keep that bar from degrading into a
tolerance loose enough to pass anything.

Extends **S96** ("do not trust the sample's own PASS") from *the check may be
incapable of failing* to *the check may be structurally unable to see your bug*.

**Validated on two independent ports:**

- **FlashKDA** a TMA-class NVIDIA GPU → the AMD target, bf16 I/O with mixed fp32/fp16 accumulation.
  608 tests; the measured error figures in S134–S138 are from this port.
- **fp6_llm** (Quant-LLM / TC-FPx) a pre-TMA NVIDIA GPU → the AMD target, FP6/FP5 weight-quantized
  GEMM, fp16 I/O with fp32 accumulation. 87 tests on the AMD target and 77 on an
  NVIDIA baseline; the figures in S153–S155 are from this port.

The second port is where S153–S155 come from, and it is not a coincidence that
they only appeared once a port was measured against its original on NVIDIA —
**the defects S154 and S155 describe are invisible from a single backend.**

---

## S134: Decide the Correctness Bar Before You Port

Do this first. It determines how you write the kernel, not just how you test it.

### The Question

*Can this kernel be made bit-identical to the CUDA path on AMD hardware?*

**Yes, if** every operation has an AMD counterpart with identical results: IEEE
arithmetic, the same rounding modes, the same order of operations, no
hardware-approximated transcendentals, no library GEMM whose accumulation order
you do not control.

**No, if any of these hold:**

| Blocker | Why |
|---|---|
| A transcendental with no AMD counterpart | gfx11 has **no `tanh` instruction**. `tanh.approx.f32` must be re-derived from `exp2`/`rcp`. Both are ~1 ULP; they are not the same 1 ULP. |
| A matrix instruction whose accumulation order matters | The gfx11 WMMA internal order matches neither PTX `mma.sync` nor rocBLAS, and **none of the three is specified**. |
| A vendor library GEMM in the reference | `cublasGemmEx` and `rocblas_gemm_ex` pick different internal orders and tile shapes. |
| Fast-math-dependent instruction selection | `rsqrtf()` may or may not lower to `v_rsq_f32` depending on flags. |

### If the Answer Is No

Say so **in the tests**, not in a comment. Keep the exact bar where it is
reachable and switch to a tolerance bar only where it is not.

> **Precondition — read before copying the code below.** The backend-keyed shape
> is correct only when **the reference models the kernel**, so bit-exactness is
> genuinely reachable on the backend the reference was written against. That is
> FlashKDA's case: `torch_ref.py` models the CUDA kernel down to its inline PTX,
> which is the whole reason `torch.equal` means anything there.
>
> It is **wrong** when the reference is an independent implementation — a vendor
> BLAS, an fp64 oracle, a NumPy model. Then the kernel is bit-identical to it on
> *neither* backend, and keying exactness on the backend simply fails on NVIDIA.
> Measured: it produced 49 failures on an embedded NVIDIA reference box, none of them a kernel
> defect. **See S154**, which generalizes this correctly.

```python
def assert_match(actual, expected, msg="", tol=None):
    """Exact on CUDA, tolerance on ROCm -- ONLY when `expected` models the kernel."""
    if not IS_ROCM:
        assert torch.equal(actual, expected), f"{msg}: {_detail(actual, expected)}"
        return

    tol = DEFAULT_TOL if tol is None else tol
    assert actual.shape == expected.shape, \
        f"{msg}: shape mismatch {tuple(actual.shape)} vs {tuple(expected.shape)}"
    assert torch.isfinite(actual.float()).all(), f"{msg}: output contains NaN/Inf"
    r = err_ratio(actual, expected)
    assert r <= tol, f"{msg}: {_detail(actual, expected)} (tol={tol:.1e})"
```

Two properties of this shape matter:

- **The NVIDIA bar is not weakened.** Porting to AMD must not relax the existing
  backend's tests — *where that bar was reachable to begin with*. One function,
  two bars, selected by `torch.version.hip`.
- **The failure message carries the evidence** (`err_ratio`, `max_abs`,
  `mean_abs`, `ref_rms`). A tolerance failure that prints only "assertion failed"
  cannot be triaged into *drifted slightly* vs *completely wrong*.

Also assert **finiteness separately**. A tolerance check on an all-NaN tensor can
pass or fail confusingly depending on the metric; an explicit `isfinite` check
gives the real diagnosis. This is exactly how FlashKDA's stale-LDS bug (S123)
presented — output entirely NaN.

### Document Why, Next to the Bar

Write down the specific mechanisms, so the next person does not "fix" a tolerance
that is correct:

> On AMD that bar is not reachable, for two reasons that are structural rather
> than fixable: (1) gfx11 has no `tanh` instruction, so the sigmoid is computed
> from a different (also ~1 ULP) formula than PTX `tanh.approx.f32`; (2) the GEMM
> accumulation order of the gfx11 WMMA instruction does not match the order
> rocBLAS/hipBLASLt uses inside `torch.matmul`, and neither order is specified.

---

## S135: Match Rounding Semantics Explicitly

Everything that *can* be made bit-exact should be. The smaller the set of
deliberate divergences, the more diagnostic your tolerance is.

### Do Not Fuse What the Reference Does Not

A compiler contracting `a*b + c` into an FMA, or keeping an intermediate in fp32
where the reference rounded to bf16, changes results in ways that accumulate.
If the reference performs a bf16 multiply as upcast → multiply → round, reproduce
exactly that:

```cpp
// bf16 * bf16 -> bf16 with a single rounding at the end, i.e. torch semantics.
// Deliberately NOT fused: the reference rounds every intermediate and every
// rounding is observable in the output.
__device__ __forceinline__ bf16_t bf16_mul(bf16_t a, bf16_t b) {
    return f32_to_bf16(bf16_to_f32(a) * bf16_to_f32(b));
}
```

Association order is load-bearing too. `(a*b)*c` and `a*(b*c)` differ in bf16.

### Reproduce the Conversion, Including Edge Cases

Round-to-nearest-even, matching `torch.Tensor.to(torch.bfloat16)` and
`cutlass::bfloat16_t`, including quiet-NaN canonicalization:

```cpp
__device__ __host__ __forceinline__ bf16_t f32_to_bf16(float f) {
    union { float f; uint32_t u; } c;
    c.f = f;
    bf16_t r;
    if ((c.u & 0x7fffffffu) > 0x7f800000u) {  // NaN
        r.storage = 0x7fc0u;
        return r;
    }
    uint32_t rounding_bias = ((c.u >> 16) & 1u) + 0x7fffu;
    r.storage = uint16_t((c.u + rounding_bias) >> 16);
    return r;
}
```

### Reproduce Flush-to-Zero Behaviour

PTX `ex2.approx.**ftz**.f32` flushes subnormal results. `__builtin_amdgcn_exp2f`
does not. Add it back:

```cpp
// Mirrors PTX ex2.approx.ftz.f32: zero any result below FLT_MIN.
// v_exp_f32 is ~1 ULP, like ex2.approx, but the two are not bit-identical --
// that is the documented source of AMD/NVIDIA divergence in this port.
__device__ __forceinline__ float exp2_ftz(float x) {
    float e = __builtin_amdgcn_exp2f(x);
    return (__builtin_fabsf(e) < FLT_MIN) ? 0.0f : e;
}
```

### Spell Intrinsics as Builtins, Not Library Calls

`rsqrtf()` lowers to different instructions depending on `-ffast-math` and
optimization level. Naming the builtin removes the flag dependence — and lets the
reference call *the same* builtin (S136):

```cpp
// v_rsq_f32. Spelled as a builtin rather than rsqrtf() so the instruction
// selected does not depend on -ffast-math.
__device__ __forceinline__ float rsqrt_fast(float x) {
    return __builtin_amdgcn_rsqf(x);
}

// gfx11 has no tanh instruction; sigmoid via 1/(1+exp2(-x*log2e)).
__device__ __forceinline__ float sigmoid_fast(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * kLog2e));
}
```

This matters especially because kernel libraries commonly build with
`-ffast-math` for throughput. Builtins are unaffected by it; library calls are not.

---

## S136: Port the Reference Implementation Too

### The Problem

Kernel libraries test against a reference that **models the CUDA kernel** —
often down to inline PTX, precisely so that `torch.equal` is meaningful:

```cpp
// in the reference's inline CUDA extension
asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * 0.5f));
```

That reference does not compile under HIP. Worse, if you replace it with
`torch.sigmoid`, the reference and the kernel now use *different approximations*
and every comparison mixes approximation drift with real implementation error.
You lose the ability to tell them apart — which is the whole point of the test.

### Solution

Port the reference alongside the kernel, using **the same builtins the kernel
uses**, selected on the same backend flag:

```python
IS_ROCM = torch.version.hip is not None
```

```cpp
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
__device__ __forceinline__ float kda_sigmoid(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634f));
}
__device__ __forceinline__ float kda_exp2_ftz(float x) {
    float e = __builtin_amdgcn_exp2f(x);
    return (__builtin_fabsf(e) < FLT_MIN) ? 0.0f : e;
}
__device__ __forceinline__ float kda_rsqrt(float x) { return __builtin_amdgcn_rsqf(x); }
#else
__device__ __forceinline__ float kda_sigmoid(float x) {
    float th; asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * 0.5f));
    return th * 0.5f + 0.5f;
}
/* ... CUDA forms ... */
#endif
```

Mechanism: `torch.utils.cpp_extension.load_inline`, which works on both backends
and compiles at import time.

**The duplication with S135 is deliberate, not drift.** These are the same
builtins the kernel uses, written a second time on the reference side — the `kda_`
prefix marks the reference copy. Having them agree *is* the point of S136; if you
factor them into one shared header, keep both call sites compiling from it rather
than letting one drift to a library call.

### The Payoff

With the reference and the kernel calling identical builtins, `exp2`, the
sigmoid, and the L2 normalization agree **bit for bit**. The residual error is
then attributable to exactly the two documented divergences (the sigmoid formula
choice and GEMM accumulation order), rather than being an undifferentiated blur.
FlashKDA measures several shapes as bit-exact against this reference.

---

## S137: Two References, Not One

### The Problem

A reference that models the kernel shares the kernel's structure. If both
implement the same misunderstanding of the algorithm — wrong chunk boundary,
wrong inverse formulation, wrong decay application order — they agree, the test
passes, and the output is wrong.

> The second one is the one that would catch a genuine algorithmic error, since
> the kernel and `torch_ref` share enough structure that a shared mistake could
> pass the first.

### Solution — Add an Independent fp64 Oracle

A second reference that implements the **same algorithm with no low-precision
rounding anywhere**, and deliberately no dependency on the device extension:

```python
"""fp64 oracle for the forward chunked algorithm.

Deliberately free of any device-extension dependency (unlike torch_ref.py, which
compiles an inline HIP/CUDA module to model the kernel's transcendentals): this
runs anywhere torch runs, including CPU.

Same algorithm as the kernel, with no bf16/fp16 rounding anywhere. This is the
primary correctness gate on ROCm -- comparing the kernel against torch_ref alone
would only ever compare two approximations of the same shape, and would not
catch an error the two share.
"""
```

Properties worth copying:

- **fp64 throughout**, so it has no rounding behaviour to match.
- **No compiled extension**, so it runs on CPU and in CI with no GPU.
- **Applies to both backends** — an fp64 oracle is as useful on NVIDIA as on AMD,
  and running it on both is how you confirm the bar is about the algorithm rather
  than about the port.

### Then Check the Oracle Itself

An oracle that is wrong silently blesses a wrong kernel. Validate it against a
formulation that **shares no code** — the textbook sequential recurrence, against
the chunked/blocked form the kernel uses:

```
    S_t[v][k] = S_{t-1}[v][k] * exp2(g_t[k])
    u_t[v]    = beta_t * (v_t[v] - sum_k S_t[v][k] * k_t[k])
    S_t[v][k] = S_t[v][k] + u_t[v] * k_t[k]
    o_t[v]    = sum_k S_t[v][k] * (q_t[k] * scale)
```

Agreement between the two is what certifies the chunking, the matrix inverse, and
the tile boundaries. FlashKDA's self-check runs on CPU in fp64 and agrees to
< 1e-9.

### Resulting Test Structure

| Comparison | Bar | Catches |
|---|---|---|
| kernel vs low-precision reference | tight (5e-3), several shapes exact | divergence in rounding, intrinsics, ordering |
| kernel vs fp64 oracle | loose (2e-2), at the dtype floor | genuine algorithmic error |
| fp64 oracle vs sequential recurrence | < 1e-9, CPU | error in the oracle itself |

---

## S138: Set Tolerances From Measurement, Not Guesswork

A tolerance picked to make the suite green is not a test. Derive both numbers.

### Use a Relative RMS Metric

Not `max_abs` — one outlier element in a large tensor is not the signal you want,
and `allclose` on bf16-scale data is dominated by whichever element happens to be
largest.

```python
def err_ratio(actual, expected):
    """RMS relative error."""
    a = actual.detach().float()
    e = expected.detach().float()
    err = (a - e).flatten().square().mean().sqrt().item()
    base = e.flatten().square().mean().sqrt().item()
    return err / (base + 1e-8)
```

Prefer whatever metric the upstream ecosystem already gates on — FlashKDA uses
the same ratio `flash-linear-attention` uses, so its gate (0.005) is directly
comparable.

### Measure Across the Parameter Space, Then Set the Gate

FlashKDA's two figures, both measured on the AMD target:

| Comparison | Measured range | Gate | Reasoning |
|---|---|---|---|
| vs low-precision reference | 0 to 1.4e-3, several shapes bit-exact | 5e-3 | the sensitive detector — keep it tight |
| vs fp64 oracle | 4.7e-3 to 8.1e-3 | 2e-2 | at the dtype floor; tighter would gate on noise |

### Distinguish the Quantization Floor From Your Bug

This is the analysis that justifies the looser gate, and it is worth doing
explicitly rather than assuming:

> `DEFAULT_TOL_HP` (vs the fp64 oracle) measured 4.7e-3 to 8.1e-3, and,
> tellingly, is flat in both sequence length (T=16 and T=256 give the same
> 5.9e-3) and state magnitude. That is the bf16 quantization floor of the
> algorithm itself — bf16 eps is 3.9e-3 and the chunked form rounds to bf16 about
> six times per chunk — not implementation error, and the CUDA path would show
> the same. Gating below it would be gating on nothing.

**The diagnostic is the shape of the error, not its size.**

| Observation | Meaning |
|---|---|
| Error **flat** in sequence length and magnitude | dtype quantization floor — the algorithm's, not yours |
| Error **grows** with sequence length | accumulation bug, or a missing rescale in the recurrence |
| Error **grows** with state magnitude | overflow, or a lost normalization |
| Error concentrated in specific tiles | boundary/predication bug (S122, S123) |

Run the sweep — two sequence lengths and two state magnitudes is enough to tell
these apart — before accepting any tolerance.

### Make the Gates Overridable

```python
DEFAULT_TOL    = float(os.environ.get("FLASH_KDA_TOL",    "5e-3"))
DEFAULT_TOL_HP = float(os.environ.get("FLASH_KDA_TOL_HP", "2e-2"))
```

So a bisect or a hardware investigation can tighten or loosen without editing
tests — and so tightening the gate is a one-line experiment rather than a patch.

### Measure On Every Backend the Gate Will Run On

"From measurement" is not enough on its own: a gate derived from an AMD-only
sweep can be breached on NVIDIA by a correct kernel.

Measured on fp6_llm. A vs-vendor-fp16 gate was set at 2e-4 from a 96-case sweep
on the AMD target, where the worst observed was 8.5e-5 — four-fold margin, apparently
comfortable. The same gate on an embedded NVIDIA reference box was breached at 3.3e-4, because
**cuBLAS** selects a different algorithm at BS=8 and 16 on 8192-wide problems
and lands 2.92e-4 from truth — *further from truth than the kernel under test,
which never moved*.

The distinction that matters is **what the reference depends on**:

| Reference | Portable? | Why |
|---|---|---|
| fp64 oracle | **yes** | depends on nothing but the algorithm. In the originating case it landed at the same error for *both* implementations on *both* vendors, and stayed flat across a wide range of K, magnitude, split-K and dtype. |
| vendor BLAS (cuBLAS / hipBLASLt / rocBLAS) | **no** | bounds the distance between two approximations, and the vendor's algorithm selection is one of them. It varies by batch size, shape, library version and vendor. |

Two consequences:

1. **Prefer the portable reference as the primary gate.** On fp6_llm that meant
   tightening the fp64 gate — it is flat, so a modest margin over the observed
   error is defensible — and *loosening* the vendor-BLAS gate, re-labelled as a regression
   detector rather than an accuracy claim. That inverts which gate is "the tight
   one" — follow the data, not the habit.
2. **Make the suite exercise the regime where the vendor BLAS moves.** It is
   shape-dependent: below some width the vendor library does not switch
   algorithms and above it does. A suite whose largest case is small keeps a
   one-vendor gate looking tight forever.

See **S153** for building the baseline this measurement requires, and **S155**
for the full pattern.

---

## S153: Baseline the Original — a Port Is Not Validated Until You Measure What It Replaced

S134–S138 get the port to "passes its own tests on AMD". That is not the same as
"is a good port", and the gap between them is only visible from the other side.

**Build and run the unmodified CUDA source on NVIDIA hardware, with the same
harness, the same shapes and the same metrics.** On fp6_llm this was the highest
value-per-hour step in the entire port, and it produced four things nothing else
could:

| What it produced | Without the baseline |
|---|---|
| Proof the port gives up no accuracy: the port's error against the fp64 oracle matched the original's | the AMD figure is a number with no scale |
| A quantified, *located* performance gap — near parity at small batch, behind at large batch, with an identifiable crossover | "it seems fast enough" |
| Two defects in the test harness (S154, S155), neither reachable from one backend | they ship |
| A correction to the headline number | the claim overstates the port |

That last one is worth dwelling on. The port's speedup over its fp16 comparison
looked *better* than the original's. The baseline showed why: the AMD vendor
BLAS was slower than the NVIDIA one at the fp16 operation **both ports were
measured against**, so part of the apparent advantage was a slower denominator,
not a faster kernel. Only a cross-vendor measurement separates those.

> **A speedup is a ratio, and the denominator is a vendor library you did not
> write.** State what the baseline was, or the number means nothing.

### Choose a comparable part, not the paper's part

Prefer hardware in the same class over the hardware the paper used. fp6_llm's
paper reports A100 numbers; the baseline ran on a **an embedded NVIDIA baseline**, because
like the AMD target it is a unified-memory integrated part with LPDDR5 and no
discrete VRAM. Both sit in the bandwidth-bound regime the kernel actually cares
about, so the comparison is like-for-like. An A100 comparison would have
measured the memory system, not the port.

Report absolute times as context and the normalized metric as the result, and
say plainly which is which.

### Achieved bandwidth is the honest efficiency measure

For a bandwidth-bound kernel, time alone conflates the port with the platform.
Divide by the traffic:

| | bytes moved | time | achieved bandwidth | % of that part's measured ceiling |
|---|---:|---:|---:|---:|
| NVIDIA baseline | | | | |
| AMD target | | | | |

Same bytes, different fraction of each part's **own** ceiling. In the
originating case the target sat materially further from its ceiling than the
baseline did from its — which is what identified a missing prefetch as the
remaining optimization target, a conclusion no AMD-only measurement supports.
Note the denominators: each part against **its own measured ceiling**
(`cuda-hip-gap-analysis` G5), never against the other's.

### Expect the baseline build to need work

The original will not necessarily build on NVIDIA hardware you own. fp6_llm
hardcodes a single `-gencode=arch=compute_XX,code=sm_XX`; SASS built for one
compute capability does not load on
the NVIDIA baseline, and torch will not append an arch of its own because
`extra_compile_args` already contains one — so `TORCH_CUDA_ARCH_LIST` has no
effect either. Budget for one or two such edits, keep them minimal, and record
them, because a baseline you quietly modified is not a baseline.

---

## S154: Exactness Belongs to the Gate, Not the Backend

> **This pattern corrects the shape shown in S134.** That code is right under a
> precondition S134 did not state; this is the general form.

### Detection

A test helper that selects its comparison bar from the backend:

```python
if not IS_ROCM:
    assert torch.equal(actual, expected)      # <- what is `expected`?
```

Ask what `expected` is. If it is not a model *of this kernel*, the exact branch
is asserting something that was never true.

### The Rule

Exactness is a property of **what is being compared**, not of **where it runs**.

| Gate | Reference | Bar |
|---|---|---|
| known-answer (all inputs 1.0 ⇒ `out == K`) | arithmetic truth | **exact on both backends** |
| device vs CPU dequant | the same bit manipulation, host-side | **bitwise on both backends** |
| kernel vs vendor BLAS | an independent implementation | tolerance **on both backends** |
| kernel vs fp64 oracle | an independent implementation | tolerance **on both backends** |
| kernel vs a reference that models the kernel | a model of this kernel | exact where reachable (S134) |

```python
def assert_match(actual, expected, msg="", tol=None, exact=False):
    """`exact` is a property of the COMPARISON, not of the backend."""
    assert actual.shape == expected.shape, f"{msg}: shape mismatch ..."
    assert torch.isfinite(actual.float()).all(), f"{msg}: output contains NaN/Inf"
    if exact:
        assert torch.equal(actual, expected), f"{msg}: not bit-exact: {_detail(...)}"
        return
    tol = DEFAULT_TOL if tol is None else tol
    assert err_ratio(actual, expected) <= tol, f"{msg}: {_detail(...)} (tol={tol:.1e})"
```

### Why This Is Worth the Edit

The backend-keyed form fails *silently in the direction of looking fine*: it
passes on the backend you develop on and fails only when someone runs it on the
other one. On fp6_llm that was 49 failures on first contact with NVIDIA, every
one a false alarm — expensive, and corrosive to trust in the real gates sitting
next to them.

Keep S134's instinct — insist on exactness wherever it is reachable. Most ports
have more reachable-exact surface than they use: fp6_llm gates its FPx bit
unpacking *bitwise* on both backends precisely because integer bit manipulation
has no excuse to drift, and that gate is what caught an upstream UB bug (S148).

---

## S155: Calibrate Gates on Every Backend, and Prefer Portable References

The companion to S154: once the bar is per-gate, the *number* still has to come
from somewhere, and a single-vendor sweep is not enough.

Full detail and the measured example are in S138's "Measure On Every Backend the
Gate Will Run On". The short form:

- A gate against a **vendor BLAS** bounds the distance between two
  approximations; the vendor's algorithm selection varies by shape, batch size,
  library version and vendor. It is a regression detector, not an accuracy claim.
- A gate against an **fp64 oracle** depends on nothing but the algorithm, is
  flat across platforms, and is the one to make primary.
- Make the suite reach the shapes where the vendor library actually switches
  algorithm — it is shape-dependent, and too-small cases hide it.

---

## S189: Reconstruct a Missing Rounding Mode at the Same Width, Not in fp64

CUDA has four rounding-mode reciprocals as hardware instructions —
`__frcp_rn`, `__frcp_rz`, `__frcp_rd`, `__frcp_ru`. **HIP ships only
`__frcp_rn`.** A port needing one of the other three has to build it, and the
obvious construction is wrong on a consumer wave32 part.

### The Failure This Prevents

A port needed `_rz` and reconstructed it in double precision:

```cpp
__device__ __forceinline__ float __frcp_rz(float x) {
    const double q = 1.0 / (double)x;                 // fp64 divide
    float f = (float)q;
    if ((double)fabsf(f) > fabs(q)) f = nextafterf(f, 0.0f);
    return f;
}
```

That is **15 fp64 operations on the AMD target**, including a software
`v_div_scale_f64` sequence, standing in for one NVIDIA instruction.

This was not careless work. The author noticed the cost, wrote it down, and
reasoned about it:

> *"This is slower than a single hardware instruction. These are five call
> sites in a texture-addressing path, **not an inner loop**, and correctness was
> the right trade."*

Every clause is defensible except the last one before the comma. Correctness
*was* the right trade — the result is sign-manipulated at the bit level to
derive face-local coordinates, so a reciprocal rounded the wrong way can push a
coordinate past a cube face boundary. The author was right to refuse
`__frcp_rn`, which `hipcc` helpfully suggests and which silently changes
results.

**The error is in "not an inner loop".** A texture-addressing path is
per-texel. That clause is an unmeasured claim sitting in a comment, and it was
load-bearing.

### Why Nothing Catches It

| check | why it passes |
|---|---|
| correctness | bit-identical results. The shim is right |
| compile | clean; no diagnostic about fp64 on a consumer part |
| hipify review | hipify did not write this, a human did, correctly |
| code review | the comment *explains and justifies* the cost. It reads as considered |
| **instruction count** | **72 → 69. Three instructions.** An instruction-count check sees nothing |

The metric that moves is not instruction count, it is **fp64 op count: 15 → 0**.
See S183's rule on counting the operation the target is *scarce* in.

### Detection

Any `double`, `(double)` or `1.0 /` appearing inside a shim for a `float`
intrinsic. On a consumer wave32 part that is a red flag by itself:

```bash
grep -nE '\(double\)|double [a-z]+ =|1\.0 /' \
  $(git ls-files '*hip*compat*' '*shim*' '*.hip')
```

### The Construction, Generally

For any directed rounding mode the ingredients are three:

1. the correctly-rounded-to-nearest result `r` — which HIP *does* provide, or
   which IEEE `/` gives;
2. `fmaf(r, x, -1.0f)` — the residual `r·x − 1` computed with a **single**
   rounding, so its **sign is exact** even though its value is approximate;
3. `nextafterf(r, dir)` to step one ulp, which handles sign, zero and infinity
   correctly.

The sign of the residual says which side of the true quotient `r` fell on, and
that is all a directed rounding mode needs:

| mode | step one ulp when |
|---|---|
| `_rz` toward zero | `e > 0` — magnitude overshot |
| `_rd` toward −∞ | `e > 0 && x > 0`, or `e < 0 && x < 0` |
| `_ru` toward +∞ | the complement of `_rd` |

```cpp
__device__ __forceinline__ float __frcp_rz(float x) {
    float r = __frcp_rn(x);                   // correctly rounded to nearest
    float e = fmaf(r, x, -1.0f);              // single rounding -> SIGN is exact
    return (e > 0.0f) ? nextafterf(r, 0.0f) : r;
}
```

**Why the fma is the whole trick.** `r*x - 1.0f` written as two operations
rounds twice, and the second rounding can flip the sign of a residual that is
near zero — exactly the cases that decide the ulp. `fmaf` rounds once. This
generalises past reciprocals to any `float`-precision operation whose exact
residual is representable as an fma.

### What It Measured

Three binaries differing only in that one function body, one session, one
machine:

| case | fp64 shim | fp32 reconstruction | `__frcp_rn` *(timing only)* | gain |
|---|---:|---:|---:|---:|
| *(a cubemap case that reaches the shim)* | | | | |
| *(another)* | | | | |
| *(a case that cannot reach the shim — **control**)* | | | | **must not move** |
| *(another control)* | | | | **must not move** |

**Include the controls.** They cannot reach the shim, so they must not move; if
they do, the comparison is void (`cuda-hip-gap-analysis` G13).

In the originating case the correctly-rounded fp32 version landed within noise
of the *wrong-rounding* one, so **the correction step is free and the entire
cost was the fp64 divide**, not the rounding discipline. Every forward cubemap
row improved, and most crossed the pass bar.

### Verify It Exhaustively — This Is Not Optional

A unary `float` function has 2³² inputs. Enumerate them; do not sample. The
recipe and the reason are `cuda-hip-unit-testing` **UT9**. For this change the
result was 0 mismatches over 4,278,190,082 non-NaN patterns, which is a
guarantee rather than evidence.

### The Cost Belongs to the Callers, Not to the Shim

The five call sites are not equal:

| location | call sites | gain from removing the fp64 divide |
|---|---:|---:|
| `indexCubeMap` — forward | **1** | **the entire effect** |
| `indexCubeMapGrad`, `…Grad2`, `…Grad4`, `…GradST` — gradient | **4** | **nothing** |

**Four of the five call sites cost nothing.** The gradient kernels run an order
of magnitude longer than the forward ones, so the same reciprocal is a
negligible share of their time. Prioritising by where the call sites are would
have aimed the fix at the four that do not matter.

> A shim's cost is a property of the kernels that call it, not of the shim.

Recorded as a second instance of *real in one kernel, zero in the next* in
`cuda-hip-gap-analysis` `reference/refuted-hypotheses.md`.

### What NOT to Conclude

| wrong conclusion | why |
|---|---|
| *"Use `__frcp_rn` instead of `__frcp_rz`."* | A different rounding mode; it changes results. `hipcc` suggests it and the original author was right to refuse. The fix keeps the mode and changes only how it is reached |
| *"fp64 on the AMD target is slow, so avoid `double` everywhere."* | The measured claim is narrow: a handful of fp64 ops **in a per-texel hot path** cost real time on specific rows. No fp64 throughput ratio was measured, and an fp64 op outside a hot path costs nothing — as four of these five call sites show |
| *"This fixes the library's cubemap gap."* | It fixes **most** rows, not all. The rest still fail; the face-selection half of the composite was never priced separately |

*Scope: one library, one wave32 AMD target. Clocks
unpinned; every ratio is a within-session A/B on one machine, with the
as-shipped arm reproducing the published pinned figures to within 5.9%, median
0.6%. fp64 throughput on the AMD target was not measured. Only the reciprocal half of
the composite was ablated. **The `_rd`/`_ru` rows in the table above are derived,
not measured** — only `_rz` was built, verified and timed; anyone adding the
others must re-run UT9 for each.*

*Seen in: nvdiffrast.*

---

## Cross-References

| Topic | See |
|---|---|
| A self-check that cannot fail | S96 |
| PTX intrinsic → AMDGCN builtin mapping | S10 |
| Accumulate precision changing results | S131 |
| The NaN-output bug this framework caught | S123 |
| `load_inline` and dual-backend test harness setup | S139, S142, S143 |
| Latent UB a bitwise gate exposed | S148 |
| Benchmarking on a shared GPU without inverting your conclusion | S156 |
| Count the *scarce* op, not instructions, when pricing a shim statically | S183 |
| Exhaustive domain verification for a rounding-mode shim | `cuda-hip-unit-testing` UT9 |
