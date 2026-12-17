<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# rocWMMA Fragment Layouts (S128–S133, S152)

Deep detail behind **S25 (WMMA → rocWMMA)**. S25 gives the API mapping; this file
covers the layout rules that determine whether the ported kernel is correct and
what the port actually costs.

**Validated on two independent ports:**

- **FlashKDA** a TMA-class NVIDIA GPU → the AMD target, the ROCm release under test, rocWMMA `16x16x16` bf16→fp32 and
  fp16→fp16. 608 correctness tests passing.
- **fp6_llm** a pre-TMA NVIDIA GPU → the AMD target, rocWMMA `16x16x16` fp16→fp32. 87 tests; the S132
  layout probe run at the kernel's real padded leading dimensions (24 and 72).

The second port **confirmed S130's prediction** rather than merely adding a data
point: it independently hit the accumulator→operand LDS round-trip as *the*
structural cost, and priced it — **+3–5% at BS ≤ 8, +17–30% at BS=64**. It also
produced S152, which S128–S132 did not cover.

**Target scope:** **wave32**. wave64 MFMA fragment shapes
(`32x32x8`, `16x16x16` wave64) are **not** covered here — different geometry,
different lane mapping, not measured.

---

## S128: Prefer rocWMMA Over Raw WMMA Builtins

### Detection Patterns

```cpp
#include <mma.h>
using namespace nvcuda;
wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
// or CuTe atoms:
using MmaAtom = SM80_16x8x16_F32BF16BF16F32_TN;
```

### Solution

Use rocWMMA. Do **not** reach for `__builtin_amdgcn_wmma_*` directly.

```cpp
#include <rocwmma/rocwmma.hpp>

using rocbf16 = rocwmma::bfloat16_t;   // == hip_bfloat16
using FragARow = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, rocbf16, rocwmma::row_major>;
using FragC    = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float>;

rocwmma::load_matrix_sync(a_frag, ptr, uint32_t(ld));
rocwmma::fill_fragment(acc, 0.0f);
rocwmma::mma_sync(acc, a_frag, b_frag, acc);
rocwmma::store_matrix_sync(ptr, acc, uint32_t(ld), rocwmma::mem_row_major);
```

### Why Not the Builtins

The gfx11 WMMA register layouts are **not** the PTX `mma.sync` layouts:

- operands are duplicated across lane halves,
- accumulator rows are interleaved between halves.

Neither is part of any stable contract, and both differ from what a reader
familiar with `mma.sync` will assume. rocWMMA owns those details and is validated
by AMD for gfx11, which keeps fragment layout from becoming a correctness
variable in your kernel.

The practical consequence: **never inspect or reinterpret fragment internals.**
On the CUDA side it is idiomatic to bit-cast an accumulator's registers into an
operand layout. That idiom has no safe gfx11 equivalent — see S130.

### Type Compatibility

```cpp
static_assert(sizeof(rocwmma::bfloat16_t) == sizeof(my_bf16_t), "bf16 storage mismatch");
static_assert(sizeof(rocwmma::float16_t)  == sizeof(_Float16),  "fp16 storage mismatch");
```

`rocwmma::bfloat16_t` is layout-compatible with a raw `uint16_t`-storage bf16, so
a thin `reinterpret_cast` at the load boundary is enough — you do not need to
convert your storage type:

```cpp
__device__ __forceinline__ rocbf16 const* rb(bf16_t const* p) {
    return reinterpret_cast<rocbf16 const*>(p);
}
```

`rocwmma::float16_t` is `_Float16`. Note that rocWMMA's `hfloat16_t` (`__half`)
needs the conversion operators that torch's extension build suppresses by
default — see S140 for the required `-U__HIP_NO_HALF_*` flags.

---

## S129: Free Transposes via `col_major` Operand Reads

**This is the single highest-leverage idea in a WMMA port.**

rocWMMA can read a **row-major tile in memory** as a **`col_major` operand**. The
transpose becomes addressing, not data movement — no LDS round-trip, no shuffle,
no cost.

### The Addressing Rules

`ld` is the leading dimension, in elements, of the row-major backing array:

| Fragment | Tile at | Pointer |
|---|---|---|
| `matrix_a`, `row_major` | (row0, k0) | `&base[row0 * ld + k0]` |
| `matrix_a`, `col_major` | (row0, k0) | `&base[k0 * ld + row0]` — base is `[k][row]` |
| `matrix_b`, `row_major` | (k0, col0) | `&base[k0 * ld + col0]` |
| `matrix_b`, `col_major` | (k0, col0) | `&base[col0 * ld + k0]` — base is `[col][k]` |

### Worked Example

FlashKDA's five products. Three of the transposes the CUDA path performed with
data movement became free:

| Product | A | B | Notes |
|---|---|---|---|
| `L = k_decayed @ k_inv^T` | `k_decayed` row_major | `k_inv` **col_major** | transpose free |
| `u = k_decayed @ S^T` | `k_decayed` row_major | `S` **col_major** | transpose free |
| `U = INV @ vs` | `INV` row_major | `vs` row_major | |
| `out += Mqk @ U` | `Mqk` row_major | `U` row_major | |
| `delta_s^T = U^T @ k_restored` | `U` **col_major** | `k_restored` row_major | transpose free |

### Choose Storage Order to Serve the Fragment

The layout freedom propagates back into how you store persistent data. FlashKDA
stores the recurrent state as `[v][k]`:

```cpp
    // Recurrent state, laid out [v][k] to match the global [N,H,V,K] tensor.
    // Used as a col_major B operand, which yields S^T without a transpose.
    bf16_t S[D * kLdD];
```

One choice satisfies three constraints at once: it matches the global tensor
layout (so load and store are straight copies, no transpose at the boundary), and
it reads as `col_major` to give `S^T` free in the GEMM.

**Do this deliberately.** Before writing any tile loop, tabulate every product,
decide the fragment layout for each operand, and only then fix the LDS storage
order. Reversing that order means discovering the transposes late, when they are
expensive to undo.

---

## S130: Accumulator → Operand Relayout Goes Through LDS

This is the **main structural cost** of a gfx11 WMMA port, and the one with no
workaround. Budget for it in the LDS plan (S124).

### Detection Patterns

```cpp
SM75_U32x1_MOVM_T                        // CuTe transpose-in-registers atom
SM75_U32x4_LDSM_N / SM90_U32x4_STSM_N    // ldmatrix / stmatrix atoms
__ldmatrix_sync / movmatrix               // inline PTX forms
// or: any bit-cast of accumulator registers into an A/B fragment
auto b_frag = recast<MmaB>(acc_frag);
```

### The Constraint

gfx11 has **no `ldmatrix`, no `stmatrix`, no `movmatrix`.** A TMA-class NVIDIA kernel that
feeds one GEMM's output directly into the next GEMM's operand registers has no
gfx11 counterpart.

### Solution

Round-trip through LDS: store the accumulator row-major, `__syncthreads()`, load
it back as an A or B fragment.

```cpp
static constexpr int kFragN = 16;   // the N of the 16x16x16 fragment

    // acc (FragC, fp32) -> LDS -> operand fragment
    rocwmma::store_matrix_sync(&s.acc32[v0 + bi * kFragN], acc, LdD,
                               rocwmma::mem_row_major);
    __syncthreads();
    // ... convert/round to bf16 into s.U if the operand dtype differs ...
    rocwmma::load_matrix_sync(fb, &s.U[v0 + bi * kFragN], LdD);
```

### What This Costs You

1. **LDS space** for a staging buffer, against a 64 KB cap (S124).
2. **Barriers.** Every round-trip needs a fence on each side. Where several tiles
   funnel through one scratch slot, the barriers serialize them.
3. **Bandwidth.** The data moves twice that it did not move on TMA-class NVIDIA.

### Mitigations

- **Reuse one accumulator buffer across phases.** FlashKDA's `acc32` serves
  `k_decayed@S`, then `U`, then `out`, then the state update in per-wave 16-wide
  slices.
- **Give each wave its own slot** where the data is wave-local, so the fence can
  be `wave_fence_lds()` (S123) rather than `__syncthreads()`.
- **Double-buffer the slot.** If the accumulator staging area has spare width,
  alternating two slots halves the fences. (Identified as an open item in
  FlashKDA, not yet implemented — listed here as a direction, not a measured win.)
- **Arrange the algorithm so fewer relayouts are needed.** Choosing operand
  layouts well (S129) removes transposes; it does not remove acc→operand hops,
  but it can change which intermediate needs to become an operand at all.

---

## S131: Preserve Accumulate Precision

### Detection Patterns

```cpp
cublasGemmEx(..., CUBLAS_COMPUTE_16F, ...);        // fp16 accumulate, deliberate
wmma::fragment<wmma::accumulator, 16, 16, 16, half> c_frag;
```

### The Trap

fp32 accumulation is the safe default and the obvious "improvement" when porting.
It is also a silent behaviour change. If the CUDA path accumulated in fp16 —
and the reference implementation models that — widening to fp32 changes the
output, and your tolerance comparison against the reference will fail for a
reason that looks like a porting bug but is not.

### Solution

Mirror the source's accumulate type exactly. rocWMMA supports both:

```cpp
// bf16 in, fp32 accumulate -- the workhorse
using FragC   = rocwmma::fragment<accumulator, 16, 16, 16, float>;

// fp16 in, fp16 accumulate -- only where the reference does this on purpose
using FragA16Row = rocwmma::fragment<matrix_a, 16, 16, 16, rocfp16, row_major>;
using FragC16    = rocwmma::fragment<accumulator, 16, 16, 16, rocfp16>;

rocwmma::fill_fragment(acc16, static_cast<rocfp16>(0.0f));
```

FlashKDA keeps one fp16-accumulated GEMM — the Neumann-series inverse — because
the reference runs it through `cublasGemmEx` with `CUBLAS_COMPUTE_16F`. Widening
it would change the result, so the precision is preserved even though fp32 was
available and would have been more accurate.

**If you decide to widen, do it as a deliberate, documented change and update the
reference to match** — not as an unexamined default.

---

## S132: Pin Fragment Configurations With a Standalone Test

### The Problem

A misread fragment layout does not crash. It produces plausible-looking numbers
that are wrong, discovered later as a whole-kernel output diff with dozens of
candidate causes.

### Solution

Before wiring fragments into the kernel, validate each `(matrix, layout,
leading-dimension)` combination you intend to use with a small standalone matmul
checked against `torch.matmul`.

```bash
python3 scripts/wmma_layout_probe.py             # all cases, default ld 24
python3 scripts/wmma_layout_probe.py --ld 136    # your kernel's padded ld (128 + kPad16)
```

The script defaults to `--ld 24` — the smallest padded ld, enough to expose an
indexing error. Pass your kernel's actual value; every example elsewhere in this
skill uses FlashKDA's `136` for that reason.

Or vendor it as a test in your own repo, gated on the backend:

```python
pytestmark = pytest.mark.skipif(torch.version.hip is None, reason="ROCm-only test")
```

### Cover Exactly What the Kernel Uses

One case per distinct configuration in the kernel — FlashKDA's four:

| Case | Used by |
|---|---|
| A `row_major` × B `col_major` | `k_decayed @ k_inv^T`, `k_decayed @ S^T` (S129's free transpose) |
| A `row_major` × B `row_major` | `INV @ vs`, `Mqk @ U` |
| A `col_major` × B `row_major` | `U^T @ k_restored` (the state update) |
| fp16 accumulate | the Neumann series (S131) |

**Use the padded leading dimension**, not a dense one. `ld == 16` is a degenerate
case that hides indexing errors which a padded `ld` exposes — and padded is what
the real kernel uses (S125).

This cost four tests and caught layout misunderstandings at a point where they
were cheap to diagnose.

---

## S133: wave32 Wave32 — When S67 and S84 Do **Not** Apply

> **This pattern corrects the scope of S67 and S84.** Those patterns are written
> for wave64 data-center targets, where `warpSize == 64`. On wave32 they are wrong.

### Detection

Target is gfx10xx, gfx11xx, or gfx12xx. On these parts `warpSize == 32`, the same
as NVIDIA.

```bash
rocminfo | grep -m1 -oE "gfx[0-9a-f]+"   # gfx1100/1101/1102/1150/1151/1152 -> wave32
```

### What Goes Wrong If You Apply S67/S84 Anyway

| S67/S84 says | On wave32 |
|---|---|
| replace hardcoded `32` with `warpSize` | no-op at best; **hides** a real assumption and defeats compile-time checking |
| widen `0xffffffff` masks to `0xffffffffffffffffULL` | wrong width for a 32-lane wave |
| rewrite warp-shuffle reductions as block reductions for wave64 | unnecessary; adds barriers and LDS traffic for nothing |

The hardcoded `32` in a kernel deliberately written for gfx11 is **information**,
not a bug. Erasing it into `warpSize` makes the kernel silently miscompile if it
is ever built for wave64, instead of failing loudly.

### Solution — Fail the Build, Don't Substitute

Gate on something **the compiler sets**, and make the wave64 case an `#error`:

```cpp
// gfx10/11/12 (wave32) run wave32; the reduction trees and per-wave tiling assume it.
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
#  define FLASH_KDA_WAVE32 1
#endif

#if defined(__HIP_DEVICE_COMPILE__) && !defined(FLASH_KDA_WAVE32)
#  error "wave32 assumed: this kernel targets gfx10/11/12 (wave32). A wave64 (wave64) \
build must revisit the per-wave tile decomposition, reduction tree depth and \
fragment geometry."
#endif

static constexpr int kWaveSize = 32;
```

and, inside each kernel that depends on it:

```cpp
    static_assert(D % (kK2Waves * kWaveSize) == 0,
                  "each wave owns kWaveSize output columns");
```

Verified on a current ROCm: compiles clean for every wave32 target tried, and
fails with that message on wave64 data-center targets.

> **This catches an architecture change, not a width change.** gfx10/11/12 can
> also be built wave64 via `-mwavefrontsize64`, and that build still defines
> `__GFX11__` — no preprocessor macro distinguishes it, so the guard above lets
> it through while every wave32 tiling assumption silently breaks. If your build
> can pass that flag, define a macro alongside it and add it to the guard, and
> verify the width at runtime from device-side `warpSize`. Full detail and the
> reason `hipDeviceProp_t.warpSize` cannot be used for this: **S147**.

> **`static_assert(kWaveSize == 32)` is not a check.** `kWaveSize` is your own
> constant, so that assertion is tautological — it passes on every target, and the
> wave64 build it is supposed to stop compiles clean and returns wrong numbers.
> The guard has to name something the compiler sets.

**Which macro.** clang defines the family macros `__GFX9__`, `__GFX10__`,
family macros such as `__GFX11__` alongside per-target `__<target>__` macros
The family macros are the right granularity here: one per wave-size regime, and
they pick up new parts in the family without an edit.

There is **no** `__AMDGCN_WAVEFRONT_SIZE` (or `__AMDGCN_WAVEFRONT_SIZE__`) macro in
the ROCm release under test — it is gone, not merely deprecated. Reaching for it in a
`static_assert` is a compile error; reaching for it in an `#if` is worse, because
an undefined identifier evaluates to `0` there and the branch silently never
fires. Test any wave-size guard by actually building it for a wave64 arch.

Pass the width **explicitly** to shuffles rather than relying on a default:

```cpp
        q_sq += __shfl_xor(q_sq, delta, kWaveSize);
```

### Porting the Same Kernel to wave64 Later

The assertions above are what make that safe: a wave64 build fails at compile
time, at the exact tiling assumptions that need revisiting, rather than producing
wrong numbers. Expect to revisit the per-wave tile decomposition, the reduction
tree depth, the fragment geometry (MFMA `32x32x8` rather than WMMA `16x16x16`),
and the LDS budget (wave64 allows more than 64 KB).

**None of that wave64 work is covered by this skill** — no MFMA port has been
measured here.

---

## S152: The Fragment *Shape* Can Delete a Tile Configuration

S128–S132 are about fragment **layout** — which lane holds which element. This
one is about **shape**, and it can remove a configuration from the kernel
entirely rather than just making it awkward.

### Detection

A CUDA kernel with a tiling configuration whose N is smaller than the WMMA tile:

```cpp
// fp6_llm: five tile configs, selected by batch size
case 8:   Kernel_Ex<TilingConfig<4, 1, 1>, ...>   // TILE_N == 8
case 16:  Kernel_Ex<TilingConfig<4, 1, 2>, ...>   // TILE_N == 16
```

`mma.sync.m16n8k16` has N = 8. gfx11's WMMA tile is **16 wide**. A `TILE_N == 8`
configuration has no expression on gfx11 — not a slow one, none.

### Solution and What It Costs

Round N up to the fragment width and discard the unused half:

```cpp
// Upstream's fifth config has no gfx11 equivalent: the WMMA tile is 16 wide,
// so N comes in multiples of 16. N <= 8 routes to the TILE_N == 16 config and
// computes a 16-wide tile, discarding half.
if (N_Global > 0 && N_Global <= 8)   N_PowerOf2 = 16;   // was 8
```

Say so in the launcher, because the arithmetic is genuinely redundant and a
reader will otherwise assume a typo.

**The cost is usually far less than it looks**, and it is worth measuring rather
than assuming. fp6_llm's `TILE_N == 8` config serves batch ≤ 8 — precisely the
regime the paper targets — yet measured BS=1 and BS=8 land **within 8% of each
other across every shape tested**. In a weight-bandwidth-bound regime nothing is
waiting on the multiplier, so the discarded half of the tile is nearly free.

Flag it as a genuine behavioural difference from the CUDA kernel regardless: it
changes the grid, the occupancy and the FLOP count, even where it does not
change the time.

### Where to Look For It

Any kernel whose tiling is selected at run time by a problem dimension —
batch-size dispatch in inference kernels is the common case. Enumerate the CUDA
tile configs *before* porting and check each N against the fragment width; this
is cheap to find early and expensive to discover after the launcher is written.

---

## Cross-References

| Topic | See |
|---|---|
| The API mapping this file expands | S25 |
| PTX `mma.sync` → rocWMMA in the intrinsic table | S10 |
| Wave-size fixes for **wave64** (where they do apply) | S67, S84, S88 |
| LDS budget the relayouts of S130 consume | S124 |
| LDS padding the fragment loads require | S125 |
| Why fragment precision changes break the test bar | S134, S138 |
| `-U__HIP_NO_HALF_*` flags rocWMMA needs under torch | S140 |
| Measuring what a dropped tile config actually costs | S153 |
