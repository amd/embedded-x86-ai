<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# S161: HIP-CPU as a Second Execution Backend — What It Catches, and What It Cannot Run

[HIP-CPU](https://github.com/ROCm/HIP-CPU) is a header-only HIP runtime over the parallel
STL. Pointed at a ported kernel it compiles the **same source** with `g++` and runs it on
the host — no GPU, no ROCm install, no driver.

Its value is **not** performance. It is a second, independent execution of the code you
already measured on GPU, under an allocator with real bounds.

## What it is worth

**It finds memory errors the GPU absorbs.** `ohm`'s `propagateObstacles` caches a
one-voxel halo — `localMemExpanse = localGroupExpanse + (2,2,2)` — so it writes
`(block+2)³` elements. The harness sized the dynamic shared allocation at
`blockDim.x*y*z` — a significant under-allocation. On the GPU the overrun landed
in unused LDS,
every value was still correct, and the check passed. Under HIP-CPU the same launch
segfaulted on the first out-of-range write.

**It runs where the GPU cannot.** A CI box with no AMD hardware can still execute the
kernels and check their output.

**It is a cheap second opinion on numerics**, since it executes the shipped kernel source
rather than a host transcription that can drift from it.

## What it cannot run — check before trusting a CPU result

**Shared memory and barriers.** This is the hard limit. HIP-CPU defines

```cpp
#define __shared__ thread_local
```

which models block-shared memory only while a block's threads stay on one OS thread. For
kernels that actually synchronise, that assumption does not hold, and the failure is
**non-deterministic**, not a clean error. `nerfacc`'s two segmented-scan kernels
(`__shared__` ×2, `__syncthreads()` ×8) gave, from the same binary and the same seed:

```
five CPU runs  -> 247475 / 233319 / 228700 / 228938 / 235076 elements left unwritten
three GPU runs -> 0 / 0 / 0
```

Screen for it before reporting anything from a CPU run:

```bash
grep -c '__shared__\|__syncthreads' <kernel sources>
```

Non-zero means the CPU result is not trustworthy for those kernels. Record them as an
explicit **skip with the reason**, not as a failure to be explained away later. The
corollary is worth stating: *HIP-CPU cannot validate barrier-based kernels at all.*

**Dynamic shared memory is spelled differently.** There is no `extern __shared__`; use
HIP-CPU's `HIP_DYNAMIC_SHARED(type, name)`. For a shim project (S160), redirect the shim
macro rather than editing kernels:

```cpp
#undef LOCAL_MEM_ENABLE
#define LOCAL_MEM_ENABLE()       \
  size_t shared_mem_offset_ = 0; \
  HIP_DYNAMIC_SHARED(char, shared_mem_)
```

**Vector components are typed proxies, not lvalues.** `v.x` is
`hip::detail::Scalar_accessor<float, std::array<float,3>, 0>` — the component index is
part of the type. Any function template taking two parameters of one type fails to deduce:

```
error: no matching function for call to
  'pointToRegionCoord(const hip::detail::Scalar_accessor<float, std::array<float,3>, 0>&, float)'
```

Add a forwarding overload with the proxy and the scalar as **separate** template
parameters, SFINAE'd to a non-arithmetic first argument so ordinary scalar calls still
pick the original.

**GCC: `__device__` expands to `__attribute__((simd))`.** On a device function returning a
vector type this is not a warning but an **ICE**:

```
warning: unsupported return type 'int3' for simd
during IPA pass: simdclone
internal compiler error: Floating point exception      # g++ 13.3.0
```

The attribute is only an auto-vectorisation hint, so drop it for the CPU build:

```cpp
#if defined(__GNUC__) && !defined(__clang__)
#undef __device__
#define __device__
#endif
```

**Missing device intrinsics and overloads.** Supply as needed, in a shim included *before*
the kernel sources:

| Missing | Note |
|---|---|
| `rsqrt`, `rsqrtf` | no `<cmath>` equivalent |
| `min`/`max` for `float`, `double` | otherwise ambiguous against the integer overloads |
| `min`/`max` mixed `double`/`float` | e.g. `min(max(-PI/2., x), PI/2.)` with `x` a float |
| `min`/`max` for `long` | `int64_t` is `long`, distinct from `long long` on LP64 |

**Build requirements.** TBB (`-ltbb`) — HIP-CPU dispatches blocks through the parallel
STL — and HIP-CPU's include directory **first** on the search path so its
`<hip/hip_runtime.h>` wins over any system ROCm.

## Keep the backends distinguishable

Suffix CPU binaries (`foo_cpu`) and have the harness report its backend, so a CPU timing
can never be mistaken for a GPU one. Treat a CPU number as a correctness result and a
sanity check, not as a performance claim.

## Cross-references

| Need | See |
|---|---|
| Shim-macro projects whose LDS spelling must be redirected | S160 |
| Building a CPU harness for a torch-coupled port | S162 |
| Proving the harness would notice an empty kernel | `cuda-hip-unit-testing` UT5 |
