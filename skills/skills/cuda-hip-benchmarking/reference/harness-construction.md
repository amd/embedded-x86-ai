<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Harness construction

How to build a benchmark that times the kernels a port ships, on three backends,
without linking the library it came from.

---

## The shape

```
bench/
  cases.tsv              one row per case: case / binary / args / TU / kernel
  build.sh               backend selection, flags, dependency fetch
  run.sh                 reads cases.tsv, runs each case, writes results/
  summarize.py           reads cases.tsv + results/, writes summary.md
  <area>_bench.cpp       one harness per group of translation units
  compat_cpu/            intrinsics THIS port needs on the CPU backend (B12)
  results/<machine>/     per-run artifacts + RESULTS.md
```

One harness per group of related TUs, not one per kernel: the TUs are included
whole, so grouping amortises the compile.

---

## Including the port's translation units

The harness includes the port's `.hip` files directly (B2). This is the whole
point — it is what makes the numbers describe the shipped code:

```c++
#if defined(BENCH_CUDA)
#include "open3d/ml/contrib/BallQuery.cu"       // upstream snapshot layout
#include "open3d/ml/contrib/IoU.cu"
#else
#include "BallQuery.hip"                         // the port's flat layout
#include "IoU.hip"
#endif
```

The paths differ because ports commonly flatten what upstream keeps in subtrees.
Say so in a comment; the asymmetry reads as a mistake otherwise.

### What this forces you to deal with

| Consequence | Handling |
|---|---|
| Host wrappers reference the library's core | `--gc-sections` (B3) |
| The library's own check macros are undefined | define them in the harness |
| Launch syntax is unparseable by g++ | CPU backend is partial (B8) |
| The TU needs the library's build options | pass them; e.g. `-DBUILD_CUDA_MODULE` (B11) |

On the check macros: `__OPEN3D_CUDA_CHECK` and friends have real definitions in
`core/CUDAUtils.cpp`, which drags in logging, `Device` and `MemoryManager` to
reach two six-line functions. Defining them in the harness is correct, not a
shortcut — the benchmark is not testing the library's error reporting.

---

## `--gc-sections`, and why it is required rather than tidy

Including a TU to reach its kernels also pulls in the host launch wrappers that
live beside them, which construct the library's own types. Nothing in the
harness calls them. Put each function in its own section and let the linker drop
the unreferenced ones:

```
-ffunction-sections -fdata-sections -Wl,--gc-sections      # clang / hipcc
-Xcompiler -ffunction-sections -Xlinker --gc-sections      # nvcc (B11)
```

Without it the build dies on a dozen undefined symbols from code that never runs.
It does **not** rescue the CPU backend, where the parse precedes the link.

---

## Three backends from one harness

| Backend | Sources | Selected by |
|---|---|---|
| HIP | `hip_src/` | default |
| CUDA | `original-snapshot/` | `BENCH_CUDA=1` |
| CPU | `hip_src/` via HIP-CPU | `BENCH_CPU=1` |

Building the NVIDIA target from the *upstream snapshot* rather than the port
means an A/B measures the same algorithm on each vendor's own source, instead of
measuring the port against itself.

**Check that the branch exists.** A `build.sh` can carry a `BENCH_CUDA` branch
while the harnesses include `.hip` unconditionally — the build then silently
produces nothing. `grep -c BENCH_CUDA *_bench.cpp` returning 0 for every harness
is the symptom.

---

## Backend-specific flags

Each line below cost a failed build.

| Flag | Backend | Without it |
|---|---|---|
| `-DBUILD_CUDA_MODULE` | **both** | `OPEN3D_HOST_DEVICE` expands to nothing; 9/14 TUs fail with `calling a __host__ function from a __device__ function` |
| `-include cuda_to_hip.h` | HIP | `unknown type name 'cudaStream_t'` in TUs that never include the library's CUDA header |
| `-I hip_src/compat` | HIP | `<cuda.h>`, `<cuda_runtime.h>`, `<cub/cub.cuh>` do not resolve |
| `-Xcompiler -ffunction-sections` | CUDA | `nvcc fatal : Unknown option '-ffunction-sections'` |
| `--expt-extended-lambda` | CUDA | `__host__ or __device__ annotation on lambda requires --extended-lambda` |
| `--expt-relaxed-constexpr` | CUDA | constexpr accessors rejected in device code |

The force-included mapping header must `#include <hip/hip_runtime.h>` **first**:
`__HIP_PLATFORM_AMD__` is not a command-line define, it is defined by that
header, so a guard testing it beforehand silently takes the wrong branch.

---

## Stub headers for a CUDA-only dependency

Where a port's sources still `#include <cub/cub.cuh>`, supply a stub on the
include path rather than editing the port:

```c++
// compat/cub/cub.cuh
#pragma once
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
```

Same for `<cuda.h>`, `<cuda_runtime.h>`, `<cuda_runtime_api.h>`. This keeps
`hip_src/` a faithful translation of upstream and confines the shimming to the
benchmark's own include path.

---

## What goes in `compat_cpu/`, and what must not

The CPU backend lacks intrinsics the kernels use. Define them in **this port's**
`compat_cpu/` header, force-included on the CPU path only — never in the shared
shim (B12), where they collide with other ports that did the same.

A force-included header is the first thing the TU sees, so it must include
`<hip/hip_runtime.h>` itself before using `warpSize`, `__shfl`, or anything else
from it.

Two things that genuinely belong here rather than in a shared header:

- **`isnan` for a proxy type.** glibc declares `isnan`/`isfinite`/`isinf` in the
  global namespace, so adding float/double overloads anywhere is a redefinition.
  A HIP-CPU vector-component proxy converts to both `float` and `double` and so
  matches neither better; a template constrained to non-arithmetic types handles
  it without hijacking real floats.
- **`cub::BlockReduce`.** If the kernels use it, implement it over HIP-CPU's
  fibers properly. A stub that returns the first lane's value makes every
  reduction check pass vacuously — which is worse than not building at all.
