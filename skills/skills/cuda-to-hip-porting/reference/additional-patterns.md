<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Additional Porting Patterns (S73–S96)

Full implementation detail for header-file stubs, automation patterns, and new patterns identified from porting 1,012 HIP files across 10 open-source projects.

---

## S73–S78: Header File Stubs

Deploy each header by copying the corresponding file from `reference/` to your project's `Common/` directory.

| ID | Skill | Header File | Fixes |
|----|-------|-------------|-------|
| S73 | CG Reduce | `hip_cg_reduce.h` | Full `cooperative_groups::reduce()` with wave32/wave64 |
| S74 | CG Reduce Wrapper | `hip_cooperative_groups_reduce.h` | Includes S73 (compatibility wrapper) |
| S75 | CUB to rocPRIM | `cub_to_rocprim.h` | CUB namespace mapping to rocPRIM free functions |
| S76 | NVTX Stubs | `nvtx_stub.h` | Profiling no-ops for `nvtxRangePush`, `nvtxRangeStartA` |
| S77 | SDK Stubs | `hip_sdk_stubs.h` | `sdkDumpBin`, `sdkCompareBin2BinFloat`, `sdkFindFilePath` |
| S78 | cuSOLVER Stub | `helper_cusolver.h` | `touch Common/helper_cusolver.h` (empty include fix) |

**S77 note:** `sdkFindFilePath()` returns a `strdup()`'d string — caller must `free()` the result when non-NULL.

---

## S79–S86: Automation Patterns

Run these `sed` patterns immediately after `hipify-perl`, before building. All are included in `proactive_fixes_v2.sh` (see `reference/proactive-fixes.md`).

| ID | Skill | Pattern | Auto-Fix |
|----|-------|---------|----------|
| S79 | CG Reduce Include | `cooperative_groups/reduce.h` → `hip_cg_reduce.h` | Yes |
| S80 | HIP_SYMBOL | `hipMemcpyToSymbol(var,` → `hipMemcpyToSymbol(HIP_SYMBOL(var),` | Yes |
| S81 | Library Detection | Auto-detect `-lhipblas`, `-lhipfft`, etc. from includes | Yes |
| S82 | HIPFFT_CHECK | Add `HIPFFT_CHECK`/`CUFFT_CHECK` error-checking macro to `hip_helper.h` | Manual |
| S83 | Vector Type Init | `make_float4(0)` → `make_float4(0,0,0,0)` (and float3/float2/int variants) | Yes |
| S84 | 64-bit Warp Mask | `0xffffffff` → `0xffffffffffffffffULL` for all `__shfl_*_sync` ops — **wave64 only**, see S133 | Yes |
| S85 | vector_types.h | `#include <vector_types.h>` → `#include <hip/hip_runtime.h>` | Yes |
| S86 | helper_cuda.h | Remove or guard conflicting `checkCudaErrors` macro | Manual |

### S80: HIP_SYMBOL
```bash
find . -name "*.hip" -exec sed -i \
    's/hipMemcpyToSymbol(\([^,)]*\)/hipMemcpyToSymbol(HIP_SYMBOL(\1)/g' {} \;
```

### S81: Library auto-detection
```bash
detect_hip_libs() {
    local f="$1"; LIBS=""
    grep -q "hipblas\|cublas" "$f" && LIBS="$LIBS -lhipblas"
    grep -q "hipfft\|cufft"  "$f" && LIBS="$LIBS -lhipfft"
    grep -q "hipsolver\|cusolver" "$f" && LIBS="$LIBS -lhipsolver"
    grep -q "hiprand\|curand" "$f" && LIBS="$LIBS -lhiprand"
    grep -q "hipsparse\|cusparse" "$f" && LIBS="$LIBS -lhipsparse"
    echo "$LIBS"
}
LIBS=$(detect_hip_libs myfile.hip)
hipcc -I./Common $LIBS --offload-arch=$GPU -o output myfile.hip
```

### S82: HIPFFT_CHECK macro
```cpp
#ifdef __HIP_PLATFORM_AMD__
#include <hipfft/hipfft.h>
#define HIPFFT_CHECK(call) do { \
    hipfftResult_t err = call; \
    if (err != HIPFFT_SUCCESS) { \
        fprintf(stderr, "hipFFT error %d at %s:%d\n", err, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)
#define CUFFT_CHECK HIPFFT_CHECK
#endif
```

### S83: Vector type single-arg init
```bash
find . -name "*.hip" -exec sed -i \
    -e 's/make_float4(0\.0f)/make_float4(0.0f, 0.0f, 0.0f, 0.0f)/g' \
    -e 's/make_float4(0)/make_float4(0.0f, 0.0f, 0.0f, 0.0f)/g' \
    -e 's/make_float3(0\.0f)/make_float3(0.0f, 0.0f, 0.0f)/g' \
    -e 's/make_float3(0)/make_float3(0.0f, 0.0f, 0.0f)/g' \
    -e 's/make_float2(0\.0f)/make_float2(0.0f, 0.0f)/g' \
    -e 's/make_float2(0)/make_float2(0.0f, 0.0f)/g' \
    -e 's/make_int4(0)/make_int4(0, 0, 0, 0)/g' \
    -e 's/make_int3(0)/make_int3(0, 0, 0)/g' \
    -e 's/make_int2(0)/make_int2(0, 0)/g' {} \;
```

### S84: 64-bit warp mask (CRITICAL for wave64)

> **wave64 only.** Check `amdgpu-arch` first. On a **wave32** target the wave
> is 32 lanes and a 64-bit mask is wrong. Do not run
> these rewrites there — see **S133** in `reference/rocwmma-fragment-layouts.md`.

```bash
find . -name "*.hip" -exec sed -i \
    -e 's/__shfl_down_sync(0xffffffff,/__shfl_down_sync(0xffffffffffffffffULL,/g' \
    -e 's/__shfl_up_sync(0xffffffff,/__shfl_up_sync(0xffffffffffffffffULL,/g' \
    -e 's/__shfl_xor_sync(0xffffffff,/__shfl_xor_sync(0xffffffffffffffffULL,/g' \
    -e 's/__shfl_sync(0xffffffff,/__shfl_sync(0xffffffffffffffffULL,/g' \
    -e 's/__ballot_sync(0xffffffff,/__ballot_sync(0xffffffffffffffffULL,/g' \
    -e 's/__any_sync(0xffffffff,/__any_sync(0xffffffffffffffffULL,/g' \
    -e 's/__all_sync(0xffffffff,/__all_sync(0xffffffffffffffffULL,/g' {} \;
```
For non-literal masks (e.g. `unsigned int mask = ...`), also change the variable type to `unsigned long long`.

### S85: vector_types.h
```bash
find . \( -name "*.hip" -o -name "*.cuh" -o -name "*.h" \) -exec sed -i \
    's|#include <vector_types.h>|#include <hip/hip_runtime.h>|g' {} \;
```

### S86: helper_cuda.h conflict
```bash
find . -name "*.hip" -exec sed -i \
    '/^#define checkCudaErrors.*__checkCudaErrors/d' {} \;
```
Or guard with `#ifndef checkCudaErrors` if the definition must stay.

---

## S87–S89: New Patterns (from 1,012-file survey)

### S87: curandState → hiprandState_t

```cpp
// CUDA
#include <curand_kernel.h>
curandState state;
curand_init(seed, idx, 0, &state);
float r = curand_uniform(&state);

// HIP
#include <hiprand/hiprand_kernel.h>
hiprandState_t state;
hiprand_init(seed, idx, 0, &state);
float r = hiprand_uniform(&state);
```
Add `-lhiprand` to linker flags.
```bash
find . -name "*.hip" -exec sed -i \
    -e 's/curandState\b/hiprandState_t/g' \
    -e 's/curandStateXORWOW\b/hiprandStateXORWOW_t/g' \
    -e 's/curandStateMRG32k3a\b/hiprandStateMRG32k3a_t/g' \
    -e 's/curandStatePhilox4_32_10\b/hiprandStatePhilox4_32_10_t/g' {} \;
```

### S88: __syncwarp() Wave64 Handling

**WARNING — semantic change:** `__syncwarp()` synchronizes only within a warp; `__syncthreads()` synchronizes the entire thread block. Substituting one for the other is safe when the surrounding code uses the sync purely as a memory fence with no warp-level divergence, but can cause deadlocks when code relies on warp-level-only synchronization.

For true warp-level barriers on AMD, prefer `__builtin_amdgcn_wave_barrier()`:

```cpp
// Option 1: Full block sync (safe conservatively; may over-synchronize)
__syncthreads();

// Option 2: True warp-level barrier (AMD intrinsic — preferred for warp-scope syncs)
__builtin_amdgcn_wave_barrier();

// Option 3: Conditional on wavefront size.
// MYLIB_WAVE64 is set by YOUR build system next to -mwavefrontsize64 (S147) --
// no compiler macro reports the active wave size on wave32.
// Declare unconditionally: __GFX*__ are defined only in the DEVICE pass, so a
// declaration that lives inside the #if does not exist when the host pass parses
// this function body ("use of undeclared identifier").
    unsigned long long mask = 0;
#if defined(__GFX9__) || defined(MYLIB_WAVE64)   // wave64/GCN, or wave32 forced to wave64
    mask = 0xffffffffffffffffULL;
#elif defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)   // wave32 default: wave32
    mask = 0xffffffffULL;
#endif
    __syncwarp(mask);
```

> **The `__GFX*__` test alone is not sufficient on wave32.** It identifies the
> architecture *family*, not the active wave size, and gfx10/11/12 can be built
> either way: `-mwavefrontsize64` makes `warpSize` 64 on the AMD target while
> `__GFX11__` stays defined and **no** preprocessor macro changes (verified on
> the ROCm release under test — the full device-pass macro sets for the two builds are identical,
> 2615 definitions each). Carry your own build-system macro alongside the flag,
> as above. See S147.

> **Do not test `__AMDGCN_WAVEFRONT_SIZE`.** That macro does not exist in
> the ROCm release under test (nor does `__AMDGCN_WAVEFRONT_SIZE__`). Because an undefined
> identifier evaluates to `0` inside `#if`, a test like
> `#if __AMDGCN_WAVEFRONT_SIZE == 64` does not fail loudly — it silently takes
> the `#else` branch on **every** target, so a wave64 build quietly gets the
> 32-bit mask. The `__GFX*__` family macros are what clang actually defines
> (verified on a current ROCm: a wave64 data-center target defines `__GFX9__`,
> a wave32 target defines `__GFX11__`).
>
> `__builtin_amdgcn_wavefrontsize()` is also unusable here — it is not a
> constant expression, so it cannot appear in `#if`, `constexpr`, or
> `static_assert`. See S133 for the same guard used to fail a wave64 build at
> compile time.

Automated substitution (conservative — review each replacement):
```bash
find . -name "*.hip" -exec sed -i 's/__syncwarp()/__syncthreads()/g' {} \;
```

### S147: wave32 Wave Size Is a Build Choice — Keep 32 to Match NVIDIA

**The repo elsewhere says "wave32 wavefront = 32". That is the *default*, not a
hardware fact.** gfx10/11/12 run either width, selected at compile time:

```bash
hipcc --offload-arch=$GPU_ARCH                    file.hip   # warpSize == 32 (default)
hipcc --offload-arch=$GPU_ARCH -mwavefrontsize64  file.hip   # warpSize == 64
```

Measured on the AMD target, the ROCm release under test — both build and run:

| build | `warpSize` | lanes in `__ballot` |
|---|---:|---:|
| default | 32 | 32 |
| `-mwavefrontsize64` | 64 | 64 |

#### Why Keep 32

1. **Cross-vendor comparison stays honest.** NVIDIA's warp is 32. A port that
   runs wave32 compares warp-level algorithms, occupancy and per-warp work
   against the CUDA original at the same granularity. Switch to wave64 and a
   performance or numerical difference no longer isolates the port — it mixes in
   a width change that alters reduction tree depth, ballot semantics and
   per-lane register pressure at once.
2. **Warp-level CUDA code ports 1:1.** Shuffle masks, `__ballot` results and
   `__syncwarp` masks stay 32 bits, and hand-written warp reductions keep their
   original tree depth. This is why S67/S84's wave64 rewrites do **not** apply on
   wave32 (S133).
3. **It is the default**, so it is what you get unless someone deliberately adds
   the flag.

Consider wave64 only as a deliberate, measured experiment after the port is
correct at 32 — and re-baseline the comparison when you do.

#### The Detection Trap

Nothing in the compiler or runtime reliably reports the active wave size:

| source | under `-mwavefrontsize64` on the AMD target | usable? |
|---|---|---|
| `__GFX<n>__` / `__<target>__` | still defined, unchanged | **no** — family, not width |
| any preprocessor macro | device-pass macro sets are **identical** to the wave32 build | **no** |
| `__AMDGCN_WAVEFRONT_SIZE` | does not exist in the ROCm release under test | no |
| `__builtin_amdgcn_wavefrontsize()` | correct, but not a constant expression | not in `#if`/`static_assert` |
| `warpSize` in `static_assert` | `use of undeclared identifier` | no |
| `hipDeviceProp_t.warpSize` (host) | reports **32** — the hardware default | **no, and actively misleading** |
| `warpSize` device-side at runtime | reports **64** — correct | yes, runtime only |

The host/device disagreement is the dangerous one: `prop.warpSize` said `32`
while the kernel actually ran 64-wide. Host-side dispatch keyed on that property
silently picks the wrong path.

#### What To Do

Since the toolchain will not tell you, **make the build system say it** — define
a macro wherever you pass the flag, and keep the two together:

```python
# setup.py / CMake: the flag and the macro move as a pair, never separately.
wave64 = os.getenv("MYLIB_WAVE64", "0") == "1"
flags = ["-mwavefrontsize64", "-DMYLIB_WAVE64=1"] if wave64 else []
```

**Skipping the macro fails silently — measured.** Same source, same guard, three
builds on the AMD target:

| build | mask selected | popcount | |
|---|---|---:|---|
| default | `0xffffffff` | 32 | correct |
| `-mwavefrontsize64 -DMYLIB_WAVE64=1` | `0xffffffffffffffff` | 64 | correct |
| `-mwavefrontsize64` **without the macro** | `0xffffffff` | **32** | **wrong, no diagnostic** |

The third build runs 64-wide with a 32-bit mask: the upper 32 lanes are omitted
from every `__syncwarp` / shuffle mask, and nothing warns. That is why the flag
and the macro must be emitted as a pair by one piece of build logic, never set
by hand in two places.

Then guard on your macro (S88), and verify once at startup with a probe kernel,
because device-side `warpSize` is the only honest source:

```cpp
__global__ void wave_probe(int* o) { if (!threadIdx.x) o[0] = warpSize; }
// launch once at init; compare against the width the kernels were built for
// and fail loudly on mismatch.
```

---

### S89: thrust::cuda::par → thrust::hip::par

```bash
find . -name "*.hip" -exec sed -i \
    -e 's/thrust::cuda::par/thrust::hip::par/g' \
    -e 's/thrust::device/thrust::hip::par/g' {} \;
```

---

## S90–S92: Third-Party Library HIP Stubs (SLAM / 3D Vision)

These stubs were identified from porting SLAM and stereo vision projects (pyslam, plvs) that pull
in libraries with CUDA-specific paths. Copy the corresponding stub from `reference/` to shadow the
upstream header on the include path.

| ID | Skill | Stub file | Fixes | Deploy path |
|----|-------|-----------|-------|-------------|
| S90 | Eigen Tensor | `eigen-tensor-hip.md` | `unsupported/Eigen/CXX11/Tensor` uses CUDA intrinsics | `include/unsupported/Eigen/CXX11/Tensor` |
| S91 | GLM | `glm-hip.md` | `glm/glm.hpp` CUDA-only paths on some toolchains | `include/glm/glm.hpp` |
| S92 | SGM | `sgm-hip.md` | `sgm.hpp` / `libsgm.h` uses `hipMalloc` wrappers missing from build | `include/sgm.hpp` |

### S90: Eigen Tensor stub

```bash
mkdir -p /your/project/include/unsupported/Eigen/CXX11
# Copy header source from reference/eigen-tensor-hip.md into the file below:
vim /your/project/include/unsupported/Eigen/CXX11/Tensor
hipcc -I/your/project/include --offload-arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+") your_file.cpp -o out
```

See `reference/eigen-tensor-hip.md` for full header source and supported types.

### S91: GLM stub

```bash
mkdir -p /your/project/include/glm
# Copy header source from reference/glm-hip.md into the file below:
vim /your/project/include/glm/glm.hpp
hipcc -I/your/project/include --offload-arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+") your_file.cpp -o out
```

See `reference/glm-hip.md` for full header source. Covers `vec2/3/4`, `mat3/4`, `quat`, and
common math functions (`dot`, `cross`, `normalize`, `length`, `clamp`, `mix`).

### S92: SGM stub

```bash
# Copy header source from reference/sgm-hip.md into your project:
vim /your/project/include/sgm.hpp
hipcc -I/your/project/include --offload-arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+") your_file.cpp -o out
```

See `reference/sgm-hip.md` for full header source. Covers `DeviceBuffer`, `CensusTransform`,
`PathAggregation`, `WinnerTakesAll`, and `SemiGlobalMatching`.

---

## S93–S94: CUDA-Sample Runtime-API Gaps

Identified while porting the NVIDIA CUDA Samples (`mergeSort`, `conjugateGradientCudaGraphs`) to the AMD target.

### S93: umin / umax integer device intrinsics → portable inline

CUDA exposes `umin`, `umax` (and siblings `umul24`, `umulhi`, `usad`) as built-in
**integer device intrinsics** (from CUDA's `sm_*_intrinsics.h`, pulled in implicitly by
`cuda_runtime.h`). HIP has **no equivalent** — hipify leaves the call untouched and
emits `warning: unsupported device function "umin"`, then the build fails with
`error: use of undeclared identifier 'umin'`.

Provide portable definitions in a shared header. Use `static inline __host__ __device__`
so a single definition serves both compile passes and is file-local (no ODR clash
when several TUs include it):

```cpp
// cuda-to-hip-porting: umin/umax are CUDA device intrinsics with no HIP equivalent.
static inline __host__ __device__ unsigned int umin(unsigned int a, unsigned int b) { return a < b ? a : b; }
static inline __host__ __device__ unsigned int umax(unsigned int a, unsigned int b) { return a > b ? a : b; }
```

**Watch for a pre-existing host definition.** Some samples (e.g. CUDA Samples
`mergeSort`) already declare their own `static uint umin(...)` in a host `.cpp`.
Once the shared header supplies a `__host__ __device__` version, delete the local
host one or you get `error: 'umin' cannot overload __host__ __device__ function`.
Do **not** guard the shim with `#if defined(__HIP_DEVICE_COMPILE__)` — the intrinsic
is often used inside `__global__` kernels, and hipcc still needs the symbol during
the **host** pass over the same TU, so a device-only guard reintroduces the
"undeclared identifier" error.

Detection:
```bash
grep -rInE '\bu(min|max|mul24|mulhi|sad)\b' --include=*.cu --include=*.cuh .
```

Found in: `mergeSort` (CUDA Samples).

### S94: NVIDIA helper header library-status guards never activate under HIP

`Common/helper_cuda.h` (shipped with NVIDIA CUDA Samples and vendored by many
projects) defines `checkCudaErrors` plus a family of `_cudaGetErrorEnum()`
overloads. Each overload is gated behind a **CUDA-only header-guard macro**:

| Overload for | Gated behind | HIP header actually defines |
|---|---|---|
| `cudaError_t` (runtime) | `#ifdef __DRIVER_TYPES_H__` | `hip_runtime.h` does **not** define it |
| `cublasStatus_t` | `#ifdef CUBLAS_API_H_` | hipBLAS defines `HIPBLAS_H` |
| `cusparseStatus_t` | `#ifdef CUSPARSEAPI` | hipSPARSE defines `HIPSPARSE_H` |
| device query helpers | `#ifdef __CUDA_RUNTIME_H__` | not defined under HIP |

hipify converts the **bodies** (`cudaError_t`→`hipError_t`, `cublasStatus_t`→
`hipblasStatus_t`, …) but leaves the **guard macros** unchanged. Because HIP never
defines those macros, the whole section compiles out. Symptoms:

- `error: use of undeclared identifier 'checkCudaErrors' / 'findCudaDevice'`
- `error: no matching function for call to '_cudaGetErrorEnum'` when
  `checkCudaErrors()` wraps a `hipblasStatus_t` / `hipsparseStatus_t` return value
  (only the `hipError_t` overload is visible).

**Fix — widen the guards on the AMD path** (keep the hand-written `hip_helper.h`
swap of S12/S40 as the alternative; this S94 approach keeps the upstream header):

```cpp
// after the include-guard #define, force the runtime/query sections on:
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#ifndef __DRIVER_TYPES_H__
#define __DRIVER_TYPES_H__
#endif
#ifndef __CUDA_RUNTIME_H__
#define __CUDA_RUNTIME_H__
#endif
#endif
```
```bash
# widen the library-status overload guards
sed -i 's/#ifdef CUBLAS_API_H_/#if defined(CUBLAS_API_H_) || defined(HIPBLAS_H)/' Common/helper_cuda.h
sed -i 's/#ifdef CUSPARSEAPI/#if defined(CUSPARSEAPI) || defined(HIPSPARSE_H)/'    Common/helper_cuda.h
```

Two more gotchas with this header:
1. hipify **drops** the `#include <helper_cuda.h>` line from host `.cpp`/kernel
   files — restore it, and place it **after** `#include <hip/hip_runtime.h>` so
   `hipError_t` is declared before the header uses it.
2. hipify can turn `cublasStatus_t cublasStatus;` into
   `hipblasStatus_t hipblasStatus_t;` — a variable that shadows the type name.
   Rename the variable.

Found in: `conjugateGradientCudaGraphs` (CUDA Samples).

---

## S95: Mipmapped Array Emulation

**Symptom:** `hipMallocMipmappedArray` returns `hipErrorNotSupported` ("operation
not supported"). Verified on the ROCm release under test / the AMD target.

**Diagnose first — confirm it is the mipmap path and not your descriptor.** Plain
and surface-capable arrays succeed on the *same* channel descriptor and extent,
which is what tells you the feature is unimplemented rather than the call malformed:

```c
hipChannelFormatDesc desc = hipCreateChannelDesc<uchar4>();
hipExtent ext = make_hipExtent(600, 450, 0);
hipMipmappedArray_t mip = nullptr;
printf("mipmapped(4) : %s\n", hipGetErrorString(hipMallocMipmappedArray(&mip, &desc, ext, 4, 0)));
printf("mipmapped(1) : %s\n", hipGetErrorString(hipMallocMipmappedArray(&mip, &desc, ext, 1, 0)));
hipArray_t arr = nullptr;
printf("plain 2D     : %s\n", hipGetErrorString(hipMallocArray(&arr, &desc, 600, 450, 0)));
printf("surface      : %s\n", hipGetErrorString(hipMallocArray(&arr, &desc, 600, 450, hipArraySurfaceLoadStore)));
```

Failure at `levels=1` is the tell: a single-level mipmapped array is just a plain
array, so this is not a size or format limit.

**This does not have to be a blocker.** Everything a mipmapped array provides can be
assembled from plain arrays, which ROCm does support:

| CUDA / HIP API | Replacement |
|---|---|
| `hipMallocMipmappedArray(&mip, &desc, ext, levels)` | `hipMallocArray` per level, `hipArraySurfaceLoadStore` |
| `hipGetMipmappedArrayLevel(&arr, mip, n)` | index your own `hipArray_t levelArray[n]` |
| `hipFreeMipmappedArray(mip)` | `hipFreeArray` per level |
| `resType = hipResourceTypeMipmappedArray`<br>`res.mipmap.mipmap = mip` | `hipResourceTypeArray` + `res.array.array`, one texture object per level |
| `texDescr.mipmapFilterMode`, `texDescr.maxMipmapLevelClamp` | move into the sampling helper below |
| `tex2DLod<T>(tex, u, v, lod)` | `sampleLod(chain, u, v, lod)` below |

**Allocation.** Use the same halving walk the generation loop uses, so the two agree
on every level's extent:

```c
size_t w = size.width, h = size.height;
for (uint level = 0; level < levels; level++) {
    checkCudaErrors(hipMallocArray(&image.levelArray[level], &desc, w, h,
                                   hipArraySurfaceLoadStore));
    w = MAX((size_t)1, w / 2);
    h = MAX((size_t)1, h / 2);
}
```

Flag every level `hipArraySurfaceLoadStore`. Levels 1..n-1 are written as surfaces by
the generation kernel and levels 0..n-2 are read as textures, so most levels need
both; flagging uniformly is simpler than tracking which needs what. The flag does not
prevent texture filtering — verified, in that the accuracy figure below was measured
with `hipFilterModeLinear` sampling of surface-flagged arrays.

**Generation kernels need no changes.** A CUDA mipmap generator already takes a
texture object for level *n* and a surface object for level *n+1* as plain kernel
arguments — that part of the API works on ROCm. Only the level lookup changes, from
`hipGetMipmappedArrayLevel(&a, mip, n)` to `image.levelArray[n]`.

**Sampling — the one piece of real work.** `tex2DLod` needs a mipmapped texture, so
it has nothing to sample here. Replace it with what the texture unit does for
`mipmapFilterMode == FilterModeLinear`:

```c
#define MAX_MIP_LEVELS 16   // floor(log2(max_dim)) + 1; 16 covers up to 32768

struct MipChain {           // one per image, in device memory
    hipTextureObject_t level[MAX_MIP_LEVELS];
    int                numLevels;
};

__device__ __inline__ float4 sampleLod(const MipChain *chain, float u, float v, float lod)
{
    lod = fminf(fmaxf(lod, 0.0f), (float)(chain->numLevels - 1));  // maxMipmapLevelClamp

    int   l0   = (int)floorf(lod);
    int   l1   = min(l0 + 1, chain->numLevels - 1);
    float frac = lod - (float)l0;

    float4 c0 = tex2D<float4>(chain->level[l0], u, v);
    if (frac == 0.0f) return c0;

    float4 c1 = tex2D<float4>(chain->level[l1], u, v);
    return c0 + (c1 - c0) * frac;
}
```

Bind each level's texture object with the descriptor the original used
(`normalizedCoords`, `hipFilterModeLinear`, clamp addressing, `readMode`), minus
`mipmapFilterMode` and `maxMipmapLevelClamp`, which `sampleLod` now handles.

**Accuracy.** A faithful substitute in principle, not an approximation — hardware
trilinear *is* bilinear at each of two levels lerped by `frac(lod)`. Measured on
The AMD target against an NVIDIA-generated reference frame: **98.5% of output channels
bit-identical, maximum error 1/255**. The residual is AMD vs NVIDIA bilinear
rounding, not the emulation.

That figure is one measurement, from one sample (`bindlessTexture`: `uchar4` 2D
textures, `hipReadModeNormalizedFloat`, clamp addressing, `lod = 0.5`). It should not
be assumed to carry over to `float4` or 3D textures, other address modes, or LOD
values near a level boundary. Measure your own case rather than citing this one.

**Cost.** One texture object per level rather than one per image (a 640×480 image
needs 10), plus one small device allocation per chain. Handle count, not bandwidth.

**Related:** S69 — if the code stores those handles in a texel or buffer (bindless
texturing), it also needs the `uintptr_t` round-trip. S96 — validate the result with
a real image comparison, because the sample's own check will not.

---

## S96: Do Not Trust the Sample's Own "PASS"

A ported sample that prints `Test PASSED` has not necessarily computed anything
correct — and one that prints `Test FAILED` is not necessarily broken. Three separate
mechanisms break the signal, in both directions:

- **Defects 1 and 2 cause false passes** — the check reports success on output that is
  visibly wrong. Both were hit in practice.
- **Defect 3 causes false failures** — a correct port cannot reproduce the shipped
  reference. Rule this one out *last*; a mismatch is usually a real bug.

Work through them in order before reporting a port as validated, or as broken.

**1. This skill's old `sdkCompareBin2BinFloat` stub returned `true` unconditionally.**
A copy of `hip_sdk_stubs.h` predating this pattern contains:

```c
// Simple implementation - just report success for now
printf("Comparing %s and %s (stub - assuming match)\n", fname1, fname2);
return true;
```

Every golden-data check in every sample using it passes regardless of output.
`reference/hip_sdk_stubs.h` now implements a real comparison — re-copy it.

```bash
grep -rn "stub - assuming match" . && echo "STALE STUB -- re-copy hip_sdk_stubs.h"
```

**2. `sdkCompareBin2BinFloat` on image data does not measure image similarity.** It
reads both files as `float32` and requires `|ref - src| < epsilon` per element. Feed
it 8-bit RGBA and each group of 4 channels is reinterpreted as an unrelated float,
whose exponent field works out to `E = (2*alpha + (blue >= 128)) mod 256`. The **alpha
byte** therefore sets the scale of every comparison, and decides the outcome in place
of any actual measure of image similarity:

| Alpha byte | Reinterpreted magnitude | Effect on the check |
|---|---|---|
| `0x00` — what `sdkLoadPPM4` produces | ≤ 2.352e-38 | Differences are ~0. **Passes on any image**, including an all-black frame. |
| `0x00`–`0x3F`, `0x80`–`0xBF` | ≤ 2.0 | Half of all alpha values. Max possible difference is 4.0, so at `epsilon = 5.0` — which 14 of the 21 samples defining `MAX_EPSILON_ERROR` use — this **still cannot fail**. |
| `0x40`–`0x7E`, `0xC0`–`0xFE` | up to 1.7e38 | Differences are enormous. Fails on nearly anything. |
| `0x7F`, `0xFF` with blue ≥ 128 | **NaN**, or ±Inf when the remaining mantissa bits are all zero (`E == 255`) | `NaN < epsilon` and `Inf < epsilon` are both false, so those elements always count as errors. Fails regardless of correctness. |

So a passing result is not evidence of a correct image, *and* a failing result is not
evidence of a broken one. Do not use this comparison on image data in either
direction — replace it, do not reinterpret it.

The exact cannot-fail boundary shifts with `epsilon` (126/256 alpha values at
`epsilon = 1.0`, 128/256 at `5.0`, 132/256 at `100.0`) — the boundary moves slowly
because magnitude grows exponentially in alpha. Figures verified by enumeration, not
derivation.

`sdkLoadPPM4` hard-codes the 4th component to 0 (verified in
`Common/helper_image.h`), so PPM-derived data starts with alpha 0 — but the *output*
alpha is whatever the kernel writes. Check the actual bytes rather than assuming
which row of the table applies.

**Measured once, on one sample** (`bindlessTexture`, one AMD target and one
ROCm build): output
alpha was 0 throughout, and a run disagreeing with the reference on 42% of its bytes
with a peak channel error of 246/255 printed `OK` and `Test PASSED`. The alpha-`0xFF`
rows of the table above are derived from the float encoding, not observed in a port.
This is upstream behaviour, present in the CUDA original.

Use `sdkCompareRGBA(h_output, ref_file, bytes, tolerance)` from
`reference/hip_sdk_stubs.h`, which compares actual channel values. Keep the original
call only if you want console output matching the CUDA sample, and take the verdict
from the RGBA comparison:

```c
sdkCompareBin2BinFloat("out.bin", ref_path, w * h, EPS, THRESH, exec_path);  // parity only
bool passed = sdkCompareRGBA(h_output, ref_file, w * h * 4, 2);              // the verdict
```

Choosing a tolerance: 2 was enough for a port that reimplemented hardware texture
filtering (S95, max observed error 1). Tighten it to whatever your port actually
achieves rather than adopting 2 by default — a tolerance well above your measured
error hides the regression it exists to catch. An exact match is only a reasonable
expectation for integer or bit-reproducible work; floating-point results can differ
legitimately through FMA contraction, reassociation, and math-library precision, so
do not set 0 for those and treat a 1-LSB difference as a failure.

**3. Golden data seeded with `rand()` is not portable across C libraries.**
`rand()` is not specified to produce any particular sequence, so a sample that seeds
a fixed value to make its reference reproducible — `srand(15234)` — is reproducible
only within the C library it was rendered against. When such a value selects *inputs*
(which texture, which tile, which test vector), a different libc silently changes
what is being rendered and the reference cannot match however correct the port is.

**Rule this out last, not first.** A golden-image mismatch is far more likely to be a
real defect. Before suspecting the RNG:

1. Confirm a mismatch actually exists — see defect 2; the stock check may be lying in
   either direction.
2. Check whether the error is *structural* or *numerical*. Error that is bimodal
   across regions — some matching to within rounding, others completely different —
   suggests wrong input selection; error that is small and uniform everywhere
   suggests precision. This is a heuristic for where to look next, not a diagnosis.
3. Only then, test the hypothesis directly: identify which region uses which input,
   and compare that assignment against the sequence your libc produces.

**Do not assume a specific generator.** In the one case verified here
(`bindlessTexture`), the shipped reference's 16-tile assignment matched MSVC's LCG
exactly while glibc's differed — 3⁻¹⁶ ≈ 2.3e-8 by chance, so the match is real, and is
consistent with the reference having been rendered on Windows. That is one data point
about one file, and the generator is what was identified, not the platform. Nothing
establishes that NVIDIA's other shipped references were generated the same way, and
substituting a different generator into a sample whose reference *does* match your
libc will break a working test. Determine the generator empirically for the sample in
front of you:

```c
// Candidates to test against the assignment the reference implies.
// Confirm one reproduces it BEFORE adopting it. These three produce completely
// different sequences from the same seed -- that is the point.
unsigned int msvc(unsigned int *s) { *s = *s * 214013u + 2531011u; return (*s >> 16) & 0x7FFFu; }
unsigned int bsd43(unsigned int *s){ *s = *s * 1103515245u + 12345u; return *s & 0x7FFFFFFFu; }
unsigned int ansi(unsigned int *s) { *s = *s * 1103515245u + 12345u; return (*s / 65536u) % 32768u; }
// glibc's rand() is an additive-feedback (lagged Fibonacci) generator, not an LCG.
// Call the real rand() to compare against it rather than reimplementing it.
```

For seed 15234, the first 16 draws mod 3 are distinct for all four
(`msvc` `2,1,1,1,2,0,...`; `bsd43` `1,0,0,1,1,2,...`; `ansi` `0,1,2,2,2,1,...`;
glibc `2,1,0,2,1,0,...`), so a 16-region assignment is more than enough to identify
which one a reference used — or to establish that none of them explains the mismatch,
in which case the RNG is not your problem.

Only once a candidate reproduces the reference is it right to generate the sequence
explicitly in place of `rand()`, which then makes the assignment identical on every
platform and keeps the vendor's golden data as an independent check.

**Regenerating the reference is the last resort.** It guarantees a green test and
destroys the only independent check you have: it can then catch regressions, but
never a wrong port.

---

## S97–S101: Generic GPU Stub Patterns (SLAM/3D Vision)

These patterns address common GPU porting scenarios identified from porting 141 HIP files across
10 SLAM/3D vision projects (ElasticFusion, MASt3R-SLAM, Open3D, Pointcept, libSGM, ohm, plvs,
pyslam, rmcl, symforce). They are library-agnostic and apply to any codebase with similar needs.

| ID | Pattern | Problem | Solution |
|----|---------|---------|----------|
| S97 | ML Extension Tensor Accessors | Custom CUDA kernels use framework-specific tensor accessors that aren't available during standalone compilation | Create stub headers with minimal accessor implementations |
| S98 | Lie Algebra GPU Operations | Lie group math (rotations, transformations) uses host-only implementations | Add `__device__` qualifiers and GPU-compatible implementations |
| S99 | GPU Rasterization Pipelines | Forward/backward rendering passes reference CUDA-specific state management | Stub state classes and pipeline function signatures |
| S100 | Strided 2D Array Accessors | Image processing kernels use pitch-linear memory accessors | Implement `PtrStep<T>` pattern with row stride |
| S101 | Conditional Host/Device Qualifiers | Build system defines that toggle `__host__ __device__` qualifiers | Ensure compile flags define the qualifier macro |

### S97: ML Extension Tensor Accessors

**Problem:** Custom GPU kernels for ML frameworks use typed tensor accessors like:
```cpp
template<typename T, size_t N> class PackedTensorAccessor {
    T* data_; int64_t sizes_[N]; int64_t strides_[N];
public:
    __device__ __host__ T& operator[](int64_t i) { return data_[i]; }
    __device__ __host__ T* data() { return data_; }
    __device__ __host__ int64_t size(int i) const { return sizes_[i]; }
};
```

These aren't available when compiling standalone HIP kernels.

**Solution:** Create a stub header `torch/extension.h`:
```cpp
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace at {
template<typename T, size_t N, typename index_t = int64_t>
class PackedTensorAccessor {
    T* data_; index_t sizes_[N]; index_t strides_[N];
public:
    __device__ __host__ PackedTensorAccessor() : data_(nullptr) {
        for (size_t i = 0; i < N; ++i) { sizes_[i] = 0; strides_[i] = 0; }
    }
    __device__ __host__ T* data() { return data_; }
    __device__ __host__ const T* data() const { return data_; }
    __device__ __host__ T& operator[](index_t i) { return data_[i]; }
    __device__ __host__ index_t size(int i) const { return sizes_[i]; }
    __device__ __host__ index_t stride(int i) const { return strides_[i]; }
};

template<typename T, size_t N> using PackedTensorAccessor32 = PackedTensorAccessor<T, N, int32_t>;
template<typename T, size_t N> using PackedTensorAccessor64 = PackedTensorAccessor<T, N, int64_t>;
}

namespace torch { using namespace at; }
```

**Include path:** `-Iinclude` (where `include/torch/extension.h` lives) BEFORE system paths.

### S98: Lie Algebra GPU Operations

**Problem:** Lie algebra libraries (SO3, SE3, Sim3) use host-only code:
```cpp
template<class Scalar> class SO3 {
    Eigen::Quaternion<Scalar> unit_quaternion_;
public:
    Scalar* data() { return unit_quaternion_.coeffs().data(); }  // No __device__
    SO3 inverse() const { return SO3(unit_quaternion_.conjugate()); }
};
```

**Solution:** Add device qualifiers and use device-compatible implementations:
```cpp
template<typename Scalar>
struct SO3 {
    Scalar data_[4];  // qx, qy, qz, qw - inline storage, no Eigen

    __device__ __host__ SO3() : data_{0, 0, 0, 1} {}
    __device__ __host__ Scalar* data() { return data_; }
    
    __device__ __host__ SO3 inverse() const {
        SO3 result;
        result.data_[0] = -data_[0];  // Conjugate
        result.data_[1] = -data_[1];
        result.data_[2] = -data_[2];
        result.data_[3] = data_[3];
        return result;
    }
};
```

**Key changes:**
- Use inline arrays instead of Eigen types
- Add `__device__ __host__` to all methods
- Replace `std::cos`/`std::sin` with device-compatible versions

### S99: GPU Rasterization Pipelines

**Problem:** Differentiable rendering pipelines have forward/backward passes with state:
```cpp
namespace Rasterizer {
    struct GeometryState { float* depths; int* radii; /* ... */ };
    int forward(..., GeometryState& geom, ...);
    void backward(..., char* geom_buffer, ...);
}
```

**Solution:** Stub the state management and function signatures:
```cpp
struct GeometryState {
    float* depths = nullptr;
    int* internal_radii = nullptr;
    
    static GeometryState fromChunk(char*& chunk, size_t P) {
        return GeometryState();  // Stub returns empty state
    }
};

// Forward declaration with all parameters
int forward(
    std::function<char*(size_t)> geometryBuffer,
    const int P, const float* means3D, /* ... all params ... */
    float* out_color, int* radii, bool debug);
```

**Critical for hipcub:** Include `<hipcub/hipcub.hpp>` BEFORE defining macros like `NUM_CHANNELS`
that conflict with hipcub template parameters.

### S100: Strided 2D Array Accessors

**Problem:** Image kernels use pitch-linear memory access patterns:
```cpp
PtrStepSz<float> image;  // Framework-specific type
float pixel = image(row, col);
```

**Solution:** Generic strided pointer wrapper:
```cpp
template<typename T>
struct PtrStep {
    T* data;
    size_t step;  // Byte stride between rows
    
    __device__ __host__ T* ptr(int y = 0) { 
        return (T*)((char*)data + y * step); 
    }
    __device__ __host__ T& operator()(int y, int x) { 
        return ptr(y)[x]; 
    }
};

template<typename T>
struct PtrStepSz : PtrStep<T> {
    int cols, rows;
    __device__ __host__ int width() const { return cols; }
    __device__ __host__ int height() const { return rows; }
};
```

This pattern works for any framework using row-major pitched memory.

### S101: Conditional Host/Device Qualifiers

**Problem:** Code uses macros that expand to `__host__ __device__` only when a build flag is set:
```cpp
#ifdef BUILD_GPU_MODULE
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

HOST_DEVICE void* GetPtr(int64_t idx);  // Breaks if flag not set
```

**Solution:** Ensure the flag is defined during HIP compilation:
```bash
hipcc -DBUILD_GPU_MODULE -D__HIP_PLATFORM_AMD__ --offload-arch=$GPU_ARCH kernel.hip
```

**Common flags:**
- `-DBUILD_CUDA_MODULE` or `-DBUILD_GPU_MODULE` - enables GPU code paths
- `-D__HIP_PLATFORM_AMD__` - selects HIP implementations over CUDA
- `-DUSE_ROCM` - ROCm-specific paths in some projects

---

## S148: Latent UB in CUDA Source, Surfaced by clang

### The Class

CUDA that has only ever been compiled by **nvcc + gcc** can carry undefined
behaviour nobody has been punished for. hipcc is **clang**, it optimizes
differently, and it is entitled to exploit that UB. The code did not become
wrong in the port; it was always wrong and only now behaves wrongly.

### The Measured Case

fp6_llm's CPU dequantizer builds a stack array holding one packed group:

```cpp
unsigned char Bytes[BIT_WIDTH];                          // 6 entries for FP6
for (int x = 0; x < BIT_WIDTH; x++) Bytes[x] = src[i*BIT_WIDTH + x];
```

and its extractor unconditionally reads `Bytes[ByteOffset + 1]`, even when the
requested value lies entirely inside `Bytes[ByteOffset]`. For the last value of
a group that is `Bytes[6]` — one past the end. The byte never contributes to the
result, so the code looks obviously fine.

| Build | Compiler | Result |
|---|---|---|
| PyTorch extension (`cxx` key) | g++ | benign — correct output |
| standalone `libfp6.so` | clang (hipcc) at `-O3` | **every 8th element returned 0** |

12% of the FP16 *reference* matrix became zeros, so a correct GPU kernel was
compared against a corrupted reference and measured **0.378 relative error**.

The fix is one zero-padded byte, which makes the read in-bounds and preserves
the value exactly:

```cpp
unsigned char Bytes[BIT_WIDTH + 1];
for (int x = 0; x < BIT_WIDTH; x++) Bytes[x] = src[i*BIT_WIDTH + x];
Bytes[BIT_WIDTH] = 0;
```

### The Diagnostic Signature

> The GPU kernel is wrong by a large, suspiciously constant fraction — but a
> narrower bitwise sub-check passes.

That shape points at **the reference**, not the kernel. Two consequences:

1. **Build the narrow bitwise gate** (S154) — a device-vs-host comparison of one
   isolated stage. On fp6_llm that gate localized this in a single run; without
   it the only signal was "the GEMM is 38% wrong", with the entire rewrite as
   suspects.
2. **Run the host helpers under a sanitizer early**, before suspecting the
   kernel:

```bash
g++ -fsanitize=address,undefined -g -O1 -std=c++17 host_helpers_test.cpp && ./a.out
```

Host-side CPU helpers are cheap to instrument because they need no GPU. Do this
on day one of a port rather than on day three of a debugging session.

---

## S150: HIP Header Macro Pollution

### Detection

```
error: expected unqualified-id
   33 |     constexpr int MASK1 = 0x80000000;
      |                   ^
/opt/rocm/include/hip/amd_detail/amd_device_functions.h:338:15: note: expanded from macro 'MASK1'
  338 | #define MASK1 0x00ff00ff
```

`hip/amd_detail/amd_device_functions.h` defines **`MASK1` and `MASK2`** as
object-like macros. Any CUDA source using those spellings as identifiers — a
local `constexpr`, a member, a parameter — stops compiling the moment it
includes the HIP runtime, in device *and* host translation units alike.

### Solution

Rename the local identifiers. This is a pure rename with no semantic content, so
it is safe to apply to shared code that the CUDA build also compiles:

```cpp
// Renamed from MASK1/MASK2: HIP's amd_detail/amd_device_functions.h defines
// both as object-like macros, so those spellings do not survive preprocessing.
// The arithmetic is unchanged.
constexpr int kMask1 = 0x80000000;
constexpr int kMask2 = kMask1 >> (EXPONENT + MANTISSA);
```

Do **not** `#undef` the HIP macros — other HIP headers may depend on them.

On fp6_llm this hit **two separate files**, one device and one host-only,
because the same bit-manipulation idiom appeared in both. When you see it once,
find the rest immediately:

```bash
grep -rnE '\b(MASK1|MASK2)\b' --include='*.cu*' --include='*.h' .
```

The same hazard exists for any short, generic, uppercase identifier.
`note: expanded from macro` in the diagnostic is the tell.

---

## S151: `__restrict__` Placement — nvcc Accepts It, clang Rejects It

### Detection

```
error: restrict requires a pointer or reference ('half' (aka '__half') is invalid)
   82 | void CopyFromGlobalToShared(half __restrict__ (*SharedPTR)[WARP_K + 8], ...
      |                                  ^
error: restrict requires a pointer or reference ('u_int32_t' is invalid)
   57 | void Dequant(u_int32_t __restrict__ Reg[][4], u_int32_t __restrict__ *ptr, ...
```

### The Cause

These spellings qualify the **pointee**, not the pointer:

| Written | Means | clang |
|---|---|---|
| `u_int32_t __restrict__ *p` | pointer to restrict-qualified `u_int32_t` | **rejected** |
| `u_int32_t * __restrict__ p` | restrict-qualified pointer | accepted |
| `half __restrict__ (*p)[N]` | array of restrict-qualified `half` | **rejected** |
| `half (*__restrict__ p)[N]` | restrict pointer to array | accepted |

nvcc accepts all four. The idiom is common in hand-tuned CUDA, where the pointer
form was presumably what the author meant.

### Solution

Move the qualifier after the `*`, or drop it where it was decorating an element
type and therefore meant nothing:

```cpp
// was: u_int32_t __restrict__ *read_RPTR_1bit
u_int32_t* __restrict__ read_RPTR_1bit

// was: half __restrict__ (*SharedPTR)[WARP_K + 8]   -- qualifier was meaningless
half (*SharedPTR)[WARP_K + 8]
```

Both are safe: the first expresses what the author meant, the second removes an
annotation that had no effect on either compiler. Neither changes the CUDA build.

---

## S157: The Port Ships Its Own Vector Operators — `HIP_vector_type` Already Has Them

**Symptom.** Dozens to hundreds of errors of the form:

```
error: use of overloaded operator '/' is ambiguous
       (with operand types 'float2' (aka 'HIP_vector_type<float, 2>') and 'float2')
note: candidate function  /opt/rocm/.../amd_hip_vector_types.h:408
note: candidate function  <the port's own helper-math header>
```

**Cause.** Many CUDA projects carry a helper-math header defining `operator+ - * /`
for `float2/float3/float4/int2/...` because CUDA does not supply them. Under HIP those
types *are* `HIP_vector_type`, which supplies the same operators as hidden friends. Both
candidates are equally good, so every arithmetic expression on a vector type becomes
ambiguous. nvcc has no such built-ins, which is exactly why the CUDA original compiles
and the port does not — the port is not wrong, the two languages differ.

**Fix.** Guard *only* the arithmetic operator definitions, keeping the helpers HIP does
not provide:

```cpp
#if !defined(__HIPCC__)
// negate / add / subtract / multiply / divide for every vector width
...
#endif  // !__HIPCC__
// min/max/lerp/clamp/dot/length/normalize/floor/frac/... stay for BOTH backends
```

Guarding the whole header is the common mistake: `dot`, `length`, `normalize`, `clamp`
and friends are *not* on `HIP_vector_type` and their absence produces a second, more
confusing error wave.

**Scale.** `ohm` `cutil_math.h` — instantiated per type via a `_VECTOR_OPS(T)` macro.
`nerfacc` `utils_math.hip.hpp` — 155 operator definitions across lines 263–1055,
cleanly separated into `negate`/`addition`/`subtract`/`multiply`/`divide` sections that
end right before the `min` section, so the guard is one `#if`/`#endif` pair.

`cuRobo` `kernels/third_party/helper_math.h` — 155 operator definitions, and notably the
ambiguity fires *inside the header's own code* (`smoothstep` at line 1437 cannot evaluate
`(x - a) / (b - a)`), not only at the port's call sites. The definitions were contiguous
there, so one `#if`/`#endif` pair covered all 155.

Previously noted only in passing in `pytorch-rocm-extension-build.md` and
`advanced-build-patterns.md` ("budget for those separately"). THREE independent libraries
hit it with the same root cause and the same fix, so it is a first-class pattern.

---

## S158: Incomplete hipify — Surviving `cuda*` Symbols and Un-hipified Twin Files

hipify can leave a port that looks converted and is not. Two distinct shapes, both found
in shipped ports, neither visible until you try to build:

**(a) A surviving `::cuda*` symbol.** `ohm`'s `cutil_decl.h` still called
`::cudaOccupancyMaxPotentialBlockSizeVariableSMem` inside an otherwise-hipified header.
Repoint to `::hipOccupancyMaxPotentialBlockSizeVariableSMem`.

**(b) An un-hipified twin file.** `nerfacc` ships both `utils_hip.hip.hpp` and
`utils_cuda.hip.hpp`. They are byte-identical except:

```diff
-#include <c10/cuda/CUDAGuard.h>      // utils_cuda.hip.hpp  -- NOT hipified
-#include <ATen/cuda/Exceptions.h>
+#include <c10/hip/HIPGuard.h>        // utils_hip.hip.hpp   -- the real one
+#include <ATen/hip/Exceptions.h>
```

The `.hip.hpp` extension makes the stale copy look converted. Pulling both chains into
one TU redefines `C10_CUDA_DSA_ASSERTION_COUNT`:

```
error: redefinition of 'constexpr int C10_CUDA_DSA_ASSERTION_COUNT()'
```

The fix is to point consumers at the hipified twin, **not** to add a stub header for the
missing CUDA-named file — a stub silences the symptom and leaves two divergent copies.

**Audit after every hipify run:**

```bash
grep -rn 'c10/cuda\|ATen/cuda\|::cuda[A-Z]\|cuda_runtime\|<cuda' hip_src/
# then look for near-duplicate basenames: foo_cuda.* beside foo_hip.*
for f in hip_src/*; do b=$(basename "$f"); echo "${b//cuda/hip}"; done | sort | uniq -d
```

---

## S159: The Port Rewrote Its Own Include Paths Into a Tree That Does Not Exist

**Symptom.** Every translation unit fails on its first `#include`:

```
fatal error: '../../hip/csrc/include/utils_hip.hip.hpp' file not found
```

**Cause.** The port was generated against a different directory layout than the one
committed. `nerfacc`'s five TUs all reference `../../hip/csrc/include/...`, which resolves
outside the library and does not exist; the headers sit beside the sources in `hip_src/`.
The CUDA originals use the correct `include/...` form, so the breakage was introduced by
the port, not inherited.

**Why it survives review.** Nothing in the repository builds the library, so nobody
notices — and in this case the README published benchmark numbers for a port that had
never compiled.

**Fix.** Rewrite to the committed layout (`#include "utils_hip.hip.hpp"` with `-Ihip_src`).
Prefer this over `-I` gymnastics that make a wrong path resolve.

**Guard.** Compile every TU standalone immediately after hipify, before any other work:

```bash
for f in hip_src/*.hip; do
    hipcc --offload-arch=$GPU -Ihip_src -fsyntax-only "$f" || echo "FAILS: $f"
done
```

Cheap, and it separates "the port is incomplete" from "my build flags are wrong" — which
are otherwise easy to confuse for a day.

---

## S163: Verifying an NVIDIA/an embedded NVIDIA platform Build Without NVIDIA Hardware

nvcc cross-compiles for a target architecture with **no GPU and no driver present**, so a
an embedded NVIDIA reference box (`the NVIDIA baseline`) build can be verified on an x86 CI box:

```bash
docker run --rm -v $PWD:/w -w /w nvidia/cuda:12.6.3-devel-ubuntu24.04 bash -c '
  nvcc -O3 -std=c++17 -arch=the NVIDIA baseline --expt-relaxed-constexpr -x cu harness.cpp -o harness
  cuobjdump -sass harness | grep -m1 -o "sm_[0-9]*"'      # -> the NVIDIA baseline
```

`cuobjdump -sass` is the NVIDIA counterpart of S62(b): it proves SASS for the requested
architecture is actually present, rather than trusting that the compile succeeded.

**`--expt-relaxed-constexpr`.** Device code calling `std::plus`, `std::get` or any other
constexpr host function fails without it:

```
error: calling a constexpr __host__ function("get") from a __global__ function
       is not allowed. The experimental flag '--expt-relaxed-constexpr' can be used...
```

Check the project's own build first rather than reaching for the flag — `nerfacc`'s
`setup.py:77` already passes it, which confirms it is the intended configuration and not a
workaround.

**The limit, and state it explicitly.** On an x86 host nvcc emits `the NVIDIA baseline` *device* code
inside an **x86-64 host binary** (`readelf -h` confirms). That proves the *sources build
for the target*; it does **not** produce a runnable the NVIDIA baseline binary, which is aarch64 and must
be built on the device or with a `cuda-cross-aarch64` toolchain. And it executes nothing:
no timing, no numerics. Record a build verification as a build verification.

---

## Proactive Fix Script v2 (S67–S89, S97–S101)

Full script covering all automation patterns — see `reference/proactive-fixes.md` for the complete `proactive_fixes_v2.sh`.

---

## S164: PyTorch's `c10/cuda` Headers Are Not hipify-perl's To Translate

**Symptom.** A torch-extension port whose kernels converted cleanly fails in every single
translation unit:

```
torch/include/c10/cuda/CUDAStream.h:4:10: fatal error: 'cuda_runtime_api.h' file not found
```

**Cause.** ROCm PyTorch ships **both** `c10/hip/` (real, usable) and `c10/cuda/` (the
unported CUDA originals, which `#include <cuda_runtime_api.h>`). hipify-perl knows the HIP
runtime API but not torch's own CUDA→HIP mapping, so it leaves `#include <c10/cuda/CUDAStream.h>`
and `at::cuda::getCurrentCUDAStream()` untouched and they resolve to the unusable copies.
`torch.utils.cpp_extension` normally applies torch's *own* hipify pass, which is where these
mappings live — a port that ships pre-converted `.hip` files never gets that pass.

**Fix.** Apply torch's mappings by hand:

| CUDA spelling | ROCm PyTorch spelling |
|---|---|
| `#include <c10/cuda/CUDAStream.h>` | `#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>` |
| `#include <c10/cuda/CUDAGuard.h>` | `#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>` |
| `at::cuda::getCurrentCUDAStream()` | `at::hip::getCurrentHIPStreamMasqueradingAsCUDA()` |
| `at::cuda::OptionalCUDAGuard` | `at::hip::OptionalHIPGuardMasqueradingAsCUDA` |

Prefer the *MasqueradingAsCUDA* forms over raw `c10::hip::getCurrentHIPStream()`. Both
compile, but the masquerading one returns the stream torch's CUDA-compatible layer is
actually using, which is what the original call meant. Verify by compiling a two-line probe
before rewriting hundreds of call sites.

Build flags matter too — `cpp_extension` passes `-D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1
-DHIPBLAS_V2 -fPIC` plus `-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1`;
without them the same headers fail differently. `Python.h` needs
`-I$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["include"])')`.

**Scale.** `cuRobo`: all 8 TUs of the old port and all 6 kernel-launch TUs of the re-port,
20 `at::cuda::getCurrentCUDAStream()` call sites. Took the port from 0/8 to 5/8 compiling in
one edit.

---

## S165: hipify Rewrites a Path-Qualified Include of a *Vendored* File

**Symptom.**

```
fatal error: 'third_party/hip/hip_vector_types.h' file not found
```

A path that never existed, in a project that has no `third_party/hip/` directory.

**Cause.** hipify-perl carries a blanket rename of `helper_math.h` →
`hip/hip_vector_types.h` (CUDA-samples' helper_math.h is roughly HIP's vector types). It
applies that rename to **any** include ending in `helper_math.h`, including a project's own
vendored copy — and keeps the original directory prefix, splicing the two into a path that
resolves to nothing. The vendored file is sitting right there in the tree, already hipified.

**Fix.** Restore the reference to the vendored file:

```bash
grep -rl 'third_party/hip/hip_vector_types.h' . | xargs sed -i \
  's|#include "third_party/hip/hip_vector_types.h"|#include "third_party/helper_math.h"|'
```

More generally: after hipify, grep for includes of paths that do not exist on disk. Any
rename that *moves* an include into a vendored directory is suspect.

**Scale.** `cuRobo`: 14 headers. Blocked all 6 kernel TUs.

---

## S166: Spaced Triple-Chevrons — nvcc Tokenizes `<< <`, clang Does Not

**Symptom.** `error: expected expression` pointing at what is obviously a kernel launch.

**Cause.** Some CUDA sources (often after an auto-formatter) write the launch as
`kernel << < grid, block, smem, stream >> > (args)`. nvcc's parser tolerates the spacing;
clang — and therefore hipcc — requires the exact `<<<` and `>>>` tokens. **This is in the
original CUDA, not something hipify did**, so it is easy to misattribute.

**Fix.** `sed -i 's|<< <|<<<|g; s|>> >|>>>|g'` over the converted TUs, then confirm the
count went to zero.

**Scale.** `cuRobo`: 12 of 21 launches in the committed CUDA were spaced this way.

Belongs to the clang-vs-nvcc source-hazard family with S148, S150 and S151.

---

## S167: `std::declval` Is `__host__`-Only — nvcc Allows It in Unevaluated Device Code

**Symptom.**

```
error: no matching function for call to 'declval'
note: candidate function not viable: call to __host__ function from __device__ function
```

on a line like `using T = decltype(std::declval<A>() * std::declval<B>());` inside device code.

**Cause.** libstdc++ declares `std::declval` as a plain `__host__` function. nvcc permits a
host call to appear in an **unevaluated** operand (`decltype`, `sizeof`) within device code;
clang applies the host/device check before noticing the operand is unevaluated, and rejects it.

**Fix.** A declared-but-never-defined `__host__ __device__` stand-in carrying the same
contract:

```cpp
template<typename T> __host__ __device__ T &&declval() noexcept;   // never defined
```

An ODR-use fails to link, which is the intended guard rail — the same one `std::declval` has.
Substitute it only in headers that device code includes; leave host-only translation units alone.

**Scale.** `cv_cuda`: `OpBrightnessContrast.hip` and `cuda_tools/MathOps.hpp`.

---

## S168: HIP Rejects `__shared__` For Types That Are Not Trivially Default-Constructible

**Symptom.** `error: initialization is not supported for __shared__ variables` on a
declaration with no initializer in sight:

```cpp
__shared__ CollisionPair block_reduce_shared_data[32];
```

**Cause.** The type has a *user-provided* default constructor, so declaring it implies
running that constructor. CUDA simply leaves `__shared__` storage uninitialized; HIP refuses.
Hits both project structs with a `Foo() : x(0) {}` and HIP's own `HIP_vector_type` (so
`__shared__ float2 v;` can trip it where CUDA's POD `float2` would not).

**Fix.** Reserve raw aligned LDS and bind a reference — same object, same address, no
implicit construction:

```cpp
__shared__ __align__(alignof(T)) char name##_lds[sizeof(T)];
T &name = *reinterpret_cast<T *>(name##_lds);
// array form:
__shared__ __align__(alignof(T)) char arr_lds[sizeof(T) * N];
T (&arr)[N] = *reinterpret_cast<T (*)[N]>(arr_lds);
```

Only valid when the block fully writes the storage before reading it — check, do not assume.
A macro helps if there are many; note a naive `#define M(name, T)` breaks on types containing
commas, so put the type in a variadic tail.

**Scale.** `cv_cuda` `OpFindHomography.hip`: 12 declarations. `cuRobo`
`self_collision_kernel.cuh`: 3 (at two indentation levels).

---

## S169: HIP's Vector Types and `dim3` Have *Explicit* Constructors

**Symptom.** `error: chosen constructor is explicit in copy-initialization`, or
`no matching constructor for initialization of 'dim3'`, on code CUDA accepts:

```cpp
work_type acc = {0};                       // uchar3 etc.
return {{{numPartials, 1, numSamples}}, true};   // a dim3 inside an aggregate
static constexpr OutType init = {cuda::TypeTraits<OutType>::max};
```

**Cause.** CUDA's `uchar3`/`float4`/`dim3` are plain aggregates, so brace init is aggregate
initialization. HIP's are real classes whose single-argument constructor is `explicit`, which
copy-list-initialization may not select. `dim3` additionally stops being an aggregate, so one
brace level that CUDA needed is now one too many.

**Fix.** Direct-list-initialize instead — explicit constructors are allowed there:

```cpp
work_type acc = work_type{0};
return {dim3(numPartials, 1, numSamples), true};
static constexpr OutType init = OutType{cuda::TypeTraits<OutType>::max};
// assignment form, when the type is only available as an expression:
x = std::decay_t<decltype(x)>{value};
```

**Scale.** `cv_cuda`: 7 sites in `resize_var_shape.hip`, 3 in `OpMinMaxLoc.hip`, 2 `dim3`
sites in `OpAdjustContrast.hip`.

---

## S170: hipify Drops the Directory From ROCm Library Headers

**Symptom.** `fatal error: 'hipblas.h' file not found` — and the file plainly exists.

**Cause.** hipify maps `<cublas_v2.h>` → `<hipblas.h>`, but ROCm installs it at
`/opt/rocm/include/hipblas/hipblas.h`. Same for `hipsolver`, and the rest of the
`hip<lib>/hip<lib>.h` family. Fixing one often just reveals the next.

**Fix.** `#include <hipblas/hipblas.h>`, `#include <hipsolver/hipsolver.h>`, etc. Check
`ls -d /opt/rocm/include/*solver* /opt/rocm/include/*blas*` before assuming a library is
missing — the "absent" header is usually one directory down. Related to S149, which covers
the *enum value* half of hipify's library-call gaps.

**Scale.** `cv_cuda` `OpFindHomography.hpp`: both, one after the other.

---

## S171: HIP's Builtin Index Variables Are Opaque Types, Not Vector Types

**Symptom.** A library's own vector helpers reject `threadIdx`:

```
static assertion failed: 'HasEnoughComponents<__hip_builtin_threadIdx_t, 2>'
error: implicit instantiation of undefined template 'TypeTraits<__hip_builtin_threadIdx_t>'
```

**Cause.** In CUDA `threadIdx`/`blockIdx`/`blockDim` are `uint3`/`dim3` and flow straight
into anything taking a vector type. In HIP they are distinct opaque types
(`__hip_builtin_threadIdx_t`, ...) that convert to `dim3` and expose `.x/.y/.z`, but are
*not* vector types and have no traits specialisations.

**Fix.** Materialise a real vector at the call site:

```cpp
cuda::DropCast<2>(make_uint3(threadIdx.x, threadIdx.y, threadIdx.z))
```

Note that *arithmetic* on them often already works — `blockIdx * blockDim + threadIdx`
compiles if the port supplies operators returning `uint3` — so only the **bare** uses break,
which makes them easy to miss. Specialising the library's traits for the builtin types is
tempting but fragile: the components are proxy objects, not plain `unsigned`.

**Scale.** `cv_cuda` `OpLabel.hip`: 2 sites, both bare `threadIdx`.

---

## S172: HIP's Vector Operators Narrow the Scalar — Silent Wrong Results

**Symptom.** None at compile time, unless the library happens to assert. A port produces
plausible-but-wrong numbers.

**Cause.** HIP defines `operator*(HIP_vector_type<T,n>, U)` to convert the scalar operand
**down to T**, so `double * uchar1` yields `uchar1`, not a promoted type. CUDA libraries that
rely on their own promoting operators (CV-CUDA's `MathOps.hpp`) get HIP's narrowing one
instead, and every intermediate truncates.

**Fix.** Supply non-template overloads for the real×integral combinations — an exact
non-template match outranks any template specialisation — and generate them for **both**
`float` *and* `double` against every integral element type, in vector⊗vector and
vector⊗scalar forms. Covering only `float` leaves the `double` paths silently narrowing.

**How it was caught, and the lesson.** `OpBrightnessContrast.hip` has
`static_assert(is_same_v<BI, GetArgType<SrcBT, DstBT>>)`. Without that assert the truncation
would have shipped. After a port, grep for the library's own `static_assert`s on type
promotion and make sure they are actually instantiated.

**Scale.** `cv_cuda`: the generated header needed 2,950 operator overloads to close it.

See also S157 (the ambiguity half of the same problem) — there is no
`__HIP_NO_VECTOR_OPERATORS__` escape hatch, unlike the half-precision equivalents.

---

## S173: HIP-CPU Hardcodes `warpSize` to 64 — It Cannot Model a wave32 Target

HIP-CPU (the header-only HIP-on-CPU implementation) is an attractive way to get a
second backend for a benchmark or test suite: same kernel source, no GPU needed. But it
defines `warpSize` as a **compile-time constant 64**, with no way to override it. If
your GPU target is wave32 (gfx11xx, **wave32**), the CPU build is then executing a
*different* kernel to the one you ship.

This is not a tolerance problem. Any kernel whose per-warp scratch is sized by
`blockDim / warpSize` is now sized wrong, and the failure is **out-of-bounds shared
memory**, not a small numerical delta.

**The shape of it.** From cuRobo's `self_collision_kernel.cuh`:

```cpp
// correct on the AMD target: blockDim <= 1024, warpSize == 32, so at most 32 warps
__shared__ CollisionPair block_reduce_shared_data[32];
...
block_reduce_shared_data[threadIdx.x / warpSize] = my_max;   // write: fine either way
__syncthreads();
if (threadIdx.x < warpSize)                                   // read: 64 lanes under HIP-CPU
    my_max = block_reduce_shared_data[threadIdx.x];           // lanes 32..63 run off the end
```

The write is safe under both wave sizes (a *larger* warpSize means *fewer* warps). It is
the **final-warp read-back** that overruns, because the guard is `threadIdx.x < warpSize`
and that is now 64 against a 32-element array.

**How it presents.** Rarely as a clean segfault. In practice:

```
Fatal glibc error: malloc.c:4376 (_int_malloc): assertion failed: (unsigned long) (size) >= (unsigned long) (nb)
```

— heap corruption, because HIP-CPU backs `__shared__` with ordinary heap/TLS storage
rather than a hardware LDS aperture with its own bounds. Sibling kernels in the same
suite just abort with SIGSEGV and no message. Expect to debug a *memory allocator*
failure whose real cause is a wave-size constant three layers away.

**What to do.**

1. **Do not silently treat the CPU backend as a reference for wave32 kernels.** It is a
   portability smoke test and a rough performance datum, not an oracle.
2. **Partition your suite.** Kernels with no cross-lane communication (elementwise,
   plain `__syncthreads()` block reductions, gather/scatter) are directly comparable;
   kernels using `__shfl_*`, `__syncwarp`, ballot, or `blockDim/warpSize` scratch are
   not. Say which is which wherever you publish the numbers.
3. **Exclude, with the reason recorded in the build/run scripts**, the harnesses that
   cannot work. A `continue` with a comment pointing at this pattern beats a mysterious
   core dump in CI.
4. If you need warp-level kernels on CPU, the scratch array has to be sized
   `[1024 / warpSize]` (or any expression in `warpSize`) rather than a literal `32` —
   but note that changes the shipped GPU source for the benefit of the emulator, so weigh
   it against simply excluding the kernel.

**Measured consequence.** In the cuRobo kernel suite, 24 benchmark cases ran on
The AMD target; only 14 could run under HIP-CPU. Of the 10 that could not, 4 were excluded up
front (warp-cooperative kinematics, which additionally crashed g++ itself with an
internal "Floating point exception") and 6 aborted at run time from exactly this
overrun. None of the 10 is a defect in the HIP port — all 10 run correctly on the GPU.

See also S147 (wave32 wave size is a build choice, and why no macro reports it) and S67
(the wave64-side wave64 reduction trap, which is the mirror image of this problem).

---

## S174: `__HIP_PLATFORM_AMD__` Is Not a Command-Line Define

**Symptom.** A compatibility header guarded on `__HIP_PLATFORM_AMD__` silently takes
the wrong branch. No error — the mapping simply does not happen, and the failure
surfaces much later as `unknown type name 'cudaStream_t'` in an unrelated file.

**Cause.** `__HIP_PLATFORM_AMD__` is defined by `<hip/hip_runtime.h>`, not by the
`hipcc` driver. A header that tests it *before* including that header tests an
undefined macro, which the preprocessor evaluates as 0.

This bites hardest in a **force-included** header (`-include foo.h`), because that
header is the very first thing the translation unit sees — nothing has included
`hip_runtime.h` yet.

**Fix.** Include first, then test:

```c++
// cuda_to_hip.h -- force-included via -include
#include <hip/hip_runtime.h>          // MUST come first: defines __HIP_PLATFORM_AMD__

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_CPU_RT__)
  #define cudaStream_t      hipStream_t
  // ...
#endif
```

The same ordering rule applies to anything else from that header used at file scope —
`warpSize` as a default argument fails with `'warpSize' was not declared in this scope`
for exactly this reason.

*Seen in: Open3D.*

---

## S175: hipcc Defines Neither `__CUDACC__` Nor `__CUDA_ARCH__`

**Symptom.** Device-side code inside `#ifdef __CUDACC__` or `#if defined(__CUDA_ARCH__)`
vanishes under `hipcc`. The file compiles; the functionality is gone.

**Cause.** `hipcc` uses `__HIPCC__` and `__HIP_DEVICE_COMPILE__`. Upstream CUDA
libraries guard device code with the NVIDIA spellings, so a mechanical hipify leaves
large regions unreachable.

**Fix.** Widen the guards across the tree:

```c++
#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
```

Open3D needed this in **112** places. Two cautions:

1. **Re-run the widening after adding any file.** A pass done before a later file is
   added leaves that file broken in a way that looks unrelated.
2. **Widening can re-enable code you do not want.** `__CUDA_ARCH__` guards are
   frequently used for *version* checks, not just presence checks. Open3D's
   legacy `atomicAdd(double*)` fallback sits behind `__CUDA_ARCH__ < 600`;
   widening the guard enabled a software CAS implementation of a function HIP already
   provides natively. Exclude those explicitly:

```c++
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600 && !defined(__HIP_DEVICE_COMPILE__)
```

**Audit after widening:** grep the newly-enabled regions for `atomicAdd`, `__shfl`, and
anything else HIP supplies natively, before trusting the build.

*Seen in: Open3D.*

---

## S176: clang Enforces Target-Attribute Matching on Explicit Instantiation; nvcc Does Not

**Symptom.** An explicit template instantiation that nvcc accepts is rejected by
`hipcc` with a mismatch between the declaration's `__host__`/`__device__` attributes and
the definition's.

**Cause.** nvcc is permissive about target attributes at the point of explicit
instantiation; clang treats them as part of the signature that must match.

**Fix.** Make the attributes on the explicit instantiation identical to those on the
template definition. Where the library generates instantiations through a macro, the
macro is the place to fix it — otherwise the correction has to be repeated per type.

Related: `hipcc` also **parses `__device__` function bodies during the host pass**,
which nvcc does not. Code that is only valid for a device target — inline asm,
device-only intrinsics, `__shared__` declarations — must therefore be guarded with
`__HIP_DEVICE_COMPILE__` rather than left to be skipped.

*Seen in: Open3D.*

---

## S177: HIP's Warp Primitives Take 64-Bit Masks and Trap on a Wrong One

**Symptom.** A `static_assert` failure on a `__ballot_sync`/`__any_sync` call that was
valid CUDA, or — worse — a `__builtin_trap()` at run time.

**Cause.** CUDA's warp primitives take a 32-bit `unsigned` mask. HIP's take 64-bit, and
`static_assert` on the argument type. Beyond that, HIP's `__ballot_sync` additionally
asserts that the supplied mask equals the set of currently active lanes;
`__hip_assert` is a `__builtin_trap()`, so a mismatch is an immediate abort rather than
a wrong answer.

**Fix.** Cast at each call site:

```c++
__ballot_sync((unsigned long long)mask, pred);
```

**Do not fix it with a global macro.** Defining `__ballot_sync` and friends as macros in
a force-included header leaks the redefinition into rocPRIM and hipCUB, whose own
internal calls then fail to compile — in Open3D this dropped the build from 33 TUs to 9.
Per-call-site casts are more typing and are the only version that works.

Keeping HIP's *checked* primitives is usually the right call despite the trap: a loud
abort beats the silent hang that an incorrect mask produces on hardware.

*Seen in: Open3D, nvdiffrast.*

---

## S178: Re-Port Rather Than Patch When the Committed HIP Has Drifted

**Symptom.** A port tree that no longer corresponds to any upstream revision: duplicate
`.cu` files beside their `.hip` translations, orphaned headers nothing includes, and
hand-edits whose rationale is lost.

**Cause.** Incremental patching over several generations, with no recorded basis commit.

**Fix.** Regenerate from the pinned snapshot rather than continuing to patch. Open3D's
re-port removed **70 duplicate `.cu` files** and **33 orphaned `.hpp` headers**, leaving
660, and in doing so surfaced a genuine wave-size bug (`kWarpSize` hardcoded to 64 on a
wave32 target — see S173) that the drifted tree had been carrying.

Make the result auditable:

- Record the basis commit in `port_patches/upstream.commit`, and mark it **VERIFIED**
  (the snapshot was diffed against it) rather than **RECONSTRUCTED** (inferred).
- Keep the delta mechanical and countable: "verbatim upstream except 112 widened guards
  plus ten arch-specific files" is checkable; "various fixes" is not.
- Confirm kernel parity against the CUDA side before and after (S62 / `count_kernels.sh`).

*Seen in: Open3D, cuRobo.*

---

## S181: `__ldcs` / `__stcs` — hipify Drops Them Silently, and Miscompiles One Form

**Symptom.** Two distinct failures from the same CUDA construct.

1. Silent: the ported kernel moves roughly twice the bytes of the original, with
   no diagnostic and correct results.
2. Loud but late: a kernel that compiles cleanly produces garbage.

**Cause.** CUDA's streaming cache hints — `__ldcs(p)` (load, evict-first) and
`__stcs(p, v)` (store, evict-first) — have no name-for-name HIP spelling, and
hipify handles them badly.

The miscompile is the one to know about. hipify rewrote

```cuda
__ldcs(x + c)        // load from (x + c)
```

to

```cpp
(*x + c)             // load from x, then add c to the VALUE
```

in **three** llm.c kernels. Same token count, compiles clean, silently wrong.

**Fix.** ROCm *does* have an equivalent, and a port in this repository asserted
in a source comment that it does not:

> *"ROCm has no equivalent, so the port uses plain loads and stores; the hint is
> an optimization, not a semantic."*

That is wrong. The builtins are:

```cpp
// CUDA                      // HIP / ROCm
T v = __ldcs(p);             T v = __builtin_nontemporal_load(p);
__stcs(p, v);                __builtin_nontemporal_store(v, p);
                             //  ^ note the argument order is REVERSED
```

They emit the non-temporal cache-bypass bits. Worth real time in fp6_llm, where marking
the single-use weight stream non-temporal stopped it evicting the re-read
activation tile (S180 remedy (b)).

Post-hipify audit, both halves:

```bash
# the miscompile: a pointer-arithmetic ldcs turned into value arithmetic
grep -rnE '\(\s*\*[A-Za-z_][A-Za-z0-9_]*\s*\+' --include=*.hip --include=*.h .
# the silent drop: hints present in the CUDA source, absent from the port
grep -rc '__ldcs\|__stcs' original-snapshot/ hip_src/
```

**What the hints are and are not.** They are a *performance* hint, so dropping
them is not a correctness defect — but S180's llm.c `memtwin` ablation carries no
hints on **either** platform and already shows the full 44%-vs-97% split. The
hints are a band-aid upstream applied over the same underlying problem; adding
them back does not substitute for fixing the reuse distance.

**Scope.** Measured on the AMD target / the ROCm release under test. The miscompile was observed with
the hipify-perl shipped in `rocm/dev-ubuntu-24.04:latest`; check your own
version rather than assuming the form.

*Seen in: llm.c (the miscompile, in three kernels), fp6_llm (the remedy).*
