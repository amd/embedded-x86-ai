<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Troubleshooting

Common errors and fixes for CUDA to HIP conversion.

> **This file is the canonical error table.** `SKILL.md` ("Quick Reference") and
> `walkthroughs/cuda-to-hip-porting.md` ("Troubleshooting") each carry a short
> excerpt for readers already in those documents. When a row changes, change it
> here first, then update those excerpts — they are deliberately partial, and
> nothing enforces that they agree.

---

## Common Issue Quick Reference Table

| Error | Likely Cause | Quick Fix | Skill |
|-------|--------------|-----------|-------|
| "operation not supported" at specific line | Deprecated API | Check line number, comment out call | S33 |
| Timeout/hang on atomics sample | System-wide atomics on APU | Use device atomics + fence | S35 |
| Wrong numerical results (large errors) | Wave size hardcoded to 32 | Use warpSize variable | S39 |
| "invalid argument" on cubemap | hipArrayCubemap not supported | Use hipArrayLayered | S36 |
| Different error code than expected | HIP codes differ from CUDA | Accept functional behavior | S34 |
| Memory aperture violation | Placement new on shared mem | Use static shared memory | S37 |
| undeclared identifier 'checkCudaErrors' | Missing hip_helper.h | Add `#include <hip_helper.h>` | S40 |
| GL/gl.h: No such file or directory | Graphics interop | Not portable to Linux ROCm | S41 |
| nvrtc* functions undefined | NVRTC runtime compilation | Port to HIPRTC | S42 |
| npp* functions undefined | NPP library | Use MIVisionX/rocAL | S43 |
| wmma::* or nvcuda::wmma undefined | WMMA/Tensor Cores | Expert rewrite to rocWMMA | S44 |
| cuda/tile header not found | CUDA Tile API | Manual implementation needed | S45 |
| hipMallocMipmappedArray "operation not supported" | Mipmapped arrays unimplemented on ROCm | Per-level plain arrays + software LOD blend | S95 |
| `Permission denied` opening `/dev/kfd` under `--user` | `--group-add video` does not cover the `render` group that owns the device | Add `--group-add "$(getent group render \| cut -d: -f3)"` — numeric, resolved on the HOST | S114 |
| `rocminfo` empty / no GPU, but `amdgpu-arch` prints an arch | `amdgpu-arch` reports the arch without opening the device, so it passes when access is broken | Gate on `rocminfo`; see docker-setup.md "Arch Detection" | — |
| Warp reductions/masks wrong on wave32 despite `__GFX11__` guards | Built with `-mwavefrontsize64`; no macro reports it and `hipDeviceProp_t.warpSize` still says 32 | Define a build macro beside the flag; check device-side `warpSize` at runtime | S147 |
| `amdgpu-arch: executable file not found in $PATH` | Not on `PATH` in any `rocm/dev-ubuntu-24.04` image | Use `rocminfo \| grep -m1 -oE "gfx[0-9a-f]+"`, or `/opt/rocm/llvm/bin/amdgpu-arch` | — |
| Invalid operands to shift/mask on a texture handle | hipTextureObject_t is an opaque pointer | Round-trip through `uintptr_t` | S69 |
| "Test PASSED" but output is visibly wrong | Float compare on RGBA data measures the alpha byte, not similarity | Compare channels with `sdkCompareRGBA` | S96 |
| Golden image compare fails on a port that looks correct | Same cause — the float compare also gives false *failures* | Re-check with `sdkCompareRGBA` before debugging | S96 |
| Golden image mismatch, bimodal per-region error | Possibly a libc `rand()` difference — rule out real defects first | Identify the generator empirically, then match it | S96 |

---

## Rewrite Path (S121–S147)

Errors specific to architecture-specific kernel libraries that hipify cannot
translate. These were previously only in `SKILL.md`'s quick reference and the
walkthrough; they belong here too.

| Error | Likely Cause | Quick Fix | Skill |
|-------|--------------|-----------|-------|
| hipify output is empty or nonsense for a `.cu` file | Arch-specific source (CUTLASS/CuTe/TMA) | Triage first, then rewrite against a specification | S121 |
| `local memory (NNNNN) exceeds limit (65536)` | Over the gfx11 64 KB LDS cap | Restructure the layout; `static_assert` the LDS struct | S124 |
| `ScratchSize [bytes/lane]` non-zero in a hot kernel | VGPR spills | Unroll less; keep vectors in registers, not local arrays | S126 |
| Output all NaN on the **first** hardware run after collapsing warp specialization | Block size changed; `if (tid < N)` bulk loads now skip rows | Stride by the block-size constant | S123 |
| Results wrong only for the last tile / last sequence | TMA clamped out-of-bounds reads; plain loads do not | Predicate the tile tail explicitly | S122 |
| `no viable conversion` / `invalid operands` from inside rocWMMA headers | torch suppresses the `__half` operators rocWMMA needs | Add `-U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__` | S140 |
| `clang++: error: unknown argument: '--ftz=true'` (or `--fmad`, `--prec-div`, `--generate-line-info`) | A third-party `setup.py` feeds nvcc-only flags to `hipcc` | Branch the flag list on `torch.version.hip` | S146 |
| `RuntimeError: No <project> kernel backend available!` | Backend is CUDA-only, or failed to compile | Read the real compiler error before the setuptools noise | S146 |
| `hipErrorNoBinaryForGpu` at launch | Built without `--offload-arch` for this GPU | Detect the arch and pass it; see the GPU-less fallback | S141 |
| `setup.py` built the NVIDIA branch on a ROCm box | Build isolation hid the ROCm torch | Always `pip install --no-build-isolation` | S140 |
| Segfault in the first `hipMalloc` inside a container | HIP code-object cache writes failing on a full overlay | `--tmpfs /tmp:exec,size=8g` | S144 |
| `torch.equal` vs the reference passes on CUDA, fails on ROCm | No `tanh` instruction; unspecified WMMA accumulation order | Move to an RMS bar with an fp64 oracle — do not assume the port is broken | S134–S138 |
| Wrong numerical results on wave32 | S67/S84 wave64 advice does **not** apply at wave32 | Check numerics, not warp size; see when S67/S84 are out of scope | S133 |
| Warp reductions wrong despite `__GFX11__` guards | Built `-mwavefrontsize64`; no macro reports the active width | Define a build macro beside the flag; check device-side `warpSize` | S147 |
| `expected unqualified-id`, with `note: expanded from macro 'MASK1'` | HIP's `amd_device_functions.h` defines `MASK1`/`MASK2` as object-like macros | Rename the local identifiers; do not `#undef` the HIP ones | S150 |
| `restrict requires a pointer or reference ('half' is invalid)` | `__restrict__` placed before the `*`, qualifying the pointee — nvcc accepts, clang does not | `T* __restrict__ p`, or drop it where it decorated an element type | S151 |
| `'hipblas.h' file not found` after a warning-free hipify run | hipify emits the flat include; ROCm ships it under a directory | `#include <hipblas/hipblas.h>` | S149 |
| `no matching function for call to 'hipblasGemmEx'` | cuBLAS types the compute-type argument as a *data* type; hipBLAS has a separate `hipblasComputeType_t` | `HIPBLAS_COMPUTE_32F`, in the compute-type position only | S149 |
| **Runtime** `HIPBLAS_STATUS_INVALID_ENUM` (10) from a call that compiled cleanly | hipify translated the `cublasGemmAlgo_t` *type* but not its *value*; `hipblasGemmAlgo_t` has one valid member | `HIPBLAS_GEMM_DEFAULT` (== 160) | S149 |
| GPU result wrong by a large, constant-ish fraction, but a narrower bitwise check passes | Suspect the **reference**, not the kernel: latent UB in a host helper that g++ tolerated and clang exploited | Sanitize the host helpers; add a narrow bitwise gate | S148, S154 |
| A test suite that passes on ROCm fails en masse on NVIDIA | Exactness keyed on the backend, or a tolerance calibrated on one vendor | Make exactness a property of the gate; calibrate on both backends | S154, S155 |
| An A/B benchmark says the change made things *slower* by an implausible factor | Contended or clock-ramping GPU — on an APU, the default condition | Carry a build-independent control; min-over-rounds; warm per shape | S156 |

---

## Environment Issues

| Error | Cause | Fix |
|-------|-------|-----|
| `hip/hip_runtime.h not found` | Outside ROCm container | Run inside container, check `/opt/rocm/include` |
| `hipcc: not found` | Wrong bash invocation | Use `bash -lc` not `bash -c` |
| Permission denied | UID mismatch | Output to `/tmp` or `--user $(id -u):$(id -g)` |
| `amdgpu-arch` empty | No GPU access | Use compile-only mode (`-c` flag) |
| The AMD target runtime crash | ROCm too old | Upgrade to the current ROCm release |
| "no kernel image" | Arch mismatch | Rebuild with `--offload-arch=$(rocminfo 2>/dev/null \| grep -m1 -oE "gfx[0-9a-f]+")` |

---

## Hipify Issues

| Error | Cause | Fix |
|-------|-------|-----|
| `cudaCheck` still in code | Expected behavior | Hipify changes body, not macro name |
| `hipify-clang` fails on include | Missing path | Add `-I/path/to/headers` after `--` |
| `hiphip*` in output | Double translation | Never hipify `.hip` files, use original `.cu` |
| CRLF errors | Windows line endings | Run `dos2unix output.hip` |

---

## Compile Errors

| Error | Fix |
|-------|-----|
| `'__stcs' undeclared` | Replace with `*ptr = val` |
| `'nvcuda::wmma::*' undeclared` | Full rocWMMA rewrite (S25) |
| `'CUBLASLT_*' undeclared` | Map to `HIPBLASLT_*` equivalents |
| `'_Float16' not in scope` | Compile with hipcc (clang), not gcc |
| `'--use_fast_math' unsupported` | Use `-ffast-math` |
| `make_float4: too few args` | Use `make_float4(0,0,0,0)` |
| `'uint' undeclared` | Add `typedef unsigned int uint;` |
| `cooperative_groups.h not found` | Use `hip/hip_cooperative_groups.h` |
| `helper_math.h operator ambiguity` | Use explicit scalar operations |
| Duplicate definitions | Remove dups when merging multi-file projects |
| `'assert' undeclared` | Add `#include <cassert>` |
| `'EXIT_WAIVED' undeclared` | Add `#define EXIT_WAIVED 2` |
| `undefined: main` | Add stub main() for kernel-only files |

---

## Link Errors

| Error | Fix |
|-------|-----|
| `undefined: hipblasLtMatmul` | Add `-lhipblaslt` |
| `undefined: hipblasSgemm` | Add `-lhipblas` |
| `undefined: hipfftPlan1d` | Add `-lhipfft` |
| `undefined: hiprandGenerate` | Add `-lhiprand` |
| `undefined: MIOpen*` | Add `-lMIOpen` |

---

## Runtime Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| Garbage output | Warp size assumption | Use `warpSize` built-in, not 32 |
| Wrong shuffle results | 64-bit mask on wave64 | Use `__activemask()` or `~0ULL` |
| `hipErrorNoDevice` | No GPU in container | Expected for compile-only |
| Segfault on launch | Shared memory size | Use `hipFuncSetAttribute` for >48KB |
| Wrong results | Block size | `dim3(128)` = 4 warps NVIDIA, 2 wavefronts AMD |

---

## API Signature Fixes

| CUDA | HIP | Notes |
|------|-----|-------|
| `cudaStreamWaitEvent(s, e)` | `hipStreamWaitEvent(s, e, 0)` | Add 3rd param |
| `cudaEventCreate(&e, f)` | `hipEventCreateWithFlags(&e, f)` | Different name |
| `cudaMemAdvise(p, s, a, loc)` | `hipMemAdvise(p, s, a, deviceId)` | int not struct |
| `cudaMalloc3DArray(&a, &d, e)` | `hipMalloc3DArray(&a, &d, e, 0)` | Add 4th param |
| `cudaFuncGetAttributes(&a, k)` | `hipFuncGetAttributes(&a, (void*)k)` | Cast kernel |

---

## cooperative_groups/reduce.h

No HIP equivalent. Manual implementation:

```cpp
// CUDA
#include <cooperative_groups/reduce.h>
float result = cg::reduce(tile, val, cg::plus<float>());

// HIP - manual warp reduction
float sum = val;
for (int i = warpSize/2; i > 0; i /= 2)
    sum += __shfl_down(sum, i);
```

---

## SDK Helper Errors

| Error | Fix |
|-------|-----|
| `checkCudaErrors` undefined | Include `hip_helper.h` |
| `findCudaDevice` undefined | Include `hip_helper.h` |
| `sdkCreateTimer` undefined | Include `hip_helper.h` |
| `sdkLoadPGM` undefined | Include `hip_helper.h` |

See `api-rewrites.md` for complete `hip_helper.h` source.

---

## Quick Fix Commands

```bash
# Add missing typedef
sed -i '1i typedef unsigned int uint;' file.hip

# Fix helper_cuda.h
sed -i 's|#include.*helper_cuda.h.*|#include "hip_helper.h"|g' file.hip

# Fix cooperative_groups header
sed -i 's|<cooperative_groups.h>|<hip/hip_cooperative_groups.h>|g' file.hip

# Fix vector constructors
sed -i 's/make_float4(0)/make_float4(0.0f, 0.0f, 0.0f, 0.0f)/g' file.hip

# Add EXIT_WAIVED
sed -i '1i #define EXIT_WAIVED 2' file.hip

# Remove NVTX calls
sed -i 's/nvtxRangePushA(.*);//' file.hip
sed -i 's/nvtxRangePop();//' file.hip
```

---

---

## Testing Strategies

### Timeout-Based Testing for Hang Detection

Use `timeout` command to detect infinite loops or deadlocks:

```bash
# Test with 30-second timeout
timeout 30 ./sample_hip

# Check exit code
if [ $? -eq 124 ]; then
    echo "TIMEOUT: Sample hung (likely atomics or synchronization issue)"
else
    echo "Completed normally"
fi

# For multiple samples
for sample in ./build/*.hip.out; do
    echo "Testing: $sample"
    timeout 30 "$sample" && echo "PASS" || echo "FAIL/TIMEOUT"
done
```

**Common hang causes:**
- System-wide atomics on APU (S35)
- Missing `__threadfence_system()` after atomics
- Infinite CAS loops without retry limits
- Deadlocks in cooperative group synchronization

### Unbuffered Output for Diagnosis

Use `stdbuf` to see output immediately before a hang:

```bash
# Unbuffered stdout and stderr
stdbuf -oL -eL ./sample_hip

# Shows exactly where the program hangs
```

### Exit Code Patterns

Accept expected errors (some samples test error handling):

```bash
# Run sample and accept specific exit codes
./sample_hip
EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ] || [ $EXIT_CODE -eq 2 ]; then
    echo "PASS (EXIT_WAIVED)"
else
    echo "FAIL: unexpected exit code $EXIT_CODE"
fi
```

### APU Detection

Detect APU vs discrete GPU to apply appropriate fixes:

```bash
# Check if integrated GPU (APU)
rocminfo | grep -A 10 "Agent.*gfx" | grep "Memory.*shared"

# If output contains "shared", it's an APU
# Apply S35 atomics fixes automatically
```

---

## current ROCm Specific Notes

### Version Requirements

| GPU | Min ROCm | Critical Notes |
|-----|----------|----------------|
| The AMD target | **7.2** | current ROCm compiles but crashes at runtime |
| wave32 discrete | a recent ROCm | Works on older releases too |
| wave64 data-center | long-supported | Stable across releases |
| wave32 integrated / APU | the newest ROCm | Support lands here last — use the current release |

**CRITICAL:** An out-of-date ROCm for the AMD target will compile successfully but crash at runtime with cryptic errors.

### Deprecated APIs in current ROCm

| API | Status | Replacement |
|-----|--------|-------------|
| `hipProfilerStart()` | Deprecated (returns hipErrorNotSupported) | roctracer, rocTX |
| `hipProfilerStop()` | Deprecated (returns hipErrorNotSupported) | roctracer, rocTX |

**Detection:** If build succeeds but sample fails with "operation not supported" at specific line, check if it's a deprecated profiler call.

### Recommended Docker Image

```bash
# For the AMD target and latest features
docker pull rocm/dev-ubuntu-24.04:latest  # 15GB, current ROCm

# For other GPUs
docker pull rocm/rocm-terminal:latest  # 5GB, current ROCm.x
```

---

## Debug Checklist

1. Check GPU detected: `amdgpu-arch`
2. Check the ROCm version: `hipcc --version` (a newly released target needs a
   recent release)
3. Check binary arch matches: `strings binary | grep gfx`
4. Check warnings file from hipify
5. Verify all `#include` paths exist
6. Check for hardcoded warp size (32)
7. **Test with timeout** to detect hangs (30-60 seconds)
8. **Use unbuffered output** (`stdbuf -oL -eL`) to diagnose hang location
9. **Check for APU** if atomics samples hang (rocminfo)
10. **Verify current ROCm** if the AMD target crashes at runtime

---

## Isaac ROS / NITROS Migration

For porting NVIDIA Isaac ROS packages from GXF/NITROS to HIP:

### NITROS API Changes

| Old NITROS (CUDA) | New Pattern (HIP) |
|-------------------|-------------------|
| `.tensors` | `.getTensors()` |
| `.shape.dims` | `.getShape()` |
| `.strides` | `.getStrides()` |
| `cudaStream_t` from NITROS | `hipStream_t` (cast or extract) |

### Decoder Architecture Patterns

**Type A (Complex - GXF-based):**
- Examples: DOPE, DetectNet, UNet
- Requires complete node rewrite
- Extract decoder logic from GXF extensions
- CUDA → HIP conversion
- Custom build configuration

**Type B (Simple - Pure ROS2):**
- Examples: YOLOv8, RT-DETR
- Minimal API updates
- Standard CUDA → HIP changes
- Regular colcon build

### Stream Handling

```cpp
// CUDA (NITROS)
auto stream = msg.stream();
cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice, stream);

// HIP
hipStream_t hip_stream;  // Extract or create
hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToDevice, hip_stream);
```

### ROS2/Colcon Build Pattern

```bash
# Build with HIP support
colcon build \
    --cmake-args \
    -DCMAKE_CXX_COMPILER=hipcc \
    -DCMAKE_HIP_ARCHITECTURES=$GPU_ARCH
```

---

## External Library Porting Order

When porting complex projects with dependencies:

```
1. Base libraries (no GPU deps)
   ├── raft (GPU primitives)
   ├── stdgpu (GPU containers)
   └── OpenCV (CPU/GPU hybrid)
       │
2. Mid-level libraries
   ├── cuML → depends on raft
   ├── nvblox → depends on stdgpu
   └── custom decoders
       │
3. Application layer
   ├── Isaac ROS packages
   └── Custom ROS2 nodes
```

**Key Insight:** Port dependencies BEFORE the main library. A single missing dependency (like RAFT) blocks entire project builds.

---

## HIP Strictness Issues

HIP is stricter than CUDA about type safety and implicit conversions.

### Narrowing Conversions in Aggregate Initialization

**Error:**
```
error: type 'unsigned int' cannot be narrowed to 'int' in initializer list [-Wc++11-narrowing]
```

**Cause:** HIP requires explicit casts when initializing structs with GPU thread indices.

**Pattern from nvblox:**

```cpp
// CUDA (accepts implicit narrowing)
struct Index3D {
  int x, y, z;
};

const Index3D voxel_idx = {threadIdx.z, threadIdx.y, threadIdx.x};
// threadIdx.{x,y,z} is unsigned int, struct members are int
```

```cpp
// HIP (requires explicit cast)
const Index3D voxel_idx = {
  static_cast<int>(threadIdx.z),
  static_cast<int>(threadIdx.y),
  static_cast<int>(threadIdx.x)
};
```

**General Rule:** Always cast GPU built-in variables when initializing structs:
- `threadIdx.{x,y,z}` (unsigned int → any signed type)
- `blockIdx.{x,y,z}` (unsigned int → any signed type)
- `blockDim.{x,y,z}` (unsigned int → any signed type)

**Automated Fix:**

```bash
# Find and fix common patterns (use with caution - review changes!)
find . -name "*.hip" -exec sed -i \
  's/{\s*threadIdx\.\([xyz]\)/{ static_cast<int>(threadIdx.\1)/g' {} \;
```

**Files Affected in nvblox:**
- `nvblox/include/nvblox/map/internal/cuda/impl/layer_to_3d_grid_impl.cuh`

---

## Numeric Precision Differences

HIP and CUDA may produce slightly different floating-point results for the same operations.

### Lidar Spherical Projection (nvblox Example)

**Issue:** a small number of lidar frustum tests fail due to numeric precision
differences in spherical coordinate calculations.

**Root Cause:** Floating-point precision in `vectorFromPixelIndices` function:

```cpp
// Spherical projection (elevation/azimuth)
float elevation = pixel_row * vertical_fov_rad / rows;
float azimuth = pixel_col * horizontal_fov_rad / cols;

// Small differences in trig functions accumulate at far plane
```

**Error Margin:** ~1e-6 at near plane, ~1e-4 at far plane (100m+ distances)

**Impact:**
- ✅ Camera frustum tests: PASS (planar projection less sensitive)
- ❌ Lidar frustum tests: FAIL (spherical projection more sensitive)

**When to Investigate vs Accept:**

| Scenario | Action |
|----------|--------|
| Tests fail by <0.01% | **Accept** - floating-point variance |
| Tests fail by 0.01-1% | **Investigate** - may indicate algorithmic difference |
| Tests fail by >1% | **Fix Required** - likely incorrect conversion |
| Production metrics differ by <1% | **Accept** - within expected variance |
| Production metrics differ by >5% | **Investigate** - performance or correctness issue |

**nvblox Decision:** Accepted 4 failing Lidar tests as low severity (edge cases only). Real-world Lidar testing required to assess practical impact.

---

## Source Attribution

HIP strictness patterns from:
- nvblox HIP port status notes
- `isaac_ros_nvblox` conversion guide

nvblox's test suite passes with these patterns applied, on a handful of
precision-sensitive cases documented above.
