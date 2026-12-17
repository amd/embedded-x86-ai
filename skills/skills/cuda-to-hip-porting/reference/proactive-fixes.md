<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# cuda-to-hip-porting: Proactive Fix Automation (S67–S71, S87–S101)

Full scripts for proactive fixes and large-project parallelization.
Apply **AFTER hipify, BEFORE the first build** to achieve 70–85% first-attempt success.

---

## S67: Wave Size Portability Fixes (MUST DO)

AMD **wave64** data-center targets use 64-thread waves, NVIDIA uses
32-thread warps. Hardcoding 32 makes each value participate twice, producing silently wrong
results rather than a compiler error.

> ### ⚠️ Scope: wave64 only — check your target first
>
> ```bash
> amdgpu-arch     # gfx9xx / gfx94x -> wave64, apply S67 and S84
>                 # gfx10xx / gfx11xx / gfx12xx -> wave32, DO NOT apply
> ```
>
> On a **wave32** target `warpSize == 32`,
> the same as NVIDIA by default (wave32 can be built wave64 with `-mwavefrontsize64`,
> but 32 is the default and what keeps CUDA comparisons honest — S147).
> Applying the rewrites below there is a no-op at best; the
> 64-bit mask widening of S84 is actively wrong, and a deliberate `32` in a
> wave32 kernel is information that `warpSize` erases. Assert the wave size
> instead of substituting it — see **S133** in
> `reference/rocwmma-fragment-layouts.md`.

```bash
find . -name "*.hip" -exec sed -i \
    -e 's/threadIdx\.x % 32/threadIdx.x % warpSize/g' \
    -e 's/threadIdx\.x \/ 32/threadIdx.x \/ warpSize/g' {} \;

find . -name "*.hip" -exec sed -i \
    -e 's/__shfl_down(\([^,]*\), \([^,]*\), 32)/__shfl_down(\1, \2, warpSize)/g' \
    -e 's/__shfl_up(\([^,]*\), \([^,]*\), 32)/__shfl_up(\1, \2, warpSize)/g' \
    -e 's/__shfl_xor(\([^,]*\), \([^,]*\), 32)/__shfl_xor(\1, \2, warpSize)/g' {} \;

find . -name "*.hip" -exec sed -i \
    's/for.*offset = 32 \/ 2/for (int offset = warpSize \/ 2/g' {} \;
find . -name "*.hip" -exec sed -i \
    's/for.*offset = 16;/for (int offset = warpSize\/2;/g' {} \;
```

### S67 Critical Pitfall: When sed Isn't Enough

**WARNING:** Warp shuffle reductions with hardcoded lane counts may need **full block reduction rewrite**, not just variable replacement.

**Real-world example from cuRobo** (`self_collision_kernel`, `lbfgs_step_kernel`, `line_search_kernel`):

```cpp
// WRONG (traps on AMD wave64) - sed alone won't fix this
for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xFFFFFFFF, value, offset);
}
// Even with sed: for (int offset = warpSize/2; offset > 0; offset >>= 1)
// Still wrong! The loop assumes maximum offset is 16 (warp/2 for 32-thread warp)
// On wave64, this misses half the threads
```

**Detection pattern:** Look for `__shfl_down_sync`, `__shfl_up_sync`, `__ballot_sync` combined with:
- Hardcoded loop starting points (8, 16, 32)
- Assumptions about warp size in reduction logic

**CORRECT solution** (wave-safe shared memory reduction):

```cpp
// Block-level reduction using shared memory (wave-size agnostic)
__shared__ float shared[BLOCK_SIZE];
shared[threadIdx.x] = value;
__syncthreads();

// Reduce within shared memory
for (int offset = BLOCK_SIZE/2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
        shared[threadIdx.x] += shared[threadIdx.x + offset];
    }
    __syncthreads();
}

// Result in shared[0]
if (threadIdx.x == 0) {
    result = shared[0];
}
```

**Why this matters:** cuRobo had 3 kernels that compiled and ran but produced **incorrect numerical results** on AMD wave64 until rewritten with block reductions. Sed patterns fixed variable names but not the algorithmic assumption.

---

## S68: Kernel Header cooperative_groups.h Fix (MUST DO)

```bash
find . -name "*.cuh" -exec grep -l "cooperative_groups\.h" {} \; | while read f; do
    sed -i 's|#include <cooperative_groups.h>|#ifdef __HIP_PLATFORM_AMD__\n#include <hip/hip_cooperative_groups.h>\n#else\n#include <cooperative_groups.h>\n#endif|g' "$f"
done

find . -name "*.h" -exec grep -l "cooperative_groups\.h" {} \; | while read f; do
    sed -i 's|#include <cooperative_groups.h>|#ifdef __HIP_PLATFORM_AMD__\n#include <hip/hip_cooperative_groups.h>\n#else\n#include <cooperative_groups.h>\n#endif|g' "$f"
done
```

---

## S69: Type Compatibility Typedefs (MUST DO)

```bash
find . -name "*.cuh" -exec grep -l "cudaTextureObject_t\|cudaDeviceProp" {} \; | while read f; do
    if ! grep -q "typedef hipTextureObject_t cudaTextureObject_t" "$f"; then
        sed -i '/#include/{ 
            :loop
            n
            /#include/b loop
            i\
// HIP compatibility typedefs\
#ifdef __HIP_PLATFORM_AMD__\
typedef hipTextureObject_t cudaTextureObject_t;\
typedef hipDeviceProp_t cudaDeviceProp;\
#endif
        }' "$f"
    fi
done
```

### The typedef is not enough when the handle is used as a number

`cudaTextureObject_t` is `unsigned long long`. `hipTextureObject_t` is an opaque
pointer (`struct __hip_texture *`). The typedef fixes declarations, but any code
that treats a handle as an *integer* still fails to compile:

```cpp
// CUDA: legal, because the handle is an integer
uint2 packed = make_uint2((uint)(obj & 0xFFFFFFFF), (uint)(obj >> 32));
```

This is the bindless-texturing idiom — texture handles packed into a texel or a
buffer so a kernel can pick a texture at run time — and it also shows up in handle
hashing, sentinel comparisons, and sorting. Round-trip through an integer of
pointer width, which is correct on both platforms:

```cpp
__host__ __device__ inline uint2 encodeHandle(const void *h) {
    unsigned long long bits = (unsigned long long)(uintptr_t)h;
    return make_uint2((uint)(bits & 0xFFFFFFFFull), (uint)(bits >> 32));
}

template <typename T>
__host__ __device__ inline T decodeHandle(uint2 h) {
    unsigned long long bits = ((unsigned long long)h.x) | (((unsigned long long)h.y) << 32);
    return (T)(uintptr_t)bits;
}
```

Grep for this before building. The compiler error points at the operator, not at
the design, so it is easy to "fix" with a cast that silently truncates a real
pointer:

```bash
grep -rnE '(cuda|hip)TextureObject_t[^;]*(>>|<<|&|\||\+)' --include=*.hip --include=*.cu .
```

---

## S70: Deprecated Profiler API Fix (MUST DO for current ROCm)

```bash
find . -name "*.hip" -exec sed -i \
    -e 's/checkCudaErrors(hipProfilerStart());/\/\/ Note: hipProfilerStart deprecated in current ROCm\n    \/\/ checkCudaErrors(hipProfilerStart());/g' \
    -e 's/checkCudaErrors(hipProfilerStop());/\/\/ checkCudaErrors(hipProfilerStop());/g' \
    -e 's/hipProfilerStart();/\/\/ hipProfilerStart(); \/\/ deprecated current ROCm/g' \
    -e 's/hipProfilerStop();/\/\/ hipProfilerStop(); \/\/ deprecated current ROCm/g' {} \;
```

---

## S84 Extension: hipStreamWaitEvent 3-Parameter Signature (Auto-fix)

HIP requires a 3rd parameter (flags) for `hipStreamWaitEvent`, while CUDA's `cudaStreamWaitEvent` takes only 2.

```bash
# Add missing flags parameter (0 is standard)
find . -name "*.hip" -exec sed -i \
    's/hipStreamWaitEvent(\([^,]*\),\s*\([^)]*\))/hipStreamWaitEvent(\1, \2, 0)/g' {} \;
```

**Note:** This pattern only matches 2-parameter calls. If hipify-perl already added the 3rd parameter, this is a no-op.

---

## S71: Multi-File Project Auto-Detection

```bash
echo "=== Kernel-only files (need linking) ==="
for f in $(find . -name "*.hip"); do
    if ! grep -q "int main\|void main" "$f"; then echo "$f"; fi
done

echo "=== Multi-file project directories ==="
find . -type d -exec sh -c '
    hip_count=$(find "$1" -maxdepth 1 -name "*.hip" 2>/dev/null | wc -l)
    cpp_count=$(find "$1" -maxdepth 1 -name "*.cpp" 2>/dev/null | wc -l)
    [ "$hip_count" -gt 0 ] && [ "$cpp_count" -gt 0 ] && echo "$1: $hip_count .hip + $cpp_count .cpp"
' _ {} \;
```

---

## Complete proactive_fixes.sh Script

Save as `proactive_fixes.sh` and run immediately after hipify:

```bash
#!/bin/bash
# proactive_fixes.sh — Run AFTER hipify, BEFORE building
# Usage: ./proactive_fixes.sh /path/to/converted/project

PROJECT="${1:-.}"
cd "$PROJECT" || exit 1
echo "=== Proactive HIP Fixes (S67-S71) ==="

echo "[S67] Fixing hardcoded warp size 32 → warpSize..."
count=0
for f in $(find . -name "*.hip" -o -name "*.cuh"); do
    if grep -q "threadIdx.x % 32\|threadIdx.x / 32\|__shfl.*32)" "$f" 2>/dev/null; then
        sed -i \
            -e 's/threadIdx\.x % 32/threadIdx.x % warpSize/g' \
            -e 's/threadIdx\.x \/ 32/threadIdx.x \/ warpSize/g' \
            -e 's/__shfl_down(\([^,]*\), \([^,]*\), 32)/__shfl_down(\1, \2, warpSize)/g' \
            -e 's/__shfl_up(\([^,]*\), \([^,]*\), 32)/__shfl_up(\1, \2, warpSize)/g' \
            -e 's/__shfl_xor(\([^,]*\), \([^,]*\), 32)/__shfl_xor(\1, \2, warpSize)/g' "$f"
        ((count++))
    fi
done
echo "  Fixed $count files"

echo "[S68] Fixing cooperative_groups.h includes..."
count=0
for f in $(find . \( -name "*.cuh" -o -name "*.h" \) | xargs grep -l "cooperative_groups\.h" 2>/dev/null); do
    if ! grep -q "__HIP_PLATFORM_AMD__" "$f"; then
        sed -i 's|#include <cooperative_groups.h>|#ifdef __HIP_PLATFORM_AMD__\n#include <hip/hip_cooperative_groups.h>\n#else\n#include <cooperative_groups.h>\n#endif|g' "$f"
        ((count++))
    fi
done
echo "  Fixed $count files"

echo "[S69] Adding type compatibility typedefs..."
count=0
for f in $(find . -name "*.cuh" | xargs grep -l "cudaTextureObject_t" 2>/dev/null); do
    if ! grep -q "typedef hipTextureObject_t" "$f"; then
        sed -i '1i\
#ifdef __HIP_PLATFORM_AMD__\
typedef hipTextureObject_t cudaTextureObject_t;\
typedef hipDeviceProp_t cudaDeviceProp;\
#endif' "$f"
        ((count++))
    fi
done
echo "  Fixed $count files"

echo "[S70] Commenting out deprecated profiler APIs..."
count=$(grep -r "hipProfilerStart\|hipProfilerStop" --include="*.hip" . 2>/dev/null | wc -l)
find . -name "*.hip" -exec sed -i \
    -e 's/^\([[:space:]]*\)checkCudaErrors(hipProfilerStart());/\1\/\/ checkCudaErrors(hipProfilerStart()); \/\/ deprecated current ROCm/g' \
    -e 's/^\([[:space:]]*\)checkCudaErrors(hipProfilerStop());/\1\/\/ checkCudaErrors(hipProfilerStop()); \/\/ deprecated current ROCm/g' \
    -e 's/^\([[:space:]]*\)hipProfilerStart();/\1\/\/ hipProfilerStart(); \/\/ deprecated current ROCm/g' \
    -e 's/^\([[:space:]]*\)hipProfilerStop();/\1\/\/ hipProfilerStop(); \/\/ deprecated current ROCm/g' {} \;
echo "  Processed $count occurrences"

echo "[S71] Detecting multi-file projects..."
multifile=0
for dir in $(find . -type d); do
    hip_count=$(find "$dir" -maxdepth 1 -name "*.hip" 2>/dev/null | wc -l)
    cpp_count=$(find "$dir" -maxdepth 1 -name "*.cpp" 2>/dev/null | wc -l)
    if [ "$hip_count" -gt 0 ] && [ "$cpp_count" -gt 0 ]; then
        echo "  Multi-file: $dir ($hip_count .hip + $cpp_count .cpp)"
        ((multifile++))
    fi
done
echo "  Found $multifile multi-file project directories"

echo "[S87] Fixing curandState → hiprandState_t..."
find . -name "*.hip" -exec sed -i \
    -e 's/curandState\b/hiprandState_t/g' \
    -e 's/curandStateXORWOW\b/hiprandStateXORWOW_t/g' \
    -e 's/curandStateMRG32k3a\b/hiprandStateMRG32k3a_t/g' \
    -e 's/curandStatePhilox4_32_10\b/hiprandStatePhilox4_32_10_t/g' {} \;
echo "  NOTE: also add -lhiprand and change #include <curand_kernel.h> to <hiprand/hiprand_kernel.h>"

# WARNING: __syncthreads() has block-wide semantics vs __syncwarp() warp-wide.
# This changes behavior. Use __builtin_amdgcn_wave_barrier() for true warp-level sync.
echo "[S88] Replacing __syncwarp() → __syncthreads() (WARNING: semantic change — see note above)..."
find . -name "*.hip" -exec sed -i 's/__syncwarp()/__syncthreads()/g' {} \;

echo "[S89] Fixing thrust::cuda::par → thrust::hip::par..."
find . -name "*.hip" -exec sed -i \
    -e 's/thrust::cuda::par/thrust::hip::par/g' \
    -e 's/thrust::device/thrust::hip::par/g' {} \;

echo "=== Proactive fixes complete ==="
echo "Now run: hipcc -I./Common --offload-arch=\$GPU -w -o sample sample.hip"
```

---

## Large Project Conversion (50+ files)

Parallel processing is dramatically faster than sequential conversion.

```bash
# Check available cores
nproc

# Parallel hipify (use 90% of cores)
CORES=$(nproc)
PARALLEL_JOBS=$((CORES * 9 / 10))
find . -name "*.cu" -print0 | \
    xargs -0 -P $PARALLEL_JOBS -I {} bash -c '
        hipify-perl "{}" > "{}.hip" 2> "{}.warnings.txt"
    '

# Aggregate warnings for bulk analysis
cat **/*.warnings.txt | grep "warning:" | sort | uniq -c | sort -rn

# Parallel build (CMake — better success rate)
cmake --build . --parallel $(nproc)
```

---

## Efficiency Rules

| DO | DON'T |
|----|-------|
| `find . -name "*.cu" \| xargs -P $(nproc) -I {} hipify-perl {}` | Sequential `for file in *.cu` loops |
| Collect all warnings once with `cat **/*.warnings.txt` | Analyze per-file individually |
| Output to `.build/` in project dir | Output to `/tmp/` (collides on shared systems) |
