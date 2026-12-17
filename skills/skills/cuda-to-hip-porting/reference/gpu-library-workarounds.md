<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# GPU Library Porting Workarounds

Strategies for handling third-party GPU libraries that lack HIP ports.

**Source:** real-world workarounds from the nvblox 3D mapping library, whose
test suite passes despite stdgpu being unavailable.

---

## stdgpu GPU Hash Tables

**Library:** stdgpu - GPU-accelerated hash maps, sets, and other data structures  
**Status:** No HIP port available as of 2026  
**Impact:** a substantial slowdown for applications that lean heavily on GPU
hash tables — measure yours before deciding the fallback is acceptable

### Problem

stdgpu provides `stdgpu::unordered_map` and `stdgpu::unordered_set` for GPU-side hash table operations. No HIP-compatible version exists.

**Common Error:**
```
fatal error: stdgpu/unordered_map.cuh: No such file or directory
```

### Workaround Strategy

**Option A: CPU Fallback (nvblox approach)**

Comment out stdgpu includes and use CPU-based STL containers:

```cpp
// Original CUDA
#include <stdgpu/unordered_map.cuh>

template<typename Key, typename Value>
using gpu_hash_map = stdgpu::unordered_map<Key, Value>;

// HIP Workaround
// #include <stdgpu/unordered_map.cuh>  // Not available on HIP
#include <unordered_map>

template<typename Key, typename Value>
using gpu_hash_map = std::unordered_map<Key, Value>;  // CPU fallback
```

**Pros:**
- ✅ Immediate fix, no code changes beyond include
- ✅ Works for most robotics/vision use cases
- ✅ Tested: nvblox's suite passes with this approach

**Cons:**
- ❌ Substantially slower for large hash tables
- ❌ Requires CPU/GPU synchronization
- ❌ Defeats purpose of GPU-accelerated data structures

---

**Option B: thrust::unordered_map (rocThrust)**

Use rocThrust's unordered_map as a partial replacement:

```cpp
#include <thrust/unordered_map.h>
#include <thrust/device_vector.h>

// Declare on host, use on device
thrust::device_vector<int> keys;
thrust::device_vector<float> values;
thrust::unordered_map<int, float> gpu_hash(keys.begin(), keys.end(),
                                            values.begin());
```

**Pros:**
- ✅ GPU-accelerated (better than CPU fallback)
- ✅ Part of rocThrust (ships with ROCm)

**Cons:**
- ❌ Different API than stdgpu
- ❌ Limited feature set compared to stdgpu
- ❌ Not a drop-in replacement

---

**Option C: Port stdgpu to HIP**

Contribute a HIP backend to stdgpu library.

**Effort:** High (estimated 2-4 weeks full-time)
- stdgpu uses CUDA-specific features (cooperative groups, dynamic parallelism)
- Requires deep understanding of both libraries
- Ongoing maintenance burden

**When worth it:**
- Your application is severely bottlenecked by CPU hash tables
- You plan to use stdgpu long-term across many projects
- You're willing to contribute back to open source

---

### nvblox Results with CPU Fallback

**Test Pass Rate:** 696/700 (99.4%)

**Failed Tests:** 4 Lidar frustum tests (numeric precision, not stdgpu-related)

**Performance Impact:**
- Small scenes: negligible
- Medium scenes: noticeable but tolerable
- Large scenes: substantial — and the cost grows with the table, so measure at
  **your** scene size, not a small one

**Conclusion:** CPU fallback acceptable for most robotics workloads.

---

## CMake Export for Header-Only Dependencies

**Problem:** Your library depends on stdgpu headers even though stdgpu is disabled in your build. External consumers still need the headers for compilation.

### Solution: Export Headers Even When Disabled

```cmake
# Your library's CMakeLists.txt

# Find stdgpu (may be disabled/not built)
find_package(stdgpu QUIET)

# Export your headers
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
  DESTINATION include
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "*.cuh"
)

# Export stdgpu headers for consumers (even if you don't use it)
if(TARGET stdgpu::stdgpu)
  # stdgpu is available, export its headers
  get_target_property(stdgpu_INCLUDE_DIRS stdgpu::stdgpu 
                      INTERFACE_INCLUDE_DIRECTORIES)
  install(
    DIRECTORY ${stdgpu_INCLUDE_DIRS}/stdgpu/
    DESTINATION include/stdgpu
    FILES_MATCHING PATTERN "*.h" PATTERN "*.cuh"
    OPTIONAL  # Don't fail if missing
  )
else()
  # stdgpu not available, but consumer might have it
  # Document this requirement in your README
  message(STATUS "stdgpu not found - consumers must provide it")
endif()
```

**Why This Matters:**
- Your code includes `<stdgpu/unordered_map.cuh>` in headers
- Consumer libraries compile against your headers
- They need stdgpu headers even if you don't use stdgpu at runtime

---

## General Strategy for Missing GPU Libraries

### Step 1: Identify the Missing Library

```bash
# Check hipify warnings
hipify-perl mycode.cu 2>&1 | grep "not found"

# Common missing libraries:
# - stdgpu (GPU data structures)
# - NPP (image processing) - use custom kernels
# - cuDNN (deep learning) - use MIOpen
# - TensorRT (inference) - use MIGraphX/ONNX Runtime
# - NVTX (profiling) - use rocTX
```

### Step 2: Assess Impact

| Library Type | Typical Impact | Recommended Strategy |
|--------------|---------------|----------------------|
| Image processing (NPP) | High | Custom HIP kernels (see api-rewrites.md S43) |
| Deep learning (cuDNN) | High | MIOpen (drop-in replacement) |
| Inference (TensorRT) | Medium | MIGraphX/ONNX Runtime (see ml-inference-porting.md) |
| Profiling (NVTX) | Low | rocTX or comment out |
| Data structures (stdgpu) | Varies | CPU fallback or thrust |

### Step 3: Implement Workaround

**For header-only libraries:**
```cmake
# Comment out in source
# #include <stdgpu/...>

# Or conditional compilation
#ifdef USE_STDGPU
  #include <stdgpu/unordered_map.cuh>
  using hash_map_t = stdgpu::unordered_map<K, V>;
#else
  #include <unordered_map>
  using hash_map_t = std::unordered_map<K, V>;
#endif
```

**For linked libraries:**
```cmake
find_library(CUDNN_LIB cudnn)
if(CUDNN_LIB)
  target_link_libraries(mylib ${CUDNN_LIB})
else()
  # Find MIOpen replacement
  find_package(MIOpen REQUIRED)
  target_link_libraries(mylib MIOpen)
  target_compile_definitions(mylib PRIVATE USE_MIOPEN=1)
endif()
```

### Step 4: Test Thoroughly

```bash
# Run full test suite
ctest --output-on-failure

# Check performance regression
# Compare against CUDA version if possible

# Verify numerical correctness
# Some CPU fallbacks may have precision differences
```

### Step 5: State the Complexity Class

A shim that passes Step 4 can still be a serious performance defect. **S190.**

---

## S190: A Dependency Shim Must State Both Complexity Classes, Not Just the API

### The Failure This Prevents

When a third-party CUDA-only dependency has no ROCm equivalent, the port writes
a shim with the same API. Nothing above asks whether the shim does the same
*amount of work*.

One library, k2, contains one shim that got this right and one that did not:

| shim | replaces | with | class |
|---|---|---|---|
| `cudpp_hip.hip` | CUDPP's warp-synchronous segmented scan | `hipcub::DeviceScan::ExclusiveScanByKey` | **preserved** — a scan for a scan |
| `moderngpu_shim.h` | moderngpu's merge-path `load_balance_search` | `thrust::upper_bound` over a counting iterator | **not preserved** — a partition became **one binary search per output element** |

Both compile. Both pass their tests. Both expose the original API exactly. One
costs real time on the benchmarked row.

`RowSplitsToRowIds` converts segment offsets into per-element segment ids — a
load-balance search. On NVIDIA that resolves to moderngpu: a merge-path
partition splitting the output range across blocks so each resolves a contiguous
span cooperatively. On AMD it resolves to:

```cpp
thrust::upper_bound(policy,
    dptr(row_splits) + 1, dptr(row_splits) + 1 + num_segments,
    thrust::counting_iterator<int32_t>(0),
    thrust::counting_iterator<int32_t>(count), dptr(row_ids));
```

One `upper_bound` per output element — at the benchmarked size, **1M
independent binary searches**, each a chain of dependent indexed loads. That is
`cuda-hip-gap-analysis` G17's shape, arrived at not by inheriting it from
upstream but by **introducing it in the port**.

What makes it stand out: the rest of k2 is unusually clean. It is not hipified
at all — written in the CUDA spelling with its own alias header, so the same
source builds for both platforms. Three of its four benchmarked rows run
identical code on both parts and **The AMD target wins all three** (132%, 233%, 252%).
The failing row is the only one where the two platforms execute different
source.

### Why Nothing Catches It

| check | why it passes |
|---|---|
| compile | the shim exposes the original signature exactly; that is its purpose |
| unit tests | semantics are identical. The shim is *correct* |
| hipify review | nothing was hipified — a human wrote a replacement, deliberately and documented |
| code review | the shim's header says what it replaces and why. It reads as considered work |
| S183 (measured cost ratio) | asks for a *cost ratio* of a shim. A reviewer applying it to a 20-line wrapper around `thrust::upper_bound` would reasonably report "one library call" |

The missing question is not *"what does this cost?"* but **"does this do the
same amount of work?"** — and that one is answerable by **reading**, before any
measurement.

### The Rule

> When replacing a third-party CUDA-only dependency, the shim's header must
> state **the algorithm the original used and the algorithm the replacement
> uses**, and they must be in the same complexity class. If they are not, that
> is a deliberate regression and must be labelled as one.

The positive exemplar is in the same library — `cudpp_hip.hip`:

> *"SegmentedExclusiveSum is exactly a per-segment exclusive prefix sum, which
> hipCUB provides natively via `DeviceScan::ExclusiveScanByKey`. We turn the
> head-flags array into a monotone segment key … Identical semantics, no warp
> arithmetic, correct on wave32 and wave64."*

That comment names the original operation, names the replacement, and asserts
the mapping. **A reviewer can check it.** The moderngpu shim's comment says only
that moderngpu "is not portable to ROCm" — true, and silent on the thing that
matters.

### Detection, Cheap and Static

```bash
# third-party deps resolved differently per platform
grep -rn -B2 -A6 'defined(.*WITH_HIP)\|defined(USE_ROCM)\|__HIP_PLATFORM' \
  --include=*.h --include=*.hpp . | grep -i 'include'

# shims built out of per-element search primitives
grep -rn 'thrust::\(upper_bound\|lower_bound\|binary_search\)' \
  --include='*shim*' --include='*compat*' .
```

**The specific red flag:** a per-element `upper_bound` / `lower_bound` /
`binary_search` standing in for a *partition*, *scan*, *merge* or *load-balance*
operation. Those operations are linear or linearithmic in aggregate; a
per-element search is not.

### When the Shim Is HIP-Only, the Rewrite Is the FIRST Move

Rewriting a shim is **porting, not forking** — see the scope note in `SKILL.md`
and the G14 carve-out in `cuda-hip-gap-analysis`. A shim is the port's own work;
`original-snapshot/` stays untouched either way.

The source-platform test (G14) **does not apply to HIP-only code**. If the shim
is inside `#if defined(..._WITH_HIP)`, the source platform cannot receive the
change and cannot benefit from it. Rewrite, measure on the target, land it. Do
not spend a build proving the obvious.

### What NOT to Conclude

| wrong conclusion | why |
|---|---|
| *"Shims are bad."* | The shim is why k2 runs on ROCm at all, and the CUDPP one is exemplary. The ask is a stated complexity class, not fewer shims |
| *"This was careless."* | It is correct, documented, API-exact and test-passing. **The same author got the other shim right.** The gap is a missing question, not a missing effort |
| *"Always rewrite the shim."* | Only when it is measurably slow **and** HIP-only. The licence above is narrow and deliberately so |
| *"The row should be excluded as 'different implementation'."* | It is measuring two algorithms, so the comparability cell should say so. But the slow code is the port's own and can be rewritten by it; exempting it would let any port substitute an algorithm and then declare the comparison invalid |
| *"The slowdown is attributed to the binary search."* | **It is not measured.** See the scope note |

*Scope: **nothing was measured for this pattern.** It is a source reading plus
already-released benchmark figures. The shim has not been timed, ablated or
profiled. The attribution rests on the algorithmic asymmetry plus a twin control
— the inverse operation on the same data, which the AMD target **wins** — which
is weaker than an ablation and must not be quoted as one. One instance of the
defect and one of the good pattern, both in one library, so the rule is argued
rather than measured. The proposed rewrite has not been attempted, so its gain
is unknown; the first action remains timing the shim to confirm it accounts for
most of the row. One wave32 AMD target only.*

*Seen in: k2.*

---

## Source Attribution

Patterns derived from nvblox 3D mapping library HIP port:
- nvblox HIP port status notes
- `isaac_ros_nvblox` HIP port

nvblox uses the stdgpu CPU fallback and still passes its test suite.
