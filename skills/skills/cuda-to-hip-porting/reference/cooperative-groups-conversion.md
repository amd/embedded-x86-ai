<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Cooperative Groups Conversion Guide

**Success rate: 100% (5/5 samples)**

HIP has excellent cooperative groups support. Only header path changes required in most cases.

---

## Header Change

```cpp
// CUDA
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// HIP
#include <hip/hip_cooperative_groups.h>
namespace cg = cooperative_groups;
```

**That's it for most samples!**

---

## API Compatibility

### Fully Supported (100% compatible)

| API | CUDA | HIP | Notes |
|-----|------|-----|-------|
| `thread_block` | ✓ | ✓ | Identical |
| `thread_block_tile<SIZE>` | ✓ | ✓ | SIZE must be power of 2 |
| `coalesced_group` | ✓ | ✓ | Identical |
| `this_thread_block()` | ✓ | ✓ | Identical |
| `tiled_partition<SIZE>()` | ✓ | ✓ | Identical |
| `sync()` | ✓ | ✓ | Identical |
| `thread_rank()` | ✓ | ✓ | Identical |
| `size()` | ✓ | ✓ | Identical |
| `shfl()` | ✓ | ✓ | Identical |
| `shfl_down()` | ✓ | ✓ | Identical |
| `shfl_up()` | ✓ | ✓ | Identical |
| `shfl_xor()` | ✓ | ✓ | Identical |
| `ballot()` | ✓ | ✓ | Returns 64-bit on AMD (wave=64) |
| `any()` | ✓ | ✓ | Identical |
| `all()` | ✓ | ✓ | Identical |

### Not Supported

| API | CUDA | HIP | Alternative |
|-----|------|-----|-------------|
| `#include <cooperative_groups/reduce.h>` | ✓ | ❌ | Manual implementation |
| `cg::reduce()` | ✓ | ❌ | Use manual warp reduction |

---

## Wave Size Adaptation

**NVIDIA:** 32 threads per warp
**AMD:** 64 threads per wave

### Using thread_block_tile

```cpp
// CUDA - hardcoded 32
auto tile32 = cg::tiled_partition<32>(cg::this_thread_block());

// HIP - portable (use 64 on AMD, 32 on NVIDIA)
#if defined(__HIP_PLATFORM_AMD__)
    auto tile = cg::tiled_partition<64>(cg::this_thread_block());
#else
    auto tile = cg::tiled_partition<32>(cg::this_thread_block());
#endif

// Or use warpSize if not using CG tiles
int lane = threadIdx.x % warpSize;
```

---

## Example 1: Basic Thread Block

```cpp
// CUDA and HIP - identical
#include <hip/hip_cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void kernel() {
    cg::thread_block block = cg::this_thread_block();

    // Use block operations
    block.sync();
    int rank = block.thread_rank();
    int size = block.size();
}
```

**Works identically on both platforms - no changes needed.**

---

## Example 2: Warp-Level Primitives

```cpp
// CUDA and HIP - identical
__global__ void warpReduce(float *output, const float *input, int n) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (idx < n) ? input[idx] : 0.0f;

    // Warp reduction using shuffle
    for (int offset = warp.size() / 2; offset > 0; offset /= 2) {
        val += warp.shfl_down(val, offset);
    }

    if (warp.thread_rank() == 0) {
        output[blockIdx.x] = val;
    }
}
```

**Works identically on both platforms.**

---

## Example 3: Ballot and Vote

```cpp
__global__ void voteExample() {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());

    int val = threadIdx.x;
    bool pred = (val % 2 == 0);

    // Ballot - returns bitmask
    auto mask = warp.ballot(pred);  // 64-bit on AMD, 32-bit on NVIDIA

    // Vote operations
    bool any_even = warp.any(pred);
    bool all_even = warp.all(pred);
}
```

**Note:** `ballot()` returns `unsigned long long` (64-bit) on AMD, `unsigned int` (32-bit) on NVIDIA.

**Fix:** Use `auto` or `unsigned long long` for portability:
```cpp
// Portable
auto mask = warp.ballot(pred);

// Or explicit 64-bit
unsigned long long mask = warp.ballot(pred);
```

---

## Example 4: Coalesced Groups

```cpp
__global__ void coalescedExample(int *data, int n) {
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (idx < n) && (data[idx] > 0);

    // Create coalesced group of active threads
    auto active_group = cg::coalesced_threads();

    if (active) {
        // Only active threads participate
        int rank = active_group.thread_rank();
        int size = active_group.size();
        // ...
    }
}
```

**Works identically on both platforms.**

---

## Example 5: Warp-Aggregated Atomics

```cpp
__global__ void atomicAggregation(int *counter, const int *data, int n) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Each thread wants to increment
    int increment = data[idx];

    // Aggregate within warp
    for (int offset = warp.size() / 2; offset > 0; offset /= 2) {
        increment += warp.shfl_down(increment, offset);
    }

    // Only lane 0 does atomic
    if (warp.thread_rank() == 0) {
        atomicAdd(counter, increment);
    }
}
```

**Pattern works perfectly on HIP.**

**Benefit:** Reduces atomic contention by factor of 32 (or 64 on AMD).

---

## Manual Reduction Implementation

For `cooperative_groups/reduce.h` which is NOT supported in HIP:

```cpp
// CUDA (not portable)
#include <cooperative_groups/reduce.h>
float sum = cg::reduce(tile, val, cg::plus<float>());

// HIP - manual implementation
template<typename T, typename Group>
__device__ T group_reduce_sum(Group g, T val) {
    for (int offset = g.size() / 2; offset > 0; offset /= 2) {
        val += g.shfl_down(val, offset);
    }
    return val;
}

// Usage
float sum = group_reduce_sum(tile, val);
```

---

## Common Patterns

### Pattern 1: Block-Level Reduction

```cpp
__global__ void blockReduce(float *output, const float *input, int n) {
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (idx < n) ? input[idx] : 0.0f;

    // Warp reduction
    for (int offset = warp.size() / 2; offset > 0; offset /= 2) {
        val += warp.shfl_down(val, offset);
    }

    // Inter-warp reduction via shared memory
    __shared__ float warp_sums[32];  // Max 32 warps per block
    if (warp.thread_rank() == 0) {
        warp_sums[threadIdx.x / warp.size()] = val;
    }
    block.sync();

    // Final reduction by first warp
    if (threadIdx.x < blockDim.x / warp.size()) {
        val = warp_sums[warp.thread_rank()];
        for (int offset = warp.size() / 2; offset > 0; offset /= 2) {
            val += warp.shfl_down(val, offset);
        }
        if (warp.thread_rank() == 0) {
            output[blockIdx.x] = val;
        }
    }
}
```

---

### Pattern 2: Dynamic Parallelism Alternative

Use cooperative groups instead of CDP (Dynamic Parallelism):

```cpp
// Instead of kernel<<<>>>() inside kernel (CDP)
// Use cooperative groups with host-managed iteration

__global__ void cooperative_kernel(int depth) {
    auto block = cg::this_thread_block();

    // All threads in block cooperate
    block.sync();

    // Return depth for host to decide if more work needed
    if (threadIdx.x == 0) {
        // Signal completion to host
    }
}

// Host manages iteration
for (int depth = 0; depth < max_depth; depth++) {
    cooperative_kernel<<<blocks, threads>>>(depth);
}
```

---

## Troubleshooting

### Error: cooperative_groups.h not found

```bash
# Wrong include
#include <cooperative_groups.h>

# Correct include
#include <hip/hip_cooperative_groups.h>
```

### Error: ballot() returns different type

```cpp
// NVIDIA: unsigned int (32-bit)
// AMD: unsigned long long (64-bit)

// Fix: Use auto or unsigned long long
auto mask = warp.ballot(pred);
```

### Error: reduce.h not found

```bash
# Not supported in HIP
#include <cooperative_groups/reduce.h>  // ❌

# Use manual reduction instead (see above)
```

---

## Performance Notes

### Shuffle vs Shared Memory

**Warp shuffle is FAST** - use it for warp-level reductions:
- No shared memory bank conflicts
- No synchronization overhead
- Substantially faster than shared memory for small reductions

### Warp-Aggregated Atomics

**Reduces atomic contention** by the wavefront width — one atomic per wave
instead of one per lane:
- Pattern: reduce within warp, single atomic per warp
- Especially effective for histograms, counters

---

## Summary

**Cooperative groups: 100% success rate**

✅ **What works:** Everything except `cooperative_groups/reduce.h`

❌ **What doesn't:** Only `reduce.h` - use manual implementation

🔧 **What needs change:** Header path only (`<cooperative_groups.h>` → `<hip/hip_cooperative_groups.h>`)

⚠️ **Wave size awareness:** Use `auto` for ballot masks, avoid hardcoded 32

**Effort:** 5-15 minutes per sample (header change only)

**Result:** All 5 cooperative groups samples ported successfully with minimal changes.

---

# Emulated Primitives: Cost, Divergence and Propagation (S183–S185)

API parity is not cost parity. A shim written on the public group API can be
correct, reviewed, documented — and still be the entire gap.

---

## S183: Every Emulated Primitive Carries a *Measured* Cost Ratio

### The Failure This Prevents

the ROCm release under test ships no `cg::labeled_partition`, `cg::reduce` or `cg::plus`. A port
supplied all three in a compat header, on the public group API — exactly the
right **shape** of fix. `labeled_partition` was emulated by bisecting on every
bit of the label with `binary_partition`: after folding in all 32 bits, two
threads share a subgroup iff their labels are equal. Correct, reached through
the public API, and **its cost was documented**:

> *Cost: one binary_partition (a ballot plus a group rebuild) per label bit. The
> loop is bounded by the width of the label type, so a uint32 label costs 32
> iterations. caspar calls this ONCE per FlushSumShared, outside the dim_target
> loop, so the cost is paid once per flush and not per element.*

That reasoning is sound and the conclusion is badly wrong. "Once per
flush" is true and irrelevant: once per flush is still 32 serially-dependent
group reconstructions per wave, and the kernel does little else. CUDA compiles
the same call to **one instruction**.

**The failure was not the absence of cost analysis. It was that the analysis was
*derived* rather than *measured*.** The proof is in the same file — its
`cg::memcpy_async` shim says:

> *A **synchronous** cooperative copy plus a barrier. Faithful for the result,
> not for the performance model: CUDA overlaps the copy with work issued between
> the two calls. caspar issues none there, so nothing is lost today.*

— which is honest, precise and correct. The `labeled_partition` note next to it
is equally confident and wrong. **Reasoning cannot distinguish the two.**

### The Rule

> For each emulated primitive, record **what the source compiles to** and **what
> the shim compiles to**, and state the ratio. If the source form is a single
> instruction and the shim is a loop, that shim is a **suspected hot spot** and
> must be ablated before the port's performance is characterised.

### When You Must Estimate Statically, Count the *Scarce* Operation

Measurement is the rule above. Where a ratio has to be estimated before a run is
available, the metric matters more than the effort:

> **Count the operations the target is scarce in — fp64, transcendentals,
> cross-lane ops, LDS traffic — not total instructions.**

A second shim, `__frcp_rz` reconstructed in double precision, makes the point
numerically. Replacing it with a same-width fp32 construction moved:

| metric | before → after | reading |
|---|---|---|
| total instructions | barely moved | "there is nothing here" |
| **fp64 operations** | **a handful → 0** | the metric that predicted the measured gain |

An instruction-count check, or a tool reporting one, concludes the shim is fine.
The full case is S189.

### The Ablation Is Cheap and Does Not Need To Be Correct

Replace the primitive with the nearest trivial stand-in, accept that the results
are wrong, and read the clock. Swapping `labeled_partition` for a plain
`binary_partition` cut most of the kernel's time away — the problem was
sized in one build.

⚠ A timing-only stand-in puts every lane in the wrong subgroup and will still
pass most correctness checks. Use it to *size* the cost, then write a contract
test before shipping a real replacement — `cuda-hip-unit-testing` UT8.

### Known Single-Instruction CUDA Primitives With No gfx11 Equivalent

| CUDA | lowers to | the ROCm release under test | typical emulation |
|---|---|---|---|
| `cg::labeled_partition` / `__match_any_sync` | `match.any.sync` | **absent** | O(label bits) or O(distinct labels) ballots |
| `cg::reduce` / `cg::plus` | `redux.sync` (int, a pre-TMA NVIDIA GPU+) or SHFL butterfly | **absent** | `ds_bpermute` butterfly — measured **fine** on the AMD target, twice |
| `cg::memcpy_async` / `cg::wait` | `cp.async` + barrier | **absent** | synchronous copy; loses overlap, not results |

`cg::reduce`'s butterfly is on the list because porters keep suspecting it. It
was measured and exonerated in two independent investigations — see S182 and the
twin-kernel control in `cuda-hip-gap-analysis` G10. That is not a general
acquittal: it was carried by kernels with plenty of other work.

### The Fix That Followed

Only bits that **differ among the group's members** can split it. One
OR-reduction up front finds them; bits everyone agrees on are skipped because
their rebuild is a no-op. Labels here were small object indices drawn from 64
values, so only a few bits vary and most of the rebuilds disappear — a large win.

*Scope: one wave32 AMD target. The varying-bits argument is
width-independent. The NVIDIA-side ablation was not run.*

*Seen in: symforce/caspar.*

---

## S184: The Early Exit Is Per-Thread; The Cost Is Per-Wave

The same shim contained what looks like a sound optimisation:

```cpp
for (bit = 1; bit < 32; ++bit) {
    if (part.size() == 1) break;        // can't split a singleton further
    part = binary_partition(part, bit_set);
}
```

> **The exit is per-thread. The cost is per-wave.** A wave keeps iterating while
> *any* lane is still active. Lanes that share a label never reach
> `size() == 1`, so the early exit almost never fires — the wave ran all 32
> iterations regardless.

Generalised, and worth applying well beyond cooperative groups:

> *Any* early exit, `break` or short-circuit inside divergent code saves work
> only if it fires for **every lane in the wave**. If some lane continues, the
> wave continues, and the branch has bought nothing but a longer dependency
> chain.

This is why the shim's documented "bounded by 32 iterations, usually far fewer"
was wrong in the direction that mattered. When reviewing a divergent loop, ask
what the *wave* does, not what a thread does.

*Seen in: symforce/caspar.*

---

## S185: Shims Propagate — Fixing One Copy Does Not Fix the Pattern

A shim is written once and then **copied**. That makes an unexamined cost
assumption more dangerous than an ordinary port defect, not less.

The same 32-bit bisection from S183 exists in at least three places:

| where | form |
|---|---|
| the originating port's `hip_src/compat/hip_cooperative_compat.hpp` | the original |
| the ports tree's `cuda_samples/Common/hip_cg_reduce.h` | fully unrolled, no early exit, two overloads |
| colmap | vendors the same Symforce-Caspar `memops`, in f32 and f64 |

One unexamined cost assumption is now in three libraries.

**This skill's own `reference/hip_cg_reduce.h` is a related case, and an honest
one to name.** It does *not* contain the bisection — it ships a `cg::reduce`
shuffle butterfly plus `plus`/`less`/`greater`, in two overloads. That is the
construct S183's table records as *measured fine* on the AMD target. But it is shipped
with no measured cost ratio attached, which is exactly what S183 asks for. If
you copy it into a port, measure it there.

**What to do.** When you fix a shim's cost, grep the whole tree for the
construct before closing the task:

```bash
grep -rln 'binary_partition\|labeled_partition\|__match_any_sync' \
     --include=*.h --include=*.hpp --include=*.hip --include=*.cuh .
```

and when you *write* a shim, put it in the port's own compat header rather than
a shared one — the same conclusion `cuda-hip-benchmarking` B12 reaches from the
opposite direction (a shared shim broke every CPU harness in two unrelated
libraries).

*Seen in: symforce/caspar, colmap, this repository's own `hip_cg_reduce.h`.*
