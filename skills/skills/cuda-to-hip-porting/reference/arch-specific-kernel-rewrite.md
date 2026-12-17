<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Architecture-Specific Kernel Rewrite (S121–S127)

For CUDA codebases where hipify does not apply: fused-kernel libraries built on
CUTLASS/CuTe and TMA-class NVIDIA-only hardware features. Here the port is a **rewrite of
the same algorithm**, not a translation of the source.

**Seeded from two independent ports.** Examples below are from the first unless
marked otherwise.

- **FlashKDA** (MoonshotAI) — a CUTLASS/CuTe attention library written for a
  TMA-class NVIDIA GPU, rewritten for a wave32 AMD target. Full correctness
  suite passing, and comfortably ahead of the Triton baseline on the same part.
- **fp6_llm** (Quant-LLM / TC-FPx) — an FP6/FP5 weight-quantized GEMM, rewritten
  for the same target. Full correctness suite passing on both backends, zero
  VGPR spills across every kernel instantiation.

The second port matters because it is **not a CUTLASS project** — no CuTe, no
TMA, no mbarriers, no warp specialization, just hand-written `mma.sync`,
`ldmatrix` and `cp.async`. S121's triage returned MIXED rather than REWRITE and
the same decomposition held, which is the evidence these patterns generalize
beyond the port that produced them rather than describing it.

**The claims below were independently re-verified** on a later toolchain, with
the structural quantities checked directly rather than inferred:

| Claim | How to re-check it |
|---|---|
| The correctness suite passes | `pytest tests/` after `pip install --no-build-isolation -e .` |
| The speedup over the Triton baseline | `benchmarks/bench_fwd.py --mode fixed` at a fixed shape |
| Threads per kernel | `kK1Threads`, `kK2Threads` |
| LDS per kernel | `sizeof(K1Lds<...>)`, `sizeof(K2Lds<...>)` |
| Spills | `-Rpass-analysis=kernel-resource-usage` |
| Share of runtime per kernel | S127 Method A, `BLOCK_LEVEL_K2=-1` |

Absolute milliseconds drift a few percent between runs and environments. The
*ratios*, which are what the patterns actually claim, reproduce — which is why
the patterns are stated as ratios and why you should take your own.

**Rebuild before trusting a test run.** The FlashKDA repo carries a prebuilt
`flash_kda_C*.so`; running `pytest` against it without the editable install
first produced **all-NaN output and a fully red suite**. `tests/test.sh` starts
with `pip install --no-build-isolation -e .` for exactly this reason (S140).

**Target scope:** a wave32 AMD target. wave64 (MFMA, larger LDS) is
**not** covered — those numbers differ and have not been measured here.

---

## S121: Hipify Triage — Rewrite vs Translation

Run this **before** step 2 of the conversion workflow. If the answer is "rewrite",
hipify output is noise and the proactive-fix loop (S67–S71) has nothing to act on.

### Detection Patterns

```bash
# Blockers: any hit in the load-bearing path means rewrite, not translate.
grep -rEl 'cute/|cutlass/|SM90_TMA_|make_tma_copy|TmaDescriptor' --include='*.cu*' .
grep -rEl 'PipelineTmaAsync|PipelineAsync|ClusterTransactionBarrier|__cluster_dims__|mbarrier' --include='*.cu*' .
grep -rEl 'ldmatrix|stmatrix|movmatrix|LDSM_|STSM_|MOVM_' --include='*.cu*' .
grep -rEl 'GMMA::|Swizzle<|SM[0-9]{2}_[0-9]+x[0-9]+x[0-9]+' --include='*.cu*' .

# Manual, not blocking: hipify still applies to the rest of the project, but
# these constructs need a hand-written replacement of bounded scope.
grep -rEl 'asm\s+volatile\s*\(|asm\s*\(' --include='*.cu*' .
grep -rEl '#include\s*[<"]mma\.h[>"]|nvcuda::wmma' --include='*.cu*' .
grep -rEl 'cudaFuncAttributeMaxDynamicSharedMemorySize' --include='*.cu*' .
```

Or run the bundled script, which reports a verdict and the applicable S-numbers:

```bash
python3 scripts/triage_kernel_port.py /path/to/project
```

**The script is the authority.** The greps above are the same detector spelled for
a shell, and they make the blocker/manual split visible — but if the two ever
disagree, `scripts/triage_kernel_port.py` carries the verdict logic.

Note `cudaFuncAttributeMaxDynamicSharedMemorySize` is a **manual** item, not a
blocker. It says a kernel opts into more than the 48 KB default, which you must
re-check against gfx11's hard 64 KB cap (S124) — but on its own it does not mean
the source is untranslatable. Two files using it inside an otherwise portable
82-file tree is a budget review, not a rewrite.

### The Decision

| Finding | Verdict |
|---|---|
| Runtime API, portable kernels, library calls (cuBLAS/cuFFT/Thrust) | **Translate** — hipify + S67–S71, the normal workflow |
| A handful of PTX intrinsics, otherwise portable | **Translate** — hipify, then S10 for the intrinsics (script: exit 0 + a "Manual rewrites" row) |
| `mma.h` / `nvcuda::wmma` fragments, otherwise portable | **Translate** — hipify, then swap to rocWMMA (S25, and S128–S132 for the layout rules) |
| CuTe/CUTLASS layouts, TMA, mbarriers, clusters, warp specialization | **Rewrite** — S122–S133; do not run hipify on these files |
| Mixed (portable host layer + arch-specific kernels) | **Both** — hipify the host layer, rewrite `csrc/<arch>/` beside it |

The mixed case is the common one for PyTorch kernel libraries and is the layout
FlashKDA uses: `csrc/flash_kda.cpp` (host binding, backend-neutral) dispatches to
either `csrc/smxx/fwd_launch.cu` or `csrc/gfx11/fwd_launch.hip`.

### What a Rewrite Ports Against

**The source is not the specification.** Every load-bearing construct in a TMA-class NVIDIA
kernel encodes *how* the algorithm was expressed on that hardware, not *what* it
computes. Find or build the specification first:

1. A reference implementation in the repo — a PyTorch/NumPy version the CUDA
   kernel was validated against. FlashKDA had `tests/torch_ref.py`; this is the
   ideal case and it is common in kernel libraries because that is how they test.
2. The paper or algorithm description, if there is no reference.
3. As a last resort, a reference you write yourself from the CUDA source before
   touching HIP — and validate it against the CUDA kernel on NVIDIA hardware
   first, so you are porting against something known correct.

Then write the HIP kernel against that spec and keep the reference as the test
oracle. See S134–S138 for making the reference load-bearing rather than decorative.

### Worked Example — FlashKDA's Triage

| CUDA construct | Where | gfx11 equivalent |
|---|---|---|
| `SM90_TMA_LOAD` / `SM90_TMA_STORE`, `make_tma_copy` | `fwd_launch.cu`, both kernels | none — S122 |
| `PipelineTmaAsync` / `PipelineAsync`, `ClusterTransactionBarrier` | `utils.cuh` | none — S123 |
| warp specialization (LOAD / MMA / STORE) | `fwd_kernel2.cuh` | collapsed — S123 |
| `SM80_16x8x16_*` mma atoms | `utils.cuh`, `fwd_kernel2.cuh` | rocWMMA `16x16x16` — S128 |
| `SM75_U32x4_LDSM_N`, `SM90_U32x4_STSM_N`, `SM75_U32x1_MOVM_T` | throughout | LDS round-trip — S130 |
| `GMMA::Layout_K_INTER_Atom` swizzles | `K1Layouts`, `K2Layouts` | padded row-major — S125 |
| PTX `ex2.approx.ftz.f32`, `tanh.approx.f32`, `cvt.f32.bf16` | `utils.cuh` | AMDGCN builtins — S10, S135 |

Zero rows survive translation. The algorithm is unchanged; only the mechanism is.

---

## S122: TMA → Vectorized Global↔LDS Copies

### Detection Patterns

```cpp
#include <cute/arch/copy_sm90_tma.hpp>
auto tma = make_tma_copy(SM90_TMA_LOAD{}, gmem_tensor, smem_layout);
copy(tma.with(barrier), tma_src, tma_dst);
```

### Solution

gfx11 has no descriptor-driven copy engine. Replace with explicit vectorized
loads. 16 B (`dwordx4`) is the widest gfx11 global access and the right default:

```cpp
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ u32x4 load_v16(void const* p) {
    return *reinterpret_cast<u32x4 const*>(p);
}
__device__ __forceinline__ void store_v16(void* p, u32x4 v) {
    *reinterpret_cast<u32x4*>(p) = v;
}

// 8 bf16 per thread, strided across the block.
constexpr int kElems = 8;
constexpr int kThreadsPerRow = D / kElems;
for (int idx = tid * kElems; idx < ROWS * D; idx += kThreads * kElems) {
    store_v16(&lds[...], load_v16(&global[...]));
}
```

**Three things TMA was doing for you that now need code:**

1. **Alignment.** `load_v16`/`store_v16` require 16 B-aligned pointers. Pad LDS
   rows so every row start is 16 B-aligned — see S125, where the padding constant
   is chosen for exactly this.
2. **Out-of-bounds clamping.** TMA clamps reads past a tensor edge; plain loads do
   not. Every tile-tail row must be explicitly predicated, or the last tile of the
   last sequence reads past the end of the input. FlashKDA predicates with
   `if (r >= actual_len) continue;` in both kernels.
3. **Swizzle.** The TMA descriptor carried a swizzle chosen for NVIDIA's banking.
   It is wrong for AMD's — drop it and re-derive the layout (S125).

### Keeping Values Out of LDS Entirely

Where an operand is read once per step and consumed directly by a matrix
instruction, skip LDS: load global → fragment. FlashKDA's kernel 2 reads
`k_decayed` / `q_decayed` straight from global into WMMA fragments once per
k-step; they stay L1-resident across the four waves. This is what made the LDS
budget close (S124).

---

## S123: Pipeline, mbarrier, Cluster and Warp-Specialization Collapse

### Detection Patterns

```cpp
PipelineTmaAsync<Stages> pipeline(shared_storage.pipeline, params);
ClusterTransactionBarrier::init(&barrier, 1);
if (warp_group_idx == 0) { /* producer: LOAD */ }
else                     { /* consumer: MMA / STORE */ }
__cluster_dims__(2, 1, 1)
```

### Solution

None of it exists on gfx11: no mbarriers, no clusters, no async transaction
barriers, no hardware reason to specialize warps. All roles collapse into one
uniform code path with `__syncthreads()` between phases.

```cpp
// Before: producer/consumer warps + multi-stage pipeline
// After:  every wave runs every phase
    load_tile_to_lds(...);      // all waves participate
    __syncthreads();
    compute_phase_1(...);
    __syncthreads();
    compute_phase_2(...);
```

For intra-wave ordering where `__syncthreads()` is too strong — and, in a
divergent region, incorrect — a memory fence plus a scheduling barrier is enough,
because waves execute in lockstep on wave32:

```cpp
__device__ __forceinline__ void wave_fence_lds() {
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_amdgcn_wave_barrier();
}
```

### The Bug This Causes — Read This Before You Ship

**Collapsing warp specialization changes the block size, and block-size-dependent
indexing idioms silently break.**

FlashKDA's kernel 1 runs 256 threads; kernel 2, after collapsing three warp roles
into four uniform waves, runs 128. A `CHUNK * CHUNK == 256`-element LDS load was
written in kernel 1 as one element per thread:

```cpp
    if (tid < CHUNK * CHUNK) s.INV[...] = ...;   // correct at 256 threads
```

Copied into kernel 2 at 128 threads, rows 8–15 of both `INV` and `Mqk` were never
written and the GEMM read stale LDS. The symptom was `U` reaching 7e36 and the
output going entirely NaN — on the **first hardware run**, invisible to every
compile-time check and absent from the CUDA path.

**Rule: never write `if (tid < N)` for a bulk load. Always stride by the block
size constant.**

```cpp
    for (int idx = tid; idx < CHUNK * CHUNK; idx += kK2Threads) { ... }
```

Audit for this after any collapse:

```bash
grep -nE 'if\s*\(\s*(tid|threadIdx\.x)\s*<' csrc/<arch>/*.h
```

Each hit must be either predication against a *data* bound (a tile tail) or
provably correct at this kernel's block size. Encode the block size as a named
constant per kernel (`kK1Threads`, `kK2Threads`) and use it in
`__launch_bounds__` and in every strided loop, so the two cannot drift.

---

## S124: LDS Budget Fitting

### Detection Patterns

Link or launch fails with an LDS-over-budget diagnostic, or `hipGetLastError()`
after the launch returns `hipErrorInvalidValue` / `hipErrorLaunchFailure`.

```
error: local memory (66048) exceeds limit (65536) in function '_Z...'
```

### The Constraint

| | a TMA-class NVIDIA GPU | gfx11 |
|---|---:|---:|
| Shared memory / LDS per workgroup | up to 227 KB (opt-in) | **64 KB, hard** |

A TMA-class NVIDIA kernel's multi-stage pipeline layout routinely wants more than gfx11
allows. FlashKDA's kernel 2 wanted ~93 KB: 32 KB of recurrent state, 3 input
pipeline stages, 2 output stages.

### Solution — In Priority Order

1. **Delete the pipeline stages.** With no async copy engine (S122/S123) there is
   nothing to multi-buffer *for*. 3 input stages + 2 output stages collapse to 1.
2. **Stream operands that are read once per step.** Load global → fragment and
   skip LDS entirely. They stay L1-resident if several waves read the same data
   in the same step.
3. **Write results register → global.** Drop the output staging buffer; use
   predicated vector stores for the tile tail.
4. **Union buffers with disjoint live ranges.** A staging buffer that dies before
   another is born can share storage. FlashKDA reuses `kd` for raw-`g` staging
   before `decay_apply` overwrites it.
5. **Reduce the block size.** Fewer waves per workgroup, less per-wave scratch.

### Enforce It at Compile Time

```cpp
template <int CHUNK, int D>
struct alignas(16) K2Lds { /* ... */ };

static_assert(sizeof(K2Lds<CHUNK, D>) <= 64 * 1024,
              "exceeds gfx11 per-workgroup LDS");
```

A `static_assert` on the LDS struct turns a runtime launch failure into a
compile error naming the structure. Declare LDS statically — gfx11 has no
equivalent of `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, ...)` to
raise the cap, so there is nothing to opt into at runtime.

### Measured Result

| | Kernel 1 | Kernel 2 |
|---|---:|---:|
| Threads | 256 (8 waves) | 128 (4 waves) |
| LDS | 44,352 B | 58,688 B |
| VGPRs | 113 | 206–210 |
| Spills | 0 | 0 |

Note that fitting is not the same as being efficient: kernel 1's 44,352 B holds
one workgroup per CU, but far less is live at any moment. Unioning more of it
would raise occupancy directly. Budget fitting gets you correct; occupancy is a
separate pass.

---

## S125: LDS Bank-Conflict Padding

### The Constraint

wave32 LDS has **32 banks × 4 B = 128 B** per conflict-free stride. A row-major
tile whose row length is a multiple of 128 B makes every column access land in
the same bank pair.

A 128-wide bf16 row is exactly 256 B — the worst case. Column-major reads of that
tile (which is what a `col_major` fragment load does, S129) serialize.

### Solution

Pad each row so the stride is not a multiple of 128 B, while keeping every row
start 16 B-aligned for the vectorized copies of S122:

```cpp
// Pad rows by 8 bf16 (16 B) to skew them across banks.
static constexpr int kPad16 = 8;

// Leading dimension, in elements, of a row-major LDS tile of `cols` columns.
// 136 * 2 == 272 == 17 * 16, so a padded row remains a multiple of 16 B for
// 2-byte elements and every row boundary stays 16 B-aligned.
__host__ __device__ constexpr int lds_ld(int cols) { return cols + kPad16; }
```

Both properties matter and they constrain each other:

| Requirement | Why |
|---|---|
| stride not a multiple of 128 B | bank skew |
| stride a multiple of 16 B | `load_v16`/`store_v16` alignment at every row |

For 2-byte elements, padding by 8 elements satisfies both. For 4-byte elements,
pad by 4.

### What Not To Do

**Do not port the CUDA swizzle.** `GMMA::Layout_K_INTER_Atom` and friends encode
NVIDIA's bank geometry; applied to AMD's they are wrong, not merely suboptimal.

**Do not use an XOR swizzle with rocWMMA.** It is cheaper in space than padding,
but `load_matrix_sync` takes a linear leading dimension and cannot express a
swizzled address. Padding is the only layout compatible with rocWMMA fragment
loads.

### Verify

Uniform padding is a default, not an answer. The hot structure deserves a
measurement — see S127 for the counter, and note the caveat there.

---

## S126: Register Pressure and Unroll Tuning

### Detection Patterns

```
warning: Function <name> stack frame size (60) exceeds limit
remark: Function Name: _Z... VGPRs: 256 ... ScratchSize [bytes/lane]: 60
```

Scratch use per lane in a hot kernel means spills to memory.

### Measure First

```bash
hipcc --offload-arch=$GPU_ARCH -std=c++17 -O3 -DUSE_ROCM \
  -U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__ \
  -Rpass-analysis=kernel-resource-usage -c csrc/gfx11/fwd_launch.hip
```

**Caveat:** the `LDS Size` line in that remark reports the **module-wide
maximum**, not the per-kernel figure. Trust the `static_assert` of S124 for
per-kernel LDS; trust this remark for VGPRs and scratch.

Demonstrated on FlashKDA: the remark prints `LDS Size [bytes/block]: 58688` for
**every** kernel in the translation unit, including the prefix-scan kernel that
uses no LDS at all and kernel 1 whose real footprint is 44,352 B. To get the
per-kernel number, ask the type system instead of the remark:

```cpp
template <int N> struct ShowSize;          // declared, never defined
ShowSize<(int)sizeof(K1Lds<CHUNK, D>)> probe;
// error: implicit instantiation of undefined template 'ShowSize<44352>'
```

### Solution — Unroll Less

The instinct to `#pragma unroll` a hot loop fully is usually wrong on gfx11's
256-VGPR budget. Full unrolling lets the scheduler hoist *every* iteration's
operand loads to the top, which is exactly what exhausts registers.

FlashKDA's kernel 2, 8-step k-loop:

| Unroll | Result |
|---|---|
| full (8) | scheduler hoists all 8 iterations' operand loads → ~15 spills |
| `#pragma unroll 4` | same ILP in practice, **0 spills** |

```cpp
        // Unroll 4, not 8. Fully unrolling lets the scheduler hoist all eight
        // iterations' operand loads, which saturates the VGPR budget.
#pragma unroll 4
        for (int kb = 0; kb < D / wmma::K; ++kb) { ... }
```

Occupancy here was LDS-bound at 2 waves/SIMD either way, so the registers were
otherwise free — check which resource actually binds before spending effort.

### Keep Vectors in Registers

A local array whose index is not a compile-time constant is sunk to scratch.
Staging an 8-element bf16 group through `bf16_t[8]` and taking its address cost
a dozen VGPR spills. Operate on the vector type directly, with
compile-time-constant lane indices inside `#pragma unroll` loops:

```cpp
__device__ __forceinline__ bf16_t v16_get(u32x4 const& v, int i) {
    bf16_t r;
    r.storage = uint16_t(v[i >> 1] >> ((i & 1) * 16));
    return r;
}
__device__ __forceinline__ void v16_set(u32x4& v, int i, bf16_t x) {
    const int w = i >> 1;
    const int sh = (i & 1) * 16;
    v[w] = (v[w] & ~(uint32_t(0xFFFFu) << sh)) | (uint32_t(x.storage) << sh);
}
```

---

## S127: Stage Attribution Without a Profiler

Multi-kernel pipelines need per-stage timing before any tuning decision. Intuition
about which stage dominates is frequently wrong: in FlashKDA the recurrence kernel
carries all the awkward LDS round-trips, but the *prepare* kernel turned out to be
79% of the runtime.

### Method A — Compile-Out Switches (no tooling required)

Give each stage a compile-time kill switch and time the binary with each stage
disabled. This works in any container, needs no profiler, and no elevated
permissions.

```bash
# time kernel 1 only
FLASH_KDA_EXTRA_HIP_FLAGS="-DBLOCK_LEVEL_K2=-1" pip install --no-build-isolation -e .
python benchmarks/bench_fwd.py
# then the converse, then both
```

Measured at T=8192, H=96:

| | ms | share |
|---|---:|---:|
| kernel 1 (prepare) | 50.5 | **79%** |
| kernel 2 (recurrence) | 14.7 | 23% |
| both | 64.4 | |

(Shares exceed 100% because disabling a stage also removes its memory traffic
from the other's cache behaviour — read them as attribution, not a partition.)

An escape-hatch env var in the build makes this a one-liner rather than a source
edit:

```python
    *os.getenv("FLASH_KDA_EXTRA_HIP_FLAGS", "").split(),
```

The prefix is your project's — S140 shows the same hook as
`MYLIB_EXTRA_HIP_FLAGS` in the generic `setup.py` template. Pick one spelling and
use it in every script and doc in the project; a second spelling is a silently
ignored flag, not an error.

### Method B — rocprofv3 Counters

> **Status: provisional — written but never successfully run.** On the AMD target
> test box `rocprofv3` needs `libdw` (elfutils) to resolve symbols; it was absent
> from the container and could not be installed (`/var` full). The counter names
> below are from the rocprofv3 documentation, not from a run. Treat as a starting
> point and verify before relying on the output.

```bash
cat > counters.txt <<'EOF'
pmc: SQ_INSTS_VALU SQ_INSTS_LDS SQ_LDS_BANK_CONFLICT SQ_WAIT_ANY SQ_BUSY_CYCLES
EOF

rocprofv3 --kernel-trace --stats --output-format csv -d out -o trace \
    -- python benchmarks/bench_fwd.py

rocprofv3 -i counters.txt --kernel-include-regex '<your_kernel_regex>' \
    --output-format csv -d out -o counters \
    -- python benchmarks/bench_fwd.py
```

`SQ_LDS_BANK_CONFLICT` is the counter that validates the S125 padding choice.

**Container note:** install `libdw1 libelf1 elfutils` in the image, as a **late
layer** — placing it after the ~20 GB torch layer means adding it does not
invalidate that layer (S144).

---

## S179: Grid-to-Memory Mapping Must Be Re-Derived for the Target

Same family as S124 and S125: an architecture-sensitive property that is **not an
API call**, that hipify has nothing to flag, and that a faithful translation
carries over unexamined. Here the faithful action — preserve the original's
launch configuration — is what introduces the defect.

### Detection Patterns

For every kernel launch, compute the byte distance in the primary tensor between
workgroups that will be **concurrently resident**, i.e. consecutive in dispatch
order. On both CUDA and HIP, `blockIdx.x` varies fastest.

```
stride = (address of the tile handled by block n+1)
       - (address of the tile handled by block n)
```

Flag anything larger than a few KB. The check, concretely:

1. Identify the fastest-varying grid index and what it indexes.
2. Identify the memory layout of the tensors the kernel reads.
3. If the fastest-varying index is **not** the one that moves least in memory,
   the mapping is inverted for locality.

`cuda-hip-gap-analysis`'s `scripts/grid_stride_probe.py` does this arithmetic —
no GPU, no build.

### The Defect, As Shipped

FlashKDA's kernel 1, tensors `[T, H, D]` bf16 with `H=96`, `D=128`, `CHUNK=16`:

```cpp
// csrc/gfx11/fwd_launch.hip
hipLaunchKernelGGL(..., dim3(total_tiles, H), dim3(kK1Threads), 0, stream, ...);

// csrc/gfx11/fwd_kernel1.h
const int global_tile_idx = blockIdx.x;   // time tile  ← varies fastest
const int head_idx        = blockIdx.y;   // head
```

Concurrently resident workgroups differ by one **time tile**, so they are
`CHUNK * H * D * 2 = 393,216 B = 384 KB` apart. If `head` were the fastest index
they would be `D * 2 = 256 B` apart — adjacent.

### What It Costs

Identical kernel body, identical traffic, identical 58,688 B LDS footprint,
identical 4 waves/SIMD occupancy. **Only the index order differs:**

| mapping | stride between concurrent workgroups | time | achieved bandwidth |
|---|---:|---:|---:|
| head fastest | 256 B (adjacent) | | |
| time fastest *(as shipped)* | 384 KB | | |

Fill that table on your own target. In the originating case the as-shipped
mapping was **an order of magnitude** slower than the swapped one, and the whole
benchmark moved by several times over once it was fixed — from a kernel whose
body, traffic, LDS footprint and occupancy were all unchanged.

### Solution

Swap the grid dimensions and the corresponding `blockIdx` reads **together**:

```cpp
dim3(H, total_tiles)
const int global_tile_idx = blockIdx.y;
const int head_idx        = blockIdx.x;
```

Every workgroup still processes exactly the same `(tile, head)` pair; only the
dispatch order changes. No algorithm, numerics or shared-memory change, so
correctness tests and error tolerances are unaffected — which also makes the
change safe and trivially reviewable. FlashKDA's `test_fwd.py` 4/4 and
`test_ref_selfcheck.py` 7/7 passed with the documented `ht diff` ratios
(0.005–0.009) unchanged, as they must for a dispatch-order-only change.

### The Warning That Matters Most

> **The source kernel's grid configuration is not evidence that the mapping is
> good on the target.**

The CUDA original uses the same mapping — `csrc/smxx/fwd_launch.cu:169` is
`dim3 grid_k1(total_tiles, H)` — and on NVIDIA it is *correct and near-optimal*:
The source kernel runs **essentially at its own memory floor** there. Copying the
configuration is the default and usually right, but it must be checked, because
the two vendors differ in cache hierarchy and in how far apart concurrent
workgroups may stray before DRAM locality collapses. **The identical mapping sat
essentially at the memory floor on NVIDIA and an order of magnitude above it on
the AMD target.**

Nothing else flags this. It is not a translation error, it produces correct
results, it compiles cleanly, and it has no diagnostic. The only check that
exposes it is the memory-floor comparison — `cuda-hip-gap-analysis` G5. The
kernel sat at a small fraction of achievable bandwidth and nothing asked.

### Scope and Limits

Measured on **one AMD target only**. Whether other AMD parts are as sensitive to
a stride of this size is untested, though the mechanism — DRAM page and cache
locality — is general. The originating run had clocks unpinned, as did the
figures it was compared against; the effect was far larger than clock variance
could account for (S156). Take your own numbers.

---

## S180: Re-Read Distance Must Be Re-Checked on the Target

Same family as S179: the kernel is well written **for NVIDIA**, hipify has
nothing to flag, it compiles clean, the results are right, and occupancy,
register pressure and LDS all look fine. What the port carried over is an
assumption that the target's cache will still be holding something when the
kernel comes back for it.

### Detection Patterns

For each kernel, ask: **does any thread or warp read the same address more than
once?** If so, compute what flows through the cache between the first read and
the reuse:

```
reuse_working_set = (resident waves) x (bytes each holds between reuses)
```

Compare that against the target's cache level that would have to retain it. If
it does not fit, the re-reads are DRAM traffic and the kernel is moving a
multiple of the bytes it looks like it moves.

`scripts/reread_probe.py` in `cuda-hip-gap-analysis` reports how many times each
input pointer is dereferenced per thread and flags anything read more than once.
Static — no GPU, no build.

### Two Cases, Opposite in Form, Identical in Principle

| | llm.c LayerNorm fwd | fp6_llm FPx GEMM |
|---|---|---|
| what is re-read | each row of `x`, **3 times** (mean, variance, normalize) | the activation tile, **32 times** — `dimN == 1`, so every block needs all of B once per K-slice |
| what evicts it | the output `out`, written once | the FPx weight stream, ~50 MB read once |
| reuse working set | ~1280 waves x 3 KB ≈ 3.8 MB in flight between passes | <= 1 MB re-read against a 50 MB single-use stream |
| rate of the re-reads | well under half of the target's measured ceiling, against nearly all of it on the baseline | a small fraction of the target's cache ceiling |
| fix | hold the row in registers — one pass | mark the **weight** stream non-temporal |
| result | a large win on the target, a small one on the baseline | a solid win on the target |

### Solution (a) — Stop Re-Reading

Where the per-thread slice is bounded and small, hold it in registers and make
one pass. llm.c's `C/32 = 24` registers per lane, same arithmetic in the same
order:

| | upstream kernel | row held in registers | ratio |
|---|---:|---:|---:|
| **the AMD target** | | | |
| **the NVIDIA baseline** | | | |

In the originating case this roughly halved the target's time and barely moved
the baseline's, which is what makes it a **porting** fix rather than a library
optimisation (`cuda-hip-gap-analysis` G14). Numerically identical — the output
deltas were at fp32 rounding only. No occupancy cost either: register pressure
rose but waves/SIMD was unchanged, with zero spills.

Three requirements, all load-bearing:

- the slice size must be a **compile-time constant**. A runtime bound forces the
  array to scratch and loses far more than it saves;
- **check VGPRs and occupancy after** (S126). 24 registers/lane cost nothing
  here, but past a target-specific threshold the AMD target starts shedding
  waves and the trade can invert — check yours;
- dispatch on the known shapes and **fall back to the original** for anything
  unverified. llm.c's port enables `C = 768` only; 1024/1280/1600 need their
  register pressure checked first.

### Solution (b) — Stop the Competing Stream From Evicting It

Where the reuse is structural and cannot be removed — fp6_llm's `dimN == 1`
means every block genuinely needs all of B — mark the **single-use** stream
non-temporal instead, so it stops evicting what is re-used. On ROCm that is
`__builtin_nontemporal_load` / `__builtin_nontemporal_store` (S181).

> **Protect the re-used array, not the big one.** The instinct is to mark the
> large stream as the one to keep. fp6_llm's fix marks the large stream
> *non-temporal* so the much smaller re-read array stays resident.

### The Warning That Matters

> **The source kernel re-reading data is not evidence the target will cache it.**

The hierarchies differ in size, in replacement policy, and in how many
concurrent streams they tolerate. A kernel tuned so its reuse distance fits one
vendor's L2 is silently quadratic in traffic on another. Upstream llm.c even
added `__ldcs`/`__stcs` hints to tune the same cache behaviour, which is
evidence the author was thinking about it — and the hints are a band-aid over
the same underlying problem, not the cause of the gap (S181).

### Scope and Limits

Measured on **one AMD target only** against one NVIDIA baseline. Whether other
wave32 or wave64 parts retain the row is untested, though the mechanism — reuse
distance against cache capacity — is general. Clocks were unpinned; the effect
was far larger than clock variance could account for, but absolute figures from
an unpinned run should never be cited against a pinned one.
`layernorm_backward_kernel2` has the same two-pass shape over `inp_bt`,
`dout_bt` and `weight`, and was **not** examined.

---

## S182: On gfx11 It Is the BALLOT That Is Expensive, Not the Shuffle

### The Claim, Stated So It Can Be Falsified

> **On gfx11, lane-mask discovery — `__ballot_sync`, and the group rebuilds that
> use it — is disproportionately expensive. Plain cross-lane data movement
> (`__shfl_*`) is not.**

That distinction is the whole point, because "cross-lane operations are slow on
AMD" is the intuitive version and it is **wrong**. In two separate
investigations the shuffle butterfly was measured and *exonerated*, while the
ballot next to it carried the cost.

Four measurements, two libraries, ordered by **ballots executed**:

| kernel | ballots per invocation | result on the AMD target |
|---|---:|---|
| symforce `FlushSumBlock` | **1** (one `binary_partition`) | the AMD target **wins** comfortably |
| cuRobo `warp_reduce`, after the fix | **0** | the AMD target **wins** on most kernels |
| symforce `FlushSumShared` | **~32** (bit-bisected `labeled_partition`) | the baseline wins; the construct ablates out as the dominant cost |
| cuRobo `warp_reduce`, as shipped | **~60** (one per reduction, ~30 reductions) | the ballot alone is **most of the kernel** |

The two kernels with one ballot or none **beat** the baseline. The two with dozens lose
badly. **Shuffle count does not order these at all** — `FlushSumBlock` runs the
same `cg::reduce` butterfly that `FlushSumShared` does.

### Detection

Count `__ballot_sync` / `__activemask` / `binary_partition` /
`labeled_partition` **executions per kernel invocation** — *not* per source
line. One is free; dozens is a hot spot. In both cases above the source had a
single ballot *written*, multiplied by a loop or by a helper called ~30 times.

```bash
# source lines are the wrong unit, but they tell you where to start
grep -n '__ballot_sync\|__activemask\|binary_partition\|labeled_partition' kernel.hip
# then read the call graph: how many times does the enclosing helper run?
```

### The First Question to Ask of Any Ballot

> **Is the live-lane set already known?**

Both cases answered yes:

- **cuRobo** — the live count was a parameter (`elems`) the function already
  took. The guard `threadIdx.x + offset < elems` is the same predicate for every
  lane whose result is consumed.
- **symforce** — the labels were small object indices, so most bisection steps
  could not split anything and the ballot was a no-op rebuild (S183).

A ballot that recomputes something the caller already knows is pure cost.

### The Decomposition, and the Remedy Ordering

cuRobo's `warp_reduce` is one `__ballot_sync` plus five `__shfl_down_sync`,
called ~30 times per kernel. Ablating the two halves **separately** — the step
that matters — on `lbfgs_shared_b256_vdim192_m15`:

| variant | time | isolates | share of the kernel |
|---|---:|---|---:|
| baseline | | — | — |
| drop ballot + its guard, **keep all the shuffles** | | **`__ballot_sync`** | **the majority** |
| drop the whole cross-lane reduction | | the shuffles | a minority |
| drop reductions entirely | | the `__syncthreads()` | negligible |

**The ballot cost several times what all the shuffles cost together.**
Cross-vendor, removing the construct put the two platforms at parity — the
within-platform saving accounted for essentially the whole measured gap.

Knowing it is the ballot **changes the remedy**, and the intuitive remedy is the
wrong one:

- ❌ **Wrong fix:** rewrite the butterfly with gfx11 DPP
  (`__builtin_amdgcn_update_dpp`, `row_shr`/`row_bcast`) to avoid `ds_bpermute`.
  This was the plan until the split was measured. **It attacks the minor half
  and leaves the dominant one alone.** Recorded here so the next porter does not
  spend the build on it.
- ✅ **Right fix:** delete the ballot. It existed only to discover which lanes
  were live, and the live count was already a parameter.

> **Price the halves of a composite construct separately before choosing a
> remedy.** A single ablation that removes "the cross-lane reduction" tells you
> the construct is expensive; it does not tell you which half to fix, and the
> intuitive half can be the minor one. See `cuda-hip-gap-analysis` G11.

### This Is a Porting Fix, by Measurement

The identical edit applied to the pristine CUDA source and rebuilt on the NVIDIA
baseline measures **nothing** — and is marginally negative at the largest shape.
NVIDIA lowers `__ballot_sync` to a single `VOTE`; the AMD target evidently does
not get off as cheaply. That is the source-platform test (`cuda-hip-gap-analysis` G14) doing
its job: helps only the target ⇒ porting fix.

### Scope and Limits

- **The mechanism is not explained.** The cost across ~60 ballots is far more
  than the handful of VALU ops the guard implies, so something about
  `__ballot_sync`'s lowering — or its effect on scheduling and register pressure
  around it — is involved. **The fix removes the construct rather than
  explaining it**, and this entry claims no more than that. An ISA-level
  comparison of `warp_reduce` before and after would settle it and was not done.
- **One wave32 AMD target against one NVIDIA baseline.** Whether wave64
  parts or wave64 behave the same is untested.
- **Four kernels, two libraries.** Enough to order the outcomes; not enough to
  attach a constant.
- AMD clocks unpinned; figures match the published unpinned column and are
  conservative against the clock-pinned run. The newer NVIDIA baseline was pinned and reproduces its
  committed run within 2%. Every A/B is within one session.
- `__ballot_sync` has **legitimate uses** where the live set is genuinely
  unknown — divergent early-exit, stream compaction. This is about ballots that
  recompute known information, not about banning the primitive.

---

## S191: A Device Property Is a Unit, Not a Number — `multiProcessorCount` Is WGPs

Same family as S179: the launch configuration is carried over faithfully, hipify
has nothing to flag, it compiles clean and the results are correct. The
difference here is that the port does not even hardcode a grid size — it asks the
runtime, which is the portable thing to do. The query returns a number in a
different unit than the one the surrounding arithmetic assumes.

### Detection Patterns

Flag any launch whose grid is derived from one device property while the
decision to take that path is gated on another:

```cpp
if (deviceProp.sharedMemPerMultiprocessor >= SHMEM_SZ) {        // per CU
    kernel<<<deviceProp.multiProcessorCount, THREADS, SHMEM_SZ>>>(...);
}                                                                // per WGP
```

The pattern to look for is a *ratio* taken across two properties — "how many of
these fit in that" — where the two are not counted in the same hardware unit.
`grep` for `multiProcessorCount` used directly as a grid dimension; on a faithful
port it will have come straight from the CUDA original.

On wave32 the compute unit is paired into a **workgroup processor**. a recent ROCm release
reported `multiProcessorCount` as the **WGP** count while
`sharedMemPerMultiprocessor` stayed per-CU (64 KB). Both are defensible readings
of the name; together they are not.

### The Defect, As Shipped

A tensor-core GEMM sample sizes its grid to "one workgroup per
multiprocessor", which on the CUDA original fills the device. On an AMD target
whose runtime reported `multiProcessorCount` in **workgroup processors** while
`maxSharedMemoryPerMultiProcessor` stayed **per compute unit**, it launched
**half as many workgroups as would fit** — half the machine, with no error, no
warning, and correct output.

### What It Costs

Same binary, same source, same GPU; only the device-property reporting differs:

| grid sizing | workgroups launched | throughput |
|---|---:|---:|
| from `multiProcessorCount` *(as shipped)* | half the device | |
| corrected for the unit | fills the device | |

**Worth real time on both FP16 and INT8.** Reported upstream and fixed in a
later ROCm release's device-property reporting.

### Solution

Do not let a single property stand in for occupancy. Ask the runtime the question
you actually mean — how many blocks of *this* kernel at *this* shared-memory
footprint are resident — rather than inferring it:

```cpp
int blocks_per_cu = 0;
checkCudaErrors(hipOccupancyMaxActiveBlocksPerMultiprocessor(
    &blocks_per_cu, (const void *)compute_gemm, THREADS_PER_BLOCK, SHMEM_SZ));
int grid = deviceProp.multiProcessorCount * blocks_per_cu;
```

Both terms then come from the same runtime's view of the same unit, so the
product is consistent whichever way that runtime counts. Where an occupancy API
is not available, cross-check the count against `rocminfo` — it reports
`Compute Unit:` per agent — and assert the two agree at startup rather than
trusting either alone.

### The Warning That Matters Most

> **A property that reads correctly on NVIDIA is not thereby reporting the same
> unit on AMD, and a port that queries the runtime is not thereby portable.**

This is the failure mode S179 describes arriving through a different door.
There the port hardcoded the source's grid; here it did the more careful thing
and derived one — and still got half the device, because the care was spent on
*where* the number came from rather than on *what it counts*.

Nothing diagnoses it. The sample passes its own numerical verification at either
occupancy, so only a comparison against the memory or arithmetic floor
exposes it —
`cuda-hip-gap-analysis` G5, the same check that catches S179.

### Scope and Limits

- **The specific inconsistency is fixed in a later ROCm release.** The entry is
  kept because the *class* survives the fix: a port that multiplies or divides
  two device properties is making a unit assumption it has not stated, and the
  CU/WGP pairing on wave32 parts gives that assumption somewhere to go wrong
  again.
- **Not examined on wave64**, where there is no WGP pairing and the question may
  not arise.

---

## S156: Benchmarking on a Shared GPU Needs a Control Measurement

S65 covers warmup, repeat count and `synchronize()`. None of that helps if the
GPU is not yours alone — and on an **APU it never is**, because the GPU shares a
power and memory-bandwidth budget with the CPU and is not idle between runs.
This is the default condition on an integrated-GPU dev box, not an edge case.

### What it looks like when it goes wrong

A benchmark taken on the AMD target while an unrelated container used the same GPU:

| | contended | idle |
|---|---:|---:|
| vendor-BLAS baseline, one shape | | |
| the kernel under test, same shape | | |
| **reported speedup** | | |

Both absolute figures moved substantially, **and so did the ratio** — so
normalizing by the baseline does not rescue a contended run. An A/B comparison
taken across that boundary was not merely noisy, it was **sign-inverted**: the
build expected to be faster measured dramatically slower. A conclusion was
nearly written from it.

### Three practices, all cheap

1. **Carry a control the change cannot affect.** Measure a build-independent
   quantity — the vendor BLAS doing the same operation — alongside the subject,
   in the same process. If the control disagrees between the two runs being
   compared, the comparison is void. In the A/B that was finally accepted the
   control held essentially flat, which is what made a small measured difference
   believable at all.
2. **Report min over rounds, not mean.** A mean folds in transient throttling;
   the minimum of N rounds is the clean sample. Several rounds of many
   iterations each is the usual shape.
3. **Warm the clocks per shape, not just per process.** Building inputs for a
   shape can spend seconds on the CPU, during which the GPU clocks down, so the
   *first* timed point of each shape reads slow. In the originating case a shape
   measured in a naive sweep read markedly worse than the same shape under
   sustained load, where it matched its neighbours closely. **The artifact looks
   exactly like a small-batch regression.**

Confirm the box is idle before measuring. `uptime` and the container list are
enough, and both are cheaper than a retracted result.

This matters most for S127, whose compile-out attribution is a *difference* of
two timings and therefore twice as sensitive to drift as either one alone.

---

## Cross-References

| Topic | See |
|---|---|
| PTX intrinsic replacement (`ex2.approx`, `tanh.approx`) | S10, S135 |
| rocWMMA fragments, layouts, accumulator relayout | S128–S133 |
| Wave32 vs wave64 — when S67/S84 do **not** apply | S133 |
| Correctness bar once bit-exactness is unreachable | S134–S138 |
| Building the extension, container setup | S139–S146 |
| Measuring the CUDA original to scale your result | S153 |
