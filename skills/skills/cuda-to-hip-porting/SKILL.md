---
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
name: cuda-to-hip-porting
version: "1.3.0"
description: >-
  Ports NVIDIA CUDA codebases to AMD HIP/ROCm end-to-end: hipify-perl plus
  wave-size and cooperative-groups fixes, library mapping (cuBLAS→hipBLAS,
  cuFFT→hipFFT, cuDNN→MIOpen), Docker and ROCm setup per GPU arch, ML
  inference migration (ONNX→MIGraphX, TensorRT), third-party stubs (Eigen
  Tensor, GLM, SGM), and a rewrite path for fused-kernel libraries hipify
  cannot translate (CUTLASS/CuTe, TMA, warp specialization → rocWMMA, 64 KB
  LDS budgeting, numerics tolerance, dual-backend PyTorch extension builds).
  186 documented patterns. Use when the request involves: hipify,
  CUDA-to-HIP, ROCm porting, .cu to .hip, hipcc, HIP migration,
  CUDAExtension, torch.version.hip, MIOpen tuning, embedded GPU, integrated
  GPU, APU, docker GPU permissions, CUTLASS, CuTe, TMA, warp specialization,
  rocWMMA, WMMA fragment layout, ldmatrix, LDS bank conflict, shared memory
  over budget, wave32, wavefront size, fused attention kernel, flash
  attention port, bf16 tolerance, fp64 oracle, Eigen Tensor HIP, GLM HIP,
  SGM HIP, pyslam HIP, or stereo matching ROCm.
---

<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# CUDA to HIP Porting

Port NVIDIA CUDA codebases to AMD HIP/ROCm. Auto-detects the GPU architecture and applies 186 documented porting patterns end-to-end, including third-party library stubs (Eigen Tensor, GLM, SGM), generic GPU patterns for tensor accessors, Lie algebra operations, rasterization pipelines, strided memory access, conditional device qualifiers, build environment patterns (Makefile generation, CMake templates, test data management), Docker GPU permission patterns (setpriv for group access, serial test execution, custom images), and the rewrite path (S121–S156) for architecture-specific fused-kernel libraries that hipify cannot translate. The focus is embedded and integrated GPU applications. Every pattern is seeded from a real port and names the library it came from, so a claim can be checked rather than taken on trust; the rewrite path is seeded from two independent fused-kernel ports — a CUTLASS/CuTe attention library and a hand-written `mma.sync`/`cp.async` quantized GEMM.

---

## TL;DR

**IMPORTANT: Always use Docker for CUDA-to-HIP porting.** Host ROCm installations may have version mismatches or missing tools.

```bash
docker run --rm \
  --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  -e LD_LIBRARY_PATH=/opt/rocm/lib \
  --user $(id -u):$(id -g) \
  -v $(pwd):/workspace -w /workspace \
  rocm/dev-ubuntu-24.04:latest bash -c '
    export PATH=/opt/rocm/bin:$PATH   # hipify-perl lives here and is NOT on PATH
    hipify-perl input.cu > output.hip
    sed -i "s/hipProfilerStart()/\/\/ hipProfilerStart() \/\/ S70: deprecated/g" output.hip
    sed -i "s/hipProfilerStop()/\/\/ hipProfilerStop() \/\/ S70: deprecated/g" output.hip
    hipcc --offload-arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+") -I. -o output output.hip && ./output
'
```

---

## Triggers

This skill activates on:
- `.cu` or `.hip` files
- Keywords: hipify, ROCm, hipcc, CUDA-to-HIP migration
- TensorRT plugin decomposition, `cv::cuda::` types
- PyTorch `CUDAExtension`, NVIDIA Warp, CUDA graph capture
- `onnx2torch`, MIOpen tuning, the AMD target
- Eigen Tensor HIP, `unsupported/Eigen/CXX11/Tensor` under ROCm
- GLM HIP, `glm/glm.hpp` with hipcc, SLAM 3DGS kernel porting
- SGM HIP, `sgm.hpp`, `libsgm.h`, stereo matching on AMD GPU
- CUTLASS / CuTe (`cutlass/`, `cute/`), `SM90_TMA_LOAD`, `make_tma_copy`,
  `PipelineTmaAsync`, `ClusterTransactionBarrier`, warp specialization
- rocWMMA, `wmma::fragment`, `ldmatrix` / `stmatrix` / `movmatrix`, MMA atoms
- Shared memory over the 64 KB gfx11 LDS cap; LDS bank conflicts; VGPR spills
- wave32 / wave32 / gfx11xx targets (where S67/S84 wave64 advice does **not** apply)
- `torch.version.hip`, dual-backend `setup.py`, `pip install -e .` on ROCm
- `torch.equal` passes on CUDA but fails on ROCm; bf16 tolerance; fp64 oracle
- Fused attention / linear-attention kernel libraries (FlashAttention-class ports)
- OpenCL-dialect sources: `.cl` kernel bodies, `__kernel`, `get_global_id`, a shim header
  that `#define`s them onto CUDA (S160)
- HIP-CPU, running ported kernels on the host with no GPU (S161)
- A port that "compiles successfully" but whose kernel bodies may be empty (S62, UT5)
- A ported kernel that is **correct but slower** than the CUDA original — grid locality (S179),
  re-read distance (S180), ballot cost (S182), shim cost (S183), per-call API cost (S186),
  a rounding mode emulated in fp64 (S189), a device property counted in a different unit (S191).
  To *attribute* the gap rather than fix a known cause, see `cuda-hip-gap-analysis`
- `__frcp_rz` / `__frcp_rd` / `__frcp_ru`, a directed rounding mode HIP does not ship, or
  `(double)` inside a shim for a `float` intrinsic (S189)
- A shim for a CUDA-only third-party dependency — moderngpu, CUDPP, `thrust::upper_bound`
  standing in for a partition or scan; does it preserve the complexity class? (S190)

---

## CRITICAL SETUP CHECKLIST

**Do these FIRST before any conversion or building** (skip these → cascading failures):

### 1. Check Available Docker Images

```bash
docker images | grep rocm
docker pull rocm/dev-ubuntu-24.04:latest
```

### 2. Create hip_helper.h (CRITICAL)

```bash
# Create Common/hip_helper.h — see reference/api-rewrites.md for full content
sed -i 's|cuda_runtime.h|hip/hip_runtime.h|g' Common/helper_math.h
sed -i 's|cuda_runtime.h|hip/hip_runtime.h|g' Common/helper_cusolver.h 2>/dev/null || true
```

### 3. Always Use --user Flag in Docker

```bash
docker run --rm --user $(id -u):$(id -g) -v $(pwd):/workspace rocm/... hipcc ...
```

### 4. Footgun Environment Variables

```bash
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
export HSA_OVERRIDE_GFX_VERSION=11.5.1   # the AMD target only
export MIOPEN_FIND_MODE=3                 # set BEFORE importing torch
export MIOPEN_FIND_ENFORCE=3
```

---

## Quick Start

### 1. Detect GPU Architecture

```bash
GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
echo "Detected: ${GPU:-No GPU found}"
```

### 2. Convert and Build

```bash
hipify-perl input.cu > output.hip
GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
if [ -n "$GPU" ]; then
    hipcc -I. --offload-arch=$GPU -w -o output output.hip && ./output
else
    hipcc -I. -c -w -o output.o output.hip
fi
```

### 3. Smart Recompile-and-Run

Recompiles automatically when the binary was built for a different GPU arch:

```bash
run_hip() {
    local src="$1" bin="${1%.hip}_hip"
    local current_gpu=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
    if [ -z "$current_gpu" ]; then
        hipcc -I. -c -w -o "${src%.hip}.o" "$src"; return
    fi
    local needs_rebuild=0
    [ ! -f "$bin" ] && needs_rebuild=1
    if [ "$needs_rebuild" -eq 0 ]; then
        local bin_arch=$(strings "$bin" 2>/dev/null | grep -oE 'gfx[0-9]+' | head -1)
        [ "$bin_arch" != "$current_gpu" ] && needs_rebuild=1
    fi
    [ "$needs_rebuild" -eq 1 ] && hipcc -I. --offload-arch=$current_gpu -w -o "$bin" "$src"
    ./"$bin"
}
run_hip myapp.hip
```

### 4. Docker One-Liner

```bash
# Pulls ~20 GB on first run — check docker images | grep rocm first
docker run --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -e LD_LIBRARY_PATH=/opt/rocm/lib \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest bash -c '
        GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
        hipcc -I. --offload-arch=${GPU:?detect with rocminfo} -w -o output output.hip && ./output
    '
```

---

## Conversion Workflow

```
CUDA Project (.cu files)
    ↓
0. [OPTIONAL] Profile project (scripts/profile_cuda_project.py)
    ↓
1. [CRITICAL] Complete setup checklist (see above)
    ↓
1.5 [TRIAGE] Translate or rewrite?  (scripts/triage_kernel_port.py, S121)
    ↓                              ↘ REWRITE → see "Rewrite Path" below
    ↓ TRANSLATE / MIXED
2. hipify-perl conversion (100+ regex patterns)
    ↓ Use parallel processing for 50+ files
    ↓
3. Copy hip_helper.h (replaces helper_cuda.h)
    ↓
4. Add stub main() if kernel-only file (S29)
    ↓
5. Merge multi-file projects (S16)
    ↓
6. proactive_fixes.sh (S67-S71, S79-S89)
    ↓
7. Compile: --offload-arch=$GPU (or -c if no GPU)
    ↓ Expected success rate: 70-85% after proactive fixes
    ↓
8. If error → apply fix patterns → retry (up to 5 attempts)
    ↓
9. Run on target GPU
```

---

## Rewrite Path (S121–S156) — When hipify Does Not Apply

Some CUDA is not translatable. Fused-kernel libraries built on CUTLASS/CuTe and
TMA-class NVIDIA-only hardware (TMA, mbarriers, clusters, warp specialization) have no
construct-for-construct HIP equivalent — hipify emits output that compiles to
nothing useful. These ports are a **rewrite of the same algorithm**.

**Triage first** — do not guess:

```bash
python3 scripts/triage_kernel_port.py /path/to/project
# exit 0 = TRANSLATE (hipify)   1 = MIXED (both)   2 = REWRITE
```

```
REWRITE verdict
    ↓
A. Establish the SPECIFICATION (S121)
   The CUDA source is not it. Find the repo's reference implementation, or the
   paper, or write a reference and validate it on NVIDIA first.
    ↓
B. Decide the correctness bar NOW, not after (S134)
   Bit-exact, or tolerance-based? This changes how you write the kernel.
    ↓
C. Structural replacement (S122, S123)
   TMA → vectorized global↔LDS copies.  Pipelines/mbarriers/clusters/warp
   specialization → __syncthreads() with uniform waves.
   ⚠ Collapsing changes the block size — audit every `if (tid < N)` (S123).
    ↓
D. Layout and budget (S124, S125, S129, S130)
   Fit 64 KB LDS. Pad rows for bank skew. Choose fragment layouts to make
   transposes free. Budget the accumulator→operand LDS round-trips.
    ↓
E. Pin the fragment layouts before wiring them in (S132)
   python3 scripts/wmma_layout_probe.py --ld <your padded ld>
    ↓
F. Match numerics deliberately (S135, S136), add an fp64 oracle (S137),
   set tolerances from measurement (S138)
    ↓
G. Build and ship (S139–S146), then tune (S126, S127)
```

**Scope:** validated on a **wave32** AMD target. wave64 / MFMA kernel rewrites are not covered — see S133 before assuming either way.

---

## Proactive Fix Automation (S67-S71)

**Apply these fixes AFTER hipify but BEFORE building.** Raises first-attempt success to 70–85%.

| Skill | Fix | Impact |
|-------|-----|--------|
| S67 | `threadIdx.x % 32` → `warpSize` + detect warp shuffle reductions needing block reduction rewrite. **wave64 targets only** — on wave32 skip this and see S133 | Prevents order-of-magnitude numerical errors on AMD wave64 |
| S68 | Wrap `cooperative_groups.h` with `#ifdef __HIP_PLATFORM_AMD__` | Fixes header not found |
| S69 | Add `typedef hipTextureObject_t cudaTextureObject_t` | Fixes type mismatches |
| S70 | Comment out `hipProfilerStart/Stop()` | Deprecated on current ROCm; they return `hipErrorNotSupported` |
| S71 | Detect kernel-only files and multi-file dirs | Prevents mis-reported build failures |

```bash
./proactive_fixes.sh /path/to/project
```

See `reference/proactive-fixes.md` for the full script including S79–S89 patterns.

---

## Large Project Conversion (50+ files)

```bash
find . -name "*.cu" -print0 | \
    xargs -0 -P $(nproc) -I {} bash -c 'hipify-perl "{}" > "{}.hip" 2> "{}.warnings.txt"'
cat **/*.warnings.txt | grep "warning:" | sort | uniq -c | sort -rn
```

---

## Scope: What This Skill Covers

### ✅ Automated (No Manual Effort)

| Coverage | HIPIFY % | AI Fixes | Example Projects |
|----------|----------|----------|-----------------|
| Pure runtime API | 100% | 0-2 | vectorAdd, matrixMul, clock |
| SDK helper usage | 90-100% | 1-3 | asyncAPI, simpleStreams |
| Basic textures | 90-100% | 2-4 | simpleTexture |

### ⚠️ Requires Manual Effort

| Feature | HIPIFY % | Time Estimate |
|---------|----------|---------------|
| Multi-file projects | 80-100% | 1-4 hours |
| Cooperative groups (wave64) | 90-100% | 1-2 hours |
| cuBLAS/cuFFT libraries | 70-90% | 2-4 hours |
| Complex textures | 60-90% | 2-4 hours |
| Mipmapped arrays / `tex2DLod` | 0% — API unimplemented on ROCm; emulate (S95) | 2-4 hours |
| Bindless textures (handles stored in memory) | 60-90% — handle is a pointer, not an int (S69) | 1-2 hours |
| WMMA / Tensor Cores | 0% — manual rewrite to rocWMMA (S25, S128–S132) | 1–3 days |
| Shared memory over 64 KB (gfx11 LDS cap) | 0% — restructure the layout (S124, S125) | 1–3 days |
| Numerics divergence (no `tanh`, unspecified GEMM order) | n/a — re-establish the correctness bar (S134–S138) | 0.5–2 days |
| Dual-backend PyTorch extension build | n/a — `torch.version.hip` split (S139–S146) | 2–6 hours |

### 🚫 Blockers (hipify Cannot Automate)

hipify emits nothing usable for these. Four of the six have a documented
replacement path; Dynamic Parallelism and graphics interop remain genuine dead
ends.

| Feature | Reason | Path |
|---------|--------|------|
| Inline PTX assembly | NVIDIA ISA incompatible | rewrite — S10, S135 |
| CUTLASS / CuTe, TMA, mbarriers, clusters, warp specialization | TMA-class NVIDIA-only; no HIP construct | rewrite — S121–S133 |
| Dynamic Parallelism (CDP) | Limited HIP support | none |
| OpenGL/Vulkan/D3D interop | Not supported on Linux ROCm | none |
| NVRTC runtime compilation | Different API (use HIPRTC) | port to HIPRTC |
| cuDNN | Use MIOpen instead | S63–S66 |

### What "Keep the Port Faithful" Does and Does Not Mean

This skill's framing — port the code, keep it faithful, do not fork — is right
for *algorithmic* changes to upstream code. A library optimisation that helps
both vendors belongs upstream, not in `hip_src/` (`cuda-hip-gap-analysis` G15).

**It does not prohibit rewriting code the port itself wrote.**

> Faithfulness is owed to the **upstream algorithm**, not to the port's own
> compatibility layer. Where the port has already substituted an
> implementation — a shim, a compat header, a `*_hip.*` translation unit —
> substituting a better one changes nothing about fidelity to upstream. And if
> the current substitution is **slower than what upstream runs**, fidelity
> *argues for* the rewrite.

`original-snapshot/` stays untouched either way, so the re-port diff is
unaffected. The practical consequence: a slow HIP-only shim needs no
source-platform test before it is replaced — see S190 and the G14 carve-out.

---

## Skills Reference (S1–S191)

> **186 patterns, not 191.** `S57`–`S61` are **unallocated** — they were routed
> to `reference/api-rewrites.md` by an early index and never had bodies there;
> the dangling route was removed in `0163fe5`. The numbers are retired, not
> free: **do not reuse them**, because older copies of this skill routed them
> somewhere. The next free number is **S192**.

| Category | Skills | Where to look |
|----------|--------|---------------|
| Auto (script handles) | S2, S7, S40 | `reference/api-rewrites.md`, `reference/cuda-to-hip-porting-samples.md` |
| Partial (may need manual fixes) | S3, S14, S19, S33–S35, S39, S72 | `reference/api-rewrites.md` |
| Manual / expert | S8, S12, S16, S18, S24–S26 | `reference/api-rewrites.md`, `reference/real-world-examples.md`, `reference/cuda-to-hip-porting-samples.md` |
| Manual / expert — diagnosed from an error message | S36, S37, S42 | `reference/troubleshooting.md` |
| Blockers | S10, S43, S45, S52–S56 | `reference/api-rewrites.md` |
| Blockers — diagnosed from an error message | S41, S44 | `reference/troubleshooting.md` |
| Stub `main()` for kernel-only files | S29 | Conversion Workflow (step 4) above |
| Proof-of-HIP validation — .hip really compiled **and** really emitted device code | S62 | `../../walkthroughs/cuda-to-hip-porting.md` |
| PyTorch / MIOpen | S46, S63–S66 | `reference/ml-inference-porting.md` |
| ONNX / TensorRT | S47 | `reference/fused-custom-op-decomposition.md` |
| Proactive fixes | S67–S71 | `reference/proactive-fixes.md` |
| Header stubs | S73–S78 | `reference/additional-patterns.md` |
| Automation patterns | S79–S86 | `reference/additional-patterns.md` |
| New patterns (cuRAND, syncwarp, Thrust) | S87–S89 | `reference/additional-patterns.md` |
| Third-party stubs (Eigen Tensor, GLM, SGM) | S90–S92 | `reference/additional-patterns.md` |
| CUDA-Sample runtime-API gaps | S93–S94 | `reference/additional-patterns.md` |
| Textures / mipmaps, port validation | S95–S96 | `reference/additional-patterns.md` |
| **wave32 wave size is a build choice** — keep 32 to match NVIDIA; why no macro reports it | **S147** | `reference/additional-patterns.md` |
| Generic GPU stub patterns (SLAM/3D Vision) | S97–S101 | `reference/additional-patterns.md` |
| **Build environment patterns** | **S102–S113** | `reference/makefile-template.md`, `reference/cmake-templates.md` |
| **Docker GPU/test patterns** | **S114–S116** | `reference/makefile-template.md` |
| **Advanced build patterns** — Docker autostart, ONNX Runtime, PyTorch+Warp | **S117–S120** | `reference/advanced-build-patterns.md` |
| **Rewrite path** — triage, TMA, pipeline collapse, LDS budget/banking, registers, stage attribution | **S121–S127** | `reference/arch-specific-kernel-rewrite.md` |
| **rocWMMA** — builtins vs library, free transposes, acc→operand relayout, precision, layout pinning, wave32 vs wave64 | **S128–S133** | `reference/rocwmma-fragment-layouts.md` |
| **Numerics & validation** — correctness bar, rounding match, reference port, fp64 oracle, tolerance setting | **S134–S138** | `reference/numerics-and-validation.md` |
| **PyTorch extension build** — dual backend, HIP flags, arch detect, streams, containers, third-party nvcc flags | **S139–S146** | `reference/pytorch-rocm-extension-build.md` |
| **hipify's library-call gaps** — hipBLAS header path, compute-type vs data-type, enum *value* not translated (runtime-only failure) | **S149** | `reference/api-rewrites.md` |
| **clang-vs-nvcc source hazards** — latent UB g++ tolerated, HIP header macro pollution, `__restrict__` placement | **S148, S150, S151** | `reference/additional-patterns.md` |
| **PyTorch extension ports** — torch's own c10 CUDA→HIP mapping, which hipify-perl does not know | **S164** | `reference/additional-patterns.md` |
| **hipify output defects** — vendored include rewritten to a non-existent path; library headers missing their directory | **S165, S170** | `reference/additional-patterns.md` |
| **clang-vs-nvcc, continued** — spaced `<< <` launches; `std::declval` is host-only | **S166, S167** | `reference/additional-patterns.md` |
| **HIP type-system differences** — `__shared__` needs trivial default construction; explicit vector/`dim3` ctors; opaque builtin index types; silently narrowing vector operators | **S168, S169, S171, S172** | `reference/additional-patterns.md` |
| **HIP-CPU as a second backend** — `warpSize` is hardcoded 64, so wave32 kernels overrun per-warp shared scratch and die inside the heap allocator | **S173** | `reference/additional-patterns.md` |
| **Guard macros hipcc does not define** — `__HIP_PLATFORM_AMD__` comes from a header not the driver; `__CUDACC__`/`__CUDA_ARCH__` are never defined, and widening them can re-enable a legacy fallback | **S174, S175** | `reference/additional-patterns.md` |
| **clang-vs-nvcc, part two** — target attributes must match on explicit instantiation; `__device__` bodies are parsed in the host pass | **S176** | `reference/additional-patterns.md` |
| **HIP warp primitives are 64-bit and checked** — wrong mask is a `__builtin_trap()`, and fixing it with a global macro breaks rocPRIM/hipCUB | **S177** | `reference/additional-patterns.md` |
| **Re-port instead of patching a drifted HIP tree** — and how to make the result auditable | **S178** | `reference/additional-patterns.md` |
| **Launch-configuration locality** — the grid-to-memory mapping a faithful port carries over, which can be badly wrong for a different cache hierarchy | **S179** | `reference/arch-specific-kernel-rewrite.md` |
| **Re-read distance** — the source GPU cached it, the target does not; hold the slice in registers, or make the competing stream non-temporal | **S180** | `reference/arch-specific-kernel-rewrite.md` |
| **`__ldcs`/`__stcs`** — ROCm *does* have an equivalent, hipify drops it, and it miscompiles `__ldcs(x+c)` to `(*x + c)` | **S181** | `reference/additional-patterns.md` |
| **It is the BALLOT that is expensive on gfx11, not the shuffle** — and the DPP rewrite is the wrong remedy | **S182** | `reference/arch-specific-kernel-rewrite.md` |
| **Emulated primitives** — every shim carries a *measured* cost ratio; per-thread exit vs per-wave cost; shims propagate | **S183–S185** | `reference/cooperative-groups-conversion.md` |
| **Host-side runtime cost** — per-call API cost re-priced on the target; capture-per-call; the two runtimes' dynamic-shared-memory ceilings differ | **S186–S188** | `reference/api-rewrites.md` |
| **A missing rounding mode** — HIP ships only `__frcp_rn`; reconstruct `_rz`/`_rd`/`_ru` at the **same width** via an fma residual, not in fp64 | **S189** | `reference/numerics-and-validation.md` |
| **A dependency shim must state both complexity classes** — API parity is not work parity; a partition replaced by a per-element binary search | **S190** | `reference/gpu-library-workarounds.md` |
| **A device property is a unit, not a number** — `multiProcessorCount` counts WGPs while shared memory is per-CU, so a grid sized from the runtime launches half the device | **S191** | `reference/arch-specific-kernel-rewrite.md` |
| **WMMA fragment *shape*** — when the tile width deletes a CUDA tiling configuration | **S152** | `reference/rocwmma-fragment-layouts.md` |
| **Validating against the original** — baseline on NVIDIA, exactness per gate not per backend, calibrate on every backend | **S153–S155** | `reference/numerics-and-validation.md` |
| **Benchmarking a shared/APU GPU** — control measurement, min-over-rounds, per-shape clock warm-up | **S156** | `reference/arch-specific-kernel-rewrite.md` |
| **Port ships its own vector operators** — ambiguous against `HIP_vector_type`'s hidden friends | **S157** | `reference/additional-patterns.md` |
| **Incomplete hipify** — surviving `::cuda*` symbols, un-hipified twin files (`foo_cuda.hip.hpp`) | **S158** | `reference/additional-patterns.md` |
| **Port rewrote its include paths into a tree that does not exist** — nothing compiles | **S159** | `reference/additional-patterns.md` |
| **OpenCL-dialect ports** — `.cl` bodies behind a shim header; hipify does not apply | **S160** | `reference/opencl-dialect-ports.md` |
| **HIP-CPU second backend** — what it catches, and why it cannot run barrier kernels | **S161** | `reference/hip-cpu-backend.md` |
| **Driving a torch extension's kernels without torch** — stub the host-wrapper surface | **S162** | `reference/pytorch-rocm-extension-build.md` |
| **Verifying an embedded-NVIDIA build with no NVIDIA hardware** — cross-compile for the reference arch + `cuobjdump` | **S163** | `reference/additional-patterns.md` |

---

## Build Success Expectations

| Scenario | Success Rate |
|----------|-------------|
| hipify conversion completes | 95–100% of files |
| Standalone build (files with `main()`) | 5–10% |
| CMake multi-file build (portable files) | 40–50% |
| After proactive fixes (S67–S71 + S79–S89) | 70–85% |

**Kernel-only files failing standalone build is NORMAL** — they need linking with a companion main.

---

## Quick Reference

**Common errors and fixes** — `reference/troubleshooting.md` is the canonical
table; go there first for any build or runtime error. It covers S40, S68–S70,
S73, S87, S95, S96, S122–S126, S134–S138, S140, S141, S144, S146, S148–S151,
S154–S160 and S162.

**API mappings** — see `reference/api-rewrites.md`. Key: cuda* → hip*,
`cudaStreamWaitEvent` needs 3rd param `0`, `__shfl_sync` → `__shfl` (no mask).

**Library flags** — see `reference/build-commands.md`. Key: `-lhipblas`,
`-lhipfft`, `-lhiprand`, `-lMIOpen`.

**A benchmark that times a kernel which never ran** — prove the harness can
fail (`cuda-hip-unit-testing` UT5) and the fatbin has instructions (S62, or
`cuda-hip-benchmarking` B4).

---

## Pattern Groups Held in Reference Files

Read the file when its row applies; each documents its patterns in full.

| Patterns | Read | For |
|---|---|---|
| S63–S66 | `reference/ml-inference-porting.md` | ONNX→PyTorch (S63); MIOpen find-mode set before `import torch` (S64); warmup/timed benchmark loop (S65); `HSA_OVERRIDE_GFX_VERSION` where a target needs it (S66) |
| S97–S101 | `reference/additional-patterns.md` | Tensor-accessor stubs (S97); Lie-algebra device qualifiers (S98); rasterization state (S99); strided 2D accessors (S100); qualifier macros (S101) |
| S102–S117 | `reference/makefile-template.md`, `reference/cmake-templates.md`, `reference/advanced-build-patterns.md` | Makefile and CMake integration (S102–S104); test and build hygiene (S105–S112); NFS/setgid and GPU groups (S113, S114); serial GPU tests (S115); custom images (S116, S117) |
| S121–S156 | `reference/arch-specific-kernel-rewrite.md`, `reference/rocwmma-fragment-layouts.md`, `reference/numerics-and-validation.md`, `reference/pytorch-rocm-extension-build.md` | Triage, TMA, LDS budget (S121–S127); rocWMMA layouts and the wave32 carve-out (S128–S133); correctness bar and fp64 oracle (S134–S138, S153–S155); dual-backend builds (S139–S146) |

Rewrite-path work is seeded from a FlashKDA port: a CUTLASS/CuTe attention
library, built for a TMA-class NVIDIA GPU, rewritten for an AMD target and
brought to a passing correctness suite. **wave32 only** — no wave64/MFMA port
was measured.

**Two entry points:**

```bash
python3 scripts/triage_kernel_port.py /path/to/project      # translate or rewrite? (S121)
python3 scripts/wmma_layout_probe.py --ld 136               # pin fragment layouts, your padded ld (S132)
```

**CUDA Graphs capture (PyTorch/HIP)** — guard with
`torch.cuda.is_current_stream_capturing()` before `torch.cuda.synchronize()`,
and use `tensor.to('cpu', non_blocking=True)` for async copies during capture.
Common error: `hipErrorStreamCaptureUnsupported`.

---

## Reference Files

| File | Read when… |
|------|-----------|
| `reference/arch-specific-kernel-rewrite.md` | hipify does not apply: CUTLASS/CuTe, TMA, pipelines, LDS budget, S121–S127 |
| `reference/rocwmma-fragment-layouts.md` | WMMA/Tensor Core porting, fragment layouts, wave32 vs wave64, S128–S133 |
| `reference/numerics-and-validation.md` | Results differ from the CUDA path; setting a defensible tolerance, S134–S138, S153–S155, S189 |
| `reference/gpu-library-workarounds.md` | A third-party CUDA-only dependency has no ROCm equivalent; writing the shim and stating its complexity class, S190 |
| `reference/pytorch-rocm-extension-build.md` | Building a dual-backend PyTorch extension, container dev loop, S139–S146 |
| `reference/api-rewrites.md` | API errors, library linking, S33–S56 patterns |
| `reference/hip_helper.md` | hip_helper.h source — write to Common/hip_helper.h (S40) |
| `reference/proactive-fixes.md` | Full S67–S89 scripts, large-project parallelization |
| `reference/additional-patterns.md` | S73–S101 per-pattern detail and sed commands |
| `reference/eigen-tensor-hip.md` | S90: Eigen Tensor stub for SLAM/tensor porting |
| `reference/glm-hip.md` | S91: GLM stub for 3DGS / SLAM vector math |
| `reference/sgm-hip.md` | S92: SGM stub for stereo matching pipelines |
| `reference/docker-setup.md` | Container setup, GPU passthrough, permission errors |
| `reference/build-commands.md` | hipcc/nvcc flags, CMake config, library linking |
| `reference/hipify-workflow.md` | hipify-perl vs hipify-clang |
| `reference/troubleshooting.md` | Build errors, runtime crashes, Isaac ROS/NITROS |
| `reference/ml-inference-porting.md` | ONNX Runtime → MIGraphX EP (S46), S63–S66 |
| `reference/fused-custom-op-decomposition.md` | TensorRT plugin decomposition (S47) |
| `reference/makefile-template.md` | S102–S116: Makefile patterns, Docker GPU+NFS environment, serial tests |
| `reference/cmake-templates.md` | S103–S104: CMake HIP integration patterns |
| `reference/manual-build-guide.md` | Complete Docker-based build documentation |
| `reference/advanced-build-patterns.md` | S117–S120: Docker daemon autostart, ONNX/PyTorch setup, file exclusion |
| `scripts/onnx-to-pytorch-converter.py` | S63 implementation |
| `scripts/benchmark-template.py` | S65 PyTorch benchmark |
| `scripts/generate_makefile.sh` | S102: Makefile generator |
| `scripts/triage_kernel_port.py` | S121 — translate-vs-rewrite verdict for a project |
| `scripts/wmma_layout_probe.py` | S132 — validate rocWMMA fragment layouts on hardware |
