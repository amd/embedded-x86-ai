<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# cuda-to-hip-porting: End-to-End Walkthrough

This walkthrough demonstrates the **cuda-to-hip-porting** skill from start to finish on a
real CUDA sample project. Follow these steps in order.

---

## Prerequisites

| Requirement | Value |
|-------------|-------|
| Skill | `cuda-to-hip-porting` (see [skills/cuda-to-hip-porting/SKILL.md](../skills/cuda-to-hip-porting/SKILL.md)) |
| ROCm version | A current release. Support for a newly released target lands in the newest ROCm first. |
| GPU arch | Run `rocminfo \| grep -m1 -oE "gfx[0-9a-f]+"` to detect yours. `amdgpu-arch` is not on `PATH` in the ROCm images and reports an arch even when the GPU is unusable — see `skills/cuda-to-hip-porting/reference/docker-setup.md` |
| Docker image | `rocm/dev-ubuntu-24.04:latest` (recommended; use `docker images \| grep rocm` to check what's cached) |
| hipify-perl | Included in ROCm; verify with `hipify-perl --version` |

---

## Pick Your Track First

Not all CUDA is translatable. Run the triage before anything else:

```bash
python3 skills/cuda-to-hip-porting/scripts/triage_kernel_port.py /path/to/cuda/project
# exit 0 = TRANSLATE    1 = MIXED    2 = REWRITE
```

| Verdict | Track |
|---------|-------|
| TRANSLATE | **Track A** — Steps 0–5 below (hipify workflow) |
| MIXED | Track A for the portable/host layer, **Track B** for the blocked kernels |
| REWRITE | **Track B** only — running hipify on these files wastes a day |

Track A is the rest of this document. **Track B** starts at
[Track B: Architecture-Specific Kernel Library](#track-b-architecture-specific-kernel-library-no-hipify).

---

## Step 0: Profile the CUDA Project (Optional but Recommended)

Run the profiler to understand scope before converting anything:

```bash
# From the root of the skills tree
python3 skills/cuda-to-hip-porting/scripts/profile_cuda_project.py /path/to/cuda/project \
  --json thisproject.json \
  --md   thisproject.md
```

The profiler identifies blockers (inline PTX, WMMA, CDP, graphics interop), required libraries,
and estimates porting effort. Output guides your conversion strategy.

**When to use:** Unknown codebases, projects with 50+ `.cu` files, or library-heavy code.

---

## Step 1: Setup Checklist (Do This FIRST)

Skipping these steps causes cascading build failures.

### 1a. Check available Docker images

```bash
# Avoid a 15 GB pull if an image already exists
docker images | grep rocm
```

### 1b. Create `hip_helper.h`

This file **must exist** before running hipify:

```bash
# Copy the pre-built helper from the skill reference
# Ask the skill to create hip_helper.h from reference/hip_helper.md:
# "Read reference/hip_helper.md and write the C++ code block to Common/hip_helper.h"

# Also update existing Common/ headers
sed -i 's|cuda_runtime.h|hip/hip_runtime.h|g' Common/helper_math.h
sed -i 's|cuda_runtime.h|hip/hip_runtime.h|g' Common/helper_cusolver.h  # if it exists
```

### 1c. Always use `--user` in Docker

```bash
# CORRECT — files remain owned by you
docker run --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest bash
```

---

## Step 2: hipify-perl Conversion

### Single file

```bash
hipify-perl input.cu > output.hip
```

### Whole project (parallel — much faster for 50+ files)

```bash
CORES=$(nproc)
find . -name "*.cu" -print0 | \
    xargs -0 -P $CORES -I {} bash -c 'hipify-perl "{}" > "{}.hip" 2> "{}.warnings.txt"'

# Review conversion warnings in aggregate
cat **/*.warnings.txt | grep -v "^$" | sort | uniq -c | sort -rn | head -30
```

---

## Step 3: Apply Proactive Fixes (S67–S71)

Run this **immediately after hipify, before the first build**. It fixes the most common
post-hipify issues automatically and raises first-attempt build success to 70–85%.

```bash
# Full script in reference/proactive-fixes.md — copy it to your project root
./proactive_fixes.sh /path/to/converted/project
```

What the script does:
- **S67** — Replaces hardcoded warp size `32` → `warpSize` (prevents silently wrong reductions on wave64 targets)
- **S68** — Wraps `cooperative_groups.h` includes with `#ifdef __HIP_PLATFORM_AMD__`
- **S69** — Adds `typedef hipTextureObject_t cudaTextureObject_t;` where needed
- **S70** — Comments out `hipProfilerStart/Stop()` (deprecated in current ROCm)
- **S71** — Detects kernel-only files and multi-file project directories

---

## Step 4: Build with hipcc

### Auto-detect GPU and compile

```bash
GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
echo "Target GPU: ${GPU:-none detected}"

if [ -n "$GPU" ]; then
    hipcc -I./Common --offload-arch=$GPU -w -o sample sample.hip
else
    # No GPU present — compile-only to check for errors
    hipcc -I./Common -c -w -o sample.o sample.hip
    echo "Compile-only mode (no GPU detected)"
fi
```

### CMake projects (better success rate)

```bash
cmake -B build -DCMAKE_CXX_COMPILER=hipcc
cmake --build build --parallel $(nproc)
```

### Expected success rates

| Scenario | Success Rate |
|----------|-------------|
| hipify completes | 95–100% of files |
| Standalone build (files with `main()`) | 5–10% |
| CMake multi-file build (portable files) | 40–50% |
| With proactive fixes (S67–S71) applied | 70–85% |

Kernel-only files (no `main()`) failing standalone is **normal and expected** — they need
linking with a companion main file.

---

## Step 5: Verify on AMD GPU

```bash
# Run the built binary
./sample

# For Docker environments
docker run --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest ./sample
```

### Proof-of-HIP validation (S62)

Two separate questions, and the second is the one that bites.

**(a) Were the `.hip` files the ones built** (not auto-hipified from `.cu` at build time)?

```bash
# Move .cu files out of tree, then build — proves .hip files are in use
mv /path/to/cuda/project/src src_cuda_backup
cmake --build build --parallel $(nproc)
# Build succeeds → .hip files confirmed
```

**(b) Did they emit any device code?** Step (a) cannot tell a real kernel from an empty
one, and "compiles successfully" is not evidence. The `ohm` port shipped **all 12 kernels
as `__global__ void X(...) {}`** — 131 lines, zero device instructions — and passed (a)
for as long as it existed. Extract the fatbin and count:

```bash
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:$PATH   # see trap 2
hipcc --offload-arch=$GPU_ARCH -c foo.hip -o foo.o
llvm-objcopy --dump-section=.hip_fatbin=foo.fatbin foo.o /dev/null
clang-offload-bundler --unbundle --type=o \
    --targets=hipv4-amdgcn-amd-amdhsa--the AMD target \
    --input=foo.fatbin --output=foo.gcn
llvm-objdump -d --triple=amdgcn-amd-amdhsa --mcpu=the AMD target foo.gcn | less
```

A translation unit with no `.hip_fatbin` section emitted no device code at all. One whose
disassembly is a handful of instructions per kernel is a stub. Report **instructions and
kernel count per file**, and make it part of the build script so it cannot be skipped.

Three ways this check reports a **false zero** — all three were hit in practice, and each
looks exactly like "the port is empty":

| Trap | Symptom | Cause |
|---|---|---|
| Disassembling the object directly | `llvm-objdump -d foo.o` shows only x86 | That is the *host* side. The device code is inside `.hip_fatbin` and must be extracted first. |
| Tool not on `PATH` | *Every* file reports "no fatbin" | `llvm-objcopy`/`llvm-objdump` live in `/opt/rocm/lib/llvm/bin`, which some images (notably PyTorch ones) do not add to `PATH`. A missing tool and an empty section are indistinguishable unless you check. |
| Counting instructions by regex | 0 instructions but a non-zero kernel count | Output format is toolchain-dependent: some emit `addr: insn`, others `\tinsn  // addr`. Anchor on the mnemonic, and treat "kernels > 0 but instructions == 0" as a bug in the counter, not a finding. |

The dynamic counterpart is a mutation test — gut the kernel and require the harness to
fail (`cuda-hip-unit-testing` UT5). (b) proves the code exists; UT5 proves your test would
notice if it did not.

---

## Track B: Architecture-Specific Kernel Library (No hipify)

For a `REWRITE` verdict: CUTLASS/CuTe source on TMA-class NVIDIA-only hardware features.
Worked end to end on FlashKDA (a TMA-class NVIDIA GPU → an AMD target): full
correctness suite passing, and comfortably ahead of the Triton baseline on the
same part.

**Scope:** wave32. wave64 / MFMA rewrites are not covered — see S133.

### B1. Confirm the verdict and read the blocker list

```bash
python3 skills/cuda-to-hip-porting/scripts/triage_kernel_port.py /path/to/project --verbose
```

Every blocker maps to the S-number that replaces it. If the report warns that no
reference implementation was found, stop and deal with that first — you have
nothing to port against.

### B2. Establish the specification (S121)

The CUDA source is *not* the spec; it encodes how the algorithm was expressed on
TMA-class NVIDIA. Find the repo's reference implementation (kernel libraries usually ship
one, because that is how they test), or the paper, or write one and validate it
on NVIDIA hardware before you touch HIP.

### B3. Decide the correctness bar now (S134)

Before writing kernel code, answer: can this be bit-exact on AMD? If the source
uses `tanh.approx.f32`, or its accuracy depends on GEMM accumulation order, the
answer is no — and that changes how you write both kernel and tests.

```python
def assert_match(actual, expected, msg="", tol=None):
    """Exact equality on CUDA; relative-RMS tolerance on ROCm."""
    if not IS_ROCM:
        assert torch.equal(actual, expected), f"{msg}: {_detail(actual, expected)}"
        return
    tol = DEFAULT_TOL if tol is None else tol   # not `tol or DEFAULT_TOL`: that
                                                # silently discards tol=0
    assert torch.isfinite(actual.float()).all(), f"{msg}: output contains NaN/Inf"
    assert err_ratio(actual, expected) <= tol, ...
```

Abridged. The full version — shape check, the evidence the failure message must
carry, and why the NVIDIA bar stays exact — is S134 in
[reference/numerics-and-validation.md](../skills/cuda-to-hip-porting/reference/numerics-and-validation.md).

### B4. Structural replacement (S122, S123)

| TMA-class NVIDIA | gfx11 |
|--------|-------|
| `SM90_TMA_LOAD` / `make_tma_copy` | vectorized 16 B global↔LDS copies + **explicit tail predication** |
| `PipelineTmaAsync`, mbarriers, clusters | `__syncthreads()` |
| warp specialization (LOAD/MMA/STORE) | uniform waves, one code path |

> ⚠️ **Collapsing changes the block size.** Audit every `if (tid < N)` bulk load —
> an idiom correct at 256 threads silently skips rows at 128, and the symptom is
> all-NaN output on the first hardware run. Stride by the block-size constant.
> ```bash
> grep -nE 'if\s*\(\s*(tid|threadIdx\.x)\s*<' csrc/<arch>/*.h
> ```

### B5. Fit the LDS budget (S124, S125)

```cpp
static_assert(sizeof(K2Lds<CHUNK, D>) <= 64 * 1024,
              "exceeds gfx11 per-workgroup LDS");

static constexpr int kPad16 = 8;   // bank skew, and keeps rows 16 B-aligned
__host__ __device__ constexpr int lds_ld(int cols) { return cols + kPad16; }
```

Drop the pipeline stages, stream once-per-step operands straight into fragments,
write results register→global, union disjoint buffers.

### B6. Pin the fragment layouts before wiring them in (S129, S132)

```bash
python3 skills/cuda-to-hip-porting/scripts/wmma_layout_probe.py --ld 136   # your padded ld (FlashKDA: 128 + kPad16)
```

Tabulate every product and choose operand layouts so transposes are free —
rocWMMA reads a row-major tile as a `col_major` operand. Budget for the
accumulator→operand LDS round-trips (S130); they have no gfx11 shortcut.

### B7. Match numerics, then build the oracle (S135–S138)

Port the reference to the same AMD builtins the kernel uses, add an independent
fp64 oracle, self-check the oracle against a sequential formulation, and set both
tolerances from a measured sweep — not from what makes the suite green.

### B8. Build and iterate (S139–S146)

```bash
docker/run.sh bash -c 'FLASH_KDA_HIP_ARCHS=the AMD target pip install -v --no-build-isolation -e .'
docker/run.sh python -m pytest tests/ -x
```

`--no-build-isolation` is mandatory: without it `torch.version.hip` is `None` at
`setup.py` time and the build silently selects the NVIDIA branch.

### B9. Tune (S126, S127)

```bash
# per-stage attribution without a profiler
FLASH_KDA_EXTRA_HIP_FLAGS="-DBLOCK_LEVEL_K2=-1" pip install --no-build-isolation -e .

# registers and spills
hipcc --offload-arch=$GPU_ARCH -Rpass-analysis=kernel-resource-usage -c csrc/gfx11/fwd_launch.hip
```

Measure before tuning — in FlashKDA the kernel carrying all the awkward LDS
round-trips was *not* the one dominating runtime.

---

## Troubleshooting

Excerpt, scoped to the steps above. The canonical table is
[reference/troubleshooting.md](../skills/cuda-to-hip-porting/reference/troubleshooting.md).

| Error | Action |
|-------|--------|
| hipify output empty/nonsense for a `.cu` | Arch-specific source — run the triage, use Track B (S121) |
| `local memory (NNNNN) exceeds limit (65536)` | Over the 64 KB LDS cap — Step B5 (S124) |
| All-NaN output on first hardware run | Block-size-dependent `if (tid < N)` load — Step B4 (S123) |
| `torch.equal` fails only on ROCm | Expected — Step B3 (S134–S138) |
| `no viable conversion` inside rocWMMA headers | Add `-U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__` (S140) |
| Segfault in the first `hipMalloc` in a container | `--tmpfs /tmp:exec` (S144) |
| `'checkCudaErrors' undeclared` | `hip_helper.h` missing — see Step 1b |
| `cooperative_groups.h not found` | Apply S68 fix — see Step 3 |
| `hipProfilerStart` returns error | Apply S70 fix — see Step 3 |
| `undefined reference to 'main'` | Normal for kernel-only files — link with main |
| Build succeeds but wrong results | Check S67 (wave size 32 → warpSize) |
| The AMD target crashes at runtime | Requires current ROCm — see Prerequisites |

For full error patterns and fixes, see:
- [reference/troubleshooting.md](../skills/cuda-to-hip-porting/reference/troubleshooting.md)
- [reference/docker-setup.md](../skills/cuda-to-hip-porting/reference/docker-setup.md)
- [reference/api-rewrites.md](../skills/cuda-to-hip-porting/reference/api-rewrites.md)
