<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# cuda-hip-benchmarking: End-to-End Walkthrough

This walkthrough demonstrates the **cuda-hip-benchmarking** skill from start to
finish. It assumes the port already compiles and that `cuda-hip-unit-testing` has
confirmed correctness. Follow the steps in order.

---

## Prerequisites

| Requirement | Value |
|-------------|-------|
| Skill | `cuda-hip-benchmarking` (see [skills/cuda-hip-benchmarking/SKILL.md](../skills/cuda-hip-benchmarking/SKILL.md)) |
| Port state | Compiles and links; correctness confirmed by `cuda-hip-unit-testing` |
| ROCm version | A current release |
| AMD GPU | Required for timing (and for proving device code was emitted) |
| NVIDIA box | Optional — needed for the CUDA backend only (B9) |
| `llvm-objcopy`, `llvm-objdump` | In `/opt/rocm/lib/llvm/bin` — add to `PATH` before running Step 4 |

---

## The rule

Every kernel the port ships gets a timed case. Every case verifies something
before it reports a number. The binary is proved to contain device code before
any timing is believed. A benchmark that cannot fail is not evidence.

---

## Step 1: Enumerate Kernels (the Coverage Claim)

Before building anything, establish what you are covering. The naive `grep -c __global__` is wrong — it double-counts `.cu`/`.hip` pairs and counts header declarations as kernels.

```bash
bash skills/cuda-hip-benchmarking/scripts/count_kernels.sh /path/to/port
```

The script separates:
- **Definitions in translation units** (`.hip` / `.cu` files) — these are the kernels the binary actually ships.
- **Definitions in templated headers** — instantiated at build time; coverage here is partial by construction.
- **Declarations only** — not kernels at all.

Report the first number as your coverage denominator. The other two are context, not credit (B1).

**From Open3D:** `grep -c __global__` over the tree returned 120. The defensible numbers were 36 definitions in TUs and 74 in templated headers.

---

## Step 2: Build the Harness by Including the Port's Translation Units

The harness includes the port's `.hip` files directly (B2). This is what makes the numbers describe the shipped code rather than a transcription of it.

```cpp
// bench/open3d_bench.cpp
#if defined(BENCH_CUDA)
#include "open3d/ml/contrib/BallQuery.cu"       // upstream layout
#include "open3d/ml/contrib/IoU.cu"
#elif defined(BENCH_HIP)
#include "BallQuery.hip"                         // port's flat layout
#include "IoU.hip"
#elif defined(BENCH_CPU)
#include "compat_cpu/hip_cpu_compat.h"
#include "BallQuery.hip"
#include "IoU.hip"
#endif
```

The paths differ because ports commonly flatten what upstream keeps in subtrees.
Add a comment; the asymmetry reads as a mistake otherwise.

One harness per group of related TUs — grouping amortises the compile cost.

---

## Step 3: Link Without the Library (`--gc-sections`)

Including the port's TUs pulls in host launch wrappers, which reference the library's internals. Strip them at link time rather than fighting their dependencies (B3):

```bash
# build.sh excerpt
hipcc -ffunction-sections -fdata-sections \
    bench/open3d_bench.cpp \
    -Wl,--gc-sections \
    -I./Common \
    --offload-arch=$GPU_ARCH \
    -o bench/open3d_bench
```

If the library's check macros (`__OPEN3D_CUDA_CHECK`, etc.) are undefined after stripping, define them in the harness rather than dragging in the library's core:

```cpp
// In the harness — correct, not a hack
#define __OPEN3D_CUDA_CHECK(x) HIP_CHECK(x)
```

---

## Step 4: Prove Device Code Was Emitted

This step must run before any timing is recorded. A translation unit whose
kernels sit behind an inactive `#ifdef` compiles perfectly cleanly and contains
no device code at all.

```bash
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:$PATH

bash skills/cuda-hip-benchmarking/scripts/prove_device_code.sh \
    bench/open3d_bench
```

The script checks every object for a `.hip_fatbin` section and counts kernel
symbols within it. Expected output for a good binary:

```
BallQuery.hip.o    fatbin: YES    kernels: 3    instructions: 1847
IoU.hip.o          fatbin: YES    kernels: 2    instructions:  934
```

A TU reporting `fatbin: NO` or `kernels: 0` is a build problem, not a timing
result — stop here and diagnose (B4).

Three traps that make this check report a false zero — all hit in practice:

| Trap | Symptom | Cause |
|---|---|---|
| Disassembling the object directly | Only x86 instructions visible | That is the host side. Device code lives inside `.hip_fatbin`. |
| Tool not on `PATH` | Every file reports "no fatbin" | `llvm-objcopy`/`llvm-objdump` live in `/opt/rocm/lib/llvm/bin`. Missing tool looks identical to empty section. |
| Counting instructions by regex | 0 instructions, non-zero kernel count | Output format is toolchain-dependent. Anchor on the mnemonic. |

---

## Step 5: Give Every Case a Check That Can Fail

A harness that prints PASS when the output buffer is untouched is measuring
`hipMalloc`. Every case needs a check; label it honestly when it is structural (B5).

```cpp
// Good — the check can distinguish a live kernel from a no-op
hipMemset(d_out, 0xFF, N * sizeof(float));
launch_ball_query<<<grid, block>>>(d_in, d_out, N, radius);
hipDeviceSynchronize();

float* h_out = /* copy back */;
int valid = 0;
for (int i = 0; i < N; ++i)
    valid += (h_out[i] >= 0.0f && h_out[i] < radius * radius);
assert(valid > 0 && "BallQuery produced no valid results — kernel may be a no-op");
```

**Confirm the check can actually fail (UT5).** Temporarily replace the kernel
launch with a no-op and verify the assert fires. If it does not, fix the check.

Where an exact check would mean reimplementing the kernel, label the case
`STRUCTURAL` and explain what property it does assert.

---

## Step 6: Measure with Discipline

Clocks, warm-up, and reproducibility — all three must be recorded (B6, B7).

```bash
# run.sh excerpt
GPU_ARCH=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
CLOCK_PINNED=$(rocm-smi --showclktype SCLK 2>/dev/null | grep -c "Perf level")

for case in $(cut -f1 cases.tsv); do
    ./bench/"$case" --warmup 5 --repeats 20 --csv results/"$case".csv
done
```

Record in `results/<machine>/env.txt` **every** input that can change a number:

```
date:          2026-12-17
host:          my-amd-machine
GPU:           Radeon RX 7900 XTX (gfx1100)
ROCm:          6.x.y
clock_pinned:  no          # <-- if clocks float, say so
driver:        amdgpu 6.x
hipcc:         6.x.y
flags:         -O3 --offload-arch=gfx1100
```

A number whose configuration was not recorded cannot be reproduced (B13).
"Never recorded" is a reportable outcome, not an excuse to skip the row.

Warm-up eliminates cold-cache effects. Use `min-of-N` for microsecond-scale
operations — a single unwarmed mean is unreliable at that timescale (G4).

---

## Step 7 (Optional): CPU and NVIDIA Backends

The same harness serves three backends selected at the include block (B9).

### CPU backend (HIP-CPU)

The CPU backend shows whether a kernel produces correct output without a GPU,
and gives a baseline to understand the GPU speedup (B8).

```bash
bash build.sh --backend cpu
./bench/open3d_bench_cpu --case ball_query --n 4096
```

Coverage is partial by construction: a port's colocated host launch wrappers
use chevron syntax (`kernel<<<grid,block>>>`), which g++ cannot parse. Report
which kernels the CPU backend reaches and which it does not.

**HIP-CPU hardcodes `warpSize` to 64** (`cuda-to-hip-porting` S173) — do not
use the CPU results to attribute a wave-size-dependent gap.

### NVIDIA backend

```bash
bash build.sh --backend cuda --cuda-arch=sm_89
./bench/open3d_bench_cuda --case ball_query --n 4096
```

The NVIDIA numbers establish the cross-vendor gap the `cuda-hip-gap-analysis`
skill investigates.

---

## Step 8: Audit the Flags

One flag can be worth several times the runtime. Run this after any build script
change, and record which flags the numbers were taken under (B10, B11).

### `-munsafe-fp-atomics`

```bash
bash skills/cuda-hip-benchmarking/scripts/atomics_isa_probe.sh \
    bench/open3d_bench.hip.o
```

Expected output:

```
global_atomic_add_f32 (safe path):   47 instructions
global_atomic_cmpswap (CAS loop):    0  instructions
-- rebuild with -munsafe-fp-atomics --
global_atomic_add_f32 (native):      47 instructions
global_atomic_cmpswap (CAS loop):    0  instructions
```

If `global_atomic_cmpswap` is non-zero without the flag and drops to zero with
it, the flag is load-bearing — the penalty scales with how many workgroups
contend on the same address.

### nvcc flag spellings (B11)

nvcc wraps the host compiler; `-Xcompiler` and `-Xlinker` prefix host flags.
hipcc passes them directly — strip the wrappers and let `--expt-extended-lambda`
become a no-op (clang does not need it):

```bash
# nvcc
nvcc -Xcompiler -fopenmp -Xlinker -rpath,/usr/local/lib --expt-extended-lambda foo.cu

# hipcc equivalent
hipcc -fopenmp -Wl,-rpath,/usr/local/lib foo.hip
```

---

## Pattern Quick Reference

| B | Pattern | Seeded from |
|----|---------|-------------|
| B1 | Count kernels in TUs separately from kernels in headers | Open3D (36 vs 74) |
| B2 | Include the port's TUs; never transcribe a kernel body | Open3D, nvdiffrast |
| B3 | `--gc-sections` to discard host wrappers | Open3D |
| B4 | Prove device code: `.hip_fatbin` / `cuobjdump`, not exit status | all six |
| B5 | Every case checks something; label STRUCTURAL honestly | Open3D, nvdiffrast |
| B6 | Record clock-pinning state in the artifact | all six |
| B7 | One case table read by both runner and summariser | Open3D, nvdiffrast |
| B8 | CPU backend via HIP-CPU — partial by construction | nvdiffrast, Open3D |
| B9 | One harness, three backends, selected by `#if` | Open3D |
| B10 | `-munsafe-fp-atomics` — can be worth several times the runtime | Open3D, symforce, cuVSLAM |
| B11 | nvcc-as-a-driver flag spellings | Open3D |
| B12 | Port intrinsics in their own compat header, not a shared shim | nvdiffrast, Open3D |
| B13 | `env.txt` records every input that can change a number | OpenCV contrib |
| B14 | List a dependency shim's entry points; mark which benchmarks reach | k2 |

---

## Troubleshooting

| Problem | Action |
|---------|--------|
| `fatbin: NO` for a TU | Kernels behind inactive `#ifdef` — check preprocessor macros (B4) |
| Check always passes | Harness is measuring `hipMalloc` — add a mutation test (UT5, B5) |
| Coverage count inflated | Grep counted header declarations — use `count_kernels.sh` (B1) |
| Link fails after including TUs | Host wrappers drag in library core — use `--gc-sections` (B3) |
| Numbers changed after build script edit | A flag changed — re-measure and re-audit with `atomics_isa_probe.sh` (B10) |
| CPU backend misses half the kernels | Chevron syntax in host wrappers — normal, report partial coverage (B8) |
| `llvm-objcopy` not found | Add `/opt/rocm/lib/llvm/bin` to `PATH` (B4) |
| Upstream benchmark numbers don't reproduce | Treat upstream claims as hypotheses — build the harness, then compare (B13) |

For full patterns and reference, see:
- [reference/benchmark-patterns.md](../skills/cuda-hip-benchmarking/reference/benchmark-patterns.md)
- [reference/harness-construction.md](../skills/cuda-hip-benchmarking/reference/harness-construction.md)
- [reference/measurement-discipline.md](../skills/cuda-hip-benchmarking/reference/measurement-discipline.md)
