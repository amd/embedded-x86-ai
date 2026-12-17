---
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
name: cuda-hip-benchmarking
version: "0.1.0"
description: >-
  Builds a GPU performance benchmark suite for a CUDA-to-HIP port: one case per
  kernel, timing the kernels the port actually ships rather than transcriptions
  of them, with a check on every case so a plausible-looking number cannot come
  from a kernel that did nothing. Covers harness construction by including the
  port's own translation units, proving device code was emitted before trusting
  any timing, the build flags that differ between hipcc and nvcc and the one that
  can be worth several times the runtime, running the same kernels on a CPU backend, and the
  measurement discipline that keeps a number defensible. Pairs with
  cuda-to-hip-porting (how the code changes) and cuda-hip-unit-testing (how a
  change is proven correct); this skill is how the port is measured. Use when:
  benchmark a HIP port, kernel coverage, performance numbers, how fast is the
  ported kernel, GPU vs CPU benchmark, is this kernel actually running,
  munsafe-fp-atomics, HIP benchmark, nvcc vs hipcc flags, benchmark harness.
---

# cuda-hip-benchmarking

How a CUDA-to-HIP port gets measured.

**The rule:** every kernel the port ships gets a timed case, every case verifies
something before it reports a number, and the binary is proved to contain device
code before any of it is believed. A benchmark that cannot fail is not evidence.

This is the third skill in the set. `cuda-to-hip-porting` changes the code,
`cuda-hip-unit-testing` proves each change is correct, this skill measures what
the result costs, and `cuda-hip-gap-analysis` works out what that cost means. They share a failure mode — a port that "compiles" but
emits nothing, a test that "passes" against an oracle that cannot fail, a
benchmark that "times" a kernel that did not run — and each skill carries the
countermeasure for its own stage.

---

## Scope bar (read this first)

| This skill DOES | This skill does NOT |
|---|---|
| Time every kernel the port's TUs define | Prove the library's end-to-end throughput |
| Prove device code exists before timing it | Replace the library's own benchmarks |
| Give per-kernel GPU / CPU / NVIDIA comparisons | Tune or optimise the kernels |
| Make each number reproducible and falsifiable | Produce marketing figures |

A benchmark number from this skill means "this kernel, on this input, on this
machine, took this long, and it demonstrably ran." Nothing stronger. That is
already far more than most ported benchmarks can claim.

---

## The claim that keeps turning out to be false

Across **six** libraries run through this workflow — opencv_contrib, spconv,
colmap, k2, nvdiffrast, Open3D — the same pattern recurred: the repository
advertises benchmark numbers that **cannot be reproduced from the repository**,
because the harness that produced them is not in it, the inputs are not
specified, or the numbers predate the code by several releases.

Treat an upstream performance claim as a hypothesis, not a baseline. Build the
harness, then compare. If the delta is large, suspect your harness first and the
claim second — but do suspect the claim.

---

## Workflow

```
1. ENUMERATE the kernels           scripts/count_kernels.sh
   __global__ definitions in TUs vs in headers -- they are NOT the same number,
   and reporting the wrong one overstates coverage (B1)
   Dependency shims are host-side glue and appear in NO kernel census;
   list their entry points separately (B14)
      ↓
2. BUILD the harness by INCLUDING the port's TUs, not copying their bodies (B2)
      ↓
3. Make it LINK without the library  --gc-sections (B3)
      ↓
4. PROVE device code was emitted     scripts/prove_device_code.sh  (B4)
   A TU whose kernels sit behind an inactive #ifdef compiles perfectly cleanly
      ↓
5. Give every case a CHECK that can fail (B5)
      ↓
6. MEASURE with the clock and contention caveats recorded (B6, B7)
   env.txt carries EVERY input that can change a number, external deps included;
   a number whose configuration was not recorded cannot be reproduced later (B13)
      ↓
7. Optionally: CPU backend (B8) and NVIDIA backend (B9) from the same harness
      ↓
8. AUDIT the flags -- one of them can be worth several times the runtime
   (B10, scripts/atomics_isa_probe.sh)
```

---

## Pattern index (B series)

Numbered **B1, B2, …**, distinct from the porting skill's S-series and the
testing skill's UT-series. Full entries in `reference/benchmark-patterns.md`.

| B | Pattern | Seeded from |
|----|---------|-------------|
| B1 | Count kernels in TUs separately from kernels in headers | Open3D (36 vs 74) |
| B2 | Include the port's translation units; never transcribe a kernel body | Open3D, nvdiffrast |
| B3 | `--gc-sections` to discard host wrappers that drag in the whole library | Open3D |
| B4 | Prove device code: `.hip_fatbin` / `cuobjdump`, not exit status | all six |
| B5 | Every case checks something; mark STRUCTURAL honestly where it cannot — and a check that *can* fail may still be blind | Open3D, nvdiffrast |
| B6 | Record clock pinning state in the artifact, not the commit message | all six |
| B7 | Reproducibility: one case table, read by both runner and summariser | Open3D, nvdiffrast |
| B8 | CPU backend via HIP-CPU — what it can and cannot tell you | nvdiffrast, Open3D |
| B9 | One harness, three backends, selected by `#if` on the include block | Open3D |
| B10 | `-munsafe-fp-atomics` — can be worth several times the runtime, verified at the ISA level; the contention predictor | Open3D, symforce, cuVSLAM |
| B11 | nvcc is a driver: `-Xcompiler` / `-Xlinker`, and the lambda flags | Open3D |
| B12 | Don't put a port's intrinsics in a shared shim header | nvdiffrast, Open3D |
| B13 | `env.txt` records every input that can change a number; "never recorded" is a reportable outcome | OpenCV contrib |
| B14 | List a dependency shim's entry points and mark which the benchmarks reach | k2 (1 of 5 reached, and it was the failing row) |

---

## The four things that most often make a benchmark wrong

**1. The kernel never ran.** `hipcc` exits 0 for a translation unit whose kernels
are all behind an inactive `#ifdef`. The object file is valid and contains no
device code at all. Always run `scripts/prove_device_code.sh` before quoting a
number. (B4)

**2. The check cannot fail.** A harness that prints PASS when the output buffer
is untouched is measuring `hipMalloc`. Mutate a kernel to a no-op and confirm the
case goes red — `cuda-hip-unit-testing` UT5 is exactly this test. (B5)

**3. The coverage figure counts the wrong thing.** `grep -c __global__` over a
tree double-counts `.cu`/`.hip` pairs and includes header declarations. Separate
*definitions in translation units* from *definitions in templated headers*; a
suite can legitimately cover the first and not the second, but it must say so.
(B1)

**4. A build flag changed and the numbers did not.** Shared build scripts get
edited; a one-line flag change can move a third of the suite. Re-measure after
any change to the shared builder, and record which flags the numbers were taken
under. (B10)

---

## Reference

| File | What it covers |
|---|---|
| `reference/benchmark-patterns.md` | The B catalogue, one entry per distinct problem |
| `reference/harness-construction.md` | Including TUs, `--gc-sections`, the three-backend `#if`, stub definitions |
| `reference/measurement-discipline.md` | Clocks, warm-up, repeats, CI, what to record and where |

## Scripts

| File | What it does |
|---|---|
| `scripts/count_kernels.sh` | Kernel census: definitions in TUs vs headers vs declarations, so the coverage claim is defensible (B1) |
| `scripts/prove_device_code.sh` | Per-object device-code proof on both toolchains — `.hip_fatbin` + symbol counts on HIP, `cuobjdump -elf` on CUDA (B4) |
| `scripts/atomics_isa_probe.sh` | Counts `global_atomic_add_f32` vs `global_atomic_cmpswap` with and without `-munsafe-fp-atomics` (B10) |

## Cross-references

| Need | See |
|---|---|
| Prove a harness can fail (no-op mutation) | `cuda-hip-unit-testing` UT5 |
| Set a tolerance when bit-exact parity is unreachable | `cuda-to-hip-porting` S134, S138 |
| Measure on a shared/APU GPU with a control | `cuda-to-hip-porting` S156 |
| HIP-CPU hardcodes `warpSize` to 64 | `cuda-to-hip-porting` S173 |
| Proof that a `.hip` really compiled | `cuda-to-hip-porting` S62 |
| **Attribute a gap once you have the number** | **`cuda-hip-gap-analysis`** |
| A ceiling before claiming "% of peak" | `cuda-hip-gap-analysis` G5 |
| The noise floor, before calling a delta a regression | `cuda-hip-gap-analysis` G3 |

---

**Status:** v0.1.0. B1–B14 authored from six libraries (opencv_contrib, spconv,
colmap, k2, nvdiffrast, Open3D). The three-backend harness (B9) and the atomics
probe (B10) are validated on Open3D; the CPU backend (B8) is validated on
nvdiffrast and Open3D and is **partial by construction** — see the entry for why
a port's host launch wrappers block it.
