<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Benchmark patterns (B series)

One entry per distinct problem encountered benchmarking a CUDA-to-HIP port.
Each entry states the symptom, the cause, and the fix, and names the library it
came from so the claim can be checked.

---

### B1 — Count kernels in translation units separately from kernels in headers

**Symptom.** A coverage claim of "36 of 36 kernels, complete" that is really 36
of 74.

**Cause.** `grep -rc "__global__"` over a port tree counts three different things
as one:

| What | Open3D | Why it is not a kernel to benchmark |
|---|---:|---|
| Definitions in `.hip` translation units | 36 | these are the target |
| Definitions in templated headers | 38 | instantiated by dispatch macros; reachable only through the library |
| Duplicate `.cu` copies of the same TU | 34 | the same kernel counted twice |
| Declarations (no body) | 21 | not a definition at all |

The naive total was **120**; the defensible numbers are **36 in TUs** and **74
definitions overall**.

**Fix.** Report both, and say which the suite covers:

> 36 kernels — every kernel defined in the port's translation units. A further 38
> `__global__` definitions live in templated headers instantiated by the dtype
> dispatch and are not covered. Against all 74, coverage is 49%.

`scripts/count_kernels.sh` produces this census. A coverage number without this
breakdown is not checkable, and the natural error direction is to overstate.

*Seen in: Open3D.*

---

### B2 — Include the port's translation units; never transcribe a kernel body

**Symptom.** The benchmark and the shipped library drift apart silently. The
numbers describe code nobody runs.

**Cause.** The quickest way to benchmark a kernel is to copy its body into the
harness. The copy then has no relationship to the port except at the moment it
was made.

**Fix.** `#include` the port's actual `.hip` file into the harness:

```c++
#include "TrilinearDevoxelize.hip"     // the kernels the port ships
```

This forces three further problems into the open — host wrappers that will not
link (B3), launch syntax the CPU backend cannot parse (B8), and backend
selection (B9) — each of which is real and worth confronting rather than
sidestepping by copying.

Two nvdiffrast harnesses (`legacy/ball_query_bench.cpp`, `legacy/knn_bench.cpp`)
predate this rule and were parked rather than deleted, precisely because their
inlined bodies can no longer be shown to match the port.

*Seen in: Open3D, nvdiffrast.*

---

### B3 — `--gc-sections` to discard host wrappers that drag in the whole library

**Symptom.** A dozen undefined symbols from code the benchmark never calls:

```
undefined reference to open3d::core::Tensor::Tensor(...)
undefined reference to open3d::core::SizeVector::SizeVector(...)
```

**Cause.** Libraries routinely put the host launch wrapper in the same
translation unit as the kernel. Including the TU to reach the kernel also pulls
in the wrapper, which constructs the library's own types.

**Fix.** Give every function its own section and let the linker drop the
unreferenced ones:

```
-ffunction-sections -fdata-sections -Wl,--gc-sections
```

This is **required, not tidy**: the wrappers are unreachable from the harness, so
discarding them is sound. It does not help with the CPU backend, where the parse
happens before the link (B8).

*Seen in: Open3D.*

---

### B4 — Prove device code was emitted; exit status does not

**Symptom.** Every TU compiles, the suite runs, the numbers look plausible, and
nothing was ever executed on the GPU.

**Cause.** A translation unit whose kernels all sit behind an inactive `#ifdef`
compiles perfectly cleanly and produces a valid object file containing **no
device code**. This is the single most dangerous failure in the whole workflow,
because every signal says success.

**Fix.** Check the object, not the exit code.

| Toolchain | Proof |
|---|---|
| HIP | `.hip_fatbin` section present in the object (`readelf -SW`), and a non-zero `__device_stub` symbol count |
| CUDA | `cuobjdump -elf <obj> \| grep -c '\.text\._Z'` — the per-kernel device text sections |

`scripts/prove_device_code.sh` does both across a tree and reports
`kernels=N no-fatbin=M`. Any `no-fatbin` above zero invalidates the
corresponding numbers.

**A warning from doing this wrong.** An early run of this check reported "all
NO" and nearly triggered a pointless investigation. The script was writing
objects into a directory that did not exist, with stderr sent to `/dev/null`, so
every compile failed silently and every object was missing. **Check the return
code of the compile inside the proof script**, or the proof proves nothing. A
proof tool that cannot distinguish "no device code" from "no file" is worse than
none, because it is believed.

*Seen in: all six libraries.*

---

### B5 — Every case checks something, and STRUCTURAL is said out loud

**Symptom.** A green suite that would stay green with the kernels removed.

**Fix.** Each case verifies something before any timing is reported. Strongest
first:

| Check | Example |
|---|---|
| Exact identity | convex combination of a constant must return that constant |
| Conservation | a gradient scatter must preserve the total |
| Host recomputation | every emitted neighbour re-checked against the radius |
| Round trip | pose → transformation → pose recovers the input |
| Known-optimal input | source == target under identity correspondence ⇒ residual 0, all inliers |
| Range | an IoU must lie in [0, 1] |

Where an exact oracle would mean reimplementing the thing being measured, say so
in the output and in the table — mark the case **STRUCTURAL**, meaning the kernel
ran and wrote bounded, finite output, and nothing more. Four of Open3D's 36 are
STRUCTURAL. Honest and labelled beats a check that cannot fail.

**Writing the checks is where the bugs turn up — usually in the benchmark.** The
three found in Open3D were all harness bugs, not port bugs:

- Box strides are not uniform across kernels: `IoUBev` and `Nms` index `*5`,
  `IoU3d` indexes `*7`. Feeding 7-wide boxes to all of them produced 256,208
  out-of-range IoU values.
- The registration accumulators are the reverse of what the `kReduceDim` comment
  implies — `[27]` is the residual, `[28]` the inlier count. The kernels were
  correct; the harness read them backwards and reported "inliers 0".
- The information-matrix diagonal sits at `{0,2,5,9,14,20}`, not
  `{0,6,11,15,18,20}`. The case had been **passing for the wrong reason**.

Also beware checking the caller's job: Open3D's transform kernels write only the
rotation block, which `TransformationConverterImpl.h` states outright.

**A check that *can* fail may still be blind to the thing you are changing.**
Stronger than STRUCTURAL is not the same as sufficient. nvdiffrast's texture
cases use the strongest check in the table — exact identity, a constant texture
must survive filtering, since every filter is a convex combination of texels.
That check is genuinely good, and it is **blind to rounding mode**: an arm built
with a deliberately *wrong* rounding mode also reported `check: PASS`, because
with a constant texture every rounding produces the same convex combination.

> A correctness gate that passes a known-wrong variant is not validating the
> property you care about. Name what the gate covers, and verify what it does
> not by other means.

The honest move is one sentence in the case table saying what the check does and
does not cover, and a separate proof for the rest — here an exhaustive domain
enumeration (`cuda-hip-unit-testing` UT9), which is what the landed fix's
correctness actually rests on.

*Seen in: Open3D, nvdiffrast.*

---

### B6 — Record clock state in the artifact, not in your head

**Symptom.** Numbers that cannot be compared across runs or machines.

**Cause.** Pinning `power_dpm_force_performance_level` needs root, which a
container usually lacks. The run still happens, at whatever clocks the governor
chose.

**Fix.** Do not block on it — stamp it. Every `env.txt`, `summary.md` and
`RESULTS.md` carries `clocks: UNPINNED`, which propagates into every table
generated from them, so a reader cannot pick up the number without the caveat.
Provide an explicit opt-in (`BENCH_ALLOW_UNPINNED=1`) so the default is still to
fail loudly.

Clock state is the field most often missing, not the only one that matters —
**B13** is the full list, and the case where `env.txt` carried *only* the
platform name.

*Seen in: all six libraries.*

---

### B7 — One case table, read by both the runner and the summariser

**Symptom.** The summary and the suite disagree about what ran.

**Fix.** A single `cases.tsv` — case, binary, args, TU, kernel — read by both
`run.sh` and `summarize.py`. Neither can invent or drop a case.

Guard the parse: a missing trailing newline silently drops the last row. Count
the rows the runner saw and fail if it disagrees with `wc -l`.

**Order the artifact deliberately and remember which way.** `RESULTS.md`
accumulates runs newest-first. Comparing two runs by parsing it without
accounting for that silently compares the old run against itself and reports "no
change" — which is exactly what happened when checking whether a build-flag
change had moved anything. It had — a substantial fraction of the cases, several
of them dramatically.

*Seen in: Open3D, nvdiffrast.*

---

### B8 — The CPU backend: what it can and cannot tell you

[HIP-CPU](https://github.com/ROCm/HIP-CPU) runs the **same kernel source** on the
CPU. Binaries should be suffixed `_cpu` and report `backend=cpu`, so a CPU timing
can never be mistaken for a GPU one.

**What it is good for:** a portability smoke test, and an order-of-magnitude
GPU/CPU comparison that occasionally inverts informatively. A few of one
library's CPU-capable cases are *faster on the CPU* — `NmsGreedyKeepKernel` is a
single-threaded sweep launched `<<<1, 1>>>`, so the GPU runs it on one lane of
one wavefront and loses badly. An inverted row like that is a finding about the
launch configuration, not about the CPU.

**What it is not:** an oracle. It hardcodes `warpSize` to 64 (see
`cuda-to-hip-porting` S173), so wave32 kernels are wrong on it by construction,
and `__syncwarp` cannot be emulated — fibers only switch at block barriers, so
any warp-synchronous kernel is wrong regardless of what the shim does.

**Why coverage is usually partial.** `kernel<<<grid, block>>>(args)` is not C++;
only a HIP or CUDA compiler parses it, and the CPU backend is `g++`. Libraries
that keep host launch wrappers in the same TU as their kernels therefore fail to
*parse*, and `--gc-sections` cannot help because the parse precedes the link.
Open3D reaches 14 of 36 for exactly this reason.

**Four rewriting approaches were tried; record which failed and why**, or the
next person will retry them:

| Approach | Outcome |
|---|---|
| Rewrite chevrons to `hipLaunchKernelGGL` | **silently dropped the first kernel argument** |
| Backward scan to `;`/`{` to find the statement start | swallowed `#define`s |
| Delete the chevron clause, leaving a direct call | correct, but a 35-minute compile |
| Replace the whole launch with `(void)0` | works, but mishandles parameterless `#define`s |

*Seen in: nvdiffrast, Open3D.*

---

### B9 — One harness, three backends, selected at the include block

**Symptom.** `BENCH_CUDA=1 ./build.sh` silently produces nothing, because the
harness includes `.hip` files unconditionally.

**Fix.** Select the translation units by backend, at the top of the harness:

```c++
#if defined(BENCH_CUDA)
#include "open3d/ml/contrib/BallQuery.cu"      // upstream snapshot layout
#else
#include "BallQuery.hip"                        // the port's flat layout
#endif
```

The NVIDIA build then compiles the *upstream* sources the port was made from, so
an A/B measures the same algorithm on each vendor's own source rather than
measuring the port against itself.

Note the paths differ: ports commonly flatten, upstream keeps subtrees. Add a
comment saying so, because the asymmetry looks like a mistake.

*Seen in: Open3D.*

---

### B10 — `-munsafe-fp-atomics`: potentially large, and verify it at the ISA level

**Symptom.** Atomic-heavy kernels far slower than expected, with no obvious
cause in the source.

**Cause.** Without the flag, `hipcc` lowers `atomicAdd(float*)` to a
`global_atomic_cmpswap_b32` **retry loop** instead of the native
`global_atomic_add_f32`. Retry loops degrade quadratically under contention — and
atomic scatter kernels generate exactly that.

**Effect.** On one registration-heavy library, with the same machine and clock
state on both arms, a substantial fraction of the benchmark cases moved, and the
atomic-scatter kernels among them moved by a large factor. Run the A/B yourself —
B10's whole point is that the size of the win is a property of your contention
pattern, not of the flag.

| Case | without | with | ratio |
|---|---:|---:|---:|
| *(atomic-scatter kernel)* | | | |
| *(a kernel with no float atomics — control)* | | | **should not move** |

**Verify at the ISA level, not from the timings.** `scripts/atomics_isa_probe.sh`
counts instructions in the emitted assembly:

| Translation unit | `global_atomic_add_f32` | `global_atomic_cmpswap` |
|---|---:|---:|
| TrilinearDevoxelize — without | 0 | 8 |
| TrilinearDevoxelize — **with** | **8** | **0** |
| RegistrationCUDA — without | 0 | 2014 |
| RegistrationCUDA — **with** | **1007** | 1007 |

RegistrationCUDA's exact half-conversion is **not a partial success**: its
kernels are instantiated for both `Float32` and `Float64` by the dtype dispatch,
and a target with no native f64 atomic keeps the CAS loop for the double
instantiations and always will. Expect this signature wherever a dispatch macro covers both
precisions.

**Two traps in the probe itself:**

1. `hipcc --genco` emits a **bundled** code object. `file` reports `data` and
   `llvm-objdump` disassembles nothing — which reads as "zero atomics on both
   sides", a false negative that looks like a real result. Use
   `--offload-device-only -S` and read the assembly text instead.
2. The flag is safe for **coarse-grained** device memory, which is what
   `hipMalloc` returns. It is **not** safe for fine-grained or managed
   allocations, where the native instruction is not coherent with host access.
   State the boundary wherever the flag is documented.

**Say plainly what "unsafe" means, or reviewers will reject it on sight.** The
name oversells the risk. It means exactly two things: *fine-grained memory
coherence* and *denormal flushing*. Neither applies to an ordinary device buffer.
On current ROCm the precise spelling is

```
-fno-atomic-fine-grained-memory -fatomic-ignore-denormal-mode
```

and `-munsafe-fp-atomics` remains accepted as the older alias.

**This is a porting-fidelity defect, not a tuning opportunity.** CUDA's
`atomicAdd(float*)` *is* a hardware atomic. A port in which it becomes a CAS loop
is not performing the same operation, however identical the source looks.
Integer atomics are unaffected — they lower natively either way — which is also
why adding the flag is a no-op for libraries that use none.

**The predictor: contention, not usage.** Do not expect a blanket win. The
penalty scales with **how many blocks hit the SAME address**, not with whether
the kernel uses float atomics at all:

| kernel | blocks contending on ONE address | effect of the flag |
|---|---:|---|
| `v1T_x_M_x_v2_kernel` | thousands (one block per matrix row) | **large** |
| `SumStore` / `SumFlushFinal` | a few hundred | **large** |
| `reg_infomat` | scatter into a small info matrix | **large** |
| `evaluate_cost_kernel` | of order ten | **none** — inside the noise floor |
| `build_full_system_2_kernel` | **scattered** (`pose_rhs[6*pose_id+i]`) | **none** |
| `FlushSumShared` tail | **scattered** | **none** |

A prediction made before one of these runs said *two* tests would move; only one
did, and **the failed half is what produced this table**. A flag that transforms
one kernel and does nothing for the next is the normal outcome — set that
expectation rather than implying a blanket win.

Note what the table does *not* say. Every kernel in it block-reduces through warp
shuffles and shared memory and issues **one atomic per block**. They are all well
written. The penalty is not a symptom of a sloppy reduction, so **"the kernel
looks fine" is not evidence against it.**

**Scope.** Many of the ported library areas in the originating repository
contain `atomicAdd`, and **no build passed the flag**. Measured on a wave32 AMD
target, clocks unpinned, within single sessions. The largest A/B carried a dozen
controls whose spread established the noise floor, which is what made the moving
rows attributable (G3).

*Seen in: Open3D (timings and ISA counts), symforce, cuVSLAM (and the contention
table).*

---

### B11 — nvcc is a driver, not a compiler

**Symptom.**

```
nvcc fatal : Unknown option '-ffunction-sections'
```

**Cause.** `hipcc` *is* clang and takes clang flags directly. `nvcc` is a driver
that passes on only what it is explicitly told to.

**Fix.** Branch the flag list by backend:

| Intent | hipcc | nvcc |
|---|---|---|
| per-function sections | `-ffunction-sections -fdata-sections` | `-Xcompiler -ffunction-sections -Xcompiler -fdata-sections` |
| discard unused sections | `-Wl,--gc-sections` | `-Xlinker --gc-sections` |

**Two more nvcc-only flags that clang does not need**, and whose absence produces
errors naming the dispatch macro rather than the cause:

```
--expt-extended-lambda      # __host__ __device__ lambdas in dispatch macros
--expt-relaxed-constexpr    # constexpr accessors called from device code
```

Open3D's `DISPATCH_FLOAT_DTYPE_TO_TEMPLATE` needs both. The error is
`__host__ or __device__ annotation on lambda requires --extended-lambda`,
printed against a 40-line macro expansion.

Separately, `-DBUILD_CUDA_MODULE` must go to **both** backends: it is Open3D's
own CMake option, and without it `OPEN3D_HOST_DEVICE` expands to nothing, making
every device helper host-only. Nine of fourteen kernel TUs then fail with
`calling a __host__ function from a __device__ function` — an error naming
neither Open3D nor the flag. **Look for the library's own build options before
assuming a toolchain problem.**

*Seen in: Open3D.*

---

### B12 — Do not put a port's intrinsics in a shared shim header

**Symptom.** Adding four helper templates to a shared CPU shim breaks **every CPU
harness in two unrelated libraries**:

```
error: redefinition of 'template<class MaskT, class T> T __shfl_sync(MaskT, T, int, int)'
```

**Cause.** Ports that need a CUDA intrinsic the CPU backend lacks define it in
their *own* `compat_cpu` header and force-include it. When two ports have done
that independently with identical template signatures, a third definition in the
shared shim — which every harness reaches through the common `kernel_bench.h` —
is a redefinition in both.

**Fix.** Keep port-specific intrinsics in the port's own `compat_cpu` header. In
the shared shim, leave a **NOT HERE** note naming the libraries that collide, so
the next person does not re-add it:

```c++
// NOT HERE: __shfl_sync / __shfl_down_sync / __shfl_up_sync / __shfl_xor_sync.
// curobo and cv_cuda each force-include their own copies with the IDENTICAL
// template signature, and both also reach this file via kernel_bench.h.
// Not a hypothetical -- it broke every CPU harness in both libraries.
```

The same shim already carried such a note for `__float2int_rd`, from an earlier
instance of this exact mistake — and it was re-made anyway. **Grepping for
"who defines this symbol" is not sufficient; grep for who reaches the header, via
every transitive include.** Checking only direct includes of the shim missed the
path through `kernel_bench.h`, which is what every harness actually uses.

**Verify a shared-header change against a pristine baseline.** Both affected
libraries' CPU builds also failed at *link* in a fresh container for an unrelated
reason (no `libtbb`), so "it fails" proved nothing until the same build was run
on unmodified upstream:

| | baseline | with the fix |
|---|---|---|
| cv_cuda | built=0 FAILED=4 | built=0 FAILED=4, **redefinition=0** |
| curobo | built=0 FAILED=7 | built=0 FAILED=7, **redefinition=0** |

Identical counts, compile errors gone. Without the baseline the remaining link
failure looks like an unfixed regression.

**A force-included header is the first thing the TU sees.** It must include
`<hip/hip_runtime.h>` itself before using anything from it — `warpSize` as a
default argument fails with `'warpSize' was not declared in this scope`
otherwise. The same applies to testing `__HIP_PLATFORM_AMD__`, which is **not** a
command-line define: `hip_runtime.h` defines it, so a header testing it before
including that gets the wrong answer silently.

*Seen in: nvdiffrast (isnan), Open3D (shuffles).*

---

### B13 — "The configuration was never recorded" is a reportable outcome, not a blocker

**Symptom.** Someone is trying to reproduce a published figure and cannot, and
the investigation has stopped while they try.

**Cause.** Reproducing a run requires the run to have recorded what it was. B6
gets clock state stamped; that is necessary and it is not sufficient. One
library's committed `env.txt` contained a single line —

```
platform: <the target's name>
```

— with no ROCm version, no clock state, and no commit for the external
`OPENCV_CORE` checkout the harness requires, while the figures quoted in the
analysis came from a *different*, uncommitted run. A checkout chosen by date
does not compile against the pinned contrib, so the window is narrow and the
answer **is not recoverable from the tree**.

**Fix, two halves.**

*Prevention.* `env.txt` must record **every input that can change a number**:

| field | why |
|---|---|
| toolchain version **and build** | a stable release and a nightly of the same major version are different machines as far as a number is concerned |
| clock state | B6 |
| GPU, driver | — |
| harness sha256 | tells a later reader whether two runs measured the same code |
| **commit of every external dependency the harness requires** | the one that was missing; a sibling checkout is an input even though it is not in this repository |

*When it has already happened.*

> If a published figure's configuration was not recorded, say so, stop trying to
> reproduce it, and score against the target instead. **"Not reproducible" is a
> finding about the record-keeping, not a blocker on the engineering.**

Write it down as an outcome with the same weight as a measurement — it is the
thing that stops the next person repeating the attempt. Whether the discrepancy
*also* blocks the current work is a separate question, answered by
`cuda-hip-gap-analysis` G21: only if the two figures straddle the bar.

**Why this belongs here rather than in the analysis skill.** The failure is
produced at measurement time, by whoever writes the artifact, and is only
*discovered* an investigation later by someone else. The cost lands on a
different person than the omission.

*Scope: one library. The prevention half generalises; the ~one cycle of cost is
measured once.*

*Seen in: OpenCV contrib.*

---

### B14 — List a dependency shim's entry points, and mark which the benchmarks reach

**Symptom.** A suite reports good coverage of the port's kernels, and the
riskiest code in the port is untimed.

**Cause.** Coverage is counted over `__global__` definitions (B1). A shim
standing in for a CUDA-only dependency is **host-side library glue**, so it does
not appear in that census at all — while being exactly the kind of code that can
substitute an algorithm without anyone noticing (`cuda-to-hip-porting` S190).

k2's `moderngpu_shim.h` has five entry points:

| entry point | built on | benchmarked |
|---|---|---|
| `load_balance_search` | `thrust::upper_bound` | **yes — measures 48% of the source platform** |
| `transform_lbs` | `thrust::lower_bound` | no |
| `sorted_search` | `thrust::lower_bound` | no |
| `mergesort` | — | no |
| `segmented_sort` | — | no |

**Exactly one is exercised**, and that one is the failing row. The other four
have one call site each in the library and are entirely unmeasured.

**Fix.**

> List every entry point of a dependency shim and mark which the benchmarks
> reach. **The unreached ones carry the same risk as the one that was caught,
> with none of the evidence.**

Put the table in the suite's coverage artifact next to the kernel census, not in
a comment. An unmeasured entry point is a known unknown; a list makes it a
tracked one.

**This is not a request to benchmark all five.** Some will have no call site
worth timing. The ask is that the list exists and says which is which, so a
later reader can tell "measured and fine" from "never looked at" — which the
kernel census alone cannot express for host-side glue.

*Scope: one library, one shim. The four unmeasured entry points are unmeasured,
so this entry cannot say whether they are affected — which is the point.*

*Seen in: k2.*
