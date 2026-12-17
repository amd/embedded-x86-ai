<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Refuted hypotheses

Mechanisms that were proposed, tested on real hardware, and found **not** to be
the cost. They are recorded so nobody spends a build re-running them.

**None of this is guidance.** Each row is a dead end with its refutation
attached. The reason the register exists is that most of these were held
confidently, and several looked *stronger* than the answer that turned out to be
right.

> The recurring shape: **a mechanism that is real, correctly described,
> correctly quantified — and not the cost.** Occupancy, instruction counts and
> LDS budgets are hypotheses, not attributions.

> **On numbers.** The measurements behind these refutations are not published
> here. What transfers is *which mechanisms have already been eliminated and by
> what test* — the ratios were specific to one machine and one session, and
> would mislead if read as predictions. Where a row says a probe "measured
> nothing", that means the arm moved the clock no further than the run's own
> noise floor (G3). Re-measure on your hardware before relying on any of it.

---

## A fused attention kernel — before the grid mapping was found

The real cause was an inverted grid-to-memory mapping
(`cuda-to-hip-porting` S179). Everything below was tested first and failed.

| hypothesis | outcome |
|---|---|
| Lost compute/memory overlap from collapsing the TMA pipeline into `__syncthreads()` phases (S122/S123) | A model of exactly that structure reached the expected bandwidth. Software pipelining at 2, 4 and 8 tiles per workgroup: no effect |
| Narrow 2-byte LDS accesses (the majority of LDS ops in the kernel) | no effect at realistic density |
| Serial LDS dependency chain in the gate cumsum | no effect |
| Half the threads idle in a phase (`if (tid < D)`) | no effect |
| Transcendental density | no effect |
| Low occupancy, LDS-limited | raising it made the kernel **slower** |
| Compute volume generally | removing most of the compute sections made the kernel **slower** |

**S122 and S123 are explicitly not implicated by this finding.** An earlier draft
of the change request argued they were; they are not. The structure they
prescribe cost nothing measurable.

Two *documentation-accuracy* gaps were noted separately and **must not be
attached to this finding**, which they did not cause:

- S122 lists "three things TMA was doing for you" and omits asynchrony.
- S55 Option B presents `cg::memcpy_async` as asynchronous, when ROCm ships no
  libcu++ and AMD's own shim states it degrades to a synchronous copy.

*Scope: one library, one wave32 target, clocks unpinned.*

*Seen in: FlashKDA.*

---

## A LayerNorm forward kernel — before the reuse distance was found

The real cause was re-read distance against cache capacity
(`cuda-to-hip-porting` S180).

| wrong answer | why it was wrong |
|---|---|
| *"The AMD target's cache bandwidth is the limit."* | The target's measured cache ceiling was **higher** than the baseline's. The target was the faster part on that axis |
| *"The dropped `__ldcs`/`__stcs` hints are the cause."* | The `memtwin` rung carries no hints on **either** platform and already showed the full split. The hints are a band-aid upstream applied over the same underlying problem (S181) |
| *"The cross-lane reduction is the cost."* | Present on both platforms, real, secondary, and not the gap |

The common error in all three: **reasoning from a ratio whose denominator had
never been measured.** Establish the ceiling first (G5).

*Seen in: llm.c.*

---

## An FPx GEMM — four candidates, each stronger-looking than the answer

The real cause was the same re-read distance, remedied from the other side
(S180 remedy (b)). Each candidate below was **ablated rather than argued**.

| candidate | why it was compelling | outcome |
|---|---|---|
| **LDS occupancy cliff** | The tiling configuration overshot the budget for fitting an extra block per workgroup processor by a few hundred bytes, dropping one wave per SIMD *exactly* at the observed knee, and the predicted penalty matched the measured jump | **shape-dependent, and often negative** — closing it helped one shape and hurt another |
| **Split-K starvation** | The grid was sized from `multiProcessorCount`, which the runtime reports in workgroup processors rather than compute units, so the heuristic saw half the device | helped slightly at small batch, **nothing** where the gap was |
| B-fragment LDS loads | scale with the tile | negligible |
| accumulator epilogue | serialized fenced LDS round-trips, and the **port's own redesign** rather than upstream's | negligible |

**The occupancy cliff is the one to learn from.** It reproduced the compiler's
reported occupancy exactly for every configuration, the arithmetic was
independently derived and correct, and the predicted penalty matched the
measured knee almost perfectly — and closing it still moved the clock the
**wrong way**, because the padding it removed was earning its keep in bank
conflicts (S125).

> A mechanism can be real, correctly quantified, and still not be the cost.

*Note:* that Split-K heuristic is **still** fed the halved count. It did not
matter at the batch sizes measured, but it is wrong — the same
`multiProcessorCount` unit defect as the grid-locality family (S191).

*Scope: one library, one wave32 target, clocks unpinned.*

*Seen in: fp6_llm.*

---

## A factor-graph solver — two unrelated defects, one wrong frame

The real causes were an emulated `labeled_partition`
(`cuda-to-hip-porting` S183) and `atomicAdd(float*)` lowering to a CAS loop
(`cuda-hip-benchmarking` B10). They are **unrelated**, and looking for one
explanation was itself the first mistake.

| wrong answer | why it was wrong |
|---|---|
| *"The AMD target is slow at cooperative groups."* | It **wins** `flush_sum_block` — three `cg::reduce` calls through the same shim — outright. `cg::reduce` is exonerated by the twin-kernel control (G10) |
| *"Both losing kernels share a cause."* | They share nothing. `SumStore` contains no `labeled_partition`; `FlushSumShared`'s atomics ablate to **no change**. One explanation for two symptoms was the wrong frame from the start |
| *"The scattered global `atomicAdd` loop in `FlushSumShared` is the cost."* | Replacing it with plain stores measured nothing. The *same* construct in `SumStore` was the entire cost |
| *"Launch overhead on AMD."* | The memset-free `<<<1,1>>>` rows had the AMD target **ahead** of the baseline |
| *"The harness memset inside the timed region explains it."* | It is in the timed region and it is real, but it is identical on both backends over both buffer sizes, and far too small to account for the gap. **Caught by arithmetic before a run was spent on it** |
| *"The shim's early exit makes the iteration bound unreachable."* | Per-thread exit, per-wave cost — S184 |

> **A mechanism being real in one kernel says nothing about the next.** The
> scattered-atomic row above is the sharpest form of this: the identical
> construct was the entire cost in one kernel and exactly nothing in another.

*Scope: one library, one wave32 target; target clocks unpinned, baseline pinned,
every comparison within a single session.*

*Seen in: symforce/caspar.*

---

## A bundle-adjustment suite — the predicted explanation that measured false

| wrong answer | why it was wrong |
|---|---|
| *"The AMD target is slow at bundle adjustment."* | It **wins the majority** of the tests in the same binary, including the largest one outright |
| *"The float-atomics defect explains both slow tests."* | Predicted; **measured false**. It helped substantially on one and not at all on the other. Atomic contention between the two differed by orders of magnitude (B10's predictor) |
| *"It's the kernel."* | The kernel is a minority of the time; every kernel-level check passes |
| *"Graph replay is slow on ROCm."* | Not established. What was measured is **capture + exec-update + launch**, because upstream re-captures every call. Replay alone was never isolated |
| *"All the reported rows are regressions."* | Most were at or inside the harness's own documented noise threshold (G3) |

*Scope: one library, one wave32 target; target clocks unpinned, baseline pinned
and reproducing its committed run.*

*Seen in: cuVSLAM.*

---

## An image `resize` — the null stream, and the build that never happened

The real cause is a **texture object constructed per call**. The null stream is
a measured negative and should not be carried forward as an AMD cost.

| wrong answer | why it was wrong |
|---|---|
| *"The null stream is expensive on ROCm."* | A bare launch on it is nearly free on **both** platforms. It is not a cost worth a pattern |
| *"The unconditional `hipDeviceSynchronize()` is the cost."* | Removing every sync measured nothing |
| *"Forcing the texture path to `_glob` changes nothing."* | **The arm never compiled.** See below — rebuilt properly, it removed the bulk of the cost |
| *"`remap` has a different cause, because the resize fix did nothing for it."* | That patch keyed on signatures ending `hipStream_t stream)`; `remap`'s end `hipStream_t stream, bool, bool isRelative)`, so it matched **zero** entry points. Same mechanism; the arm was a no-op |

**The two no-op arms are the lesson, not the null stream.** Each produced a
confident wrong conclusion, and each was visible in the script's own output —
one logged a failed build, the other printed `0 entry points`. The first mangled
the function definitions with a newline-spanning regex, so the script timed the
*previous* arm's binary and reported "no change". That single false negative
**pointed the investigation at the null stream for a day**, and the wrong
attribution reached a change request before it was caught.

Both guards are now in G13 as property 0: delete the binary before building, and
check the build's exit status rather than the artefact's existence.

**What the explicit stream actually does.** It is a *routing lever*. A non-null
stream takes the dispatcher's branch that never constructs a texture object —
the same branch upstream already uses whenever a stream is supplied. The caller
still passes 0 and still gets synchronous semantics. Any write-up describing the
fix as "use an explicit stream instead of the null stream" names the edit and
mis-states the cause.

*Scope: one library, one wave32 target. The texture-object probe is **bimodal** —
repeated runs of one pinned binary land in two well-separated clusters with
nothing between them — so a single run of that probe establishes nothing, and an
early figure quoted from one sample was withdrawn. **The remedy is unclassified
under G14**: hoisting the texture object is an ordinary edit the CUDA original
could also receive, and no source-platform measurement has been run.*

*Seen in: OpenCV contrib.*

---

## A rounding-mode shim — call-site density predicted the wrong target

The real cause was a rounding-mode shim reconstructed in fp64
(`cuda-to-hip-porting` S189). The shim itself was found correctly. **What was
nearly got wrong is where to aim the fix**, and the misleading signal is one a
careful engineer reaches for first.

The call sites are not evenly distributed, and the dense cluster is the one that
costs nothing:

| hypothesis | outcome |
|---|---|
| *"Fix the gradient kernels first — they hold most of the call sites."* | **No movement** on any of them. Those kernels run long enough that one reciprocal is a negligible share of their time |
| *"Instruction count will show the cost."* | Instruction count barely moved. The metric that mattered was **fp64 op count**, which went to zero |

The single forward call site carried the entire effect, across every row.

> **A shim's cost is a property of the kernels that call it, not of the shim.**
> The same emulation, at several times the density, measured the entire gap in
> one set of kernels and exactly zero in another.

This is the second independent instance of the register's recurring shape — *a
mechanism being real in one kernel says nothing about the next* — the first
being the scattered `atomicAdd` above, which was the entire cost in one kernel
and nothing in its neighbour. Two libraries, unrelated mechanisms, same trap.

*Scope: one library, one wave32 target, clocks unpinned, every comparison a
within-session A/B. Only the reciprocal half of the composite was ablated; some
rows still fail with an unattributed residual.*

*Seen in: nvdiffrast.*
