<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Ablation protocol (G series) — how to attribute

How to make a component confess, and what to trust when it does.

**The premise.** Reasoning about a mechanism cannot distinguish a real cost from
a real mechanism that costs nothing — only measurement can. Every entry here is
a way of removing or isolating one thing and reading the clock.

The ablation does not have to be *correct*. Replace the suspect with the nearest
trivial stand-in, accept that the results are wrong, and time it. That is enough
to size the problem, and it is usually one build.

> **On numbers.** The tables below are given as **templates to fill in on your
> own hardware**, not as results to cite. The originating measurements were
> specific to one machine and one session; what transfers is the shape of the
> table and what each pattern of outcomes licenses you to conclude.

---

### G9 — The ablation ladder: separate "the hardware is slower" from "the software is leaving bandwidth unused"
**Symptom.** A kernel is slower on the target and three incompatible
explanations all fit the one number you have:

| | hypothesis |
|---|---|
| **A** | the target's cache delivers less bandwidth |
| **B** | software causes poor cache behaviour on the target |
| **C** | it is not memory-bound at all |

**Cause.** A single aggregate time per platform cannot separate them. All three
look identical in a benchmark table, and each suggests a different — and in two
cases wasted — next week.

**Fix.** Build a ladder of kernels **from the one under test**, each run through
the same harness in the same session:

| rung | what it is | what it isolates |
|---|---|---|
| `real` | the kernel as shipped | baseline |
| `noreduce` | cross-lane reductions replaced by lane-local, dependency chain preserved | cost of the reduction |
| `memtwin` | loads and stores only, chained so passes cannot be collapsed | cost of the access pattern |
| **`stream`** | **trivial contiguous copy over the same working set** | **achievable bandwidth** (G5) |

Reading it:

```
memtwin << real                  -> C: compute/latency-bound. Cache was never the story.
memtwin ~ real ~ stream ceiling  -> A: at the hardware limit. Nothing to fix.
memtwin ~ real << stream ceiling -> B: software is leaving bandwidth unused.
```

Fill in a row per rung, per platform, and express each as a **percentage of that
platform's own measured ceiling** — never as a percentage of the other
platform's:

| rung | target time | target achieved bandwidth | % of own ceiling | baseline time | baseline achieved bandwidth | % of own ceiling |
|---|---:|---:|---:|---:|---:|---:|
| real | | | | | | |
| memtwin | | | | | | |
| **stream (ceiling)** | | | 100% | | | 100% |

In the originating investigation the baseline reached nearly all of its own
ceiling on the same source that reached well under half of the target's. That is
hypothesis **B**, and it is not arguable once the table is filled in. Pair it
with the traffic accounting in G6 to turn it into a proof.

**Two details that are easy to get wrong.**

- `memtwin` must **chain** its loads so the compiler cannot collapse the repeated
  passes into one. If it can, the rung measures a single pass and reads as
  hypothesis C.
- `noreduce` must preserve the dependency chain, or it measures instruction
  count rather than the reduction.

*Scope: one kernel, one wave32 target, clocks unpinned, within one session.*

*Seen in: llm.c.*

---

### G10 — The twin-kernel control: diff against the kernel the target is *fast* at
**Symptom.** An investigation framed as "why is the target slow at X", which
invites platform-level answers — *"AMD is slower at cooperative groups"*,
*"AMD atomics are slow"* — that are both false and both investigation-ending.

**Cause.** A single slow kernel has too many candidate explanations: geometry,
barriers, occupancy, the memory system, clocks, the harness, and the one
construct that actually matters. Nothing in the kernel distinguishes them.

**Fix.** Find the nearest kernel **in the same library** that the target is fast
at, and diff the two.

> The within-platform delta cancels everything the two share — geometry,
> barriers, occupancy, memory system, clocks, harness. The cross-platform ratio
> *of those deltas* isolates what is actually architecture-sensitive.

The originating library contained a near-twin: same block geometry, same number
of `__syncthreads()` per iteration, same `cg::reduce`, same `atomicAdd_block`,
differing mainly in building a `binary_partition` rather than a
`labeled_partition`. Tabulate the twin and the suspect on every platform you
have, then compute the cost of the swap **within** each platform:

| case | partition | target | baseline |
|---|---|---:|---:|
| the twin | `binary_partition` | | |
| the suspect | **`labeled_partition`** | | |

There, the swap cost an order of magnitude on the target and only a few percent
on each NVIDIA part — and the target **won the twin outright**.

**That one table eliminated `cg::reduce`, the barrier count, the block geometry,
the harness, and "the platform", in a single step, with no new code.** It also
killed the framing: a part that wins the twin is not "slow at cooperative
groups".

**When there is no twin, build one.** The cheapest version is the ablation in
G9's ladder — a variant of the kernel with the suspect construct replaced by a
trivial stand-in is a twin you constructed rather than found.

*Scope: one library, one wave32 target; target clocks unpinned, baseline pinned,
within one session.*

*Seen in: symforce/caspar.*

---

### G11 — Price the halves of a composite construct separately
**Symptom.** An ablation proves a construct is expensive, the obvious remedy is
applied, and it buys almost nothing.

**Cause.** The ablation removed a *composite*. "The cross-lane reduction" is one
line in a results table and two independent mechanisms in the kernel — a ballot
that discovers which lanes are live, and the shuffles that move the data. A
single ablation says the pair is expensive; it does not say which half, and
**the intuitive half can be the minor one.**

**Fix.** Before choosing a remedy, build one ablation per half. For a
`warp_reduce` built from one `__ballot_sync` plus a handful of
`__shfl_down_sync`:

| variant | isolates |
|---|---|
| baseline | — |
| drop ballot + its guard, **keep all the shuffles** | the ballot |
| drop the whole cross-lane reduction | the shuffles |
| drop reductions entirely | the `__syncthreads()` |

In the originating case the **ballot cost several times what all the shuffles
cost together**. The plan before this split was measured was to rewrite the
butterfly using DPP — which attacks the shuffles and leaves the ballot
untouched. One extra build redirected the whole remedy.

**The general form.** Any construct you can describe with the word "and" is a
candidate: *ballot and shuffle*, *load and transpose*, *capture and launch*,
*reduce and atomic*. Ablate across the "and".

> The test for whether you have decomposed far enough: can the result change
> which fix you choose? If every half points at the same remedy, stop.

Note that the halves need not be removable independently in the shipped code —
the ballot ablation here *produces wrong results*, which is fine. An ablation is
a measurement, not a patch (see the preamble above).

*Scope: one kernel decomposed this way on one wave32 target; the ordering it
produced is corroborated across several kernels in two libraries —
`cuda-to-hip-porting` S182.*

*Seen in: cuRobo `warp_reduce`.*

---

### G12 — The minimal-payload decomposition: separate machinery from payload
**Symptom.** A wrapper-style API is suspected of overhead, and subtracting the
unwrapped path from the wrapped one gives a number that feels too small.

**Cause.** `wrapper - direct` **under-estimates** wrapper cost whenever the
enqueue is asynchronous, because the direct path's GPU work overlaps the next
enqueue. The subtraction credits the wrapper with overlap it did not get.

**Fix.** Measure four things, and build the machinery figure from the *minimal*
payload rather than the real one:

| measure | what it isolates |
|---|---|
| wrapper + real payload | what the benchmark reports |
| real payload, no wrapper | the work itself |
| wrapper + **minimal** payload (one small memset) | the machinery |
| that minimal payload alone | the floor |

```
machinery = (wrapper + minimal) - minimal
```

**Say which row to trust, and why, or someone will quote the wrong one.** A
1-node graph and a 3-node graph give different machinery figures, and the
**1-node figure is the right one** — the multi-node figure is depressed by
exactly the overlap described above.

Lay the four probes out per platform:

| probe | target | baseline | ratio |
|---|---:|---:|---:|
| wrapped, real payload — what the test times | | | |
| same work, no wrapper | | | |
| wrapper, 1-node minimal payload | | | |
| that node's payload alone | | | |

In the originating case introducing graphs **widened** the cross-vendor gap
relative to the unwrapped path, which is the finding: the machinery, not the
work, is what costs more.

**Generalise it.** The recipe applies to any wrapper-style API where you can
substitute a trivially small payload — graph capture, a stream pool, an event
fence, a memory-pool allocator, a profiling scope. The minimal payload must be
small enough that its own cost is negligible *and* real enough that the wrapper
takes its normal path.

**State the limit with the number.** Replay-only cost was never isolated here,
so this decomposition supports no claim about `hipGraphLaunch` itself — only
about capture + exec-update + launch together. See `cuda-to-hip-porting` S187.

*Scope: one library, one wave32 target, min-of-N on both platforms, target
clocks unpinned.*

*Seen in: cuVSLAM.*

---

### G13 — A/B discipline: five properties, three of them easy to omit
**Symptom.** An A/B that reports "no improvement" for a reason that has nothing
to do with the change.

**Fix.** Five properties. The first two are the ones that silently void a result.

**0. Prove the arm was built at all.** Before anything semantic, the binary you
are about to time must be the one your patch produced. Two guards, both one
line, both added after a false negative cost a day:

- **Delete the binary before building.** A script that builds and then tests
  `[ -x bench/work/harness ]` is satisfied by *any* binary — including the
  previous arm's, left behind when the current build failed.
- **Check the build's exit status, not the artefact's existence.**

In the `resize` investigation one arm's patch used a regex spanning newlines,
mangled the function *definitions*, and never compiled. The script copied the
previous arm's binary and reported "no change" — a large real effect read as
zero. **That one false negative pointed the investigation at the null stream for
a day**, and the wrong attribution reached a change request before property 1
below caught it.

A failed build and a null result are the same output unless you make them
different.

**1. Verify the intervention actually took effect.** Print the thing you changed,
before and after. In the `check_shared_mem` audit (G19) the quantities being
patched are **module-level constants evaluated at import**; patching after
import silently does nothing, and the run would have looked like "no
improvement" for entirely the wrong reason. The verification is what showed the
autotune lists genuinely widening.

**2. Measure both arms in one session.** Separate sessions on a shared,
clock-unpinned integrated GPU are not comparable — `cuda-to-hip-porting` S156.

**3. Include a control the intervention cannot affect.** A case untouched by the
patch, timed in the same session, is what rules out session-level drift
explaining the result:

| | baseline arm | patched arm | |
|---|---:|---:|---:|
| subject case | | | |
| subject case | | | |
| *(control — unaffected)* | | | **should not move** |

**4. Restore the environment.** Revert the patch and **verify the revert**. An
A/B that leaves a modified third-party file behind poisons every subsequent run
in that container, and the next person has no way to know.

A control that moves with the subject does not mean the result is wrong — it
means the result is **unavailable**, and the comparison must be re-run. Report
it that way rather than discounting it.

**The asymmetry worth naming.** Two no-op arms in one investigation produced
confident wrong conclusions, and **both were visible in the script's own
output** — one printed `0 entry points`, the other had a failed build in its log
— and both were read past. A patch that matched nothing and a patch that did not
compile each look exactly like a measurement of zero.

> A result that agrees with the hypothesis gets checked less hard than one that
> disagrees. Properties 0 and 1 exist because that asymmetry is not something
> care alone fixes.

*Seen in: FlashKDA / `fla` (properties 1–4), OpenCV contrib (property 0).*

---

### G14 — The source-platform test: does the fix help only the target?
**Symptom.** A completed investigation, a real speedup, a clean before/after
table — and the port is no better than it was.

**Cause.** The change removed work from the *algorithm*, not from the port.
Fewer dependent steps is fewer dependent steps on any GPU.

In the originating case, ablation showed a per-sample binary search was about
half the kernel. Replacing it with a verified proportional guess made the target
substantially faster — which looks like a successful port optimisation. The same
edit applied to the **pristine CUDA source** and rebuilt on the NVIDIA baseline
made that faster too. Both vendors gained, because a dozen dependent search
steps per sample had become about two.

**The rule, and it costs one build:**

> **Apply every candidate port fix to the SOURCE platform and measure it there
> too.**
>
> - helps **only** the target → a porting fix; the gap closes
> - helps **both** → a library optimisation; the gap does not close
>
> If the source platform *cannot* run the change — because the fix is a HIP
> builtin, a ROCm flag, a wavefront-width accommodation, a shim replacement —
> that **is itself the evidence** it is a porting fix.

This is cheap. The CUDA original is already in `original-snapshot/`, every port
has a working NVIDIA build path, and the edit is usually the same text.

**Why the existing checks do not catch it.** The kernel is faster, and by a lot.
Correctness passes on both vendors. The cross-vendor ratio *improves*, so even a
ratio-aware reviewer sees movement in the right direction. The only tell was a
number already in hand and reported as a *caveat* rather than a red flag: with
the change applied to both, the port was still behind.

For a worked example of the test confirming a *genuine* porting fix, see
`cuda-to-hip-porting` S182 — there, the same edit on the NVIDIA side measured
nothing at all.

#### The carve-out: HIP-only code satisfies G14 by construction

**Ask this first, because it is free to evaluate and it can skip the build.**

> If the code you are about to rewrite is compiled **only** on the target —
> inside `#if defined(..._WITH_HIP)` / `defined(USE_ROCM)`, in a `*_hip.*`
> translation unit, or in a shim the source platform never includes — then
> **G14 is satisfied by construction.** The source platform cannot receive the
> change and cannot benefit from it. Do not spend a build proving that.
> **Rewrite, measure on the target, and land it.**

The instinct to run the test anyway is a reflex this entry exists to interrupt,
and it costs a cycle on every finding of this shape.

k2's `RowSplitsToRowIds` is the case: the per-element binary search exists only
in the HIP build (`cuda-to-hip-porting` S190). NVIDIA already runs the better
algorithm. **No source-side measurement can inform the decision.**

Contrast with the nerfacc case above, where the *same* G17 binary-search pattern
lived in the **upstream** algorithm, shared by both builds. Removing it there
helped both vendors — a library optimisation, correctly not landed as a port
fix.

> **Identical pattern, opposite conclusion, and the discriminator is simply
> which build contains the code.**

A related consequence for G15's "keep the port faithful": faithfulness is owed
to the **upstream algorithm**, not to the port's own compatibility layer.
Rewriting port-authored code is porting, not forking.

**Where the library optimisation should go: G15.**

*Scope: one case for the process rule — it is cheap enough not to need a second,
but it has one measured instance behind it.*

*Seen in: nerfacc `importance_sampling_kernel`.*

---

### G15 — Library optimisations are worth having, and they do not belong in the port
**Symptom.** A genuine improvement, measured on both vendors (G14), sitting in a
branch with nowhere to go.

**Cause.** Landing it in `hip_src/` silently diverges the port's **algorithm**
from `original-snapshot/`, which makes every future re-port harder to diff —
and buries the finding where upstream will never see it.

**Fix.**

1. **Raise it upstream.** That is where it helps everyone, including the CUDA
   users whose numbers you just improved.
2. **Keep the port faithful.** A port's job is to be the same algorithm on
   different hardware; an algorithmic improvement in `hip_src/` makes the port a
   fork.
3. **Record the measurement** so the upstream case does not have to be rebuilt
   from scratch when someone picks it up.

Park it as a named patch file alongside its source-side measurement — a
candidate to raise with upstream, not a port change.

*Seen in: nerfacc.*

---

### G16 — Ship a decoupling knob for every axis a benchmark parameter moves
**Symptom.** A parameter sweep shows a clear effect and cannot say which of
three things caused it.

**Cause.** One benchmark parameter moves several quantities at once. Where a
kernel's dynamic allocation is a linear function of a dimension parameter, LDS,
waves-per-block **and** reduction width all move together. A sweep over that
parameter is a sweep over three axes.

**Fix.** Add an environment override per axis, so each can be pinned while the
others move — **with no rebuild**. cuRobo's `CUROBO_SMEM_BYTES` does exactly
that, and it is what made the attribution possible:

| axis held fixed | what is swept | target | baseline |
|---|---|---|---|
| LDS pinned | the work parameter, over as wide a range as the kernel allows | | |
| the work parameter pinned | LDS, from its smallest useful size to roughly double it | | |

A large increase in the work proved cheap; a modest increase in LDS proved
expensive.
Without the override those two conclusions are inseparable, and the finding
(G18) would have been guessed rather than measured.

> Where a benchmark's parameters move several quantities at once, add an
> override for each. It costs a few lines and it is the difference between an
> attribution and a hypothesis.

Use the same spelling convention the project already uses for its other hooks —
a second spelling is a silently ignored knob, not an error (S127).

*Seen in: cuRobo.*

---

### G22 — Prefer the probe that is scored against the target
**Symptom.** A queue of plausible next probes, and the most interesting one
chosen.

**Cause.** A discrepancy is more intellectually satisfying than a bound. When
two numbers disagree, explaining the disagreement feels like the next step even
when **both of them are failing** and neither is the thing being moved.

**Fix.**

> When choosing the next probe, prefer the one whose result moves the number you
> are trying to beat (G20). A probe that only explains a discrepancy between two
> numbers that are **both** failing is a lower priority than one that might
> clear the bar — however unsatisfying that ordering feels.

In the `resize` case the no-op probe — make every caller return without
launching — cost one build and bounded the entire problem, showing almost all
the cost was dispatch rather than kernels. **It was available on day one and was
not run**, because attention was on a discrepancy between two numbers that were
both far below the bar.

**The ordering rule is "scored against the target", not "largest".** A dramatic
win on a row already above the bar is worth less than a marginal one on a row
below it. Nor does this say the discrepancy was not worth finding — it was
recorded (G21); it was the wrong thing to block on.

**The shape of a target-scored probe.** It bounds rather than explains: make the
suspect disappear entirely and read what is left. A no-op arm, a stripped
payload (G12), a trivial stand-in for an emulated primitive (S183). None of them
has to be *correct* — each has to put a floor under the problem, which is what
tells you whether the remaining work can reach the bar at all.

*Scope: one library, one instance. The cost of the mis-ordering was measurable;
the rule is argued from it.*

*Seen in: OpenCV contrib.*
