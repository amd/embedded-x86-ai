<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Gap attribution (G series) — before you investigate

What has to be true before a cross-vendor gap is worth spending a build on.
Every entry here has closed an investigation that was already underway, or would
have.

> **On numbers.** These patterns are stated as mechanisms, not as results. The
> ratios that produced them were measured on specific hardware in specific
> sessions and are not reproducible anywhere else, so quoting them here would
> invite exactly the error the catalogue exists to prevent. Each entry tells you
> what to measure and what the shape of the answer means. **Take your own
> numbers.**

---

### G1 — Baseline selection is a methodological choice; name the part
**Symptom.** A dramatic "Nx slower on AMD" headline that is really within a few
percent of the right comparison device.

**Cause.** Comparing an AMD part against the *fastest available* NVIDIA part and
calling the result a porting deficit is a category error. Two NVIDIA parts a
generation apart can differ by more than the entire gap under investigation,
especially on matrix-heavy work where the generational jump in tensor-core
throughput is largest. None of that difference has anything to do with AMD or
with porting.

The tell: the generational lead between two NVIDIA parts **tracks how
matrix-heavy the workload is**. It is largest on attention and GEMM kernels, and
smallest on traversal workloads like BFS that use no matrix units at all. If
your gap scales the same way, you are measuring silicon generations, not a port.

**Fix.**

> **Report against the nearest-generation NVIDIA part available, and name it.**
> If you only have a newer part, say so explicitly and separate "this port
> versus that port's original" from "this silicon versus that silicon".

**The diagnostic question, and it is one line:**

> Before attributing a gap to the port, check whether the *same unported code*
> shows the same gap between the two NVIDIA parts. If it does, the gap is not
> yours.

In the originating investigation that single check moved most of the apparent
gap out of the port's column.

> **A ratio is only a porting statement if both sides run comparable
> implementations.**

*Scope: the cross-NVIDIA control requires two NVIDIA parts of different
generations. Where only one is available, say so rather than implying the check
was done.*

*Seen in: FlashKDA, cuGraph.*

---

### G2 — Third-party backend-portable dependencies are reference points, not ports
**Symptom.** A benchmark table in which the slowest rows are kernels nobody in
the project wrote, ported or can change.

**Cause.** Triton and `flash-linear-attention` kernels **regenerate for each
backend**. They were ported by nobody. A gap in them is not a porting defect and
must not be reported as one.

| | your port | a Triton / backend-portable dependency |
|---|---|---|
| origin | you translated CUDA to HIP | the library regenerates for each backend |
| who owns a defect | you | upstream |
| how to diagnose | read the ported source, ablate it | inspect config selection and autotune space |
| remedy | change your code | upstream CR, or a local config override |
| is a gap a porting failure? | possibly | **no** |

**Fix.**

1. Treat them as a **reference point**. Report them in a separate section, or
   label the rows, so nobody folds them into a porting claim.
2. When they look slow, ask G1's question first: how do they compare across two
   NVIDIA generations? If they track the generational difference, there is
   nothing to fix.
3. If investigation is still warranted, the target is the library's **config
   selection**, not its kernel source. Start with the autotune space and any
   device-capability gates (G19).

This extends `cuda-to-hip-porting` **S145**, which currently covers only making
such baselines *soft imports* so a missing backend does not take down the
benchmark file.

**Do not report backend-portable dependency ratios as porting deficits.** In the
originating case they tracked the NVIDIA generational difference exactly, and
were not about AMD at all.

*Seen in: FlashKDA (`fla`).*

---

### G3 — State the noise floor, and confirm the gap exceeds it
**Symptom.** A handover list of "regressions", most of which do not exist.

**Cause.** A ratio is reported without the measurement's own variability beside
it. Of five rows handed over as failures in one investigation, two were inside
the harness's own documented noise threshold and a third was barely outside it.
The harness timed a single call loop with **no warm-up**, and its README said
so. Three of the five "regressions" did not exist.

**Fix.**

> Before attributing a gap, state the measurement's noise floor and confirm the
> gap exceeds it. If the harness documents one, quote it. If it does not,
> measure it.

An A/B over **unrelated cases in the same build** gives it for free. The
originating run had a dozen control tests whose spread *was* the noise floor; it
cost nothing to obtain, and it is what made the one real finding attributable.

This is the cheapest gate in the skill and it runs before any investigation.
Pair it with the control discipline in `cuda-to-hip-porting` S156.

*Seen in: cuVSLAM.*

---

### G4 — For microsecond-scale operations, report min-of-N, not a single mean
**Symptom.** A published ratio that shrinks substantially the moment anyone
re-measures it, with no change to the code.

**Cause.** A single unwarmed loop folds cold-start into the number. In the
originating case the library's own timer reported a figure materially worse than
a best-of-N over the same build measured; the published ratio therefore included
cold-start contamination.

**Fix.** At microsecond scale, report the **minimum** over N rounds.

> On an unpinned machine the minimum is the least contaminated statistic
> available, and it is the honest one to compare.

A mean folds in transient throttling and scheduler interference, both of which
are one-directional — they can only make a measurement slower. The minimum is
therefore the closest thing to the quantity you meant to measure.

**Where this does *not* apply.** For a kernel a caller invokes once, the cold
number is the number they actually see, and it should be reported too — see
`cuda-hip-benchmarking`'s measurement discipline, which reports cold alongside
steady-state for exactly this reason. Min-of-N is for *attributing a gap*, not
for characterising user-visible latency.

*Scope: note which side had pinned clocks. An unpinned target compared against a
pinned baseline is a known asymmetry and belongs in the scope line.*

*Seen in: cuVSLAM.*

---

### G5 — A measured ceiling before any "% of peak" claim
**Symptom.** A kernel is reported as "memory-bound and at the hardware limit",
or conversely as "over the memory limit, therefore cache-bound, therefore
hardware" — and the investigation closes on that basis.

**Cause.** Dividing the kernel's traffic by its runtime produces a bandwidth
number. Comparing that number against a *figure from a datasheet or a DRAM
STREAM run* is comparing against the wrong denominator whenever any of the
traffic is cache-resident.

A normalisation kernel in the originating investigation appeared to exceed its
DRAM ceiling outright. That reads as "over the memory limit", points at
hardware, and would have closed the investigation with the wrong answer. Against
the part's actual **cache** ceiling the same kernel was at a fraction of the
available bandwidth, with plenty of room to explain.

**Fix — measure the ceiling on the same machine, same working-set size, same
session.**

> Never divide bytes by runtime and call the result a bandwidth utilisation
> without a measured ceiling taken under the conditions the kernel runs in. The
> DRAM stream figure is the wrong denominator for anything cache-resident.

The memory-floor check, run after a kernel works and before the port is declared
complete:

1. Compute the kernel's total global traffic (bytes read + written).
2. Measure the device's achievable bandwidth with a **trivial streaming copy of
   similar volume** — same working set, same session.
3. Compute `achieved = traffic / kernel_time` and compare.

A kernel far below the streaming figure is either compute-bound — which should
be *demonstrable* — or has a memory-behaviour problem. In one case a kernel sat
at a small fraction of the streaming figure and nobody looked, because no
protocol asked. It turned out to be a severe launch-configuration defect
(`cuda-to-hip-porting` S179).

**Where the kernel is believed compute-bound, state the arithmetic.** An
instruction-issue floor is cheap and catches stall-bound kernels:

```
issue_floor = (waves_launched * static_instructions) / (SIMD_count * clock)
```

A kernel running an order of magnitude above its issue floor says the SIMDs are
waiting rather than executing — on its own enough to justify investigation.

**The ceiling is per-part, and the surprise can run the other way.** In the
originating investigation the AMD target's measured cache ceiling turned out to
be *higher* than the NVIDIA baseline's. "The target's cache bandwidth is the
limit" was one of the confident wrong answers, and the ceiling measurement is
what killed it. See `refuted-hypotheses.md`.

*Scope: ceilings are a property of a part, a clock state and a working-set size.
Measure yours; a ceiling quoted from elsewhere is not a specification.*

*Seen in: FlashKDA, llm.c.*

---

### G6 — Traffic accounting: a model that needs >100% of a measured ceiling is falsified
**Symptom.** A plausible story about why the target is slow, with nothing that
can settle it. "The cache is not holding the row" and "the cache delivers less
bandwidth" predict the same aggregate time.

**Cause.** A single aggregate time per platform cannot separate the competing
explanations. You need a second equation, and the measured ceiling (G5) is it.

**Fix.** Once you have a ceiling, compute what each traffic model *would*
require, and check it against that ceiling. For a kernel that re-reads each row
`k` times, either the re-reads hit cache (traffic = one pass) or they miss
(traffic = `k` passes). Build the table:

| | if re-reads **hit** | if re-reads **miss** |
|---|---:|---:|
| baseline implied bandwidth | ... | ... |
| target implied bandwidth | ... | ... |

Then strike every cell that exceeds that part's measured ceiling. In the
originating case exactly one cell survived per platform, and they were different
cells: the baseline's re-reads *must* have been hitting cache and the target's
*must* have been missing. Both parts were near their own limits.

> **The gap is traffic volume, not bandwidth.** A model that would require more
> than 100% of a measured ceiling is falsified, and that is what turns a
> plausible story into a proof.

The remedy that follows is `cuda-to-hip-porting` S180.

*Scope: one kernel, one session. The method generalises; the cell that survives
for you may not be the one that survived there.*

*Seen in: llm.c.*

---

### G7 — The port metric is the ratio, not the runtime
**Symptom.** A port investigation reports a wall-clock improvement as its
deliverable.

**Cause.** Runtime and gap come apart, and only one of them is a statement about
the port. Tabulate both sides before and after the candidate fix:

| | target | baseline | gap |
|---|---:|---:|---:|
| as ported | ... | ... | ... |
| after the "fix", applied to both sides | ... | ... | ... |

In the originating case the kernel got substantially faster while the *gap*
barely moved, because the change deleted a disproportionately expensive
construct from **both** sides.

**Fix.**

> A port investigation's deliverable is **the gap**. A change that moves both
> sides equally has delivered nothing to the port, even when the benchmark
> improves.

Report both numbers, and say which one is the port claim. The source-platform
test (G14) is how you find out which you have.

*Seen in: nerfacc.*

---

### G8 — Per-component cross-vendor ratios: the outlier is the finding
**Symptom.** A kernel is moderately slower and there is no obvious place to
start.

**Cause.** The kernel's overall ratio is an average over components with very
different ratios. The average points nowhere; the spread points at the answer.

**Fix.** Ablate into components, then compare **each component's cross-vendor
ratio** against the kernel's overall ratio:

| component | target | baseline | ratio |
|---|---:|---:|---:|
| the suspect construct | ... | ... | ... |
| everything else in the kernel | ... | ... | ... |

In the originating case one construct carried a ratio far above the kernel
average while the remainder sat near the platform baseline — with identical
source, identical register count, zero spills on both sides, and the AMD part at
its maximum waves/SIMD. That spread is the whole finding.

> **The component whose ratio is far from the kernel's average IS the porting
> signal. The rest is baseline platform difference. Report both numbers.**

**The trap this guards against.** Deleting the outlier construct makes the
kernel faster and answers *nothing* about why it was slow — and because the
overall ratio improves, the investigation looks finished. In the originating
case the optimisation buried the finding; running the outlier down afterwards
produced catalogue entry G17.

*Seen in: nerfacc.*

---

### G20 — Name the target before measuring anything
**Read this before G1.** It is numbered last and belongs first; the ordering in
this file is numeric, the ordering in the workflow is not.

**Symptom.** A full investigation cycle spent on a question whose answer cannot
change the outcome.

**Cause.** The results sheet carries two columns — the source platform's figure
and the port's own previous figure — and nothing says which one the work is
trying to move. The instinct to *reproduce the baseline first* is correct in
most engineering contexts and wrong here.

A `resize` investigation stalled for a cycle on a reproduction problem: the
local build measured three cases substantially slower than the published run,
while five other cases matched closely. Effort went into closing *that* gap —
pinning the external checkout, testing a core commit from the run date, auditing
the committed `env.txt`. Careful, correct, and pointed away from the goal.

Both of the port's own figures — published and local — missed the actual target
by a wide margin. The discrepancy between them was real, unexplained, and
**irrelevant to the objective**.

**Fix.**

> Before any probe, write down the number the work must beat and where it came
> from. For a port it is **the source platform's measurement, times the pass
> bar**. The port's own previous figure is a *reference point* — useful for
> detecting environment drift, never a gate on progress.

**The test, and it is one line:**

> *If this number changed, would the goal change?* If not, it is not the target.

Worked: `target = baseline_measurement ÷ pass_bar`. When the port's previous
figure and its current one are both failures, which is "right" does not alter
the work.

Restating the objective that way changed the next step immediately:

| probe | what it established |
|---|---|
| make every caller return without launching | nearly all the cost was dispatch, not the kernel |
| two calls in one timed region | cost scaled per dispatch, not per region |
| route the dispatcher to its texture-free branch, stream and syncs unchanged | the bulk of the cost disappeared |
| land that as a port fix | cleared the target outright |

Four probes, none of which needed the published figure to be reproducible,
because **none of them is scored against it.**

> **The third row is written the way it is on purpose.** The change that lands
> substitutes an internal stream for the null one — but **the stream is a
> routing lever, not the mechanism.** A bare launch on the null stream is nearly
> free on both platforms, and removing the device syncs entirely changes
> nothing. The gain is that a non-null stream takes the dispatcher's branch that
> does not construct a per-call texture object. Describing the probe as "pass an
> explicit stream" names the edit and mis-states the cause, and an investigation
> spent a day on the null stream on exactly that reading — see the entry in
> `refuted-hypotheses.md`.

**What this does not say.** It is not a licence to skip rigour. Reproducing a
baseline still matters when the two sides straddle the bar (G21), and it always
matters for a figure you are about to publish into the sheet. The claim is
about **priority and gating**.

*Scope: one library, one instance. The cost of the detour was measurable; the
generality of the rule is argued, not measured. The fix that followed is **not
classified under G14** — CUDA's null stream carries legacy synchronisation
semantics, so the same edit may help the source platform too, which means "beat
the target" and "close the gap" remain two different claims here.*

*Seen in: OpenCV contrib.*

---

### G21 — A local-vs-published disagreement stops work only when the two straddle the bar
**Symptom.** A discrepancy between your build's number and the published one,
treated as a blocking prerequisite.

**Cause.** "Never take a published figure on trust" is the right rule for the
**target**, where being wrong means aiming at the wrong number. Applied
symmetrically — to the port's own prior figure — it generates work with no
bearing on the outcome. Worse, it can be an *unsatisfiable* precondition when
the original run's configuration was never recorded (B13).

**Fix.** A local/published disagreement has exactly three consequences, and only
the first is a stop:

| | consequence |
|---|---|
| both sides sit on **opposite sides of the bar** | **stop** — you cannot tell whether there is a defect |
| both sit on the **same side** | **continue** — the defect is real either way; note the discrepancy and move on |
| you are **reporting a row's value** into a results sheet | the published run wins; your build is not authoritative |

In the originating case both sat far below the bar, so the correct action was to
note it and continue — which is what G20's four probes then did.

**Do not read this as "the discrepancy did not matter".** A large unexplained
difference between two builds of the same port is a real finding and was
recorded. It was the wrong thing to *block on*, not the wrong thing to notice.
It is also the best available detector of environment drift, which is how a
stale-row check uses it.

*Scope: one library, one instance.*

*Seen in: OpenCV contrib.*
