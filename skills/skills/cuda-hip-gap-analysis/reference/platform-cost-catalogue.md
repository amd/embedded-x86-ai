<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Platform cost catalogue (G series)

Known costs of running the same algorithm on an AMD target rather than on the
NVIDIA part the code was written for, each with the mechanism that causes it.

**These entries exist to close investigations, not to open them.** The useful
action on reading one is to *stop*: report the gap as baseline platform cost,
record which entry it matches, and move on.

Each entry carries the standard of proof it was held to. A timing ratio on its
own is not enough to add an entry here — an instruction-level comparison, or an
A/B that isolates the axis, is. Where an entry rests on a single case, it says
so, and says what would be needed to generalise it.

> **On numbers.** The ratios behind these entries are not published here. What
> transfers is the **mechanism** and the test that confirms you are looking at
> it; the magnitude is a property of your parts, your clocks and your working
> set. Confirm the mechanism, then measure your own cost.

---

### G17 — Dependent 64-bit indexed loads in a divergent loop

**What matches this entry.** Pointer-chasing over a 64-bit array inside a
divergent loop — binary search, linked traversal, indexed gather chains — where
each load's address depends on the previous result.

**The verdict.**

> **Pointer-chasing over a 64-bit array in a divergent loop costs measurably
> more on the AMD target than on the NVIDIA baseline, at identical occupancy and
> register pressure. This is an ISA difference, not a porting defect. Report it
> as baseline platform cost and move on.**

**The mechanism.** Compare the generated ISA for one search step on each side.
Two differences account for most of the extra instructions:

| step | what differs |
|---|---|
| `addr = base + mid*8` | NVIDIA fuses the index scale and the 64-bit base add into a **single widening multiply-add**. The AMD target has no wave32 equivalent and emits a shift plus a 64-bit carry add |
| loop + divergence | NVIDIA predicates the divergent body. The AMD target **edits the exec mask every iteration** |

The AMD target does win the 64-bit compare, which it does in one instruction
against the baseline's two — but the address arithmetic dominates.

**Why there is no port-side remedy.** Neither the fused widening multiply-add
nor predication-instead-of-exec-mask-editing is something a port can express
differently from source.

**A port-side lever was tested and refuted.** Where the index is `int32_t`, the
sign extension *should* block the scalar-base addressing form
(`global_load_b64 vdst, voffset, s[base]`). Recasting the index to `uint32_t`
and to `size_t` produced **byte-identical code** in all three cases, with no
scalar-base-form loads in any of them. Index signedness is not the lever.

So "no remedy" here means *nothing tried helped*, which is narrower than
"nothing could possibly help".

**Limits.** The instruction-count ratio explains most of the measured gap but
not all of it; the remainder — issue behaviour, memory latency under a broadcast
dependent chain — was not isolated. **The entry rests on one loop.** A second
instance, or a standalone microbenchmark sweeping chain length on both parts, is
what it would take to state a figure as general. Not done.

*Scope: one kernel, one wave32 target. This kernel proved insensitive to clock
pinning; confirm that on yours before comparing unpinned runs.*

*Seen in: nerfacc `importance_sampling_kernel`.*

---

### G18 — Occupancy bound by shared memory per block costs more on the AMD target

**What matches this entry.** A kernel whose waves-per-SIMD is limited by its
shared-memory allocation per block, rather than by registers or by the launch
configuration.

**The verdict.**

> **A kernel whose occupancy is bound by shared memory per block pays
> substantially more on the AMD target than on the NVIDIA baseline, with the
> work identical. Platform property, not a port defect.**

**The evidence — and the method, which is the transferable part.** The
originating kernel's dynamic allocation was a linear function of one parameter,
so LDS, waves-per-block and reduction width all moved together with it. That
confounding is the usual reason this entry gets misdiagnosed. A size override
(`CUROBO_SMEM_BYTES` in that library) separates the axes with no rebuild (G16):

| axis held fixed | what is swept | what it showed |
|---|---|---|
| LDS pinned | the work parameter, over as wide a range as the kernel allows | a small cost on the AMD target |
| the work parameter pinned | LDS, from its smallest useful size to roughly double it | a **large** cost on the AMD target, and a much smaller one on the baseline |

A large increase in the work was cheap; a modest increase in LDS was expensive,
and far more expensive on the AMD target than on the baseline. That asymmetry is
the entry.

**Confirmed from the other direction.** Forcing CU mode (`-mcumode`, which
halves the workgroup's LDS budget) costs real time exactly where LDS is binding,
and **nothing** where it is not.

**The first question a porter will ask, answered:** the default is **already WGP
mode**. There is no flag to win.

**A refuted hypothesis worth carrying, because it is the one everybody reaches
for.** Blocks-per-CU arithmetic at the halved budget predicts a local occupancy
*minimum* part-way through the sweep, recovering at the top — that is, a
non-monotonic curve. The measured curve is **monotonic**, with the largest
configurations the most expensive.

> A hypothesis that predicts a bump is worth testing precisely because the
> prediction is falsifiable. This one died in one sweep.

**Related but separate:** the two runtimes have different dynamic-shared-memory
ceilings, which is an API difference rather than a cost — `cuda-to-hip-porting`
S188.

*Scope: one kernel, one library, one wave32 target.*

*Seen in: cuRobo `kernel_lbfgs_step_shared_memory`.*

---

### G19 — Vendor-calibrated capability gates: audit them, then measure before blaming

**What matches this entry.** A third-party library that selects configurations
by comparing the device's reported capability against **NVIDIA capacities**, and
therefore silently disqualifies every AMD part.

**Why it is in the catalogue rather than the attribution material.** Because the
specific case was measured and **costs nothing**, and the entry exists so nobody
re-investigates it.

**The audit is legitimate and cheap.** Evaluate the library's device-capability
predicates on the target and print what they select. In
`flash-linear-attention`, `fla/utils/_device.py`:

```python
@cache
def check_shared_mem(arch: str = "none", tensor_idx: int = 0) -> bool:
    device_shared_mem_list = get_all_max_shared_mem()
    max_shared_memory = device_shared_mem_list[tensor_idx]
    return max_shared_memory >= Backend.get_shared_memory(arch)
```

Every threshold in that table is an NVIDIA shared-memory capacity, and each one
is larger than the 64 KB an AMD wave32 part provides. The device reports its
64 KB correctly — but the `"none"` tier, which reads as "no special
requirement", demands far more than that. **Every tier therefore fails on every
wave32 part**, shrinking the Triton autotune space at each gated site:
quarter-size tile lists and single-stage pipelines instead of the full range.

It looks like a root cause. It is not.

**The measured result — a negative one, recorded so it is not re-run.** Patched
so the 64 KB device stops being disqualified, with the autotune space verified
to have genuinely opened and a control in the same session (G13), the larger
configurations were **no faster, and slightly slower**, while the control held
flat.

> **The gate reaches the right answer for the wrong reason.** 64 KB of LDS
> really is better served by smaller tiles. There is no upstream performance bug
> here; at most a readability complaint that the `"none"` tier is misnamed.

**Do not file an upstream CR against `check_shared_mem` on performance grounds.**

**The general rule this supports.**

> Vendor-calibrated capability gates in third-party libraries are a legitimate
> thing to audit on a new target, **and a common source of false findings**. The
> audit is cheap; the *claim* that one costs performance requires an A/B,
> because the conservative branch is often correct by accident.

**Limits.** Measured on a **wave32 target only**. Whether a wave64 part responds
differently is untested — **wave64 parts have more LDS and might genuinely
benefit, which would make the gate wrong there.** Only the **forward** path was
examined; the backward path has the same gating and was not measured. Clocks
unpinned; both arms ran in the same session minutes apart and the control held.

*Seen in: FlashKDA / `flash-linear-attention`.*

---
