<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Tier-1 golden parity: NVIDIA reference box → the AMD target

The strongest oracle (strategy (a) in `oracle-strategies.md`): capture the
**original CUDA function's** output on an NVIDIA box, then prove the **HIP
function** reproduces it on the AMD box. This directly answers "does the port
match NVIDIA?" — nothing else does.

This is **opt-in** and **not required**. A user with only an AMD box tests at
Tier 2 (CPU reference / invariant) and never touches this file. Use Tier 1 when
you have both a reference box and the AMD target and the operation can be made
bit-exact or near-exact.

> **Status: pending hardware validation.** This workflow is authored from the
> known the NVIDIA baseline access pattern but has not yet been run end-to-end, because it needs
> simultaneous NVIDIA and AMD access. Treat the scripts as
> skeletons to be exercised on first real use; UT1–UT3 (Tier 2) are the validated
> default path.

---

## The principle: identical bytes in, compare bytes out

The two runs must consume **byte-identical input tensors**, or any difference is
attributable to the inputs rather than the port. So the inputs are generated
once, deterministically, written to a binary blob, and that *same blob* feeds
both the CUDA golden capture and the HIP comparison. No per-run RNG, no
wall-clock, no platform-dependent initialisation.

```
  seed → inputs.bin ──┬──► [NVIDIA box] original CUDA fn ──► golden_out.bin
                      │
                      └──► [AMD box]    ported HIP fn    ──► hip_out.bin
                                                               │
                              compare(golden_out.bin, hip_out.bin, tol)
```

---

## Step 1 — Generate deterministic inputs

Derive every input element from its index (or a fixed seed), so the generator is
reproducible on both machines and in CI. Cover the branch space (in-range,
out-of-range, NaN, inf, boundary) exactly as UT1 prescribes. Write raw little-
endian floats/ints to `inputs.bin`, plus a tiny JSON/text sidecar recording
shape, dtype, and the function's scalar parameters.

## Step 2 — Capture golden on the NVIDIA box

`scripts/capture_golden_nvidia.sh` does this. It:

1. Takes the reference-box host and credentials **at runtime** (env var or
   interactive prompt) — never hardcoded, never committed. See "Credentials"
   below.
2. Copies `inputs.bin` + the original CUDA function (plus a tiny driver that
   calls exactly that function) to the box.
3. Builds with `nvcc` for that box's compute capability (`-arch=$REF_BOX_ARCH`;
   read it from `nvidia-smi --query-gpu=compute_cap`) and runs, feeding
   `inputs.bin`, dumping `golden_out.bin`.
4. Copies `golden_out.bin` back.

The driver must call **only the function under test**, on the host-provided
inputs — not the whole library — so the golden isolates that function.

## Step 3 — Run the HIP function on the AMD box and compare

`scripts/compare_hip_amd.sh` builds the ported HIP function with `hipcc`
(`--offload-arch=$GPU_ARCH`), feeds the identical `inputs.bin`, dumps `hip_out.bin`,
and compares against `golden_out.bin`:

- **Integer / exact ops:** assert byte-identical.
- **Float ops:** use the measured relative-RMS gate (`err_ratio`,
  `cuda-to-hip-porting` S138), not `max_abs` and not a guessed tolerance. Assert
  finiteness separately (an all-NaN output can pass a sloppy tolerance check —
  `cuda-to-hip-porting` S134).

## Step 4 — If the diff is large, diagnose before loosening

A large golden diff is a *result*, not a reason to raise the tolerance. Follow
S138's diagnostic: is the error flat across problem size (quantization floor,
acceptable) or growing (a real accumulation/ordering bug)? If it is structural
non-parity (`cuda-to-hip-porting` S134 — no `tanh` instruction, unspecified GEMM
order), switch this function to a Tier-2 tolerance bar and **document why**, per
S134. Do not keep loosening until green.

---

## Credentials — supplied at runtime, never stored

The skill ships **no** hostnames, usernames, or passwords. The capture script
reads them from the environment at invocation:

```bash
export REF_BOX_HOST="<hostname-or-ip>"      # the NVIDIA reference box
export REF_BOX_USER="<user>"
export REF_BOX_JUMP="<jump-host>"           # optional, if the box is behind a bastion
# password / key handled interactively or via ssh-agent — never written to disk by this skill
```

If no `REF_BOX_*` is set, `capture_golden_nvidia.sh` prints a notice and exits
cleanly — the absence of a reference box is a normal state, not an error, and the
caller falls back to Tier 2. For a box reached through a jump host (a common
lab setup), stage the driver on the jump and run the inner hop there; keep the
inner password in the interactive session, not in any file the skill controls.

---

## Why this isn't a hard dependency

Most functions a port modifies are small and testable at Tier 2 — a CPU
reference or an invariant on the AMD box alone proves them with no NVIDIA
hardware at all. Tier 1 is the extra assurance available to teams that happen to
have both vendors' silicon; it is how we get a *parity* number, not how we get a
*correctness* number. The skill is fully usable, and ships to customers, without
it.

## Cross-references

| Need | See |
|---|---|
| Choosing between the four oracles | `oracle-strategies.md` |
| The elementwise pattern to seed inputs for | `unit-test-patterns.md` UT1 |
| Tolerance from measurement, not guesswork | `cuda-to-hip-porting` S138 |
| When bit-exact parity is unreachable | `cuda-to-hip-porting` S134 |
