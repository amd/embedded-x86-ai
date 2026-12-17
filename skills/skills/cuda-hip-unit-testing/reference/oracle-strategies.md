<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Oracle strategies: what to compare the modified function against

To prove a modified function is still correct, the test needs a **source of
truth** — an oracle. There are four, in descending order of strength. Pick the
strongest one the function and your hardware allow; fall back only when forced,
and write down why.

The choice is not arbitrary: it is determined by *what the function computes* and
*what hardware you can reach*. This doc is the decision procedure. The concrete,
code-grounded examples live in `unit-test-patterns.md`.

---

## The four oracles

### (a) CUDA golden reference — strongest

Capture the **original CUDA function's** output on fixed inputs, on an NVIDIA
box, and assert the HIP version reproduces it. This is the only oracle that
directly answers "does the port match NVIDIA?" — true cross-vendor parity.

- **Needs:** an NVIDIA reference box (e.g. an embedded NVIDIA reference box) *and* the AMD box. This is
  the Tier-1 path in `nvidia-amd-golden-parity.md`.
- **Use when:** both boxes are reachable and the computation *can* be bit-exact
  or near-exact (integer/simple-float kernels, elementwise ops, deterministic
  reductions).
- **Do not force it when it is unreachable in principle** — a transcendental with
  no AMD counterpart, an unspecified GEMM accumulation order. That is exactly the
  situation `cuda-to-hip-porting` **S134** describes; drop to a measured tolerance
  (S138) rather than chasing a bit-match that cannot exist.

### (b) CPU reference — strong, self-contained

Write a plain-C++/host reimplementation of the function's math and assert
`GPU == CPU` (exact) or within a measured tolerance (float). No NVIDIA box
needed; runs entirely on the AMD machine.

- **Needs:** the AMD box only. Tier 2.
- **Use when:** the function's logic is small enough to re-express on the host —
  an elementwise rule, a reduction, a thresholding pass.
- **Watch:** the CPU reference must not share the kernel's *mistake*. If you copy
  the kernel's algorithm wrong into the reference, both agree and the test lies.
  For anything non-trivial, cross-check the reference itself against an
  independent formulation (`cuda-to-hip-porting` **S137**, the fp64-oracle idea).

### (c) Invariant / property — cheap, always available

Assert a property the output *must* satisfy, without computing the exact
expected value: output is sorted, sum is conserved, identity input round-trips,
every output is drawn from a known valid set, a masked pixel is exactly zero.

- **Needs:** the AMD box only (or CPU for some). Tier 2/3.
- **Use when:** recomputing the exact answer is impractical, but strong
  properties exist. Especially good at catching the **silent wave-size
  corruption** class — a half-summed reduction violates "sum conserved" even
  though no error is thrown.
- **Strength:** weaker than (a)/(b) — a wrong output that still satisfies the
  invariant passes. Combine with (b) where you can.

### (d) Before/after snapshot — regression only

Capture the HIP output *before* the edit, assert it is unchanged *after*. Pure
regression: catches "my edit changed behaviour," says nothing about whether the
original was correct.

- **Needs:** the AMD box only.
- **Use when:** you are refactoring a function you already trust and only want to
  prove the edit was behaviour-preserving (e.g. a wave-size rename that should be
  a no-op on wave32).
- **Limit:** blind to pre-existing bugs. Never the *only* oracle for a function
  whose correctness was never established.

---

## Decision procedure

```
Is an NVIDIA reference box reachable right now, AND can this op be ~bit-exact?
├── yes → (a) CUDA golden reference        [Tier 1, nvidia-amd-golden-parity.md]
└── no
     │
     Can you cheaply re-express the function's math on the host (CPU)?
     ├── yes → (b) CPU reference            [Tier 2]
     └── no
          │
          Does the output satisfy a strong, checkable property?
          ├── yes → (c) invariant           [Tier 2/3]
          └── no  → (d) before/after snapshot of a trusted baseline
                    (and flag that correctness was not independently proven)
```

**Always add (c) as a cheap backstop even when you have (a) or (b).** An
invariant costs a few lines and catches whole classes of silent corruption that
a single-point comparison can miss.

---

## When parity is unreachable: hand off to the porting skill

If you reach for (a) and discover the computation cannot be made bit-exact on
AMD (no `tanh` instruction, GEMM order unspecified, fast-math instruction
selection), **stop and use the numerics machinery already in
`cuda-to-hip-porting`:**

| Need | See (cuda-to-hip-porting) |
|---|---|
| Decide the correctness bar before porting | S134 |
| Match rounding/FTZ semantics so divergence is minimal | S135 |
| Port the reference to both backends with the same builtins | S136 |
| Independent fp64 oracle for algorithmic errors | S137 |
| Set the tolerance from measurement, not guesswork (`err_ratio`) | S138 |

This skill does not re-derive that work. For a *small modified function* the four
oracles above are usually enough; for a *fused numeric kernel* where bit-exactness
is structurally impossible, S134–S138 are the right tool and this skill simply
points at them.
