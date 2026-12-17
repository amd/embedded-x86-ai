<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
See LICENSE for license information.
-->

# Evals — cuda-to-hip-porting

The evaluation dataset for this skill. One file, `evals.json`, holding an
`evaluations` array. It is graded by [skillscope](https://github.com/amd/skillscope),
the harness AMD runs over every skill in the catalog — the graders live there,
not in this repo, so the same prompts score the same way wherever the skill is
imported.

---

## Files

| File | Description |
|------|-------------|
| `evals.json` | The dataset: every prompt this skill is graded on, triggering and non-triggering |
| `README.md` | This file |

---

## What the dataset contains

Each evaluation is a prompt plus `skill_should_trigger` — whether this skill
should fire for it. No evaluation names a skill; the folder does that.

- **Triggering cases** may also carry `expected_behavior`, `unexpected_behavior`,
  `logs_contain` and `files_exist`. The first two are graded by an LLM judge over
  the transcript; the last two are deterministic.
- **Non-triggering cases** carry only `id`, `prompt` and
  `skill_should_trigger: false`. They exist so the skill stays quiet on prompts
  that belong to a neighbour.

Current coverage: **17 evaluations — 15 triggering, 2 non-triggering.** The
catalog minimum is 3 triggering and 2 non-triggering.

Triggering cases span both halves of the skill: the translation path (hipify
workflow, cuBLAS→hipBLAS mapping, wave64 wave64 warp-size fix, MIOpen/PyTorch
deployment, mipmap emulation, port-validation traps) and the rewrite path
(CUTLASS/a TMA-class NVIDIA GPU triage, 64 KB LDS budget, rocWMMA accumulator relayout, numerics
tolerance bar, dual-backend extension build, and the wave32 guard that
keeps S67/S84 from being applied where they do not belong).

---

## How it is graded

| Stage | Command | What it does |
|-------|---------|--------------|
| Structural | `skillscope structural` | Skill folder shape, dataset schema, unique ids, markdown references. No agent, no tokens. |
| Routing | `skillscope routing` | Installs the catalog's skills side by side and grades the trigger decision for every case. A skill tested alone will answer prompts that belong to its neighbour, so this cannot be run in isolation. |
| Behavioral | `skillscope behavioral` | Installs only this skill, runs each triggering prompt to completion, and grades what the agent actually did. |

Run the structural pass locally before submitting — it is fast and catches most
problems:

```bash
pip install git+https://github.com/amd/skillscope.git
skillscope structural --skills-dir "<path>/skills/cuda-to-hip-porting"
```

Add `--external` to fetch the URLs the markdown references; without it they are
counted but not checked.

---

## Editing the dataset

`skillscope template` prints a starting file. Keep ids stable — routing pools
every skill's evaluations into one run, so an id must be unique across the whole
catalog, and `--only` and the transcript filenames refer to them.

Expectations are natural language, judged over the transcript. Write what the
agent must *do*, not what it must say:

- good: `"Run hipify-perl to convert .cu to .hip"`
- weak: `"Mention hipify"`

Prefer `logs_contain` / `files_exist` where a check can be deterministic; leave
the judge for things that genuinely need reading.
