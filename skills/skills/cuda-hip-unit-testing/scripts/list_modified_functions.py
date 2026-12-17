#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""
list_modified_functions.py

The completeness mechanism for cuda-hip-unit-testing.

Given a CUDA-to-HIP port diff, enumerate every GPU/device function whose body
changed, and emit a coverage checklist so that ALL N modified functions are
accounted for -- each is either tested or carries an explicit documented skip.
Nothing is silently dropped. This is what turns "the assistant wrote some tests"
into "every modified function is resolved."

What counts as "modified":
    A __global__ or __device__ function that appears in the diff with changes to
    its body (not merely a file rename or a context line). The authoritative list
    comes from the diff, not from anyone's memory.

Classification (a heuristic starting point the assistant then confirms):
    - BEHAVIOUR_CHANGED : the hunk touches logic likely to change results
                          (warp/wave size, shuffles, atomics, reductions,
                          library calls, math intrinsics, indexing). -> TEST REQUIRED
    - MECHANICAL_ONLY   : the hunk is only CUDA->HIP token renames with no
                          behavioural delta (cudaX->hipX, stream types). -> SKIP OK,
                          but the skip must be recorded, not assumed.
    The classification is advisory. The assistant makes the final test-vs-skip
    call per function; the point of this script is that every function is on the
    list to be decided.

Usage:
    # From inside the ported repo, compare the HIP tree against the CUDA baseline:
    list_modified_functions.py --diff <base_ref>..<head_ref> [--repo DIR]
    # Or feed a unified diff directly:
    git diff BASE..HEAD | list_modified_functions.py --stdin
    # Or scan a directory's *.hip against a sibling cuda_src/ reference:
    list_modified_functions.py --hip-dir hip_src --cuda-dir cuda_src

Outputs:
    --md   out.md     a human/AI checklist (default: stdout)
    --json out.json   machine-readable coverage state

Inputs are text only -- no execution, no network.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

# A __global__ / __device__ function definition header. Captures the name.
FUNC_DEF = re.compile(
    r"__(?:global__|device__)\s+[A-Za-z_][\w:<>,\s\*&]*?\s+([A-Za-z_]\w*)\s*\(",
)

# Hunk markers of a unified diff.
HUNK_FILE = re.compile(r"^\+\+\+ b/(.+)$")
HUNK_HEAD = re.compile(r"^@@ .*@@(.*)$")

# Signals that an added/removed line carries a behavioural change, not a rename.
BEHAVIOUR_SIGNALS = re.compile(
    r"\b(warpSize|__shfl\w*|__ballot\w*|__syncwarp|__activemask"
    r"|atomicAdd|atomicMin|atomicMax|atomicCAS|__float_as_uint|__uint_as_float"
    r"|blockDim|threadIdx|blockIdx|0xffffffff|0xFFFFFFFF"
    r"|offset\s*=\s*\d+|/\s*32|%\s*32|>>\s*1"
    r"|hipBLAS|hipFFT|rocblas|rocfft|miopen|expf|exp2|rsqrtf|tanh|__expf)\b"
)

# Signals that an added/removed line is only a CUDA->HIP mechanical rename.
MECHANICAL_SIGNALS = re.compile(
    r"\b(cuda[A-Z]\w*|hip[A-Z]\w*|cudaStream_t|hipStream_t"
    r"|cudaError_t|hipError_t|cudaMemcpy\w*|hipMemcpy\w*)\b"
)


def run_git_diff(repo: Path, diffspec: str) -> str:
    cmd = ["git", "-C", str(repo), "diff", "--unified=3", diffspec]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def synth_diff_from_dirs(hip_dir: Path, cuda_dir: Path) -> str:
    """Build a unified diff of matching files between a cuda_src/ and hip_src/."""
    out = []
    for hip_f in sorted(hip_dir.rglob("*")):
        if hip_f.suffix not in {".hip", ".cpp", ".cu", ".cuh", ".hpp", ".h"}:
            continue
        rel = hip_f.relative_to(hip_dir)
        # try same relative path, allowing .cu <-> .hip swap
        cand = [cuda_dir / rel, (cuda_dir / rel).with_suffix(".cu")]
        cuda_f = next((c for c in cand if c.exists()), None)
        if cuda_f is None:
            continue
        d = subprocess.run(
            ["diff", "-u", str(cuda_f), str(hip_f)], capture_output=True, text=True
        ).stdout
        if d:
            # normalise the +++ header so HUNK_FILE matches
            d = re.sub(r"^\+\+\+ .*$", f"+++ b/{rel}", d, count=1, flags=re.M)
            out.append(d)
    return "\n".join(out)


def parse_diff(diff_text: str) -> dict:
    """Return {func_name: {files, behaviour_hits, mechanical_hits, changed_lines}}."""
    funcs: dict[str, dict] = {}
    cur_file = None
    # track the function a hunk belongs to via the @@ context + nearby def lines
    pending_func = None
    for line in diff_text.splitlines():
        mf = HUNK_FILE.match(line)
        if mf:
            cur_file = mf.group(1)
            pending_func = None
            continue
        mh = HUNK_HEAD.match(line)
        if mh:
            ctx = mh.group(1)
            m = FUNC_DEF.search(ctx)
            pending_func = m.group(1) if m else None
            continue
        if not line or line[0] not in "+-":
            continue
        if line.startswith(("+++", "---")):
            continue
        body = line[1:]
        # a changed line that itself declares a function switches context
        md = FUNC_DEF.search(body)
        if md:
            pending_func = md.group(1)
        if pending_func is None:
            continue
        rec = funcs.setdefault(
            pending_func,
            {"files": set(), "behaviour_hits": 0, "mechanical_hits": 0, "changed_lines": 0},
        )
        if cur_file:
            rec["files"].add(cur_file)
        rec["changed_lines"] += 1
        if BEHAVIOUR_SIGNALS.search(body):
            rec["behaviour_hits"] += 1
        elif MECHANICAL_SIGNALS.search(body):
            rec["mechanical_hits"] += 1
    return funcs


def classify(rec: dict) -> str:
    if rec["behaviour_hits"] > 0:
        return "BEHAVIOUR_CHANGED"
    if rec["mechanical_hits"] > 0 and rec["behaviour_hits"] == 0:
        return "MECHANICAL_ONLY"
    return "REVIEW"  # changed, but no clear signal -> assistant must decide


def build_report(funcs: dict) -> dict:
    items = []
    for name, rec in sorted(funcs.items()):
        cls = classify(rec)
        items.append(
            {
                "function": name,
                "files": sorted(rec["files"]),
                "changed_lines": rec["changed_lines"],
                "classification": cls,
                "test_required": cls in ("BEHAVIOUR_CHANGED", "REVIEW"),
                "status": "UNTESTED",  # assistant flips to TESTED or SKIPPED(reason)
            }
        )
    n = len(items)
    required = sum(1 for i in items if i["test_required"])
    return {
        "total_modified": n,
        "test_required": required,
        "mechanical_skippable": n - required,
        "tested": 0,
        "resolved": 0,
        "functions": items,
    }


def render_md(report: dict) -> str:
    L = []
    L.append("# Modified-function test coverage\n")
    L.append(
        f"**{report['total_modified']} modified functions** — "
        f"{report['test_required']} need a test, "
        f"{report['mechanical_skippable']} look mechanical (skip OK if confirmed).\n"
    )
    L.append(
        "Every row must end as **TESTED** or **SKIPPED (reason)** before the port "
        "is considered covered. Nothing stays UNTESTED.\n"
    )
    L.append("| # | Function | Class | Test? | Status | File(s) |")
    L.append("|---|----------|-------|-------|--------|---------|")
    for i, f in enumerate(report["functions"], 1):
        req = "required" if f["test_required"] else "skippable"
        files = ", ".join(Path(p).name for p in f["files"]) or "—"
        L.append(
            f"| {i} | `{f['function']}` | {f['classification']} | {req} "
            f"| {f['status']} | {files} |"
        )
    L.append("")
    L.append("## How to resolve each row")
    L.append("- **BEHAVIOUR_CHANGED / REVIEW** → write a unit test (see "
             "`reference/unit-test-patterns.md`), set status **TESTED**.")
    L.append("- **MECHANICAL_ONLY** → confirm it is a pure rename, set status "
             "**SKIPPED (mechanical rename, no behaviour change)**.")
    L.append("- A port is *covered* only when `resolved == total_modified`.")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--diff", help="git diffspec, e.g. BASE..HEAD")
    src.add_argument("--stdin", action="store_true", help="read a unified diff from stdin")
    src.add_argument("--hip-dir", help="HIP source dir (use with --cuda-dir)")
    ap.add_argument("--cuda-dir", help="CUDA reference dir (with --hip-dir)")
    ap.add_argument("--repo", default=".", help="repo root for --diff (default .)")
    ap.add_argument("--json", help="write machine-readable coverage JSON here")
    ap.add_argument("--md", help="write the checklist here (default: stdout)")
    args = ap.parse_args()

    if args.diff:
        diff_text = run_git_diff(Path(args.repo), args.diff)
    elif args.stdin:
        diff_text = sys.stdin.read()
    else:
        if not args.cuda_dir:
            ap.error("--hip-dir requires --cuda-dir")
        diff_text = synth_diff_from_dirs(Path(args.hip_dir), Path(args.cuda_dir))

    funcs = parse_diff(diff_text)
    report = build_report(funcs)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
    md = render_md(report)
    if args.md:
        Path(args.md).write_text(md)
    else:
        print(md)

    # Exit nonzero while anything is unresolved, so CI / the assistant loop can
    # gate on "all N accounted for".
    return 0 if report["total_modified"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
