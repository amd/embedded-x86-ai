#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""
triage_kernel_port.py

Decide whether a CUDA project can be *translated* (hipify-perl + proactive
fixes, S1-S96) or must be *rewritten* against the algorithm (S121-S145).

This complements scripts/profile_cuda_project.py, which estimates hipify effort.
This script answers the prior question: does hipify apply at all?

Usage:
    python3 triage_kernel_port.py <project_dir> [--json out.json] [--verbose]

Exit codes:
    0  TRANSLATE  - the normal hipify workflow applies
    1  MIXED      - portable host layer + arch-specific kernels; do both
    2  REWRITE    - hipify output would be noise; port against a specification
    3  usage error - the argument is not a directory

Inputs are file system + source text only - no execution, no network.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CODE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hip"}
SKIP_DIRS = {".git", ".hg", "build", "dist", "out", "__pycache__",
             "node_modules", ".venv", "venv", "hip_output", "third_party"}

# A blocker means: hipify cannot produce working code for this construct, and
# there is no sed pattern that fixes it. Each maps to the S-number that covers
# the replacement.
#
# (key, regex, S-numbers, one-line description)
BLOCKERS = [
    ("cutlass_cute",
     r"#include\s*[<\"](?:cute|cutlass)/|\bcute::|\bcutlass::",
     "S121",
     "CUTLASS/CuTe layouts and atoms"),
    ("tma",
     r"\bSM90_TMA_(?:LOAD|STORE)\w*|\bmake_tma_copy\b|\bTmaDescriptor\b",
     "S122",
     "TMA descriptors (no gfx11 equivalent)"),
    ("pipeline_mbarrier",
     r"\bPipelineTmaAsync\b|\bPipelineAsync\b|\bClusterTransactionBarrier\b"
     r"|\bmbarrier\b|\bcuda::pipeline\b|__pipeline_(?:memcpy_async|commit|wait_prior)",
     "S123, S55",
     "async pipelines / mbarriers / pipeline primitives"),
    ("cluster",
     r"__cluster_dims__|\bcooperative_groups::cluster_group\b|\bcluster\.sync\(",
     "S123",
     "thread-block clusters"),
    ("warp_specialization",
     r"\bwarp_group_idx\b|\bwarpgroup\b|\bWarpSpecialized\b"
     r"|\b(?:Producer|Consumer)Warp\w*\b",
     "S123",
     "warp-specialized producer/consumer roles"),
    ("mma_atom",
     r"\bSM\d{2}_\d+x\d+x\d+_\w+|\bGMMA::|\bwgmma\b",
     "S128",
     "architecture-specific MMA atoms"),
    ("ldmatrix",
     r"\bldmatrix\b|\bstmatrix\b|\bmovmatrix\b|\bLDSM_\w+|\bSTSM_\w+|\bMOVM_\w+",
     "S130",
     "ldmatrix/stmatrix/movmatrix register relayout"),
    ("swizzle",
     r"\bGMMA::Layout_\w+|\bSwizzle<",
     "S125",
     "NVIDIA bank swizzles"),
]

# Hipify applies to the rest of the project, but these constructs have no
# automatic translation and need a hand-written replacement of bounded scope.
# They do NOT by themselves force a REWRITE verdict - see the decision table in
# reference/arch-specific-kernel-rewrite.md (S121).
MANUAL = [
    ("inline_ptx",
     r"\basm\s+volatile\s*\(|\basm\s*\(\s*\"(?:[^\"]*\.(?:approx|sync|cta))",
     "S10, S135",
     "inline PTX assembly"),
    ("wmma",
     r"#include\s*[<\"]mma\.h[>\"]|\bnvcuda::wmma\b|\bwmma::fragment\b",
     "S25, S128-S132",
     "WMMA / Tensor Core fragments"),
    ("dynamic_smem_optin",
     r"cudaFuncAttributeMaxDynamicSharedMemorySize",
     "S124",
     "opt-in shared memory above 48 KB (gfx11 caps at 64 KB -- check the budget)"),
]

# Signals that the port is a PyTorch extension - changes the build advice.
CONTEXT = [
    ("torch_extension",
     r"\bCUDAExtension\b|\btorch/extension\.h\b|\bcpp_extension\b|\btorch\.version\.hip\b",
     "S139-S145",
     "PyTorch C++/CUDA extension"),
    ("low_precision",
     r"\b__nv_bfloat16\b|\bcutlass::bfloat16_t\b|\b__half\b|\bCUBLAS_COMPUTE_16F\b",
     "S131, S134-S138",
     "low-precision dtypes (bit-exactness likely unreachable)"),
    ("reference_impl",
     r"torch_ref|reference_impl|\bref_impl\b|naive_(?:ref|impl)",
     "S136, S137",
     "a reference implementation to port against"),
]

# Ordinary CUDA that hipify handles. Used to decide MIXED vs REWRITE.
TRANSLATABLE = re.compile(
    r"\bcuda(?:Malloc|Memcpy|Free|StreamCreate|DeviceSynchronize|Launch\w*)\b"
    r"|\bcublas\w+|\bcufft\w+|\bcurand\w+|\bthrust::|\bcub::|\bnppi\w+",
)


def iter_sources(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in CODE_EXTS:
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        yield p


def scan(root: Path) -> dict:
    all_files = []
    blockers = defaultdict(list)
    manual = defaultdict(list)
    context = defaultdict(list)
    translatable_files = []
    scanned = 0

    compiled_blockers = [(k, re.compile(rx), s, d) for k, rx, s, d in BLOCKERS]
    compiled_manual = [(k, re.compile(rx), s, d) for k, rx, s, d in MANUAL]
    compiled_context = [(k, re.compile(rx), s, d) for k, rx, s, d in CONTEXT]

    for path in iter_sources(root):
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        scanned += 1
        rel = str(path.relative_to(root))
        all_files.append(rel)

        for key, rx, _s, _d in compiled_blockers:
            if rx.search(text):
                blockers[key].append(rel)
        for key, rx, _s, _d in compiled_manual:
            if rx.search(text):
                manual[key].append(rel)
        for key, rx, _s, _d in compiled_context:
            if rx.search(text):
                context[key].append(rel)
        if TRANSLATABLE.search(text):
            translatable_files.append(rel)

    meta = {k: {"s": s, "desc": d} for k, _rx, s, d in BLOCKERS}
    meta.update({k: {"s": s, "desc": d} for k, _rx, s, d in MANUAL})
    meta.update({k: {"s": s, "desc": d} for k, _rx, s, d in CONTEXT})

    blocked_files = {f for files in blockers.values() for f in files}
    # Files carrying no blocker at all. This -- not the TRANSLATABLE regex -- is
    # what separates MIXED from REWRITE. A project can be entirely portable and
    # still match no TRANSLATABLE pattern (e.g. a torch extension that never
    # calls cudaMalloc directly); treating that as "everything is blocked" turns
    # a 2-file finding in an 82-file tree into a REWRITE verdict.
    unblocked_files = [f for f in all_files if f not in blocked_files]
    translate_only = [f for f in translatable_files if f not in blocked_files]

    if not blockers:
        verdict, code = "TRANSLATE", 0
    elif unblocked_files:
        verdict, code = "MIXED", 1
    else:
        verdict, code = "REWRITE", 2

    return {
        "root": str(root),
        "files_scanned": scanned,
        "verdict": verdict,
        "exit_code": code,
        "blockers": {k: sorted(v) for k, v in blockers.items()},
        "manual": {k: sorted(v) for k, v in manual.items()},
        "context": {k: sorted(v) for k, v in context.items()},
        "translatable_files": sorted(translate_only),
        "unblocked_files": sorted(unblocked_files),
        "meta": meta,
    }


def render(r: dict, verbose: bool = False) -> str:
    out = []
    out.append(f"# Kernel port triage: {r['root']}")
    out.append("")
    out.append(f"Files scanned: {r['files_scanned']}")
    out.append("")
    out.append(f"## Verdict: {r['verdict']}")
    out.append("")
    n = r["files_scanned"]
    nblocked = n - len(r.get("unblocked_files", []))
    if n and r["blockers"]:
        pct = round(100 * nblocked / n)
        out.append(f"{nblocked} of {n} scanned files carry a rewrite blocker ({pct}%).")
        if r["verdict"] == "MIXED" and pct >= 80:
            out.append("")
            out.append("At this ratio the portable remainder is usually glue -- test")
            out.append("runners, debug helpers, FFI shims. Read the list below before")
            out.append("planning: this is closer to a rewrite with a thin portable shell")
            out.append("than to a two-track port.")
        out.append("")

    translate_guidance = (
        "No rewrite blockers found. Use the standard workflow:\n"
        "  hipify-perl -> proactive fixes (S67-S71, S79-S89) -> build.\n"
        "See SKILL.md 'Conversion Workflow'."
    )
    if r["manual"]:
        translate_guidance += (
            "\n\nThis is still not a push-button port: hipify will not translate\n"
            "the constructs in 'Manual rewrites' below. Budget for those by hand."
        )

    guidance = {
        "TRANSLATE": translate_guidance,
        "MIXED": (
            "Portable code and arch-specific kernels coexist. Do both:\n"
            "  * hipify the portable/host layer (S1-S96)\n"
            "  * rewrite the blocked files against the algorithm (S121-S145),\n"
            "    in a sibling directory (e.g. csrc/gfx11/) beside the original.\n"
            "Do NOT run hipify on the blocked files listed below."
        ),
        "REWRITE": (
            "Every CUDA source carries an architecture-specific blocker.\n"
            "hipify output would be noise. Port against a SPECIFICATION\n"
            "(a reference implementation), not against the CUDA source.\n"
            "Start at S121, then S122-S133 for the kernel and S134-S138 for the\n"
            "correctness bar."
        ),
    }
    out.append(guidance[r["verdict"]])
    out.append("")

    if r["blockers"]:
        out.append("## Rewrite blockers")
        out.append("")
        out.append("| Construct | Patterns | Files | Replacement |")
        out.append("|---|---|---:|---|")
        for key, files in sorted(r["blockers"].items()):
            m = r["meta"][key]
            out.append(f"| {m['desc']} | `{key}` | {len(files)} | {m['s']} |")
        out.append("")
        if verbose:
            for key, files in sorted(r["blockers"].items()):
                out.append(f"### {key}")
                for f in files:
                    out.append(f"- {f}")
                out.append("")

    if r["manual"]:
        out.append("## Manual rewrites (hipify will not do these)")
        out.append("")
        out.append("These do not force a rewrite verdict on their own - the rest of")
        out.append("the project still hipifies - but they need hand-written code.")
        out.append("")
        out.append("| Construct | Patterns | Files | Replacement |")
        out.append("|---|---|---:|---|")
        for key, files in sorted(r["manual"].items()):
            m = r["meta"][key]
            out.append(f"| {m['desc']} | `{key}` | {len(files)} | {m['s']} |")
        out.append("")
        if verbose:
            for key, files in sorted(r["manual"].items()):
                out.append(f"### {key}")
                for f in files:
                    out.append(f"- {f}")
                out.append("")

    if r["context"]:
        out.append("## Context")
        out.append("")
        out.append("| Signal | Files | See |")
        out.append("|---|---:|---|")
        for key, files in sorted(r["context"].items()):
            m = r["meta"][key]
            out.append(f"| {m['desc']} | {len(files)} | {m['s']} |")
        out.append("")

    if r["verdict"] == "MIXED":
        files = r.get("unblocked_files", r["translatable_files"])
        out.append(f"## Translatable ({len(files)} files carry no blocker -- hipify these)")
        out.append("")
        shown = files if verbose else files[:20]
        for f in shown:
            out.append(f"- {f}")
        hidden = len(files) - len(shown)
        if hidden > 0:
            out.append(f"- ... and {hidden} more (use --verbose to list all)")
        out.append("")

    if r["verdict"] != "TRANSLATE" and "reference_impl" not in r["context"]:
        out.append("## Warning")
        out.append("")
        out.append(
            "No reference implementation detected. A rewrite needs a specification\n"
            "to port against and an oracle to test against. Before writing HIP,\n"
            "locate or write one and validate it on NVIDIA hardware first (S121, S137)."
        )
        out.append("")

    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project_dir")
    ap.add_argument("--json", help="Write JSON to this path")
    ap.add_argument("--verbose", action="store_true", help="List every matched file")
    args = ap.parse_args()

    root = Path(args.project_dir).resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 3

    result = scan(root)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2))
    print(render(result, args.verbose))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
