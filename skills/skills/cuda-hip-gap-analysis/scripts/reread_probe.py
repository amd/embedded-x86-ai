#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Count per-thread dereferences of each pointer parameter in a kernel (S180).

A kernel that reads the same pointer more than once per thread is relying on the
source GPU's cache still holding the data on the second visit. That assumption
does not transfer: the target's cache hierarchy differs from the source GPU's
in size, in replacement policy and in how many concurrent streams it tolerates. The port
carries the assumption over with no diagnostic, and the kernel silently moves a
multiple of the bytes it looks like it moves.

This finds the candidates statically, in seconds, with no GPU and no build.

    reread_probe.py train_gpt2_fp32.hip
    reread_probe.py train_gpt2_fp32.hip --kernel layernorm_forward_kernel3

Exit status: 0 = nothing flagged, 1 = at least one pointer re-read, 2 = bad input.

What it does handle, because the motivating case needs both:
  * Local pointer aliases. `const float* x = inp + idx * C;` then `x[i]` three
    times is reported against `inp`, resolved to a fixpoint so an alias of an
    alias still lands on the parameter. Without this the probe reports 0 for
    the very pointer that is re-read.
  * Reads separately from writes. A store is not a re-read; counting it turns
    every `x[i] = x[i] + d` kernel into a false positive. `+=` and friends
    count as both.

LIMITS, stated because a probe you cannot see fail is worth nothing (B4/B5):
  * Textual, not semantic. It counts dereference SITES in the kernel body, not
    dynamic executions, so a site inside a loop counts once. That is the
    conservative direction -- it under-reports a loop that re-reads, it does not
    invent re-reads that are not there.
  * It does not look at the INDEX. Three reads of `inp` at three different
    offsets (a permute kernel splitting one tensor into q/k/v) are flagged the
    same as three reads of one row. That is the main false-positive source.
  * It does not follow a pointer into a helper function.
  * A site under `if`/`else` on the same pointer counts twice even though one
    thread takes one branch.

So read a flag as "worth checking", not as a defect. The arithmetic in S180 --
reuse working set against cache capacity -- is what settles it. Two adjacent
reads of one address are a flag and not a problem; two reads a megabyte apart
are the problem.
"""

import argparse
import re
import sys

# `__global__ void name(args) {`  -- the `void` is not negotiable for a kernel.
# `__launch_bounds__(...)` is legal on EITHER side of `void`; llm.c puts it
# after, and a pattern that only allows `before` silently captures
# `__launch_bounds__` itself as the kernel name.
_LB = r"(?:__launch_bounds__\s*\([^)]*\)\s*)?"
KERNEL_RE = re.compile(
    r"__global__\s+" + _LB + r"void\s+" + _LB +
    r"(?P<name>[A-Za-z_]\w*)\s*\((?P<args>[^{;]*?)\)\s*\{",
    re.DOTALL,
)

# A pointer parameter: optional qualifiers, a type, one or more '*', a name.
PARAM_RE = re.compile(
    r"(?:const\s+|volatile\s+|__restrict__\s+|restrict\s+|unsigned\s+|signed\s+)*"
    r"(?P<type>[A-Za-z_]\w*(?:\s*::\s*\w+)*)\s*"
    r"(?P<stars>\*+)\s*"
    r"(?:__restrict__\s+|restrict\s+|const\s+)*"
    r"(?P<name>[A-Za-z_]\w*)\s*$"
)

COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)

# Calls that take a pointer without reading through it. Everything else that
# receives a pointer expression is assumed to dereference it -- the probe's job
# is to FIND candidates, so over-reporting here is the safe direction.
NOT_A_DEREF = frozenset({
    "sizeof", "if", "while", "for", "switch", "return", "offsetof",
    "reinterpret_cast", "static_cast", "const_cast", "dynamic_cast",
    "make_float4", "make_float2", "make_int4", "make_int2", "dim3",
})

# `const float* x = inp + idx * C;`  -- a local alias of another pointer. This is
# the dominant shape in real kernels: the parameter is rebased once per thread
# and every subsequent read goes through the alias. A probe that does not follow
# it reports 0 for the very pointer that is re-read.
ALIAS_RE = re.compile(
    r"(?:const\s+|volatile\s+|__restrict__\s+|restrict\s+|unsigned\s+|signed\s+)*"
    r"(?:[A-Za-z_]\w*(?:\s*::\s*\w+)*)\s*\*+\s*"
    r"(?:__restrict__\s+|restrict\s+|const\s+)*"
    r"(?P<alias>[A-Za-z_]\w*)\s*=\s*"
    r"(?P<rhs>[^;]+);"
)


def die(msg):
    print(f"reread_probe: {msg}", file=sys.stderr)
    sys.exit(2)


def strip_comments(text):
    """Blank out comments, preserving newlines so line numbers survive."""
    return COMMENT_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def split_params(arglist):
    """Split on commas not nested in <>, () or []."""
    out, depth, cur = [], 0, []
    for ch in arglist:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur))
    return [p.strip() for p in out if p.strip()]


def find_body(text, open_brace_idx):
    """Return the kernel body by brace matching. None if unbalanced."""
    depth = 0
    for i in range(open_brace_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1:i]
    return None


def resolve_aliases(body, params):
    """Map each local pointer alias back to the parameter it rebases.

    `const float* x = inp + idx * C;` -> {'x': 'inp'}. Iterated to a fixpoint so
    an alias of an alias resolves to the original parameter. An RHS mentioning
    two different roots is ambiguous and is dropped rather than guessed at.
    """
    alias_to_root = {}
    for _ in range(4):  # depth cap; real kernels rebase once or twice
        changed = False
        for m in ALIAS_RE.finditer(body):
            alias, rhs = m.group("alias"), m.group("rhs")
            if alias in alias_to_root or alias in params:
                continue
            known = {**{p: p for p in params}, **alias_to_root}
            roots = {known[tok] for tok in re.findall(r"\b[A-Za-z_]\w*\b", rhs)
                     if tok in known}
            if len(roots) == 1:
                alias_to_root[alias] = roots.pop()
                changed = True
        if not changed:
            break
    return alias_to_root


def _match_bracket(body, i, opener, closer):
    """Index just past the bracket at `i`, or None if unbalanced."""
    depth = 0
    for j in range(i, len(body)):
        if body[j] == opener:
            depth += 1
        elif body[j] == closer:
            depth -= 1
            if depth == 0:
                return j + 1
    return None


def _is_write(body, start):
    """Does the dereference beginning at `start` sit on the left of an
    assignment? A store is not a re-read, and counting it as one turns every
    read-modify-write kernel into a false positive.

    Returns 'write', 'rmw' (for `+=` and friends) or 'read'.
    """
    i = start
    # Walk to the end of the postfix expression: identifiers, ->, and any
    # bracketed [..] or (..) groups.
    while i < len(body):
        if body[i] in "[(":
            nxt = _match_bracket(body, i, body[i], "])"[body[i] == "("])
            if nxt is None:
                return "read"
            i = nxt
        elif body[i].isalnum() or body[i] in "_.*& \t":
            i += 1
        elif body[i:i + 2] == "->":
            i += 2
        else:
            break
    while i < len(body) and body[i] in " \t\n":
        i += 1
    if i >= len(body):
        return "read"
    if body[i] == "=":
        # '==' is a comparison, not an assignment.
        return "read" if body[i + 1:i + 2] == "=" else "write"
    # `+= -= *= /= |= &= ^=` and `<<= >>=` read then write.
    if body[i] in "+-*/|&^%" and body[i + 1:i + 2] == "=":
        return "rmw"
    if body[i:i + 3] in ("<<=", ">>="):
        return "rmw"
    return "read"


def count_derefs(body, name, aliases=()):
    """Dereference sites of `name` and of any local alias rebased from it.

    Counted: name[...], *name, *(name + ...), name->..., and the streaming /
    nontemporal builtins that take it as their pointer argument.
    """
    sites = []
    for spelling in (name, *aliases):
        n = re.escape(spelling)
        via = "" if spelling == name else f" via {spelling}"
        # name[ ... ]
        sites += [(f"index{via}", m.start())
                  for m in re.finditer(rf"\b{n}\s*\[", body)]
        # *name and *(name + ...) -- a deref, not a multiply: the '*' must follow
        # a statement boundary, an opening paren, a comma, '=' or `return`.
        sites += [(f"star{via}", m.start()) for m in re.finditer(
            rf"(?:^|[(,=;{{]|\breturn\b)\s*\*\s*(?:\(\s*)?{n}\b", body)]
        # name->field
        sites += [(f"arrow{via}", m.start())
                  for m in re.finditer(rf"\b{n}\s*->", body)]
        # __ldg/__ldcs/__stcs/__builtin_nontemporal_* taking name as the pointer
        sites += [(f"builtin{via}", m.start()) for m in re.finditer(
            rf"\b(?:__ldg|__ldcs|__ldcg|__ldca|__stcs|__stcg|"
            rf"__builtin_nontemporal_load|__builtin_nontemporal_store)"
            rf"\s*\([^;)]*\b{n}\b", body)]
        # A project-local vector-load helper -- `ld_vec(bias + oc + j)`. Kernels
        # routinely wrap their float4 loads this way, and without this the probe
        # reports 0 for a pointer the kernel reads on every iteration.
        sites += [(f"call {m.group('fn')}{via}", m.start()) for m in re.finditer(
            rf"\b(?P<fn>[A-Za-z_]\w*)\s*\([^;()]*\b{n}\b[^;()]*\)", body)
            if m.group("fn") not in NOT_A_DEREF]
    # A site can match two patterns (`*(p + i)` is both star and, after an alias
    # rebase, reachable twice). De-duplicate by offset.
    seen, unique = set(), []
    for kind, off in sites:
        if off in seen:
            continue
        seen.add(off)
        # The regexes for `star` and `builtin` match from the delimiter before
        # the '*' / builtin name, so step forward to the expression itself.
        expr = off
        while expr < len(body) and not (body[expr].isalnum() or body[expr] == "_"):
            expr += 1
        unique.append((kind, off, _is_write(body, expr)))
    return unique


def line_of(text, idx):
    return text.count("\n", 0, idx) + 1


def main():
    ap = argparse.ArgumentParser(
        description="Per-thread dereference count for each pointer parameter (S180).",
        epilog="Exit 0 = nothing flagged, 1 = re-read found, 2 = bad input.",
    )
    ap.add_argument("source", help="a .cu / .hip / .cuh / .h file containing kernels")
    ap.add_argument("--kernel", action="append", default=[],
                    help="only examine this kernel; repeatable")
    ap.add_argument("--threshold", type=int, default=1,
                    help="flag pointers dereferenced more than this many times "
                         "(default 1)")
    ap.add_argument("--quiet", action="store_true",
                    help="print only the flagged pointers")
    args = ap.parse_args()

    try:
        with open(args.source, encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
    except OSError as exc:
        die(f"cannot read {args.source}: {exc}")

    text = strip_comments(raw)
    kernels = list(KERNEL_RE.finditer(text))
    if not kernels:
        die(f"no `__global__ void` kernel definitions found in {args.source}")

    wanted = set(args.kernel)
    if wanted:
        names = {m.group("name") for m in kernels}
        unknown = wanted - names
        if unknown:
            die(f"--kernel names not in {args.source}: {', '.join(sorted(unknown))}; "
                f"found: {', '.join(sorted(names))}")
        kernels = [m for m in kernels if m.group("name") in wanted]

    flagged_any = False
    examined = 0

    for km in kernels:
        name = km.group("name")
        body = find_body(text, km.end() - 1)
        if body is None:
            print(f"{name}: unbalanced braces, skipped", file=sys.stderr)
            continue
        examined += 1

        ptrs = []
        for param in split_params(km.group("args")):
            pm = PARAM_RE.match(param.replace("\n", " ").strip())
            if pm:
                ptrs.append(pm.group("name"))

        if not ptrs:
            if not args.quiet:
                print(f"{name} (line {line_of(text, km.start())}): no pointer "
                      f"parameters\n")
            continue

        alias_to_root = resolve_aliases(body, ptrs)
        rows = []
        for p in ptrs:
            aliases = tuple(a for a, root in alias_to_root.items() if root == p)
            sites = count_derefs(body, p, aliases)
            # Only READS can be re-reads. A store, or the store half of a
            # read-modify-write, is not what S180 is about -- counting it turns
            # every `x[i] = x[i] + d` kernel into a false positive.
            reads = [s for s in sites if s[2] in ("read", "rmw")]
            writes = [s for s in sites if s[2] in ("write", "rmw")]
            rows.append((p, len(reads), len(writes), sites))

        hot = [r for r in rows if r[1] > args.threshold]
        if args.quiet and not hot:
            continue

        print(f"{name} (line {line_of(text, km.start())})")
        width = max(len(r[0]) for r in rows)
        for p, nr, nw, sites in sorted(rows, key=lambda r: -r[1]):
            mark = "  <- FLAG" if nr > args.threshold else ""
            kinds = ", ".join(sorted({k for k, _, _ in sites})) or "-"
            print(f"  {p.ljust(width)}  {nr:>3} read  {nw:>3} write  "
                  f"[{kinds}]{mark}")

        if hot:
            flagged_any = True
            print()
            for p, nr, _, _ in hot:
                print(f"  FLAG: {p!r} is READ {nr} times per thread.")
            print("  Compute the reuse working set and compare it against the "
                  "target's cache:")
            print("      reuse_working_set = (resident waves) x "
                  "(bytes each holds between reuses)")
            print("  If it does not fit, the re-reads are DRAM traffic. "
                  "See cuda-to-hip-porting S180.")
        print()

    if examined == 0:
        die("no kernel bodies could be parsed")

    return 1 if flagged_any else 0


if __name__ == "__main__":
    sys.exit(main())
