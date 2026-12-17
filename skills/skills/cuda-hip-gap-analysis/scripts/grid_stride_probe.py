#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Byte stride between concurrently-resident workgroups (S179 / G5).

`blockIdx.x` varies fastest on dispatch, on both CUDA and HIP. So the workgroups
that are concurrently resident differ in the FIRST grid dimension. If the thing
that dimension indexes is not also the thing that moves least in memory, the
mapping is inverted for locality -- and a faithful port carries that over from
the source, where it may have been fine.

This is arithmetic. It needs no GPU, no build and no profiler.

    grid_stride_probe.py --grid total_tiles,H \
                         --tensor T,H,D --dtype bf16 \
                         --map total_tiles=T:16 --map H=H

Reads as: the launch is dim3(total_tiles, H); the primary tensor is [T, H, D];
grid dimension `total_tiles` indexes tensor axis T in steps of 16 (CHUNK), and
grid dimension `H` indexes tensor axis H in steps of 1.

Exit status: 0 = no flag, 1 = flagged (stride over the threshold), 2 = bad input.
"""

import argparse
import sys

DTYPE_BYTES = {
    "fp8": 1, "e4m3": 1, "e5m2": 1, "int8": 1, "uint8": 1, "char": 1,
    "fp16": 2, "half": 2, "bf16": 2, "bfloat16": 2, "int16": 2, "short": 2,
    "fp32": 4, "float": 4, "int32": 4, "int": 4, "tf32": 4,
    "fp64": 8, "double": 8, "int64": 8, "long": 8,
}

# A workgroup's neighbours should land within a cache line or three. Anything
# past a few KB means consecutive dispatches touch unrelated DRAM pages.
DEFAULT_THRESHOLD = 4096


def die(msg):
    print(f"grid_stride_probe: {msg}", file=sys.stderr)
    sys.exit(2)


def parse_named_dims(spec, what):
    """'T,H,D' or 'T=4096,H=96,D=128' -> [(name, extent_or_None), ...]"""
    out = []
    for field in spec.split(","):
        field = field.strip()
        if not field:
            die(f"empty entry in --{what} {spec!r}")
        if "=" in field:
            name, _, extent = field.partition("=")
            name, extent = name.strip(), extent.strip()
            try:
                out.append((name, int(extent, 0)))
            except ValueError:
                die(f"--{what}: extent of {name!r} is not an integer: {extent!r}")
        else:
            out.append((field, None))
    return out


def parse_map(entries):
    """--map griddim=tensoraxis[:step] -> {griddim: (axis, step)}"""
    mapping = {}
    for entry in entries:
        lhs, sep, rhs = entry.partition("=")
        if not sep:
            die(f"--map needs griddim=axis[:step], got {entry!r}")
        axis, _, step = rhs.partition(":")
        try:
            step_n = int(step, 0) if step else 1
        except ValueError:
            die(f"--map: step of {lhs!r} is not an integer: {step!r}")
        if step_n < 1:
            die(f"--map: step of {lhs!r} must be >= 1, got {step_n}")
        mapping[lhs.strip()] = (axis.strip(), step_n)
    return mapping


def main():
    ap = argparse.ArgumentParser(
        description="Byte stride between concurrently-resident workgroups (S179).",
        epilog="Exit 0 = no flag, 1 = flagged, 2 = bad input.",
    )
    ap.add_argument("--grid", required=True, metavar="X[,Y[,Z]]",
                    help="launch grid dimension NAMES, fastest-varying first: "
                         "dim3(a, b) -> --grid a,b")
    ap.add_argument("--tensor", required=True, metavar="A=n,B=n,C=n",
                    help="primary tensor axes, outermost first, with extents: "
                         "[T, H, D] -> --tensor T=4096,H=96,D=128")
    ap.add_argument("--dtype", required=True,
                    help="element type: " + ", ".join(sorted(set(DTYPE_BYTES))))
    ap.add_argument("--map", action="append", default=[], metavar="GRIDDIM=AXIS[:STEP]",
                    help="which tensor axis each grid dimension indexes, and how "
                         "many elements of it one workgroup covers (default 1). "
                         "Repeatable.")
    ap.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD,
                    help=f"flag strides above this many bytes (default {DEFAULT_THRESHOLD})")
    args = ap.parse_args()

    dtype = args.dtype.lower()
    if dtype not in DTYPE_BYTES:
        die(f"unknown --dtype {args.dtype!r}; known: {', '.join(sorted(set(DTYPE_BYTES)))}")
    esize = DTYPE_BYTES[dtype]

    grid = [name for name, _ in parse_named_dims(args.grid, "grid")]
    tensor = parse_named_dims(args.tensor, "tensor")
    missing = [n for n, e in tensor if e is None]
    if missing:
        die(f"--tensor needs an extent for every axis; missing: {', '.join(missing)}")
    axes = [n for n, _ in tensor]
    extents = {n: e for n, e in tensor}

    mapping = parse_map(args.map)
    unknown_grid = [g for g in mapping if g not in grid]
    if unknown_grid:
        die(f"--map names grid dimensions not in --grid: {', '.join(unknown_grid)}")
    unknown_axis = [a for a, _ in mapping.values() if a not in extents]
    if unknown_axis:
        die(f"--map names tensor axes not in --tensor: {', '.join(unknown_axis)}")

    # Row-major element strides: innermost axis has stride 1.
    elem_stride = {}
    acc = 1
    for name, _ in reversed(tensor):
        elem_stride[name] = acc
        acc *= extents[name]
    total_bytes = acc * esize

    fastest = grid[0]
    if fastest not in mapping:
        die(f"the fastest-varying grid dimension {fastest!r} has no --map entry; "
            f"that is the one the result depends on")

    print(f"element size     : {esize} B ({dtype})")
    print(f"tensor           : [{', '.join(f'{n}={extents[n]}' for n in axes)}] "
          f"= {total_bytes:,} B")
    print(f"grid             : dim3({', '.join(grid)})  "
          f"-- {fastest} varies fastest on dispatch")
    print()

    rows = []
    for g in grid:
        if g not in mapping:
            rows.append((g, "-", "-", None))
            continue
        axis, step = mapping[g]
        stride = elem_stride[axis] * step * esize
        rows.append((g, f"{axis} (step {step})", f"{stride:,}", stride))

    width = max(len(r[0]) for r in rows)
    print(f"{'grid dim'.ljust(width)}  {'indexes':<22}  {'byte stride':>14}")
    print(f"{'-' * width}  {'-' * 22}  {'-' * 14}")
    for name, what, shown, _ in rows:
        marker = "  <- fastest" if name == fastest else ""
        print(f"{name.ljust(width)}  {what:<22}  {shown:>14}{marker}")
    print()

    stride = dict((r[0], r[3]) for r in rows)[fastest]
    mapped = [(g, s) for g, _, _, s in rows if s is not None]
    best = min(mapped, key=lambda kv: kv[1])

    print(f"stride between concurrently-resident workgroups: {stride:,} B")

    if stride > args.threshold:
        print(f"FLAG: {stride:,} B exceeds the {args.threshold:,} B threshold.")
        if best[0] != fastest:
            print(f"      Grid dimension {best[0]!r} moves least in memory "
                  f"({best[1]:,} B). The mapping is inverted for locality.")
            print(f"      Swap the grid dimensions and the matching blockIdx "
                  f"reads together: dim3({best[0]}, ...) with {best[0]} first.")
            print(f"      Expected stride after the swap: {best[1]:,} B.")
        else:
            print("      This is already the tightest mapping available from the "
                  "axes given; the working set itself is sparse.")
        print("      See cuda-to-hip-porting S179.")
        return 1

    print(f"OK: at or below the {args.threshold:,} B threshold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
