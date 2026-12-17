#!/usr/bin/env bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# B4 -- prove a port's translation units actually emit DEVICE code.
#
# WHY THIS EXISTS
#   A translation unit whose kernels all sit behind an inactive #ifdef compiles
#   perfectly cleanly and produces a valid object file with no device code in it.
#   Exit status 0 therefore proves nothing. Every benchmark number taken from
#   such a TU is measuring an empty launch.
#
# WHAT IT CHECKS
#   HIP  : a .hip_fatbin section is present in the object, and the kernel count
#          found in the source is non-zero.
#   CUDA : cuobjdump -elf reports per-kernel .text._Z sections.
#
# IMPORTANT -- the trap this script exists to avoid
#   An earlier ad-hoc version of this check reported "all NO" and nearly sent us
#   chasing a non-existent porting bug. It was writing objects into a directory
#   that did not exist with stderr redirected to /dev/null, so every compile
#   failed silently and every object was missing. A proof tool that cannot tell
#   "no device code" from "no file" is worse than no tool, because it is
#   believed. This script therefore checks the compiler's return code FIRST and
#   reports COMPILE-FAIL distinctly from NO-DEVICE-CODE.
#
# USAGE
#   prove_device_code.sh --hip  --arch <gpu-arch> -- <compile flags> -- file1.hip file2.hip ...
#   prove_device_code.sh --cuda --arch <sm_NN>  -- <compile flags> -- file1.cu  file2.cu  ...
#
#   Everything between the first '--' and the second is passed to the compiler
#   (include paths, -D, -include, -std, ...). Files follow the second '--'.
#
# EXIT
#   0 = every TU with kernels emitted device code
#   1 = at least one TU compiled but emitted no device code  (the dangerous case)
#   2 = at least one TU failed to compile                    (fix this first)

set -uo pipefail

MODE=""; ARCH=""; CFLAGS=(); FILES=()
seen_sep=0
while [ $# -gt 0 ]; do
    case "$1" in
        --hip)   MODE=hip;  shift ;;
        --cuda)  MODE=cuda; shift ;;
        --arch)  ARCH="$2"; shift 2 ;;
        --)      seen_sep=$((seen_sep+1)); shift
                 if [ "$seen_sep" -eq 1 ]; then
                     while [ $# -gt 0 ] && [ "$1" != "--" ]; do CFLAGS+=("$1"); shift; done
                 fi ;;
        *)       FILES+=("$1"); shift ;;
    esac
done

if [ -z "$MODE" ] || [ ${#FILES[@]} -eq 0 ]; then
    sed -n '5,40p' "$0" >&2
    exit 2
fi

# A real temp dir, created up front. See the note above about why this matters.
OBJDIR="$(mktemp -d)"
trap 'rm -rf "$OBJDIR"' EXIT

case "$MODE" in
    hip)  ARCH="${ARCH:-$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-f]+' || true)}"
          [[ -n "$ARCH" ]] || { echo "error: no GPU target detected; pass --arch" >&2; exit 2; }
          CC=hipcc; ARCHFLAG="--offload-arch=$ARCH"; XLANG=(-x hip) ;;
    cuda) ARCH="${ARCH:?pass --arch <sm_NN> for the CUDA leg}"
          CC=nvcc;  ARCHFLAG="-arch=$ARCH";          XLANG=(-x cu)  ;;
esac

printf '%-38s %8s %10s %s\n' "TRANSLATION UNIT" "KERNELS" "DEVCODE" "VERDICT"
printf '%.0s-' {1..78}; echo

ok=0; nodev=0; failed=0; total_kernels=0
for src in "${FILES[@]}"; do
    base="$(basename "$src")"
    # Kernel count from the source: a TU with no __global__ is not expected to
    # carry device code, and must not be reported as a failure.
    k=$(grep -c '^[[:space:]]*__global__' "$src" 2>/dev/null || echo 0)
    obj="$OBJDIR/${base%.*}.o"

    err="$("$CC" "${XLANG[@]}" $ARCHFLAG -std=c++17 -O2 -w "${CFLAGS[@]+"${CFLAGS[@]}"}" \
            -c "$src" -o "$obj" 2>&1)"
    rc=$?

    if [ $rc -ne 0 ]; then
        printf '%-38s %8s %10s %s\n' "$base" "$k" "-" "COMPILE-FAIL"
        echo "$err" | grep -m1 -E 'error:|fatal' | sed 's/^/      /' | cut -c1-76
        failed=$((failed+1)); continue
    fi

    if [ "$MODE" = hip ]; then
        dev=$(readelf -SW "$obj" 2>/dev/null | grep -c '\.hip_fatbin' || true)
        stubs=$(nm -C "$obj" 2>/dev/null | grep -c '__device_stub' || true)
        label="fatbin=$dev stub=$stubs"
        has_dev=$([ "${dev:-0}" -gt 0 ] && echo 1 || echo 0)
    else
        dev=$(cuobjdump -elf "$obj" 2>/dev/null | grep -c '\.text\._Z' || true)
        label="$dev syms"
        has_dev=$([ "${dev:-0}" -gt 0 ] && echo 1 || echo 0)
    fi

    total_kernels=$((total_kernels + k))
    if [ "$k" -eq 0 ]; then
        printf '%-38s %8s %10s %s\n' "$base" "0" "$label" "ok (no kernels)"
        ok=$((ok+1))
    elif [ "$has_dev" -eq 1 ]; then
        printf '%-38s %8s %10s %s\n' "$base" "$k" "$label" "OK"
        ok=$((ok+1))
    else
        printf '%-38s %8s %10s %s\n' "$base" "$k" "$label" "*** NO DEVICE CODE ***"
        nodev=$((nodev+1))
    fi
done

printf '%.0s-' {1..78}; echo
echo "TUs ok=$ok  no-device-code=$nodev  compile-fail=$failed   kernels counted=$total_kernels"
[ "$failed" -gt 0 ] && { echo "FIX THE COMPILE FAILURES FIRST -- their device code is unknown, not absent." >&2; exit 2; }
[ "$nodev"  -gt 0 ] && { echo "Benchmarks over these TUs would time empty launches." >&2; exit 1; }
echo "All translation units with kernels emitted device code."
exit 0
