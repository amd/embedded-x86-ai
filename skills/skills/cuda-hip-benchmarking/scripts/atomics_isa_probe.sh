#!/usr/bin/env bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# B10 -- does -munsafe-fp-atomics actually change the generated code?
#
# WHY THIS EXISTS
#   Without the flag, hipcc lowers atomicAdd(float*) to a global_atomic_cmpswap_b32
#   RETRY LOOP instead of the native global_atomic_add_f32. Retry loops degrade
#   quadratically under contention, which is exactly what atomic-scatter kernels
#   generate. On one library the flag moved roughly a third of the benchmark
#   cases, several of them by a large factor.
#
#   Timings alone do not establish the mechanism -- a shared GPU, a clock ramp or
#   an unrelated build change produce the same shape of improvement. This script
#   counts the instructions, so the claim is checkable.
#
# THE TRAP THIS SCRIPT AVOIDS
#   The obvious approach, `hipcc --genco` then llvm-objdump, DOES NOT WORK:
#   --genco emits a *bundled* code object. `file` reports "data", llvm-objdump
#   disassembles nothing, and the probe reports zero atomics on BOTH sides. That
#   reads as "the flag changes nothing" -- a false negative that looks like a
#   finding. Use --offload-device-only -S and read the assembly text.
#
# USAGE
#   atomics_isa_probe.sh --arch <gpu-arch> -- <compile flags> -- file1.hip file2.hip ...
#
# INTERPRETING THE OUTPUT
#   add_f32 rising and cmpswap falling to zero  = flag is doing its job.
#   EXACTLY HALF converting is expected, not a partial failure, when a dtype
#   dispatch instantiates the kernel for both Float32 and Float64, and a target with no
#   native f64 atomic, so the double instantiations keep the CAS loop and always
#   will. Open3D's RegistrationCUDA shows 2014 -> 1007/1007 for this reason.
#
# SAFETY (state this wherever the flag is documented)
#   -munsafe-fp-atomics is safe for COARSE-GRAINED device memory, which is what
#   hipMalloc returns. It is NOT safe for fine-grained or managed allocations,
#   where the native instruction is not coherent with host access.

set -uo pipefail

ARCH=""; CFLAGS=(); FILES=(); seen_sep=0
while [ $# -gt 0 ]; do
    case "$1" in
        --arch) ARCH="$2"; shift 2 ;;
        --)     seen_sep=$((seen_sep+1)); shift
                if [ "$seen_sep" -eq 1 ]; then
                    while [ $# -gt 0 ] && [ "$1" != "--" ]; do CFLAGS+=("$1"); shift; done
                fi ;;
        *)      FILES+=("$1"); shift ;;
    esac
done

[ ${#FILES[@]} -eq 0 ] && { sed -n '5,45p' "$0" >&2; exit 2; }
ARCH="${ARCH:-$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-f]+' || true)}"
if [[ -z "$ARCH" ]]; then
    echo "error: could not detect a GPU target; pass --arch <gpu-arch>" >&2
    exit 2
fi

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

printf '%-30s %-22s %9s %9s %8s\n' "TRANSLATION UNIT" "FLAG" "add_f32" "cmpswap" "ds_add"
printf '%.0s-' {1..84}; echo

any_change=0
for src in "${FILES[@]}"; do
    base="$(basename "$src")"
    declare -A got=()
    for mode in "" "-munsafe-fp-atomics"; do
        asm="$TMP/$(basename "${src%.*}")${mode:+_unsafe}.s"
        # --offload-device-only -S : assembly TEXT. Not --genco; see header.
        if ! hipcc $mode -x hip --offload-arch="$ARCH" -std=c++17 -O3 -w \
                  "${CFLAGS[@]+"${CFLAGS[@]}"}" --offload-device-only -S "$src" \
                  -o "$asm" 2>"$TMP/err"; then
            printf '%-30s %-22s %s\n' "$base" "${mode:-(no flag)}" "BUILD FAILED"
            grep -m1 -E 'error:' "$TMP/err" | sed 's/^/      /' | cut -c1-72
            continue 2
        fi
        add=$(grep -c 'global_atomic_add_f32'  "$asm" || true)
        cas=$(grep -c 'global_atomic_cmpswap'  "$asm" || true)
        ds=$( grep -cE 'ds_add_(rtn_)?f32'     "$asm" || true)
        printf '%-30s %-22s %9s %9s %8s\n' "$base" "${mode:-(no flag)}" "$add" "$cas" "$ds"
        got["${mode:-off}_add"]=$add; got["${mode:-off}_cas"]=$cas
    done
    # Flag the interesting cases rather than making the reader diff the columns.
    a_off=${got[off_add]:-0}; a_on=${got[-munsafe-fp-atomics_add]:-0}
    c_off=${got[off_cas]:-0}; c_on=${got[-munsafe-fp-atomics_cas]:-0}
    if [ "$a_on" -gt "$a_off" ]; then
        any_change=1
        if [ "$c_on" -eq 0 ]; then
            echo "      -> fully converted ($c_off CAS loops eliminated)"
        elif [ "$c_on" -gt 0 ] && [ "$a_on" -eq "$c_on" ]; then
            echo "      -> EXACTLY HALF converted: expected for a Float32/Float64 dispatch;"
            echo "         A target with no native f64 atomic keeps the CAS loop there."
        else
            echo "      -> partially converted ($c_on CAS loops remain)"
        fi
    fi
    unset got
done

printf '%.0s-' {1..84}; echo
if [ "$any_change" -eq 1 ]; then
    echo "The flag changes the emitted code. Re-measure any benchmark taken without it."
else
    echo "No change in emitted atomics. Either these TUs use no float atomics, or the"
    echo "probe is not reaching device code -- check the build flags before concluding."
fi
