#!/usr/bin/env bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# B1 -- kernel census for a port tree.
#
# WHY THIS EXISTS
#   "How many kernels does this library have?" has three different answers and
#   the naive grep gives a fourth, larger than all of them. On Open3D:
#
#       grep -rc __global__ over the tree ....... 120   <- wrong, counts everything
#       definitions in .hip/.cu translation units  36   <- what a suite can cover
#       definitions in templated headers ........  38   <- reachable via dispatch only
#       duplicate .cu copies of the same TU .....  34   <- same kernel twice
#       declarations with no body ...............  21   <- not a definition
#
#   Reporting 36 as "all of them" overstates coverage by half. The natural error
#   direction is to overstate, so the breakdown has to be mechanical.
#
# USAGE
#   count_kernels.sh <port-dir> [--ext hip]      # default extension: hip
#
# OUTPUT
#   A census table, then the two numbers worth quoting:
#     - kernels defined in translation units  (the benchmarkable set)
#     - total kernel definitions              (the denominator for coverage)

set -uo pipefail

DIR="${1:-.}"
EXT="hip"
[ "${2:-}" = "--ext" ] && EXT="${3:-hip}"

[ -d "$DIR" ] || { echo "not a directory: $DIR" >&2; exit 2; }

# A definition has a body: the __global__ line, or a following line, reaches '{'
# before a ';'. A declaration ends at ';'. We approximate with a two-line window,
# which is correct for every formatting style seen across six libraries, and
# report declarations separately so the approximation is visible rather than
# silently folded into the total.
count_defs() {   # <file>
    awk '
        /^[[:space:]]*__global__/ { pending=1; buf=$0; next }
        pending { buf = buf " " $0 }
        pending && buf ~ /\{/  { n++; pending=0; next }
        pending && buf ~ /;/   { pending=0; next }
        END { print n+0 }
    ' "$1"
}
count_decls() {  # <file>
    awk '
        /^[[:space:]]*__global__/ { pending=1; buf=$0; next }
        pending { buf = buf " " $0 }
        pending && buf ~ /\{/  { pending=0; next }
        pending && buf ~ /;/   { n++; pending=0; next }
        END { print n+0 }
    ' "$1"
}

tu_defs=0; hdr_defs=0; decls=0; dup_defs=0
tu_files=0; hdr_files=0

echo "=== translation units (*.$EXT) ==="
while IFS= read -r f; do
    d=$(count_defs "$f"); c=$(count_decls "$f")
    tu_defs=$((tu_defs+d)); decls=$((decls+c))
    [ "$d" -gt 0 ] && { tu_files=$((tu_files+1)); printf '  %-54s %3d\n' "${f#"$DIR"/}" "$d"; }
done < <(find "$DIR" -name "*.$EXT" -type f | sort)

echo
echo "=== templated headers (*.h, *.hpp, *.cuh) ==="
while IFS= read -r f; do
    d=$(count_defs "$f"); c=$(count_decls "$f")
    hdr_defs=$((hdr_defs+d)); decls=$((decls+c))
    [ "$d" -gt 0 ] && { hdr_files=$((hdr_files+1)); printf '  %-54s %3d\n' "${f#"$DIR"/}" "$d"; }
done < <(find "$DIR" \( -name '*.h' -o -name '*.hpp' -o -name '*.cuh' \) -type f | sort)

# Duplicate .cu siblings: a .cu next to a .hip of the same stem is the same
# kernel counted twice. Ports that keep the original alongside the translation
# hit this; it is the single biggest source of inflated counts.
while IFS= read -r f; do
    sib="${f%.cu}.$EXT"
    [ -f "$sib" ] && dup_defs=$((dup_defs + $(count_defs "$f")))
done < <(find "$DIR" -name '*.cu' -type f | sort)

total=$((tu_defs + hdr_defs))
echo
printf '%.0s=' {1..66}; echo
printf '  %-46s %5d\n' "definitions in translation units"        "$tu_defs"
printf '  %-46s %5d\n' "definitions in templated headers"        "$hdr_defs"
printf '  %-46s %5d\n' "declarations (no body, not definitions)" "$decls"
printf '  %-46s %5d\n' "duplicate .cu copies of a ported TU"     "$dup_defs"
printf '%.0s-' {1..66}; echo
printf '  %-46s %5d   (in %d files)\n' "BENCHMARKABLE (TU definitions)" "$tu_defs" "$tu_files"
printf '  %-46s %5d\n' "TOTAL DEFINITIONS (coverage denominator)" "$total"
printf '%.0s=' {1..66}; echo
echo
if [ "$total" -gt 0 ]; then
    pct=$(awk -v a="$tu_defs" -v b="$total" 'BEGIN{printf "%.0f", 100*a/b}')
    echo "A suite covering every TU kernel reaches ${tu_defs}/${total} = ${pct}%."
    echo "Quote BOTH numbers. \"${tu_defs} of ${tu_defs}\" is true and misleading."
fi
