#!/usr/bin/env bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# compare_hip_amd.sh — build + run the ported HIP function on the AMD box and
# compare its output against a reference.
#
# Two modes:
#   Tier 1 (golden):  compare against golden_out.bin captured on the NVIDIA box
#                     by capture_golden_nvidia.sh.
#   Tier 2 (local):   if no golden is given, the HIP driver is expected to self-
#                     check against a CPU reference / invariant it computes
#                     internally (UT1-UT3) and return nonzero on mismatch.
#
# STATUS: skeleton. The Tier-2 build+run path mirrors a shipped standalone
# kernel harness and is the validated default; the Tier-1 golden-compare branch
# is pending hardware validation (needs a real golden_out.bin).
#
# Usage:
#   compare_hip_amd.sh <hip_src> <driver_src> <inputs.bin> [golden_out.bin] [tol]
#
# <driver_src> calls ONLY the function under test, reads <inputs.bin>, writes
# hip_out.bin, and (Tier 2) self-checks. <tol> is the relative-RMS gate for float
# comparison (see cuda-to-hip-porting S138); default 5e-3. Ignored for Tier 2.

set -euo pipefail

HIP_SRC="${1:?need the ported HIP source file}"
DRIVER_SRC="${2:?need the driver that calls ONLY that function}"
INPUTS_BIN="${3:?need the same deterministic inputs.bin used for the golden}"
GOLDEN_OUT="${4:-}"
TOL="${5:-5e-3}"

# Detect the installed target rather than assuming one: a golden built for the
# wrong arch compares clean against nothing useful.
: "${GPU_ARCH:=$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-f]+' || true)}"
if [[ -z "${GPU_ARCH}" ]]; then
  echo "[compare_hip_amd] Could not detect a GPU target." >&2
  echo "[compare_hip_amd] Set GPU_ARCH=<target> (see 'rocminfo' or 'amdgpu-arch')." >&2
  exit 2
fi
HIPCC="${HIPCC:-hipcc}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "[compare_hip_amd] Building for ${GPU_ARCH} with ${HIPCC}"
"${HIPCC}" -O2 --offload-arch="${GPU_ARCH}" \
  "${DRIVER_SRC}" "${HIP_SRC}" -o "${WORK}/hip_driver"

echo "[compare_hip_amd] Running HIP function"
"${WORK}/hip_driver" "${INPUTS_BIN}" "${WORK}/hip_out.bin"
RUN_RC=$?

# --- Tier 2: driver self-checked against a CPU reference / invariant ---
if [[ -z "${GOLDEN_OUT}" ]]; then
  if [[ ${RUN_RC} -eq 0 ]]; then
    echo "[compare_hip_amd] Tier-2 self-check PASSED"
    exit 0
  else
    echo "[compare_hip_amd] Tier-2 self-check FAILED (rc=${RUN_RC})"
    exit 1
  fi
fi

# --- Tier 1: compare hip_out.bin against golden_out.bin ---
# relative-RMS gate per cuda-to-hip-porting S138; finiteness checked separately
# per S134 (an all-NaN output must not slip through a loose tolerance).
echo "[compare_hip_amd] Tier-1 golden compare (tol=${TOL})"
python3 - "${WORK}/hip_out.bin" "${GOLDEN_OUT}" "${TOL}" <<'PY'
import sys, struct, math
hip_p, gold_p, tol = sys.argv[1], sys.argv[2], float(sys.argv[3])
def load(p):
    with open(p, "rb") as f: b = f.read()
    n = len(b)//4
    return list(struct.unpack(f"<{n}f", b[:n*4]))
a, e = load(hip_p), load(gold_p)
if len(a) != len(e):
    print(f"[compare] shape mismatch: hip {len(a)} vs golden {len(e)}"); sys.exit(1)
if not all(math.isfinite(x) for x in a):
    print("[compare] FAIL: hip output contains NaN/Inf"); sys.exit(1)
num = math.sqrt(sum((x-y)**2 for x, y in zip(a, e))/len(a))
den = math.sqrt(sum(y*y for y in e)/len(e)) + 1e-8
r = num/den
print(f"[compare] err_ratio={r:.3e}  max_abs={max(abs(x-y) for x,y in zip(a,e)):.3e}")
if r <= tol:
    print(f"[compare] PASSED (<= {tol:.1e})"); sys.exit(0)
print(f"[compare] FAILED (> {tol:.1e}) — diagnose per S138 before loosening"); sys.exit(1)
PY
