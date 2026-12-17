#!/usr/bin/env bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# capture_golden_nvidia.sh — Tier-1 golden capture on an NVIDIA reference box.
#
# Builds and runs the ORIGINAL CUDA function on an NVIDIA box, feeding
# deterministic inputs, and dumps its output as golden data to compare the HIP
# port against on the AMD box (see compare_hip_amd.sh).
#
# STATUS: skeleton, pending hardware validation. The round trip has not yet been
# exercised end-to-end (it needs simultaneous access to both machines). Flagged
# where a first real run must fill in a box-specific detail.
#
# Credentials are read from the environment at runtime and NEVER stored:
#   REF_BOX_HOST   hostname/ip of the NVIDIA reference box        (required)
#   REF_BOX_USER   ssh user                                        (required)
#   REF_BOX_JUMP   optional bastion/jump host (ProxyJump)          (optional)
#   REF_BOX_ARCH   nvcc -arch value for the reference box          (required)
# Password / key: handled by ssh-agent or interactively. This script writes no
# secret to disk.
#
# Usage:
#   capture_golden_nvidia.sh <cuda_src> <driver_src> <inputs.bin> <golden_out.bin>
#
# <driver_src> must call ONLY the function under test on the provided inputs and
# write its raw output — not the whole library — so the golden isolates that one
# function.

set -euo pipefail

CUDA_SRC="${1:?need the original CUDA source file for the function under test}"
DRIVER_SRC="${2:?need the driver that calls ONLY that function}"
INPUTS_BIN="${3:?need the deterministic inputs.bin}"
GOLDEN_OUT="${4:?need the output path for golden_out.bin}"

# No default: the reference box's compute capability is a property of that
# machine, and guessing it wrong produces a golden built for the wrong target.
# Discover it with `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`.

# --- Tier-1 is opt-in: no reference box configured => clean exit, fall back ---
if [[ -z "${REF_BOX_HOST:-}" || -z "${REF_BOX_USER:-}" || -z "${REF_BOX_ARCH:-}" ]]; then
  echo "[capture_golden_nvidia] No REF_BOX_HOST/REF_BOX_USER/REF_BOX_ARCH set."
  echo "[capture_golden_nvidia] Tier-1 golden capture is opt-in; skipping."
  echo "[capture_golden_nvidia] Fall back to a Tier-2 oracle (CPU reference / invariant)."
  exit 3   # 3 = "no reference box" — caller treats as skip, not failure
fi

SSH_OPTS=(-o StrictHostKeyChecking=accept-new)
if [[ -n "${REF_BOX_JUMP:-}" ]]; then
  SSH_OPTS+=(-J "${REF_BOX_USER}@${REF_BOX_JUMP}")
  # NOTE (pending-validation): an older sshd on the reference box may not
  # support ProxyJump/accept-new. If so, stage this script on the jump host and
  # run the inner hop from there (see nvidia-amd-golden-parity.md).
fi
REMOTE="${REF_BOX_USER}@${REF_BOX_HOST}"
WORK="/tmp/ut_golden_$$"

echo "[capture_golden_nvidia] Reference box: ${REMOTE} (arch ${REF_BOX_ARCH})"
ssh "${SSH_OPTS[@]}" "${REMOTE}" "mkdir -p ${WORK}"

# --- stage sources + inputs ---
scp "${SSH_OPTS[@]}" "${CUDA_SRC}" "${DRIVER_SRC}" "${INPUTS_BIN}" "${REMOTE}:${WORK}/"

CUDA_BASE="$(basename "${CUDA_SRC}")"
DRIVER_BASE="$(basename "${DRIVER_SRC}")"
INPUTS_BASE="$(basename "${INPUTS_BIN}")"

# --- build + run on the reference box ---
# NOTE (pending-validation): nvcc path and any -I include dirs for the function's
# headers are box-specific; fill in on first real run.
ssh "${SSH_OPTS[@]}" "${REMOTE}" bash -c "'
  set -e
  cd ${WORK}
  nvcc -O2 -arch=${REF_BOX_ARCH} ${DRIVER_BASE} ${CUDA_BASE} -o golden_driver
  ./golden_driver ${INPUTS_BASE} golden_out.bin
'"

# --- retrieve golden ---
scp "${SSH_OPTS[@]}" "${REMOTE}:${WORK}/golden_out.bin" "${GOLDEN_OUT}"
ssh "${SSH_OPTS[@]}" "${REMOTE}" "rm -rf ${WORK}"

echo "[capture_golden_nvidia] Golden written: ${GOLDEN_OUT}"
