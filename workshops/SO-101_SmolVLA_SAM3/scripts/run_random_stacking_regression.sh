#!/usr/bin/env bash
# Seeded SAPIEN stacking episodes with task-specific reports and videos.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
exec .venv/bin/python -u -m so101_smolvla_sam3.sapien_rollout "$@"
