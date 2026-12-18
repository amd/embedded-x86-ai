#!/usr/bin/env bash
# Sets up the SAPIEN twin: the simulator's source at its pinned commit, and .venv-sapien
# with that source installed. Where the source lies (third_party/, in the workshop) and
# which commit is pinned are read from src/so101_smolvla_sam3/sapien_config.py (SAPIEN_SOURCE,
# SAPIEN_COMMIT), the one place that names them. Runs again without redoing what is done.
set -euo pipefail

cd "$(dirname "$0")/.."

[[ -x .venv/bin/python ]] || {
  echo "no Python at .venv/bin/python; create .venv as README.md, Environment, says" >&2
  exit 1
}
settings="$(PYTHONPATH=src .venv/bin/python -c \
  'from so101_smolvla_sam3.sapien_config import SAPIEN_COMMIT, SAPIEN_SOURCE; print(SAPIEN_SOURCE); print(SAPIEN_COMMIT)')" || {
  echo "could not read SAPIEN_SOURCE and SAPIEN_COMMIT from so101_smolvla_sam3.sapien_config" >&2
  exit 1
}
{ read -r source_dir; read -r commit; } <<<"$settings"

if [[ ! -d "$source_dir/.git" ]]; then
  git clone https://github.com/Xbotics-Embodied-AI-club/Xbotics-SO101-Sim.git "$source_dir"
fi

if [[ -n "$(git -C "$source_dir" status --short)" ]]; then
  echo "SAPIEN source has local changes; refusing to change revisions: $source_dir" >&2
  exit 1
fi

git -C "$source_dir" fetch origin "$commit"
git -C "$source_dir" checkout --detach "$commit"

if [[ ! -x .venv-sapien/bin/python ]]; then
  uv venv --python 3.12 .venv-sapien
fi
uv pip install --python .venv-sapien/bin/python -e "$source_dir"

.venv-sapien/bin/python -c \
  "import mani_skill, sapien, so101_sim; print(so101_sim.__file__)"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$commit"
