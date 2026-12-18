#!/usr/bin/env bash
# Sets up SAM 3, the outlines of the three-cube use case (make setup-sam3), from the [outlines] section
# of configs/models.toml:
#   1. the reference sam3-tracker-rocm, cloned and put at the commit that section names;
#   2. its model weights (facebook/sam3, model.safetensors, 3.4 GB), linked from the Hugging Face cache into
#      the reference's model/sam3. The model is gated: the account has to have accepted Meta's SAM License at
#      https://huggingface.co/facebook/sam3 and be signed in (`hf auth login`);
#   3. .venv-sam3, with scripts/setup_sam3_env.sh;
#   4. the model compiled for this machine's graphics at 504 pixels, once, about 25 minutes of work on the
#      integrated graphics. ARTIFACT_MANIFEST.json says the build is complete.
# Runs again without redoing what is done.
set -euo pipefail

workshop="$(cd "$(dirname "$0")/.." && pwd)"
cd "$workshop"
# shellcheck source=scripts/sam3_reference_settings.sh
source "$workshop/scripts/sam3_reference_settings.sh"
python="$workshop/.venv/bin/python"
[[ -x "$python" ]] || { echo "setup_sam3_ref: no $python; run make setup-env first" >&2; exit 1; }
sam3_check_device

checkout="$(sam3_setting checkout)"
commit="$(sam3_setting commit)"
model_dir="$(sam3_setting model_dir)"
compiled_dir="$(sam3_setting compiled_dir)"
repository="https://github.com/harrysungit/sam3-tracker-rocm.git"

echo "== 1 of 4: the reference at $commit"
if [[ ! -d "$checkout/.git" ]]; then
  git clone "$repository" "$checkout"
fi
if [[ "$(git -C "$checkout" rev-parse HEAD)" != "$commit" ]]; then
  git -C "$checkout" fetch origin "$commit"
  git -C "$checkout" checkout --detach "$commit"
fi
echo "present: $checkout at $commit"

echo "== 2 of 4: the model weights"
if [[ -e "$model_dir/model.safetensors" ]]; then
  echo "present: $model_dir/model.safetensors"
else
  weights="$("$python" - <<'PY'
import sys
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

try:
    print(hf_hub_download("facebook/sam3", "model.safetensors"))
except (GatedRepoError, HfHubHTTPError) as exc:
    sys.exit("facebook/sam3 is gated: accept Meta's SAM License at https://huggingface.co/facebook/sam3 "
             f"and sign in with `hf auth login`. ({type(exc).__name__})")
PY
)"
  ln -s "$weights" "$model_dir/model.safetensors"
  echo "linked: $model_dir/model.safetensors"
fi

echo "== 3 of 4: .venv-sam3"
# The environment is present when its packages load. They are imported in the order the SAM 3 worker
# loads them, torch first (src/so101_smolvla_sam3/sam3_worker.py). Until 2026-12-16 this line imported
# migraphx before torch, with the error output discarded: in that order the process ends with a
# segmentation fault (README.md, "Which ROCm release each part runs on"), so the environment was never
# found present and the script that installs it ran at every run. The error output is shown now.
if [[ -x .venv-sam3/bin/python ]] && .venv-sam3/bin/python -c 'import torch, migraphx, onnxruntime, transformers'; then
  echo "present: .venv-sam3"
else
  ./scripts/setup_sam3_env.sh
fi

echo "== 4 of 4: the compiled model, $compiled_dir"
if [[ -f "$compiled_dir/ARTIFACT_MANIFEST.json" ]]; then
  echo "present: ARTIFACT_MANIFEST.json"
else
  # The reference tunes its kernels by timing and builds only in the performance power mode.
  if command -v powerprofilesctl >/dev/null 2>&1 && [[ "$(powerprofilesctl get)" != performance ]]; then
    echo "power profile: $(powerprofilesctl get); setting performance for the build"
    powerprofilesctl set performance
  fi
  ./scripts/run_sam3_reference.sh export/build_text_prompt_mig.py --checkpoint "$model_dir" --performance-build
  [[ -f "$compiled_dir/ARTIFACT_MANIFEST.json" ]] || { echo "setup_sam3_ref: the build ended without $compiled_dir/ARTIFACT_MANIFEST.json" >&2; exit 1; }
fi
echo "setup_sam3_ref: done"
