#!/usr/bin/env bash
# Sets up .venv, the workshop's main Python environment (make setup-env): the ROCm 10.1.0 Python
# packages and Torch for this machine's graphics (gfx1151), LeRobot held to constraints.txt, Qt, the
# workshop's own packages with pytest, the voice packages, and the notebooks' kernel and JupyterLab.
# README.md, "Environment", says why each is there. Runs again without redoing what is done.
set -euo pipefail

cd "$(dirname "$0")/.."
workshop="$PWD"
python="$workshop/.venv/bin/python"

# The ROCm pins are the ones of constraints.txt, which is in git.
pin() { sed -n "s/^$1==//p" constraints.txt; }

if [[ ! -x "$python" ]]; then
  echo "== .venv"
  uv venv --python 3.12 .venv
fi

have_torch() { [[ "$("$python" -c 'import importlib.metadata as m; print(m.version("torch"))' 2>/dev/null || true)" == "$(pin torch)" ]]; }
if have_torch; then
  echo "present: torch $(pin torch)"
else
  echo "== ROCm 10.1.0 and Torch, from AMD's package index"
  # --prerelease=allow: the torchvision pin is a pre-release (0.29.0a0), and so is its device package.
  uv pip install --system-certs --python "$python" --prerelease=allow \
    --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "rocm[libraries,device-gfx1151]==10.1.0" \
    "torch[device-gfx1151]==$(pin torch)" \
    "torchvision[device-gfx1151]==$(pin torchvision)" \
    "torchaudio==$(pin torchaudio)"
fi

# Every install below is held to the pins: without them uv takes the PyPI Torch with NVIDIA's CUDA stack.
export UV_OVERRIDE="$workshop/constraints.txt"
export PIP_CONSTRAINT="$workshop/constraints.txt"

if "$python" -c 'import importlib.metadata as m; m.version("lerobot")' 2>/dev/null; then
  echo "present: lerobot"
else
  echo "== LeRobot"
  uv pip install --system-certs --python "$python" "lerobot[smolvla,training]"
fi

echo "== Qt, the workshop's packages, pytest, the notebooks' kernel and JupyterLab"
uv pip install --system-certs --python "$python" "PySide6-Essentials==6.12.0"
uv pip install --system-certs --python "$python" -r pyproject.toml --extra test --extra notebooks

echo "== the graphics processor is seen by Torch"
"$python" -m rocm_sdk test
"$python" -c "import torch, torchvision; assert torch.version.hip; assert '+rocm' in torchvision.__version__; assert torch.cuda.is_available(); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))"
echo "setup_env: done"
