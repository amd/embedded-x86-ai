#!/usr/bin/env bash
# Builds .venv-sam3, the Python environment of the fast SAM 3 reference
# (sam3-tracker-rocm: MIGraphX, AMD's graph compiler, behind ONNX Runtime).
# No Docker. The reference's container takes ROCm 10.1 (AMD's compute stack)
# from system packages; here it comes from Python packages, as in .venv.
#
# Why ROCm 10.1.0: at its commit the reference accepts MIGraphX 2.18.0 for ROCm
# 10.1.0 and nothing else (SUPPORTED_STACK in its tracker/ort_plugin_ep.py) and
# refuses to finish a model build with another. .venv is on the same release
# (README.md, "Which ROCm release each part runs on").
#
# Sources, none of them copied into this script:
#   configs/models.toml, section [outlines]         where the checkout is, and its commit
#   <checkout>/docker/rocm101/build.sh              wheel addresses and SHA256 checksums
#   <checkout>/docker/rocm101/runtime-constraints.txt   versions of the other packages
#   <checkout>/requirements.txt                     the reference's package list
#   README.md, "Environment"                        the ROCm and Torch install command
#
#   scripts/setup_sam3_env.sh             builds or completes the environment
#   scripts/setup_sam3_env.sh --present   installs nothing: ends with status 0 when every package of the
#                                         list below is installed in .venv-sam3, otherwise names the first
#                                         one that is not and ends with status 1
set -euo pipefail

cd "$(dirname "$0")/.."
workshop="$PWD"
# shellcheck source=scripts/sam3_reference_settings.sh
source "$workshop/scripts/sam3_reference_settings.sh"

# The packages this script installs that the reference runs on, by the names of their metadata.
packages=(
  rocm torch amd-torch-device-gfx1151 amd-torch-device-gfx115x torchvision triton
  migraphx migraphx-libs onnxruntime onnxruntime-ep-migraphx
  numpy transformers opencv-python onnx
)

# Prints name==version for each of them and stops at the first that is not installed. The packages are
# looked up in the environment's metadata and not imported: an import loads their libraries, and in this
# environment Python's sqlite3 module, which transformers imports through filelock, ends the process with
# a segmentation fault when migraphx was imported before torch (README.md, "Which ROCm release each part
# runs on").
installed_versions() {
  .venv-sam3/bin/python - "${packages[@]}" <<'PY'
import importlib.metadata as metadata
import sys

for name in sys.argv[1:]:
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        sys.exit(f"not installed in .venv-sam3: {name}")
PY
}

if [[ "${1:-}" == "--present" ]]; then
  if [[ ! -x .venv-sam3/bin/python ]]; then
    echo "no .venv-sam3 in $workshop" >&2
    exit 1
  fi
  installed_versions >/dev/null || exit 1
  exit 0
fi

checkout="$(sam3_setting checkout)"
commit="$(sam3_setting commit)"

if [[ ! -d "$checkout/.git" ]]; then
  echo "SAM 3 reference checkout is missing: $checkout" >&2
  exit 1
fi
if [[ "$(git -C "$checkout" rev-parse HEAD)" != "$commit" ]]; then
  echo "SAM 3 reference checkout is not at commit $commit: $checkout" >&2
  exit 1
fi
if [[ -n "$(git -C "$checkout" status --short)" ]]; then
  echo "SAM 3 reference checkout has local changes: $checkout" >&2
  exit 1
fi

if [[ ! -x .venv-sam3/bin/python ]]; then
  uv venv --python 3.12 .venv-sam3
fi
python=.venv-sam3/bin/python

echo "== 1 of 3: ROCm 10.1.0 and Torch as Python packages (README.md, Environment)"
# torchvision's device package is named here as well: its version 0.29.0a0 counts
# as a pre-release, and uv accepts a pre-release only for a package named directly.
uv pip install --system-certs --python "$python" \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "rocm[libraries,device-gfx1151]==10.1.0" \
  "torch[device-gfx1151]==2.14.0+rocm10.1.0" \
  "torchvision[device-gfx1151]==0.29.0a0+rocm10.1.0" \
  "amd-torchvision-device-gfx1151==0.29.0a0+rocm10.1.0"

echo "== 2 of 3: the reference's MIGraphX and ONNX Runtime wheels, checksums checked"
# The reference's own download cache (build.sh, variable CACHE).
cache="${SAM3_BINARY_CACHE:-$HOME/.cache/sam3-runtime-binaries/$(< "$checkout/VERSION")}"
mkdir -p "$cache"
# Defines the address variables and the array WHEELS exactly as build.sh does.
eval "$(sed -n '/^TORCH_BASE=/,/^)$/p' "$checkout/docker/rocm101/build.sh")"
wheels=()
for row in "${WHEELS[@]}"; do
  read -r expected url name <<<"$row"
  case "$name" in
    migraphx*|onnxruntime*) ;;
    *) continue ;;   # Torch and its device packages came with step 1
  esac
  file="$cache/$name"
  if [[ ! -f "$file" ]]; then
    curl --fail --location --output "$file.part" -- "$url"
    mv -- "$file.part" "$file"
  fi
  actual="$(sha256sum -- "$file")"
  actual="${actual%% *}"
  if [[ "$actual" != "$expected" ]]; then
    echo "SHA256 mismatch: $file" >&2
    exit 1
  fi
  echo "checksum ok: $name"
  wheels+=("$file")
done
if [[ "${#wheels[@]}" -ne 4 ]]; then
  echo "expected 4 MIGraphX and ONNX Runtime wheels in build.sh, found ${#wheels[@]}" >&2
  exit 1
fi
uv pip install --python "$python" --no-deps "${wheels[@]}"

echo "== 3 of 3: the reference's other packages, held to its constraints"
# Package names are those of the reference's Dockerfile (docker/rocm101/Dockerfile:63-65);
# every version comes from runtime-constraints.txt, except setuptools, which the
# Dockerfile pins itself.
uv pip install --system-certs --python "$python" --only-binary :all: \
  --constraints "$checkout/docker/rocm101/runtime-constraints.txt" \
  transformers safetensors opencv-python networkx jinja2 filelock fsspec sympy \
  "setuptools==80.9.0" \
  -r "$checkout/requirements.txt"

echo "== installed versions"
installed_versions
echo "setup_sam3_env: done"
