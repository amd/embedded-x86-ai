#!/usr/bin/env bash

# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

# =============================================================================
# bootstrap.sh - one-shot setup for the Strix VLA pipeline
#
# Target system: AMD Ryzen AI APU (arch auto-detected - e.g. Strix Point /
#                Radeon 890M = gfx1150, Strix Halo = gfx1151) · Ubuntu 24.04
#                ROCm 7.2.4 (installed if absent) · Ryzen AI SW (XDNA2
#                NPU) · ROS 2 Jazzy (installed if absent)
#
# What it does:
#   1. apt build deps (skippable: --skip-apt)
#      1b. Installs ROCm ${ROCM_VERSION} from repo.radeon.com if /opt/rocm is absent
#      1c. Auto-detects the GPU arch (GFX_ARCH) via amdgpu-arch / rocminfo
#      1d. Installs ROS 2 Jazzy from packages.ros.org if /opt/ros/jazzy is absent,
#          then ros2_control, the controllers, xacro and the ROS build tools
#   2. Installs uv (if missing) and creates a uv venv at ./.venv
#      (--system-site-packages so the ROS 2 Jazzy python stack stays importable);
#      scripts/ensure_ros2_control.sh then builds topic_based_ros2_control (the
#      ros2_control hardware side) into the colcon workspace ros_ws/
#   3. Installs Python deps into the venv:
#        - PyTorch ROCm wheels for the DETECTED arch (AMD repo)
#        - LeRobot v0.6.0 from source, without its dependency set, plus the
#          Feetech arm packages. MediaPipe and the rest of requirements.txt.
#        - Ryzen AI onnxruntime (VitisAI EP) from $RYZEN_AI_WHEELS - installed
#          LAST (section 4c) so nothing clobbers it; ROCm is never used for
#          onnxruntime (llama.cpp + torch only)
#   4. Builds llama.cpp with HIP/ROCm for the DETECTED arch into third_party/
#   5. Downloads the models:
#        - Gemma 4 E4B-IT GGUF + audio projector, and Silero VAD v6.2.3
#          (scripts/ensure_voice.sh; the launchers run it too, so a machine
#          that only pulls gets them)
#      YOLO ONNX export is manual (Ultralytics is AGPL-3.0). See the README:
#        python scripts/export_yolo26s_pose.py
#        python scripts/export_yolo26s_detect.py
#   6. Verifies the environment and prints next steps
#
# Flags:
#   --skip-apt      don't run apt (no sudo needed)
#   --skip-llama    don't clone/build llama.cpp
#   --skip-models   don't download models
#   --skip-compile  don't compile the YOLO NPU models even if the SDK venv is present
#   --cpu-only      no ROCm torch / no NPU wheels (dev machines; everything
#                   still runs with --device cpu and --dry-run)
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
THIRD_PARTY="${REPO_ROOT}/third_party"
MODELS_DIR="${REPO_ROOT}/models"
LLAMA_DIR="${THIRD_PARTY}/llama.cpp"

# --- pinned versions / sources -----------------------------------------------
# ROCm release installed by section 1b if /opt/rocm is absent (override with
# ROCM_VERSION=...). The GPU arch (GFX_ARCH) is auto-detected in section 1c
# AFTER ROCm is present - do NOT hardcode it: Strix Point / Radeon 890M
# (Ryzen AI 9 HX 370/375) is gfx1150, Strix Halo (Ryzen AI Max) is gfx1151,
# and building llama.cpp for the wrong one loads but segfaults on the first
# kernel dispatch. Override detection with GFX_ARCH=... if ever needed.
ROCM_VERSION="${ROCM_VERSION:-7.2.4}"
UBUNTU_CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-noble}")"
TORCH_SPEC='torch==2.11.0+rocm7.13.0'
TORCHVISION_SPEC='torchvision==0.26.0+rocm7.13.0'
TORCHAUDIO_SPEC='torchaudio==2.11.0+rocm7.13.0'
# Installed Ryzen AI directory (wheels plus venv/). Keep it outside this
# repository. Set before running, e.g.:
#   export RYZEN_AI_WHEELS=$HOME/ryzen_ai-1.7.1
# bootstrap uses $RYZEN_AI_WHEELS/venv when that interpreter exists.
RYZEN_AI_WHEELS="${RYZEN_AI_WHEELS:-}"
if [[ -z "$RYZEN_AI_WHEELS" ]]; then
  for cand in "$HOME"/ryzen_ai* /opt/ryzen_ai*; do
    [[ -d "$cand" ]] && RYZEN_AI_WHEELS="$cand" && break
  done
fi
# Resolve symlinks: GNU find does not follow a symlink used as its start path.
if [[ -n "$RYZEN_AI_WHEELS" && -d "$RYZEN_AI_WHEELS" ]]; then
  RYZEN_AI_WHEELS="$(cd "$RYZEN_AI_WHEELS" && pwd -P)"
fi

SKIP_APT=0; SKIP_LLAMA=0; SKIP_MODELS=0; CPU_ONLY=0; SKIP_COMPILE=0
for arg in "$@"; do
  case "$arg" in
    --skip-apt)    SKIP_APT=1 ;;
    --skip-llama)  SKIP_LLAMA=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --skip-compile) SKIP_COMPILE=1 ;;
    --cpu-only)    CPU_ONLY=1 ;;
    *) echo "Unknown flag: $arg" >&2; exit 2 ;;
  esac
done

# Full SDK venv used only to compile models. It has to live inside the
# same install as RYZEN_AI_WHEELS. bootstrap never searches other
# ryzen_ai-* trees: ~/ryzen_ai-1.7.1 with no venv must not pick up
# ~/ryzen_ai-1.8.0/.venv.
RYZEN_AI_VENV="${RYZEN_AI_VENV:-${RYZEN_AI_COMPILE_VENV:-}}"
if [[ -z "$RYZEN_AI_VENV" && -n "$RYZEN_AI_WHEELS" ]]; then
  for cand in "${RYZEN_AI_WHEELS}/venv" "${RYZEN_AI_WHEELS}/.venv"; do
    [[ -x "${cand}/bin/python" ]] && RYZEN_AI_VENV="$cand" && break
  done
fi
if [[ -n "$RYZEN_AI_VENV" && -d "$RYZEN_AI_VENV" ]]; then
  RYZEN_AI_VENV="$(cd "$RYZEN_AI_VENV" && pwd -P)"
  export RYZEN_AI_VENV
fi

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

# Pin the torch build just installed, and reject the NVIDIA CUDA stack.
# lerobot and ultralytics depend on torch. Without this pin,
# uv installs the default PyPI wheel, which downloads nvidia-cublas,
# nvidia-cudnn-cu13, cuda-toolkit, and the rest. nvidia-ml-py is not in
# this list: ultralytics imports it, and it is a small Python binding,
# not the CUDA libraries.
write_torch_constraints() {
  local dest="$1"
  "${VENV_DIR}/bin/python" - <<'PY' >"$dest"
import importlib.metadata as m
for name in ("torch", "torchvision", "torchaudio"):
    print(f"{name}=={m.version(name)}")
print(
    "\n".join(
        [
            "nvidia-cublas<0",
            "nvidia-cuda-cupti<0",
            "nvidia-cuda-nvrtc<0",
            "nvidia-cuda-runtime<0",
            "nvidia-cudnn-cu12<0",
            "nvidia-cudnn-cu13<0",
            "nvidia-cufft<0",
            "nvidia-cufile<0",
            "nvidia-curand<0",
            "nvidia-cusolver<0",
            "nvidia-cusparse<0",
            "nvidia-cusparselt-cu12<0",
            "nvidia-cusparselt-cu13<0",
            "nvidia-nccl-cu12<0",
            "nvidia-nccl-cu13<0",
            "nvidia-nvjitlink<0",
            "nvidia-nvshmem-cu12<0",
            "nvidia-nvshmem-cu13<0",
            "nvidia-nvtx<0",
            "cuda-bindings<0",
            "cuda-pathfinder<0",
            "cuda-toolkit<0",
        ]
    )
)
PY
}

# Drop CUDA wheels left behind when an earlier resolver installed PyPI torch
# and a later step replaced only the torch package.
strip_nvidia_cuda() {
  local -a cuda_pkgs=()
  mapfile -t cuda_pkgs < <("${VENV_DIR}/bin/python" - <<'PY'
import importlib.metadata as m
keep = {"nvidia-ml-py"}
for dist in m.distributions():
    name = dist.metadata["Name"]
    low = name.lower().replace("_", "-")
    if low in keep:
        continue
    if low.startswith("nvidia-") or low.startswith("cuda-"):
        print(name)
PY
)
  if ((${#cuda_pkgs[@]})); then
    log "Removing NVIDIA CUDA packages that this AMD system does not use: ${cuda_pkgs[*]}"
    uv pip uninstall "${cuda_pkgs[@]}"
  fi
}

# Print the iGPU/dGPU gfx arch (e.g. gfx1150). Tries the LLVM helper, then
# rocminfo, then both again under sudo - a user freshly added to the
# render/video groups can't open the KFD nodes until re-login, but root can.
detect_gfx_arch() {
  local out
  if [[ -x /opt/rocm/llvm/bin/amdgpu-arch ]]; then
    out="$(/opt/rocm/llvm/bin/amdgpu-arch 2>/dev/null | head -n1)" && [[ -n "$out" ]] && { echo "$out"; return 0; }
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    out="$(rocminfo 2>/dev/null | grep -m1 -o 'gfx[0-9a-f]\+')" && [[ -n "$out" ]] && { echo "$out"; return 0; }
  fi
  if [[ -x /opt/rocm/llvm/bin/amdgpu-arch ]]; then
    out="$(sudo /opt/rocm/llvm/bin/amdgpu-arch 2>/dev/null | head -n1)" && [[ -n "$out" ]] && { echo "$out"; return 0; }
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    out="$(sudo rocminfo 2>/dev/null | grep -m1 -o 'gfx[0-9a-f]\+')" && [[ -n "$out" ]] && { echo "$out"; return 0; }
  fi
  return 1
}

[[ "${EUID}" -eq 0 ]] && die "Run bootstrap.sh as your normal user (it sudo's only for apt)."

# -----------------------------------------------------------------------------
# 0. Sanity checks
# -----------------------------------------------------------------------------
log "Environment checks"
if [[ "$CPU_ONLY" -eq 0 ]]; then
  if [[ ! -e /dev/accel/accel0 ]]; then
    warn "NPU device /dev/accel/accel0 not found - XDNA driver / Ryzen AI SW 1.7.1 may not be installed. NPU components will fall back to CPU."
  fi
  if [[ -z "$RYZEN_AI_WHEELS" ]]; then
    warn "RYZEN_AI_WHEELS not set - stock onnxruntime (CPU EP) will be installed. Set it to the external Ryzen AI SDK directory to enable the NPU."
  elif [[ ! -d "$RYZEN_AI_WHEELS" ]]; then
    die "RYZEN_AI_WHEELS does not exist: $RYZEN_AI_WHEELS"
  fi
fi
# (ROS 2 Jazzy presence is handled in section 1d - installed if absent.)

# -----------------------------------------------------------------------------
# 1. apt dependencies
# -----------------------------------------------------------------------------
if [[ "$SKIP_APT" -eq 0 ]]; then
  log "Installing apt dependencies (sudo)"
  sudo apt update
  # libgl1/libglib2.0-0 cover headless OpenCV; the rest are the X11/xcb libs the
  # GUI OpenCV wheel's bundled Qt plugin needs so cv2.imshow() can open a window
  # (yolo_pose_npu.py + the mediapipe demo). Without them you get the Qt "xcb
  # platform plugin could not be loaded" error even with a non-headless build.
  sudo apt install -y \
    git curl gnupg cmake build-essential pkg-config python3-dev \
    ffmpeg libportaudio2 portaudio19-dev v4l-utils \
    libgl1 libglib2.0-0 \
    libsm6 libxext6 libxrender1 libxcb1 libxcb-xinerama0 \
    libxcb-cursor0 libxkbcommon-x11-0
else
  log "Skipping apt step (--skip-apt)"
fi

# -----------------------------------------------------------------------------
# 1b. ROCm (installed from repo.radeon.com if /opt/rocm is absent)
# -----------------------------------------------------------------------------
if [[ "$CPU_ONLY" -eq 0 && ! -d /opt/rocm ]]; then
  if [[ "$SKIP_APT" -eq 1 ]]; then
    warn "/opt/rocm missing but --skip-apt given - cannot install ROCm. GPU steps will be skipped; rerun without --skip-apt or install ROCm ${ROCM_VERSION} manually."
  else
    log "Installing ROCm ${ROCM_VERSION} (sudo; Ubuntu ${UBUNTU_CODENAME})"
    sudo mkdir -p --mode=0755 /etc/apt/keyrings
    curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key \
      | gpg --dearmor | sudo tee /etc/apt/keyrings/rocm.gpg >/dev/null
    # ROCm 7.x serves the kernel/graphics driver packages under
    # graphics/<rocm-ver>/ubuntu. The old amdgpu/<rocm-ver>/ubuntu path 404s on
    # its Release file - that directory is now keyed by the Radeon Software
    # driver version (e.g. amdgpu/30.30/ubuntu), NOT the ROCm version. Both the
    # rocm and graphics repos go in one rocm.list, matching AMD's native-install
    # docs for Ubuntu 24.04.
    sudo tee /etc/apt/sources.list.d/rocm.list >/dev/null <<EOF
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} ${UBUNTU_CODENAME} main
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/graphics/${ROCM_VERSION}/ubuntu ${UBUNTU_CODENAME} main
EOF
    # Drop the stale/incorrect amdgpu.list an older bootstrap may have written;
    # it points at the non-existent amdgpu/${ROCM_VERSION}/ubuntu and otherwise
    # breaks every subsequent `apt update`.
    sudo rm -f /etc/apt/sources.list.d/amdgpu.list
    printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
      | sudo tee /etc/apt/preferences.d/rocm-pin-600 >/dev/null
    sudo apt update
    sudo apt install -y rocm \
      || die "ROCm ${ROCM_VERSION} install failed - check repo.radeon.com availability for ${UBUNTU_CODENAME}."
    # GPU compute device access for the current user (takes effect on next
    # login; detect_gfx_arch falls back to sudo until then).
    sudo usermod -aG render,video "$USER"
    sudo ldconfig
    warn "Added $USER to the render/video groups - log out/in (or reboot) before the first real GPU run."
  fi
fi

# -----------------------------------------------------------------------------
# 1c. GPU architecture (auto-detected; drives the torch index + llama.cpp build)
# -----------------------------------------------------------------------------
GFX_ARCH="${GFX_ARCH:-}"
if [[ "$CPU_ONLY" -eq 0 ]]; then
  if [[ -z "$GFX_ARCH" ]]; then
    GFX_ARCH="$(detect_gfx_arch || true)"
  fi
  if [[ -z "$GFX_ARCH" ]]; then
    die "Could not detect the GPU architecture (amdgpu-arch/rocminfo gave nothing).
     If ROCm was just installed, log out/in so the render/video groups apply,
     or pass it explicitly:  GFX_ARCH=gfx1150 ./bootstrap.sh ..."
  fi
  log "GPU architecture: ${GFX_ARCH}"

  # --- llama.cpp HIP build target -------------------------------------------
  # ROCm 7.x's NATIVE gfx1150/gfx1151 (Strix Point / Strix Halo) HIP kernels
  # segfault on the first kernel dispatch in current llama.cpp (llama-server
  # exits -11 right after "initializing slots"). The known-good workaround is to
  # build llama.cpp for gfx1100 (RDNA3) and present the iGPU to the HSA runtime
  # as gfx1100 via HSA_OVERRIDE_GFX_VERSION=11.0.0. We do this ONLY for the
  # llama.cpp build - torch keeps the *real* arch (${GFX_ARCH}) for its wheel
  # index below. Override the target with LLAMA_GFX_ARCH=... if a future ROCm
  # fixes native gfx115x (then unset the override too).
  LLAMA_GFX_ARCH="${LLAMA_GFX_ARCH:-$GFX_ARCH}"
  case "$GFX_ARCH" in
    gfx1150|gfx1151)
      [[ "$LLAMA_GFX_ARCH" == "$GFX_ARCH" ]] && LLAMA_GFX_ARCH="gfx1100"
      ;;
  esac
  HSA_OVERRIDE_FOR_LLAMA=""
  if [[ "$LLAMA_GFX_ARCH" == "gfx1100" && "$GFX_ARCH" != "gfx1100" ]]; then
    HSA_OVERRIDE_FOR_LLAMA="11.0.0"
  fi
  if [[ "$LLAMA_GFX_ARCH" != "$GFX_ARCH" ]]; then
    log "llama.cpp will be built for ${LLAMA_GFX_ARCH} (device is ${GFX_ARCH}; native ${GFX_ARCH} segfaults under ROCm ${ROCM_VERSION})"
  fi
fi

# Persist the HSA override so llama-server (spawned by vla_pipeline.llm.*) finds
# it in every shell. It is appended to scripts/ryzen_ai_env.sh - the env file the
# pipeline already sources - guarded so re-running bootstrap never duplicates it.
# Scope note: HSA_OVERRIDE_GFX_VERSION only affects the ROCm/HIP GPU runtime
# (llama.cpp, and torch-on-GPU which this pipeline does not use at inference
# time). The XDNA2 NPU (VitisAI EP) and all ONNX paths are unaffected.
if [[ "$CPU_ONLY" -eq 0 && -n "${HSA_OVERRIDE_FOR_LLAMA:-}" ]]; then
  ENV_SH="${REPO_ROOT}/scripts/ryzen_ai_env.sh"
  if [[ -f "$ENV_SH" ]]; then
    if ! grep -q 'HSA_OVERRIDE_GFX_VERSION' "$ENV_SH"; then
      log "Recording HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_FOR_LLAMA} in scripts/ryzen_ai_env.sh"
      {
        echo ""
        echo "# llama.cpp is built for gfx1100 on Strix (gfx1150/gfx1151); present the"
        echo "# iGPU as gfx1100 so its HIP kernels load instead of segfaulting. Affects"
        echo "# only the ROCm/HIP GPU runtime - the XDNA2 NPU (VitisAI) is unaffected."
        echo "export HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_FOR_LLAMA}"
      } >> "$ENV_SH"
    fi
  else
    warn "scripts/ryzen_ai_env.sh not found - add 'export HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_FOR_LLAMA}' to your shell init so llama-server runs on the iGPU."
  fi
fi
ROCM_WHL_INDEX="https://repo.amd.com/rocm/whl/${GFX_ARCH}/"

# -----------------------------------------------------------------------------
# 1d. ROS 2 Jazzy (installed from packages.ros.org if absent)
# -----------------------------------------------------------------------------
if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  if [[ "$SKIP_APT" -eq 1 ]]; then
    die "ROS 2 Jazzy is required and is not at /opt/ros/jazzy, but --skip-apt was given.
       Rerun without --skip-apt to install ros-jazzy-desktop."
  else
    log "Installing ROS 2 Jazzy (sudo; Ubuntu ${UBUNTU_CODENAME})"
    # ROS 2 requires a UTF-8 locale.
    if ! locale 2>/dev/null | grep -qi 'utf-\?8'; then
      sudo apt install -y locales
      sudo locale-gen en_US en_US.UTF-8
      sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
      export LANG=en_US.UTF-8
    fi
    # The universe component hosts ROS dependencies (enabled by default on
    # desktop installs, but not on every server/minimal image).
    sudo apt install -y software-properties-common curl
    sudo add-apt-repository -y universe
    # Install the ros2-apt-source package: it ships BOTH the apt source entry
    # and the signing key, and apt keeps the key current when upstream rotates
    # it (the old "curl ros.key into a keyring" method goes stale).
    ROS_APT_SOURCE_VERSION="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
      | grep -F '"tag_name"' | awk -F'"' '{print $4}')" \
      || die "Could not query the latest ros2-apt-source release from api.github.com."
    [[ -n "$ROS_APT_SOURCE_VERSION" ]] || die "Empty ros2-apt-source version - check api.github.com output."
    curl -fsSL -o /tmp/ros2-apt-source.deb \
      "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${UBUNTU_CODENAME}_all.deb" \
      || die "Could not download ros2-apt-source for '${UBUNTU_CODENAME}' - Jazzy supports Ubuntu 24.04 (noble)."
    sudo apt install -y /tmp/ros2-apt-source.deb
    rm -f /tmp/ros2-apt-source.deb
    sudo apt update
    sudo apt install -y ros-jazzy-desktop \
      || die "ROS 2 Jazzy install failed - check packages.ros.org availability for ${UBUNTU_CODENAME}."
  fi
fi
# ros-jazzy-desktop does not install these. The digital twin imports xacro,
# and the arm client imports control_msgs. Install them even when Jazzy was
# already present, which is a machine bootstrapped at or before cbda9.
# scripts/ensure_ros2_control.sh installs this same set for a launcher that
# did not re-run bootstrap, then writes the venv .pth and builds the plugin.
if [[ "$SKIP_APT" -eq 0 && -f /opt/ros/jazzy/setup.bash ]]; then
  log "Installing ros2_control, the controllers, xacro and the ROS build tools (sudo)"
  sudo apt install -y \
    ros-jazzy-ros2-control ros-jazzy-ros2-controllers \
    ros-jazzy-control-msgs ros-jazzy-controller-manager-msgs \
    ros-jazzy-xacro ros-dev-tools \
    || die "ros2_control install failed - check packages.ros.org availability for ${UBUNTU_CODENAME}."
fi

# -----------------------------------------------------------------------------
# 2. uv + venv (in repo root, layered over system/ROS python)
# -----------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

log "Creating uv venv at ${VENV_DIR}"
# Pin to the SYSTEM Python 3.12 (Ubuntu 24.04 default). ROS 2 Jazzy's
# packages are built for it, and uv's managed 3.11 fails resolution.
# --system-site-packages exposes /usr/lib, not /opt/ros. Jazzy's Python
# packages (rclpy, control_msgs) are added by ros_jazzy.pth below.
SYS_PY="$(command -v /usr/bin/python3.12 || command -v python3.12 || true)"
if [[ -z "$SYS_PY" ]]; then
  die "python3.12 not found - install it first (apt install python3.12 python3.12-dev) or check your Ubuntu 24.04 setup."
fi
# --allow-existing keeps an existing venv's interpreter and IGNORES --python,
# so a stale venv (e.g. one uv created with its managed 3.11) must be removed.
if [[ -x "${VENV_DIR}/bin/python" ]]; then
  VENV_VER="$("${VENV_DIR}/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  if [[ "$VENV_VER" != "3.12" ]]; then
    warn "Existing venv uses Python ${VENV_VER} (need 3.12) - recreating it."
    rm -rf "$VENV_DIR"
  fi
fi
# --seed installs pip into the venv. Without it, `source .venv/bin/activate`
# leaves `pip` as /usr/bin/pip, and `pip install ultralytics` hits Debian's
# externally-managed-environment error.
uv venv --python "$SYS_PY" --system-site-packages --allow-existing --seed "$VENV_DIR"
if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  uv pip install --python "${VENV_DIR}/bin/python" pip
fi
# Keep colcon (if this repo lands in a ROS workspace) out of the venv.
touch "${VENV_DIR}/COLCON_IGNORE" "${VENV_DIR}/AMENT_IGNORE"
# Packages, linker path, venv .pth, and the topic_based_ros2_control plugin.
SKIP_APT="$SKIP_APT" VENV_DIR="$VENV_DIR" "${REPO_ROOT}/scripts/ensure_ros2_control.sh"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# -----------------------------------------------------------------------------
# 3. Python dependencies
# -----------------------------------------------------------------------------
# Install the ROCm (or CPU) torch before any package that depends on it. The
# default PyPI wheel is a CUDA build: resolving it downloads
# nvidia-cublas, nvidia-cudnn-cu13, cuda-toolkit, and the rest of that stack.
# Nothing on this AMD machine runs those libraries. The constraint file then
# keeps lerobot and later installs from replacing the pinned wheel.
log "Installing PyTorch before the rest of the Python dependencies"
if [[ "$CPU_ONLY" -eq 0 ]]; then
  log "Installing PyTorch ROCm wheels for ${GFX_ARCH} (AMD repo)"
  uv pip install --index-url "$ROCM_WHL_INDEX" \
    "$TORCH_SPEC" "$TORCHVISION_SPEC" "$TORCHAUDIO_SPEC" \
    || die "ROCm torch install failed. Do not install the PyPI torch wheel; it downloads the NVIDIA CUDA stack. Check ${ROCM_WHL_INDEX}."
  # NOTE: the Ryzen AI onnxruntime (VitisAI EP) wheels are installed in
  # section 4b, AFTER requirements/torch/lerobot, so no later dependency
  # resolution can clobber them with a stock or ROCm onnxruntime.
else
  log "--cpu-only: installing CPU torch"
  uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu \
    || die "CPU torch install failed."
fi
TORCH_CONSTRAINT="$(mktemp)"
write_torch_constraints "$TORCH_CONSTRAINT"

log "Installing Python dependencies into the venv"
uv pip install -c "$TORCH_CONSTRAINT" -r "${REPO_ROOT}/requirements.txt"

# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/dep_pins.sh"
LEROBOT_REV="$(lerobot_rev)"
log "Installing LeRobot ${LEROBOT_REV} from source, without its dependency set"
mkdir -p "$THIRD_PARTY"
LEROBOT_DIR="${THIRD_PARTY}/lerobot"
if [[ ! -d "${LEROBOT_DIR}/.git" ]]; then
  git clone --branch "$LEROBOT_REV" --depth 1 \
    https://github.com/huggingface/lerobot.git "$LEROBOT_DIR"
fi
# A clone on any other release is moved to this tag. The tag is installed
# with --no-deps: its declared numpy and huggingface-hub ranges contradict
# requirements.txt, and those pins stay as requirements.txt wrote them.
# Fetch only when the tag is not already local, so an offline re-run
# of an already-pinned tree still works.
if ! git -C "$LEROBOT_DIR" rev-parse -q --verify "refs/tags/${LEROBOT_REV}" >/dev/null; then
  git -C "$LEROBOT_DIR" fetch --depth 1 origin tag "$LEROBOT_REV" \
    || die "Could not fetch LeRobot ${LEROBOT_REV}."
fi
git -C "$LEROBOT_DIR" checkout --detach "$LEROBOT_REV" \
  || die "Could not check out LeRobot ${LEROBOT_REV}. Leave ${LEROBOT_DIR} clean and run bootstrap again."
uv pip install -c "$TORCH_CONSTRAINT" -c "${REPO_ROOT}/requirements.txt" \
  --no-deps -e "${LEROBOT_DIR}" \
  || die "Could not install LeRobot ${LEROBOT_REV}."
mapfile -t LEROBOT_RUNTIME < <(lerobot_runtime_specs)
uv pip install -c "$TORCH_CONSTRAINT" -c "${REPO_ROOT}/requirements.txt" \
  "${LEROBOT_RUNTIME[@]}" \
  || die "Could not install the LeRobot arm packages."
rm -f "$TORCH_CONSTRAINT"
strip_nvidia_cuda

# -----------------------------------------------------------------------------
# 4. llama.cpp with HIP/ROCm
# -----------------------------------------------------------------------------
if [[ "$SKIP_LLAMA" -eq 0 ]]; then
  log "Building llama.cpp (llama-server) with HIP for ${LLAMA_GFX_ARCH}"
  if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  else
    # A clone from before Gemma 4 audio is moved forward: the launchers refuse the
    # llama-server it builds. scripts/ensure_voice.sh holds the commit and that check.
    LLAMA_NEEDED="$("${REPO_ROOT}/scripts/ensure_voice.sh" --llama-commit)"
    if ! git -C "$LLAMA_DIR" merge-base --is-ancestor "$LLAMA_NEEDED" HEAD 2>/dev/null; then
      log "Updating llama.cpp: this clone predates Gemma 4 audio (${LLAMA_NEEDED})"
      git -C "$LLAMA_DIR" pull --ff-only \
        || die "Could not update ${LLAMA_DIR}. Move it to ${LLAMA_NEEDED} or newer and run bootstrap again."
    fi
  fi
  pushd "$LLAMA_DIR" >/dev/null
  # Use the SYSTEM cmake: a pip-installed cmake inside the venv shadows it on
  # PATH and breaks if the venv ever moves (absolute shebang paths).
  CMAKE_BIN="$(command -v /usr/bin/cmake || command -v cmake)"
  if [[ "$CPU_ONLY" -eq 0 && -d /opt/rocm ]]; then
    # IMPORTANT: pin everything to the SYSTEM ROCm at /opt/rocm. The AMD torch
    # wheels install a pip ROCm runtime (_rocm_sdk_core) whose hipconfig shim
    # shadows the system one while the venv is active; it has no HIP compiler
    # or hip-lang CMake package, so HIP detection fails if cmake picks it up.
    # AMDGPU_TARGETS / GPU_TARGETS use ${LLAMA_GFX_ARCH} (gfx1100 on Strix) - see
    # the down-targeting note in section 1c.
    ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm \
    HIPCXX=/opt/rocm/llvm/bin/clang++ \
    "$CMAKE_BIN" -S . -B build \
      -DGGML_HIP=ON \
      -DAMDGPU_TARGETS="$LLAMA_GFX_ARCH" \
      -DGPU_TARGETS="$LLAMA_GFX_ARCH" \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
      -DCMAKE_PREFIX_PATH=/opt/rocm \
      -DCMAKE_BUILD_TYPE=Release
  else
    warn "Building llama.cpp CPU-only (no /opt/rocm or --cpu-only)."
    "$CMAKE_BIN" -S . -B build -DCMAKE_BUILD_TYPE=Release
  fi
  "$CMAKE_BIN" --build build --config Release -j"$(nproc)" --target llama-server llama-cli
  popd >/dev/null
else
  log "Skipping llama.cpp build (--skip-llama)"
fi

# -----------------------------------------------------------------------------
# 4b. numpy and huggingface-hub must still match requirements.txt
# -----------------------------------------------------------------------------
# The LeRobot install above does not solve LeRobot's dependency set, so it
# must not have moved either pin. ONNX Runtime needs the numpy 1.x ABI.
# transformers needs huggingface-hub <1.0.
NPVER="$(python -c 'import numpy,sys; print(numpy.__version__)' 2>/dev/null || echo none)"
case "$NPVER" in
  1.*)
    log "numpy ${NPVER} OK (1.x ABI)"
    ;;
  *)
    die "numpy is ${NPVER}. requirements.txt pins numpy<2. LeRobot must not change it."
    ;;
esac

HUBVER="$(python -c 'import huggingface_hub as h; print(h.__version__)' 2>/dev/null || echo none)"
if [[ "$(hub_pin_action "$HUBVER")" == "ok" ]]; then
  log "huggingface-hub ${HUBVER} OK ($(hub_spec))"
else
  die "huggingface-hub is ${HUBVER}. requirements.txt pins $(hub_spec)."
fi

# onnx 1.18+ writes model IR version 13, which the VitisAI ORT runtime (max IR
# 11) cannot load. Cap it so exported/probe models stay loadable on the NPU.
ONNXVER="$(python -c 'import onnx; print(onnx.__version__)' 2>/dev/null || echo none)"
case "$ONNXVER" in
  none) : ;;
  *)
    if python -c 'import onnx,sys; from packaging.version import Version; sys.exit(0 if Version(onnx.__version__) >= Version("1.18") else 1)' 2>/dev/null; then
      log "Re-pinning onnx < 1.18 (found ${ONNXVER}; VitisAI ORT needs IR <= 11)"
      uv pip install 'onnx>=1.16,<1.18' \
        || warn "Could not cap onnx below 1.18 - NPU model loads may fail with IR-version errors."
    else
      log "onnx ${ONNXVER} OK (IR <= 11)"
    fi
    ;;
esac

# -----------------------------------------------------------------------------
# 4c. Enforce the onnxruntime flavor (LAST dependency action)
# -----------------------------------------------------------------------------
# Policy: ROCm is used ONLY by llama.cpp (and the torch wheels). onnxruntime
# must be either the Ryzen AI VitisAI build (NPU) or stock CPU - never
# onnxruntime-rocm, which transitive deps (requirements / lerobot / AMD index
# resolution) can drag in. All onnxruntime variants unpack into the same
# site-packages/onnxruntime directory, so a leftover ROCm/stock build shadows
# or corrupts the VitisAI one. This runs after every other pip action so
# nothing can clobber the result.
EXPECT_NPU=0
if [[ "$CPU_ONLY" -eq 0 && -n "$RYZEN_AI_WHEELS" && -d "$RYZEN_AI_WHEELS" ]]; then
  EXPECT_NPU=1
  log "Installing Ryzen AI onnxruntime (VitisAI EP) from ${RYZEN_AI_WHEELS}"
  ORT_WHL="$(find -L "$RYZEN_AI_WHEELS" -type f -iname '*onnxruntime*vitisai*.whl' | sort | head -1)"
  VOE_WHL="$(find -L "$RYZEN_AI_WHEELS" -type f -iname 'voe-*.whl' | sort | head -1)"
  FLEXMLRT_WHL="$(find -L "$RYZEN_AI_WHEELS" -type f -iname 'flexmlrt-*.whl' | sort | head -1)"
  [[ -n "$ORT_WHL" ]] || die "No onnxruntime-vitisai wheel found under $RYZEN_AI_WHEELS"
  [[ -n "$VOE_WHL" ]] || die "No voe wheel found under $RYZEN_AI_WHEELS"
  [[ -n "$FLEXMLRT_WHL" ]] || die "No flexmlrt wheel found under $RYZEN_AI_WHEELS"
  printf '  %s\n' "$ORT_WHL" "$VOE_WHL" "$FLEXMLRT_WHL"
  uv pip uninstall onnxruntime onnxruntime-rocm onnxruntime-gpu \
                   onnxruntime-vitisai voe flexmlrt || true
  uv pip install 'numpy<2' "$ORT_WHL" "$VOE_WHL" "$FLEXMLRT_WHL" \
    || die "Could not install Ryzen AI runtime wheels from ${RYZEN_AI_WHEELS}"
else
  log "Installing stock CPU onnxruntime (no Ryzen AI wheels requested)"
  uv pip uninstall onnxruntime onnxruntime-rocm onnxruntime-gpu \
                   onnxruntime-vitisai voe flexmlrt || true
  uv pip install onnxruntime || die "Could not install stock CPU onnxruntime."
fi

# -----------------------------------------------------------------------------
# 4c2. SO-101 digital twin (run_pipeline.sh --digital-twin, app.py --digital-twin)
# -----------------------------------------------------------------------------
# Editable and --no-deps so the twin can't re-resolve numpy; its deps are
# installed alongside numpy<2. The STL meshes are fetched (pinned + checksummed)
# rather than committed.
log "Installing the SO-101 digital twin (so101_sim, MuJoCo)"
uv pip install 'mujoco>=3.1.3' 'PyOpenGL>=3.1' 'numpy<2' \
  && uv pip install --no-deps -e "${REPO_ROOT}/so101_sim" \
  && python -m so101_sim.assets \
  || warn "Digital twin install incomplete - --digital-twin will not work. Retry: python -m so101_sim.assets"

# Editable and --no-deps: the notebook kernel and run_pipeline.sh both import
# vla_pipeline. A pull does not copy this venv, so the install has to happen here.
log "Installing vla_pipeline into the venv (editable, this clone)"
uv pip install --no-deps -e "${REPO_ROOT}" \
  || die "Could not install vla_pipeline from ${REPO_ROOT}"

# -----------------------------------------------------------------------------
# 4d. Enforce GUI-enabled OpenCV (LAST pip action, like onnxruntime)
# -----------------------------------------------------------------------------
# yolo_pose_npu.py and the mediapipe demo open windows via cv2.imshow(), which
# the *-headless* OpenCV wheels omit - at runtime they raise "The function is
# not implemented. Rebuild the library with ... GTK+/Qt support". mediapipe
# and ultralytics can each pull opencv-python-headless transitively, and
# every OpenCV variant unpacks into the SAME site-packages/cv2 directory (last
# install wins), so a headless wheel installed later silently disables HighGUI.
# Strip all variants and reinstall the GUI build LAST. opencv-contrib-python is
# GUI-enabled, is the variant mediapipe declares as its dependency, and is a
# superset of opencv-python (so ultralytics is satisfied at runtime too). numpy<2
# is pinned in the same resolution so this step can't drag the 2.x ABI back in.
log "Pinning GUI-enabled OpenCV (cv2.imshow) - removing any headless build"
uv pip uninstall opencv-python opencv-python-headless \
                 opencv-contrib-python opencv-contrib-python-headless || true
uv pip install 'opencv-contrib-python>=4.10' 'numpy<2' \
  || warn "GUI OpenCV install failed - cv2.imshow windows (yolo/mediapipe demos) may not open."

# -----------------------------------------------------------------------------
# 5. Models
# -----------------------------------------------------------------------------
if [[ "$SKIP_MODELS" -eq 0 ]]; then
  mkdir -p "$MODELS_DIR" "${REPO_ROOT}/cache" "${REPO_ROOT}/logs"

  log "YOLO ONNX export is a manual setup step — see README"

  log "Gemma 4 E4B-IT, its audio projector and Silero VAD (skipped when present)"
  VENV_DIR="$VENV_DIR" "${REPO_ROOT}/scripts/ensure_voice.sh" --models-only \
    || die "The Gemma 4 voice models are not in place (see the ensure_voice line above)."
else
  log "Skipping model download/export (--skip-models)"
fi

# -----------------------------------------------------------------------------
# 5b. Compile the YOLO NPU models using the full Ryzen AI SDK venv
# -----------------------------------------------------------------------------
# The deployment .venv can RUN precompiled NPU models but cannot COMPILE them.
# Compilation uses an externally installed full SDK venv. bootstrap never
# copies the multi-GB SDK into this repository.
if [[ "$SKIP_COMPILE" -eq 0 && "$CPU_ONLY" -eq 0 ]]; then
  if [[ -n "$RYZEN_AI_VENV" && -x "${RYZEN_AI_VENV}/bin/python" ]]; then
    log "Compiling YOLO NPU models with external SDK venv ${RYZEN_AI_VENV}"
    RYZEN_AI_VENV="$RYZEN_AI_VENV" "${REPO_ROOT}/scripts/compile_npu_models.sh" --only yolo \
      || die "NPU compile failed. Retry with RYZEN_AI_VENV=$RYZEN_AI_VENV scripts/compile_npu_models.sh --only yolo"
    log "NPU compile complete - artifacts in ${REPO_ROOT}/cache"
  else
    die "No SDK venv in ${RYZEN_AI_WHEELS:-the Ryzen AI install}.
       Create it there, for example:
       cd ${RYZEN_AI_WHEELS:-~/ryzen_ai-1.7.1} && ./install_ryzen_ai.sh -a yes -p \$PWD/venv
       bootstrap does not use a venv from a different ryzen_ai-* directory."
  fi
else
  [[ "$SKIP_COMPILE" -eq 1 ]] && log "Skipping NPU model compilation (--skip-compile)"
fi

# -----------------------------------------------------------------------------
# 6. Verify
# -----------------------------------------------------------------------------
log "Verifying environment"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/ryzen_ai_env.sh"
export EXPECT_NPU
python - <<'PY'
import importlib, sys

ok = True
for mod in ("numpy", "cv2", "mediapipe", "onnxruntime", "transformers", "yaml", "psutil", "requests", "sounddevice", "xacro", "control_msgs"):
    try:
        importlib.import_module(mod)
        print(f"  [ok] {mod}")
    except Exception as e:
        ok = False
        print(f"  [MISSING] {mod}: {e}")

try:
    import cv2
    info = cv2.getBuildInformation()
    gui_line = next((l for l in info.splitlines() if l.strip().startswith("GUI")), "")
    if "NONE" in gui_line.upper() or not gui_line:
        ok = False
        print(f"  [MISSING] OpenCV HighGUI - headless build detected ({gui_line.strip() or 'no GUI line'}); cv2.imshow will fail.")
    else:
        print(f"  [ok] OpenCV HighGUI ({gui_line.split(':',1)[-1].strip()}) - cv2.imshow available")
except Exception as e:
    print(f"  [warn] could not probe OpenCV GUI support: {e}")

try:
    import torch
    print(f"  [ok] torch {torch.__version__} | GPU available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"  [MISSING] torch: {e}")

import onnxruntime as ort
eps = ort.get_available_providers()
print(f"  onnxruntime EPs: {eps}")
if "VitisAIExecutionProvider" not in eps and int(__import__("os").environ.get("EXPECT_NPU", "0")):
    ok = False
    print("  [MISSING] VitisAI EP absent although Ryzen AI wheels were requested.")

try:
    import lerobot
    print(f"  [ok] lerobot {getattr(lerobot, '__version__', '?')}")
except Exception as e:
    print(f"  [MISSING] lerobot: {e}")

sys.exit(0 if ok else 1)
PY

# --skip-compile is the first install pass: the venv and model downloads.
# The NPU firmware check belongs to the later compile pass, after the YOLO
# ONNX files exist. scripts/ryzen_ai_env.sh is sourced again there.
if [[ "$EXPECT_NPU" -eq 1 && "$SKIP_COMPILE" -eq 0 ]]; then
  EXPECT_NPU=1 python "${REPO_ROOT}/scripts/verify_npu_stack.py" --preflight \
    || die "Ryzen AI NPU preflight failed; bootstrap is incomplete."
elif [[ "$SKIP_COMPILE" -eq 1 ]]; then
  log "Skipping NPU preflight (--skip-compile). It runs on the compile pass."
fi

cat <<EOF

=============================================================================
 Bootstrap complete.
=============================================================================
 Activate the environment (every new shell):

     source /opt/ros/jazzy/setup.bash      # ROS 2 (required)
     source .venv/bin/activate
     source scripts/ryzen_ai_env.sh        # NPU runtime environment

 Component tests (each piece is independently verifiable):

     python -m vla_pipeline.utils.resource_monitor
     ./workshop/launch_monitor.sh                 # always-on-top CPU%/GPU%/NPU inf/s HUD (open/close anytime)
     python -m vla_pipeline.llm.llama_intent --selftest
     python -m vla_pipeline.vision.yolo_pose_npu

     # terminal 1: publisher
     python -m vla_pipeline.vision.camera_node --role arm
     # terminal 2: now the subscriber gets frames
     python -m vla_pipeline.vision.yolo_detect_npu --find cup --role arm

     python -m vla_pipeline.vision.mediapipe_hands
     python -m vla_pipeline.robot.arm_interface --dry-run
     python \$(which ros2) launch launch/strix_vla.launch.py dry_run:=true   # + robot_node --client-test
     python -m vla_pipeline.robot.test_ros2_arm_motion
     python -m vla_pipeline.behaviors.gesture_mimic --dry-run
     python -m vla_pipeline.behaviors.fetch_block --dry-run
     python -m vla_pipeline.behaviors.dance --dry-run
     python -m vla_pipeline.behaviors.grip --dry-run

 Before first hardware run:
   * Edit config/pipeline.yaml: motor_port (lerobot-find-port), robot_id,
     camera.index, and teach behaviors.fetch_block.block_pose.
   * Serial permissions: sudo chmod 666 /dev/ttyACM0   (resets on replug)

 Run the whole pipeline (single entry point):

     ./run_pipeline.sh
=============================================================================
EOF
