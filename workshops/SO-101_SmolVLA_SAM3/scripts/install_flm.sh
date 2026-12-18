#!/usr/bin/env bash
# Installs FastFlowLM (flm), the runtime of the default Gemma 4 voice backend (the NPU), from the
# Ubuntu 24.04 .deb of https://github.com/ROCm/FastFlowLM/releases. It needs sudo, which is why it
# is a separate step that a person runs: scripts/setup_voice.sh only checks for flm and names it.
#
#   make install-flm                          # the version below
#   make install-flm FLM_VERSION=1.0.16       # another release
#   scripts/install_flm.sh --dry-run          # print what would be done, change nothing
#
# What it does, following https://fastflowlm.com/docs/install_lin/ (Ubuntu 24.04):
#   1. adds AMD's PPA ppa:lemonade-team/stable when apt cannot find libxrt2, which the package
#      depends on, with libxrt-npu2 (the first "make install-flm" on this machine failed on that:
#      "libxrt2 ... is not installable");
#   2. downloads fastflowlm_<version>_ubuntu24.04_amd64.deb into a temporary folder;
#   3. sudo apt-get install ./that.deb (not when that version is installed already);
#   4. sets the memlock limit to unlimited for every user in /etc/security/limits.d, which the
#      page asks for the NPU, when `ulimit -l` is not unlimited. It takes effect at the next login.
#
# It does not download a model. FastFlowLM's base folder is ~/.config/flm (get_models_directory() in
# its src/common/utils.cpp: $FLM_MODEL_PATH when set, else $HOME/.config/flm) and the models are in
# <base>/models/<name>, so ~/.config/flm/models. The Gemma 4 model of configs/models.toml is 9.1 GB
# there. FLM_MODEL_PATH sets the base folder, for a disk with less room.
# scripts/setup_voice.sh runs `flm pull`.
#
# 1.0.13 is the release the workshop's tests last ran against (TESTING_LEDGER.md, 2026-12-14);
# configs/models.toml sets the minimum, 1.0.10.
set -euo pipefail

version="${FLM_VERSION:-1.0.13}"
dry_run=0
case "${1:-}" in
  "") ;;
  --dry-run) dry_run=1 ;;
  *) echo "usage: $0 [--dry-run]   (FLM_VERSION=<release> to choose the release)" >&2; exit 2 ;;
esac

deb="fastflowlm_${version}_ubuntu24.04_amd64.deb"
url="https://github.com/ROCm/FastFlowLM/releases/download/v${version}/${deb}"
limits_file="/etc/security/limits.d/99-fastflowlm-memlock.conf"

die() { echo "install_flm: $*" >&2; exit 1; }
# run <command...>: print it, and run it unless this is a dry run.
run() {
  echo "+ $*"
  if [[ $dry_run -eq 0 ]]; then "$@"; fi
}

echo "FastFlowLM $version, $deb"
if [[ $dry_run -eq 0 ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  [[ "${ID:-}" == ubuntu && "${VERSION_ID:-}" == "24.04" ]] \
    || die "this script installs the Ubuntu 24.04 package; this is ${PRETTY_NAME:-unknown}"
fi

# A dry run always prints the download and the install, whatever is installed.
if [[ $dry_run -eq 0 ]] && command -v flm >/dev/null 2>&1 \
   && [[ "$(flm version -j | /usr/bin/python3 -c 'import json, sys; print(json.load(sys.stdin)["version"])')" == "$version" ]]; then
  echo "present: flm $version"
else
  # The package depends on libxrt2 and libxrt-npu2 (XRT, the NPU's runtime library), which Ubuntu does
  # not carry: they come from AMD's PPA, as the FastFlowLM page says. They install under /usr/lib and
  # touch no file of the XRT in /opt/xilinx (Ryzen AI's), which the dynamic linker does not search.
  policy="$(apt-cache policy libxrt2)"  # read whole: grep -q ending the pipe early fails it under pipefail
  if grep -q 'Candidate: [^(]' <<<"$policy"; then
    echo "present: libxrt2 and libxrt-npu2 are available to apt"
  else
    run sudo add-apt-repository -y ppa:lemonade-team/stable
    run sudo apt-get update
  fi
  tmp="$(mktemp -d)"
  # The folder is this script's own, made by mktemp just above.
  trap 'rm -rf "$tmp"' EXIT
  run curl -fL --retry 3 -o "$tmp/$deb" "$url"
  run sudo apt-get install -y "$tmp/$deb"
fi

if [[ "$(ulimit -l)" == unlimited ]]; then
  echo "present: memlock is unlimited"
else
  echo "memlock is $(ulimit -l) KB, not unlimited; the NPU page of FastFlowLM asks for unlimited"
  if [[ $dry_run -eq 1 ]]; then
    echo "+ write '* soft memlock unlimited' and '* hard memlock unlimited' to $limits_file"
  else
    printf '%s\n' '* soft memlock unlimited' '* hard memlock unlimited' | sudo tee "$limits_file" >/dev/null
  fi
  echo "Log out and in again (or reboot) for the new limit to apply to your sessions."
fi

if [[ $dry_run -eq 0 ]]; then
  flm version -j
  echo "Next: scripts/setup_voice.sh"
fi
