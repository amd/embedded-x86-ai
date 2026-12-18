#!/usr/bin/env bash
# =============================================================================
# run_notebooks.sh - open the notebooks of this directory.
#
# Every notebook here runs in one Jupyter kernel:
#     name     so101-smolvla-sam3-notebooks
#     shown as "SO-101 SmolVLA notebooks"
# The kernel is the workshop's own Python (../.venv) with the workshop's
# package on its path (PYTHONPATH=../src), the way the workshop's scripts run
# it. It needs ipykernel and JupyterLab in that environment: `make setup`
# installs them. The notebooks name this kernel, so it is preselected.
#
# Every mode but --kernel-only first runs `make setup` in the workshop: the
# setup is a chain of make targets that does nothing for what is already in
# place (README.md, Quick start). --kernel-only is what the editor runs when
# the folder is opened (`make open-check`) and what `make setup-kernel` runs:
# it registers the kernel and sets nothing else up.
#
# Usage:
#   ./run_notebooks.sh                make setup, register the kernel, start
#                                     JupyterLab in this directory and open
#                                     the browser
#   ./run_notebooks.sh --no-browser   the same without a browser; JupyterLab
#                                     prints its address with the access token
#   ./run_notebooks.sh --kernel-only  register the kernel and stop
#   ./run_notebooks.sh --port N       serve on port N (default: JUPYTER_PORT or 8888)
#
# VS Code / Cursor, either way:
#   a) `make setup` once (opening the workshop folder runs `make open-check`,
#      which registers the kernel and says what is missing: .vscode/tasks.json),
#      open the notebook, then "Select Kernel" -> "Jupyter Kernel..." ->
#      "SO-101 SmolVLA notebooks".
#   b) ./run_notebooks.sh --no-browser, then "Select Kernel" ->
#      "Existing Jupyter Server..." and paste the printed address. The same
#      kernel is offered there.
# =============================================================================
set -euo pipefail

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSHOP="$(cd "$HERE/.." && pwd)"
KERNEL_NAME="so101-smolvla-sam3-notebooks"
KERNEL_DISPLAY="SO-101 SmolVLA notebooks"
PORT="${JUPYTER_PORT:-8888}"
KERNEL_ONLY=0
LAB_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --kernel-only) KERNEL_ONLY=1 ;;
    --no-browser)  LAB_ARGS+=(--no-browser) ;;
    --port)        [[ $# -ge 2 ]] || die "--port needs a number"; PORT="$2"; shift ;;
    -h|--help)     sed -n '/^# run_notebooks.sh/,/^# =====/p' "$0"; exit 0 ;;
    *)             die "unknown option: $1 (see --help)" ;;
  esac
  shift
done

# --- The setup: the make targets, in every mode but --kernel-only ------------
if [[ "$KERNEL_ONLY" -eq 0 ]]; then
  "${MAKE:-make}" -C "$WORKSHOP" setup || die "make setup failed - see $WORKSHOP/.setup/setup.log"
fi

# --- Readiness: the workshop's Python with the kernel in it -------------------
VENV="$WORKSHOP/.venv"
[[ -x "$VENV/bin/python" ]] || die "no Python at $VENV/bin/python - run make setup in $WORKSHOP"
"$VENV/bin/python" -c 'import ipykernel, jupyter_client' \
  || die "ipykernel / jupyter_client are not installed in $VENV - run make setup in $WORKSHOP"

# --- The kernel: the workshop's Python, its package on the path --------------
# The start command is the interpreter itself, so interrupting a cell reaches
# the process Jupyter started; it does not change directory, so a notebook
# starts where it lies.
SPEC_DIR="$(mktemp -d)"
trap 'rm -rf "$SPEC_DIR"' EXIT
"$VENV/bin/python" - "$SPEC_DIR/kernel.json" "$KERNEL_NAME" "$KERNEL_DISPLAY" "$VENV/bin/python" "$WORKSHOP/src" <<'PYEOF'
import json
import sys

path, name, display, python, source = sys.argv[1:]
spec = {
    "argv": [python, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": display,
    "language": "python",
    "env": {
        "PYTHONPATH": source,
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
    },
    "metadata": {"debugger": True},
}
with open(path, "w", encoding="utf-8") as fh:
    json.dump(spec, fh, indent=1)
    fh.write("\n")
PYEOF
"$VENV/bin/jupyter" kernelspec install --user --replace --name "$KERNEL_NAME" "$SPEC_DIR"
rm -rf "$SPEC_DIR"
trap - EXIT

if [[ "$KERNEL_ONLY" -eq 1 ]]; then
  echo "Kernel registered. In VS Code / Cursor: \"Select Kernel\" -> \"Jupyter Kernel...\" -> \"$KERNEL_DISPLAY\"."
  exit 0
fi

# --- JupyterLab, serving this directory --------------------------------------
"$VENV/bin/python" -c 'import jupyterlab' || die "jupyterlab is not installed in $VENV - run make setup in $WORKSHOP"
# JupyterLab saves its layout (open tabs, the file browser's folder) per user,
# by default in one directory that every JupyterLab server of the user shares.
# This launcher keeps its own. With the shared one the browser reopens the tabs
# of another project's notebooks, which do not exist here (the server then logs
# "404 ... No such file or directory"), and this directory's tabs replace theirs.
WORKSPACES="$("$VENV/bin/jupyter" --config-dir)/lab/workspaces-$KERNEL_NAME"
echo "Starting JupyterLab in $HERE (kernel: $KERNEL_DISPLAY)"
# JupyterLab prints its address before it listens. The workshop's own server
# extension (so101_smolvla_sam3.notebook_server) logs one line once it does:
# "The notebooks' server listens on port N". A program that connects waits
# for that line. The extension also relays the live demo's page, which a
# notebook's kernel serves on 127.0.0.1 of this machine: a browser on another
# computer, which reaches JupyterLab through this one port, gets the demo's
# picture and controls through it. The extension is found on the workshop's
# package path.
export PYTHONPATH="$WORKSHOP/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
exec "$VENV/bin/jupyter" lab --ServerApp.root_dir="$HERE" --port "$PORT" \
  --MultiKernelManager.default_kernel_name="$KERNEL_NAME" \
  --LabApp.workspaces_dir="$WORKSPACES" \
  --ServerApp.jpserver_extensions="{'so101_smolvla_sam3.notebook_server': True}" "${LAB_ARGS[@]}"
