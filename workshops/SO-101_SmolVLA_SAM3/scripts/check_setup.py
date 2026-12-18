#!/usr/bin/env python3
"""What is set up and what is missing (make check). Read-only, takes seconds, needs only the system Python.

    scripts/check_setup.py                 everything: prints one line per piece, exits 1 when something is missing
    scripts/check_setup.py --prerequisites only what ``make setup`` needs before it starts (and cannot do itself):
                                           FastFlowLM for the NPU backend, uv, the network, free disk

The pieces of the notebooks (the voice path, SAM 3, the SAPIEN twin, SmolVLA) are decided by the workshop's package,
``so101_smolvla_sam3.setup_status``, the same code the notebooks' first cell runs; this script starts it in .venv.
"""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]
VENV_PYTHON = WORKSHOP / ".venv" / "bin" / "python"
KERNEL = "so101-smolvla-sam3-notebooks"
# What a full setup writes, in GB: the three Python environments, the FastFlowLM model, SAM 3's weights and build.
# Measured 2026-12-15 on this machine's first setup.
NEEDED_GB = 45
HOSTS = ("https://stable.repo.amd.com/rocm/whl-next/", "https://huggingface.co/")


def models() -> dict:
    return tomllib.loads((WORKSHOP / "configs" / "models.toml").read_text(encoding="utf-8"))


def version_tuple(text: str) -> tuple:
    return tuple(int(part) for part in text.split(".") if part.isdigit())


def flm_problem(settings: dict) -> str | None:
    """Why FastFlowLM cannot serve the NPU backend, or None. The NPU backend is the default one."""
    if settings["command"]["backend"] != "npu":
        return None
    npu = settings["command"]["npu"]
    binary = shutil.which(npu["binary"])
    if not binary:
        return f"FastFlowLM ({npu['binary']}) is not installed: run `make install-flm` (it asks for your sudo password)"
    shown = json.loads(subprocess.run([binary, "version", "-j"], capture_output=True, text=True, timeout=60).stdout)
    if version_tuple(shown["version"]) < version_tuple(npu["min_version"]):
        return f"FastFlowLM {shown['version']} is installed, {npu['min_version']} or later is needed: run `make install-flm`"
    if not Path("/dev/accel/accel0").exists():
        return "the NPU device /dev/accel/accel0 is missing: the amdxdna driver and XRT (workshops/ryzen-ai-always-on/README.md)"
    return None


def prerequisites() -> list[str]:
    problems = []
    if not shutil.which("uv"):
        problems.append("uv is not installed: https://docs.astral.sh/uv/")
    problem = flm_problem(models())
    if problem:
        problems.append(problem)
    for url in HOSTS:
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=20).close()
        except urllib.error.HTTPError:
            pass  # it answers
        except OSError as exc:
            problems.append(f"no network to {url}: {exc}")
    free_gb = shutil.disk_usage(WORKSHOP).free / 1e9
    if not (WORKSHOP / ".venv").exists() and free_gb < NEEDED_GB:
        problems.append(f"{free_gb:.0f} GB are free where the workshop is; a full setup writes about {NEEDED_GB} GB")
    return problems


def kernel_problem() -> str | None:
    data = Path(os.environ.get("JUPYTER_DATA_DIR", Path.home() / ".local" / "share" / "jupyter"))
    spec = data / "kernels" / KERNEL / "kernel.json"
    try:
        argv0 = json.loads(spec.read_text(encoding="utf-8"))["argv"][0]
    except (OSError, ValueError, KeyError, IndexError):
        return "the notebooks' kernel is not registered (make setup-kernel)"
    if Path(argv0) != VENV_PYTHON:
        return f"the notebooks' kernel starts {argv0}, not {VENV_PYTHON} (make setup-kernel)"
    return None


def main(argv: list[str]) -> int:
    if argv == ["--prerequisites"]:
        problems = prerequisites()
        for problem in problems:
            print(f"MISSING: {problem}")
        return 1 if problems else 0
    if argv:
        print(__doc__)
        return 2

    missing = prerequisites()
    for problem in missing:
        print(f"MISSING: {problem}")
    limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if models()["command"]["backend"] == "npu" and limit != resource.RLIM_INFINITY:
        print(f"WARNING: the locked-memory limit is {limit // 2**20} MiB, not unlimited, which FastFlowLM's NPU page asks "
              "for: log out and in after `make install-flm`")
    if not VENV_PYTHON.is_file():
        missing.append("the Python environment .venv (make setup-env)")
        print("MISSING: the Python environment .venv (make setup-env)")
    else:
        env = dict(os.environ, PYTHONPATH=str(WORKSHOP / "src"))
        ran = subprocess.run([str(VENV_PYTHON), "-m", "so101_smolvla_sam3.setup_status"], env=env, cwd=WORKSHOP,
                             capture_output=True, text=True)
        print((ran.stdout + ran.stderr).rstrip())
        if ran.returncode:
            missing.append("see above")
        problem = kernel_problem()
        if problem:
            missing.append(problem)
            print(f"MISSING: {problem}")
    if missing:
        print("Setup needed: run `make setup` in", WORKSHOP)
        return 1
    print("Setup is complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
