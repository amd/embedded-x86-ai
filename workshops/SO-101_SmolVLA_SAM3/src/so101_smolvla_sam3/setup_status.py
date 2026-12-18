"""Where the workshop's setup stands: what is missing, and whether ``make setup`` is running.

``scripts/setup.sh`` (``make setup``) writes ``.setup/status.json`` while it runs. The notebooks' first code cell
calls :func:`require_ready`, so a person who opens a notebook while the setup runs is told which step it is at, and
a person who opens it before any setup is told the one command to run. ``make check`` prints the same list
(``python -m so101_smolvla_sam3.setup_status``).

What counts as missing is the notebooks' own test: the voice path (:func:`voice.settings.check_ready`), SAM 3 (its
environment and compiled model files), the SAPIEN twin, SmolVLA's checkpoint.
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path

from so101_smolvla_sam3.models import MODELS_FILE, ROOT

STATUS_FILE = ROOT / ".setup" / "status.json"
KERNEL = "SO-101 SmolVLA notebooks"
PARTS = ("voice", "sam3", "sapien", "motion")
WRONG_KERNEL = f'Select the kernel "{KERNEL}"; if it is not listed, run `make setup` in {ROOT}.'


def read_status(path: Path = STATUS_FILE) -> dict | None:
    """The status ``scripts/setup.sh`` wrote, or None when no setup has run or its file is unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _running(status: dict | None) -> bool:
    """Whether the status says a setup runs and the process that wrote it is still alive."""
    if not status or status.get("state") != "running":
        return False
    try:
        os.kill(int(status["pid"]), 0)
    except (KeyError, ValueError, OSError):
        return False
    return True


def missing_pieces(parts: tuple[str, ...] = PARTS) -> list[str]:
    """What is missing among the parts, each as a sentence; empty when everything is there."""
    missing: list[str] = []
    if "voice" in parts:
        from so101_smolvla_sam3.voice.settings import check_ready

        missing += check_ready()
    if "sam3" in parts:
        outlines = tomllib.loads(MODELS_FILE.read_text(encoding="utf-8"))["outlines"]
        compiled = Path(os.path.expanduser(outlines["compiled_dir"])) / "ARTIFACT_MANIFEST.json"
        if not (ROOT / ".venv-sam3" / "bin" / "python").is_file() or not compiled.is_file():
            missing.append("the SAM 3 environment and its compiled model files (make setup-sam3)")
    if "sapien" in parts:
        from so101_smolvla_sam3.sapien_config import SAPIEN_PYTHON, SAPIEN_SOURCE

        if not SAPIEN_PYTHON.is_file() or not (SAPIEN_SOURCE / ".git").is_dir():
            missing.append("the SAPIEN twin (make setup-sapien)")
    if "motion" in parts:
        missing += _motion_missing()
    return missing


def _motion_missing() -> list[str]:
    """The SmolVLA checkpoint and its language model, as the runs resolve them: in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    from so101_smolvla_sam3.models import MOTION_LANGUAGE_MODEL_SKIPPED, motion_checkpoint

    try:
        checkpoint = Path(snapshot_download(repo_id=motion_checkpoint(), local_files_only=True))
        language_model = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["vlm_model_name"]
        weights = Path(snapshot_download(repo_id=language_model, ignore_patterns=MOTION_LANGUAGE_MODEL_SKIPPED,
                                         local_files_only=True))
        # A snapshot folder is there after a download that broke off; the weights are what the runs load.
        complete = all(any(folder.glob("*.safetensors")) for folder in (checkpoint, weights))
    except Exception:  # not cached (LocalEntryNotFoundError), or a config that cannot be read
        complete = False
    if not complete:
        return [f"SmolVLA's checkpoint {motion_checkpoint()} and its language model (make setup-motion)"]
    return []


def not_ready(parts: tuple[str, ...] = PARTS, status: dict | None = None, prefix: str | None = None) -> str | None:
    """The message for a notebook that cannot run yet, or None when it can.

    status and prefix are the status file and ``sys.prefix``; the arguments are for the tests."""
    status = read_status() if status is None else status
    prefix = sys.prefix if prefix is None else prefix
    if os.path.realpath(prefix) != os.path.realpath(ROOT / ".venv"):
        return f"This kernel runs {prefix}, not {ROOT}/.venv. {WRONG_KERNEL}"
    missing = missing_pieces(parts)
    if not missing:
        return None  # nothing the notebook needs is missing, whatever a running setup still does
    if _running(status):
        note = f" ({status['note']})" if status.get("note") else ""
        return (
            f"Setup is running, step {status['step']} of {status['steps']}: {status['name']}{note}. "
            "Its log is .setup/setup.log. Run this cell again when it has finished."
        )
    failed = ""
    if status and status.get("state") == "failed":
        failed = f" The last setup stopped at step {status['step']}, {status['name']}; see .setup/setup.log."
    return "SETUP FAILURE: " + "; ".join(missing) + f". Run `make setup` in {ROOT}.{failed}"


def require_ready(parts: tuple[str, ...] = PARTS) -> None:
    """Raise a RuntimeError with the one thing to do when the notebook cannot run; return when it can."""
    message = not_ready(parts)
    if message:
        raise RuntimeError(message)


def main() -> int:
    """Print what is missing, or "ready"; exit 1 when something is."""
    status = read_status()
    if _running(status):
        print(f"setup is running: step {status['step']} of {status['steps']}, {status['name']}")
    missing = missing_pieces()
    for line in missing:
        print(f"MISSING: {line}")
    if not missing:
        print("ready: the voice path, SAM 3, the SAPIEN twin and SmolVLA are in place")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
