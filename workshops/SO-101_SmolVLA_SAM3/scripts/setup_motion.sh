#!/usr/bin/env bash
# Sets up the arm's motion model: the SmolVLA checkpoint of configs/models.toml ([motion] checkpoint, 0.9 GB)
# and the language model its config names (vlm_model_name, 2 GB), both in the Hugging Face cache. The runs
# resolve the checkpoint offline (sapien_rollout._load_policy), so the first download is this script's job.
#
# Of the language model only what PyTorch loads is taken: its repository also carries onnx/ (5.9 GB of ONNX
# exports), which nothing here reads. Before a download the script compares its size with the free space where
# the cache lies and refuses when it does not fit. Runs again without downloading what is in the cache.
set -euo pipefail

cd "$(dirname "$0")/.."

[[ -x .venv/bin/python ]] || {
  echo "no Python at .venv/bin/python; run make setup-env first" >&2
  exit 1
}
PYTHONPATH=src exec .venv/bin/python - <<'PY'
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import constants, snapshot_download

from so101_smolvla_sam3.models import MOTION_LANGUAGE_MODEL_SKIPPED, motion_checkpoint

SPARE = 1 << 30  # left free after a download


def fetch(repo: str, skipped: list[str] | None = None) -> Path:
    """The repository's snapshot in the cache, downloaded when the missing files fit the disk."""
    files = snapshot_download(repo_id=repo, ignore_patterns=skipped, dry_run=True)
    needed = sum(file.file_size for file in files if file.will_download)
    cache = Path(constants.HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free
    if needed and needed + SPARE > free:
        sys.exit(f"setup_motion: {repo} needs {needed / 1e9:.1f} GB more in {cache}, which has {free / 1e9:.1f} GB "
                 f"free (1 GB is left spare). Free space there, or move the cache with HF_HOME, and run again.")
    print(f"{repo}: {needed / 1e9:.1f} GB to download" if needed else f"present: {repo}")
    return Path(snapshot_download(repo_id=repo, ignore_patterns=skipped))


checkpoint = fetch(motion_checkpoint())
language_model = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["vlm_model_name"]
fetch(language_model, MOTION_LANGUAGE_MODEL_SKIPPED)
PY
