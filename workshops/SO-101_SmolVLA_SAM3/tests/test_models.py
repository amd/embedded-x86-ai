"""configs/models.toml and its one Python reader, so101_smolvla_sam3.models: which model does what, and where."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from so101_smolvla_sam3 import models, track
from so101_smolvla_sam3.models import COMMAND_BACKENDS, MODELS_FILE, SetupFailure, load_models, motion_checkpoint
from so101_smolvla_sam3.voice import settings as voice_settings

WORKSHOP = Path(__file__).resolve().parents[1]


def test_the_file_names_the_three_models_and_where_each_runs():
    loaded = load_models()
    assert set(loaded) == {"command", "outlines", "motion"}
    command = loaded["command"]
    assert command["backend"] in COMMAND_BACKENDS
    # Each backend's section names the same things the same way; the NPU's context may be left out.
    for name in COMMAND_BACKENDS:
        assert {"model", "context", "ready_timeout_s"} <= set(command[name])
    assert command["npu"]["model"].count(":") == 1  # a FastFlowLM tag
    assert command["igpu"]["repo"].count("/") == 1  # a Hugging Face repository
    assert loaded["outlines"]["device"] == loaded["motion"]["device"] == "igpu"
    assert set(loaded["outlines"]) == {"device", "checkout", "commit", "model_dir", "compiled_dir"}
    assert loaded["motion"]["checkpoint"].count("/") == 1  # a Hugging Face repository


def test_the_checkpoint_the_runs_load_is_the_one_of_the_file():
    assert track.CHECKPOINT == motion_checkpoint() == load_models()["motion"]["checkpoint"]


def test_the_voice_settings_and_the_setup_scripts_read_this_file():
    loaded = load_models()
    assert voice_settings.SetupFailure is SetupFailure and voice_settings.BACKENDS is COMMAND_BACKENDS
    settings = voice_settings.load_settings()
    assert settings.backend == loaded["command"]["backend"]
    assert settings.npu == loaded["command"]["npu"] and settings.igpu == loaded["command"]["igpu"]
    # The shell readers: the backend the voice setup would use, and SAM 3's commit.
    said = subprocess.run(
        ["bash", "scripts/setup_voice.sh", "--check"], cwd=WORKSHOP, capture_output=True, text=True, timeout=120
    )
    assert said.stdout.splitlines()[0] == f"backend: {loaded['command']['backend']}", said.stdout + said.stderr
    printed = subprocess.run(
        ["bash", "scripts/run_sam3_reference.sh", "--print", "commit"],
        cwd=WORKSHOP, capture_output=True, text=True, timeout=60,
    )
    assert printed.stdout.strip() == loaded["outlines"]["commit"], printed.stderr


def _voice_setup_check(server_script: str, cache: str | None = None, models_text: str | None = None):
    """What the real setup script says, in check mode for the graphics backend, about a stand-in llama-server.

    The script runs in a copy of the workshop that holds only what it reads: itself, configs/models.toml (or
    ``models_text`` in its place), the workshop's .venv, the stand-in server, and ``cache`` as the CMake cache
    of the server's build folder. The copy lies in the workshop and not in pytest's temporary folder: /tmp may
    be mounted so that nothing in it can be run, and a server that cannot be run at all counts as absent.
    Returns the server's path and the finished script.
    """
    build = load_models()["command"]["igpu"]["build"]
    with tempfile.TemporaryDirectory(prefix=".setup-voice-test-", dir=WORKSHOP) as folder:
        copy = Path(folder)
        for part in ("scripts/setup_voice.sh", "configs/models.toml"):
            (copy / part).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(WORKSHOP / part, copy / part)
        if models_text is not None:
            (copy / "configs/models.toml").write_text(models_text, encoding="utf-8")
        (copy / ".venv").symlink_to(WORKSHOP / ".venv")
        server = copy / build["server_bin"]
        server.parent.mkdir(parents=True)
        server.write_text(server_script, encoding="utf-8")
        server.chmod(0o755)
        assert os.access(server, os.X_OK), f"{server} cannot be run here, so the test would prove nothing"
        if cache is not None:
            (copy / build["checkout"] / "build" / "CMakeCache.txt").write_text(cache, encoding="utf-8")
        said = subprocess.run(
            ["bash", "scripts/setup_voice.sh", "--check", "--backend", "igpu"],
            cwd=copy, capture_output=True, text=True, timeout=120,
        )
    return server, said


def test_the_voice_setup_names_a_llama_server_that_does_not_start_as_missing():
    """A llama-server that is there but does not start is named, and does not end the setup without a word.

    That is the server after the workshop folder was renamed on 2026-12-09: it looks for its libraries in the
    folder it was built in. The setup script asked it for its version, and the server's exit status ended the
    script without a message, in check mode and in a normal run alike, so it was never built again. The
    stand-in fails the way the program loader does.
    """
    server, said = _voice_setup_check("#!/bin/sh\necho 'error while loading shared libraries' >&2\nexit 127\n")
    assert said.returncode == 1, said.stdout + said.stderr
    assert f"llama-server at {server} built from commit" in said.stderr, said.stdout + said.stderr
    assert "(the one there does not start)" in said.stderr, said.stderr


def test_the_voice_setup_takes_a_llama_server_only_when_it_was_built_for_this_target_and_this_rocm():
    """A server of the right commit counts only when its own build folder says it was made for the graphics
    target of the settings and against the ROCm that hipconfig reports.

    Until 2026-12-09 the setup script looked at the commit alone. A change of the target in the settings, or
    of the system's ROCm, left the old server in place: the build of that day was linked to another ROCm
    than it was started for and ended at its first request. What a build was made with is read from its
    CMake cache, the build's own record.
    """
    build = load_models()["command"]["igpu"]["build"]
    rocm = subprocess.run(["hipconfig", "-R"], capture_output=True, text=True, check=True).stdout.strip()
    starts = f"#!/bin/sh\necho 'version: 0.6.0-dev (build 1, commit {build['commit'][:9]})'\n"

    def cache(target: str, rocm_path: str) -> str:
        return f"CMAKE_BUILD_TYPE:STRING=Release\nGPU_TARGETS:UNINITIALIZED={target}\nhip_DIR:PATH={rocm_path}/lib/cmake/hip\n"

    server, said = _voice_setup_check(starts, cache(build["gfx_target"], rocm))
    assert f"present: {server} (commit {build['commit'][:9]} for {build['gfx_target']}," in said.stdout, said.stdout + said.stderr
    assert "llama-server at" not in said.stderr, said.stderr
    for made_with, named in (
        (cache("gfx1100", rocm), "for gfx1100, HIP of"),
        (cache(build["gfx_target"], "/opt/another-rocm"), "HIP of /opt/another-rocm/lib/cmake/hip)"),
        (None, "for an unknown target, HIP of an unknown ROCm)"),  # a server without its build folder's record
    ):
        server, said = _voice_setup_check(starts, made_with)
        assert said.returncode == 1, said.stdout + said.stderr
        wanted = f"llama-server at {server} built from commit {build['commit'][:9]} for {build['gfx_target']} against {rocm}"
        assert wanted in said.stderr and named in said.stderr, said.stdout + said.stderr
        assert "present: " + str(server) not in said.stdout, said.stdout


def test_the_voice_setup_refuses_a_system_rocm_of_another_release_than_the_settings():
    text = MODELS_FILE.read_text(encoding="utf-8")
    release = load_models()["command"]["igpu"]["build"]["rocm"]
    changed = text.replace(f'rocm = "{release}"', 'rocm = "9.9.9"')
    assert changed != text  # the change found its place in the file
    _, said = _voice_setup_check("#!/bin/sh\nexit 0\n", models_text=changed)
    assert said.returncode == 1, said.stdout + said.stderr
    assert f"hipconfig reports ROCm {release} at " in said.stderr, said.stdout + said.stderr
    assert "configs/models.toml asks for 9.9.9" in said.stderr, said.stderr
    assert "== 2 of 3" not in said.stdout  # stopped before it looked at any server


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda text: re.sub(r'(?m)^backend = "\w+"', 'backend = "cpu"', text), "names the backend 'cpu'"),
        # Both headers of the section: [command.igpu.build] alone would still make a command.igpu.
        (lambda text: text.replace("[command.igpu", "[elsewhere"), "no section command.igpu"),
        (lambda text: text.replace("[motion]", "[elsewhere]"), "no section motion"),
        # SAM 3 and SmolVLA run on the integrated graphics only: another device is refused, not ignored.
        (lambda text: re.sub(r'(\[outlines\][^\[]*?device = )"igpu"', r'\1"npu"', text),
         "gives outlines.device as 'npu'"),
        (lambda text: re.sub(r'(\[motion\][^\[]*?device = )"igpu"', r'\1"cpu"', text),
         "gives motion.device as 'cpu'"),
    ],
)
def test_a_file_that_is_wrong_is_refused_with_what_is_wrong(tmp_path, change, message):
    text = MODELS_FILE.read_text(encoding="utf-8")
    changed = change(text)
    assert changed != text  # the change found its place in the file
    path = tmp_path / "models.toml"
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(SetupFailure, match=message):
        load_models(path)
    assert models.GRAPHICS == "igpu"
