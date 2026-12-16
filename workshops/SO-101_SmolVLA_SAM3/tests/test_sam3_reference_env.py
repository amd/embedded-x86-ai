"""The launcher of the fast SAM 3 reference, scripts/run_sam3_reference.sh, and the check of
``make setup-sam3`` (scripts/setup_sam3_ref.sh) whether its environment .venv-sam3 is present.

The launcher runs Python of .venv-sam3 inside the reference's checkout with the environment
the reference's container launcher gives its commands. These tests run the real
launcher; none of them uses the graphics processor.

The check imports the environment's packages. Until 2026-12-16 it imported ``migraphx`` before
``torch``, which ends with a segmentation fault in that environment (README.md, "Which ROCm release
each part runs on"), with the error output discarded: the environment was never found present, the
script that installs it ran at every ``make setup``, and nothing ran the setup on a set-up machine to
see which way it went. The check now imports in the order the SAM 3 worker does, ``torch`` first.
The last tests here hold that order and run the setup on a set-up machine.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

WORKSHOP = Path(__file__).resolve().parents[1]
LAUNCHER = WORKSHOP / "scripts" / "run_sam3_reference.sh"
SETTINGS_FILE = WORKSHOP / "configs" / "models.toml"
SETTINGS = tomllib.loads(SETTINGS_FILE.read_text(encoding="utf-8"))["outlines"]  # the SAM 3 section
CHECKOUT = Path(os.path.expanduser(SETTINGS["checkout"]))

needs_reference = pytest.mark.skipif(
    not (WORKSHOP / ".venv-sam3" / "bin" / "python").exists() or not (CHECKOUT / ".git").is_dir(),
    reason="run scripts/setup_sam3_env.sh with the reference checked out to install the fast SAM 3 environment",
)

# What a launched command reports about itself.
REPORT = """
import json, os
from tracker import rocm_env
from tracker.ort_plugin_ep import stack_errors
names = (
    "PYTHONPATH", "SAM3_ONNX_DIR", "SAM3_SOURCE_COMMIT", "SAM3_SOURCE_DIRTY",
    "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE", "SAM3_DOCKER_IMAGE_REF",
    "SAM3_DOCKER_IMAGE_ID", "HSA_OVERRIDE_GFX_VERSION", "MIGRAPHX_GPU_HIP_FLAGS",
    "SAM3_EC_POWER_MODE", "MIOPEN_FIND_MODE", "SAM3_MODEL_DIR",
)
print("REPORT " + json.dumps({
    "environment": {name: os.environ.get(name) for name in names},
    "directory": os.getcwd(),
    "reference_graphics_override": rocm_env.HSA_OVERRIDE_GFX_VERSION,
    "reference_compiler_flags": rocm_env.MIGRAPHX_GPU_HIP_FLAGS,
    "stack_errors": stack_errors(),
}))
"""


def launch(*arguments: str, **environment: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(LAUNCHER), *arguments],
        capture_output=True,
        text=True,
        env={**os.environ, **environment},
        timeout=120,
    )


def settings_copy(tmp_path: Path, **changed: str) -> str:
    """A file with the SAM 3 section and some of its values changed: every value is a string."""
    path = tmp_path / "models.toml"
    # A JSON string is a TOML basic string for these values (paths, a commit, a device name).
    path.write_text(
        "[outlines]\n"
        + "".join(f"{key} = {json.dumps(value)}\n" for key, value in {**SETTINGS, **changed}.items()),
        encoding="utf-8",
    )
    assert tomllib.loads(path.read_text(encoding="utf-8")) == {"outlines": {**SETTINGS, **changed}}
    return str(path)


def test_print_gives_a_setting_with_the_home_directory_expanded():
    result = launch("--print", "checkout")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(CHECKOUT)


@needs_reference
def test_a_launched_command_gets_the_environment_of_the_reference():
    # The calling shell's own graphics override must not reach the command.
    result = launch("-c", REPORT, HSA_OVERRIDE_GFX_VERSION="11.0.0")
    assert result.returncode == 0, result.stderr
    print(result.stdout)
    line = next(line for line in result.stdout.splitlines() if line.startswith("REPORT "))
    report = json.loads(line.removeprefix("REPORT "))
    environment = report["environment"]

    assert report["directory"] == str(CHECKOUT)
    assert environment["PYTHONPATH"] == str(CHECKOUT)
    assert environment["SAM3_ONNX_DIR"] == os.path.expanduser(SETTINGS["compiled_dir"])
    assert environment["SAM3_MODEL_DIR"] == os.path.expanduser(SETTINGS["model_dir"])
    assert environment["SAM3_SOURCE_COMMIT"] == SETTINGS["commit"]
    assert environment["SAM3_SOURCE_DIRTY"] in {"0", "1"}
    assert environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["HSA_OVERRIDE_GFX_VERSION"] == report["reference_graphics_override"]
    assert environment["HSA_OVERRIDE_GFX_VERSION"] != "11.0.0"
    assert environment["MIGRAPHX_GPU_HIP_FLAGS"] == report["reference_compiler_flags"]
    # Without it the first PyTorch convolution fails on this machine (see the launcher).
    assert environment["MIOPEN_FIND_MODE"] == "FAST"
    # No container image exists; the package list of .venv-sam3 stands in for it.
    kind, _, checksum = environment["SAM3_DOCKER_IMAGE_ID"].partition(":")
    assert kind == "venv-sha256"
    assert len(checksum) == 64 and set(checksum) <= set("0123456789abcdef")
    assert "no Docker" in environment["SAM3_DOCKER_IMAGE_REF"]
    # The power mode is the machine's own, never an assertion of the launcher.
    profile = Path("/sys/firmware/acpi/platform_profile")
    if profile.exists():
        assert (environment["SAM3_EC_POWER_MODE"] == "performance") == (
            profile.read_text().strip() == "performance"
        )
    # The reference's own check of MIGraphX, ONNX Runtime and the plug-in versions.
    assert report["stack_errors"] == []


@needs_reference
def test_a_missing_checkout_is_named(tmp_path):
    missing = tmp_path / "no-such-checkout"
    result = launch(
        "-c", "print('ran')",
        SAM3_REFERENCE_SETTINGS=settings_copy(tmp_path, checkout=str(missing)),
    )
    assert result.returncode == 1
    assert "ran" not in result.stdout
    assert f"SAM 3 reference checkout is missing: {missing}" in result.stderr


@needs_reference
def test_a_device_other_than_the_integrated_graphics_is_refused(tmp_path):
    result = launch(
        "-c", "print('ran')",
        SAM3_REFERENCE_SETTINGS=settings_copy(tmp_path, device="npu"),
    )
    assert result.returncode == 1
    assert "ran" not in result.stdout
    assert "outlines.device is 'npu'" in result.stderr and "integrated graphics only" in result.stderr


@needs_reference
def test_a_checkout_at_another_commit_is_refused(tmp_path):
    other = "0" * 40
    result = launch(
        "-c", "print('ran')",
        SAM3_REFERENCE_SETTINGS=settings_copy(tmp_path, commit=other),
    )
    assert result.returncode == 1
    assert "ran" not in result.stdout
    assert f"is not at commit {other}" in result.stderr


SETUP = WORKSHOP / "scripts" / "setup_sam3_ref.sh"
WORKER = WORKSHOP / "src" / "so101_smolvla_sam3" / "sam3_worker.py"
# The check of step 3: the packages it imports, in its order.
CHECK = re.search(r"\.venv-sam3/bin/python -c '(import [\w, ]+)'", SETUP.read_text(encoding="utf-8")).group(1)


def test_the_setups_check_imports_the_packages_in_the_order_the_sam3_worker_does_torch_first():
    names = [name.strip() for name in CHECK.removeprefix("import ").split(",")]
    assert names[0] == "torch" and sorted(names) == ["migraphx", "onnxruntime", "torch", "transformers"]
    # The worker's process imports nothing of the environment before torch.
    serve = WORKER.read_text(encoding="utf-8").split("def serve(")[1]
    assert re.search(r"^ +(?:import|from) (\w+)", serve, re.MULTILINE).group(1) == "torch"
    # The check's failure is not hidden: its error output is not discarded.
    line = next(line for line in SETUP.read_text(encoding="utf-8").splitlines() if CHECK in line)
    assert "/dev/null" not in line


@needs_reference
def test_this_machines_environment_loads_in_that_order():
    """The check's own command in this machine's .venv-sam3 (about 2.5 s; the graphics processor is not used)."""
    result = subprocess.run([str(WORKSHOP / ".venv-sam3" / "bin" / "python"), "-c", CHECK],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr


@needs_reference
def test_on_a_set_up_machine_setup_sam3_leaves_the_environment_as_it_is():
    """``make setup-sam3`` on a machine where all four of its parts are in place: each is reported
    present and the script that installs the environment does not run."""
    in_place = (
        (Path(os.path.expanduser(SETTINGS["model_dir"])) / "model.safetensors").exists()
        and (Path(os.path.expanduser(SETTINGS["compiled_dir"])) / "ARTIFACT_MANIFEST.json").is_file()
        and subprocess.run(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=60).stdout.strip() == SETTINGS["commit"]
    )
    if not in_place:
        # Run here, the script would check out, download or build: 30 minutes or more.
        pytest.skip("SAM 3 is not set up to the end on this machine (make setup-sam3)")
    result = subprocess.run([str(SETUP)], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert [line for line in lines if line.startswith("== ")] == [
        f"== 1 of 4: the reference at {SETTINGS['commit']}",
        "== 2 of 4: the model weights",
        "== 3 of 4: .venv-sam3",
        f"== 4 of 4: the compiled model, {os.path.expanduser(SETTINGS['compiled_dir'])}",
    ]
    assert lines[lines.index("== 3 of 4: .venv-sam3") + 1] == "present: .venv-sam3"
    assert lines[-1] == "setup_sam3_ref: done"
    assert result.stderr == ""  # the check's imports wrote no error
