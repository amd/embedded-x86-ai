"""The setup: its make targets, the status it writes, the check, and what the notebooks and the launcher do with it.

The tests run the real scripts in a temporary copy of the workshop with stand-in make targets, so they neither
install anything nor touch the real ``.setup/`` of a setup that is running.
"""
import fcntl
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from so101_smolvla_sam3 import setup_status
from test_notebooks_launcher import LAUNCHER, NOTEBOOKS, WORKSHOP

SCRIPTS = WORKSHOP / "scripts"


@pytest.fixture
def tmp_path():
    """Every test's folder lies under the workshop's .pytest_cache: these tests run stand-in scripts from
    their folder, and /tmp is mounted noexec on some machines (this one)."""
    cache = WORKSHOP / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        yield Path(folder)


def _make_n(target: str) -> str:
    ran = subprocess.run(["make", "-n", "-C", str(WORKSHOP), target], capture_output=True, text=True, timeout=30)
    assert ran.returncode == 0, ran.stderr
    return ran.stdout


def _setup_steps() -> list:
    """The make targets scripts/setup.sh runs, in its order."""
    text = (SCRIPTS / "setup.sh").read_text(encoding="utf-8")
    block = text[text.index("steps=("):text.index("total=")]
    return re.findall(r'"(setup-[a-z0-9-]+)\|', block)


def _check_module():
    spec = importlib.util.spec_from_file_location("check_setup", SCRIPTS / "check_setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stand_in_workshop(tmp_path: Path, failing: str | None = None) -> Path:
    """A workshop of one script, setup.sh, and a Makefile whose setup targets only write their name to a file."""
    root = tmp_path / "workshop"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPTS / "setup.sh", root / "scripts" / "setup.sh")
    prerequisites = root / "scripts" / "check_setup.py"
    prerequisites.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    prerequisites.chmod(prerequisites.stat().st_mode | stat.S_IXUSR)
    rules = []
    for target in _setup_steps():
        rules.append(f"{target}:\n\t@echo {target} >> ran.txt\n" + ("\t@false\n" if target == failing else ""))
    (root / "Makefile").write_text("\n".join(rules), encoding="utf-8")
    return root


def _run_setup(root: Path):
    env = dict(os.environ, UV_CACHE_DIR=str(root / "uv-cache"))
    return subprocess.run([str(root / "scripts" / "setup.sh")], cwd=root, env=env, capture_output=True, text=True,
                          timeout=60)


def test_every_setup_step_is_a_make_target_and_the_old_sapien_name_still_works():
    steps = _setup_steps()
    assert steps == ["setup-env", "setup-voice", "setup-sapien", "setup-motion", "setup-sam3", "setup-kernel"]
    for target in steps + ["setup", "check", "open-check", "notebooks", "test", "install-flm"]:
        assert _make_n(target).strip(), target
    assert _make_n("sapien-setup") == _make_n("setup-sapien")


def test_setup_runs_the_steps_in_order_and_ends_with_status_ok(tmp_path):
    root = _stand_in_workshop(tmp_path)
    ran = _run_setup(root)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert (root / "ran.txt").read_text(encoding="utf-8").split() == _setup_steps()
    status = json.loads((root / ".setup" / "status.json").read_text(encoding="utf-8"))
    assert (status["state"], status["step"], status["steps"]) == ("ok", 6, 6)
    log = (root / ".setup" / "setup.log").read_text(encoding="utf-8")
    assert "step 5 of 6" in log and "30 minutes or more" in log


def test_setup_stops_at_the_first_failed_step_and_the_status_names_it(tmp_path):
    root = _stand_in_workshop(tmp_path, failing="setup-sapien")
    ran = _run_setup(root)
    assert ran.returncode == 1
    assert (root / "ran.txt").read_text(encoding="utf-8").split() == ["setup-env", "setup-voice", "setup-sapien"]
    status = json.loads((root / ".setup" / "status.json").read_text(encoding="utf-8"))
    assert (status["state"], status["step"], status["name"]) == ("failed", 3, "the SAPIEN twin")
    assert "step 3 of 6, the SAPIEN twin, failed" in ran.stdout  # the script folds stderr into its log


def test_setup_stops_before_any_step_when_a_prerequisite_is_missing(tmp_path):
    root = _stand_in_workshop(tmp_path)
    (root / "scripts" / "check_setup.py").write_text(
        "#!/bin/sh\necho 'MISSING: FastFlowLM is not installed: run make install-flm'\nexit 1\n", encoding="utf-8")
    ran = _run_setup(root)
    assert ran.returncode == 1
    assert "make install-flm" in ran.stdout
    assert not (root / "ran.txt").exists()
    assert json.loads((root / ".setup" / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


def test_a_second_setup_is_refused_while_one_runs(tmp_path):
    root = _stand_in_workshop(tmp_path)
    (root / ".setup").mkdir()
    with open(root / ".setup" / "lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # what a running setup holds
        ran = _run_setup(root)
    assert ran.returncode == 1 and "another setup is running" in ran.stderr, ran.stdout + ran.stderr
    assert not (root / "ran.txt").exists()


def test_check_names_the_command_that_fixes_each_missing_piece(tmp_path, monkeypatch):
    check = _check_module()
    settings = {"command": {"backend": "npu", "npu": {"binary": "flm", "min_version": "1.0.10"}}}
    monkeypatch.setattr(check.shutil, "which", lambda name: None)
    assert "make install-flm" in check.flm_problem(settings)
    assert check.flm_problem({"command": {"backend": "igpu"}}) is None  # the other backend needs no FastFlowLM
    monkeypatch.setenv("JUPYTER_DATA_DIR", str(tmp_path))
    assert "make setup-kernel" in check.kernel_problem()
    assert check.version_tuple("1.0.13") > check.version_tuple("1.0.9")  # a number, not a string
    assert check.main(["--bogus"]) == 2


def test_the_notebooks_get_the_status_a_running_setup_writes(monkeypatch):
    monkeypatch.setattr(setup_status, "missing_pieces", lambda parts: ["SAM 3 (make setup-sam3)"])
    running = {"state": "running", "step": 4, "steps": 5, "name": "SAM 3", "note": "30 minutes or more",
               "pid": os.getpid()}
    venv = str(setup_status.ROOT / ".venv")
    message = setup_status.not_ready(("sam3",), status=running, prefix=venv)
    assert "Setup is running, step 4 of 5: SAM 3 (30 minutes or more)" in message
    # The same status from a process that is gone is not "running": the notebook is told to run the setup.
    dead = dict(running, pid=2**22 + 12345)
    assert "Setup is running" not in setup_status.not_ready(("sam3",), status=dead, prefix=venv)
    failed = dict(running, state="failed", pid=2**22 + 12345)
    assert "stopped at step 4, SAM 3" in setup_status.not_ready(("sam3",), status=failed, prefix=venv)
    assert "make setup" in setup_status.not_ready(("sam3",), status={}, prefix=venv)


def test_the_notebooks_are_told_the_kernel_when_the_wrong_one_runs():
    message = setup_status.not_ready(status={}, prefix=sys.base_prefix)
    assert 'Select the kernel "SO-101 SmolVLA notebooks"' in message and "make setup" in message


def test_a_notebook_with_nothing_missing_runs_whatever_the_setup_still_does(monkeypatch):
    monkeypatch.setattr(setup_status, "missing_pieces", lambda parts: [])
    running = {"state": "running", "step": 5, "steps": 5, "name": "the notebooks' kernel", "pid": os.getpid()}
    assert setup_status.not_ready(status=running, prefix=str(setup_status.ROOT / ".venv")) is None


def test_an_unreadable_status_file_is_no_status(tmp_path):
    broken = tmp_path / "status.json"
    broken.write_text("{not json", encoding="utf-8")
    assert setup_status.read_status(broken) is None
    assert setup_status.read_status(tmp_path / "missing.json") is None


def test_both_notebooks_check_the_setup_with_one_call():
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        first_code = next(c for c in cells if c["cell_type"] == "code")
        source = "".join(first_code["source"])
        assert "require_ready(" in source, path.name
        assert "RIGHT_KERNEL" not in source and "check_ready" not in source, path.name


def test_the_prerequisites_of_both_notebooks_are_the_launcher_or_the_kernel_and_no_setup_script():
    """One section, the notebook's first, two ways: ./run_notebooks.sh, or the kernel in VS Code or Cursor. No single setup script is named
    anywhere in a notebook's text, and the way to the kernel is said once."""
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        assert text.count("## Prerequisites") == 1, path.name
        # It is the first section: what to do before anything is explained.
        assert re.findall(r"^## .+$", text, flags=re.MULTILINE)[0] == "## Prerequisites", path.name
        section = text[text.index("## Prerequisites"):].split("\n## ")[0]
        bullets = [line for line in section.splitlines() if line.startswith("- ")]
        assert len(bullets) == 2, path.name
        assert "`./run_notebooks.sh`" in bullets[0], path.name
        assert "**SO-101 SmolVLA notebooks**" in bullets[1] and "`make setup`" in bullets[1], path.name
        for script in ("setup_voice.sh", "setup_sam3_env.sh", "setup_sapien_env.sh", "setup_env.sh", "--kernel-only"):
            assert script not in text, f"{path.name} names {script}"
        assert text.count("SO-101 SmolVLA notebooks") == 1, path.name


def _fake_make(tmp_path: Path) -> Path:
    fake = tmp_path / "fake-make"
    fake.write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/make-calls.txt\nexit 1\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return fake


def test_the_launcher_sets_up_with_make_before_it_serves_and_stops_when_that_fails(tmp_path):
    env = dict(os.environ, MAKE=str(_fake_make(tmp_path)), JUPYTER_DATA_DIR=str(tmp_path / "jupyter"))
    ran = subprocess.run([str(LAUNCHER), "--no-browser"], env=env, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 1
    assert "make setup failed" in ran.stderr
    assert (tmp_path / "make-calls.txt").read_text(encoding="utf-8").strip() == f"-C {WORKSHOP} setup"


def test_the_launcher_registers_the_kernel_without_the_setup_when_asked_to(tmp_path):
    env = dict(os.environ, MAKE=str(_fake_make(tmp_path)), JUPYTER_DATA_DIR=str(tmp_path / "jupyter"))
    subprocess.run([str(LAUNCHER), "--kernel-only"], env=env, check=True, capture_output=True, timeout=120)
    assert not (tmp_path / "make-calls.txt").exists()
    assert (tmp_path / "jupyter" / "kernels" / "so101-smolvla-sam3-notebooks" / "kernel.json").is_file()


def test_opening_the_folder_in_the_editor_runs_the_check_and_never_the_long_setup():
    text = (WORKSHOP / ".vscode" / "tasks.json").read_text(encoding="utf-8")
    tasks = json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))["tasks"]
    on_open = [t for t in tasks if t.get("runOptions", {}).get("runOn") == "folderOpen"]
    assert [t["command"] for t in on_open] == ["make open-check"]
    assert any(t["command"] == "make setup" and "runOptions" not in t for t in tasks)  # by hand, not on open


def test_open_check_registers_the_kernel_when_the_environment_exists_then_checks():
    recipe = _make_n("open-check")
    assert recipe.index("run_notebooks.sh --kernel-only") < recipe.index("check_setup.py")
    assert "setup.sh" not in recipe


def test_the_quick_start_of_the_readme_names_only_targets_that_exist():
    text = (WORKSHOP / "README.md").read_text(encoding="utf-8")
    quick = text[text.index("## Quick start"):]
    quick = quick[:quick.index("\n## ", 5)]
    targets = re.findall(r"^make ([a-z0-9-]+)", quick, flags=re.M)
    assert {"install-flm", "setup", "notebooks", "test"} <= set(targets)
    for target in targets:
        assert _make_n(target).strip(), target


def _readme_twice_sizes_and_old_launcher_words(readme: str):
    """Three things an edit of the README's setup text can leave behind: a sentence that stands twice,
    two sizes for Gemma's model, and the launcher described as it was before it ran `make setup`."""
    prose = re.sub(r"```.*?```", "", readme, flags=re.DOTALL)
    sentences = [
        " ".join(sentence.split())
        for paragraph in re.split(r"\n\s*\n", prose)
        if not paragraph.lstrip().startswith("<")  # the compute placement table is HTML: its cells repeat
        for sentence in re.split(r"(?<=[.!?:])\s+", paragraph)
    ]
    seen, twice = set(), []
    for sentence in sentences:
        if len(sentence) >= 60 and sentence in seen:
            twice.append(sentence)
        seen.add(sentence)
    sizes = set(re.findall(r"Gemma 4(?:'s)? model(?: in `[^`]+`)?,? \(?(\d+(?:\.\d+)?) GB", prose))
    old_launcher = re.findall(r"run_notebooks\.sh` registers (?:the|its) kernel", prose)
    return twice, sizes, old_launcher


def test_the_readme_says_no_sentence_twice_gives_gemmas_model_one_size_and_the_launcher_as_it_is():
    """2026-12-16: the commit that added the quick start left a paragraph on the pins twice, "9 GB" beside
    "8.5 GB" for Gemma's model, and two sentences in which the launcher only registered the kernel."""
    twice, sizes, old_launcher = _readme_twice_sizes_and_old_launcher_words((WORKSHOP / "README.md").read_text(encoding="utf-8"))
    assert twice == [] and len(sizes) == 1 and old_launcher == []

    # The check finds each of the three in a text that has it.
    pins = "The pins come from the ROCm 10.1.0 install page and the PyTorch for ROCm 10.1.0 page for gfx1151."
    wrong = (f"### A heading\n\n{pins} The constraint file keeps them.\n\n{pins} `make setup` keeps its status.\n\n"
             "Gemma 4's model 8.5 GB. | its Gemma 4 model in `~/.config/flm/models` (9 GB; more |\n\n"
             "`notebooks/run_notebooks.sh` registers its kernel and starts JupyterLab there.\n")
    twice, sizes, old_launcher = _readme_twice_sizes_and_old_launcher_words(wrong)
    assert twice == [pins] and sizes == {"8.5", "9"} and len(old_launcher) == 1


def test_motion_model_missing_from_the_cache_names_make_setup_motion(monkeypatch, tmp_path):
    import huggingface_hub

    from so101_smolvla_sam3 import setup_status

    def not_cached(repo_id, **kwargs):
        raise huggingface_hub.errors.LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", not_cached)
    missing = setup_status._motion_missing()
    assert len(missing) == 1 and "make setup-motion" in missing[0]
    assert missing == setup_status.missing_pieces(("motion",))


def test_motion_model_in_the_cache_is_not_missing_and_its_language_model_is_looked_up(monkeypatch, tmp_path):
    import huggingface_hub

    from so101_smolvla_sam3 import setup_status
    from so101_smolvla_sam3.models import motion_checkpoint

    (tmp_path / "config.json").write_text('{"vlm_model_name": "some/language-model"}', encoding="utf-8")
    asked = []

    def cached(repo_id, **kwargs):
        asked.append((repo_id, kwargs.get("ignore_patterns"), kwargs.get("local_files_only")))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached)
    # The folder of a download that broke off, without the weights, does not count.
    assert "make setup-motion" in setup_status._motion_missing()[0]
    (tmp_path / "model.safetensors").write_bytes(b"")
    asked.clear()
    assert setup_status._motion_missing() == []
    # The language model is asked for as the setup downloads it: without its repository's ONNX exports.
    assert asked == [(motion_checkpoint(), None, True), ("some/language-model", ["onnx/*"], True)]


FAKE_HUB = '''
import json, os
from pathlib import Path
from types import SimpleNamespace

constants = SimpleNamespace(HF_HUB_CACHE=os.environ["FAKE_CACHE"])


def snapshot_download(repo_id, ignore_patterns=None, dry_run=False):
    with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as calls:
        calls.write(json.dumps([repo_id, ignore_patterns, dry_run]) + "\\n")
    if dry_run:
        return [SimpleNamespace(file_size=int(os.environ["FAKE_NEEDED"]), will_download=True)]
    folder = Path(os.environ["FAKE_CACHE"]) / repo_id.replace("/", "--")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"vlm_model_name": "some/language-model"}), encoding="utf-8")
    return str(folder)
'''


def _run_setup_motion(tmp_path, needed: int):
    """scripts/setup_motion.sh in a stand-in workshop whose .venv/bin/python sees a stand-in huggingface_hub.

    Returns the finished process and the calls of snapshot_download: [repository, ignore_patterns, dry_run]."""
    root = tmp_path / "workshop"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPTS / "setup_motion.sh", root / "scripts" / "setup_motion.sh")
    fake = tmp_path / "fake"
    (fake / "so101_smolvla_sam3").mkdir(parents=True)
    (fake / "huggingface_hub.py").write_text(FAKE_HUB, encoding="utf-8")
    (fake / "so101_smolvla_sam3" / "__init__.py").write_text("", encoding="utf-8")
    (fake / "so101_smolvla_sam3" / "models.py").write_text(
        "MOTION_LANGUAGE_MODEL_SKIPPED = ['onnx/*']\n\n\n"
        "def motion_checkpoint():\n    return 'some/checkpoint'\n", encoding="utf-8")
    python = root / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec env PYTHONPATH="{fake}" "{sys.executable}" "$@"\n', encoding="utf-8")
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    calls = tmp_path / "calls.txt"
    calls.write_text("", encoding="utf-8")
    env = dict(os.environ, FAKE_CACHE=str(tmp_path / "cache"), FAKE_CALLS=str(calls), FAKE_NEEDED=str(needed))
    ran = subprocess.run([str(root / "scripts" / "setup_motion.sh")], env=env, capture_output=True, text=True,
                         timeout=60)
    return ran, [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]


def test_the_motion_script_takes_the_checkpoint_whole_and_the_language_model_without_its_onnx_exports(tmp_path):
    ran, calls = _run_setup_motion(tmp_path, needed=1000)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert calls == [["some/checkpoint", None, True], ["some/checkpoint", None, False],
                     ["some/language-model", ["onnx/*"], True], ["some/language-model", ["onnx/*"], False]]


def test_the_motion_script_refuses_a_download_that_does_not_fit_the_disk_and_downloads_nothing(tmp_path):
    ran, calls = _run_setup_motion(tmp_path, needed=1 << 60)  # more than any disk has free
    assert ran.returncode != 0
    assert "needs" in ran.stderr and "free" in ran.stderr and "some/checkpoint" in ran.stderr
    assert calls == [["some/checkpoint", None, True]]  # the dry run only: nothing was downloaded


def test_make_test_runs_on_a_virtual_display_when_the_shell_has_none():
    recipe = _make_n("test")
    assert "xvfb-run -a env" in recipe and "DISPLAY=${DISPLAY:-:0}" in recipe
    assert recipe.count("pytest tests -v") == 2  # one run on each branch, with the same arguments
