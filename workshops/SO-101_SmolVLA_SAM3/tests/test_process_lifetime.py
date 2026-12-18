"""The demo's processes end with the kernel that started them, and what is left is ended at the next start.

No model: the processes here are ``sleep`` and a small Python program. Each wait is one wait on a process's
end (``pidfd``) with a limit from ``limits.py``; nothing sleeps to let time pass.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys

import pytest
from limits import EVENT_S
from test_demo import STOPPED_LINES, _session, _stack_of

from so101_smolvla_sam3 import demo as demo_module
from so101_smolvla_sam3 import process_lifetime
from so101_smolvla_sam3.demo import DemoStack
from so101_smolvla_sam3.process_lifetime import (
    KERNEL_ROLE,
    Registry,
    end_other_kernels,
    end_process,
    ends_with_its_starter,
    started_at,
)

# The part of a starter: it starts what must end with it, says the part's process number, and waits to be ended.
STARTER = """
import subprocess, sys
from so101_smolvla_sam3.process_lifetime import ends_with_its_starter
part = subprocess.Popen(ends_with_its_starter(["sleep", "600"]))
print(part.pid, flush=True)
sys.stdin.read()
"""
IGNORES_TERM = """
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ready", flush=True)
time.sleep(600)
"""


def ended_within(pid: int, seconds: float) -> bool:
    """One wait on the process's end; True when it ended, within ``seconds``."""
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return True
    try:
        return bool(select.select([descriptor], [], [], seconds)[0])
    finally:
        os.close(descriptor)


def kill_quietly(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def sleeper() -> subprocess.Popen:
    return subprocess.Popen(["sleep", "600"], stdin=subprocess.DEVNULL)


# ---- the part ends with its starter ---------------------------------------------------------------

@pytest.mark.parametrize("how", ["the starter exits", "the starter is asked to end", "the starter is killed"])
def test_a_part_started_through_setpriv_ends_with_its_starter_however_that_ends(how):
    """What the notebook's kernel does when it is restarted: its exit, a terminate signal, or the kill after
    5 s, which runs nothing. The Gemma server is started this way."""
    starter = subprocess.Popen(
        [sys.executable, "-c", STARTER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    part = int(starter.stdout.readline())
    try:
        assert started_at(part) is not None  # it runs while its starter does
        assert not ended_within(part, 0.0)
        if how == "the starter exits":
            starter.stdin.close()  # the program reads to its end and returns
        elif how == "the starter is asked to end":
            starter.terminate()
        else:
            starter.kill()
        starter.wait(timeout=EVENT_S)
        assert ended_within(part, EVENT_S), f"the part (process {part}) still runs after its starter ended: {how}"
    finally:
        kill_quietly(part)
        if starter.poll() is None:
            starter.kill()
            starter.wait(timeout=EVENT_S)


def test_setpriv_is_put_in_front_of_the_command_and_its_absence_is_said(monkeypatch):
    command = ends_with_its_starter(["flm", "serve"])
    assert command[0].endswith("setpriv") and command[1:] == ["--pdeathsig", "TERM", "flm", "serve"]
    monkeypatch.setattr(process_lifetime.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="setpriv .* is not installed"):
        ends_with_its_starter(["flm"])


# ---- what is left is ended at the next start ------------------------------------------------------

def test_a_leftover_the_registry_names_is_ended_and_said_and_its_row_is_gone(tmp_path):
    registry, said = Registry(tmp_path / "demo-processes.json"), []
    part = sleeper()
    try:
        registry.note("Gemma server", part.pid)
        assert registry.end_leftovers(said.append) == ["Gemma server"]
        assert part.wait(timeout=EVENT_S) == -signal.SIGTERM
        assert said == [f"Gemma server: left over from an earlier start (process {part.pid} of process "
                        f"{os.getpid()}), ended"]
        assert json.loads(registry.path.read_text()) == {}
        said.clear()
        assert registry.end_leftovers(said.append) == [] and said == []  # nothing more to end
    finally:
        kill_quietly(part.pid)
        part.wait()


def test_a_leftover_that_ignores_the_terminate_signal_is_killed(tmp_path):
    registry, said = Registry(tmp_path / "demo-processes.json"), []
    part = subprocess.Popen([sys.executable, "-c", IGNORES_TERM], stdout=subprocess.PIPE, text=True)
    try:
        assert part.stdout.readline().strip() == "ready"  # the signal is ignored from here on
        registry.note("SAM 3 worker", part.pid)
        registry.end_leftovers(said.append, term_s=0.5)
        assert part.wait(timeout=EVENT_S) == -signal.SIGKILL
        assert said[0].endswith("), killed")
    finally:
        kill_quietly(part.pid)
        part.wait()


def test_a_process_number_that_another_program_holds_now_is_left_alone(tmp_path):
    """The row names a process by its number and its start time; the system gave the number to another
    program since (here: the start time in the row is not the process's)."""
    registry, said = Registry(tmp_path / "demo-processes.json"), []
    stranger = sleeper()
    try:
        registry.note("SAPIEN scene", stranger.pid)
        rows = json.loads(registry.path.read_text())
        rows["SAPIEN scene"]["started"] = str(int(rows["SAPIEN scene"]["started"]) + 1)
        registry.path.write_text(json.dumps(rows))
        assert registry.end_leftovers(said.append) == [] and said == []
        assert not ended_within(stranger.pid, 0.0)  # still running
        assert json.loads(registry.path.read_text()) == {}  # and the row is dropped
    finally:
        kill_quietly(stranger.pid)
        stranger.wait()


def test_a_row_whose_process_has_ended_is_dropped_without_a_word(tmp_path):
    registry, said = Registry(tmp_path / "demo-processes.json"), []
    part = sleeper()
    registry.note("Gemma server", part.pid)
    kill_quietly(part.pid)
    part.wait()
    assert registry.end_leftovers(said.append) == [] and said == []
    assert json.loads(registry.path.read_text()) == {}


def test_a_part_that_cannot_be_ended_is_named_and_keeps_its_row(tmp_path, monkeypatch):
    registry, said = Registry(tmp_path / "demo-processes.json"), []
    part = sleeper()
    try:
        registry.note("Gemma server", part.pid)

        def never(pid, term_s):
            raise RuntimeError(f"process {pid} is still running {term_s:g} s after SIGKILL")

        monkeypatch.setattr(process_lifetime, "end_process", never)
        with pytest.raises(RuntimeError, match="^leftovers not ended: Gemma server$"):
            registry.end_leftovers(said.append)
        assert "NOT ended" in said[0]
        assert list(json.loads(registry.path.read_text())) == ["Gemma server"]
    finally:
        kill_quietly(part.pid)
        part.wait()


def test_a_part_that_is_not_running_cannot_be_registered(tmp_path):
    part = sleeper()
    kill_quietly(part.pid)
    part.wait()
    with pytest.raises(RuntimeError, match="not running"):
        Registry(tmp_path / "demo-processes.json").note("Gemma server", part.pid)


def test_end_process_says_how_it_ended_a_process():
    part = sleeper()
    try:
        assert end_process(part.pid) == "ended"
        assert end_process(part.pid) == "gone"  # already a zombie before wait()
        part.wait(timeout=EVENT_S)
        assert end_process(part.pid) == "gone"  # reaped: no such process
    finally:
        kill_quietly(part.pid)


def test_open_meters_detaches_child_so_exiting_it_leaves_no_zombie():
    """A detached meters process launched via open_meters() is not a direct child of the caller, so
    when it exits on its own (e.g. user clicks close) it is reaped by init and never becomes a zombie."""
    import tempfile
    from pathlib import Path
    from so101_smolvla_sam3.utilization_meters import open_meters

    cache = Path(__file__).resolve().parents[1] / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as work:
        fake = Path(work) / "fake-meters.sh"
        fake.write_text(
            "#!/usr/bin/env bash\n"
            'echo "shown pid=$$ window=1 display=:0 renderer=software host=test log=/tmp/l lock=/tmp/k"\n'
            "exec sleep 60\n",
            encoding="utf-8",
        )
        fake.chmod(0o755)
        facts = open_meters(launcher=fake)
    pid = facts["pid"]
    try:
        # Must NOT be a direct child of this process (PPid != os.getpid()).
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        ppid = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("PPid:"))
        assert ppid != os.getpid()
        assert end_process(pid) == "ended"
        # Because init owns it (not this process), waitpid raises ChildProcessError.
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
    finally:
        kill_quietly(pid)


# ---- the demo's start ends what is left -----------------------------------------------------------

def test_a_start_ends_the_demo_this_kernel_started_before_and_says_what_stopped(tmp_path, monkeypatch):
    """The notebook's first cell run again, after its live view was closed with the browser."""
    monkeypatch.setattr(DemoStack, "_running", None)
    monkeypatch.setattr(demo_module, "end_other_kernels", lambda *a, **kw: [])
    _, _, session = _session()
    ended, said = [], []
    earlier = _stack_of(session, ended)
    DemoStack._running = earlier
    later = DemoStack(log_dir=tmp_path)
    later.begin(said.append)
    expected = list(STOPPED_LINES)
    expected[0] = "live view and the browser's microphone: not running"  # no view was shown
    assert said == ["ending the demo that this kernel started before:", *expected]
    assert ended == ["listener", "sam3", "env", "client", "server"]
    assert DemoStack._running is later
    said.clear()
    later.begin(said.append)  # begun again, with nothing before it
    assert said == [] and DemoStack._running is later


def test_a_start_ends_what_the_earlier_one_could_not_by_its_process_number(tmp_path, monkeypatch):
    monkeypatch.setattr(DemoStack, "_running", None)
    monkeypatch.setattr(demo_module, "end_other_kernels", lambda *a, **kw: [])
    _, _, session = _session()
    ended, said = [], []
    earlier = _stack_of(session, ended, broken={"sam3"})
    earlier.registry = Registry(tmp_path / "demo-processes.json")
    part = sleeper()
    try:
        earlier.registry.note("SAM 3 worker", part.pid)
        DemoStack._running = earlier
        later = DemoStack(log_dir=tmp_path)
        later.begin(said.append)
        assert "SAM 3 worker: NOT stopped (sam3 refuses)" in said
        assert "not stopped: SAM 3 worker; ending what is left of it by its process numbers" in said
        assert part.wait(timeout=EVENT_S) == -signal.SIGTERM
        assert said[-1].startswith("SAM 3 worker: left over from an earlier start") and said[-1].endswith(", ended")
        assert list(json.loads(later.registry.path.read_text())) == [KERNEL_ROLE]
        assert json.loads(later.registry.path.read_text())[KERNEL_ROLE]["pid"] == os.getpid()
    finally:
        kill_quietly(part.pid)
        part.wait()


def test_a_start_in_another_kernel_ends_the_earlier_kernel_and_its_part_with_no_self_kill(tmp_path):
    """When a second kernel starts the demo while an earlier kernel is still alive (for example,
    VS Code left open after switching to JupyterLab), the earlier kernel is ended first so its
    in-process microphone listener stops and its children exit cleanly; the current process is
    never ended."""
    registry, said = Registry(tmp_path / "demo-processes.json"), []
    starter = subprocess.Popen(
        [sys.executable, "-c", STARTER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    part = int(starter.stdout.readline())
    try:
        # Register child before kernel to verify end_leftovers still ends the kernel first.
        registry.note("Gemma server", part)
        registry.note(KERNEL_ROLE, starter.pid)
        ended = registry.end_leftovers(said.append)
        assert ended[0] == KERNEL_ROLE
        assert starter.wait(timeout=EVENT_S) == -signal.SIGTERM
        assert ended_within(part, EVENT_S)
        assert json.loads(registry.path.read_text()) == {}
        # A row naming this very process is skipped without ending ourselves.
        registry.note(KERNEL_ROLE, os.getpid())
        said.clear()
        assert registry.end_leftovers(said.append) == [] and said == []
        assert json.loads(registry.path.read_text()) == {}
    finally:
        kill_quietly(part)
        if starter.poll() is None:
            starter.kill()
            starter.wait(timeout=EVENT_S)


def test_end_other_kernels_ends_unregistered_workshop_kernels_and_leaves_others_alone(tmp_path):
    """Even without a demo-processes.json row (for example a kernel started before this fix or
    after the file was overwritten), another ipykernel_launcher from this workshop's venv is
    ended, while a non-kernel process in the same venv and a kernel in another venv are untouched."""
    venv_a = tmp_path / "venv-a"
    venv_b = tmp_path / "venv-b"
    for venv in (venv_a, venv_b):
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").symlink_to(sys.executable)

    # 1. A simulated ipykernel_launcher from venv_a (must be ended).
    workshop_kernel = subprocess.Popen(
        [str(venv_a / "bin" / "python"), "-c", "import time; time.sleep(600)", "ipykernel_launcher"],
        stdin=subprocess.DEVNULL,
    )
    # 2. A non-kernel python process from venv_a (must be left alone).
    non_kernel = subprocess.Popen(
        [str(venv_a / "bin" / "python"), "-c", "import time; time.sleep(600)", "something_else"],
        stdin=subprocess.DEVNULL,
    )
    # 3. A simulated ipykernel_launcher from another project's venv_b (must be left alone).
    other_project_kernel = subprocess.Popen(
        [str(venv_b / "bin" / "python"), "-c", "import time; time.sleep(600)", "ipykernel_launcher"],
        stdin=subprocess.DEVNULL,
    )
    said: list[str] = []
    try:
        ended = end_other_kernels(venv_a, say=said.append)
        assert ended == [workshop_kernel.pid]
        assert workshop_kernel.wait(timeout=EVENT_S) == -signal.SIGTERM
        assert said == [f"{KERNEL_ROLE}: other workshop kernel (process {workshop_kernel.pid}), ended"]
        assert not ended_within(non_kernel.pid, 0.0)
        assert not ended_within(other_project_kernel.pid, 0.0)
    finally:
        for proc in (workshop_kernel, non_kernel, other_project_kernel):
            kill_quietly(proc.pid)
            proc.wait()


def test_a_part_that_stops_leaves_no_row_and_one_that_does_not_keeps_its_row(tmp_path, monkeypatch):
    monkeypatch.setattr(DemoStack, "_running", None)
    _, _, session = _session()
    ended, said = [], []
    stack = _stack_of(session, ended, broken={"sam3"})
    stack.registry = Registry(tmp_path / "demo-processes.json")
    first, second = sleeper(), sleeper()
    try:
        stack.registry.note("SAM 3 worker", first.pid)
        stack.registry.note("Gemma server", second.pid)
        with pytest.raises(RuntimeError, match="^not stopped: SAM 3 worker$"):
            stack.close(said.append)
        assert list(json.loads(stack.registry.path.read_text())) == ["SAM 3 worker"]
    finally:
        for part in (first, second):
            kill_quietly(part.pid)
            part.wait()
