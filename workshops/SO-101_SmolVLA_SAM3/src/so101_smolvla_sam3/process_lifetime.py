"""Processes of the demo that must not outlive the kernel that started them.

A notebook kernel that is restarted is killed after 5 s, one whose notebook is closed in VS Code or Cursor is
killed with its editor window, and a kernel that is killed runs nothing: no ``finally``, no ``atexit``. So the
operating system has to end what the kernel started, and what it cannot end is ended by the next start.

What ends each part when its starter ends, in every way it can end (orderly exit, exception, interrupt,
terminate, kill):

- The Gemma server has no connection to its starter that it would notice. It is started through
  ``setpriv --pdeathsig TERM`` (``ends_with_its_starter``): the kernel of the operating system sends it SIGTERM
  when the thread that started it ends. The thread is the one that calls ``Popen``: the notebook's cells run
  on the kernel's main thread, which lives as long as the kernel.
- The SAM 3 worker reads a pipe from its starter and the SAPIEN worker reads the starter's standard input; each
  ends at the end of that stream, which the operating system closes when the starter ends
  (``sam3_worker.serve``, ``sapien_env_worker``).
- What is left in spite of that (a part whose starter hung, a kernel that is still alive but whose notebook was
  closed in a browser) is ended by the next start of a demo: ``Registry.end_leftovers``.

The registry is a file with one row for each part that ``DemoStack`` started: the process number and the time
at which that process started. The time makes the row safe: a process number that the system has given to
another program since is not the part that was started, and is left alone.

Nothing here sleeps or polls: the end of a process is awaited once, on a ``pidfd`` (a file descriptor that
becomes readable when the process ends), with a limit.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import signal
import sys
from pathlib import Path
from typing import Callable

# How long a part gets to end after SIGTERM before it is killed. The one wait for every part:
# ``voice.server.GemmaServer.close`` uses it, and so does ``Registry.end_leftovers``.
TERM_WAIT_S = 5.0
# The registry role for the notebook kernel that owns the running demo. Ended first by another
# kernel's start so its in-process microphone listener stops and its children are reaped cleanly.
KERNEL_ROLE = "demo kernel"


def ends_with_its_starter(command: list[str]) -> list[str]:
    """``command`` run so that the operating system ends it with the thread that starts it (SIGTERM)."""
    setpriv = shutil.which("setpriv")
    if setpriv is None:
        raise FileNotFoundError(
            "setpriv (the package util-linux) is not installed: the Gemma server cannot be tied to the kernel "
            "that starts it"
        )
    return [setpriv, "--pdeathsig", "TERM", *command]


def started_at(pid: int) -> str | None:
    """When the process started, as the number of clock ticks after the machine's start (field 22 of
    ``/proc/<pid>/stat``); None when there is no such process."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # The command's name stands in brackets and may hold spaces and brackets: the fields follow the last ")".
    return text.rsplit(")", 1)[1].split()[19]


def end_process(pid: int, term_s: float = TERM_WAIT_S) -> str:
    """End a process and say how: "ended" after SIGTERM, "killed" when it had to be killed, "gone" when it
    had ended by itself. Raises ``RuntimeError`` when it is still there ``term_s`` after SIGKILL.

    One bounded wait on the process's ``pidfd`` for each signal, not a loop."""
    if _proc_state(pid) == "Z":
        return "gone"
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return "gone"
    try:
        for name, number, said in (("SIGTERM", signal.SIGTERM, "ended"), ("SIGKILL", signal.SIGKILL, "killed")):
            try:
                os.kill(pid, number)
            except ProcessLookupError:
                return "gone"
            if select.select([descriptor], [], [], term_s)[0]:
                return said
        raise RuntimeError(f"process {pid} is still running {term_s:g} s after SIGKILL")
    finally:
        os.close(descriptor)


def _proc_state(pid: int, proc_root: Path = Path("/proc")) -> str | None:
    """Single-letter process state from ``/proc/<pid>/stat`` (for example 'S', 'R', 'Z'), or None."""
    try:
        text = (proc_root / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    parts = text.rsplit(")", 1)
    if len(parts) != 2:
        return None
    fields = parts[1].split()
    return fields[0] if fields else None


def other_workshop_kernels(venv_root: Path | str | None = None, proc_root: Path = Path("/proc")) -> list[int]:
    """PIDs of other live ``ipykernel_launcher`` processes running from this workshop's virtual
    environment (``venv_root``, defaulting to ``sys.prefix``). Excludes this process and zombies."""
    root = os.path.abspath(str(venv_root or sys.prefix))
    prefix = root + os.sep
    me = os.getpid()
    uid = os.getuid()
    found: list[int] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        argv = [arg.decode("utf-8", errors="replace") for arg in raw.split(b"\x00") if arg]
        if len(argv) < 2:
            continue
        if not os.path.abspath(argv[0]).startswith(prefix):
            continue
        if "ipykernel_launcher" not in argv[1:]:
            continue
        if _proc_state(pid, proc_root) == "Z":
            continue
        found.append(pid)
    return sorted(found)


def end_other_kernels(
    venv_root: Path | str | None = None,
    say: Callable[[str], None] = print,
    term_s: float = TERM_WAIT_S,
    proc_root: Path = Path("/proc"),
) -> list[int]:
    """End every other live ``ipykernel_launcher`` running from this workshop's virtual environment.

    Works even when ``demo-processes.json`` is missing, overwritten, or written by an older version
    of the workshop that did not record the kernel PID. Raises ``RuntimeError`` if any kernel
    refuses to end."""
    ended: list[int] = []
    failed: list[int] = []
    for pid in other_workshop_kernels(venv_root, proc_root):
        try:
            how = end_process(pid, term_s)
        except RuntimeError as error:
            say(f"{KERNEL_ROLE}: other workshop kernel (process {pid}), NOT ended ({error})")
            failed.append(pid)
            continue
        if how != "gone":
            say(f"{KERNEL_ROLE}: other workshop kernel (process {pid}), {how}")
            ended.append(pid)
    if failed:
        raise RuntimeError("other workshop kernels not ended: " + ", ".join(str(p) for p in failed))
    return ended


class Registry:
    """The processes a demo started, in a file: ``role -> {"pid", "started", "owner"}``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def _rows(self) -> dict:
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        return rows if isinstance(rows, dict) else {}

    def _write(self, rows: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + f".{os.getpid()}")
        temporary.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)  # a reader sees the old file or the new one, never half

    def note(self, role: str, pid: int) -> None:
        """A part that runs as process ``pid``. Raises when the process is gone already."""
        started = started_at(pid)
        if started is None:
            raise RuntimeError(f"{role}: process {pid} is not running")
        rows = self._rows()
        rows[role] = {"pid": pid, "started": started, "owner": os.getpid()}
        self._write(rows)

    def forget(self, role: str) -> None:
        """The part ended; nothing to end later."""
        rows = self._rows()
        if rows.pop(role, None) is not None:
            self._write(rows)

    def end_leftovers(self, say: Callable[[str], None] = print, term_s: float = TERM_WAIT_S) -> list[str]:
        """End every process the registry names that still runs as the very process it names, say so
        for each, and empty the registry. A row whose process has ended, whose number another program
        holds now, or that names this very process is dropped without a word. An earlier demo kernel
        (``KERNEL_ROLE``) is ended before its children so its in-process threads stop and its children
        exit cleanly without zombies. Returns the roles that were ended.

        Raises ``RuntimeError`` naming the parts that could not be ended; their rows stay."""
        rows = self._rows()
        ended: list[str] = []
        failed: list[str] = []
        me = os.getpid()
        ordered = sorted(rows.items(), key=lambda item: (item[0] != KERNEL_ROLE,))
        for role, row in ordered:
            pid = row.get("pid")
            if not isinstance(pid, int) or pid == me or started_at(pid) != row.get("started"):
                del rows[role]
                continue
            try:
                how = end_process(pid, term_s)
            except RuntimeError as error:
                say(f"{role}: left over from an earlier start (process {pid}), NOT ended ({error})")
                failed.append(role)
                continue
            del rows[role]
            if how != "gone":
                say(f"{role}: left over from an earlier start (process {pid} of process {row.get('owner')}), {how}")
                ended.append(role)
        self._write(rows)
        if failed:
            raise RuntimeError("leftovers not ended: " + ", ".join(failed))
        return ended
