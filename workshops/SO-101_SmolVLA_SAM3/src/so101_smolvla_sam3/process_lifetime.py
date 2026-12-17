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
from pathlib import Path
from typing import Callable

# How long a part gets to end after SIGTERM before it is killed. The one wait for every part:
# ``voice.server.GemmaServer.close`` uses it, and so does ``Registry.end_leftovers``.
TERM_WAIT_S = 5.0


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
        for each, and empty the registry. A row whose process has ended, or whose number another program
        holds now, is dropped without a word. Returns the roles that were ended.

        Raises ``RuntimeError`` naming the parts that could not be ended; their rows stay."""
        rows = self._rows()
        ended: list[str] = []
        failed: list[str] = []
        for role, row in list(rows.items()):
            pid = row.get("pid")
            if not isinstance(pid, int) or started_at(pid) != row.get("started"):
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
