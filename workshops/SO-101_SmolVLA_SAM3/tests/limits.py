"""How long the tests of the live view and the browser's microphone wait, and how a wait on another
program is bounded as a whole.

A test waits once for an event that the code under test issues, and fails when the event has not come
within a limit. On 2026-12-16 one wait was not of that kind. Four tests read a browser's sound in a loop
until its end (``while _read(sound) is not None``): each read had a limit of 30 s, the loop had none.
With a browser that never stopped sending (the button's script with its checks for a second press taken
out on purpose) every read returned a frame, and the Chromium test ran until it was killed, more than
seven minutes later. Its stack after 100 s stood in that loop. A limit on each step of a loop is not a
limit on the loop: the tests now wait for the end itself (``test_demo_page_relay.Sound.ends``), and
every loop that reads from another program runs under one of the three bounds below
(``test_limits`` holds each of them to its limit).

The limits had been 30 s to 180 s. Measured on 2026-12-16 on the machine of the ledger, one run of the
five test files with a browser's sound in them (46 scenarios, Firefox 161 and Chromium 158), the longest
time any wait took, of 624 waits at 78 places:

    a frame read, a sender taken, a line of the server's output, a connection
    opened or closed, an action of the page, a program ended                       0.44 s
    one command to a browser (its start, a page loaded, a script run)              1.28 s
    a spoken sentence acted on (the recording, the silence after it, the answer)   2.89 s
    JupyterLab started by the launcher, which runs ``make setup`` first            21.4 s

Each limit is at least seven times the longest time measured for its kind, so that a machine under load
does not fail a test (the same day the demo's models loaded ten times slower than the day before, while
another program had filled the memory), and a missing event fails its test within a minute.
"""

from __future__ import annotations

import contextlib
import subprocess
import threading
import time

EVENT_S = 10.0  # an event of this machine's own programs that follows its cause at once
BROWSER_S = 20.0  # one command to a browser: its start, a page loaded, a script run to its answer
SPOKEN_S = 20.0  # a spoken sentence acted on, from its first frame
PROCESS_S = 60.0  # JupyterLab or a kernel started, a cell of a test run, either of them ended


@contextlib.contextmanager
def ended_after(process: subprocess.Popen, seconds: float):
    """Bounds a loop over a program's output: within the block the program is ended once ``seconds``
    have passed. Its output then ends, the loop ends with it, and the test fails on what it did not
    read. Without this a program that starts and never writes the awaited line is read for ever."""
    limit = threading.Timer(seconds, process.terminate)
    limit.start()
    try:
        yield
    finally:
        limit.cancel()


class Deadline:
    """Bounds a loop of reads from a connection: ``left()`` is the limit of the next read, and raises
    once ``seconds`` have passed since the loop began. Without this a peer that keeps sending other
    messages than the awaited one is read for ever, each read within its own limit."""

    def __init__(self, seconds: float, what: str) -> None:
        self._ends = time.monotonic() + seconds
        self._what = f"{what}: not within {seconds:g} s"

    def left(self) -> float:
        left = self._ends - time.monotonic()
        if left <= 0:
            raise self.missed()
        return left

    def missed(self) -> TimeoutError:
        """What the loop raises when a read ran into the limit ``left()`` gave it."""
        return TimeoutError(self._what)


def end(process: subprocess.Popen, within_s: float = EVENT_S) -> None:
    """End a program the test started: asked to end and, when it has not within the limit, killed.
    No program outlives the test that started it."""
    process.terminate()
    try:
        process.wait(timeout=within_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=within_s)
