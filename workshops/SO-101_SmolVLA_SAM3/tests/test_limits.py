"""A wait in the tests ends within its limit also when the other side never stops sending or never
says the awaited thing (``limits``).

On 2026-12-16 a test read a browser's sound in a loop until its end, each read with a limit and the loop
with none; a browser that went on sending kept the test running until it was killed. Each test here puts
one such other side in front of one of the tests' own waits: a sender that goes on sending, a program
that stays alive without the awaited line, a program that does not end when asked, a connection on
which other messages keep coming, a page that keeps the browser busy. The wait has to end at its
limit, which here is half a second so that the tests are short. (A cell that prints without end, in a
kernel of the launcher's JupyterLab: ``test_demo_page_relay``, which has that server.)

The last three tests are of the limit that every test of the suite has beside its own waits
(pytest-timeout, set in ``pyproject.toml``): they run pytest itself, with the workshop's settings, on a
test that never ends.

No model, no sound device; one test needs a Chromium.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import chromium
from limits import EVENT_S, PROCESS_S, Deadline, end, ended_after
from spoken_track import Speaker
from test_browser_sound import RATE, SAMPLES, TONE
from test_demo_page_relay import Sound, _read

SHORT_S = 0.5  # the limit under test
WORKSHOP = Path(__file__).resolve().parents[1]
SUITE_LIMIT_S = 1200  # pyproject.toml, tool.pytest.ini_options, "timeout"
# The shape of the run of 2026-12-16: a loop of which every step returns at once, and which never ends.
NEVER_ENDS = """
import itertools


def test_reads_for_ever():
    for _ in itertools.count():
        pass


def test_after_it():
    pass
"""


def _pytest(folder: Path, *arguments: str) -> subprocess.CompletedProcess:
    """pytest with the workshop's settings on a test file that never ends, in ``folder``."""
    (folder / "test_never_ends.py").write_text(NEVER_ENDS)
    environment = {name: value for name, value in os.environ.items() if name != "PYTEST_TIMEOUT"}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-c", str(WORKSHOP / "pyproject.toml"), "--rootdir", str(WORKSHOP),
         "-p", "no:cacheprovider", *arguments, str(folder / "test_never_ends.py")],
        cwd=WORKSHOP, env=environment, capture_output=True, text=True, timeout=PROCESS_S)


def test_the_wait_for_a_browsers_end_ends_at_its_limit_while_the_browser_goes_on_sending():
    """The hang of 2026-12-16 without a browser: every read returns a frame, and the sound does not end."""
    sound = Sound(RATE, SAMPLES)
    speaker = Speaker(sound.sender.put, TONE, RATE, SAMPLES)  # frame after frame until it is stopped
    try:
        assert _read(sound) is not None and _read(sound) is not None
        assert sound.ends(SHORT_S) is False and not sound.ended
        sound.end()  # as the listener ends it
        assert sound.ends(SHORT_S) is True and _read(sound) is None
    finally:
        speaker.stop()


def test_a_loop_over_the_output_of_a_program_that_never_writes_the_line_ends_at_the_limit():
    program = subprocess.Popen(
        [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(600)"],
        stdout=subprocess.PIPE, text=True)
    try:
        with ended_after(program, SHORT_S):
            lines = [line for line in program.stdout]  # reads to the output's end: the limit ends the program
        assert lines == ["started\n"] and program.wait(timeout=10) == -15
    finally:
        end(program)


def test_a_program_that_does_not_end_when_asked_is_killed():
    stubborn = subprocess.Popen(
        [sys.executable, "-c",
         "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('deaf', flush=True); time.sleep(600)"],
        stdout=subprocess.PIPE, text=True)
    try:
        signal_ignored = threading.Event()
        threading.Thread(target=lambda: stubborn.stdout.readline() == "deaf\n" and signal_ignored.set(), daemon=True).start()
        assert signal_ignored.wait(EVENT_S)  # it ignores the request to end from here on
        end(stubborn, SHORT_S)
        assert stubborn.returncode == -9
    finally:
        stubborn.kill()


def test_a_loop_of_reads_ends_at_its_deadline_while_other_messages_keep_coming():
    ours, theirs = socket.socketpair()
    enough = threading.Event()

    def chatter() -> None:
        while not enough.wait(0.01):  # a message every 10 ms: each read returns long before its own limit
            theirs.sendall(b"something else\n")

    sender = threading.Thread(target=chatter, daemon=True)
    sender.start()
    try:
        deadline = Deadline(SHORT_S, "the awaited message")
        read = 0
        with pytest.raises(TimeoutError, match="^the awaited message: not within 0.5 s$"):
            while True:
                ours.settimeout(deadline.left())
                try:
                    message = ours.recv(64)
                except TimeoutError:
                    raise deadline.missed() from None
                if message == b"the awaited message\n":
                    break
                read += 1
        assert read > 5  # the loop was reading, not waiting in one read
    finally:
        enough.set()
        sender.join(10)
        ours.close()
        theirs.close()


@pytest.mark.skipif(chromium.available() is not None, reason=str(chromium.available()))
def test_a_script_that_never_answers_ends_at_the_commands_limit_while_the_page_keeps_the_browser_sending():
    browser = chromium.Chromium(script_limit_s=SHORT_S)
    try:
        # The page writes to its console every 10 ms, and the browser reports each line on the connection
        # the answer would come on. The script never hands a result back.
        with pytest.raises(TimeoutError, match="^Chromium: Runtime.evaluate and Runtime.bindingCalled: not within 0.5 s$"):
            browser.run("setInterval(() => console.log('still here'), 10);")
    finally:
        browser.close()


def test_every_test_of_the_suite_has_one_limit_and_is_interrupted_where_it_stands(tmp_path):
    listed = _pytest(tmp_path, "--collect-only", "-q")
    assert listed.returncode == 0, listed.stdout + listed.stderr
    # pytest-timeout's own lines at the head of a run: the limit of each test, fixtures included.
    assert f"timeout: {SUITE_LIMIT_S:.1f}s\ntimeout method: signal\ntimeout func_only: False\n" in listed.stdout


def test_a_test_that_never_ends_fails_at_the_suites_limit_and_the_run_goes_on(tmp_path):
    ran = _pytest(tmp_path, "--timeout", "1")  # the same limit, of 1 s here
    assert ran.returncode == 1, ran.stdout + ran.stderr
    assert "test_reads_for_ever FAILED" in ran.stdout and "test_after_it PASSED" in ran.stdout
    assert "Failed: Timeout (>1.0s) from pytest-timeout." in ran.stdout
    # Where the test stood: a line of its loop.
    assert re.search(r"test_never_ends\.py:[67]: in test_reads_for_ever\n", ran.stdout), ran.stdout
    assert "1 failed, 1 passed" in ran.stdout


def test_without_the_plugin_that_sets_the_limit_pytest_does_not_run(tmp_path):
    """An environment set up before the limit was there: a run in it would have no limit, and says so
    in place of running (``make setup`` installs the plugin)."""
    ran = _pytest(tmp_path, "-p", "no:timeout")
    assert ran.returncode == 4, ran.stdout + ran.stderr
    assert "Missing required plugins: pytest-timeout" in ran.stdout + ran.stderr
    assert "passed" not in ran.stdout and "failed" not in ran.stdout
