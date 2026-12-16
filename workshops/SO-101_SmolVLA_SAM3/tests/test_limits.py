"""A wait in the tests ends within its limit also when the other side never stops sending or never
says the awaited thing (``limits``).

On 2026-12-16 a test read a browser's sound in a loop until its end, each read with a limit and the loop
with none; a browser that went on sending kept the test running until it was killed. Each test here puts
one such other side in front of one of the tests' own waits: a sender that goes on sending, a program
that stays alive without the awaited line, a program that does not end when asked, a connection on
which other messages keep coming, a page that keeps the browser busy. The wait has to end at its
limit, which here is half a second so that the tests are short. (A cell that prints without end, in a
kernel of the launcher's JupyterLab: ``test_demo_page_relay``, which has that server.)

No model, no sound device; the last test needs a Chromium.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading

import pytest

import chromium
from limits import EVENT_S, Deadline, end, ended_after
from spoken_track import Speaker
from test_browser_sound import RATE, SAMPLES, TONE
from test_demo_page_relay import Sound, _read

SHORT_S = 0.5  # the limit under test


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
