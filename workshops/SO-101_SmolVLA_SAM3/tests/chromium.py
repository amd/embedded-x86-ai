"""Chromium without a window, driven by a test: the engine of Chrome, of Edge and of the notebook page
of VS Code and Cursor.

``firefox.Firefox`` drives Firefox. On 2026-12-16 the picture's stream was corrected for Firefox and
then looked at in Chromium, which still drew every frame one late: the two engines draw a frame of the
stream at different moments (``demo_page``). So the live view is drawn in both.

This drives a Chromium through its own DevTools protocol (JSON over a WebSocket, read with the
``websocket`` package that Jupyter's server brings), with no driver program between. The browser gets a
stand-in microphone (Chromium's own, beeps, by ``--use-fake-device-for-media-stream``) and answers the
permission question itself (``--use-fake-ui-for-media-stream``): a test cannot press the browser's own
dialog. Everything else is the browser's own: its autoplay policy, which holds sound back on a page that
has had no key or click, is not switched off, and a script a test runs does not count as such a key or
click (``run``). Until 2026-12-16 both were otherwise, and no test could show whether the live view's
microphone starts without a press.

A test that needs it is skipped where no Chromium is found (``available``): one of the programs
``PROGRAMS`` on the path, or the Chrome that the Node package puppeteer keeps under ``~/.cache/puppeteer``.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import websocket

from limits import BROWSER_S, EVENT_S, Deadline, end, ended_after

PROGRAMS = ("chrome-headless-shell", "chromium", "chromium-browser", "google-chrome", "google-chrome-stable")
DONE = "so101Done"  # the function of the page by which a script hands back its result


def program() -> str | None:
    """The Chromium to start, or None."""
    for name in PROGRAMS:
        if found := shutil.which(name):
            return found
    kept = sorted(Path.home().glob(".cache/puppeteer/chrome-headless-shell/*/*/chrome-headless-shell"))
    return str(kept[-1]) if kept else None


def available() -> str | None:
    """None when a Chromium is found, otherwise what is missing."""
    return None if program() else f"not installed: one of {', '.join(PROGRAMS)}, or puppeteer's Chrome"


class Chromium:
    """One Chromium without a window. ``close`` ends it."""

    def __init__(self, script_limit_s: float = BROWSER_S, sound_device: bool = False, environment: dict | None = None) -> None:
        """``sound_device``: the browser captures the machine's sound device (the default source of its
        sound server) in place of its stand-in microphone. ``environment`` are variables the browser's
        process gets on top of this one's (``sound_device.Microphone.environment``). ``script_limit_s``
        is the limit of one command to the browser: a page loaded, a script run to its answer."""
        self._limit = script_limit_s
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self._profile = tempfile.mkdtemp(prefix="so101-chromium-")
        self._socket = None
        self._id = self._script = 0
        # --no-sandbox: Ubuntu 24.04 lets no unprivileged program make the namespaces of Chromium's
        # sandbox, and the browser ends at once without the flag. It loads pages of this machine only.
        self._process = subprocess.Popen(
            [program(), "--headless", f"--remote-debugging-port={port}", f"--user-data-dir={self._profile}",
             *(() if sound_device else ("--use-fake-device-for-media-stream",)), "--use-fake-ui-for-media-stream",
             "--no-first-run", "--no-sandbox", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env={**os.environ, **(environment or {})})
        try:
            # The browser's own line that it listens. Its output ends when it could not start, and
            # when it has not written the line within the limit (``ended_after``).
            with ended_after(self._process, BROWSER_S):
                for line in self._process.stderr:
                    if "DevTools listening" in line:
                        break
                else:
                    raise RuntimeError("Chromium ended before it listened")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=EVENT_S) as answer:
                self.version = json.loads(answer.read())["Browser"]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=EVENT_S) as answer:
                page = next(target for target in json.loads(answer.read()) if target["type"] == "page")
            self._socket = websocket.create_connection(
                page["webSocketDebuggerUrl"], timeout=EVENT_S, suppress_origin=True)
            self._ask("Page.enable")
            self._ask("Runtime.enable")
            self._ask("Runtime.addBinding", {"name": DONE})
        except BaseException:
            self.close()
            raise

    def _ask(self, method: str, params: dict | None = None, until=None):
        """The browser's answer to one command or, with ``until`` (an event's name and a test of its
        content), that event. Fails when it has not come within the limit given at the start: the
        limit is of the whole wait, not of each message read (the browser sends its other events on
        the same connection, for as long as the page does something)."""
        self._id += 1
        self._socket.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        answer = event = None
        deadline = Deadline(self._limit, f"Chromium: {method} " + ("answered" if until is None else f"and {until[0]}"))
        while answer is None or (until is not None and event is None):
            self._socket.settimeout(deadline.left())
            try:
                message = json.loads(self._socket.recv())
            except websocket.WebSocketTimeoutException:
                raise deadline.missed() from None
            if message.get("id") == self._id:
                if "error" in message:
                    raise RuntimeError(f"Chromium: {message['error']}")
                if "exceptionDetails" in message["result"]:
                    raise RuntimeError(f"Chromium: {message['result']['exceptionDetails']}")
                answer = message["result"]
            elif until is not None and message.get("method") == until[0] and until[1](message["params"]):
                event = message["params"]
        return answer if until is None else event

    def open(self, url: str) -> None:
        """Load the page at ``url``; returns when the browser has loaded it."""
        self._ask("Page.navigate", {"url": url}, until=("Page.loadEventFired", lambda _: True))

    def run(self, script: str, *arguments):
        """As ``Firefox.run``: run ``script`` in the page and return what it hands to its last argument,
        a function. The script is not the user's act: the page has had no key and no click by it."""
        self._script += 1
        number = self._script
        call = ("(function () { const done = value => %s(JSON.stringify({number: %d, value: value === undefined"
                " ? null : value})); (function () { %s }).apply(null, %s.concat([done])); })()"
                % (DONE, number, script, json.dumps(list(arguments))))
        event = self._ask("Runtime.evaluate", {"expression": call, "userGesture": False}, until=(
            "Runtime.bindingCalled", lambda called: called["name"] == DONE and json.loads(called["payload"])["number"] == number))
        return json.loads(event["payload"])["value"]

    def close(self) -> None:
        try:
            if self._socket is not None:
                self._socket.close()
        finally:
            end(self._process)
            shutil.rmtree(self._profile, ignore_errors=True)
