"""Firefox without a window, driven by a test: the browser that the tests of the live view draw it in.

Until 2026-12-16 no test had a browser in it, and the live view failed twice in one (the picture did not
arrive; the spoken command was not heard). This drives the machine's Firefox through geckodriver, the
driver Mozilla ships for it, over the driver's WebDriver interface (W3C WebDriver: JSON over HTTP), with
the standard library only: no package is added for it.

The browser gets a stand-in microphone (Firefox's own, a tone, by ``media.navigator.streams.fake``) and
answers the permission question itself (``media.navigator.permission.disabled``): a test cannot press the
browser's own dialog. The stand-in counts as a capture, as a person's microphone does
(``media.navigator.permission.fake``): Firefox lets a page that captures a microphone start an audio
context, and leaves its stand-in out of that unless this is set (``DeviceListener::CapturingSource`` in
its dom/media/MediaManager.cpp). Everything else is the browser's own: its autoplay policy, which holds
sound back on a page that has had no key or click, is not switched off (until 2026-12-16 it was, and no
test could show whether the live view's microphone starts without a press), and a script a test runs is
no such key or click; ``click`` and ``type`` are. A test changes the preferences with ``preferences``:
``HELD_BACK`` for a browser that holds the audio context back, ``SOUND_DEVICE`` for the
browser's own capture of the machine's sound device, ``NO_MICROPHONE`` for a browser whose user has
answered the permission question with "no".

A test that needs it is skipped where ``firefox`` or ``geckodriver`` is not installed (``available``).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import urllib.error
import urllib.request

from limits import BROWSER_S, EVENT_S, end, ended_after

# The stand-in microphone is no capture to the browser's autoplay policy: on a page that has had no key
# and no click, the browser holds an audio context back.
HELD_BACK = {"media.navigator.permission.fake": False}
# The browser captures the machine's sound device (the default source of its sound server).
SOUND_DEVICE = {"media.navigator.streams.fake": False, "media.navigator.permission.fake": False}
# The page may not use the microphone: the permission question is asked, and answered "no" for every page.
NO_MICROPHONE = {"media.navigator.permission.disabled": False, "permissions.default.microphone": 2}
ELEMENT = "element-6066-11e4-a52e-4f735466cecf"  # the key WebDriver gives an element's handle under
ENTER = "\ue007"  # WebDriver's code for the Enter key


def available() -> str | None:
    """None when Firefox and its driver are installed, otherwise what is missing."""
    missing = [program for program in ("firefox", "geckodriver") if shutil.which(program) is None]
    return f"not installed: {' and '.join(missing)}" if missing else None


class Firefox:
    """One Firefox without a window. ``close`` ends it and its driver."""

    def __init__(self, script_limit_s: float = BROWSER_S, preferences: dict | None = None, environment: dict | None = None) -> None:
        """``preferences`` are set on top of this file's; ``environment`` are variables the browser's
        process gets on top of this one's (``sound_device.Microphone.environment``). ``script_limit_s``
        is the limit of one command to the browser: a page loaded, a script run to its answer."""
        self._limit = script_limit_s
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self._driver = subprocess.Popen(
            ["geckodriver", "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, **(environment or {})})
        self._base = f"http://127.0.0.1:{port}"
        self._session = None
        try:
            # The driver's own line that it listens. Its output ends when it could not start, and
            # when it has not written the line within the limit (``ended_after``).
            with ended_after(self._driver, EVENT_S):
                for line in self._driver.stdout:
                    if "Listening on" in line:
                        break
                else:
                    raise RuntimeError("geckodriver ended before it listened")
            started = self._ask("POST", "/session", {"capabilities": {"alwaysMatch": {"moz:firefoxOptions": {
                "args": ["-headless"],
                "prefs": {
                    "media.navigator.streams.fake": True,
                    "media.navigator.permission.disabled": True,
                    "media.navigator.permission.fake": True,
                    **(preferences or {}),
                },
            }}}})
            self._session = started["sessionId"]
            self.version = started["capabilities"]["browserVersion"]
            self._ask("POST", f"/session/{self._session}/timeouts",
                      {"script": int(script_limit_s * 1000), "pageLoad": int(script_limit_s * 1000)})
        except BaseException:
            self.close()
            raise

    def _ask(self, method: str, path: str, body: dict | None = None):
        request = urllib.request.Request(
            self._base + path, method=method, data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            # The driver answers a command that the browser has not finished within the command's limit
            # with its own error; the connection's limit lies behind that, for a driver that answers nothing.
            with urllib.request.urlopen(request, timeout=self._limit + EVENT_S) as answer:
                return json.loads(answer.read())["value"]
        except urllib.error.HTTPError as error:
            value = json.loads(error.read()).get("value", {})
            raise RuntimeError(f"Firefox: {value.get('error')}: {value.get('message')}") from None

    def _of(self, rest: str) -> str:
        return f"/session/{self._session}{rest}"

    def open(self, url: str) -> None:
        """Load the page at ``url``; returns when the browser has loaded it."""
        self._ask("POST", self._of("/url"), {"url": url})

    def run(self, script: str, *arguments):
        """Run ``script`` in the page and return what it hands to its last argument, a function: the
        script may wait for an event of the page and call the function from it. Fails when the function
        is not called within the limit given at the start."""
        return self._ask("POST", self._of("/execute/async"), {"script": script, "args": list(arguments)})

    def find(self, css: str) -> str:
        """The handle of the first element that matches ``css``."""
        return self._ask("POST", self._of("/element"), {"using": "css selector", "value": css})[ELEMENT]

    def click(self, element: str) -> None:
        """A click as a person's: the browser counts it as the user's own act."""
        self._ask("POST", self._of(f"/element/{element}/click"), {})

    def type(self, element: str, text: str) -> None:
        """Key presses into the element, one per character; ``ENTER`` presses Enter."""
        self._ask("POST", self._of(f"/element/{element}/value"), {"text": text})

    def text(self, element: str) -> str:
        return self._ask("GET", self._of(f"/element/{element}/text"))

    def displayed(self, element: str) -> bool:
        return self._ask("GET", self._of(f"/element/{element}/displayed"))

    def close(self) -> None:
        if self._session is not None:
            try:
                self._ask("DELETE", self._of(""))
            except (RuntimeError, OSError):
                pass
            self._session = None
        end(self._driver)
