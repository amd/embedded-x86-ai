"""Firefox without a window, driven by a test: the browser that the tests of the live view draw it in.

Until 2026-12-16 no test had a browser in it, and the live view failed twice in one (the picture did not
arrive; the spoken command was not heard). This drives the machine's Firefox through geckodriver, the
driver Mozilla ships for it, over the driver's WebDriver interface (W3C WebDriver: JSON over HTTP), with
the standard library only: no package is added for it.

The browser gets a stand-in microphone (Firefox's own, a tone, by ``media.navigator.streams.fake``) and
answers the permission question itself (``media.navigator.permission.disabled``): a test cannot press the
browser's own dialog, and the machine's sound device is not part of these tests. Sound that a page plays
is allowed without a click (``media.autoplay.*``), as it is for a page whose button was pressed.

A test that needs it is skipped where ``firefox`` or ``geckodriver`` is not installed (``available``).
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import urllib.error
import urllib.request

ELEMENT = "element-6066-11e4-a52e-4f735466cecf"  # the key WebDriver gives an element's handle under
ENTER = "\ue007"  # WebDriver's code for the Enter key


def available() -> str | None:
    """None when Firefox and its driver are installed, otherwise what is missing."""
    missing = [program for program in ("firefox", "geckodriver") if shutil.which(program) is None]
    return f"not installed: {' and '.join(missing)}" if missing else None


class Firefox:
    """One Firefox without a window. ``close`` ends it and its driver."""

    def __init__(self, script_limit_s: float = 60) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self._driver = subprocess.Popen(
            ["geckodriver", "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self._base = f"http://127.0.0.1:{port}"
        self._session = None
        try:
            # The driver's own line that it listens; its output ends when it could not start.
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
                    "media.autoplay.default": 0,
                    "media.autoplay.blocking_policy": 0,
                },
            }}}})
            self._session = started["sessionId"]
            self.version = started["capabilities"]["browserVersion"]
            self._ask("POST", f"/session/{self._session}/timeouts",
                      {"script": int(script_limit_s * 1000), "pageLoad": 120000})
        except BaseException:
            self.close()
            raise

    def _ask(self, method: str, path: str, body: dict | None = None):
        request = urllib.request.Request(
            self._base + path, method=method, data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=180) as answer:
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
        self._driver.terminate()
        try:
            self._driver.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._driver.kill()
