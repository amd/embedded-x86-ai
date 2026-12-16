"""The demo's picture and controls, served from inside the notebook's kernel to an ordinary cell output.

Why a server and not notebook widgets. Until 2026-12-01 the picture was an ``ipywidgets.Image``. An
editor's notebook page knows only the widgets that were made while that page existed: the Jupyter
extension of VS Code and Cursor never loads widgets from a running kernel (its widget manager,
``microsoft/vscode-jupyter-ipywidgets`` ``src/manager.ts``: "Hardcoded to only support loading widgets
from the notebook"). Moving the notebook into another window builds a new page, and the picture, the
text box and the buttons were gone while the demo ran on. An ordinary output is kept in the notebook
document and drawn again in the new page.

What an ordinary output may do is set by the page's security policy (read from Cursor's workbench,
VS Code 1.128): ``img-src ... https: http: data:; connect-src https:; child-src https: data:``.
Images from ``http:`` are allowed; network calls and frames to ``http:`` are not. So:

- the picture is one image whose address is this server's stream: a motion-JPEG stream
  (``multipart/x-mixed-replace``), every frame pushed when it is drawn;
- an action (a typed command, a button) is sent by asking this server for an image.

Tried in Chrome under that policy on 2026-12-01: the stream shows, the image request arrives, a
``fetch`` is refused.

The server listens on 127.0.0.1 only, on a port the system picks, and every address starts with a
random token, so that another page in a browser cannot send the arm a command by guessing.

127.0.0.1 is the machine the kernel runs on. A browser on another computer, which shows JupyterLab
through one forwarded port, does not reach this server there. The JupyterLab that
``notebooks/run_notebooks.sh`` starts relays it (``notebook_server.DemoPageRelay``): ``relayed`` is this
page's address on that server, and an output in a JupyterLab page asks there (``demo_view``).

Nothing here sleeps: a stream blocks on a condition that ``show`` and ``close`` notify. Each
connection is sent the newest frame only; one that is slow misses frames and holds none back.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)

BOUNDARY = b"frame"
# The notebooks' server relays a page under this first part of the address (notebook_server.DemoPageRelay)
# and says so to the kernels it starts by this variable, whose value is that part.
RELAY_ROUTE = "so101-demo-page"
RELAY_ENV = "SO101_DEMO_PAGE_ROUTE"
# A GIF of one pixel: the answer to an action, which the page asks for as an image.
PIXEL = bytes.fromhex("47494638396101000100800000000000ffffff21f90401000000002c00000000010001000002024401003b")


class DemoPage:
    """One local server: ``/<token>/picture`` streams the newest frame, ``/<token>/do?action=...`` acts."""

    def __init__(self) -> None:
        self.token = secrets.token_urlsafe(16)
        self.frame = b""  # the newest picture, JPEG bytes
        self.number = 0  # how many pictures were shown
        self.streams = 0  # how many connections have asked for the stream
        self.closed = False
        self._actions: dict[str, Callable[[str], None]] = {}
        self._changed = threading.Condition()
        page = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parts = urlsplit(self.path)
                prefix = f"/{page.token}/"
                if not parts.path.startswith(prefix):
                    self.send_error(404)
                elif parts.path == prefix + "picture":
                    self._stream()
                elif parts.path == prefix + "do":
                    self._act(parse_qs(parts.query))
                else:
                    self.send_error(404)

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                sent = 0
                with page._changed:
                    page.streams += 1
                try:
                    while True:
                        with page._changed:
                            # Blocks until a newer frame was shown or the page closed. A new
                            # connection has sent nothing, so it gets the newest frame at once.
                            page._changed.wait_for(lambda: page.number != sent or page.closed)
                            number, data, closed = page.number, page.frame, page.closed
                        if number != sent and data:
                            self.wfile.write(
                                b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                            )
                            self.wfile.flush()
                            sent = number
                        if closed:
                            return
                except OSError:
                    return  # the page that was reading went away

            def _act(self, query: dict) -> None:
                action = (query.get("action") or [""])[0]
                call = page._actions.get(action)
                if call is None:
                    self.send_error(404)
                    return
                try:
                    call((query.get("text") or [""])[0])
                except Exception:
                    logger.exception("the action %r failed", action)
                    self.send_error(500)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/gif")
                self.send_header("Content-Length", str(len(PIXEL)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(PIXEL)

            def log_message(self, format: str, *args) -> None:
                logger.debug("demo page: " + format, *args)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="demo-page")
        self._thread.start()

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def base(self) -> str:
        """Where the page is, token included: ``http://127.0.0.1:<port>/<token>``."""
        return f"http://127.0.0.1:{self.port}/{self.token}"

    @property
    def relayed(self) -> str | None:
        """This page's address on the notebooks' server, after that server's own base address:
        ``so101-demo-page/<port>/<token>``. None when the server that started this kernel does not relay
        (a kernel of VS Code or Cursor, or of a JupyterLab not started by ``run_notebooks.sh``)."""
        route = os.environ.get(RELAY_ENV)
        return f"{route}/{self.port}/{self.token}" if route else None

    def url(self, action: str) -> str:
        return f"{self.base}/do?action={action}"

    def show(self, jpeg: bytes) -> None:
        """The newest picture: every open stream is sent it, a stream opened later starts with it."""
        with self._changed:
            self.frame, self.number = jpeg, self.number + 1
            self._changed.notify_all()

    def on(self, action: str, call: Callable[[str], None]) -> None:
        """``call(text)`` runs, on the request's own thread, when the page asks for ``action``."""
        self._actions[action] = call

    def close(self) -> None:
        """End the server. Open streams have been sent the newest frame and end; a second close does nothing."""
        with self._changed:
            if self.closed:
                return
            self.closed = True
            self._changed.notify_all()
        self._server.shutdown()
        self._server.server_close()
