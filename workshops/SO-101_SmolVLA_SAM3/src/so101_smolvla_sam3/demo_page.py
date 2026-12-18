"""The demo's picture and controls, served from inside the notebook's kernel to an ordinary cell output.

Who is served. A JupyterLab page: its output is an ordinary HTML output that asks this server
(``demo_view.DemoView.html``). A kernel that VS Code or Cursor started shows notebook widgets instead
(``by_kernel_connection``, ``demo_view.DemoView.widgets``), which reach their page over the kernel's
own connection, and asks this server for nothing.

Why not this server in the editor's page too, as from 2026-12-01 to 2026-12-17. The editor's notebook
page asks 127.0.0.1 on the computer its window runs on: VS Code makes that page without a port mapping
(``src/vs/workbench/contrib/notebook/browser/view/renderers/backLayerWebView.ts``, ``_createInset``), so
its request is not passed on to the kernel's machine (``webviewPortMapping.ts``, ``getRedirect``). With
Cursor connected to the kernel's machine over SSH the picture did not arrive (2026-12-17: this server
answered on its machine, and the same address was refused in Cursor). The editor forwards a port a
process opens only as a convenience to its user, by polling, and its maintainer says of it: "it's not
safe to rely on automatic port forwarding for programmatic access to forwarded ports"; the Jupyter
extension's maintainer says there: "With IPyWidgets, there are no custom ports open, IPyWidgets
communicate over the Jupyter protocol" (github.com/microsoft/vscode-jupyter/issues/11368).

What widgets cost there. An editor's notebook page knows only the widgets that were made while that
page existed: the Jupyter extension of VS Code and Cursor never loads widgets from a running kernel
(its widget manager, ``microsoft/vscode-jupyter-ipywidgets`` ``src/manager.ts``: "Hardcoded to only
support loading widgets from the notebook"). Moving the notebook into another window builds a new
page, where the picture, the text box and the button are gone while the demo runs on, until the live
cell is run again. That is why this server was written on 2026-12-01; an ordinary
output is kept in the notebook document and drawn again in the new page.

What an ordinary output may do in the editor's page is set by that page's security policy (read from
Cursor's workbench, VS Code 1.128): ``img-src ... https: http: data:; connect-src https:; child-src
https: data:``. Images from ``http:`` are allowed; network calls and frames to ``http:`` are not. The
output keeps to that in every page:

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

Nor does this machine's microphone hear a person at another computer. So a browser can send its own
microphone's sound: ``POST /<token>/sound?rate=..&samples=..``, whose body is the sound, frame after
frame of 16-bit samples, for as long as the connection is open. Only the relay sends it
(``notebook_server.DemoSoundRelay``, from the browser's WebSocket): an output cannot, in the notebook
page of VS Code or Cursor, whose policy allows it images only. Who reads the sound is registered with
``on_sound``; the answer's first line tells the sender whether anyone does.

Nothing here sleeps: a stream blocks on a condition that ``show`` and ``close`` notify. Each
connection is sent the newest frame only; one that is slow misses frames and holds none back.
"""

from __future__ import annotations

import logging
import os
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)


def _shut(connection: socket.socket) -> None:
    """End a connection from another thread than the one that reads it: its read returns."""
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # it had ended


BOUNDARY = b"frame"
# The notebooks' server relays a page under this first part of the address (notebook_server.DemoPageRelay)
# and says so to the kernels it starts by this variable, whose value is that part.
RELAY_ROUTE = "so101-demo-page"
RELAY_ENV = "SO101_DEMO_PAGE_ROUTE"
# A GIF of one pixel: the answer to an action, which the page asks for as an image.
PIXEL = bytes.fromhex("47494638396101000100800000000000ffffff21f90401000000002c00000000010001000002024401003b")


def relay_route() -> str | None:
    """The first part of the address under which the notebooks' server relays the pages of this
    kernel, and passes a browser's microphone on to them; None when the server that started this kernel
    does neither (a kernel of VS Code or Cursor, or of a JupyterLab not started by ``run_notebooks.sh``)."""
    return os.environ.get(RELAY_ENV) or None


# By one of these a kernel knows that VS Code or Cursor started it: the editor's extension host has
# them and hands its environment to the kernels it starts. Libraries that face the same choice read the
# same two (Panel, ``panel/config.py``: "VSCODE_CWD" or "VSCODE_PID"; Plotly, ``plotly/io/_renderers.py``:
# "VSCODE_PID"). Read on 2026-12-17 on a machine that Cursor was connected to over SSH: a kernel that
# Cursor started has VSCODE_CWD and no VSCODE_PID; a shell in a terminal of the same Cursor has neither,
# and so has a JupyterLab started there and its kernels.
EDITOR_ENVS = ("VSCODE_CWD", "VSCODE_PID")


def by_kernel_connection() -> bool:
    """Whether what a cell shows reaches its page over the kernel's own connection, as notebook widgets,
    and not by asking this kernel's page: in a kernel that VS Code or Cursor started (the module's text
    says why). A kernel of the notebooks' server is none, whatever its environment holds: its pages
    are relayed."""
    return relay_route() is None and any(name in os.environ for name in EDITOR_ENVS)


class DemoPage:
    """One local server: ``/<token>/picture`` streams the newest frame, ``/<token>/do?action=...`` acts,
    and ``/<token>/sound`` takes a browser's microphone."""

    def __init__(self) -> None:
        self.token = secrets.token_urlsafe(16)
        self.frame = b""  # the newest picture, JPEG bytes
        self.number = 0  # how many pictures were shown
        self.streams = 0  # how many connections have asked for the stream
        self.closed = False
        self._actions: dict[str, Callable[[str], None]] = {}
        self._take_sound: Callable[[int, int], object] | None = None
        self._sounds: set = set()  # the sounds browsers send now
        self._stream_sockets: set[socket.socket] = set()  # active /picture stream sockets
        self._changed = threading.Condition()
        page = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 30.0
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
                connection = self.connection
                with page._changed:
                    page.streams += 1
                    page._stream_sockets.add(connection)
                # What stands between two frames: the line that separates them and the head of the
                # next part. It is sent before the first frame and then at once after each one, not
                # with the frame that follows. A browser draws a frame when what follows it has
                # arrived: Firefox at the line, Chromium at the head of the next part (Firefox 161
                # and Chrome for Testing 158, 2026-12-16). Sent with the next frame, as until then,
                # it left every picture one frame late and the last one, which says "stopped",
                # never drawn. So a part carries no length: the head is sent before its frame exists.
                between = b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\n\r\n"
                try:
                    self.wfile.write(between)
                    while True:
                        with page._changed:
                            # Blocks until a newer frame was shown or the page closed. A new
                            # connection has sent nothing, so it gets the newest frame at once.
                            page._changed.wait_for(lambda: page.number != sent or page.closed)
                            number, data, closed = page.number, page.frame, page.closed
                        if number != sent and data:
                            self.wfile.write(data + b"\r\n" + between)
                            self.wfile.flush()
                            sent = number
                        if closed:
                            return
                except OSError:
                    return  # the page that was reading went away
                finally:
                    with page._changed:
                        page._stream_sockets.discard(connection)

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

            def do_POST(self) -> None:
                parts = urlsplit(self.path)
                if parts.path != f"/{page.token}/sound":
                    self.send_error(404)
                    return
                query = parse_qs(parts.query)
                try:
                    rate, samples = int(query["rate"][0]), int(query["samples"][0])
                except (KeyError, ValueError):
                    self.send_error(400, "The sound's rate and samples per frame are missing.")
                    return
                take = page._take_sound
                sound = None if take is None or page.closed else take(rate, samples)
                if sound is None:
                    self.send_error(409, f"The demo does not listen for sound of {samples} samples at {rate} Hz.")
                    return
                with page._changed:
                    page._sounds.add(sound)
                # When the reader ends the sound (another browser's is read, the view or the page
                # closed), this connection ends: the read below returns, and the sender learns it.
                connection = self.connection
                sound.when_ended(lambda: _shut(connection))
                try:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.flush()  # the sender begins on this line: someone reads its sound
                    # Blocks on the connection: a frame, or its end.
                    while len(frame := self.rfile.read(sound.frame_bytes)) == sound.frame_bytes:
                        sound.put(frame)
                except OSError:
                    pass  # the sender went away
                finally:
                    sound.end()
                    with page._changed:
                        page._sounds.discard(sound)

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
        route = relay_route()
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

    def on_sound(self, take: Callable[[int, int], object]) -> None:
        """``take(rate, samples)`` runs when a browser begins to send its microphone's sound, and gives
        what its frames are written into (``voice.microphone.BrowserSender``), or None to refuse."""
        self._take_sound = take

    def end_sounds(self) -> None:
        """End what browsers send now: their connections close, and each browser stops capturing."""
        with self._changed:
            sounds = tuple(self._sounds)
        for sound in sounds:
            sound.end()

    def close(self) -> None:
        """End the server. Open streams have been sent the newest frame and end; a second close does nothing."""
        with self._changed:
            if self.closed:
                return
            self.closed = True
            sockets = tuple(self._stream_sockets)
            self._changed.notify_all()
        self.end_sounds()
        self._server.shutdown()
        self._server.server_close()
        for connection in sockets:
            _shut(connection)
