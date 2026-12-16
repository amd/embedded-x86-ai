"""The workshop's Jupyter Server extension: it relays the demo's page and says when the server listens.

``notebooks/run_notebooks.sh`` enables it for the JupyterLab it starts.

**The relay.** The live demo's picture and controls are served by a page inside the notebook's kernel
(``demo_page.DemoPage``), on 127.0.0.1 of the machine the kernel runs on. A browser on that machine
reaches it. A browser on another computer does not: it shows JupyterLab through one forwarded port, the
notebooks' server's, and 127.0.0.1 there is the other computer (2026-12-16: JupyterLab started in a
terminal of an editor connected over SSH; the live view showed its text "The picture is not being
served"). So this server answers ``<base>so101-demo-page/<port>/<token>/picture`` and ``.../do`` by
asking the page at ``http://127.0.0.1:<port>/<token>/...`` and passing on what it sends, piece by piece
as it arrives: the picture is a stream that does not end. Only those two addresses of a page are passed
on, only to a signed-in user of this server, and the page itself still refuses an address without its
token. The extension sets ``RELAY_ENV`` in the server's environment; the kernels the server starts
inherit it, and ``DemoPage.relayed`` reads it.

**The line.** Jupyter Server logs its address ("is running at") before it listens: it prints the address
in ``start_app`` and begins to listen only inside its event loop, which starts after that. A program
that connects on the address line can be refused. The server gives extensions one hook that runs inside
the running loop, after the callback that begins to listen (queued when the server is set up, before
this hook is): this extension logs one line from it. ``tests/test_notebooks_launcher.py`` waits for the
line.
"""

from __future__ import annotations

import asyncio
import os

from jupyter_server.base.handlers import JupyterHandler
from jupyter_server.utils import url_path_join
from tornado import web
from tornado.iostream import StreamClosedError

from so101_smolvla_sam3.demo_page import RELAY_ENV, RELAY_ROUTE

LISTENING = "The notebooks' server listens on port"
# What the relay passes on of the page's answer, beside its status and its body.
PASSED_HEADERS = ("content-type", "content-length", "cache-control")


class DemoPageRelay(JupyterHandler):
    """``GET <base>so101-demo-page/<port>/<token>/<picture|do>?...``: the same request to the demo's page
    on this machine, its answer passed on as it arrives."""

    _page: asyncio.StreamWriter | None = None

    @web.authenticated
    async def get(self, port: str, token: str, what: str) -> None:
        query = self.request.query
        try:
            reader, self._page = await asyncio.open_connection("127.0.0.1", int(port))
        except (OSError, OverflowError) as error:
            raise web.HTTPError(502, f"no demo page answers on port {port} of this machine: {error}") from error
        try:
            self._page.write(f"GET /{token}/{what}{'?' + query if query else ''} HTTP/1.0\r\n\r\n".encode("ascii"))
            await self._page.drain()
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
            self.set_status(int(head[0].split()[1]))
            for line in head[1:]:
                name, _, value = line.partition(":")
                if name.strip().lower() in PASSED_HEADERS:
                    self.set_header(name.strip(), value.strip())
            # The page ends its answer by closing the connection; the picture's stream ends when the page
            # closes or when the browser has gone (on_connection_close).
            while piece := await reader.read(65536):
                self.write(piece)
                await self.flush()
        except (StreamClosedError, ConnectionError, asyncio.IncompleteReadError):
            pass  # the browser or the page went away
        finally:
            self._page.close()

    def on_connection_close(self) -> None:
        """The browser has gone: end the connection to the page, which ends the wait for its next piece."""
        if self._page is not None:
            self._page.close()
        super().on_connection_close()


def _jupyter_server_extension_points() -> list[dict]:
    return [{"module": __name__}]


def _load_jupyter_server_extension(serverapp) -> None:
    """Add the relay to the server, and tell the kernels it will start that it is there."""
    route = url_path_join(serverapp.web_app.settings["base_url"], RELAY_ROUTE, r"(\d{1,5})/([A-Za-z0-9_-]+)/(picture|do)")
    serverapp.web_app.add_handlers(".*$", [(route, DemoPageRelay)])
    os.environ[RELAY_ENV] = RELAY_ROUTE


async def _start_jupyter_server_extension(serverapp) -> None:
    serverapp.log.info("%s %d", LISTENING, serverapp.port)
