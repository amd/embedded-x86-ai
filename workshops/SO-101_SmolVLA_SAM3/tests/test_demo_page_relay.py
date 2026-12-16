"""The live view for a browser on another computer: the notebooks' server relays the demo's page.

On 2026-12-16 the live view showed "The picture is not being served" in JupyterLab: the server was started
with notebooks/run_notebooks.sh in a terminal of an editor connected over SSH, the browser ran on the
editor's computer and reached JupyterLab through the one forwarded port, and the output's picture pointed
at 127.0.0.1 of the kernel's machine. The notebook's own test had passed: it reads the picture from inside
the kernel, on the kernel's machine (tests/test_demo_notebook.py).

These tests start the real JupyterLab through the launcher and ask it the way a browser on another
computer does: on the server's port only, signed in by the server's cookie, never on the page's own port.
No model runs. A browser itself is not part of them: which address the output's script chooses is checked
on its text here, and was run once in Chromium (TESTING_LEDGER.md, 2026-12-16).
"""

from __future__ import annotations

import contextlib
import http.client
import http.cookiejar
import json
import re
import socket
import subprocess
import threading
import urllib.error
import urllib.request
import uuid
from urllib.parse import quote

import pytest
import websocket

from so101_smolvla_sam3.demo_page import PIXEL, RELAY_ENV, RELAY_ROUTE, DemoPage
from so101_smolvla_sam3.demo_view import _PIXEL, NO_PICTURE, DemoView, StopControl
from so101_smolvla_sam3.notebook_server import LISTENING
from test_demo import _session
from test_notebooks_launcher import KERNEL, LAUNCHER, _environment

FIRST, SECOND = b"\xff\xd8 the first picture", b"\xff\xd8 the second picture"


class Server:
    """The launcher's JupyterLab, and a browser's view of it: requests carry the server's cookie only."""

    def __init__(self, port: int, token: str) -> None:
        self.port, self.token = port, token
        self.base = f"http://127.0.0.1:{port}"
        self.browser = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        # Signing in, as opening the address the launcher prints does: the server answers with its cookie.
        self.browser.open(f"{self.base}/lab?token={token}", timeout=30).close()

    def relay(self, port: int, token: str, rest: str) -> str:
        return f"{self.base}/{RELAY_ROUTE}/{port}/{token}/{rest}"

    def of(self, page: DemoPage, rest: str) -> str:
        """The address of ``rest`` on the page, on this server."""
        return self.relay(page.port, page.token, rest)

    def get(self, url: str, timeout: float = 30):
        return self.browser.open(url, timeout=timeout)

    def status(self, url: str) -> int:
        try:
            with self.get(url) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code

    def api(self, method: str, path: str, body: dict | None = None):
        request = urllib.request.Request(
            self.base + path, method=method, data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"token {self.token}", "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            answer = response.read()
        return json.loads(answer) if answer else None


class Kernel:
    """A kernel the server started, and code run in it the way JupyterLab runs a cell: over the server's port.
    With ``notebook`` it is that notebook's kernel, started where the notebook lies, as JupyterLab starts it."""

    def __init__(self, server: Server, notebook: str | None = None, timeout_s: float = 120) -> None:
        self.server, self.session = server, None
        if notebook is None:
            self.id = server.api("POST", "/api/kernels", {"name": KERNEL})["id"]
        else:
            self.session = server.api("POST", "/api/sessions", {
                "path": notebook, "type": "notebook", "name": "", "kernel": {"name": KERNEL}})
            self.id = self.session["kernel"]["id"]
        self.channels = websocket.create_connection(
            f"ws://127.0.0.1:{server.port}/api/kernels/{self.id}/channels?token={server.token}", timeout=timeout_s)

    def run(self, code: str) -> dict:
        """Run ``code``; what it printed, what it wrote to standard error, the HTML it showed, and its error's
        traceback (None without an error)."""
        request = uuid.uuid4().hex
        self.channels.send(json.dumps({
            "channel": "shell", "parent_header": {}, "metadata": {},
            "header": {"msg_id": request, "msg_type": "execute_request", "username": "test", "session": uuid.uuid4().hex,
                       "version": "5.3"},
            "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                        "allow_stdin": False, "stop_on_error": True},
        }))
        ran = {"printed": "", "stderr": "", "html": "", "error": None}
        while True:  # ends on the kernel's own "idle" for this request; each read has the connection's limit
            message = json.loads(self.channels.recv())
            if message.get("parent_header", {}).get("msg_id") != request:
                continue
            kind, content = message["msg_type"], message["content"]
            if kind == "stream":
                ran["printed" if content["name"] == "stdout" else "stderr"] += content["text"]
            elif kind == "display_data":
                ran["html"] += content["data"].get("text/html", "")
            elif kind == "error":
                ran["error"] = "\n".join(content["traceback"])
            elif kind == "status" and content["execution_state"] == "idle":
                return ran

    def close(self) -> None:
        self.channels.close()
        if self.session is None:
            self.server.api("DELETE", f"/api/kernels/{self.id}")
        else:
            self.server.api("DELETE", f"/api/sessions/{self.session['id']}")


@contextlib.contextmanager
def jupyterlab(directory, without: tuple = ()):
    """The launcher's JupyterLab on a free port, with Jupyter's data and settings in ``directory`` and
    without the variables ``without`` in its environment (and so in its kernels')."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = _environment(directory)
    for name in without:
        env.pop(name, None)
    process = subprocess.Popen([str(LAUNCHER), "--no-browser", "--port", str(port)], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # As in test_notebooks_launcher: the address line and then the extension's line that the server listens
    # are awaited on the server's own output; after 60 s without them the server is ended and the test fails.
    limit = threading.Timer(60, process.terminate)
    limit.start()
    address, listens, lines = None, False, []
    try:
        for line in process.stdout:
            lines.append(line)
            address = address or re.search(r"http://127\.0\.0\.1:%d/lab\?token=(\w+)" % port, line)
            if f"{LISTENING} {port}" in line:
                listens = True
                break
        assert address and listens, "JupyterLab did not start:\n" + "".join(lines)
        limit.cancel()  # the limit was for the start: the server now runs for as long as the tests take
        threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True).start()
        yield Server(port, address.group(1))
    finally:
        limit.cancel()
        process.terminate()
        process.wait(timeout=30)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with jupyterlab(tmp_path_factory.mktemp("jupyter")) as server:
        yield server


@pytest.fixture
def page():
    page = DemoPage()
    yield page
    page.close()


def _next_frame(stream) -> bytes:
    """The next picture of a stream (one bounded read: the connection has a time limit)."""
    assert stream.readline() == b"--frame\r\n"
    length = 0
    while line := stream.readline().strip():
        if line.lower().startswith(b"content-length"):
            length = int(line.split(b":")[1])
    frame = stream.read(length)
    assert stream.read(2) == b"\r\n"
    return frame


def test_the_picture_arrives_through_the_servers_port_frame_by_frame_as_it_is_shown(server, page):
    page.show(FIRST)
    with server.get(server.of(page, "picture")) as stream:
        assert stream.headers["Content-Type"] == "multipart/x-mixed-replace; boundary=frame"
        assert _next_frame(stream) == FIRST
        # Shown after the first frame was read, on the same connection: the server passes each piece on
        # when it arrives and does not wait for the end of a stream that has none.
        page.show(SECOND)
        assert _next_frame(stream) == SECOND
        page.close()
        assert stream.read() == b""  # the page closed: the stream ends
    assert page.streams == 1


def test_a_typed_command_and_a_button_arrive_through_the_servers_port(server, page):
    got = []
    page.on("command", got.append)
    page.on("new_layout", lambda text: got.append("new layout"))
    with server.get(server.of(page, "do?action=command&text=" + quote("put the green cube in the bin") + "&n=1")) as answer:
        assert answer.headers["Content-Type"] == "image/gif" and answer.read() == PIXEL
    with server.get(server.of(page, "do?action=new_layout&n=2")) as answer:
        assert answer.read() == PIXEL
    assert got == ["put the green cube in the bin", "new layout"]


def test_the_server_passes_on_nothing_without_its_cookie_the_pages_token_or_one_of_the_two_addresses(server, page):
    got = []
    page.on("command", got.append)
    action = "do?action=command&text=grab%20the%20blue%20one"
    # Not signed in: the server sends the browser to its login page and does not ask the page.
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    connection.request("GET", f"/{RELAY_ROUTE}/{page.port}/{page.token}/{action}")
    answer = connection.getresponse()
    assert answer.status == 302 and answer.headers["Location"].startswith("/login"), answer.status
    connection.close()
    assert server.status(server.relay(page.port, "not-the-token", action)) == 404  # the page's own refusal, passed on
    assert server.status(server.of(page, "elsewhere")) == 404  # no address the server relays
    assert server.status(f"{server.base}/{RELAY_ROUTE}/{page.port}/{page.token}") == 404
    assert got == [] and page.streams == 0
    # A port on which no page answers: the test's own socket, bound and never listening.
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        assert server.status(server.relay(closed.getsockname()[1], page.token, "picture")) == 502
    # Signed in and with the token, the same request arrives.
    assert server.status(server.of(page, action)) == 200 and got == ["grab the blue one"]


def test_when_the_browser_goes_the_server_ends_its_connection_to_the_page(server):
    """A stream on which nothing is shown stays open for as long as the browser reads it, and not longer.
    The page here is the test's own socket: it sees the end of the server's connection as an event (the read
    that returns nothing), which DemoPage, waiting for its next picture, does not."""
    seen = {}

    def the_page(listener: socket.socket) -> None:
        asked, _ = listener.accept()
        with asked:
            asked.settimeout(30)
            request = b""
            while not request.endswith(b"\r\n\r\n"):
                request += asked.recv(4096)
            seen["request"] = request
            asked.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\nthe first piece")
            seen["after the browser went"] = asked.recv(4096)  # one bounded read: nothing, once the server closed its end

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(30)
        page = threading.Thread(target=the_page, args=(listener,), daemon=True)
        page.start()
        stream = server.get(server.relay(listener.getsockname()[1], "a-token", "picture"))
        assert stream.read(len(b"the first piece")) == b"the first piece"
        stream.close()  # the browser's tab is closed
        page.join(60)
    assert seen["request"].startswith(b"GET /a-token/picture HTTP/1.0\r\n")
    assert seen.get("after the browser went") == b"", seen


def test_a_kernel_of_the_server_knows_the_relay_and_its_pages_picture_arrives_through_it(server):
    """A kernel the server started makes a page, as the live cell does, and the picture is asked on the
    server's port."""
    kernel = Kernel(server)
    try:
        ran = kernel.run("from so101_smolvla_sam3.demo_page import DemoPage\n"
                         "page = DemoPage()\n"
                         "page.show(b'\\xff\\xd8 the picture of the kernel')\n"
                         "print('RELAYED ' + str(page.relayed))\n")
        assert ran["error"] is None, ran["error"]
        relayed = re.search(r"^RELAYED (%s/\d+/[\w-]+)$" % RELAY_ROUTE, ran["printed"], flags=re.MULTILINE)
        assert relayed, ran
        with server.get(f"{server.base}/{relayed.group(1)}/picture") as stream:
            assert _next_frame(stream) == b"\xff\xd8 the picture of the kernel"
    finally:
        kernel.close()


def test_jupyterlabs_page_carries_the_element_and_the_base_address_the_outputs_script_reads(server):
    """The output's script takes a page with the element "jupyter-config-data" for JupyterLab's and reads
    the server's base address from its "baseUrl". That is JupyterLab's doing: this holds it to it."""
    with server.get(f"{server.base}/lab") as answer:
        lab = answer.read().decode("utf-8")
    element = re.search(r'<script id="jupyter-config-data" type="application/json">(.*?)</script>', lab, flags=re.DOTALL)
    assert element, lab[:2000]
    assert json.loads(element.group(1))["baseUrl"] == "/"


def test_without_a_relay_the_page_has_none_and_the_output_names_the_pages_own_address_only(monkeypatch):
    monkeypatch.delenv(RELAY_ENV, raising=False)
    _, _, session = _session()
    view = DemoView(session)
    try:
        assert view.page.relayed is None
        shown = view.html() + StopControl(view, lambda: [])._asks
        assert f'<img src="{view.page.base}/picture"' in shown
        assert "jupyter-config-data" not in shown and RELAY_ROUTE not in shown and "onload" not in shown
        # Where the picture does not arrive, the output says what helps in the case of 2026-12-16 too.
        assert f'alt="{NO_PICTURE}"' in shown and "notebooks/run_notebooks.sh" in NO_PICTURE and '"' not in NO_PICTURE
    finally:
        view.close()
        session.close()


def test_with_a_relay_the_outputs_script_chooses_the_servers_address_in_jupyterlab_and_the_pages_own_elsewhere(monkeypatch):
    monkeypatch.setenv(RELAY_ENV, RELAY_ROUTE)
    _, _, session = _session()
    view = DemoView(session)
    try:
        page = view.page
        assert page.relayed == f"{RELAY_ROUTE}/{page.port}/{page.token}"
        chosen = (f"(function(c){{return c?JSON.parse(c.textContent).baseUrl+'{page.relayed}':'{page.base}'}})"
                  "(document.getElementById('jupyter-config-data'))")
        shown = view.html()
        # The picture: one pixel first, whose loading sets the chosen address once.
        assert f'<img src="{_PIXEL}" onload="this.onload=null;this.src={chosen}+\'/picture\'"' in shown
        assert f'alt="{NO_PICTURE}"' in shown
        # The text box and the two buttons, and the stop cell's button, ask the chosen address.
        assert f"new Image().src={chosen}+'/do?action=command&text='+encodeURIComponent(this.value)" in shown
        for action in ("new_layout", "stop"):
            assert f"onclick=\"new Image().src={chosen}+'/do?action={action}&n='+Date.now()\"" in shown
        assert StopControl(view, lambda: [])._asks == f"new Image().src={chosen}+'/do?action=stop_everything&n='+Date.now()"
        # No address stands in the output outside the script's choice: nothing asks 127.0.0.1 unchosen.
        assert shown.count(page.base) == shown.count(chosen) == 4
        # The script is inside attributes in double quotes.
        assert '"' not in chosen
    finally:
        view.close()
        session.close()
