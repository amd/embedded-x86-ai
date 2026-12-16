"""The live view for a browser on another computer: the notebooks' server relays the demo's page.

On 2026-12-16 the live view showed "The picture is not being served" in JupyterLab: the server was started
with notebooks/run_notebooks.sh in a terminal of an editor connected over SSH, the browser ran on the
editor's computer and reached JupyterLab through the one forwarded port, and the output's picture pointed
at 127.0.0.1 of the kernel's machine. The notebook's own test had passed: it reads the picture from inside
the kernel, on the kernel's machine (tests/test_demo_notebook.py).

These tests start the real JupyterLab through the launcher and ask it the way a browser on another
computer does: on the server's port only, signed in by the server's cookie, never on the page's own port.
No model runs. A browser itself is not part of them: which address the output's script chooses is checked
on its text here, and run in Firefox by tests/test_demo_view_in_firefox.py.

The same day the spoken command was not heard there: the kernel had opened its own machine's microphone.
The second half of the tests sends sound the way the browser's button does, on a WebSocket to the server's
port, and reads it where the demo's listener would (``voice.microphone.BrowserMicrophone``).
"""

from __future__ import annotations

import contextlib
import html
import http.client
import http.cookiejar
import json
import queue
import re
import socket
import subprocess
import threading
import urllib.error
import urllib.request
import uuid
from urllib.parse import quote

import numpy as np
import pytest
import websocket

from limits import EVENT_S, PROCESS_S, SPOKEN_S, Deadline, end, ended_after
from so101_smolvla_sam3.demo_page import PIXEL, RELAY_ENV, RELAY_ROUTE, DemoPage
from so101_smolvla_sam3.demo_view import (
    _PIXEL, MICROPHONE_AGAIN, MICROPHONE_ASKS, MICROPHONE_CONNECTS, MICROPHONE_ON, MICROPHONE_WAITS, NO_PICTURE,
    DemoView, StopControl,
)
from so101_smolvla_sam3.notebook_server import LISTENING, NO_LONGER_READ, NO_PAGE
from so101_smolvla_sam3.demo import LISTENING as SAYS_LISTENING
from so101_smolvla_sam3.voice.microphone import BrowserMicrophone
from so101_smolvla_sam3.voice.speech import SyntheticVoice
from spoken_track import Speaker, monologue
from test_browser_sound import HeardGemma, _device
from test_demo import _next_frame, _session
from test_notebooks_launcher import KERNEL, LAUNCHER, _environment

FIRST, SECOND = b"\xff\xd8 the first picture", b"\xff\xd8 the second picture"
RATE, SAMPLES = 16000, 320  # the listener's frames: 20 ms at 16 kHz
SOUND = f"sound?rate={RATE}&samples={SAMPLES}"


class Output:
    """What a process writes, line by line, for a test that waits for one of its lines."""

    def __init__(self, lines: list, stream) -> None:
        self._lines, self._more = lines, threading.Condition()
        threading.Thread(target=self._read, args=(stream,), daemon=True).start()

    def _read(self, stream) -> None:
        for line in stream:
            with self._more:
                self._lines.append(line)
                self._more.notify_all()

    def said(self, text: str, timeout: float = EVENT_S) -> str:
        """The first line with ``text`` in it; one bounded wait for the process's own line."""
        found: list = []
        with self._more:
            arrived = self._more.wait_for(
                lambda: found.extend(line for line in self._lines if text in line) or bool(found), timeout)
        assert arrived, f"the server wrote no line with {text!r}"
        return found[0]


class Server:
    """The launcher's JupyterLab, and a browser's view of it: requests carry the server's cookie only."""

    def __init__(self, port: int, token: str, output: Output | None = None) -> None:
        self.port, self.token = port, token
        self.output = output  # what the server writes into the terminal it was started in
        self.base = f"http://127.0.0.1:{port}"
        self.cookies = http.cookiejar.CookieJar()
        self.browser = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cookies))
        # Signing in, as opening the address the launcher prints does: the server answers with its cookie.
        self.browser.open(f"{self.base}/lab?token={token}", timeout=EVENT_S).close()

    def relay(self, port: int, token: str, rest: str) -> str:
        return f"{self.base}/{RELAY_ROUTE}/{port}/{token}/{rest}"

    def of(self, page: DemoPage, rest: str) -> str:
        """The address of ``rest`` on the page, on this server."""
        return self.relay(page.port, page.token, rest)

    def get(self, url: str, timeout: float = EVENT_S):
        return self.browser.open(url, timeout=timeout)

    def socket(self, url: str, signed_in: bool = True, origin: str | None = None):
        """A WebSocket to ``url`` (an address of this server), as a page of this server opens it: with the
        server's cookie and the page's origin. ``origin``: as a page of another site would."""
        cookie = "; ".join(f"{c.name}={c.value}" for c in self.cookies) if signed_in else None
        return websocket.create_connection(
            "ws" + url.removeprefix("http"), timeout=EVENT_S, cookie=cookie, origin=origin or self.base)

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
        with urllib.request.urlopen(request, timeout=PROCESS_S) as response:  # a kernel started or shut down
            answer = response.read()
        return json.loads(answer) if answer else None


class Kernel:
    """A kernel the server started, and code run in it the way JupyterLab runs a cell: over the server's port.
    With ``notebook`` it is that notebook's kernel, started where the notebook lies, as JupyterLab starts it."""

    def __init__(self, server: Server, notebook: str | None = None, timeout_s: float = PROCESS_S) -> None:
        """``timeout_s`` is the limit of one ``run``, from the request to the kernel's "idle"."""
        self.server, self.session, self._limit = server, None, timeout_s
        if notebook is None:
            self.id = server.api("POST", "/api/kernels", {"name": KERNEL})["id"]
        else:
            self.session = server.api("POST", "/api/sessions", {
                "path": notebook, "type": "notebook", "name": "", "kernel": {"name": KERNEL}})
            self.id = self.session["kernel"]["id"]
        self.channels = websocket.create_connection(
            f"ws://127.0.0.1:{server.port}/api/kernels/{self.id}/channels?token={server.token}", timeout=EVENT_S)

    def run(self, code: str, limit_s: float | None = None) -> dict:
        """Run ``code``; what it printed, what it wrote to standard error, the HTML it showed, and its error's
        traceback (None without an error). Fails when the run has not ended within ``limit_s`` (the
        kernel's own limit when not given)."""
        request = uuid.uuid4().hex
        self.channels.send(json.dumps({
            "channel": "shell", "parent_header": {}, "metadata": {},
            "header": {"msg_id": request, "msg_type": "execute_request", "username": "test", "session": uuid.uuid4().hex,
                       "version": "5.3"},
            "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                        "allow_stdin": False, "stop_on_error": True},
        }))
        ran = {"printed": "", "stderr": "", "html": "", "error": None}
        # Ends on the kernel's own "idle" for this request. The limit is of the whole run, not of each
        # message read: a cell that goes on printing sends messages for as long as it runs.
        deadline = Deadline(self._limit if limit_s is None else limit_s, "the kernel's \"idle\" for the code run")
        while True:
            self.channels.settimeout(deadline.left())
            try:
                message = json.loads(self.channels.recv())
            except websocket.WebSocketTimeoutException:
                raise deadline.missed() from None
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
    # are awaited on the server's own output; without them within the limit the server is ended, its output
    # ends, and the test fails. The limit is for the start: the server then runs for as long as the tests take.
    address, listens, lines = None, False, []
    try:
        with ended_after(process, PROCESS_S):
            for line in process.stdout:
                lines.append(line)
                address = address or re.search(r"http://127\.0\.0\.1:%d/lab\?token=(\w+)" % port, line)
                if f"{LISTENING} {port}" in line:
                    listens = True
                    break
        assert address and listens, "JupyterLab did not start:\n" + "".join(lines)
        yield Server(port, address.group(1), Output(lines, process.stdout))
    finally:
        end(process, PROCESS_S)  # it shuts its kernels down first


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with jupyterlab(tmp_path_factory.mktemp("jupyter")) as server:
        yield server


@pytest.fixture
def page():
    page = DemoPage()
    yield page
    page.close()


def _closed_with(connection) -> tuple[int, str]:
    """The code and the reason the server closes the WebSocket with (one bounded read: the connection has a
    time limit)."""
    opcode, data = connection.recv_data()
    assert opcode == websocket.ABNF.OPCODE_CLOSE, (opcode, data)
    return int.from_bytes(data[:2], "big"), data[2:].decode("utf-8")


def _read(sound, timeout: float = EVENT_S):
    """One read of a browser's sound (``Sound``), bounded: the read blocks until a frame is there or the
    sound ends. The frame (``voice.microphone.Frame``: its samples first), or None at the end."""
    got = []
    reader = threading.Thread(target=lambda: got.append(sound.read()), daemon=True)
    reader.start()
    reader.join(timeout)
    assert got, "the read did not return"
    return got[0]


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
        # The page closed: the stream ends, with nothing left to read. The line and the head that stand
        # after the second frame were read with it (``test_demo`` says why the page sends them there).
        assert stream.read() == b""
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
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=EVENT_S)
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
            asked.settimeout(EVENT_S)
            reader = asked.makefile("rb")
            request = b""
            for line in reader:  # the request's head, to its empty line; ends too when the server closes its end
                request += line
                if line == b"\r\n":
                    break
            seen["request"] = request
            asked.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\nthe first piece")
            seen["after the browser went"] = asked.recv(4096)  # one bounded read: nothing, once the server closed its end

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(EVENT_S)
        page = threading.Thread(target=the_page, args=(listener,), daemon=True)
        page.start()
        stream = server.get(server.relay(listener.getsockname()[1], "a-token", "picture"))
        assert stream.read(len(b"the first piece")) == b"the first piece"
        stream.close()  # the browser's tab is closed
        page.join(PROCESS_S)  # the page's thread: each of its reads has its own limit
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


def test_a_cell_that_prints_without_end_ends_the_test_at_the_runs_limit(server):
    """The kernel sends a message for every line the cell prints, so every read of the run returns at
    once. The run's limit is of the run as a whole (``limits``, 2026-12-16)."""
    kernel = Kernel(server)
    try:
        assert kernel.run("print('ready')")["printed"] == "ready\n"  # the kernel has started
        with pytest.raises(TimeoutError, match="^the kernel's \"idle\" for the code run: not within 0.5 s$"):
            kernel.run("import time\nwhile True:\n    print('still here', flush=True)\n    time.sleep(0.01)", limit_s=0.5)
    finally:
        kernel.close()  # the server ends the kernel, and with it the cell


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
        # Nor anything of the browser's microphone: without a relay nothing could carry its sound.
        assert "data-so101" not in shown and "microphone" not in shown and "WebSocket" not in shown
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
        # The picture: one pixel first, whose loading sets the chosen address once, and sets what the
        # loading after it does, the demo's first frame: in a JupyterLab page it starts the microphone.
        picture = re.search(r'<img src="%s" onload="this.onload=([^"]*);this.src=%s\+\'/picture\'"' % (re.escape(_PIXEL), re.escape(chosen)), shown)
        assert picture, shown[:600]
        script = html.unescape(picture.group(1))
        assert script.startswith("function(){this.onload=null;if(document.getElementById('jupyter-config-data'))(async function(says){")
        assert script.endswith("})(this.parentElement.querySelector('[data-so101=microphone]'))}")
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
        # The microphone's line: empty, with what the start asks the server for, the sound's address
        # on the relay with the listener's sample rate and samples per frame. No button stands for it.
        line = (f'<span data-so101="microphone" data-page="{page.relayed}" '
                f'data-sound="/sound?rate={RATE}&amp;samples={SAMPLES}" style="opacity:0.8"></span>')
        assert shown.count(line) == 1 and shown.count('data-so101="') == 1 and shown.count("<button") == 2
        assert "onclick" not in script and "display:none" not in shown
        # What the first frame runs: the capture at the listener's rate, cut into its frames, on a WebSocket.
        for piece in ("navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,"
                      "noiseSuppression:true,autoGainControl:true}})",
                      f"new AC({{sampleRate:{RATE}}})", f"new Int16Array({SAMPLES})", "context.resume()",
                      "baseUrl+key", "new window.URL(base+says.dataset.sound,location.href)",
                      # One output at a time holds a window's microphone for a demo: a start ends the one before it.
                      "if(all[key])all[key]('');all[key]=end;",
                      # A page that has had no key or click: the next one, anywhere, lets the sound run.
                      "['pointerdown','keydown'].forEach(function(name){window[how](name,wake,true)})",
                      "new WebSocket(u.href)", "socket.send(m.data)",
                      # A failure in the browser is told to the demo's page, through the relay as well.
                      "new Image().src=base+'/do?action=microphone_failed&text='+encodeURIComponent(why)"):
            assert piece in script, piece
        assert "RATE" not in script and "SAMPLES" not in script and "SAYS_" not in script and "127.0.0.1" not in script
        # Its texts are in it as they are written, each once.
        for says in (MICROPHONE_ASKS, MICROPHONE_WAITS, MICROPHONE_CONNECTS, MICROPHONE_ON, MICROPHONE_AGAIN):
            assert script.count(json.dumps(says)) == 1, says
    finally:
        view.close()
        session.close()


# -- the browser's microphone -----------------------------------------------------------------------


def _frame(number: int) -> bytes:
    return bytes([number]) * (SAMPLES * 2)


class Sound:
    """What one browser sends, read where the demo's listener reads: a microphone of its own
    (``BrowserMicrophone``), so that a test reads each connection's frames by themselves."""

    def __init__(self, rate: int, samples: int) -> None:
        self.rate, self.samples = rate, samples
        self._microphone = BrowserMicrophone(rate, samples)
        self.sender = self._microphone.sender(rate, samples)
        self._ended = threading.Event()
        self.sender.when_ended(self._microphone.end)  # a read returns None once the sending has ended
        self.sender.when_ended(self._ended.set)

    def read(self):
        """The next frame, or None once the browser's sending has ended."""
        return self._microphone.read()

    def ends(self, timeout: float = EVENT_S) -> bool:
        """Whether the browser's sending has ended: one wait for the sender's own end, with a limit.
        (Until 2026-12-16 the tests read frames until there were none; with a browser that went on
        sending, that loop had no end: ``limits``.)"""
        return self._ended.wait(timeout)

    def end(self) -> None:
        """As the listener ends a sender: another browser takes over, the view closes, or the stop."""
        self.sender.end()

    @property
    def ended(self) -> bool:
        return self.sender.ended

    @property
    def frames(self) -> int:
        return self.sender.frames

    @property
    def breaks(self) -> int:
        return self.sender.breaks


class Sounds(list):
    """The sounds a page was given by browsers, as the demo's listener gives them: one per connection."""

    def __init__(self) -> None:
        super().__init__()
        self._taken: queue.Queue = queue.Queue()

    def take(self, rate: int, samples: int):
        if (rate, samples) != (RATE, SAMPLES):
            return None
        self.append(Sound(rate, samples))
        self._taken.put(self[-1])
        return self[-1].sender

    def next(self) -> Sound:
        """The sound of the connection a browser has just opened. The WebSocket stands before the server
        has asked the page: this waits, bounded, for the page's own call."""
        return self._taken.get(timeout=EVENT_S)


@pytest.fixture
def sounds(page):
    sounds = Sounds()
    page.on_sound(sounds.take)
    return sounds


def test_a_browsers_sound_arrives_through_the_servers_port_frame_by_frame_and_ends_with_its_connection(server, page, sounds):
    browser = server.socket(server.of(page, SOUND))
    try:
        browser.send_binary(_frame(1))
        # The first frame is read before the second is sent: the server passes each on as it comes.
        sound = sounds.next()
        assert _read(sound)[::2] == (_frame(1), None)  # the samples, and no break before them
        # Frames in pieces, and several in one message: the sound is one run of samples, cut by the reader.
        browser.send_binary(_frame(2)[:100])
        browser.send_binary(_frame(2)[100:] + _frame(3) + _frame(4))
        assert [_read(sound)[::2] for _ in range(3)] == [(_frame(number), None) for number in (2, 3, 4)]
        assert (sound.frames, sound.breaks) == (4, 0) and len(sounds) == 1
    finally:
        browser.close()  # the tab is closed
    assert _read(sound) is None and sound.ended  # the demo's listener learns it: its read returns
    # The server's terminal holds the beginning and the end of the browser's sound: what a browser did
    # is written nowhere else on the kernel's machine (2026-12-16: a microphone that "did not work"
    # had left no line to read). Three messages carried the four frames.
    began = server.output.said(f"A browser's microphone is passed on to the demo page on port {page.port} ")
    assert f"(rate={RATE}&samples={SAMPLES})" in began and page.token not in began
    assert "after 3 messages (WebSocket close 1000 " in server.output.said("A browser's microphone has ended")


def test_when_the_demo_no_longer_reads_a_browsers_sound_the_browser_is_told_and_its_connection_closed(server, page, sounds):
    browser = server.socket(server.of(page, SOUND))
    try:
        browser.send_binary(_frame(1))
        sound = sounds.next()
        assert _read(sound)[0] == _frame(1)
        sound.end()  # as the listener ends it: another browser takes over, or the stop
        assert _closed_with(browser) == (1000, NO_LONGER_READ)
    finally:
        browser.close()
    # The same when the page ends its sounds (the view closed) or is closed itself.
    for ends_its_sounds in (page.end_sounds, page.close):
        browser = server.socket(server.of(page, SOUND))
        try:
            browser.send_binary(_frame(2))
            sound = sounds.next()
            assert _read(sound)[0] == _frame(2)
            ends_its_sounds()
            assert _closed_with(browser) == (1000, NO_LONGER_READ) and sound.ended
        finally:
            browser.close()
    assert len(sounds) == 3


def test_no_sound_is_passed_on_without_the_servers_cookie_from_another_sites_page_or_without_the_pages_token(server, page, sounds):
    address = server.of(page, SOUND)
    # Not signed in, and a page of another site (whose request would carry the cookie): refused before a
    # WebSocket stands, and the page is not asked.
    for refused in (dict(signed_in=False), dict(origin="http://another.example")):
        with pytest.raises(websocket.WebSocketBadStatusException) as error:
            server.socket(address, **refused)
        assert error.value.status_code == 403, refused
    assert sounds == []
    # Signed in, without the page's token; on a port where no page answers; without the frame's size: the
    # WebSocket stands and is closed with what to do.
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        unused = closed.getsockname()[1]
        for nowhere in (server.relay(page.port, "not-the-token", SOUND),
                        server.relay(unused, page.token, SOUND),
                        server.of(page, "sound")):
            browser = server.socket(nowhere)
            assert _closed_with(browser) == (1011, NO_PAGE), nowhere
            browser.close()
    assert sounds == []
    # Each of them is in the server's terminal, without the page's token.
    refused = server.output.said(f"A browser's microphone is refused by the demo page on port {page.port}: 404")
    nobody = server.output.said(f"A browser's microphone finds no demo page on port {unused}: ")
    assert page.token not in refused + nobody and "not-the-token" not in refused + nobody
    # Sound in other frames than the listener's: the page's own refusal, in its words.
    browser = server.socket(server.of(page, "sound?rate=48000&samples=960"))
    assert _closed_with(browser) == (1011, "The demo does not listen for sound of 960 samples at 48000 Hz.")
    browser.close()
    assert sounds == []


def test_a_page_whose_demo_does_not_listen_refuses_a_browsers_sound(server, page):
    browser = server.socket(server.of(page, SOUND))  # nothing was registered with ``on_sound``
    assert _closed_with(browser) == (1011, f"The demo does not listen for sound of {SAMPLES} samples at {RATE} Hz.")
    browser.close()


def test_the_view_hands_a_browsers_sound_to_whoever_listens_for_its_session_and_ends_it_when_it_closes(monkeypatch, server):
    """The page of a view, as the live cell makes it: a browser's sound goes to the session's listener
    (``DemoSession.hear_browser``, set by ``DemoStack.listen``), and "stop" ends it."""
    monkeypatch.setenv(RELAY_ENV, RELAY_ROUTE)
    _, _, session = _session()
    view = DemoView(session).show()
    try:
        address = f"{server.base}/{view.page.relayed}/{SOUND}"
        # Nobody listens yet (the live cell has not called ``stack.listen``): refused.
        browser = server.socket(address)
        assert _closed_with(browser)[0] == 1011
        browser.close()
        heard = Sounds()
        session.hear_browser = heard.take
        browser = server.socket(address)
        try:
            browser.send_binary(_frame(7))
            sound = heard.next()
            assert _read(sound)[0] == _frame(7)
            view.close()  # the "stop" button
            assert _closed_with(browser) == (1000, NO_LONGER_READ) and sound.ended
        finally:
            browser.close()
        # A closed view takes no sound.
        browser = server.socket(address)
        assert _closed_with(browser)[0] == 1011 and len(heard) == 1
        browser.close()
    finally:
        view.close()
        session.close()


# -- a spoken command, from the browser's frames to the cube in the bin ----------------------------------


def test_a_sentence_spoken_into_a_browser_reaches_the_listener_through_the_servers_port_and_its_cube_the_bin(monkeypatch, server):
    """The whole way of a spoken command from another computer, without a model: the recorded voice,
    sent as the live view sends a browser's microphone; the notebooks' server; the page; the listener the
    live cell starts (``DemoStack.listen``), with the real voice detector; the session's pick. Silero
    has to find the speech in what arrives: frames lost or out of order on the way would be no voice."""
    from so101_smolvla_sam3.demo import DemoStack

    monkeypatch.setenv(RELAY_ENV, RELAY_ROUTE)
    _device(monkeypatch)  # this machine's microphone: a stand-in that delivers silence
    _, _, session = _session()
    gemma = HeardGemma()
    stack = DemoStack()
    stack.session, stack.client = session, gemma
    view = DemoView(session).show()  # the live cell's two lines: the view, then the listening
    try:
        assert stack.listen()
        sentence = "put the green cube in the bin"
        pcm, _ = monologue(SyntheticVoice(), [sentence], RATE, tail_s=0.5)
        browser = server.socket(f"{server.base}/{view.page.relayed}/{SOUND}")
        speaker = Speaker(browser.send_binary, pcm, RATE, SAMPLES)
        try:
            # The session's own wait for a command's end: it is asked for one when the listener has
            # found the sentence's end in the sound and "Gemma" has answered.
            assert session.wait_results(1, SPOKEN_S)
            assert session.voice.source == "browser"  # read while the browser sends
        finally:
            speaker.stop()
            browser.close()
        assert speaker.error is None, speaker.error
        assert session.results[0]["cube"] == "green" and session.results[0]["in_bin_at_end"]
        # The picture's transcript had said how to turn the browser's microphone on.
        assert SAYS_LISTENING["browser"] in [text for text, kind in session.transcript if kind == "note"]
        # What "Gemma" was asked about holds the sentence: at least a second of sound (the sentence is
        # 1.5 s), louder than the quiet a stand-in microphone delivers.
        heard = gemma.sounds[0]
        assert len(heard) >= RATE and np.abs(heard - np.mean(heard)).max() > 0.02, (len(heard), np.abs(heard).max())
    finally:
        if stack.listener is not None:
            stack.listener.stop()
        view.close()
        session.close()

