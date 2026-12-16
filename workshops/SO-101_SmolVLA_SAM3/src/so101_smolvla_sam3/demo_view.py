"""The demo in a notebook: one picture, a text box, two buttons, one render thread.

The render thread blocks on the session's ``changed`` event, draws the picture
once and hands it to the session's page (``demo_page.DemoPage``); it never draws
when nothing changed. Drawing is capped at ``fps`` frames a second for the
camera pictures and the voice meter: after a draw the thread waits out the rest
of the frame time before it blocks on the event again (a rate cap, not a wait
for a condition). The two events of a command (the session's ``command
received`` and ``transcript received``) end that pause through the session's
``urgent`` event, so each is on the picture one draw (about 9 ms, measured)
after it happens. A one-shot timer redraws once after the voice meter's silence
time, so "no microphone signal" appears even when nothing else changes.

What the cell shows is an ordinary HTML output: an image whose address is the
page's stream, a text box and two buttons that ask the page for an action, and
under them a line of example commands (``EXAMPLE_COMMANDS``). In a JupyterLab
page of the notebooks' server the output asks that server, which relays the page
(``_address``), so the view also works in a browser on another computer. There
the output also has a button that sends the browser's own microphone to the
demo (``_microphone``): the kernel's machine does not hear a person at another
computer. No
notebook widget is used, so the picture and the controls are still there, and
live, after the notebook was moved into another window (``demo_page`` says why
widgets were not). The cell that shows the view returns at once. So does the
notebook's stop cell: it shows a button (``StopControl``) and stops nothing
until that is pressed, so running every cell in a row leaves the demo running.

A session has one page and one view. Showing a second view of a session, as
running the live cell again does, ends the first one's drawing and goes on with
the same page, so an output shown earlier keeps working.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from html import escape

from so101_smolvla_sam3.bin_layouts import BIN_CUBE_COLORS
from so101_smolvla_sam3.cube_commands import TEMPLATES
from so101_smolvla_sam3.demo import DemoSession
from so101_smolvla_sam3.demo_console import (
    FRAME_SHAPE, MICROPHONE_BUSY, MICROPHONE_IDLE, SILENT_AFTER_S, compose, jpeg,
)
from so101_smolvla_sam3.demo_page import PIXEL, DemoPage
from so101_smolvla_sam3.voice.continuous import FRAME_MS
from so101_smolvla_sam3.voice.settings import load_settings


# The page's one-pixel image as an address that holds its own data. The picture starts as this when the
# page is relayed: its loading runs the script that chooses the picture's address.
logger = logging.getLogger(__name__)

_PIXEL = "data:image/gif;base64," + base64.b64encode(PIXEL).decode("ascii")


def _address(page: DemoPage, path: str) -> str:
    """Script, for an HTML attribute, that gives the address of ``path`` on the page.

    Without a relay that is the page's own address on 127.0.0.1 of the kernel's machine, written out.
    With one (``DemoPage.relayed``) the script chooses where the output is drawn: a JupyterLab page
    carries its server's settings in the element ``jupyter-config-data``, and there the address is
    the relay's on that server, which also a browser on another computer reaches. A page without the
    element is the notebook page of VS Code or Cursor, which gets the page's own address."""
    if page.relayed is None:
        return f"'{page.base}{path}'"
    return (
        f"(function(c){{return c?JSON.parse(c.textContent).baseUrl+'{page.relayed}':'{page.base}'}})"
        f"(document.getElementById('jupyter-config-data'))+'{path}'"
    )


def _asks(page: DemoPage, action: str) -> str:
    """Script for an HTML attribute: ask the page for ``action`` as an image (the one request the
    notebook page's policy lets an output make to a local server). The number makes each ask new."""
    return f"new Image().src={_address(page, f'/do?action={action}&n=')}+Date.now()"


# What the microphone's button does, as the script of its "onclick" (RATE and SAMPLES are replaced by the
# sample rate and the samples per frame; FAILED by the address the page is told a failure at).
#
# One function runs from the press to the sending, step after step, each awaited before the next: the
# browser is asked for the microphone, with its echo cancellation, noise suppression and gain control on;
# an audio context at RATE, so that the browser resamples once, from the device's rate; an audio worklet
# that cuts the sound into frames of SAMPLES 16-bit samples; the microphone connected to it; and last,
# when everything that can fail in the browser stands, the WebSocket to the notebooks' server
# (notebook_server.DemoSoundRelay), on which each frame goes out as one binary message once it is open.
#
# There is one way out, "end": it stops the microphone, closes the audio context and the WebSocket, puts
# the button back and writes the reason beside it. It runs once, whoever calls it first: a second press
# of the button (also while the steps still run: the button is never disabled, and each step looks
# whether the end has come before it goes on), the server's close with its reason, the microphone taken
# away, or an error of any step, which the one "catch" hands to it. Nothing is left half started.
# A failure in the browser is also told to the demo (its page's action "microphone_failed"), which
# writes it into the picture. Both addresses are the relay's on the notebooks' server ("base"): the
# button shows in a JupyterLab page only, whose element "jupyter-config-data" names that server.
#
# Tried in Firefox 161 and Chrome for Testing 158 on 2026-12-16, with their stand-in microphones and
# with a sound device of 48 kHz (tests/test_demo_view_in_firefox.py, ..._in_chromium.py): an audio
# context starts suspended and has to be resumed, and the worklet runs once it is connected on to the
# context's output, to which it writes nothing. The script says "window.URL": in the script of an
# attribute the plain name "URL" is the document's address, a text.
_CAPTURE = "".join(line.strip() for line in """
(async function(b){
if(b._stop){b._stop('');return}
var says=b.nextElementSibling,base,stream,context,socket,ended=false;
var end=function(why){
if(ended)return;
ended=true;b._stop=null;
if(socket&&socket.readyState<2)socket.close(1000);
if(stream)stream.getTracks().forEach(function(t){t.onended=null;t.stop()});
if(context&&context.state!=='closed')context.close();
b.textContent=b.dataset.idle;says.textContent=why||'';
};
b._stop=end;b.textContent=b.dataset.busy;says.textContent='asking the browser for its microphone ...';
try{
base=JSON.parse(document.getElementById('jupyter-config-data').textContent).baseUrl+b.dataset.page;
var AC=window.AudioContext||window.webkitAudioContext;
if(!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&AC&&window.AudioWorkletNode&&window.WebSocket))
throw new Error('this browser offers this page no microphone');
var s=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
if(ended){s.getTracks().forEach(function(t){t.stop()});return}
stream=s;
s.getTracks().forEach(function(t){t.onended=function(){end('The browser has ended the microphone.')}});
context=new AC({sampleRate:RATE});
var cut='registerProcessor("so101-frames",class extends AudioWorkletProcessor{'
+'constructor(){super();this.f=new Int16Array(SAMPLES);this.n=0}'
+'process(i){var c=i[0][0];if(c){for(var k=0;k<c.length;k++){var v=c[k];'
+'this.f[this.n++]=v<-1?-32768:v>1?32767:v*32767;'
+'if(this.n===SAMPLES){this.port.postMessage(this.f.buffer,[this.f.buffer]);this.f=new Int16Array(SAMPLES);this.n=0}}}'
+'return true}})';
await context.audioWorklet.addModule(window.URL.createObjectURL(new Blob([cut],{type:'text/javascript'})));
if(ended)return;
await context.resume();
if(ended)return;
var node=new AudioWorkletNode(context,'so101-frames');
context.createMediaStreamSource(stream).connect(node);
node.connect(context.destination);
says.textContent='connecting to the demo ...';
var u=new window.URL(base+b.dataset.sound,location.href);
u.protocol=u.protocol==='https:'?'wss:':'ws:';
socket=new WebSocket(u.href);
socket.onclose=function(e){end(e.reason||(e.code===1000?'':'The connection to the notebook ended.'))};
socket.onopen=function(){if(!ended)says.textContent=''};
node.port.onmessage=function(m){if(socket.readyState===1)socket.send(m.data)};
}catch(e){
if(ended)return;
var why='The microphone could not be used: '+(e&&e.message?(e.name==='Error'?'':e.name+': ')+e.message:e);
if(base)new Image().src=base+'/do?action=microphone_failed&text='+encodeURIComponent(why)+'&n='+Date.now();
end(why);
}
})(this)
""".splitlines())


def _microphone(page: DemoPage) -> str:
    """The button that sends this browser's microphone to the demo, for an output drawn in a JupyterLab
    page of a server that relays (``page.relayed``); "" without a relay.

    It is hidden until a script has found that the page is JupyterLab's (the element
    ``jupyter-config-data``): the notebook page of VS Code or Cursor may not open the connection the
    sound goes through (``demo_page`` quotes its policy), and there the kernel is not one of the notebooks' server, and the demo listens to the machine
    the kernel runs on (``DemoStack.listen``)."""
    if page.relayed is None:
        return ""
    rate = int(load_settings().listening["sample_rate"])
    samples = rate * FRAME_MS // 1000
    script = escape(_CAPTURE.replace("RATE", str(rate)).replace("SAMPLES", str(samples)), quote=True)
    return (
        f' <img src="{_PIXEL}" style="display:none" '
        "onload=\"if(document.getElementById('jupyter-config-data'))this.nextElementSibling.style.display=''\">"
        '<span style="display:none">'
        f'<button data-so101="microphone" data-page="{page.relayed}" data-sound="/sound?rate={rate}&amp;samples={samples}" '
        f'data-idle="{escape(MICROPHONE_IDLE)}" data-busy="{escape(MICROPHONE_BUSY)}" style="{_BUTTON}" '
        f'onclick="{script}">{escape(MICROPHONE_IDLE)}</button> '
        '<span data-so101="microphone-says" style="opacity:0.8"></span></span>'
    )


# The controls in the editor's own colours (the variables a VS Code or Cursor page defines), with
# values for a page that defines none, such as JupyterLab's.
_BOX = (
    "background:var(--vscode-input-background,#2b2b2b);color:var(--vscode-input-foreground,#e6e6e6);"
    "border:1px solid var(--vscode-input-border,#666);border-radius:4px;padding:4px 8px;font:inherit"
)
_BUTTON = (
    "background:var(--vscode-button-secondaryBackground,#3a3d41);color:var(--vscode-button-secondaryForeground,#e6e6e6);"
    "border:1px solid var(--vscode-input-border,#666);border-radius:4px;padding:4px 12px;font:inherit;cursor:pointer"
)

# The commands the view prints under its controls as examples, one per cube: three of the automated
# test's sentences (cube_commands.TEMPLATES). Each gave its cube typed and in the test's recorded voice,
# on the NPU and on the integrated graphics (TESTING_LEDGER.md, 2026-12-14, the 37 sentences of the
# cube test). The template "next, the ... cube goes into the box" is left out: spoken, it is answered
# "none" there.
EXAMPLE_COMMANDS = tuple(
    TEMPLATES[template].format(colour=colour) for template, colour in ((1, "green"), (2, "red"), (6, "blue"))
)


# What the output shows in the picture's place when the picture does not arrive. Until 2026-12-16 it said
# "The picture is not being served: run the live cell again", also where the picture was served and the
# browser, on another computer, could not reach it: running the cell again does not help there.
NO_PICTURE = (
    "The picture does not reach this page. Run the live cell again. If your browser runs on another computer "
    "than the notebook's kernel, stop JupyterLab and start it again with notebooks/run_notebooks.sh, "
    "which passes the picture on."
)


MOST_OF_A_FAILURE = 200  # characters of a browser's reason that the transcript takes


class DemoView:
    def __init__(self, session: DemoSession, *, fps: float = 10.0, next_seed=None) -> None:
        self.session = session
        self.fps = fps
        self._next_seed = next_seed or (lambda: self.session.seed + 1)
        self._closing = threading.Event()
        self._watchdog: threading.Timer | None = None
        # The session's one page: made by its first view, used by every later one.
        if session.page is None:
            session.page = DemoPage()
        self.page: DemoPage = session.page
        self._thread = threading.Thread(target=self._render, daemon=True, name="demo-render")
        self.frames = 0
        self.drawn = threading.Event()  # set after every draw; a test clears and waits on it

    def html(self) -> str:
        """The cell's output: the picture, the text box, "new layout" and "stop" (in a JupyterLab page
        of a server that relays, also the button for the browser's microphone), and under them a line
        of example commands."""
        page = self.page
        examples = ", ".join(f"&ldquo;{escape(sentence)}&rdquo;" for sentence in EXAMPLE_COMMANDS)
        cubes = f"{', '.join(BIN_CUBE_COLORS[:-1])} or {BIN_CUBE_COLORS[-1]}"
        typed = (
            "if(event.key==='Enter'&&this.value.trim()){"
            f"new Image().src={_address(page, '/do?action=command&text=')}+encodeURIComponent(this.value)+'&n='+Date.now();"
            "this.value=''}"
        )
        if page.relayed is None:
            source = f'src="{page.base}/picture"'
        else:
            # The address is chosen where the output is drawn, so by a script: the picture starts as
            # one pixel, and its loading sets the address once.
            source = f'src="{_PIXEL}" onload="this.onload=null;this.src={_address(page, "/picture")}"'
        return (
            '<div style="font-family:sans-serif">'
            f'<img {source} width="{FRAME_SHAPE[1]}" style="max-width:100%;display:block" '
            f'alt="{NO_PICTURE}">'
            '<div style="margin-top:6px">'
            f'<input type="text" placeholder="type a command, then Enter" style="width:420px;{_BOX}" onkeydown="{typed}"> '
            f'<button style="{_BUTTON}" onclick="{_asks(page, "new_layout")}">new layout</button> '
            f'<button style="{_BUTTON}" onclick="{_asks(page, "stop")}">stop</button>'
            f"{_microphone(page)}"
            "</div>"
            '<div style="margin-top:6px;opacity:0.8">'
            f"Say or type which cube goes into the bin, in your own words. For example: {examples}. "
            f"Name one cube per command: {cubes}."
            "</div></div>"
        )

    def show(self) -> "DemoView":
        from IPython.display import HTML, display

        # One view draws a session: this one takes over from the one before it.
        previous = self.session.view
        if previous is not None and previous is not self:
            previous.close()
        self.session.view = self
        self.page.on("command", self._typed)
        self.page.on("new_layout", lambda _: self._closing.is_set() or self.session.new_layout(self._next_seed()))
        self.page.on("stop", lambda _: self.close())
        # A browser that asks to send its microphone's sound is answered by whoever listens for the
        # session (``DemoStack.listen``); by nobody after this view was closed. A browser that could
        # not start its microphone says why, and the picture's transcript shows it.
        self.page.on_sound(self._browser_sound)
        self.page.on("microphone_failed", self._microphone_failed)
        self.page.show(jpeg(compose(self.session.snapshot, self.session.transcript, self.session.voice, time.monotonic())))
        display(HTML(self.html()))
        self._thread.start()
        return self

    def _browser_sound(self, rate: int, samples: int):
        hear = self.session.hear_browser
        return None if hear is None or self._closing.is_set() else hear(rate, samples)

    def _microphone_failed(self, why: str) -> None:
        why = " ".join(why.split())[:MOST_OF_A_FAILURE]
        if why and not self._closing.is_set():
            logger.warning("the browser's microphone: %s", why)
            self.session.say(f"browser: {why}", "error")

    def _typed(self, text: str) -> None:
        text = text.strip()
        if text and not self._closing.is_set():
            self.session.submit(text)

    def _render(self) -> None:
        session, changed = self.session, self.session.changed
        while not self._closing.is_set():
            changed.wait()  # blocks until something changed or the view closes
            if self._closing.is_set():
                return
            # Cleared before the state is read: an event that arrives from here on is either in
            # this draw or starts the next one at once.
            session.urgent.clear()
            changed.clear()
            began = time.monotonic()
            self.page.show(jpeg(compose(session.snapshot, session.transcript, session.voice, began)))
            self.frames += 1
            self.drawn.set()
            self._arm_watchdog()
            rest = 1.0 / self.fps - (time.monotonic() - began)
            if rest > 0:
                # The frame-rate cap for the camera pictures and the voice meter. A command or
                # its transcript ends it at once: those are drawn when they happen.
                session.urgent.wait(rest)

    def _arm_watchdog(self) -> None:
        """One redraw after the voice meter's silence time, so a stopped microphone shows as such."""
        if self._watchdog is not None:
            self._watchdog.cancel()
        if self.session.voice.available:
            self._watchdog = threading.Timer(SILENT_AFTER_S + 0.1, self.session.changed.set)
            self._watchdog.daemon = True
            self._watchdog.start()

    def close(self) -> None:
        """End the render thread; the session, its page and the stack live on. The picture's last
        frame says that it is stopped: a frame from before (for one, the first, drawn before the
        microphone opened, which reads "no microphone") would otherwise stand there as if it were
        current. A command typed after this is not taken, and a browser that sends its microphone's
        sound is ended: its button goes back, with the reason beside it."""
        if self._closing.is_set():
            return
        self._closing.set()
        self.page.end_sounds()  # a browser that sends its microphone stops: the view it belongs to is closed
        if self._watchdog is not None:
            self._watchdog.cancel()
        self.session.changed.set()  # wakes the render thread so it sees the flag
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5)
        self.page.show(jpeg(compose(
            self.session.snapshot, self.session.transcript, self.session.voice, time.monotonic(), stopped=True,
        )))


class StopControl:
    """A button that stops the demo when it is pressed. Showing it stops nothing.

    The notebook's stop cell shows this instead of stopping: "Run All" runs that cell right after
    the live cell, and a cell that stopped everything ended the demo a second after it began
    (2026-11-23: the picture then stood on its first frame, "no microphone"). ``stop`` does the
    stopping and returns the lines it has to say; it runs once, on the first press. The button is
    an ordinary HTML output that asks the session's page for the action, like the view's controls,
    so it is still there after the notebook was moved into another window.
    """

    def __init__(self, view: DemoView, stop) -> None:
        self._stop = stop
        self._pressing = threading.Lock()
        self.done = False
        self.said = ""  # what the stop reported, once pressed
        self.url = view.page.url("stop_everything")
        self._asks = _asks(view.page, "stop_everything")
        view.page.on("stop_everything", self._pressed)

    def show(self) -> "StopControl":
        from IPython.display import HTML, display

        pressed = self._asks + ";this.disabled=true;this.textContent='stopping everything'"
        display(HTML(f'<button style="{_BUTTON}" onclick="{pressed}">stop everything</button>'))
        return self

    def _pressed(self, _: str = "") -> None:
        with self._pressing:
            if self.done:
                return
            self.done = True
        self.said = "\n".join(self._stop())
