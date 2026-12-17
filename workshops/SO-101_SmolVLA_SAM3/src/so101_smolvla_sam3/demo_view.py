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

What the cell shows is the picture, a text box, two buttons and under them a
line of example commands (``EXAMPLE_COMMANDS``), in one of two ways.

In JupyterLab it is an ordinary HTML output (``DemoView.html``): an image whose
address is the page's stream, and a text box and two buttons that ask the page
for an action. In a JupyterLab page of the notebooks' server the output asks
that server, which relays the page (``_address``), so the view also works in a
browser on another computer. There the output also sends the browser's own
microphone to the demo, from the moment the picture has arrived and without a
press (``_CAPTURE``): the kernel's machine does not hear a person at another
computer.

In a kernel that VS Code or Cursor started (``demo_page.by_kernel_connection``)
it is notebook widgets (``DemoView.widgets``): they reach their page over the
kernel's own connection, which is the way the editor's makers give, and so
also where the editor's window is on another computer than the kernel
(``demo_page`` quotes them, and says what the editor's page does with an
address on 127.0.0.1). Each picture goes to the image widget when it is drawn
(``_put``); the text box and the buttons call what the page's actions call.
They call it on the kernel's main thread: a command typed while a cell runs is
taken when that cell has ended, and the picture goes on meanwhile. After the
notebook was moved into another window the widgets are gone there, and the
live cell and the stop cell are run again.

The cell that shows the view returns at once. So does the notebook's stop cell:
it shows a button (``StopControl``) and stops nothing until that is pressed, so
running every cell in a row leaves the demo running.

A session has one page and one view. Showing a second view of a session, as
running the live cell again does, ends the first one's drawing and goes on with
the same page, so an HTML output shown earlier keeps working.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from html import escape

from so101_smolvla_sam3.bin_layouts import BIN_CUBE_COLORS
from so101_smolvla_sam3.cube_commands import TEMPLATES
from so101_smolvla_sam3.demo import DemoSession
from so101_smolvla_sam3.demo_console import FRAME_SHAPE, SILENT_AFTER_S, compose, jpeg
from so101_smolvla_sam3.demo_page import PIXEL, DemoPage, by_kernel_connection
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
    element is not JupyterLab's (the notebook opened in an editor, with this output saved in it), and
    gets the page's own address."""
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


# What the line under the picture says of the browser's microphone (``_microphone``), step by step.
MICROPHONE_ASKS = "Asking the browser for its microphone: allow it when the browser asks."
MICROPHONE_WAITS = "The browser holds the microphone's sound back until you press a key or click on this page."
MICROPHONE_CONNECTS = "Connecting the microphone to the demo ..."
MICROPHONE_ON = "This browser's microphone is sent to the demo."
# What it adds to an end that came from the browser (the microphone refused, or taken away there).
MICROPHONE_AGAIN = "To turn the microphone on, run this cell again."

# What sends the browser's microphone to the demo, as a script that is called with the line under the
# picture (RATE and SAMPLES are replaced by the sample rate and the samples per frame, the names SAYS_...
# by the texts above). Nothing is pressed for it: the picture's first frame from the demo calls it, in a
# JupyterLab page (``DemoView.html``).
#
# This is the order the browsers' makers give for it, and it needs no key and no click:
# - ``getUserMedia`` first. The specification asks for no press (W3C "Media Capture and Streams",
#   getUserMedia: the document is fully active and in view); the browser asks its user once whether
#   this page may use the microphone, and that answer is the user's word.
# - The audio context after it. A browser holds an audio context back on a page that has had no key
#   or click (W3C "Web Audio API", "allowed to start"), but not on a page that captures a microphone:
#   Chrome, "while there is an active capture session, autoplay will be allowed" ("Web Audio, Autoplay
#   Policy and Games", developer.chrome.com); Firefox allows a page that is "actively capturing"
#   (dom/media/autoplay/AutoplayPolicy.cpp); WebKit has the same rule in its source and was not measured
#   (shouldDocumentAllowWebAudioToAutoPlay, Source/WebCore/Modules/webaudio/AudioContext.cpp).
# - An audio worklet for the samples: the one way to them that Chromium, Firefox and WebKit all have
#   (web.dev, "How to process audio from the user's microphone").
# Measured on 2026-12-16 on a page with no key and no click: with a device of the machine's sound
# server the context runs at once in Chrome for Testing 158 and in Firefox 161
# (tests/test_browser_microphone_device.py).
#
# A browser that holds the context back all the same leaves ``resume()`` unanswered (the Web Audio
# text, "pending resume promises"). The script asks the browser whether it does (``getAutoplayPolicy``
# where the browser has it, MDN's "Autoplay guide"; else the context's state, as Chrome's "Autoplay
# policy" says), writes it into the line, and resumes at the next key or click anywhere on the page
# ("wake"), which is what Chromium's page on autoplay gives for it. Firefox does so with its stand-in
# microphone, which it does not count as a capture (tests/test_demo_view_in_firefox.py uses that).
#
# One function runs from the start to the sending, step after step, each awaited before the next: the
# browser is asked for the microphone, with its echo cancellation, noise suppression and gain control on;
# an audio context at RATE, so that the browser resamples once, from the device's rate; an audio worklet
# that cuts the sound into frames of SAMPLES 16-bit samples; the context running; the microphone
# connected to the worklet; and last, when everything that can fail in the browser stands, the WebSocket
# to the notebooks' server (notebook_server.DemoSoundRelay), on which each frame goes out as one binary
# message once it is open.
#
# There is one way out, "end": it stops the microphone, closes the audio context and the WebSocket, and
# writes the reason into the line. It runs once, whoever calls it first: the server's close with its
# reason (the view was stopped, or another browser sends now), the microphone taken away in the browser,
# an error of any step, which the one "catch" hands to it, or a later output of the same demo in this
# window. Each step looks whether the end has come before it goes on. Nothing is left half started, and
# nothing starts again by itself.
#
# One output at a time holds the microphone of a window for a demo: the one drawn last, as the view
# drawn last is the session's (``DemoView.show``). It is kept in the window ("so101Microphones", by the
# demo's page), and a start ends the one before it there before its own first step, in one piece of
# script that nothing can run between. Across browsers the demo's microphone decides the same way
# (``voice.microphone.BrowserMicrophone.sender``): the one that came last sends.
#
# A failure in the browser is also told to the demo (its page's action "microphone_failed"), which
# writes it into the picture. Both addresses are the relay's on the notebooks' server ("base").
# The worklet runs once it is connected on to the context's output, to which it writes nothing. The
# script says "window.URL": in the script of an attribute the plain name "URL" is the document's
# address, a text.
_CAPTURE = "".join(line.strip() for line in """
(async function(says){
var all=window.so101Microphones||(window.so101Microphones={}),key=says.dataset.page;
var base,stream,context,socket,ended=false;
var tell=function(state,text){says.dataset.state=state;says.textContent=text};
var wake=function(){if(context&&context.state==='suspended')context.resume().catch(function(){})};
var waits=function(how){['pointerdown','keydown'].forEach(function(name){window[how](name,wake,true)})};
var end=function(why,again){
if(ended)return;
ended=true;
if(all[key]===end)delete all[key];
waits('removeEventListener');
if(socket&&socket.readyState<2)socket.close(1000);
if(stream)stream.getTracks().forEach(function(t){t.onended=null;t.stop()});
if(context&&context.state!=='closed')context.close();
tell('off',why?why+(again?' '+SAYS_AGAIN:''):'');
};
if(all[key])all[key]('');
all[key]=end;
tell('starting',SAYS_ASKS);
try{
base=JSON.parse(document.getElementById('jupyter-config-data').textContent).baseUrl+key;
var AC=window.AudioContext||window.webkitAudioContext;
if(!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&AC&&window.AudioWorkletNode&&window.WebSocket))
throw new Error('this browser offers this page no microphone');
var s=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
if(ended){s.getTracks().forEach(function(t){t.stop()});return}
stream=s;
s.getTracks().forEach(function(t){t.onended=function(){end('The browser has ended the microphone.',true)}});
context=new AC({sampleRate:RATE});
var cut='registerProcessor("so101-frames",class extends AudioWorkletProcessor{'
+'constructor(){super();this.f=new Int16Array(SAMPLES);this.n=0}'
+'process(i){var c=i[0][0];if(c){for(var k=0;k<c.length;k++){var v=c[k];'
+'this.f[this.n++]=v<-1?-32768:v>1?32767:v*32767;'
+'if(this.n===SAMPLES){this.port.postMessage(this.f.buffer,[this.f.buffer]);this.f=new Int16Array(SAMPLES);this.n=0}}}'
+'return true}})';
await context.audioWorklet.addModule(window.URL.createObjectURL(new Blob([cut],{type:'text/javascript'})));
if(ended)return;
wake();
if(navigator.getAutoplayPolicy?navigator.getAutoplayPolicy(context)==='disallowed':context.state==='suspended')
tell('starting',SAYS_WAITS);
if(context.state!=='running'){
await new Promise(function(runs){
context.onstatechange=function(){if(context.state!=='suspended')runs()};
waits('addEventListener');
});
waits('removeEventListener');
if(ended)return;
}
var node=new AudioWorkletNode(context,'so101-frames');
context.createMediaStreamSource(stream).connect(node);
node.connect(context.destination);
tell('starting',SAYS_CONNECTS);
var u=new window.URL(base+says.dataset.sound,location.href);
u.protocol=u.protocol==='https:'?'wss:':'ws:';
socket=new WebSocket(u.href);
socket.onclose=function(e){end(e.reason||(e.code===1000?'':'The connection to the notebook ended.'))};
socket.onopen=function(){if(!ended)tell('on',SAYS_ON)};
node.port.onmessage=function(m){if(socket.readyState===1)socket.send(m.data)};
}catch(e){
if(ended)return;
var why='The microphone could not be used: '+(e&&e.message?(e.name==='Error'?'':e.name+': ')+e.message:e);
if(base)new Image().src=base+'/do?action=microphone_failed&text='+encodeURIComponent(why)+'&n='+Date.now();
end(why,true);
}
})
""".splitlines())


def _capture() -> str:
    """``_CAPTURE`` with its rate, its frame and its texts: a function of the line it writes into."""
    rate = int(load_settings().listening["sample_rate"])
    script = _CAPTURE.replace("RATE", str(rate)).replace("SAMPLES", str(rate * FRAME_MS // 1000))
    for name, text in (("SAYS_ASKS", MICROPHONE_ASKS), ("SAYS_WAITS", MICROPHONE_WAITS), ("SAYS_CONNECTS", MICROPHONE_CONNECTS),
                       ("SAYS_ON", MICROPHONE_ON), ("SAYS_AGAIN", MICROPHONE_AGAIN)):
        script = script.replace(name, json.dumps(text))
    return script


def _microphone(page: DemoPage) -> str:
    """The line that says what the browser's microphone does, for an output drawn in a JupyterLab page
    of a server that relays (``page.relayed``); "" without a relay. It holds what ``_CAPTURE`` asks the
    server for, and its ``data-state`` is "starting", "on" or "off".

    Without a relay nothing passes a browser's sound on, and the demo listens to the machine the kernel
    runs on (``DemoStack.listen``). That holds for a kernel of VS Code or Cursor too, whose view is
    widgets (``DemoView.widgets``): the editor's page may not open the connection the sound goes
    through (``demo_page`` quotes its policy)."""
    if page.relayed is None:
        return ""
    rate = int(load_settings().listening["sample_rate"])
    return (
        f' <span data-so101="microphone" data-page="{page.relayed}" '
        f'data-sound="/sound?rate={rate}&amp;samples={rate * FRAME_MS // 1000}" style="opacity:0.8"></span>'
    )


def _first_frame(page: DemoPage) -> str:
    """Script, for the picture's "onload": what its next loading does, the first frame from the demo.
    In a JupyterLab page that starts the browser's microphone, once. A picture that does not arrive
    (the demo is gone, as for an output that was saved with the notebook) starts nothing."""
    return (
        "function(){this.onload=null;if(document.getElementById('jupyter-config-data'))"
        f"{_capture()}(this.parentElement.querySelector('[data-so101=microphone]'))}}"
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


def _examples() -> str:
    """The line under the controls, as HTML: what to say or type, with the example commands."""
    examples = ", ".join(f"&ldquo;{escape(sentence)}&rdquo;" for sentence in EXAMPLE_COMMANDS)
    cubes = f"{', '.join(BIN_CUBE_COLORS[:-1])} or {BIN_CUBE_COLORS[-1]}"
    return (
        f"Say or type which cube goes into the bin, in your own words. For example: {examples}. "
        f"Name one cube per command: {cubes}."
    )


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
        self.picture = None  # the image widget, where the cell shows widgets (``widgets``)

    def html(self) -> str:
        """The cell's output: the picture, the text box, "new layout" and "stop" (in a JupyterLab page
        of a server that relays, also the line of the browser's microphone, which the picture's first
        frame starts), and under them a line of example commands."""
        page = self.page
        typed = (
            "if(event.key==='Enter'&&this.value.trim()){"
            f"new Image().src={_address(page, '/do?action=command&text=')}+encodeURIComponent(this.value)+'&n='+Date.now();"
            "this.value=''}"
        )
        if page.relayed is None:
            source = f'src="{page.base}/picture"'
        else:
            # The address is chosen where the output is drawn, so by a script: the picture starts as
            # one pixel, and its loading sets the address once. The loading after it is the demo's
            # first frame.
            first = escape(_first_frame(page), quote=True)
            source = f'src="{_PIXEL}" onload="this.onload={first};this.src={_address(page, "/picture")}"'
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
            f'<div style="margin-top:6px;opacity:0.8">{_examples()}</div></div>'
        )

    def widgets(self, new_layout, stop):
        """The cell's output in a kernel that VS Code or Cursor started: the same picture, text box,
        "new layout", "stop" and line of example commands as notebook widgets, which reach their page
        over the kernel's own connection (``demo_page`` says why). ``new_layout`` and ``stop`` are what
        the page's actions of those names call.

        The text box sends its text when Enter is pressed or the box is left, which is how the widget
        tells a finished text from one being typed; the text is taken as a command and the box emptied."""
        import ipywidgets

        self.picture = ipywidgets.Image(format="jpeg", layout=ipywidgets.Layout(width=f"{FRAME_SHAPE[1]}px", max_width="100%"))
        box = ipywidgets.Text(placeholder="type a command, then Enter", continuous_update=False,
                              layout=ipywidgets.Layout(width="420px"))

        def typed(change) -> None:
            if change["new"]:
                self._typed(change["new"])
                box.value = ""

        box.observe(typed, names="value")
        buttons = []
        for name, call in (("new layout", new_layout), ("stop", stop)):
            buttons.append(ipywidgets.Button(description=name))
            buttons[-1].on_click(call)
        return ipywidgets.VBox([
            self.picture,
            ipywidgets.HBox([box, *buttons]),
            ipywidgets.HTML(f'<div style="opacity:0.8">{_examples()}</div>'),
        ])

    def show(self) -> "DemoView":
        from IPython.display import HTML, display

        # One view draws a session: this one takes over from the one before it.
        previous = self.session.view
        if previous is not None and previous is not self:
            previous.close()
        self.session.view = self

        def new_layout(_) -> None:
            if not self._closing.is_set():
                self.session.new_layout(self._next_seed())

        def stop(_) -> None:
            self.close()

        self.page.on("command", self._typed)
        self.page.on("new_layout", new_layout)
        self.page.on("stop", stop)
        # A browser that asks to send its microphone's sound is answered by whoever listens for the
        # session (``DemoStack.listen``); by nobody after this view was closed. A browser that could
        # not start its microphone says why, and the picture's transcript shows it.
        self.page.on_sound(self._browser_sound)
        self.page.on("microphone_failed", self._microphone_failed)
        # A kernel that VS Code or Cursor started shows widgets: its page reaches the kernel over the
        # kernel's connection and, with the editor on another computer, not at this page's address.
        shown = self.widgets(new_layout, stop) if by_kernel_connection() else HTML(self.html())
        self._put(jpeg(compose(self.session.snapshot, self.session.transcript, self.session.voice, time.monotonic())))
        display(shown)
        self._thread.start()
        return self

    def _put(self, picture: bytes) -> None:
        """The newest picture: to the page, and to the image widget where the cell shows widgets."""
        self.page.show(picture)
        if self.picture is not None:
            self.picture.value = picture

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
            self._put(jpeg(compose(session.snapshot, session.transcript, session.voice, began)))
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
        sound is ended: its line under the picture says why."""
        if self._closing.is_set():
            return
        self._closing.set()
        self.page.end_sounds()  # a browser that sends its microphone stops: the view it belongs to is closed
        if self._watchdog is not None:
            self._watchdog.cancel()
        self.session.changed.set()  # wakes the render thread so it sees the flag
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5)
        self._put(jpeg(compose(
            self.session.snapshot, self.session.transcript, self.session.voice, time.monotonic(), stopped=True,
        )))


class StopControl:
    """A button that stops the demo when it is pressed. Showing it stops nothing.

    The notebook's stop cell shows this instead of stopping: "Run All" runs that cell right after
    the live cell, and a cell that stopped everything ended the demo a second after it began
    (2026-11-23: the picture then stood on its first frame, "no microphone"). ``stop`` does the
    stopping and returns the lines it has to say; it runs once, on the first press. The button is
    shown the way the view is: an ordinary HTML output that asks the session's page for the action,
    or, in a kernel that VS Code or Cursor started, a notebook widget (``DemoView.widgets``).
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

        if by_kernel_connection():
            import ipywidgets

            button = ipywidgets.Button(description="stop everything")

            def pressed(_) -> None:
                button.disabled, button.description = True, "stopping everything"
                self._pressed()

            button.on_click(pressed)
            display(button)
            return self
        pressed = self._asks + ";this.disabled=true;this.textContent='stopping everything'"
        display(HTML(f'<button style="{_BUTTON}" onclick="{pressed}">stop everything</button>'))
        return self

    def _pressed(self, _: str = "") -> None:
        with self._pressing:
            if self.done:
                return
            self.done = True
        self.said = "\n".join(self._stop())
