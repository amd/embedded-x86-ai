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
(``_address``), so the view also works in a browser on another computer. No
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
import threading
import time
from html import escape

from so101_smolvla_sam3.bin_layouts import BIN_CUBE_COLORS
from so101_smolvla_sam3.cube_commands import TEMPLATES
from so101_smolvla_sam3.demo import DemoSession
from so101_smolvla_sam3.demo_console import FRAME_SHAPE, SILENT_AFTER_S, compose, jpeg
from so101_smolvla_sam3.demo_page import PIXEL, DemoPage


# The page's one-pixel image as an address that holds its own data. The picture starts as this when the
# page is relayed: its loading runs the script that chooses the picture's address.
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
        """The cell's output: the picture, the text box, "new layout" and "stop", and under them a
        line of example commands."""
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
        self.page.show(jpeg(compose(self.session.snapshot, self.session.transcript, self.session.voice, time.monotonic())))
        display(HTML(self.html()))
        self._thread.start()
        return self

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
        current. A command typed after this is not taken."""
        if self._closing.is_set():
            return
        self._closing.set()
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
