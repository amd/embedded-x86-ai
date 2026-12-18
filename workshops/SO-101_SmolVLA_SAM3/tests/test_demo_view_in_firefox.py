"""The live view in a browser: its picture, its text box and its button in JupyterLab's own page.

The live view failed twice on 2026-12-16 where no test looked, in a browser: the picture did not arrive
(the browser ran on another computer), and the spoken command was not heard (the kernel listened to its
own machine's microphone). The tests of the relay (``test_demo_page_relay``) ask the notebooks' server as
a browser would, but run no script of the output. Here the output's HTML is drawn in the page of a real
JupyterLab, started as ``notebooks/run_notebooks.sh`` starts it, in the machine's Firefox without a
window (``firefox.Firefox``), and its scripts run there: the one that chooses the picture's address, the
text box's, the button's, and the one that sends the browser's microphone, which the picture's first
frame starts and no press.

The browser keeps its own autoplay policy (``firefox``), and no test presses a key or clicks before
the microphone sends: a page that captures a microphone may start an audio context. The tests of a
browser that holds the context back all the same start one of their own (``firefox.HELD_BACK``).

Two defects were found by the first runs of this file and are held by it now: the microphone's script used
the name ``URL``, which in the script of an attribute is the document's address; and Firefox drew a frame
of the picture only when the next one had arrived, so that the last frame never showed.

What is not in these tests: JupyterLab draws no cell here (the test puts the output's HTML into
JupyterLab's page, where the page's address, its cookie and its settings element are the real ones); the
microphone is Firefox's stand-in, a tone of 1000 Hz, and Firefox answers its own permission question;
no model runs (the session is the stand-in of ``test_demo``, and the test reads the browser's sound where
the listener would). The whole notebook with the real models is ``test_demo_notebook``.

Every wait is for an event: the picture's ``load`` in the page, the page's call for a browser's sound,
a read of that sound, the state and the text the page writes into the microphone's line.

Skipped where ``firefox`` or ``geckodriver`` is not installed.
"""

from __future__ import annotations

import queue

import numpy as np
import pytest

import firefox
from so101_smolvla_sam3.demo_console import FRAME_SHAPE
from so101_smolvla_sam3.demo_page import RELAY_ENV, RELAY_ROUTE
from so101_smolvla_sam3.demo_view import (
    EXAMPLE_COMMANDS, MICROPHONE_AGAIN, MICROPHONE_ON, MICROPHONE_WAITS, MOST_OF_A_FAILURE, DemoView,
)
from so101_smolvla_sam3.notebook_server import NO_LONGER_READ
from limits import EVENT_S
from test_browser_sound import RATE, SAMPLES
from test_demo import _session
from test_demo_page_relay import Sounds, _read, jupyterlab

pytestmark = pytest.mark.skipif(firefox.available() is not None, reason=str(firefox.available()))

# Puts the output's HTML into the page, as a cell's output is put there, and answers when the picture
# has loaded at the demo's width (its first loading is the one pixel it starts as). The box lies over
# JupyterLab's own content: JupyterLab's page does not scroll, and what is appended to it is outside
# the window, where a browser clicks nothing.
DRAW = """
const [html, width, done] = arguments;
const box = document.createElement('div');
box.id = 'so101-output';
box.style.cssText = 'position:fixed;top:0;left:0;z-index:99999;background:#111;color:#eee';
box.innerHTML = html;
document.body.appendChild(box);
const picture = box.querySelector('img');
const loaded = () => {
  if (picture.naturalWidth !== width) return;
  picture.removeEventListener('load', loaded);
  done({address: picture.src, height: picture.naturalHeight});
};
picture.addEventListener('load', loaded);
picture.addEventListener('error', () => done({error: picture.src}));
"""
# The picture's next loading, asked for before what causes it and awaited after.
NEXT_FRAME = """
const done = arguments[arguments.length - 1];
const picture = document.querySelector('#so101-output img');
window.so101NextFrame = new Promise(resolve => picture.addEventListener('load', () => resolve(picture.naturalWidth), {once: true}));
done(true);
"""
THAT_FRAME = "const done = arguments[arguments.length - 1]; window.so101NextFrame.then(done);"
# The text of the microphone's line (the element at ``css``) once its state is ``state``: "starting",
# "on" or "off", as ``demo_view._CAPTURE`` writes them.
STATE = """
const [css, state, done] = arguments;
const line = document.querySelector(css);
const look = () => { if (line.dataset.state === state) { done(line.textContent); return true } };
if (!look()) new MutationObserver((_, observer) => look() && observer.disconnect()).observe(line, {attributes: true, childList: true, characterData: true, subtree: true});
"""
# The state of the microphone's line once its text is ``says``.
SAYS = """
const [css, says, done] = arguments;
const line = document.querySelector(css);
const look = () => { if (line.textContent === says) { done(line.dataset.state); return true } };
if (!look()) new MutationObserver((_, observer) => look() && observer.disconnect()).observe(line, {attributes: true, childList: true, characterData: true, subtree: true});
"""
# Whether a start of the microphone has run on this page (it keeps itself in the window from its first line).
STARTED = "arguments[arguments.length - 1](window.so101Microphones !== undefined);"
# Whether the page has had a key or a click, by the browser's own word.
HAD_A_KEY_OR_CLICK = "arguments[arguments.length - 1](navigator.userActivation.hasBeenActive);"
PICTURE = "#so101-output img"
TEXT_BOX = '#so101-output input[type="text"]'
NEW_LAYOUT = "#so101-output button"
MICROPHONE = '#so101-output [data-so101="microphone"]'  # the microphone's line
LATER = '#so101-later [data-so101="microphone"]'  # the same of an output drawn later (``DRAW_LATER``)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with jupyterlab(tmp_path_factory.mktemp("jupyter")) as server:
        yield server


@pytest.fixture(scope="module")
def browser():
    browser = firefox.Firefox()
    yield browser
    browser.close()


@pytest.fixture
def view(monkeypatch):
    """A view of a stand-in session in a kernel whose server relays, as the live cell makes it."""
    monkeypatch.setenv(RELAY_ENV, RELAY_ROUTE)
    _, _, session = _session()
    view = DemoView(session).show()
    try:
        yield view
    finally:
        view.close()
        session.close()


def _draw(browser, view) -> dict:
    return browser.run(DRAW, view.html(), FRAME_SHAPE[1])


def test_in_jupyterlabs_page_the_picture_the_text_box_and_the_button_go_through_the_notebooks_server(server, browser, view):
    typed, pressed = queue.Queue(), queue.Queue()
    view.page.on("command", typed.put)
    view.page.on("new_layout", pressed.put)
    browser.open(f"{server.base}/lab?token={server.token}")  # signs in: the server's cookie is the browser's now
    # The picture: asked for at the server's address, not at the page's own on 127.0.0.1 of the kernel's machine.
    assert _draw(browser, view) == {"address": f"{server.base}/{view.page.relayed}/picture", "height": FRAME_SHAPE[0]}

    browser.type(browser.find(TEXT_BOX), EXAMPLE_COMMANDS[1] + firefox.ENTER)
    assert typed.get(timeout=EVENT_S) == EXAMPLE_COMMANDS[1]
    button = browser.find(NEW_LAYOUT)
    assert browser.text(button) == "new layout"
    browser.click(button)
    assert pressed.get(timeout=EVENT_S) == ""

    # The output has no stop button: ``DemoStack.close`` closes the view (a new start does it to the demo
    # before it), and the view draws one last frame, the one that says it is stopped, and none after it. The browser draws that
    # frame (Firefox drew a frame only once the next had arrived, until 2026-12-16).
    assert browser.run("arguments[arguments.length - 1](document.querySelectorAll('#so101-output button').length);") == 1
    browser.run(NEXT_FRAME)
    shown = view.page.number
    view.close()
    assert browser.run(THAT_FRAME) == FRAME_SHAPE[1]
    assert view.page.number == shown + 1  # the frame the browser drew is that one: no other was shown


def _opened(browser, server) -> None:
    """JupyterLab's page, loaded and signed in. Nothing is pressed on it."""
    browser.open(f"{server.base}/lab?token={server.token}")


def test_drawn_in_jupyterlabs_page_the_view_sends_this_browsers_microphone_with_no_press_until_the_demo_stops_reading(server, browser, view):
    heard = Sounds()
    view.session.hear_browser = heard.take  # where ``DemoStack.listen`` puts its listener
    _opened(browser, server)
    _draw(browser, view)  # nothing of the output is pressed from here on

    sound = heard.next()  # the page was asked for a sound in the listener's frames: 320 samples at 16 kHz
    assert (sound.rate, sound.samples) == (RATE, SAMPLES)
    frames = [_read(sound) for _ in range(50)]  # one second
    assert all(len(frame.pcm) == SAMPLES * 2 for frame in frames)
    times = [frame.time for frame in frames]
    assert all(later > earlier for earlier, later in zip(times, times[1:]))
    samples = np.frombuffer(b"".join(frame.pcm for frame in frames), "<i2") / 32768.0
    # Firefox's stand-in microphone is a tone of 1000 Hz. It arrives as that: the samples are the
    # browser's, whole and in order, at the rate the listener reads (16000 samples are one second, so
    # the spectrum's lines are 1 Hz apart; sound left at the device's 48 kHz would stand at 3000 Hz).
    assert abs(int(np.argmax(np.abs(np.fft.rfft(samples)))) - 1000) <= 5
    assert 0.02 < np.abs(samples).max() < 0.5
    assert browser.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
    assert browser.run(HAD_A_KEY_OR_CLICK) is False  # the sound came with no key and no click on the page

    view.close()  # the demo no longer reads it: the browser is told, and stops capturing
    assert browser.run(STATE, MICROPHONE, "off") == NO_LONGER_READ
    assert sound.ended and len(heard) == 1  # and nothing has started again by itself


@pytest.mark.parametrize("act", ["click", "key"])
def test_where_a_browser_holds_the_sound_back_the_line_says_what_it_waits_for_and_the_next_key_or_click_starts_it(server, view, act):
    """A browser that gives the page no audio context until it has had a key or a click, although the
    page captures a microphone: here Firefox with a stand-in microphone that it does not count as a
    capture. The browser's ``resume()`` stays unanswered there; the line says what is waited for."""
    heard = Sounds()
    view.session.hear_browser = heard.take
    fresh = firefox.Firefox(preferences=firefox.HELD_BACK)
    try:
        fresh.open(f"{server.base}/lab?token={server.token}")
        assert fresh.run(HAD_A_KEY_OR_CLICK) is False
        _draw(fresh, view)
        assert fresh.run(SAYS, MICROPHONE, MICROPHONE_WAITS) == "starting"
        assert len(heard) == 0  # where the line says so, the demo has been asked for no sender
        box = fresh.find(TEXT_BOX)  # the user clicks into the text box, or types there
        fresh.click(box) if act == "click" else fresh.type(box, "p")
        sound = heard.next()
        assert _read(sound) is not None and fresh.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
        assert len(heard) == 1
    finally:
        fresh.close()


# Draws the live view's output a second time on the page, as running the live cell again does, in a box
# of its own ("so101-later"), and answers when its picture's first frame has loaded. The answer is given
# by a listener that was added after the picture's own "onload", so it runs after it: the later output's
# start of the microphone has then run as far as it goes without waiting.
LATER_BOX = """
const drawLater = (html, width) => new Promise((resolve) => {
  const box = document.createElement('div');
  box.id = 'so101-later';
  box.style.cssText = 'position:fixed;top:0;left:0;z-index:99999;background:#111;color:#eee';
  box.innerHTML = html;
  document.body.appendChild(box);
  const picture = box.querySelector('img');
  const loaded = () => {
    if (picture.naturalWidth !== width) return;
    picture.removeEventListener('load', loaded);
    resolve();
  };
  picture.addEventListener('load', loaded);
});
"""
DRAW_LATER = LATER_BOX + "const [html, width, done] = arguments; drawLater(html, width).then(() => done(true));"

# The steps of the microphone's start that the browser answers later (demo_view._CAPTURE awaits each)
# and that come before its connection to the demo.
STEPS = ("getUserMedia", "addModule")

# Draws the output, and draws it a second time while the first one's step named in the first argument is
# under way: inside the step's call, when the browser has taken the request and has not answered it. The
# step is answered to the first start when the later output's start has run, so the first one finds its
# end there, whichever of the two the browser would have finished first.
# The script's answer is the first start's state at one fixed point: when the step has ended and the
# start, which waited for it, has run on from it as far as it goes without waiting again. That point is
# the browser's next task after the step's answer: a browser runs everything an answered promise
# continues (the start's next lines) before it takes its next task, here a message the script posts to
# itself. Nothing of it depends on a time. "tracks" are the states of the microphone's tracks the browser handed the
# first start, "sockets" the number of WebSockets the page has opened (kept in window.so101Test for
# SOCKETS), and "reports" the number of requests the page has made with an image, which is how a start
# tells the demo of a failure.
A_LATER_OUTPUT_DURING = LATER_BOX + """
const [step, html, width, done] = arguments;
const page = window.so101Test = {sockets: 0, reports: 0, streams: []};
let calls = 0, drawn = false;
const during = (owner, name) => {
  const original = owner[name].bind(owner);
  owner[name] = (...given) => {
    const result = original(...given);
    if (name === 'getUserMedia') { const call = calls++; result.then((stream) => { page.streams[call] = stream }, () => {}); }
    if (name !== step || drawn) return result;
    drawn = true;
    const later = drawLater(html, width);
    const held = Promise.all([result, later]).then(([value]) => value);
    const line = document.querySelector('#so101-output [data-so101="microphone"]');
    const answer = () => done({
      state: line.dataset.state, says: line.textContent, reports: page.reports,
      tracks: page.streams[0].getTracks().map((track) => track.readyState)});
    const next = new MessageChannel();
    next.port1.onmessage = answer;
    const post = () => next.port2.postMessage(0);
    held.then(post, post);
    return held;
  };
};
during(navigator.mediaDevices, 'getUserMedia');
const Context = window.AudioContext;
window.AudioContext = function (how) {
  const context = new Context(how);
  during(context.audioWorklet, 'addModule');
  return context;
};
const Socket = window.WebSocket;
window.WebSocket = function (address) { page.sockets += 1; return new Socket(address) };
const Picture = window.Image;
window.Image = function () { page.reports += 1; return new Picture() };
const box = document.createElement('div');
box.id = 'so101-output';
box.style.cssText = 'position:fixed;top:0;left:0;z-index:99999;background:#111;color:#eee';
box.innerHTML = html;
document.body.appendChild(box);
"""
SOCKETS = "arguments[arguments.length - 1](window.so101Test.sockets);"
# What a start is left with that a later output has ended: its line says it is off and gives no reason
# (the later output's line speaks now), the microphone it was handed is given back to the browser, and
# no failure was told to the demo (a step that ends because a later output took over is no failure).
ENDED_WHOLE = {"state": "off", "says": "", "tracks": ["ended"], "reports": 0}


@pytest.mark.parametrize("step", STEPS)
def test_an_output_drawn_while_an_earlier_one_still_starts_the_microphone_ends_that_start_and_sends_alone(server, browser, view, step):
    """The live cell run again, or the same output drawn twice: one output holds the microphone of a
    window, the one drawn last. The earlier start ends there, whichever of its steps it was in, and
    leaves nothing behind that would send."""
    heard = Sounds()
    view.session.hear_browser = heard.take
    _opened(browser, server)
    assert browser.run(A_LATER_OUTPUT_DURING, step, view.html(), FRAME_SHAPE[1]) == ENDED_WHOLE
    sound = heard.next()
    assert _read(sound) is not None and browser.run(STATE, LATER, "on") == MICROPHONE_ON
    assert browser.run(SOCKETS) == 1 and len(heard) == 1  # the page opened one connection, the later output's


def test_an_output_drawn_while_an_earlier_one_sends_takes_the_microphone_over(server, browser, view):
    heard = Sounds()
    view.session.hear_browser = heard.take
    _opened(browser, server)
    _draw(browser, view)
    first = heard.next()
    assert _read(first) is not None and browser.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
    browser.run(DRAW_LATER, view.html(), FRAME_SHAPE[1])
    # The earlier one was ended on the page before the later one's first step: its line gives no reason.
    assert browser.run(STATE, MICROPHONE, "off") == ""
    second = heard.next()
    assert first.ends(), "the earlier output still sends"  # one wait for the sender's own end
    assert _read(second) is not None and browser.run(STATE, LATER, "on") == MICROPHONE_ON
    assert len(heard) == 2


# Keeps the microphone the browser hands the page (in window.so101Streams), before the output is drawn.
KEEP_STREAMS = """
const done = arguments[arguments.length - 1];
const streams = window.so101Streams = [];
const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
navigator.mediaDevices.getUserMedia = (...given) => original(...given).then((stream) => { streams.push(stream); return stream });
done(true);
"""
# Tells the page that the browser has ended the microphone's track, as the browser does with the event
# "ended" (W3C "Media Capture and Streams", "MediaStreamTrack": a track ends when the user takes the
# permission back or the device is gone), and hands back the tracks' states after the page's answer.
THE_BROWSER_ENDS_IT = """
const done = arguments[arguments.length - 1];
const tracks = window.so101Streams.flatMap((stream) => stream.getTracks());
tracks.forEach((track) => track.dispatchEvent(new Event('ended')));
done(tracks.map((track) => track.readyState));
"""


def test_when_the_browser_ends_the_microphone_the_sending_ends_and_the_line_says_what_turns_it_on_again(server, browser, view):
    """The live view has no control for the microphone: its user turns it off with the browser's own
    (the microphone symbol in the address bar), and the browser then ends the page's track. The test
    cannot press that symbol; it gives the track the browser's event."""
    heard = Sounds()
    view.session.hear_browser = heard.take
    _opened(browser, server)
    browser.run(KEEP_STREAMS)
    _draw(browser, view)
    sound = heard.next()
    assert _read(sound) is not None and browser.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
    assert browser.run(THE_BROWSER_ENDS_IT) == ["ended"]  # the page gave the microphone back to the browser
    assert browser.run(STATE, MICROPHONE, "off") == "The browser has ended the microphone. " + MICROPHONE_AGAIN
    assert sound.ends(), "the browser still sends"  # one wait for the sender's own end
    assert len(heard) == 1  # and nothing has started again by itself


def test_a_browser_that_may_not_use_its_microphone_says_why_under_the_picture_and_in_the_picture(server, view):
    """The user answered the browser's question with "no", or the browser has no microphone. Nothing
    is sent; the reason stands in the microphone's line with what turns it on again, and the demo is
    told it, so that it is in the picture's transcript too (a browser's failure is otherwise written
    nowhere on the kernel's side)."""
    told: queue.Queue = queue.Queue()
    heard = Sounds()
    view.session.hear_browser = heard.take
    takes = view._microphone_failed
    view.page.on("microphone_failed", lambda why: (takes(why), told.put(why)))
    refusing = firefox.Firefox(preferences=firefox.NO_MICROPHONE)
    try:
        refusing.open(f"{server.base}/lab?token={server.token}")
        _draw(refusing, view)
        said = refusing.run(STATE, MICROPHONE, "off")
        assert said.startswith("The microphone could not be used: NotAllowedError") and said.endswith(" " + MICROPHONE_AGAIN), said
        why = said[:-len(" " + MICROPHONE_AGAIN)]
        assert told.get(timeout=EVENT_S) == why  # one bounded wait for the page's own report
        assert (f"browser: {why}"[:len("browser: ") + MOST_OF_A_FAILURE], "error") in view.session.transcript
        assert heard == []  # the page was asked for no sound
    finally:
        refusing.close()


def test_a_browser_whose_sound_nobody_reads_is_told_so_under_the_picture(server, browser, view):
    """The live cell's listener is not there (``stack.listen`` was not called, or the stack was stopped)."""
    _opened(browser, server)
    _draw(browser, view)
    assert browser.run(STATE, MICROPHONE, "off") == f"The demo does not listen for sound of {SAMPLES} samples at {RATE} Hz."


def test_an_output_whose_demo_is_gone_asks_for_no_microphone(server, browser, view):
    """An output that was saved with the notebook and is drawn when the notebook is opened again: its
    picture does not arrive, and the browser is not asked for a microphone no demo would hear."""
    html = view.html()
    view.page.close()
    _opened(browser, server)
    assert browser.run(DRAW, html, FRAME_SHAPE[1]) == {"error": f"{server.base}/{view.page.relayed}/picture"}
    assert browser.run(STARTED) is False and browser.text(browser.find(MICROPHONE)) == ""


def test_in_a_page_that_is_not_jupyterlabs_the_picture_comes_from_the_kernels_machine_and_no_microphone_is_asked_for(browser, view):
    """The notebook page of VS Code or Cursor, which has no element with JupyterLab's settings: the
    output asks the page on 127.0.0.1 of the kernel's machine, as before, and starts no microphone."""
    browser.open("data:text/html,<body></body>")
    assert _draw(browser, view) == {"address": f"{view.page.base}/picture", "height": FRAME_SHAPE[0]}
    assert browser.run(STARTED) is False and browser.text(browser.find(MICROPHONE)) == ""
