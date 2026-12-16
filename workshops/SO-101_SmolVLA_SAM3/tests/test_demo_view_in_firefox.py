"""The live view in a browser: its picture, its text box and its buttons in JupyterLab's own page.

The live view failed twice on 2026-12-16 where no test looked, in a browser: the picture did not arrive
(the browser ran on another computer), and the spoken command was not heard (the kernel listened to its
own machine's microphone). The tests of the relay (``test_demo_page_relay``) ask the notebooks' server as
a browser would, but run no script of the output. Here the output's HTML is drawn in the page of a real
JupyterLab, started as ``notebooks/run_notebooks.sh`` starts it, in the machine's Firefox without a
window (``firefox.Firefox``), and its scripts run there: the one that chooses the picture's address, the
text box's, the buttons', and the one that sends the browser's microphone.

Two defects were found by the first runs of this file and are held by it now: the button's script used
the name ``URL``, which in the script of an attribute is the document's address; and Firefox drew a frame
of the picture only when the next one had arrived, so that the last frame never showed.

What is not in these tests: JupyterLab draws no cell here (the test puts the output's HTML into
JupyterLab's page, where the page's address, its cookie and its settings element are the real ones); the
microphone is Firefox's stand-in, a tone of 1000 Hz, and Firefox answers its own permission question;
no model runs (the session is the stand-in of ``test_demo``, and the test reads the browser's sound where
the listener would). The whole notebook with the real models is ``test_demo_notebook``.

Every wait is for an event: the picture's ``load`` in the page, the page's call for a browser's sound,
a read of that sound, the text the page writes beside the button.

Skipped where ``firefox`` or ``geckodriver`` is not installed.
"""

from __future__ import annotations

import queue

import numpy as np
import pytest

import firefox
from so101_smolvla_sam3.demo_console import FRAME_SHAPE
from so101_smolvla_sam3.demo_page import RELAY_ENV, RELAY_ROUTE
from so101_smolvla_sam3.demo_view import EXAMPLE_COMMANDS, MICROPHONE_BUSY, MICROPHONE_IDLE, MOST_OF_A_FAILURE, DemoView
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
# What stands beside the microphone's button, once something stands there.
SAYS = """
const done = arguments[arguments.length - 1];
const says = document.querySelector('#so101-output [data-so101="microphone-says"]');
if (says.textContent) done(says.textContent);
else new MutationObserver(() => says.textContent && done(says.textContent)).observe(says, {childList: true, characterData: true, subtree: true});
"""
# The same once the button is back at its idle text: what the start said on its way is not the end's reason.
SAYS_AT_THE_END = """
const done = arguments[arguments.length - 1];
const button = document.querySelector('#so101-output button[data-so101="microphone"]');
const says = button.nextElementSibling;
const look = () => { if (button.textContent === button.dataset.idle && says.textContent) { done(says.textContent); return true } };
if (!look()) new MutationObserver((_, observer) => look() && observer.disconnect()).observe(button.parentElement, {childList: true, characterData: true, subtree: true});
"""
PICTURE = "#so101-output img"
TEXT_BOX = '#so101-output input[type="text"]'
NEW_LAYOUT = "#so101-output button:nth-of-type(1)"
STOP = "#so101-output button:nth-of-type(2)"
MICROPHONE = '#so101-output button[data-so101="microphone"]'
SAID = '#so101-output [data-so101="microphone-says"]'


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


def test_in_jupyterlabs_page_the_picture_the_text_box_and_the_buttons_go_through_the_notebooks_server(server, browser, view):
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

    # "stop": the view draws one last frame, the one that says it is stopped, and none after it. The
    # browser draws that frame (Firefox drew a frame only once the next had arrived, until 2026-12-16).
    stop = browser.find(STOP)
    assert browser.text(stop) == "stop"
    browser.run(NEXT_FRAME)
    shown = view.page.number
    browser.click(stop)
    assert browser.run(THAT_FRAME) == FRAME_SHAPE[1]
    assert view.page.number == shown + 1  # the frame the browser drew is that one: no other was shown


def test_the_button_sends_this_browsers_microphone_until_it_is_pressed_again_or_the_demo_stops_reading(server, browser, view):
    heard = Sounds()
    view.session.hear_browser = heard.take  # where ``DemoStack.listen`` puts its listener
    browser.open(f"{server.base}/lab?token={server.token}")
    _draw(browser, view)
    button, says = browser.find(MICROPHONE), browser.find(SAID)
    assert browser.displayed(button) and browser.text(button) == MICROPHONE_IDLE

    browser.click(button)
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
    assert browser.text(button) == MICROPHONE_BUSY and browser.text(says) == ""

    browser.click(button)  # pressed again: the browser stops sending
    assert sound.ends(), "the browser still sends"  # one wait for the sender's own end
    assert _read(sound) is None and sound.ended and browser.text(button) == MICROPHONE_IDLE and browser.text(says) == ""

    browser.click(button)
    second = heard.next()
    assert _read(second) is not None
    view.close()  # the demo no longer reads it: the browser is told, and stops capturing
    assert browser.run(SAYS_AT_THE_END) == NO_LONGER_READ
    assert second.ended and browser.text(button) == MICROPHONE_IDLE


# The steps of the button's start that the browser answers later (demo_view._CAPTURE awaits each).
STEPS = ("getUserMedia", "addModule", "resume")

# Presses the microphone's button, and presses it again while the step named in the first argument is
# under way: inside the step's call, when the browser has taken the request and has not answered it.
# The script's answer is the page's state at one fixed point: when the step has ended and the start,
# which waited for it first, has run on from it as far as it goes without waiting again. Nothing of it
# depends on a time. "tracks" are the states of the microphone's tracks the browser handed out,
# "sockets" the number of WebSockets the page has opened (kept in window.so101Test for SOCKETS), and
# "reports" the number of requests the page has made with an image, which is how the button tells the
# demo of a failure.
PRESSED_AGAIN_DURING = """
const [step, done] = [arguments[0], arguments[arguments.length - 1]];
const button = document.querySelector('#so101-output button[data-so101="microphone"]');
const page = window.so101Test = {sockets: 0, reports: 0, streams: []};
let pressed = false;
const during = (owner, name) => {
  const original = owner[name].bind(owner);
  owner[name] = (...given) => {
    const result = original(...given);
    if (name === 'getUserMedia') result.then((stream) => page.streams.push(stream), () => {});
    if (name === step && !pressed) {
      pressed = true;
      // As an event: a browser ignores click() while a click() of the same element is under way, and
      // the first step is called from within the first press.
      button.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true}));
      const answer = () => done({
        button: button.textContent, says: button.nextElementSibling.textContent, sockets: page.sockets, reports: page.reports,
        tracks: page.streams.flatMap((stream) => stream.getTracks().map((track) => track.readyState))});
      // Registered after the start's own wait for the result, so it runs after the start has run on.
      Promise.resolve().then(() => result.then(answer, answer));
    }
    return result;
  };
};
during(navigator.mediaDevices, 'getUserMedia');
const Context = window.AudioContext;
window.AudioContext = function (how) {
  const context = new Context(how);
  during(context, 'resume');
  during(context.audioWorklet, 'addModule');
  return context;
};
const Socket = window.WebSocket;
window.WebSocket = function (address) { page.sockets += 1; return new Socket(address) };
const Picture = window.Image;
window.Image = function () { page.reports += 1; return new Picture() };
button.click();
"""
SOCKETS = "arguments[arguments.length - 1](window.so101Test.sockets);"
# What the page is left with by a start that was ended: the button back, nothing beside it, the
# microphone given back to the browser, no connection opened, and no failure told to the demo (a step
# that fails because the page has ended it is the user's press, not a failure).
ENDED_WHOLE = {"button": MICROPHONE_IDLE, "says": "", "tracks": ["ended"], "sockets": 0, "reports": 0}


@pytest.mark.parametrize("step", STEPS)
def test_a_second_press_while_the_microphone_still_starts_ends_it_and_the_next_press_starts_it_whole(server, browser, view, step):
    """The button is never disabled: a press while the start is under way is the user's "off". The
    start ends there, whichever of its steps it was in, and leaves nothing behind that would send."""
    heard = Sounds()
    view.session.hear_browser = heard.take
    browser.open(f"{server.base}/lab?token={server.token}")
    _draw(browser, view)
    assert browser.run(PRESSED_AGAIN_DURING, step) == ENDED_WHOLE
    button = browser.find(MICROPHONE)
    browser.click(button)  # a third press: the microphone is turned on, once
    sound = heard.next()
    assert _read(sound) is not None and browser.text(button) == MICROPHONE_BUSY
    browser.click(button)
    assert sound.ends(), "the browser still sends"  # one wait for the sender's own end
    assert _read(sound) is None and sound.ended and browser.text(button) == MICROPHONE_IDLE
    assert browser.run(SOCKETS) == 1 and len(heard) == 1  # the page opened one connection, the third press's


def test_a_browser_that_may_not_use_its_microphone_says_why_beside_the_button_and_in_the_picture(server, view):
    """The user answered the browser's question with "no", or the browser has no microphone. Nothing
    is sent; the reason stands beside the button, and the demo is told it, so that it is in the
    picture's transcript too (a browser's failure is otherwise written nowhere on the kernel's side)."""
    told: queue.Queue = queue.Queue()
    heard = Sounds()
    view.session.hear_browser = heard.take
    takes = view._microphone_failed
    view.page.on("microphone_failed", lambda why: (takes(why), told.put(why)))
    refusing = firefox.Firefox(preferences=firefox.NO_MICROPHONE)
    try:
        refusing.open(f"{server.base}/lab?token={server.token}")
        _draw(refusing, view)
        button = refusing.find(MICROPHONE)
        refusing.click(button)
        said = refusing.run(SAYS_AT_THE_END)
        assert said.startswith("The microphone could not be used: NotAllowedError"), said
        assert refusing.text(button) == MICROPHONE_IDLE
        assert told.get(timeout=EVENT_S) == said  # one bounded wait for the page's own report
        assert (f"browser: {said}"[:len("browser: ") + MOST_OF_A_FAILURE], "error") in view.session.transcript
        assert heard == []  # the page was asked for no sound
    finally:
        refusing.close()


def test_a_browser_whose_sound_nobody_reads_is_told_so_beside_the_button(server, browser, view):
    """The live cell's listener is not there (``stack.listen`` was not called, or the stack was stopped)."""
    browser.open(f"{server.base}/lab?token={server.token}")
    _draw(browser, view)
    button = browser.find(MICROPHONE)
    browser.click(button)
    assert browser.run(SAYS_AT_THE_END) == f"The demo does not listen for sound of {SAMPLES} samples at {RATE} Hz."
    assert browser.text(button) == MICROPHONE_IDLE


def test_in_a_page_that_is_not_jupyterlabs_the_picture_comes_from_the_kernels_machine_and_no_button_shows(browser, view):
    """The notebook page of VS Code or Cursor, which has no element with JupyterLab's settings: the
    output asks the page on 127.0.0.1 of the kernel's machine, as before, and offers no microphone."""
    browser.open("data:text/html,<body></body>")
    assert _draw(browser, view) == {"address": f"{view.page.base}/picture", "height": FRAME_SHAPE[0]}
    assert not browser.displayed(browser.find(MICROPHONE))
