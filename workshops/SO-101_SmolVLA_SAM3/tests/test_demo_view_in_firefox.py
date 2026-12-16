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
from so101_smolvla_sam3.demo_view import EXAMPLE_COMMANDS, MICROPHONE_BUSY, MICROPHONE_IDLE, DemoView
from so101_smolvla_sam3.notebook_server import NO_LONGER_READ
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
    assert typed.get(timeout=30) == EXAMPLE_COMMANDS[1]
    button = browser.find(NEW_LAYOUT)
    assert browser.text(button) == "new layout"
    browser.click(button)
    assert pressed.get(timeout=30) == ""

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
    assert all(len(frame) == SAMPLES * 2 for frame, _, _ in frames)
    times = [time for _, _, time in frames]
    assert all(later > earlier for earlier, later in zip(times, times[1:]))
    samples = np.frombuffer(b"".join(frame for frame, _, _ in frames), "<i2") / 32768.0
    # Firefox's stand-in microphone is a tone of 1000 Hz. It arrives as that: the samples are the
    # browser's, whole and in order, at the rate the listener reads (16000 samples are one second, so
    # the spectrum's lines are 1 Hz apart; sound left at the device's 48 kHz would stand at 3000 Hz).
    assert abs(int(np.argmax(np.abs(np.fft.rfft(samples)))) - 1000) <= 5
    assert 0.02 < np.abs(samples).max() < 0.5
    assert browser.text(button) == MICROPHONE_BUSY and browser.text(says) == ""

    browser.click(button)  # pressed again: the browser stops sending
    while _read(sound) is not None:
        pass
    assert sound.ended and browser.text(button) == MICROPHONE_IDLE and browser.text(says) == ""

    browser.click(button)
    second = heard.next()
    assert _read(second) is not None
    view.close()  # the demo no longer reads it: the browser is told, and stops capturing
    assert browser.run(SAYS) == NO_LONGER_READ
    assert second.ended and browser.text(button) == MICROPHONE_IDLE


def test_a_browser_whose_sound_nobody_reads_is_told_so_beside_the_button(server, browser, view):
    """The live cell's listener is not there (``stack.listen`` was not called, or the stack was stopped)."""
    browser.open(f"{server.base}/lab?token={server.token}")
    _draw(browser, view)
    button = browser.find(MICROPHONE)
    browser.click(button)
    assert browser.run(SAYS) == f"The demo does not listen for sound of {SAMPLES} samples at {RATE} Hz."
    assert browser.text(button) == MICROPHONE_IDLE


def test_in_a_page_that_is_not_jupyterlabs_the_picture_comes_from_the_kernels_machine_and_no_button_shows(browser, view):
    """The notebook page of VS Code or Cursor, which has no element with JupyterLab's settings: the
    output asks the page on 127.0.0.1 of the kernel's machine, as before, and offers no microphone."""
    browser.open("data:text/html,<body></body>")
    assert _draw(browser, view) == {"address": f"{view.page.base}/picture", "height": FRAME_SHAPE[0]}
    assert not browser.displayed(browser.find(MICROPHONE))
