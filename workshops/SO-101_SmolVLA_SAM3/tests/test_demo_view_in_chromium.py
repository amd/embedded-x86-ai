"""The live view in Chromium: the picture on the page is the frame the demo showed last, and the
browser's microphone is sent with nothing pressed.

Chromium is the engine of Chrome, of Edge and of the notebook page of VS Code and Cursor.
``test_demo_view_in_firefox`` draws the live view in Firefox and waits for the picture's ``load``. That
does not carry over: Chromium reports one ``load`` for the whole stream, and it draws a frame at another
moment than Firefox, when the head of the next part has arrived (``demo_page``). Until 2026-12-16 that
head came with the next frame, so Chromium showed every picture one frame late and never the last one,
the one that says "stopped". Here the picture's own pixels are read from the page and compared with the
frame the demo showed.

As in the Firefox file: the output's HTML is put into the page of a JupyterLab started as
``notebooks/run_notebooks.sh`` starts it, the session is the stand-in of ``test_demo``, no model runs,
and the microphone is the browser's stand-in (Chromium's is a row of beeps) with the permission question
answered by the browser itself. The browser keeps its own autoplay policy (``chromium``), and no test
presses a key or clicks before the microphone sends.

Skipped where no Chromium is found (``chromium.available``).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import chromium
from so101_smolvla_sam3.demo_console import FRAME_SHAPE, jpeg
from so101_smolvla_sam3.demo_view import MICROPHONE_ON
from so101_smolvla_sam3.notebook_server import NO_LONGER_READ
from limits import EVENT_S
from test_browser_sound import RATE, SAMPLES
from test_demo_page_relay import Sounds, _read
from test_demo_view_in_firefox import (  # noqa: F401 (fixtures)
    A_LATER_OUTPUT_DURING, DRAW, DRAW_LATER, ENDED_WHOLE, HAD_A_KEY_OR_CLICK, LATER, MICROPHONE, SOCKETS, STATE, STEPS, STOP, server, view,
)

pytestmark = pytest.mark.skipif(chromium.available() is not None, reason=str(chromium.available()))

# The size the picture is compared at, and the largest mean difference per colour value (of 255) at which
# two pictures count as the same one: the JPEG's own loss and the two programs' scaling. Two frames of
# the demo that differ in what they say are further apart (the tests assert it of theirs).
SMALL = (68, 25)
SAME = 10.0
# Hands back the mean difference between the picture on the page and ``expected`` (the colour values of
# a picture of ``w`` x ``h``), as soon as the two are the same one. Chromium has no event for a frame of
# the stream that it has drawn, so the picture is looked at on each frame the browser draws of the
# page; after ``limit`` ms without the expected picture the script hands back the last difference.
ON_THE_PAGE = """
const [expected, w, h, same, limit, done] = arguments;
const picture = document.querySelector('#so101-output img');
const canvas = document.createElement('canvas');
canvas.width = w; canvas.height = h;
const context = canvas.getContext('2d', {willReadFrequently: true});
const began = performance.now();
const look = () => {
  context.drawImage(picture, 0, 0, w, h);
  const data = context.getImageData(0, 0, w, h).data;
  let sum = 0;
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3)
    sum += Math.abs(data[i] - expected[j]) + Math.abs(data[i + 1] - expected[j + 1]) + Math.abs(data[i + 2] - expected[j + 2]);
  const difference = sum / expected.length;
  if (difference < same || performance.now() - began > limit) done(difference);
  else requestAnimationFrame(look);
};
look();
"""
CLICK = "const [css, done] = arguments; document.querySelector(css).click(); done(true);"


@pytest.fixture(scope="module")
def browser():
    browser = chromium.Chromium()
    yield browser
    browser.close()


def _small(data: bytes) -> np.ndarray:
    picture = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(picture, SMALL, interpolation=cv2.INTER_AREA).astype(np.int64).reshape(-1)


def _apart(one: bytes, other: bytes) -> float:
    return float(np.mean(np.abs(_small(one) - _small(other))))


def _from_the_page(browser, frame: bytes) -> float:
    """How far the picture on the page is from ``frame``, once it is that frame or after 10 s."""
    return browser.run(ON_THE_PAGE, _small(frame).tolist(), *SMALL, SAME, 10000)


def _plain(colour: tuple) -> bytes:
    return jpeg(np.full(FRAME_SHAPE, colour, np.uint8))


def test_the_picture_on_the_page_is_the_frame_shown_last_also_the_one_that_says_stopped(server, browser, view):  # noqa: F811
    browser.open(f"{server.base}/lab?token={server.token}")  # signs in: the server's cookie is the browser's now
    assert browser.run(DRAW, view.html(), FRAME_SHAPE[1]) == {
        "address": f"{server.base}/{view.page.relayed}/picture", "height": FRAME_SHAPE[0]}
    first = view.page.frame
    assert _from_the_page(browser, first) < SAME

    # One frame at a time, none after it: the page has to draw each without the next. The frames are
    # plain colours, each far from the one before, which the page would show were it one frame late.
    before = first
    for colour in ((200, 30, 30), (30, 200, 30), (30, 30, 200)):
        frame = _plain(colour)
        assert _apart(frame, before) > 4 * SAME
        view.page.show(frame)
        assert _from_the_page(browser, frame) < SAME, colour
        before = frame

    # "stop": the view draws one last frame, the one that says it is stopped, and none after it.
    shown = view.page.number
    browser.run(CLICK, STOP)
    with view.page._changed:
        assert view.page._changed.wait_for(lambda: view.page.number > shown, EVENT_S)
    stopped = view.page.frame
    assert view.page.number == shown + 1 and _apart(stopped, before) > 4 * SAME
    assert _from_the_page(browser, stopped) < SAME


def test_drawn_in_jupyterlabs_page_the_view_sends_this_browsers_microphone_with_no_press_until_the_demo_stops_reading(server, browser, view):  # noqa: F811
    heard = Sounds()
    view.session.hear_browser = heard.take  # where ``DemoStack.listen`` puts its listener
    browser.open(f"{server.base}/lab?token={server.token}")
    browser.run(DRAW, view.html(), FRAME_SHAPE[1])  # nothing of the output is pressed from here on

    sound = heard.next()  # the page was asked for a sound in the listener's frames: 320 samples at 16 kHz
    assert (sound.rate, sound.samples) == (RATE, SAMPLES)
    frames = [_read(sound) for _ in range(50)]  # one second
    assert all(len(frame.pcm) == SAMPLES * 2 for frame in frames)
    times = [frame.time for frame in frames]
    assert all(later > earlier for earlier, later in zip(times, times[1:]))
    # Chromium's stand-in microphone beeps; within one second there is sound. (That the samples arrive
    # whole and at the listener's rate is measured on Firefox's stand-in, a steady tone.)
    samples = np.frombuffer(b"".join(frame.pcm for frame in frames), "<i2") / 32768.0
    assert np.abs(samples).max() > 0.02
    assert browser.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
    assert browser.run(HAD_A_KEY_OR_CLICK) is False  # the sound came with no key and no click on the page

    view.close()  # the demo no longer reads it: the browser is told, and stops capturing
    assert browser.run(STATE, MICROPHONE, "off") == NO_LONGER_READ
    assert sound.ended and len(heard) == 1  # and nothing has started again by itself


@pytest.mark.parametrize("step", STEPS)
def test_an_output_drawn_while_an_earlier_one_still_starts_the_microphone_ends_that_start_and_sends_alone(server, browser, view, step):  # noqa: F811
    """As in Firefox: one output holds the microphone of a window, the one drawn last."""
    heard = Sounds()
    view.session.hear_browser = heard.take
    browser.open(f"{server.base}/lab?token={server.token}")
    assert browser.run(A_LATER_OUTPUT_DURING, step, view.html(), FRAME_SHAPE[1]) == ENDED_WHOLE
    sound = heard.next()
    assert _read(sound) is not None and browser.run(STATE, LATER, "on") == MICROPHONE_ON
    assert browser.run(SOCKETS) == 1 and len(heard) == 1  # the page opened one connection, the later output's


def test_an_output_drawn_while_an_earlier_one_sends_takes_the_microphone_over(server, browser, view):  # noqa: F811
    heard = Sounds()
    view.session.hear_browser = heard.take
    browser.open(f"{server.base}/lab?token={server.token}")
    browser.run(DRAW, view.html(), FRAME_SHAPE[1])
    first = heard.next()
    assert _read(first) is not None and browser.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
    browser.run(DRAW_LATER, view.html(), FRAME_SHAPE[1])
    assert browser.run(STATE, MICROPHONE, "off") == ""  # ended on the page by the later one: no reason given
    second = heard.next()
    assert first.ends(), "the earlier output still sends"  # one wait for the sender's own end
    assert _read(second) is not None and browser.run(STATE, LATER, "on") == MICROPHONE_ON
    assert len(heard) == 2
