"""A sentence spoken into a sound device, captured by a browser, is the command the demo acts on.

The whole way of the browser's microphone as the live cell sets it up, with nothing of it replaced
but Gemma and the scene: a microphone of this machine's sound server at 48 kHz (``sound_device``), a
browser that captures it with its echo cancellation, noise suppression and gain control, the live view
drawn in JupyterLab's page with nothing pressed, the relay of the notebooks' server, the demo's page, and the
listener that ``DemoStack.listen`` starts in a kernel of that server: its voice detector, its windows
and its request to Gemma's client.

The browsers' stand-in microphones (``test_demo_view_in_firefox``, ``..._in_chromium``) deliver samples
the browser makes itself at the rate the page asks for; a person's browser resamples a device. And a
device is what each browser's own rule for sound without a key or click is about: a page that captures
a microphone may start an audio context (Chrome's "Web Audio, Autoplay Policy and Games"; Firefox's
dom/media/autoplay/AutoplayPolicy.cpp), and Firefox counts its stand-in as a capture only by a
preference (``firefox``). Here both browsers keep every such setting as a person's browser has it, and
the page has had no key and no click when the sentence is heard.

Gemma's client is the stand-in ``HeardGemma`` (whatever it is asked about is the command for the green
cube): that the real Gemma understands a sentence sent as a browser sends it is the second test of
``test_demo_notebook``. The scene is the stand-in of ``test_demo``. No model but the voice detector.

Every wait is for an event the code under test issues: the demo's page asking for a sender, the
session's result of a command.

Skipped where the sound server's programs are missing (``sound_device.available``); each browser's
case where that browser is missing; and Firefox's case on a machine whose sound server has a source of
its own, which Firefox would capture in place of the test's (``sound_device``).
"""

from __future__ import annotations

import queue
import shutil

import numpy as np
import pytest

import chromium
import firefox
import sound_device
from limits import EVENT_S, SPOKEN_S, end
from so101_smolvla_sam3.demo import LISTENING, SPOKEN, DemoStack
from so101_smolvla_sam3.demo_console import FRAME_SHAPE
from so101_smolvla_sam3.demo_page import RELAY_ENV, RELAY_ROUTE
from so101_smolvla_sam3.demo_view import MICROPHONE_ON, DemoView
from so101_smolvla_sam3.voice.microphone import BrowserMicrophone
from so101_smolvla_sam3.voice.speech import SyntheticVoice
from spoken_track import monologue
from test_browser_sound import RATE, HeardGemma
from test_demo import _kinds, _session
from test_demo_page_relay import jupyterlab
from test_demo_view_in_firefox import DRAW, HAD_A_KEY_OR_CLICK, MICROPHONE, STATE

pytestmark = pytest.mark.skipif(sound_device.available() is not None, reason=str(sound_device.available()))

SENTENCE = "put the green cube in the bin"


def _firefox(device: sound_device.Microphone):
    if shutil.which("firefox") is None or shutil.which("geckodriver") is None:
        pytest.skip("not installed: firefox and geckodriver")
    if device.others:
        pytest.skip("Firefox captures the sound server's default source, and this machine has "
                    f"a source of its own: {', '.join(device.others)}")
    return firefox.Firefox(preferences=firefox.SOUND_DEVICE, environment=device.environment())


def _chromium(device: sound_device.Microphone):
    if chromium.available() is not None:
        pytest.skip(chromium.available())
    return chromium.Chromium(sound_device=True, environment=device.environment())


def _loudest(frames: list) -> list:
    """The loudest sample of each second of what a browser sent, as a fraction of full scale."""
    samples = np.abs(np.frombuffer(b"".join(frames), "<i2") / 32768.0)
    return [round(float(samples[at:at + RATE].max()), 3) for at in range(0, len(samples), RATE)]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with jupyterlab(tmp_path_factory.mktemp("jupyter")) as server:
        yield server


@pytest.mark.parametrize("start", [_firefox, _chromium], ids=["firefox", "chromium"])
def test_a_sentence_spoken_into_a_sound_device_that_a_browser_captures_is_acted_on(server, monkeypatch, tmp_path, start):
    monkeypatch.setenv(RELAY_ENV, RELAY_ROUTE)  # a kernel of the notebooks' server, as the launcher's are
    _, _, session = _session()
    gemma = HeardGemma()
    stack = DemoStack()
    stack.session, stack.client = session, gemma
    view = browser = player = None
    try:
        view = DemoView(session).show()
        assert stack.listen() is True  # the live cell's two lines
        assert isinstance(stack.listener.sound, BrowserMicrophone)
        # The demo's page asks the session for a sender when a browser's sound arrives: told to the
        # test, which also keeps what the browser sends, to say how loud it was when no command comes.
        take, taken, sent = session.hear_browser, queue.Queue(), []

        def hear_browser(rate: int, samples: int):
            sender = take(rate, samples)
            if sender is not None:
                put = sender.put
                sender.put = lambda frame: (sent.append(frame), put(frame))[1]
            taken.put(sender)
            return sender

        session.hear_browser = hear_browser
        with sound_device.microphone() as device:
            browser = start(device)
            browser.open(f"{server.base}/lab?token={server.token}")
            browser.run(DRAW, view.html(), FRAME_SHAPE[1])  # nothing is pressed, here or later
            sender = taken.get(timeout=EVENT_S)  # one bounded wait: the browser's microphone stands and sends
            assert sender is not None
            pcm, _ = monologue(SyntheticVoice(), [SENTENCE], sound_device.RATE, lead_s=1.0, tail_s=4.0)
            player = device.play(pcm, tmp_path / "spoken.wav")
            # One bounded wait for the session's own result of the command.
            assert session.wait_results(1, SPOKEN_S), (
                f"no command within {SPOKEN_S:.0f} s: {sender.frames} frames of the browser, {sender.breaks} breaks, "
                f"loudest sample of each second {_loudest(sent)}, "
                f"asked about {[round(len(sound) / RATE, 2) for sound in gemma.sounds]} s, {_kinds(session, 'error')}")
            assert [(result["cube"], result["gemma"]["how"]) for result in session.results] == [("green", SPOKEN)]
            # What "Gemma" was asked about came from the device: at least half a second, and not quiet.
            asked = gemma.sounds[0]
            assert len(asked) >= RATE // 2 and np.abs(asked).max() > 0.05
            assert session.voice.source == "browser" and stack.listener.error is None
            assert stack.listener.overflows == 0 and sender.breaks == 0
            assert LISTENING["browser"] in _kinds(session, "note") and not _kinds(session, "error")
            # The browser still sends, and the page has had no key and no click.
            assert browser.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
            assert browser.run(HAD_A_KEY_OR_CLICK) is False
    finally:
        if player is not None:
            end(player)
        if browser is not None:
            browser.close()
        stack.listener and stack.listener.stop()
        if view is not None:
            view.close()
        session.close()
