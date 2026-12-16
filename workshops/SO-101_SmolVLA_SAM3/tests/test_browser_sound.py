"""A browser's microphone in place of this machine's: the sound's ring and clock, and the Listener's switch.

On 2026-12-16 the demo notebook was run with the browser on another computer: the typed command worked,
the spoken one was not heard. The kernel had opened the microphone of its own machine. Since then a
browser can send its microphone's sound (``voice.microphone.BrowserSound``), and the Listener reads it in
place of this machine's microphone for as long as it comes.

No model, no server and no sound device here. This machine's microphone is the stand-in of
``spoken_track`` (a device that delivers its offset alone, at the pace of its sample clock); the voice
detector is the real Silero, which gives a tone no speech, so Gemma is never asked. Every wait is for an
event the code under test issues: the Listener's report that it reads another sound, a level it reports,
the stand-in device's opening and closing, a read that returns.
"""

from __future__ import annotations

import io
import queue
import threading
import wave

import numpy as np
import pytest

from so101_smolvla_sam3.demo_console import RED, VoiceLevel, voice_state
from so101_smolvla_sam3.voice.microphone import (
    LATE_S,
    LEAD_S,
    RING_S,
    BrowserSound,
    Listener,
    MachineMicrophone,
)
from so101_smolvla_sam3.voice.intents import Intent, ParsedCommand
from so101_smolvla_sam3.voice.settings import load_settings
from so101_smolvla_sam3.voice.speech import SyntheticVoice
from spoken_track import Speaker, monologue, stand_in_microphone
from test_demo import _kinds, _session

RATE, SAMPLES = 16000, 320  # the listener's frames: 20 ms at 16 kHz (configs/voice.toml, continuous.FRAME_MS)
FRAME_S = SAMPLES / RATE
QUIET = bytes(SAMPLES * 2)
# A tone of 440 Hz at 0.3 of full scale: -13.5 dBFS, which the Listener reports as the level 0.775.
TONE = (0.3 * 32767 * np.sin(2 * np.pi * 440 * np.arange(SAMPLES * 100) / RATE)).astype("<i2").tobytes()
LOUD = 0.7  # a reported level at or above this is the tone's, not the stand-in device's offset


class Clock:
    """The sound's clock under the test's hand."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _frame(number: int) -> bytes:
    return bytes([number]) * (SAMPLES * 2)


def _read(sound: BrowserSound, timeout: float = 30):
    """One read of the sound, bounded: the read blocks until a frame is there or the sound ends."""
    got = []
    reader = threading.Thread(target=lambda: got.append(sound.read()), daemon=True)
    reader.start()
    reader.join(timeout)
    assert got, "the read did not return"
    return got[0]


# -- the sound: its ring and its clock ------------------------------------------------------------


def test_the_listeners_frames_are_the_ones_the_tests_send():
    listening = load_settings().listening
    sound = BrowserSound(RATE, SAMPLES)
    assert int(listening["sample_rate"]) == RATE and sound.frame_bytes == SAMPLES * 2 and sound.frame_s == FRAME_S


def test_a_frames_time_is_its_place_on_the_sample_clock_also_when_frames_arrive_in_a_burst():
    clock = Clock(10.0)
    sound = BrowserSound(RATE, SAMPLES, clock)
    sound.put(_frame(0))  # the clock starts at the first frame's arrival
    clock.now = 10.02
    sound.put(_frame(1))
    # The connection stood still for half a second: the frames of that time arrive together.
    clock.now = 10.5
    for number in range(2, 25):
        sound.put(_frame(number))
    read = [_read(sound) for _ in range(25)]
    assert [frame for frame, _, _ in read] == [_frame(number) for number in range(25)]
    assert all(broke is None for _, broke, _ in read) and sound.breaks == 0
    assert [round(at, 6) for _, _, at in read] == [round(10.0 + number * FRAME_S, 6) for number in range(25)]


def test_a_frame_that_comes_long_after_its_time_is_a_break_and_the_clock_starts_again_there():
    clock = Clock(10.0)
    sound = BrowserSound(RATE, SAMPLES, clock)
    sound.put(_frame(0))
    # Just inside the limit: still the same sound.
    clock.now = 10.0 + FRAME_S + LATE_S
    sound.put(_frame(1))
    # The browser stopped capturing for three seconds: the next frame is a new sound.
    clock.now = 13.5
    sound.put(_frame(2))
    clock.now = 13.52
    sound.put(_frame(3))
    (_, first, _), (_, second, at_second), (_, third, at_third), (_, fourth, at_fourth) = [_read(sound) for _ in range(4)]
    assert first is None and second is None and round(at_second, 6) == round(10.0 + FRAME_S, 6)
    assert third == "a frame of the browser's microphone came 3.46 s after its time" and at_third == 13.5
    assert fourth is None and round(at_fourth, 6) == round(13.5 + FRAME_S, 6)
    assert sound.breaks == 1 and sound.frames == 4


def test_a_frame_that_comes_before_its_time_is_a_break_the_clock_had_started_on_a_late_frame():
    clock = Clock(10.0)
    sound = BrowserSound(RATE, SAMPLES, clock)
    sound.put(_frame(0))  # this one had waited in the connection: the ones behind it arrive at once
    clock.now = 10.001
    early = int(LEAD_S / FRAME_S) + 1  # the first frame whose place is more than LEAD_S ahead of its arrival
    for number in range(1, early + 2):
        sound.put(_frame(number))
    read = [_read(sound) for _ in range(early + 2)]
    assert [broke for _, broke, _ in read[:early]] == [None] * early
    assert read[early][1] == f"a frame of the browser's microphone came {early * FRAME_S - 0.001:.2f} s before its time"
    assert read[early][2] == 10.001 and round(read[early + 1][2], 6) == round(10.001 + FRAME_S, 6)
    assert sound.breaks == 1


def test_a_sound_that_is_not_read_fills_its_ring_once_and_starts_again_with_the_newest_frame():
    clock = Clock(10.0)
    sound = BrowserSound(RATE, SAMPLES, clock)
    room = round(RING_S / FRAME_S)
    for number in range(room):  # as much as the ring holds, each at its time
        clock.now = 10.0 + number * FRAME_S
        sound.put(_frame(number % 250))
    assert sound.breaks == 0
    clock.now = 10.0 + room * FRAME_S
    sound.put(_frame(251))  # one more: what the ring held is dropped
    frame, broke, at = _read(sound)
    assert frame == _frame(251) and broke == f"the browser's microphone was not read for {RING_S:.0f} s" and at == clock.now
    assert sound.breaks == 1
    sound.put(_frame(252))
    assert _read(sound) == (_frame(252), None, clock.now + FRAME_S)


def test_a_read_that_waits_returns_when_the_sound_ends_and_the_end_is_told_once():
    sound = BrowserSound(RATE, SAMPLES)
    told = []
    sound.when_ended(lambda: told.append("ended"))
    got = []
    reader = threading.Thread(target=lambda: got.append(sound.read()), daemon=True)
    reader.start()  # blocks: no frame is there
    sound.end()
    reader.join(30)
    assert got == [None] and sound.ended and told == ["ended"]
    sound.end()  # a second end does nothing
    sound.put(_frame(1))  # a frame after the end is dropped
    assert told == ["ended"] and sound.frames == 0 and _read(sound) is None
    late = []
    sound.when_ended(lambda: late.append("at once"))  # asked after the end: told at once
    assert late == ["at once"]


def test_a_sound_begins_where_its_reader_turns_to_it_frames_from_before_are_dropped_and_the_clock_starts_anew():
    """The browser sends from the moment its connection stands; the Listener turns to the sound when it
    has closed this machine's microphone. The sound's times have to be later than that microphone's."""
    clock = Clock(10.0)
    sound = BrowserSound(RATE, SAMPLES, clock)
    sound.put(_frame(0))
    sound.put(_frame(1))
    clock.now = 10.3
    sound.open()  # the reader turns to the sound
    clock.now = 10.31
    sound.put(_frame(2))
    sound.put(_frame(3))
    assert _read(sound) == (_frame(2), None, 10.31)  # the first frame after it, at its arrival; no break
    frame, broke, time = _read(sound)
    assert (frame, broke) == (_frame(3), None) and time == pytest.approx(10.31 + FRAME_S)


# -- the Listener: one sound at a time --------------------------------------------------------------


class Heard:
    """What a Listener reports, as events a test waits on."""

    def __init__(self) -> None:
        self.microphones: queue.Queue = queue.Queue()  # (the sound, the error) of each change
        self.loud = threading.Event()  # a frame at the tone's level was reported
        self.quiet = threading.Event()  # a frame below it was reported

    def on_microphone(self, sound, error) -> None:
        self.microphones.put((sound, error))

    def on_level(self, level: float, speaking: bool) -> None:
        (self.loud if level >= LOUD else self.quiet).set()

    def next_microphone(self):
        return self.microphones.get(timeout=30)  # one bounded wait for the Listener's own report


def _device(monkeypatch, error: str | None = None):
    """Stands in for this machine's sound device: silence at the device's pace, or ``error`` on opening.
    Returns the events of its openings and closings, in order."""
    import sounddevice

    events: queue.Queue = queue.Queue()
    Silent = stand_in_microphone(b"", RATE, lambda: None)

    class Device(Silent):
        def __init__(self, **settings) -> None:
            if error:
                events.put("refused")
                raise OSError(error)
            super().__init__(**settings)

        def __enter__(self):
            events.put("opened")
            return super().__enter__()

        def __exit__(self, *exc) -> bool:
            events.put("closed")
            return super().__exit__(*exc)

    monkeypatch.setattr(sounddevice, "RawInputStream", Device)
    return events


class NeverAsked:
    """Stands in for Gemma: a tone is no speech, so no window is ever sent."""

    def parse_audio(self, *_, **__):
        raise AssertionError("Gemma was asked about a tone")


@pytest.fixture
def listening(monkeypatch):
    """A started Listener on the stand-in device, what it reports, and the device's events."""
    device = _device(monkeypatch)
    heard = Heard()
    listener = Listener(NeverAsked(), settings=load_settings()).start(on_level=heard.on_level, on_microphone=heard.on_microphone)
    try:
        yield listener, heard, device
    finally:
        listener.stop()


def _send(sound: BrowserSound, frames: int = 25) -> None:
    for number in range(frames):
        sound.put(TONE[number * SAMPLES * 2:(number + 1) * SAMPLES * 2])


def test_while_a_browser_sends_its_sound_is_read_and_this_machines_microphone_is_closed_then_opened_again(listening):
    listener, heard, device = listening
    first, error = heard.next_microphone()
    assert isinstance(first, MachineMicrophone) and error is None and listener.opened.is_set()
    assert device.get(timeout=30) == "opened"
    assert heard.quiet.wait(30) and not heard.loud.is_set()  # the stand-in device's silence is read

    sound = listener.browser_sound(RATE, SAMPLES)
    assert isinstance(sound, BrowserSound)
    assert heard.next_microphone() == (sound, None)
    assert device.get(timeout=30) == "closed"  # one microphone at a time: every sentence would reach Gemma twice
    _send(sound)
    assert heard.loud.wait(30)  # the browser's frames went the microphone's way: offset, level, voice detector
    assert listener.error is None and listener.overflows == 0

    sound.end()  # the browser's connection closed
    again, error = heard.next_microphone()
    assert isinstance(again, MachineMicrophone) and again is not first and error is None
    assert device.get(timeout=30) == "opened"


def test_a_second_browser_takes_over_from_the_first_and_the_stop_ends_whatever_is_read(listening):
    listener, heard, device = listening
    heard.next_microphone()
    one = listener.browser_sound(RATE, SAMPLES)
    assert heard.next_microphone() == (one, None)
    two = listener.browser_sound(RATE, SAMPLES)
    assert one.ended  # the first browser's connection is ended by this: it stops capturing
    assert heard.next_microphone() == (two, None)
    _send(two)
    assert heard.loud.wait(30)
    listener.stop()
    assert two.ended and not any(thread.is_alive() for thread in listener._threads)
    assert listener.browser_sound(RATE, SAMPLES) is None  # a stopped listener takes no sound
    # Between the two browsers this machine's microphone was not opened: once at the start, then closed.
    events = [device.get(timeout=30), device.get(timeout=30)]
    assert events == ["opened", "closed"] and device.empty()


def test_sound_in_other_frames_than_the_listeners_is_refused_and_changes_nothing(listening):
    listener, heard, device = listening
    heard.next_microphone()
    assert listener.browser_sound(48000, 960) is None and listener.browser_sound(RATE, 512) is None
    assert heard.quiet.wait(30) and heard.microphones.empty()
    assert device.get(timeout=30) == "opened" and device.empty()


def test_without_a_microphone_on_this_machine_a_browsers_sound_is_still_read(monkeypatch):
    device = _device(monkeypatch, error="no such device")
    heard = Heard()
    listener = Listener(NeverAsked(), settings=load_settings()).start(on_level=heard.on_level, on_microphone=heard.on_microphone)
    try:
        machine, error = heard.next_microphone()
        assert isinstance(machine, MachineMicrophone) and error == "no such device"
        assert listener.opened.is_set() and listener.error == "no such device"
        sound = listener.browser_sound(RATE, SAMPLES)
        assert heard.next_microphone() == (sound, None) and listener.error is None
        _send(sound)
        assert heard.loud.wait(30)
        sound.end()
        machine, error = heard.next_microphone()  # asked for again, and refused again
        assert isinstance(machine, MachineMicrophone) and error == "no such device"
        assert [device.get(timeout=30), device.get(timeout=30)] == ["refused", "refused"]
    finally:
        listener.stop()  # returns although the microphone thread waited for a sound
    assert not any(thread.is_alive() for thread in listener._threads)


class HeardGemma:
    """Stands in for Gemma's client: whatever sound the listener asks about is the command for the green
    cube. This holds the way of a browser's sound to Gemma's client. The real Gemma hears a sentence sent
    as a browser sends it in the second test of ``test_demo_notebook``."""

    last_total_s = 1.5
    ANSWER = ParsedCommand(Intent.PICK_PLACE, {"object": "green cube", "place": "bin"}, "put the green cube in the bin")

    def __init__(self) -> None:
        self.sounds: list[np.ndarray] = []  # the samples of each request, as fractions of full scale

    def parse_audio(self, wav, on_call=None):
        with wave.open(io.BytesIO(wav)) as handle:
            self.sounds.append(np.frombuffer(handle.readframes(handle.getnframes()), "<i2") / 32768.0)
        on_call(ParsedCommand(self.ANSWER.intent, dict(self.ANSWER.params)), 1.5)
        return self.ANSWER


def test_a_sentence_that_begins_in_a_browsers_first_frames_is_acted_on(monkeypatch):
    """The browser's first frames are there before the microphone thread reads its first one: the
    browser sends from the moment its connection stands. The sound before a change of microphone is
    dropped, and an answer about sound from before that break is not acted on; the break has to lie
    before the browser's first frame. (It lay at the moment the thread turned to the sound: the first
    sentence spoken into a browser was asked about and then not acted on, 2026-12-16.)"""
    _device(monkeypatch)
    # The recorded voice, the sentence a tenth of a second into the sound.
    pcm, _ = monologue(SyntheticVoice(), ["put the green cube in the bin"], RATE, lead_s=0.1, tail_s=0.5)
    first = 5 * SAMPLES * 2  # the first five frames, 0.1 s
    calls: queue.Queue = queue.Queue()
    speakers = []

    def on_microphone(sound, error) -> None:
        # Called by the microphone thread when it has turned to a sound and before it reads it.
        if isinstance(sound, BrowserSound):
            for at in range(0, first, SAMPLES * 2):
                sound.put(pcm[at:at + SAMPLES * 2])
            speakers.append(Speaker(sound.put, pcm[first:], RATE, SAMPLES))  # the rest, at the sample clock's pace

    gemma = HeardGemma()
    listener = Listener(gemma, settings=load_settings()).start(
        on_call=lambda call, seconds: calls.put(call), on_microphone=on_microphone)
    try:
        assert isinstance(listener.browser_sound(RATE, SAMPLES), BrowserSound)
        call = calls.get(timeout=30)  # one bounded wait for the listener's own report of a command
        assert call.intent is Intent.PICK_PLACE and call.params == {"object": "green cube", "place": "bin"}
        assert listener.overflows == 0 and len(gemma.sounds[0]) >= RATE // 2
    finally:
        for speaker in speakers:
            speaker.stop()
        listener.stop()


# -- the demo's stack: its listener takes a browser's sound ------------------------------------------


@pytest.mark.parametrize("error", [None, "no such device"])
def test_the_stack_that_listens_takes_a_browsers_sound_for_its_session_also_without_a_microphone_here(monkeypatch, error):
    """``DemoStack.listen``, as the live cell calls it: from then on the session hands a browser's
    sound to the stack's listener, and the picture says whose microphone is read."""
    from so101_smolvla_sam3.demo import DemoStack

    _device(monkeypatch, error)
    _, _, session = _session()
    changes: queue.Queue = queue.Queue()
    changed = session.microphone_changed

    def microphone_changed(sound, why):  # the session's own report, and an event for the test
        changed(sound, why)
        changes.put((sound, why))

    session.microphone_changed = microphone_changed
    stack = DemoStack()
    stack.session, stack.client = session, NeverAsked()
    try:
        assert session.hear_browser is None  # before the live cell listens nobody takes a browser's sound
        assert stack.listen() is (error is None)
        machine, why = changes.get(timeout=30)
        assert isinstance(machine, MachineMicrophone) and why == error
        assert session.voice.error == error  # None, or the reason the voice meter's line gives

        sound = session.hear_browser(RATE, SAMPLES)
        assert isinstance(sound, BrowserSound) and session.hear_browser(48000, 960) is None
        assert changes.get(timeout=30) == (sound, None)
        assert session.voice.error is None and session.voice.source == "browser"
        assert _kinds(session, "note")[-1] == "listening to the browser's microphone; say a command"

        sound.end()  # the browser's connection closed: this machine's microphone again, or none again
        machine, why = changes.get(timeout=30)
        assert isinstance(machine, MachineMicrophone) and why == error
        assert session.voice.source == "" and session.voice.error == error

        # The live cell run again: the same listener while this machine's microphone is open; a new
        # one after one that could not open it, and the old one takes no browser's sound any more.
        first = stack.listener
        assert stack.listen() is (error is None)
        if error is None:
            assert stack.listener is first and changes.empty()
        else:
            assert stack.listener is not first and first.browser_sound(RATE, SAMPLES) is None
            changes.get(timeout=30)
            assert isinstance(session.hear_browser(RATE, SAMPLES), BrowserSound)
    finally:
        if stack.listener is not None:
            stack.listener.stop()
        session.close()


# -- the picture says whose microphone it is --------------------------------------------------------


def test_the_session_says_whose_microphone_is_read_and_the_voice_meters_line_names_the_browser():
    _, _, session = _session()
    try:
        session.microphone_changed(MachineMicrophone(RATE, SAMPLES), None)
        assert session.voice.source == "" and _kinds(session, "note")[-1] == "listening to this machine's microphone; say a command"
        session.on_level(0.2, False)
        assert voice_state(session.voice, session.voice.time)[0] == "listening"

        session.microphone_changed(BrowserSound(RATE, SAMPLES), None)
        assert session.voice.source == "browser" and _kinds(session, "note")[-1] == "listening to the browser's microphone; say a command"
        session.on_level(0.2, False)
        assert voice_state(session.voice, session.voice.time)[0] == "listening (browser)"
        session.on_level(0.8, True)
        assert voice_state(session.voice, session.voice.time)[0] == "hearing you (browser)"
        session.on_busy(True)
        assert voice_state(session.voice, session.voice.time)[0] == "asking Gemma... (browser)"

        # The browser's sound ended and this machine has no microphone: the line says so, without "(browser)".
        session.microphone_changed(MachineMicrophone(RATE, SAMPLES), "no such device")
        assert session.voice.source == "" and not session.voice.available
        assert voice_state(session.voice, session.voice.time) == ("no microphone: no such device", RED)
        assert _kinds(session, "error")[-1] == "no microphone: type a command"
    finally:
        session.close()


def test_a_browsers_microphone_that_falls_silent_is_named_as_such():
    silent = VoiceLevel(available=True, source="browser", time=100.0)
    assert voice_state(silent, 110.0) == ("no microphone signal (browser)", RED)
