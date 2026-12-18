"""The browser's microphone: its ring, its clock and its senders, and the Listener that reads it.

On 2026-12-16 the demo notebook was run with the browser on another computer: the typed command worked,
the spoken one was not heard. The kernel had opened the microphone of its own machine. Since then a
browser can send its microphone's sound. At first the Listener changed over to it from this machine's
microphone and back while it ran; a second run on that day was reported as not hearing the browser, and
left no line that said why. Now a Listener reads one microphone from its start to its stop
(``voice.microphone.BrowserMicrophone`` in a kernel of the notebooks' server, ``MachineMicrophone``
elsewhere), and the browsers that send are that microphone's senders, one at a time.

No model, no server and no sound device here. This machine's microphone is the stand-in of
``spoken_track`` (a device that delivers its offset alone, at the pace of its sample clock); the voice
detector is the real Silero, which gives a tone no speech, so Gemma is never asked. Every wait is for an
event the code under test issues: a level it reports, the stand-in device's opening and closing, a read
or a thread that returns.
"""

from __future__ import annotations

import io
import queue
import threading
import wave

import numpy as np
import pytest

from limits import EVENT_S, SPOKEN_S
from so101_smolvla_sam3.demo import HOW_TO_SPEAK, LISTENING
from so101_smolvla_sam3.demo_console import BROWSER_OFF, RED, VoiceLevel, voice_state
from so101_smolvla_sam3.demo_page import RELAY_ENV, RELAY_ROUTE
from so101_smolvla_sam3.voice.intents import Intent, ParsedCommand
from so101_smolvla_sam3.voice.microphone import (
    LATE_S,
    LEAD_S,
    RING_S,
    BrowserMicrophone,
    BrowserSender,
    Frame,
    Listener,
    MachineMicrophone,
)
from so101_smolvla_sam3.voice.settings import load_settings
from so101_smolvla_sam3.voice.speech import SyntheticVoice
from spoken_track import Speaker, monologue, stand_in_microphone
from test_demo import _kinds, _session

RATE, SAMPLES = 16000, 320  # the listener's frames: 20 ms at 16 kHz (configs/voice.toml, continuous.FRAME_MS)
FRAME_S = SAMPLES / RATE
# A tone of 440 Hz at 0.3 of full scale: -13.5 dBFS, which the Listener reports as the level 0.775.
TONE = (0.3 * 32767 * np.sin(2 * np.pi * 440 * np.arange(SAMPLES * 100) / RATE)).astype("<i2").tobytes()
LOUD = 0.7  # a reported level at or above this is the tone's, not the stand-in device's offset


class Clock:
    """The microphone's clock under the test's hand."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _frame(number: int) -> bytes:
    return bytes([number]) * (SAMPLES * 2)


def _read(microphone: BrowserMicrophone, timeout: float = EVENT_S):
    """One read of the microphone, bounded: the read blocks until a frame is there or the microphone ends."""
    got = []
    reader = threading.Thread(target=lambda: got.append(microphone.read()), daemon=True)
    reader.start()
    reader.join(timeout)
    assert got, "the read did not return"
    return got[0]


def _sending(clock=None) -> tuple[BrowserMicrophone, BrowserSender]:
    microphone = BrowserMicrophone(RATE, SAMPLES, *((clock,) if clock else ()))
    return microphone, microphone.sender(RATE, SAMPLES)


# -- the microphone: its ring and its clock ---------------------------------------------------------


def test_the_listeners_frames_are_the_ones_the_tests_send():
    listening = load_settings().listening
    microphone, sender = _sending()
    assert int(listening["sample_rate"]) == RATE and microphone.frame_s == FRAME_S
    assert microphone.frame_bytes == sender.frame_bytes == SAMPLES * 2


def test_a_frames_time_is_its_place_on_the_sample_clock_also_when_frames_arrive_in_a_burst():
    clock = Clock(10.0)
    microphone, sender = _sending(clock)
    sender.put(_frame(0))  # the clock starts at the sender's first frame
    clock.now = 10.02
    sender.put(_frame(1))
    # The connection stood still for half a second: the frames of that time arrive together.
    clock.now = 10.5
    for number in range(2, 25):
        sender.put(_frame(number))
    read = [_read(microphone) for _ in range(25)]
    assert [frame.pcm for frame in read] == [_frame(number) for number in range(25)]
    assert all(frame.broke is None for frame in read) and sender.breaks == 0
    assert [round(frame.time, 6) for frame in read] == [round(10.0 + number * FRAME_S, 6) for number in range(25)]
    # A sender's sound begins with its first frame, and with no other.
    assert [frame.begins for frame in read] == [True] + [False] * 24


def test_a_frame_that_comes_long_after_its_time_is_a_break_and_the_clock_starts_again_there():
    clock = Clock(10.0)
    microphone, sender = _sending(clock)
    sender.put(_frame(0))
    # Just inside the limit: still the same sound.
    clock.now = 10.0 + FRAME_S + LATE_S
    sender.put(_frame(1))
    # The browser stopped capturing for three seconds: the next frame is a new sound.
    clock.now = 13.5
    sender.put(_frame(2))
    clock.now = 13.52
    sender.put(_frame(3))
    first, second, third, fourth = [_read(microphone) for _ in range(4)]
    assert first.broke is None and second.broke is None and round(second.time, 6) == round(10.0 + FRAME_S, 6)
    assert third.broke == "a frame of the browser's microphone came 3.46 s after its time" and third.time == 13.5
    assert fourth.broke is None and round(fourth.time, 6) == round(13.5 + FRAME_S, 6)
    assert sender.breaks == 1 and sender.frames == 4


def test_a_frame_that_comes_before_its_time_is_a_break_the_clock_had_started_on_a_late_frame():
    clock = Clock(10.0)
    microphone, sender = _sending(clock)
    sender.put(_frame(0))  # this one had waited in the connection: the ones behind it arrive at once
    clock.now = 10.001
    early = int(LEAD_S / FRAME_S) + 1  # the first frame whose place is more than LEAD_S ahead of its arrival
    for number in range(1, early + 2):
        sender.put(_frame(number))
    read = [_read(microphone) for _ in range(early + 2)]
    assert [frame.broke for frame in read[:early]] == [None] * early
    assert read[early].broke == f"a frame of the browser's microphone came {early * FRAME_S - 0.001:.2f} s before its time"
    assert read[early].time == 10.001 and round(read[early + 1].time, 6) == round(10.001 + FRAME_S, 6)
    assert sender.breaks == 1


def test_a_microphone_that_is_not_read_fills_its_ring_once_and_starts_again_with_the_newest_frame():
    clock = Clock(10.0)
    microphone, sender = _sending(clock)
    room = round(RING_S / FRAME_S)
    for number in range(room):  # as much as the ring holds, each at its time
        clock.now = 10.0 + number * FRAME_S
        sender.put(_frame(number % 250))
    assert sender.breaks == 0
    clock.now = 10.0 + room * FRAME_S
    sender.put(_frame(251))  # one more: what the ring held is dropped
    frame = _read(microphone)
    assert frame.pcm == _frame(251) and frame.time == clock.now
    assert frame.broke == f"the browser's microphone was not read for {RING_S:.0f} s"
    assert frame.begins  # the sender's first frame was among the dropped ones: this one begins its sound
    assert sender.breaks == 1
    sender.put(_frame(252))
    assert _read(microphone) == Frame(_frame(252), clock.now + FRAME_S)


# -- the microphone's senders: one browser at a time -------------------------------------------------


def test_while_no_browser_sends_the_read_waits_and_it_returns_when_the_microphone_ends():
    microphone = BrowserMicrophone(RATE, SAMPLES)
    assert not microphone.sending
    got = []
    reader = threading.Thread(target=lambda: got.append(microphone.read()), daemon=True)
    reader.start()  # blocks: no browser sends
    sender = microphone.sender(RATE, SAMPLES)
    assert microphone.sending
    told = []
    sender.when_ended(lambda: told.append("ended"))
    microphone.end()  # the listener stops
    reader.join(EVENT_S)
    assert got == [None] and sender.ended and told == ["ended"] and not microphone.sending
    microphone.end()  # a second end does nothing
    assert told == ["ended"] and microphone.sender(RATE, SAMPLES) is None  # an ended microphone takes no browser


def test_a_sender_ends_once_and_what_it_puts_afterwards_is_dropped():
    microphone, sender = _sending()
    told = []
    sender.when_ended(lambda: told.append("ended"))
    sender.end()  # the browser's connection closed
    assert sender.ended and told == ["ended"] and not microphone.sending
    sender.end()
    sender.put(_frame(1))
    assert told == ["ended"] and sender.frames == 0
    late = []
    sender.when_ended(lambda: late.append("at once"))  # asked after the end: told at once
    assert late == ["at once"]
    # The microphone lives on: the next browser that draws the live view is its next sender.
    again = microphone.sender(RATE, SAMPLES)
    again.put(_frame(2))
    assert _read(microphone) == Frame(_frame(2), _read_time(again, microphone), None, True)


def _read_time(sender: BrowserSender, microphone: BrowserMicrophone) -> float:
    """The time of the sender's first frame: one frame before the microphone's clock, which it started."""
    return microphone._next - microphone.frame_s


def test_sound_in_other_frames_than_the_microphones_is_refused_and_changes_nothing():
    microphone, sender = _sending()
    assert microphone.sender(48000, 960) is None and microphone.sender(RATE, 512) is None
    assert microphone.sending and not sender.ended


def test_a_second_browser_takes_over_and_nothing_of_the_first_is_read_after_that():
    clock = Clock(10.0)
    microphone, first = _sending(clock)
    first.put(_frame(1))
    first.put(_frame(2))
    second = microphone.sender(RATE, SAMPLES)  # another tab, or the page loaded again
    assert first.ended and not second.ended and microphone.sending
    first.put(_frame(3))  # the first browser's connection had this frame under way
    assert first.frames == 2
    clock.now = 10.3
    second.put(_frame(4))
    # The first one's frames that waited are gone, and its late frame was not taken: the next frame
    # read is the second browser's first, at its own clock, and it begins a sound.
    assert _read(microphone) == Frame(_frame(4), 10.3, None, True)
    first.end()  # the first one's connection closes after the second took over: the second still sends
    assert microphone.sending
    second.end()
    assert not microphone.sending


def test_two_browsers_that_send_at_the_same_time_never_mix_their_frames():
    """A browser sends on its connection's thread; another one takes over on its own. Whichever runs
    first, the frames read after a browser's first frame are that browser's until the next one's first:
    one condition decides whose frame is taken (``BrowserMicrophone._put``)."""
    microphone = BrowserMicrophone(RATE, SAMPLES)
    turns, frames_per_turn = 60, 40
    read: list[Frame] = []
    reader = threading.Thread(target=lambda: [read.append(frame) for frame in iter(microphone.read, None)], daemon=True)
    reader.start()

    def browser(number: int, go: threading.Event, taken: threading.Event) -> None:
        go.wait(EVENT_S)  # the browser before it is in the middle of its frames
        sender = microphone.sender(RATE, SAMPLES)
        taken.set()
        for _ in range(frames_per_turn):
            sender.put(_frame(number))

    events = [threading.Event() for _ in range(turns + 1)]
    browsers = [
        threading.Thread(target=browser, args=(number, events[number], events[number + 1]), daemon=True)
        for number in range(turns)
    ]
    for thread in browsers:
        thread.start()
    events[0].set()
    for thread in browsers:
        thread.join(EVENT_S)
    assert not any(thread.is_alive() for thread in browsers)
    microphone.end()
    reader.join(EVENT_S)
    assert not reader.is_alive()
    # Each browser's frames stand together, in the order the browsers took over, each run led by the
    # frame that begins it. (A browser whose frames were all dropped by the next one's take-over is
    # missing; the ring is read as fast as it fills.)
    numbers = [frame.pcm[0] for frame in read]
    assert numbers == sorted(numbers), "a frame of an earlier browser was read after a later browser's"
    starts = [index for index, frame in enumerate(read) if frame.begins]
    assert [numbers[index] for index in starts] == sorted(set(numbers))
    assert all(index == 0 or numbers[index] != numbers[index - 1] for index in starts)


# -- the Listener: one microphone from its start to its stop ------------------------------------------


class Heard:
    """What a Listener reports, as events a test waits on."""

    def __init__(self) -> None:
        self.loud = threading.Event()  # a frame at the tone's level was reported
        self.quiet = threading.Event()  # a frame below it was reported

    def on_level(self, level: float, speaking: bool) -> None:
        (self.loud if level >= LOUD else self.quiet).set()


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


def _send(sender: BrowserSender, frames: int = 25) -> None:
    for number in range(frames):
        sender.put(TONE[number * SAMPLES * 2:(number + 1) * SAMPLES * 2])


def test_a_listener_for_the_browser_reads_what_browsers_send_and_never_opens_this_machines_microphone(monkeypatch):
    device = _device(monkeypatch)
    heard = Heard()
    listener = Listener(NeverAsked(), settings=load_settings(), browser=True).start(on_level=heard.on_level)
    try:
        assert listener.opened.wait(EVENT_S) and listener.error is None
        microphone = listener.sound
        assert isinstance(microphone, BrowserMicrophone) and (microphone.rate, microphone.samples) == (RATE, SAMPLES)
        first = microphone.sender(RATE, SAMPLES)
        _send(first)
        assert heard.loud.wait(EVENT_S)  # the browser's frames went the microphone's way: offset, level, voice detector
        first.end()  # the browser's page was closed: the listener waits, on the same microphone
        heard.loud.clear()
        second = microphone.sender(RATE, SAMPLES)  # and the live view drawn in a browser again
        _send(second)
        assert heard.loud.wait(EVENT_S)
        assert listener.sound is microphone and listener.error is None and listener.overflows == 0
    finally:
        listener.stop()
    assert second.ended and not any(thread.is_alive() for thread in listener._threads)
    assert microphone.sender(RATE, SAMPLES) is None  # a stopped listener's microphone takes no browser
    assert device.empty()  # this machine's sound device was never asked for


def test_a_listener_for_this_machine_reads_its_microphone_and_has_nothing_a_browser_could_send_to(monkeypatch):
    device = _device(monkeypatch)
    heard = Heard()
    listener = Listener(NeverAsked(), settings=load_settings()).start(on_level=heard.on_level)
    try:
        assert listener.opened.wait(EVENT_S) and listener.error is None
        assert isinstance(listener.sound, MachineMicrophone) and not hasattr(listener.sound, "sender")
        assert device.get(timeout=EVENT_S) == "opened"
        assert heard.quiet.wait(EVENT_S) and not heard.loud.is_set()  # the stand-in device's silence is read
    finally:
        listener.stop()
    assert device.get(timeout=EVENT_S) == "closed" and device.empty()
    assert not any(thread.is_alive() for thread in listener._threads)


def test_a_listener_whose_microphone_cannot_be_opened_says_why_and_stops(monkeypatch):
    device = _device(monkeypatch, error="no such device")
    listener = Listener(NeverAsked(), settings=load_settings()).start()
    try:
        assert listener.opened.wait(EVENT_S) and listener.error == "no such device"
        assert device.get(timeout=EVENT_S) == "refused"
    finally:
        listener.stop()
    assert not any(thread.is_alive() for thread in listener._threads) and device.empty()


def test_a_listener_with_a_thread_that_does_not_end_says_so_instead_of_returning_as_if_stopped(monkeypatch):
    """``DemoStack.close`` says "stopped" for a listener whose ``stop`` returns: it has to raise when a
    thread (a request that Gemma has not answered) still runs. A second stop, once it has ended, returns."""
    device = _device(monkeypatch)
    listener = Listener(NeverAsked(), settings=load_settings()).start()
    release = threading.Event()
    stuck = threading.Thread(target=release.wait, daemon=True, name="stuck-request")
    stuck.start()
    listener._threads.append(stuck)
    try:
        assert listener.opened.wait(EVENT_S) and listener.error is None
        with pytest.raises(RuntimeError, match="stuck-request still running 0.2 s after the stop"):
            listener.stop(timeout_s=0.2)
        assert not any(thread.is_alive() for thread in listener._threads[:2])  # its own two threads ended
    finally:
        release.set()
        listener.stop()
    assert not any(thread.is_alive() for thread in listener._threads)
    assert device.get(timeout=EVENT_S) == "opened" and device.get(timeout=EVENT_S) == "closed"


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


def _spoken(listener_calls: queue.Queue, sender: BrowserSender, lead_s: float = 0.1) -> Speaker:
    """The recorded sentence into ``sender``: its first tenth of a second at once, as a browser's
    frames that were under way arrive, the rest at the sample clock's pace."""
    pcm, _ = monologue(SyntheticVoice(), ["put the green cube in the bin"], RATE, lead_s=lead_s, tail_s=0.5)
    first = 5 * SAMPLES * 2
    for at in range(0, first, SAMPLES * 2):
        sender.put(pcm[at:at + SAMPLES * 2])
    return Speaker(sender.put, pcm[first:], RATE, SAMPLES)


def test_a_sentence_that_begins_in_a_browsers_first_frames_is_acted_on(monkeypatch):
    """The sound before a browser's first frame is dropped, and an answer about sound from before that
    break is not acted on: the break has to lie before the first frame, which is kept. (It lay after
    the first frames: the first sentence spoken into a browser was asked about and then not acted on,
    2026-12-16.)"""
    device = _device(monkeypatch)
    calls: queue.Queue = queue.Queue()
    gemma = HeardGemma()
    listener = Listener(gemma, settings=load_settings(), browser=True).start(on_call=lambda call, seconds: calls.put(call))
    speaker = None
    try:
        speaker = _spoken(calls, listener.sound.sender(RATE, SAMPLES))
        call = calls.get(timeout=SPOKEN_S)  # one bounded wait for the listener's own report of a command
        assert call.intent is Intent.PICK_PLACE and call.params == {"object": "green cube", "place": "bin"}
        assert listener.overflows == 0 and len(gemma.sounds[0]) >= RATE // 2
    finally:
        if speaker is not None:
            speaker.stop()
        listener.stop()
    assert device.empty()


def test_a_sentence_spoken_by_the_browser_that_has_just_taken_over_is_acted_on(monkeypatch):
    """A second browser's first frames follow the first one's sound in the listener's read. They begin
    a sound of their own: what the first one sent is dropped, the second one's sentence is whole."""
    _device(monkeypatch)
    heard, calls = Heard(), queue.Queue()
    gemma = HeardGemma()
    listener = Listener(gemma, settings=load_settings(), browser=True).start(
        on_level=heard.on_level, on_call=lambda call, seconds: calls.put(call))
    speaker = None
    try:
        first = listener.sound.sender(RATE, SAMPLES)
        _send(first)  # a tone: no speech, nothing is asked
        assert heard.loud.wait(EVENT_S) and not gemma.sounds
        speaker = _spoken(calls, listener.sound.sender(RATE, SAMPLES))
        assert first.ended
        call = calls.get(timeout=SPOKEN_S)
        assert call.params == {"object": "green cube", "place": "bin"} and listener.overflows == 0
        # What "Gemma" was asked about is the second browser's sound alone: the tone is 0.3 of full
        # scale throughout, the recorded sentence has quiet in it.
        asked = gemma.sounds[0]
        assert (np.abs(asked[:SAMPLES]) < 0.05).all(), "the first browser's tone stands in front of the sentence"
    finally:
        if speaker is not None:
            speaker.stop()
        listener.stop()


# -- the demo's stack: whose microphone, decided once -------------------------------------------------


def _stack(session):
    from so101_smolvla_sam3.demo import DemoStack

    stack = DemoStack()
    stack.session, stack.client = session, NeverAsked()
    return stack


def test_in_a_kernel_of_the_notebooks_server_the_stack_listens_to_the_browser_and_says_how_to_turn_it_on(monkeypatch):
    """``DemoStack.listen``, as the live cell calls it, in a kernel whose server passes a browser's sound on."""
    monkeypatch.setenv(RELAY_ENV, RELAY_ROUTE)
    device = _device(monkeypatch)
    _, _, session = _session()
    stack = _stack(session)
    try:
        assert session.hear_browser is None  # before the live cell listens nobody takes a browser's sound
        assert stack.listen() is True
        assert isinstance(stack.listener.sound, BrowserMicrophone)
        assert session.voice.available and session.voice.error is None and session.voice.source == "browser"
        # No browser sends yet: the voice meter's line says so and where the reason stands. The
        # transcript and the sentence the live cell prints say whose microphone it is; neither names
        # a button, there is none.
        assert voice_state(session.voice, session.voice.time + 10) == (BROWSER_OFF, RED)
        assert BROWSER_OFF == "microphone off: see under the picture"
        assert _kinds(session, "note")[-1] == LISTENING["browser"] and stack.how_to_speak == HOW_TO_SPEAK["browser"]
        for says in (LISTENING["browser"], HOW_TO_SPEAK["browser"]):
            assert "the microphone of the browser that shows this view" in says
            assert "press" not in says and "button" not in says
        assert "allow it when your browser asks" in HOW_TO_SPEAK["browser"]

        sender = session.hear_browser(RATE, SAMPLES)
        assert isinstance(sender, BrowserSender) and session.hear_browser(48000, 960) is None
        # The live cell run again: the same listener, and the browser that sends goes on sending.
        first = stack.listener
        assert stack.listen() is True and stack.listener is first and not sender.ended
    finally:
        if stack.listener is not None:
            stack.listener.stop()
        session.close()
    assert device.empty()  # this machine's sound device was never asked for


@pytest.mark.parametrize("error", [None, "no such device"])
def test_in_any_other_kernel_the_stack_listens_to_this_machine_and_takes_no_browsers_sound(monkeypatch, error):
    """A kernel of VS Code or Cursor, or of a terminal: no server passes a browser's sound on."""
    monkeypatch.delenv(RELAY_ENV, raising=False)
    device = _device(monkeypatch, error)
    _, _, session = _session()
    stack = _stack(session)
    try:
        assert stack.listen() is (error is None)
        assert isinstance(stack.listener.sound, MachineMicrophone) and session.hear_browser is None
        assert session.voice.error == error and session.voice.source == ""
        if error is None:
            assert device.get(timeout=EVENT_S) == "opened"
            assert _kinds(session, "note")[-1] == LISTENING[""] and stack.how_to_speak == HOW_TO_SPEAK[""]
        else:
            assert device.get(timeout=EVENT_S) == "refused"
            assert voice_state(session.voice, session.voice.time) == ("no microphone: no such device", RED)
            assert _kinds(session, "error")[-1] == "no microphone: type a command"
            assert stack.how_to_speak == "No microphone could be opened: type a command into the box."
        # The live cell run again: the same listener while the microphone is open, a new one after
        # one that could not open it.
        first = stack.listener
        assert stack.listen() is (error is None)
        assert (stack.listener is first) is (error is None)
    finally:
        if stack.listener is not None:
            stack.listener.stop()
        session.close()


# -- the picture says whose microphone it is --------------------------------------------------------


def test_the_voice_meters_line_names_the_browser_and_says_when_its_microphone_is_off():
    _, _, session = _session()
    try:
        session.microphone_opened(MachineMicrophone(RATE, SAMPLES))
        assert session.voice.source == "" and _kinds(session, "note")[-1] == LISTENING[""]
        session.on_level(0.2, False)
        assert voice_state(session.voice, session.voice.time)[0] == "listening"
        assert voice_state(session.voice, session.voice.time + 10) == ("no microphone signal", RED)

        session.microphone_opened(BrowserMicrophone(RATE, SAMPLES))
        assert session.voice.source == "browser" and _kinds(session, "note")[-1] == LISTENING["browser"]
        session.on_level(0.2, False)
        assert voice_state(session.voice, session.voice.time)[0] == "listening (browser)"
        session.on_level(0.8, True)
        assert voice_state(session.voice, session.voice.time)[0] == "hearing you (browser)"
        session.on_busy(True)
        assert voice_state(session.voice, session.voice.time)[0] == "asking Gemma... (browser)"
        # No frame for longer than the meter's silence time: the browser no longer sends.
        assert voice_state(session.voice, session.voice.time + 10) == (BROWSER_OFF, RED)

        session.microphone_failed("no such device")
        assert session.voice.source == "" and not session.voice.available
        assert voice_state(session.voice, session.voice.time) == ("no microphone: no such device", RED)
        assert _kinds(session, "error")[-1] == "no microphone: type a command"
    finally:
        session.close()


def test_a_browsers_microphone_from_which_no_frame_has_come_reads_as_off():
    assert voice_state(VoiceLevel(available=True, source="browser", time=100.0), 110.0) == (BROWSER_OFF, RED)
    assert voice_state(VoiceLevel(available=True, source="browser"), 110.0) == (BROWSER_OFF, RED)


def test_what_the_microphones_thread_and_the_requests_thread_report_does_not_overwrite_each_other():
    """The level comes from the microphone thread, "a request is under way" from the request thread:
    both write the session's one voice state, each its own fields, and neither writes back what the
    other has just changed."""
    _, _, session = _session()
    rounds = 20000
    try:
        def levels() -> None:
            for number in range(rounds):
                session.on_level(number / rounds, False)

        def requests() -> None:
            for number in range(rounds):
                session.on_busy(number % 2 == 0)
                assert session.voice.busy is (number % 2 == 0), f"round {number}: the level's writer wrote the old value back"

        failed: list[BaseException] = []

        def run(what) -> None:
            try:
                what()
            except BaseException as error:
                failed.append(error)

        threads = [threading.Thread(target=run, args=(what,), daemon=True) for what in (levels, requests)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(EVENT_S)
        assert not any(thread.is_alive() for thread in threads)
        assert not failed, failed[0]
        assert session.voice.level == (rounds - 1) / rounds
    finally:
        session.close()
