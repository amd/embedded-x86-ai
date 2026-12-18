"""The live session: the microphone, Silero voice activity detection (VAD), rolling windows, Gemma.

Made for a floor where someone is always talking: nothing waits for the
speaker to stop. Frames of 20 ms arrive from the microphone. A constant offset
is taken out of them, and Silero with a level threshold decides whether a
frame is speech; that only decides whether there is something to send. Gemma
answers one request at a time, and the moment it has finished one it gets the
newest ``window_s`` seconds of sound, as long as speech has arrived that no
earlier window held (``continuous.RollingAudio``). In a quiet room nothing is
sent; while people talk the requests follow each other without a gap. Nothing
waits for a length of talk or of silence.

A window is sent only up to the loud speaker's last short pause, so that it
does not end inside a sentence, and only when it holds speech before that
pause that no earlier window held (the silence in front of a sentence that
has just begun is not sent: by the voice detector's word on every frame);
from its first pause on when it begins inside speech; with everything silenced
that is much quieter than its loud speech (``quiet_gate_db``: talk in the
background); and raised to a fixed level.

Overlapping windows hold the same sentence several times.
``continuous.CommandFilter`` decides what is delivered: a command once per
spoken sentence, ``stop`` every time. A pick command without a place, from a
window after which the speaker went on ("pick up the small red cube", pause,
"and put it in the box"), waits: the next window is asked about with the sound
from that window's start, as far back as the longest sound a request carries
(``longest_sound_s`` of the ``request`` section), and its answer is delivered.

A delivered command is reported twice: its call the moment Gemma has written
it, the whole answer with the words heard when that is complete. A command
that is not delivered (the same sentence again, a pick that waits, a pick
without an object) is not read to its end; "none" has no words after it and
ends by itself (``client.GemmaClient``). The parameters are the
``listening`` section of ``configs/voice.toml``. Nothing here sleeps: the
microphone read blocks on sound, the request thread blocks on the buffer's
condition.

Whose microphone. The Listener reads one microphone from its start to its
stop. That is this machine's (``MachineMicrophone``), or, where the notebooks'
server passes a browser's sound on, the microphone of the browser that shows
the live view (``BrowserMicrophone``): a person whose browser runs on another
computer is not heard by this machine (2026-12-16). Which of the two is
decided once, when the listening starts (``DemoStack.listen``). Both give
frames of 20 ms at the sample rate of the settings, and everything after the
read is the same code for both.

This is the listening of ``~/GitHub/voice_intent`` (``gemma_robot_voice.py``
and ``continuous.py`` at its commit ``4161915``), taken over on 2026-11-27 on
the user's word. Until then the session sent one utterance per sentence, when
the speaker had been silent for 0.4 s. That project is now
``~/GitHub/listening_and_seeing``; its changes up to commit ``3853d9d`` were
taken over on 2026-12-14 (nothing waits in a quiet room; the tail of a
sentence that the window before held is not asked about again).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from array import array
from collections import deque
from typing import Callable, NamedTuple

import numpy as np
from scipy.signal import lfilter, lfilter_zi

from so101_smolvla_sam3.voice.client import GemmaClient
from so101_smolvla_sam3.voice.continuous import FRAME_MS, AudioWindow, Call, CommandFilter, RollingAudio
from so101_smolvla_sam3.voice.intents import Intent, ParsedCommand
from so101_smolvla_sam3.voice.settings import Settings, load_settings, silero_model
from so101_smolvla_sam3.voice.speech import wav_bytes

logger = logging.getLogger(__name__)

LOUD_PERCENTILE = 95  # "the loud speech" of a sound is the level one frame in twenty exceeds
PAUSE_DB = 16.0  # a pause is this much quieter than the loud speech: an unstressed syllable is not
PAUSE_MS = 200  # and lasts at least this long


def dbfs(pcm: bytes) -> float:
    """Level of one int16 PCM frame, in decibels relative to full scale."""
    values = array("h", pcm)
    rms = math.sqrt(sum(x * x for x in values) / max(1, len(values)))
    return 20 * math.log10(max(rms / 32768, 1e-6))


class OffsetRemover:
    """Takes a constant offset out of the microphone's samples, frame after frame.

    This machine's built-in microphone delivers samples around +1028, not around 0 (measured
    2026-11-23: the mean alone reads -30.1 dBFS, the room without it -59.8 dBFS). With the
    offset in, the level of every frame reads about -30 dBFS whatever is said, and it is in
    the sound the detector and Gemma get. A first-order high-pass with its corner near 13 Hz
    at 16 kHz, far below speech; it starts settled on the first sample, so there is no thump.
    """

    def __init__(self, pole: float = 0.995) -> None:
        self._b, self._a = (1.0, -1.0), (1.0, -pole)
        self.reset()

    def reset(self) -> None:
        self._state = None

    def feed(self, pcm: bytes) -> bytes:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
        if self._state is None:
            self._state = lfilter_zi(self._b, self._a) * samples[0]
        cleaned, self._state = lfilter(self._b, self._a, samples, zi=self._state)
        return np.clip(np.round(cleaned), -32768, 32767).astype("<i2").tobytes()


# ---- a window on its way to Gemma ----------------------------------------------------------------

def _loud_frames(pcm: bytes, sample_rate: int, gate_db: float) -> tuple[np.ndarray, np.ndarray]:
    """(the samples as whole 20 ms frames, which of them are within gate_db of the loud speech)."""
    frame = sample_rate * FRAME_MS // 1000
    samples = np.frombuffer(pcm, dtype="<i2")
    whole = len(samples) // frame
    frames = samples[: whole * frame].astype(np.float64).reshape(whole, frame)
    level = 20 * np.log10(np.maximum(np.sqrt((frames ** 2).mean(axis=1)) / 32768, 1e-6))
    return frames, level >= np.percentile(level, LOUD_PERCENTILE) - gate_db


def up_to_last_pause(
    pcm: bytes, sample_rate: int, gate_db: float = PAUSE_DB, min_pause_ms: int = PAUSE_MS, least_ms: int = 500,
    speech: list[bool] | None = None,
) -> bytes:
    """The window up to the loud speaker's last pause, so that it does not end inside a sentence.

    A window is cut from the microphone at the moment Gemma is free, wherever the speaker is:
    "put the red cube" is then a command of its own, with the place missing (measured in
    voice_intent). A pause is ``min_pause_ms`` in a row that are quieter than the window's loud
    speech by more than ``gate_db`` (16 dB: at 8 dB the quiet syllables inside a sentence
    counted as pauses, and a window cut there gave "red apple" for "red cube"); what follows
    the last one is left for the next window, which holds it whole. This looks back at pauses
    that have happened; it waits for none. A window that ends in a pause, or holds none, or
    would keep less than ``least_ms``, is sent as it is.

    ``speech``: for each 20 ms frame of the window, whether the voice detector took it for
    speech. The loud speech is the level one frame in twenty exceeds. When less than a
    twentieth of the window is speech (a sentence that has just begun in a quiet room), that
    level is the room's, every frame counts as loud and no pause is found: the window went
    out whole with one syllable at its end (measured in listening_and_seeing, 2026-12-13: 2
    of 13 requests sent while a sentence was being spoken). There, and only there, the
    detector's word stands in for the loudness: the pause is the silence in front of the
    speech. Beside a second voice more than a twentieth is speech, and the loudness decides
    as without ``speech``.
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame:
        return pcm
    _, loud = _loud_frames(pcm, sample_rate, gate_db)
    if speech is not None:
        if len(speech) != len(loud):
            raise ValueError("speech must say for every 20 ms frame of the window whether it is speech")
        if sum(speech) * 100 <= len(loud) * (100 - LOUD_PERCENTILE):
            loud = np.asarray(speech, dtype=bool)
    need, quiet_run = max(1, round(min_pause_ms / FRAME_MS)), 0
    if not loud[-need:].any():
        return pcm  # it ends in a pause
    for index in range(len(loud) - 1, -1, -1):
        quiet_run = 0 if loud[index] else quiet_run + 1
        if quiet_run == need:
            keep = index + need  # up to the end of that pause
            return pcm[: keep * frame * 2] if keep * FRAME_MS >= least_ms else pcm
    return pcm


def from_first_pause(
    pcm: bytes, sample_rate: int, gate_db: float = PAUSE_DB, min_pause_ms: int = PAUSE_MS, least_ms: int = 500,
    held_before_s: float = 0.0,
) -> bytes:
    """The window from the loud speaker's first pause on, when it begins inside speech.

    A rolling window begins wherever the sound of three seconds ago was: often in the last
    word of the sentence before the command. Gemma follows what a window begins with (measured
    in voice_intent: the same command, whole in both windows, was answered with 0.18 s of the
    previous word before it and not with 0.16 s). A window that begins inside loud speech is
    sent from the end of the first pause in it; one that begins in a pause, holds none, or
    would keep less than ``least_ms``, is sent as it is.

    Sound with nothing loud behind that first pause is the end of a sentence. It is sent as it
    is, so a sentence longer than the window is asked about by its end. It is cut all the same
    when the speech in front of the pause ended within the sound's first ``held_before_s``
    seconds: the window before this one held that speech to its end
    (``AudioWindow.held_before_s``). Measured in listening_and_seeing with the real Gemma
    (2026-12-13): beside a second voice, a window that began inside "hold this pencil for me"
    two seconds after that sentence had given its command was answered with a pick of the
    pencil, from the words "pencil for me".
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame:
        return pcm
    _, loud = _loud_frames(pcm, sample_rate, gate_db)
    need, quiet_run = max(1, round(min_pause_ms / FRAME_MS)), 0
    if not loud[:need].any():
        return pcm  # it begins in a pause
    for index, is_loud in enumerate(loud):
        quiet_run = 0 if is_loud else quiet_run + 1
        if quiet_run == need:
            rest = len(loud) - (index + 1)
            # Half of the pause stays in front: a sentence that starts at a clip's first sample is heard badly.
            start = index + 1 - need // 2
            asked_before = (index + 1 - need) * FRAME_MS / 1000 <= held_before_s
            cut = rest * FRAME_MS >= least_ms and (loud[index + 1:].any() or asked_before)
            return pcm[start * frame * 2:] if cut else pcm
    return pcm


def foreground(pcm: bytes, sample_rate: int, gate_db: float, hang_ms: int = 100) -> bytes:
    """Silence what is much quieter than the window's loud speech: talk in the background.

    Gemma follows the speech a clip begins with, also when a command spoken later in it is
    much louder (measured in voice_intent: a second voice 20 dB under the command, 5 of 10
    commands right; with this gate at 8 dB, 8 of 10). A 20 ms frame stays when its level is
    within ``gate_db`` of the level one frame in twenty exceeds, or when such a frame lies
    within ``hang_ms`` of it (the quiet sounds inside a word); every other frame becomes
    silence. A window that holds background talk alone keeps it: it is then the loudest speech
    there is, and Gemma answers "none" to it.
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame:
        return pcm
    frames, loud = _loud_frames(pcm, sample_rate, gate_db)
    hang = max(0, round(hang_ms / FRAME_MS))
    keep = np.convolve(loud, np.ones(2 * hang + 1), "same") > 0
    return (frames * keep[:, None]).astype("<i2").tobytes() + pcm[len(frames) * frame * 2:]


def at_level(pcm: bytes, peak: float, most_gain: float) -> bytes:
    """The sound scaled so that its loud samples reach ``peak`` of full scale, by ``most_gain`` at most.

    Gemma hears quiet sound worse (measured 2026-11-23: at a tenth of the synthetic test
    voice's level a "green" became "blue"), and this machine's microphone is quiet: speech
    frames at -43 dBFS in the median. "Loud" is the level only one sample in a thousand
    exceeds, so a click does not set the scale; what exceeds full scale after it is clipped.
    Silence stays silence: there is a most gain.
    """
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    loud = float(np.percentile(np.abs(samples), 99.9)) if samples.size else 0.0
    if loud <= 0.0:
        return pcm
    gain = min(most_gain, peak * 32767 / loud)
    return np.clip(np.round(samples * gain), -32768, 32767).astype("<i2").tobytes()


def window_wav(window: AudioWindow, quiet_gate_db: float, sent_peak: float, most_gain: float) -> bytes:
    """The window as Gemma gets it, the bytes of a WAV file: from its first pause on when it
    begins inside speech (also when only the tail of a sentence the window before held lies
    in front of that pause), background talk silenced, raised to the level Gemma was measured
    with. (The cut at the speaker's last pause is made where the window is taken.)"""
    pcm = from_first_pause(window.pcm, window.sample_rate, held_before_s=window.held_before_s)
    pcm = at_level(foreground(pcm, window.sample_rate, quiet_gate_db), sent_peak, most_gain)
    return wav_bytes(pcm, window.sample_rate)


class Silero:
    """Streaming Silero VAD (voice activity detection) on the CPU, run by ONNX Runtime: the model
    file of the silero-vad package, convolution layers followed by an LSTM whose state is carried
    from chunk to chunk (read from the file on 2026-12-01: Conv, Relu, LSTM and Sigmoid operators,
    a state of two vectors of 128)."""

    def __init__(self, threshold: float) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(silero_model()), providers=("CPUExecutionProvider",), sess_options=options,
        )
        self._outputs = tuple(item.name for item in self._session.get_outputs())
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(64, dtype=np.float32)
        self.prob = 0.0

    def feed(self, pcm: bytes, sample_rate: int) -> float:
        """The probability of speech after this frame."""
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        stride = max(1, sample_rate // 16000)
        if stride > 1:
            samples = samples[::stride]
        self._buffer = np.concatenate((self._buffer, samples))
        while self._buffer.size >= 512:
            chunk = self._buffer[:512]
            audio = np.concatenate((self._context, chunk))[np.newaxis]
            outputs = self._session.run(
                self._outputs, {"input": audio, "state": self._state, "sr": np.array(16000, np.int64)},
            )
            self._state, self._context = outputs[1], chunk[-64:]
            self.prob = float(outputs[0].reshape(-1)[0])
            self._buffer = self._buffer[512:]
        return self.prob


def _parsed(call: Call) -> ParsedCommand:
    """A call of the filter as the answer it came from, without words heard."""
    command, thing, place = call
    params = {key: value for key, value in (("object", thing), ("place", place)) if value}
    return ParsedCommand(Intent.from_string(command), params)


RING_S = 2.0  # a browser's sound waits at most this long for the microphone thread
LATE_S = 1.0  # a frame this far behind its place on the sample clock: the sound did not go on without a break
LEAD_S = 0.25  # or this far ahead of it


class Frame(NamedTuple):
    """One frame of 20 ms as the microphone thread reads it."""

    pcm: bytes
    time: float  # the monotonic second at which the frame ended
    broke: str | None = None  # why sound was lost before this frame, when some was
    begins: bool = False  # a sound begins with this frame: it continues nothing


class MachineMicrophone:
    """This machine's own microphone, one frame per read."""

    name = "this machine's microphone"
    label = ""  # what the picture adds to the voice meter's line: nothing, it is the microphone by default

    def __init__(self, rate: int, samples: int, device=None) -> None:
        self.rate, self.samples, self.device = rate, samples, device
        self._ended = threading.Event()
        self._stream = None

    def open(self) -> None:
        import sounddevice

        # latency "low": the sound library's default for input is its "high" figure (34.8 ms
        # against 8.7 ms on this machine's default device, read from the library 2026-11-23).
        stream = sounddevice.RawInputStream(
            samplerate=self.rate, blocksize=self.samples, channels=1, dtype="int16", device=self.device,
            latency="low",
        )
        stream.__enter__()
        self._stream = stream

    def read(self) -> Frame | None:
        """The next frame; None once ``end`` was called. Blocks on sound: for one frame at most."""
        if self._ended.is_set():
            return None
        buffer, overflow = self._stream.read(self.samples)
        return Frame(bytes(buffer), time.monotonic(), "the microphone's buffer overflowed" if overflow else None)

    def end(self) -> None:
        self._ended.set()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.__exit__(None, None, None)
            self._stream = None


class BrowserMicrophone:
    """The microphone of the browser that shows the live view, in place of this machine's.

    A listener reads one microphone from its start to its stop: this one where the notebooks'
    server passes a browser's sound on (``DemoStack.listen``). There the person sits at the
    browser, which may run on another computer, where this machine's microphone does not hear
    them (2026-12-16). Nothing changes over between two microphones while the listener runs.

    A browser sends from the moment it has drawn the live view (``sender``; ``demo_view`` starts
    its microphone there), and stops when the view or the page is closed. Between two senders the read blocks:
    no frame arrives, and the picture's voice meter says that the microphone is off. One sender
    at a time: a second one (another tab, the page loaded again) ends the first, and the frames
    the first had sent are dropped.

    Everything here is under one condition: who the sender is, the frames that wait, the sample
    clock and the end. A frame is taken from the sender of that moment or not at all, so the
    frames of two browsers never mix, whichever thread runs first.

    Between the sender and the microphone thread is a ring of ``RING_S`` seconds, fixed in size.
    ``BrowserSender.put`` never waits for the reader: when the ring is full, what it holds is
    dropped and the sound starts again with the new frame, as after a device's overflow.

    A frame's time is its place on the sample clock, not its arrival: the frames come through a
    connection that delivers them in bursts, and the windows cut from them are measured by these
    times. The clock starts at a sender's first frame and advances by one frame per frame. A
    frame that arrives more than ``LATE_S`` after its place (the connection stood still, or the
    browser stopped capturing for a while) or more than ``LEAD_S`` before it (the clock had been
    started on a late frame) means that the sound did not follow its clock: it is marked as a
    break, and the clock starts again at that arrival.
    """

    name = "the browser's microphone"
    label = "browser"  # what the picture adds to the voice meter's line

    def __init__(self, rate: int, samples: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.rate, self.samples = rate, samples
        self.frame_bytes, self.frame_s = samples * 2, samples / rate
        self._ring: deque[Frame] = deque()
        self._room = max(1, round(RING_S / self.frame_s))
        self._changed = threading.Condition()
        self._clock = clock
        self._sender: BrowserSender | None = None  # who sends now
        self._next: float | None = None  # the sample clock: the next frame's time; None before a sender's first frame
        self._ended = False

    def sender(self, rate: int, samples: int) -> "BrowserSender | None":
        """A browser begins to send, ``samples`` to a frame at ``rate``: what it writes its frames
        into. The sender before it is ended. None when these are not this microphone's frames, or
        the microphone has ended."""
        if (rate, samples) != (self.rate, self.samples):
            return None
        with self._changed:
            if self._ended:
                return None
            before, new = self._sender, BrowserSender(self)
            self._sender = new
            self._ring.clear()  # what the sender before it sent is not this one's sound
            self._next = None
        if before is not None:
            before.end()
        return new

    @property
    def sending(self) -> bool:
        """Whether a browser sends now."""
        with self._changed:
            return self._sender is not None

    def open(self) -> None:
        """Nothing to open: the sound comes when a browser sends it."""

    def read(self) -> Frame | None:
        """The next frame; None once the microphone has ended. Blocks until a browser has sent a
        frame, for as long as none sends, or until the end."""
        with self._changed:
            self._changed.wait_for(lambda: self._ring or self._ended)
            return None if self._ended else self._ring.popleft()

    def end(self) -> None:
        """The listener stops: no more frames are read, and the sender is ended. A second call does nothing."""
        with self._changed:
            if self._ended:
                return
            self._ended = True
            sender, self._sender = self._sender, None
            self._ring.clear()
            self._changed.notify_all()
        if sender is not None:
            sender.end()

    def close(self) -> None:
        self.end()

    # -- for its senders, each under the condition ---------------------------------------------

    def _put(self, sender: "BrowserSender", pcm: bytes) -> bool:
        """One frame of ``sender``; False when it is not the one that sends now (its frame is dropped)."""
        now = self._clock()
        with self._changed:
            if self._sender is not sender:
                return False
            begins, broke = self._next is None, None
            if begins:
                self._next = now
            elif now - self._next > LATE_S:
                broke = f"a frame of the browser's microphone came {now - self._next:.2f} s after its time"
            elif self._next - now > LEAD_S:
                broke = f"a frame of the browser's microphone came {self._next - now:.2f} s before its time"
            if len(self._ring) >= self._room:
                # The frames that waited are dropped. Had the sender's first one been among them,
                # this one begins the sound in its place.
                begins = begins or any(frame.begins for frame in self._ring)
                self._ring.clear()
                broke = f"the browser's microphone was not read for {RING_S:.0f} s"
            if broke is not None:
                self._next = now
                sender.breaks += 1
            self._ring.append(Frame(pcm, self._next, broke, begins))
            self._next += self.frame_s
            sender.frames += 1
            self._changed.notify()
            return True

    def _left(self, sender: "BrowserSender") -> None:
        """``sender`` has ended: nobody sends, unless another has taken over already."""
        with self._changed:
            if self._sender is sender:
                self._sender = None


class BrowserSender:
    """One browser while it sends its microphone's sound: from the live view's start of it to the
    end of the connection, or the moment another browser takes over."""

    def __init__(self, microphone: BrowserMicrophone) -> None:
        self._microphone = microphone
        self.frame_bytes = microphone.frame_bytes
        self._state = threading.Lock()
        self._ended = False
        self._on_end: list[Callable[[], None]] = []
        self.frames = 0  # frames taken from it
        self.breaks = 0  # of them, marked as a break

    def put(self, frame: bytes) -> None:
        """One frame from the browser. After the end, or once another browser sends, it is dropped."""
        self._microphone._put(self, frame)

    def when_ended(self, call: Callable[[], None]) -> None:
        """``call()`` runs once when this sender ends, on the thread that ends it; at once if it has."""
        with self._state:
            ended = self._ended
            if not ended:
                self._on_end.append(call)
        if ended:
            call()

    @property
    def ended(self) -> bool:
        return self._ended

    def end(self) -> None:
        """No more frames: by the browser (its connection closed), by another browser that takes
        over, by the view that closes, or by the listener's stop. A second call does nothing."""
        with self._state:
            if self._ended:
                return
            self._ended = True
            calls, self._on_end = self._on_end, []
        self._microphone._left(self)
        for call in calls:
            call()


class Listener:
    """The microphone thread and the request thread that feed Gemma through ``client``.

    It reads one microphone from ``start`` to ``stop``: this machine's (``MachineMicrophone``), or
    with ``browser=True`` the one of the browser that shows the live view (``BrowserMicrophone``,
    as ``sound``)."""

    def __init__(
        self, client: GemmaClient, *, device=None, settings: Settings | None = None, browser: bool = False,
    ) -> None:
        self.client = client
        self.settings = settings or load_settings()
        listening = self.settings.listening
        self.device = device if device is not None else listening.get("mic_device")
        self.opened = threading.Event()  # set once the microphone streams, or once ``error`` is set
        self.error: str | None = None  # why the microphone could not be opened
        self.overflows = 0  # breaks in the sound: a device's overflow, or a browser's sound off its clock
        self.transcribing = False
        self._stop = threading.Event()
        rate, window_s = int(listening["sample_rate"]), float(listening["window_s"])
        self.rate, self.samples = rate, rate * FRAME_MS // 1000
        self.sound = (
            BrowserMicrophone(rate, self.samples) if browser else MachineMicrophone(rate, self.samples, self.device)
        )
        # The newest sound, and what of it no window held yet. It cuts each window at the
        # speaker's last pause, with the voice detector's word on every frame, and knows what it
        # held back. More than the window is kept: a sentence that goes on after a window's cut
        # is asked about with the window before it in front, up to the longest sound a request
        # carries (it was twice the window, 6 s, which left the NPU's answer no room).
        self.audio = RollingAudio(
            rate, window_s, int(listening["min_voice_ms"]),
            history_s=float(self.settings.request["longest_sound_s"]),
            end_at_pause=lambda pcm, speech: up_to_last_pause(pcm, rate, speech=speech),
            pause_ms=PAUSE_MS,
        )
        # Used by the request thread only: it judges every answer, in order. A pick command
        # without a place waits when the speaker went on after the window's cut.
        self.calls = CommandFilter(always=(Intent.STOP.value,), none=Intent.UNKNOWN.value,
                                   extend=(Intent.PICK_PLACE.value,))
        self._threads: list[threading.Thread] = []

    def start(
        self, on_command: Callable[[ParsedCommand], None] | None = None, on_level=None, on_busy=None,
        on_call: Callable[[ParsedCommand, float], None] | None = None,
    ) -> "Listener":
        """Begin listening. A command that is delivered is reported twice, each once: ``on_call``
        receives the call (command, object, place) the moment Gemma has written it, with the seconds
        since the request began and without the words heard, which are still being written;
        ``on_command`` receives the whole answer, words included, when it is complete. (A pick
        command that waited for the rest of its sentence in vain is reported by ``on_call`` alone.)
        ``on_level`` gets the frame level in 0..1 and whether the frame counted as speech;
        ``on_busy`` whether a request is under way."""
        if any(thread.is_alive() for thread in self._threads):
            raise RuntimeError("listener is already running")
        requester = threading.Thread(
            target=self._request, args=(on_command, on_busy, on_call), daemon=True, name="gemma-audio",
        )
        microphone = threading.Thread(target=self._listen, args=(on_level,), daemon=True, name="microphone")
        self._threads = [requester, microphone]
        requester.start()
        microphone.start()
        return self

    def join(self, timeout: float | None = None) -> None:
        """Return when the microphone thread ends, by ``stop`` or by itself."""
        self._threads[1].join(timeout)

    def stop(self, timeout_s: float = 5.0) -> None:
        """End both threads and wait for them, at most ``timeout_s`` for each. Raises when one still
        runs then (a request that Gemma has not answered): the listener is not stopped, and the
        caller is told, not left to think it is."""
        self._stop.set()
        self.sound.end()  # the microphone thread's read returns
        self.audio.close()  # ends the request thread's wait for speech
        for thread in self._threads:
            thread.join(timeout=timeout_s)
        running = [thread.name for thread in self._threads if thread.is_alive()]
        if running:
            raise RuntimeError(f"{' and '.join(running)} still running {timeout_s:g} s after the stop")

    def _request(self, on_command, on_busy, on_call) -> None:
        listening = self.settings.listening
        max_age = float(listening["max_age_s"])
        quiet_gate_db = float(listening["quiet_gate_db"])
        sent_peak, most_gain = float(listening["sent_peak"]), float(listening["most_gain"])
        audio, calls = self.audio, self.calls
        while True:
            window = audio.next_window()  # blocks until there is speech no window held, or the stop
            if window is None or self._stop.is_set():
                return
            since = calls.waiting_since()
            if since is not None:  # a command waits for the rest of its sentence: ask about it whole
                window = audio.from_start(since, window)
            if on_busy is not None:
                on_busy(True)
            self.transcribing = True
            delivered = []  # the call of this window, when it is delivered

            def call_written(call: ParsedCommand, seconds: float, window: AudioWindow = window) -> bool:
                # Runs inside the request, while Gemma still writes the words it heard. False:
                # the words are not read, and Gemma is free for the next window sooner. (After
                # "none" there are no words, and the client reads that answer to its end.)
                age = time.monotonic() - window.end
                if not audio.current(window) or age > max_age:
                    logger.warning("an answer for sound %.1f s old, or from before a break, is not acted on", age)
                    return False
                released = calls.released_by(call.call)
                if released is not None and on_call is not None:
                    # The sentence did not go on as a pick command: the first half is delivered after all.
                    on_call(_parsed(released[0]), seconds)
                verdict = calls.judge(call.call, window)
                logger.info(
                    "window of %.2f s%s: %s -> %s, %.2f s after the request began, %.2f s after its last sample",
                    window.end - window.start, " (cut)" if window.cut else "", call.call, verdict, seconds, age,
                )
                if verdict != "command":
                    return False
                delivered.append(call)
                if on_call is not None:
                    on_call(call, seconds)
                return True

            try:
                command = self.client.parse_audio(
                    window_wav(window, quiet_gate_db, sent_peak, most_gain), on_call=call_written,
                )
            except Exception:
                if not self._stop.is_set():
                    logger.exception("Gemma audio request failed")
                continue
            finally:
                self.transcribing = False
                if on_busy is not None:
                    on_busy(False)
            if delivered and on_command is not None:
                on_command(command)

    def _listen(self, on_level) -> None:
        """The microphone thread: opens the microphone, reads it until the stop, closes it."""
        listening = self.settings.listening
        sound = self.sound
        try:
            vad = Silero(float(listening["vad_threshold"]))
            sound.open()
        except Exception as exc:
            self.error = str(exc)
            logger.error("The microphone or the voice activity detection could not be opened: %s", exc)
            self.opened.set()
            return
        self.opened.set()
        try:
            self._read(sound, vad, OffsetRemover(), float(listening["min_dbfs"]), on_level)
        finally:
            sound.close()

    def _read(self, sound, vad, offset, threshold: float, on_level) -> None:
        """Frame by frame, until ``sound`` ends or the stop."""
        rate = self.rate
        while not self._stop.is_set():
            frame = sound.read()  # blocks on sound
            if frame is None:
                return
            if frame.broke or frame.begins:
                # The sound before this frame does not continue into it: sound was lost, or
                # another browser's sound begins. What was collected is dropped, and an answer
                # about it is not acted on. The break lies where this frame begins, so the frame
                # itself is kept: a sentence that begins in a browser's first frames is heard
                # (2026-12-16, tests/test_demo_page_relay.py).
                if frame.broke:
                    self.overflows += 1
                    logger.warning("%s (%d so far); the sound so far is dropped", frame.broke, self.overflows)
                self.audio.reset(frame.time - self.samples / rate)
                vad.reset()
                offset.reset()
            # The offset comes out first: the level, the detector and Gemma get the sound itself.
            pcm = offset.feed(frame.pcm)
            level = dbfs(pcm)
            qualified = vad.feed(pcm, rate) >= vad.threshold and level >= threshold
            if on_level is not None:
                on_level(max(0.0, min(1.0, (level + 60) / 60)), qualified)
            self.audio.feed(pcm, qualified, frame.time)  # wakes the request thread when it waits for speech
