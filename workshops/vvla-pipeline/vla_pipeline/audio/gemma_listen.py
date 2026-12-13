# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The microphone's continuous buffer, and what of it Gemma is asked about.

Frames of 20 ms arrive from the microphone all the time. A constant offset is
taken out of them first, and each goes into ``ContinuousBuffer`` with what the
voice detector says about it. One thread asks Gemma, one request at a time
(``vla_pipeline/llm/voice.py``). Each time its request is finished it takes the
newest seconds of the sound, as soon as they hold voice no earlier window held.
Nothing waits for the speaker to stop, and in silence nothing is asked.

A window does not end inside a sentence. It is cut at the loud speaker's last
pause that is already in the sound (``up_to_last_pause``), and what follows the
cut is in the next window.

Overlapping windows hold the same sentence several times. ``CommandFilter``
decides which of Gemma's answers is delivered: a command once, and not again
from a window that overlaps the one that delivered it. ``from_first_pause``,
``foreground`` and ``at_level`` prepare the sound of one request; ``wav_of``
packs it as a clip.
"""

from __future__ import annotations

import io
import math
import threading
import wave
from array import array
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter, lfilter_zi

FRAME_MS = 20
OFFSET_CORNER_HZ = 13  # corner of the high-pass that removes the microphone's offset; far below speech


def dbfs(pcm: bytes) -> float:
    """Level of one int16 PCM frame, in decibels relative to full scale."""
    values = array("h", pcm)
    rms = math.sqrt(sum(x * x for x in values) / max(1, len(values)))
    return 20 * math.log10(max(rms / 32768, 1e-6))


class OffsetRemover:
    """Take a constant offset out of the microphone's samples, frame after frame.

    Some microphones deliver samples around a constant instead of around 0
    (measured on a Strix Halo laptop's built-in microphone: +1028, which alone
    reads -30 dBFS while the room is at -60). With the offset in, every frame
    reads about that level whatever is said, and the offset is in the sound the
    speech detector and Gemma get. A first-order high-pass with its corner at
    ``OFFSET_CORNER_HZ``; it starts settled on the first sample, so there is no
    thump.
    """

    def __init__(self, sample_rate: int) -> None:
        self._b = (1.0, -1.0)
        self._a = (1.0, -(1.0 - 2 * math.pi * OFFSET_CORNER_HZ / sample_rate))
        self._state = None

    def reset(self) -> None:
        """Settle anew on the next first sample, after sound was lost."""
        self._state = None

    def feed(self, pcm: bytes) -> bytes:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
        if self._state is None:
            self._state = lfilter_zi(self._b, self._a) * samples[0]
        cleaned, self._state = lfilter(self._b, self._a, samples, zi=self._state)
        return np.clip(np.rint(cleaned), -32768, 32767).astype("<i2").tobytes()


@dataclass(frozen=True)
class Window:
    """The newest sound of the microphone at one moment: what Gemma is asked about."""

    pcm: bytes
    start: float  # monotonic time of its first sample
    end: float  # monotonic time at which its last frame was captured
    held_before_s: float = 0.0  # its first seconds that the window handed out before it held too


class ContinuousBuffer:
    """The newest sound of the microphone, and whether it holds voice not yet handed out.

    ``feed`` is called by the microphone loop with every 20 ms frame and with
    what the voice detector says about it. The thread that asks Gemma calls
    ``next_window`` when it has nothing to do. It blocks until ``new_voice_ms``
    of voice has arrived that no handed-out window held (a click wakes
    nothing), and returns the newest ``window_s`` seconds as they are, the
    silence in them too. Nothing waits for the speaker to stop.

    With ``end_at_pause(pcm) -> pcm`` (which returns the beginning it keeps)
    the window is cut at the loud speaker's last pause, so that it does not end
    inside a sentence. The voice behind the cut is not lost: it counts as not
    handed out, and the wait of ``next_window`` also ends when ``pause_ms``
    without voice have followed it, so that a sentence is handed out whole also
    when nobody says anything more. A window that holds nothing new before its
    cut is not handed out a second time. While the buffer is not full yet, the
    cut is made as if quiet had come before its first frame.

    Windows overlap. Each one says how many of its first seconds the window
    handed out before it held too (``Window.held_before_s``).

    ``close`` ends the wait of ``next_window`` for good; ``reset`` forgets the sound.
    """

    def __init__(
        self, sample_rate: int, window_s: float, pause_ms: int, new_voice_ms: int, end_at_pause=None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_bytes = sample_rate * FRAME_MS // 1000 * 2
        self._pause_frames = max(1, round(pause_ms / FRAME_MS))
        self._new_voice_frames = max(1, round(new_voice_ms / FRAME_MS))
        self._end_at_pause = end_at_pause
        self._frames: deque = deque(maxlen=max(1, round(window_s * 1000 / FRAME_MS)))  # (pcm, captured_at, voice)
        self._unsent = 0  # frames of voice that no handed-out window held
        self._quiet = 0  # frames without voice in a row, up to the newest
        self._held_back = False  # the last window was cut at a pause and voice followed the cut
        self._handed_out_until = float("-inf")  # capture time of the last frame of the last window
        self._closed = False
        self._changed = threading.Condition()

    def feed(self, pcm: bytes, voice: bool, captured_at: float) -> None:
        """Take one frame, captured at ``captured_at`` (the monotonic time of its last sample)."""
        if len(pcm) != self.frame_bytes:
            raise ValueError("Invalid PCM frame length")
        with self._changed:
            self._frames.append((pcm, captured_at, voice))
            if voice:
                self._unsent += 1
                self._quiet = 0
            else:
                self._quiet += 1
            if self._something_to_hand_out():
                self._changed.notify()

    def _something_to_hand_out(self) -> bool:
        """New voice has arrived, or the pause after voice that was held back has."""
        return self._unsent >= self._new_voice_frames or (self._held_back and self._quiet >= self._pause_frames)

    def next_window(self, wait: bool = True) -> Window | None:
        """The newest window, once it holds voice no earlier one held; None after ``close``.

        With ``wait=False`` it returns at once: the window, or None when there is none now.
        """
        with self._changed:
            while True:
                if wait:
                    self._changed.wait_for(lambda: self._closed or self._something_to_hand_out())
                if self._closed or not self._something_to_hand_out():
                    return None
                window = self._hand_out()
                if window is not None or not wait:
                    return window

    def _hand_out(self) -> Window | None:
        # Woken by the pause after held-back voice: that voice goes out now, uncut, whatever the
        # cut would make of the sound (otherwise the same cut could hold it back for ever).
        after_pause = self._held_back and self._quiet >= self._pause_frames
        self._unsent, self._held_back = 0, False
        frames = list(self._frames)
        if self._end_at_pause is not None and not after_pause:
            # For the cut, the sound from before the microphone opened (or before sound was
            # lost) is quiet: the cut leaves sound as it is when little would be kept, and a
            # sentence begun right after the start went out in halves ("pick up the cup").
            missing = self._frames.maxlen - len(frames)
            sound = bytes(missing * self.frame_bytes) + b"".join(frame[0] for frame in frames)
            kept = max(0, len(self._end_at_pause(sound)) // self.frame_bytes - missing)
            # Voice behind the cut is in no window yet: it is handed out when more voice, or the
            # pause after it, has arrived.
            self._held_back = any(frame[2] for frame in frames[kept:])
            frames = frames[:kept]
            if self._held_back and (not frames or frames[-1][1] <= self._handed_out_until):
                return None  # nothing new before the cut: asking now would ask the same again; the wait goes on
        start, before = frames[0][1] - FRAME_MS / 1000, self._handed_out_until
        self._handed_out_until = frames[-1][1]
        return Window(b"".join(frame[0] for frame in frames), start, frames[-1][1], max(0.0, before - start))

    def reset(self) -> None:
        """Forget the sound, after sound was lost between two reads of the microphone."""
        with self._changed:
            self._frames.clear()
            self._unsent, self._quiet, self._held_back = 0, 0, False

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()


class CommandFilter:
    """Which of Gemma's answers, one for each window, is delivered as a command.

    ``judge`` is called with the command of every answer, in the order the
    windows were asked about, and returns one of:

    ``"command"``  deliver it.
    ``"repeat"``   the same command was delivered from a window this one overlaps. Such a
                   window may still hold the same spoken sentence, or what is left of it. It
                   is held back until a window begins after the end of the one that delivered
                   it. There is no time constant. Consequence: the same command said twice
                   within one window length is delivered once.
    ``"none"``     no command (``none``).

    The commands in ``always`` (the stop) are delivered every time: stopping twice does no
    harm, and holding a stop back does.
    """

    def __init__(self, always: tuple[str, ...] = ("stop",), none: str = "unknown") -> None:
        self._always, self._none = frozenset(always), none
        self._gave_until: dict[str, float] = {}  # command -> the end of the window that delivered it

    def judge(self, command: str, window: Window) -> str:
        if command == self._none:
            return "none"
        if command in self._always:
            return "command"
        until = self._gave_until.get(command)
        if until is not None and window.start < until:
            return "repeat"
        self._gave_until[command] = window.end
        return "command"


PAUSE_DB = 16.0  # a pause is this much quieter than the loud speech: an unstressed syllable is not


def _loud_frames(pcm: bytes, sample_rate: int, gate_db: float):
    """(the samples as whole 20 ms frames, which of them are within ``gate_db`` of the loud speech).

    The loud speech is the level one frame in twenty exceeds.
    """
    frame = sample_rate * FRAME_MS // 1000
    samples = np.frombuffer(pcm, dtype="<i2")
    whole = len(samples) // frame
    frames = samples[:whole * frame].astype(np.float64).reshape(whole, frame)
    level = 20 * np.log10(np.maximum(np.sqrt((frames ** 2).mean(axis=1)) / 32768, 1e-6))
    return frames, level >= np.percentile(level, 95) - gate_db


def up_to_last_pause(
    pcm: bytes, sample_rate: int, min_pause_ms: int, gate_db: float = PAUSE_DB, least_ms: int = 500,
) -> bytes:
    """The sound up to the loud speaker's last pause, so that it does not end inside a sentence.

    A window is taken from the microphone at the moment Gemma is free, wherever the speaker
    is, and Gemma then guesses how a sentence goes on ("pick up the cup" before "ball" was
    said). A pause is ``min_pause_ms`` in a row that are quieter than the sound's loud speech
    by more than ``gate_db``; what follows the last one is left for the next window, which
    holds it whole. This looks back at pauses that have happened; it waits for none. Sound
    that ends in a pause, or holds none, or would keep less than ``least_ms``, is returned as
    it is.
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame * 2:
        return pcm
    _, loud = _loud_frames(pcm, sample_rate, gate_db)
    need, quiet_run = max(1, round(min_pause_ms / FRAME_MS)), 0
    if not loud[-need:].any():
        return pcm  # it ends in a pause
    for index in range(len(loud) - 1, -1, -1):
        quiet_run = 0 if loud[index] else quiet_run + 1
        if quiet_run == need:
            keep = index + need  # up to the end of that pause
            return pcm[:keep * frame * 2] if keep * FRAME_MS >= least_ms else pcm
    return pcm


def from_first_pause(
    pcm: bytes, sample_rate: int, min_pause_ms: int, gate_db: float = PAUSE_DB, least_ms: int = 500,
    held_before_s: float = 0.0,
) -> bytes:
    """The sound from the loud speaker's first pause on, when it begins inside speech.

    The newest seconds begin wherever the speaker was then: often in the last word of the
    sentence before a command, and Gemma follows what a clip begins with. Sound that begins
    inside loud speech is returned from the end of the first pause in it, with half of that
    pause in front, so that the sentence behind it does not start at the clip's first
    sample. Sound that begins in a pause, or holds none, or would keep less than
    ``least_ms``, is returned as it is.

    Sound with nothing loud behind that first pause is the end of a sentence and what is
    quieter than it. It is returned as it is, so that a sentence longer than the window is
    asked about by its end. It is cut all the same when the speech in front of the pause
    ended within the sound's first ``held_before_s`` seconds: the window before this one
    held that speech to its end and more of its beginning, so Gemma was asked about it
    already. Measured with the real Gemma (2026-12-13): beside a second voice, which keeps
    the voice detector on, a window that began inside "hold this pencil for me" two seconds
    after that sentence had given its command was answered with a pick of the pencil, from
    the words "pencil for me". (The working reference keeps such sound as it is.)
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame * 2:
        return pcm
    _, loud = _loud_frames(pcm, sample_rate, gate_db)
    need, quiet_run = max(1, round(min_pause_ms / FRAME_MS)), 0
    if not loud[:need].any():
        return pcm  # it begins in a pause
    for index, is_loud in enumerate(loud):
        quiet_run = 0 if is_loud else quiet_run + 1
        if quiet_run == need:
            rest = len(loud) - (index + 1)
            start = index + 1 - need // 2
            asked_before = (index + 1 - need) * FRAME_MS / 1000 <= held_before_s  # the speech ended there
            cut = rest * FRAME_MS >= least_ms and (loud[index + 1:].any() or asked_before)
            return pcm[start * frame * 2:] if cut else pcm
    return pcm


def foreground(pcm: bytes, sample_rate: int, gate_db: float, hang_ms: int = 100) -> bytes:
    """Silence what is much quieter than the window's loud speech: talk in the background.

    A frame stays when its level is within ``gate_db`` of the window's loud frames (the level
    one frame in twenty exceeds), or when a frame within ``hang_ms`` of it is: the quiet
    beginnings and ends of words belong to the speech. ``gate_db`` 0 or less changes nothing.
    """
    frame = sample_rate * FRAME_MS // 1000
    if gate_db <= 0 or len(pcm) < 2 * frame * 2:
        return pcm
    frames, loud = _loud_frames(pcm, sample_rate, gate_db)
    whole = len(frames)
    hang = max(0, round(hang_ms / FRAME_MS))
    # One value per frame, also for a window shorter than the hang on both sides (the first
    # voice after a start or after lost sound): the whole convolution, cut to the frames.
    keep = np.convolve(loud, np.ones(2 * hang + 1))[hang:hang + whole] > 0
    return (frames * keep[:, None]).astype("<i2").tobytes() + pcm[whole * frame * 2:]


def at_level(pcm: bytes, peak: float, most_gain: float) -> bytes:
    """Scale the window so that its loud samples reach ``peak`` of full scale, by ``most_gain`` at most.

    Gemma hears quiet sound worse (measured: at a tenth of a normal level it took one colour
    word for another). The loud samples are the level one sample in a thousand exceeds, so a
    click does not set it; what exceeds full scale is clipped. Silence is left as it is.
    """
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    loud = float(np.percentile(np.abs(samples), 99.9)) if samples.size else 0.0
    if loud <= 0.0:
        return pcm
    gain = min(most_gain, peak * 32767 / loud)
    return np.clip(np.rint(samples * gain), -32768, 32767).astype("<i2").tobytes()


def wav_of(pcm: bytes, sample_rate: int) -> bytes:
    """16-bit mono samples as a WAV clip."""
    with io.BytesIO() as clip:
        with wave.open(clip, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(sample_rate)
            out.writeframes(pcm)
        return clip.getvalue()
