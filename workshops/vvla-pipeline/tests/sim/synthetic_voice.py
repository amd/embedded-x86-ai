# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""A synthetic voice as a quiet built-in microphone delivers it.

The tests that speak to the listener use this: ``tests/sim/test_voice_live.py``
(the speech front end) and ``tests/sim/test_twin_notebook_voice.py`` (the
notebook console).

The voice is recorded: every sentence the tests speak is a sound file in
``tests/sim/voice/<voice>/``, named after its words, so a test needs no speech
model and hears the same sound in every run. The recordings were made with
LFM2.5-Audio-1.5B, Liquid AI's speech model (the files are under its license,
``tests/sim/voice/LFM-Open-License-v1.0.txt``): the speaker in its "US male"
voice, the second voice in its "UK female" voice. A sentence without a
recording fails the test; ``tests/sim/make_voice.py`` makes one.

Why recordings of that model: the tests first spoke with a rule-based
synthesizer's voice, made anew in every run. Gemma wrote down 33 of 60 clips of
its sentences as spoken ("pick up the mall" for "pick up the ball") and 53 of
60 of this voice's, the other seven without a plural "s" (measured 2026-12-13,
each sentence alone in a quiet room at three positions).
"""

from __future__ import annotations

import re
import time
import wave
from pathlib import Path

import numpy as np

VOICE_DIR = Path(__file__).with_name("voice")
# The tests' two voices, and the voice of LFM2.5-Audio each was recorded in.
VOICES = {"speaker": "US male", "second": "UK female"}
RATE = 16000
OFFSET = 1028       # the constant a quiet built-in microphone was measured to add to its samples
SPEECH_PEAK = 0.1   # of full scale: quiet speech
# Unrelated talk for the second voice; no sentence of it is an instruction to a robot.
TALK = (
    "the weather was really quite nice last weekend", "did you see the football match yesterday evening",
    "I think we should get some lunch soon", "my train was late again this morning",
    "we are flying back on friday afternoon", "the coffee at the other booth is much better",
)


def voice_file(text: str, voice: str) -> Path:
    """Where the recording of ``text`` in ``voice`` is: named after the sentence's words, in lower
    case and without punctuation, so "Pick up the ball." and "pick up the ball" are one file."""
    assert voice in VOICES, f"no voice {voice!r}; the tests' voices are {sorted(VOICES)}"
    words = re.sub(r"[^a-z' ]", " ", text.lower()).split()
    return VOICE_DIR / voice / ("-".join(words) + ".wav")


def spoken(text: str, voice: str = "speaker", peak: float = SPEECH_PEAK) -> np.ndarray:
    """The recording of the sentence in ``voice``: 16 kHz, no quiet before or after it, its
    loudest sample at ``peak`` of full scale."""
    path = voice_file(text, voice)
    assert path.is_file(), (
        f"no recording of {text!r} in the {voice!r} voice ({path}); make one with tests/sim/make_voice.py")
    with wave.open(str(path)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (RATE, 1, 2), path
        sound = np.frombuffer(clip.readframes(clip.getnframes()), "<i2").astype(np.float64)
    return sound * (peak * 32767 / np.abs(sound).max())


def talk(samples: int, peak: float, voice: str = "second") -> np.ndarray:
    """``samples`` of a second voice that talks without a pause longer than 0.15 s."""
    one_round = np.concatenate(
        [np.concatenate([spoken(sentence, voice, peak), np.zeros(int(0.15 * RATE))]) for sentence in TALK]
    )
    return np.resize(one_round, samples)


def microphone_bytes(sound: np.ndarray) -> bytes:
    """``sound`` as the microphone's 16-bit samples: its constant offset is on every one."""
    return np.clip(np.round(sound + OFFSET), -32768, 32767).astype("<i2").tobytes()


def track(
    sentences, gap_s: float, lead_s: float, tail_s: float, talk_peak: float | None = None,
) -> tuple[bytes, list[float], list[float]]:
    """One speaker saying the sentences one after the other with ``gap_s`` of quiet between them,
    after ``lead_s`` of quiet and with ``tail_s`` of quiet at the end. With ``talk_peak`` a second
    voice talks all through it, its loudest sample at that share of full scale.

    Returns (the microphone's bytes, the second at which each sentence begins, the second at which
    its last word ends).
    """
    pieces, begins, ends, at = [np.zeros(int(lead_s * RATE))], [], [], int(lead_s * RATE)
    for sentence in sentences:
        sound = spoken(sentence)
        pieces += [sound, np.zeros(int(gap_s * RATE))]
        begins.append(at / RATE)
        at += len(sound)
        ends.append(at / RATE)
        at += int(gap_s * RATE)
    mix = np.concatenate([*pieces, np.zeros(int(tail_s * RATE))])
    if talk_peak:
        mix = mix + talk(len(mix), talk_peak)
    return microphone_bytes(mix), begins, ends


def track_every(
    sentences, every_s: float, lead_s: float, tail_s: float, talk_peak: float | None = None,
) -> tuple[bytes, list[float], list[float]]:
    """One sentence every ``every_s`` seconds, the first after ``lead_s``, then ``tail_s`` without
    a sentence. With ``talk_peak`` a second voice talks all through it, its loudest sample at
    that share of full scale.

    Returns (the microphone's bytes, the second at which each sentence begins, the second at which
    its last word ends).
    """
    sounds = [spoken(sentence) for sentence in sentences]
    total = int((lead_s + every_s * len(sounds) + tail_s) * RATE)
    mix, begins, ends = np.zeros(total), [], []
    for index, sound in enumerate(sounds):
        assert len(sound) <= every_s * RATE, f"{sentences[index]!r} is longer than {every_s} s"
        start = int((lead_s + every_s * index) * RATE)
        mix[start:start + len(sound)] += sound
        begins.append(start / RATE)
        ends.append((start + len(sound)) / RATE)
    if talk_peak:
        mix = mix + talk(total, talk_peak)
    return microphone_bytes(mix), begins, ends


def stand_in_microphone(pcm: bytes, on_end):
    """A class that stands in for ``sounddevice.RawInputStream``: ``pcm`` in 20 ms frames at the
    pace of the sample clock, as a device delivers it.

    ``on_end()`` is called once, when the track's last frame has been handed out; after it the
    microphone delivers its offset alone. The class's ``began`` is the monotonic time of the
    first frame.
    """

    class Microphone:
        began: float | None = None

        def __init__(self, **settings):
            assert settings["samplerate"] == RATE and settings["latency"] == "low"
            self.position, self.ended = 0, False

        def __enter__(self):
            Microphone.began = time.monotonic()
            return self

        def __exit__(self, *_):
            return False

        def read(self, samples):
            self.position += samples
            rest = Microphone.began + self.position / RATE - time.monotonic()
            if rest > 0:
                time.sleep(rest)  # the device's own clock
            chunk = pcm[(self.position - samples) * 2:self.position * 2]
            if len(chunk) < samples * 2:
                chunk += np.full(samples - len(chunk) // 2, OFFSET, "<i2").tobytes()
                if not self.ended:
                    self.ended = True
                    on_end()
            return chunk, False

    return Microphone
