# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""A synthetic voice (espeak-ng) as a quiet built-in microphone delivers it.

The tests that speak to the listener use this: ``tests/sim/test_voice_live.py``
(the speech front end) and ``tests/sim/test_twin_notebook_voice.py`` (the
notebook console). Needs ``libespeak-ng1``; a missing library fails the test.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ESPEAK_ONCE = Path(__file__).with_name("espeak_once.py")
RATE = 16000
OFFSET = 1028       # the constant a quiet built-in microphone was measured to add to its samples
SPEECH_PEAK = 0.1   # of full scale: quiet speech
# Unrelated talk for the second voice; no sentence of it is an instruction to a robot.
TALK = (
    "the weather was really quite nice last weekend", "did you see the football match yesterday evening",
    "I think we should get some lunch soon", "my train was late again this morning",
    "we are flying back on friday afternoon", "the coffee at the other booth is much better",
)


def spoken(text: str, voice: str = "en-us", peak: float = SPEECH_PEAK) -> np.ndarray:
    """The sentence in espeak-ng's voice at 16 kHz, trimmed, its loudest sample at ``peak`` of full
    scale. A process per sentence: espeak-ng keeps state between sentences, and the same sentence
    must be the same sound every time."""
    ran = subprocess.run(
        [sys.executable, str(ESPEAK_ONCE), "libespeak-ng.so.1", voice, "150", text],
        capture_output=True, timeout=60,
    )
    assert ran.returncode == 0 and len(ran.stdout) > 4, (
        "espeak-ng gave no sound (sudo apt install libespeak-ng1): " + ran.stderr.decode("utf-8", "replace")
    )
    rate = struct.unpack("<I", ran.stdout[:4])[0]
    sound = np.frombuffer(ran.stdout[4:], "<i2").astype(np.float64)
    loud = np.flatnonzero(np.abs(sound) > 0.01 * np.abs(sound).max())
    sound = resample_poly(sound[loud[0]:loud[-1] + 1], RATE, rate)
    return sound * (peak * 32767 / np.abs(sound).max())


def talk(samples: int, peak: float, voice: str = "en-gb-x-rp") -> np.ndarray:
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
