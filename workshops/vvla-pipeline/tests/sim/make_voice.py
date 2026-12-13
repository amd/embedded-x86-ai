# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""Make the recording of a sentence for the voice tests, with LFM2.5-Audio.

The voice tests play recordings (``synthetic_voice.py``). A test that speaks a new
sentence needs its recording; this makes it and puts it where the tests look for it:

    python tests/sim/make_voice.py http://127.0.0.1:8090 speaker "Give me a wave."

The first argument is the address of a running speech server for LFM2.5-Audio-1.5B
(Liquid AI's speech model): a llama.cpp ``llama-liquid-audio-server`` started with the
model's four files (model, mmproj, vocoder, tokenizer). This script starts no server. The second is
the tests' voice, ``speaker`` or ``second``. Then the sentences, each written as it is
to be spoken, with a capital letter and its full stop or question mark: the model
speaks a sentence without one badly.

The model gives another sound each time it is asked. So a recording is checked before
it is committed: listen to it, and run the test that speaks it, which prints the words
Gemma wrote down.
"""

from __future__ import annotations

import base64
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import requests
from scipy.signal import resample_poly

from synthetic_voice import RATE, VOICES, voice_file

STORED_PEAK = 0.5  # of full scale: the loudest sample of a recording; ``spoken`` sets the level a test plays


def frame_budget(text: str) -> int:
    """The most audio frames one request may make: the model stops by itself, this bounds a
    request in which it does not."""
    return min(1024, math.ceil(1.5 * len(text)) + 20)


def sound_of(lines) -> tuple[bytes, int]:
    """(16-bit samples, sample rate) from the lines of the server's streamed answer."""
    pcm, rate = b"", 0
    for line in lines:
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        delta = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}
        audio = delta.get("audio") or delta.get("audio_chunk")
        if audio and audio.get("data"):
            assert audio.get("format") == "pcm", audio.get("format")
            rate = audio["sample_rate"]
            pcm += base64.b64decode(audio["data"])
    return pcm, rate


def speak(server: str, voice: str, text: str) -> tuple[bytes, int]:
    """Ask the speech server for ``text`` in one of the tests' voices; the answer is read to its end."""
    with requests.post(f"{server.rstrip('/')}/v1/chat/completions", json={
        "model": "", "stream": True, "max_tokens": frame_budget(text),
        "messages": [{"role": "system", "content": f"Perform TTS. Use the {VOICES[voice]} voice."},
                     {"role": "user", "content": text}],
    }, stream=True, timeout=120) as reply:
        reply.raise_for_status()
        pcm, rate = sound_of(reply.iter_lines())
    assert pcm and rate, f"the speech server gave no sound for {text!r}"
    return pcm, rate


def store(text: str, voice: str, pcm: bytes, rate: int) -> Path:
    """Write the recording of ``text`` where ``synthetic_voice.spoken`` reads it: without the quiet
    before and after the sentence, at the tests' sample rate, its loudest sample at ``STORED_PEAK``."""
    sound = np.frombuffer(pcm, "<i2").astype(np.float64)
    loud = np.flatnonzero(np.abs(sound) > 0.01 * np.abs(sound).max())
    sound = resample_poly(sound[loud[0]:loud[-1] + 1], RATE, rate)
    sound = np.round(sound * (STORED_PEAK * 32767 / np.abs(sound).max())).astype("<i2")
    path = voice_file(text, voice)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(RATE)
        clip.writeframes(sound.tobytes())
    return path


def main(arguments: list[str]) -> int:
    if len(arguments) < 3 or arguments[1] not in VOICES:
        print(__doc__)
        return 2
    server, voice, sentences = arguments[0], arguments[1], arguments[2:]
    for number, text in enumerate(sentences, start=1):
        path = store(text, voice, *speak(server, voice, text))
        with wave.open(str(path)) as clip:
            seconds = clip.getnframes() / clip.getframerate()
        print(f"sentence {number} of {len(sentences)}: {text!r} in the {VOICES[voice]} voice, {seconds:.2f} s: {path}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
