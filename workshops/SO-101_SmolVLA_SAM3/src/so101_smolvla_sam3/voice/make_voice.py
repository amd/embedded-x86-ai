"""Make the recording of a sentence for the workshop's recorded voice, with LFM2.5-Audio.

The workshop speaks in recordings (``speech.py``). A sentence that is spoken
anywhere needs its recording; this makes it and puts it where ``speech.py``
looks for it:

    .venv/bin/python -m so101_smolvla_sam3.voice.make_voice http://127.0.0.1:8091 speaker "Give me a wave."

The first argument is the address of a running speech server for
LFM2.5-Audio-1.5B (Liquid AI's speech model): a llama.cpp
``llama-liquid-audio-server`` started with the model's four files (model,
mmproj, vocoder, tokenizer). This module starts no server. The second is the
voice, ``speaker`` or ``second``. Then the sentences, each written as it is to
be spoken, with a capital letter and its full stop or question mark: the model
speaks a sentence without one badly.

The model gives another sound each time it is asked. So a recording is checked
before it is committed: listen to it, and run a test that speaks it, which
prints the words Gemma wrote down.

From ``~/GitHub/listening_and_seeing`` (``make_voice.py`` at its commit
``3853d9d``), taken over on 2026-12-14.
"""

from __future__ import annotations

import base64
import json
import math
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from so101_smolvla_sam3.voice.settings import SetupFailure, load_settings
from so101_smolvla_sam3.voice.speech import RATE, VOICES, voice_file

STORED_PEAK = 0.5  # of full scale: the loudest sample of a recording; the reader sets the level that is played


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
            if audio.get("format") != "pcm":
                raise SetupFailure(f"the speech server did not send pcm: {audio.get('format')!r}")
            rate = audio["sample_rate"]
            pcm += base64.b64decode(audio["data"])
    return pcm, rate


def speak(server: str, voice: str, text: str, timeout: float = 120) -> tuple[bytes, int]:
    """Ask the speech server for ``text`` in one of the workshop's voices; the answer is read to its end."""
    payload = json.dumps({
        "model": "", "stream": True, "max_tokens": frame_budget(text),
        "messages": [{"role": "system", "content": f"Perform TTS. Use the {VOICES[voice]} voice."},
                     {"role": "user", "content": text}],
    }).encode()
    request = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions", payload, {"Content-Type": "application/json"}, method="POST"
    )
    try:
        reply = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.URLError as exc:
        raise SetupFailure(f"the speech server refused {text!r}: {exc}") from exc
    with reply:
        pcm, rate = sound_of(reply)
    if not pcm or not rate:
        raise SetupFailure(f"the speech server gave no sound for {text!r}")
    return pcm, rate


def store(text: str, voice: str, pcm: bytes, rate: int, directory: Path) -> Path:
    """Write the recording of ``text`` where ``speech.SyntheticVoice`` reads it: without the quiet
    before and after the sentence, at the recordings' sample rate, its loudest sample at STORED_PEAK."""
    sound = np.frombuffer(pcm, "<i2").astype(np.float64)
    loud = np.flatnonzero(np.abs(sound) > 0.01 * np.abs(sound).max())
    if loud.size == 0:
        raise SetupFailure(f"the speech server gave only quiet for {text!r}")
    sound = resample_poly(sound[loud[0]:loud[-1] + 1], RATE, rate)
    sound = np.round(sound * (STORED_PEAK * 32767 / np.abs(sound).max())).astype("<i2")
    path = voice_file(text, voice, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(RATE)
        recording.writeframes(sound.tobytes())
    return path


def main(arguments: list[str]) -> int:
    if len(arguments) < 3 or arguments[1] not in VOICES:
        print(__doc__)
        return 2
    server, voice, sentences = arguments[0], arguments[1], arguments[2:]
    directory = load_settings().recordings_dir
    for number, text in enumerate(sentences, start=1):
        path = store(text, voice, *speak(server, voice, text), directory)
        with wave.open(str(path)) as recording:
            seconds = recording.getnframes() / recording.getframerate()
        print(f"sentence {number} of {len(sentences)}: {text!r} in the {VOICES[voice]} voice, {seconds:.2f} s: {path}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
