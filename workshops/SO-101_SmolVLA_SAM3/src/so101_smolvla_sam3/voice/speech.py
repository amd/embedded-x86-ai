"""A sentence in the workshop's recorded voice, inside a quiet clip, as the bytes of a WAV file.

The voice is recorded. Every sentence the workshop speaks is a sound file in
``voice_recordings/<voice>/`` (``directory`` in the ``synthetic_voice`` section
of ``configs/voice.toml``), named after its words, so nothing needs a speech
program and Gemma hears the same sound in every run and on both backends. The
recordings were made with LFM2.5-Audio-1.5B, Liquid AI's speech model (the
files are under its license, ``voice_recordings/LFM-Open-License-v1.0.txt``):
the speaker in its "US male" voice, the second voice of the listening
measurement in its "UK female" voice. A sentence without a recording is a
:class:`SetupFailure` that names ``make_voice.py``, which makes one.

This is the way of ``~/GitHub/listening_and_seeing`` (``synthetic_voice.py`` at
its commit ``3853d9d``), taken over on 2026-12-14 on the user's word. Until
then a rule-based synthesiser made the voice at every run. Why that project
replaced it, in its own words: Gemma wrote down 33 of 60 of the synthesiser's
clips as spoken and 53 of 60 of this voice's.

The loudness and the lead-in are the ``synthetic_voice`` section too; the
clip's length is the longest sound a request carries (``longest_sound_s`` of
the ``request`` section); the sample rate is the live session's.
"""

from __future__ import annotations

import io
import re
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from so101_smolvla_sam3.voice.settings import Settings, SetupFailure, load_settings

RATE = 16000  # of every recording
MODEL = "LFM2.5-Audio-1.5B"  # Liquid AI's speech model, which made the recordings
# The workshop's two voices, and the voice of the model each was recorded in.
VOICES = {"speaker": "US male", "second": "UK female"}
MAKE = "python -m so101_smolvla_sam3.voice.make_voice"  # makes the recording of a sentence


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    """16-bit mono PCM as the bytes of a WAV file."""
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return output.getvalue()


def clip(sound: np.ndarray, sample_rate: int, window_s: float, lead_s: float) -> bytes:
    """The sound, ``lead_s`` into a quiet clip of ``window_s`` seconds, as the bytes of a WAV file."""
    total, start = int(round(window_s * sample_rate)), int(round(lead_s * sample_rate))
    if start + len(sound) > total:
        raise SetupFailure(
            f"a sentence of {len(sound) / sample_rate:.1f} s does not fit a {window_s} s clip"
        )
    samples = np.zeros(total, dtype=np.int16)
    samples[start:start + len(sound)] = sound
    return wav_bytes(samples.tobytes(), sample_rate)


def voice_file(text: str, voice: str, directory: Path) -> Path:
    """Where the recording of ``text`` in ``voice`` is: named after the sentence's words, in lower
    case and without punctuation, so "Pick up the ball." and "pick up the ball" are one file."""
    if voice not in VOICES:
        raise SetupFailure(f"no voice {voice!r}; the workshop's voices are {', '.join(sorted(VOICES))}")
    words = re.sub(r"[^a-z' ]", " ", text.lower()).split()
    return directory / voice / ("-".join(words) + ".wav")


class SyntheticVoice:
    """The recorded voice, at the loudness, lead-in and clip length of the settings."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        voice = self.settings.synthetic_voice
        self.directory: Path = self.settings.recordings_dir
        self.peak = float(voice["peak"])
        self.lead_s = float(voice["lead_s"])
        self.clip_s = float(self.settings.request["longest_sound_s"])

    def say(self, text: str, out_rate: int, voice: str = "speaker") -> np.ndarray:
        """The sentence as int16 samples at ``out_rate``, without silence before and after it, its
        loudest sample at ``peak`` of full scale. The same sentence gives the same samples every
        time: they are its recording."""
        path = voice_file(text, voice, self.directory)
        if not path.is_file():
            raise SetupFailure(f"no recording of {text!r} in the {voice!r} voice ({path}); make one with {MAKE}")
        with wave.open(str(path)) as recording:
            if (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) != (RATE, 1, 2):
                raise SetupFailure(f"{path} is not 16 kHz mono 16-bit")
            sound = np.frombuffer(recording.readframes(recording.getnframes()), "<i2").astype(np.float64)
        if out_rate != RATE:
            sound = resample_poly(sound, out_rate, RATE)
        return np.round(sound * (self.peak * 32767 / np.abs(sound).max())).astype(np.int16)

    def clip(self, text: str) -> tuple[bytes, float]:
        """The sentence inside a quiet clip of ``clip_s`` seconds: (WAV bytes, spoken seconds)."""
        rate = int(self.settings.listening["sample_rate"])
        sound = self.say(text, rate)
        return clip(sound, rate, self.clip_s, self.lead_s), len(sound) / rate

    def recorded(self) -> dict:
        """The voice's settings, as a result's provenance records them."""
        return {
            "model": MODEL,
            "voice": VOICES["speaker"],
            "directory": self.settings.synthetic_voice["directory"],
            "peak": self.peak,
            "lead_s": self.lead_s,
            "sample_rate": int(self.settings.listening["sample_rate"]),
            "clip_s": self.clip_s,
        }
