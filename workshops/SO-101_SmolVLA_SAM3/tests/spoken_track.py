"""A speaker who does not stop talking, as a microphone delivers it: for the listening test.

The sound is made as this machine's quiet built-in microphone delivers it: samples around +1028,
speech at a tenth of full scale. The synthetic voice of the workshop speaks
(``so101_smolvla_sam3.voice.speech.SyntheticVoice``: recordings, so the same sentence is the same sound
every time). From ~/GitHub/voice_intent (``synthetic_voice.py`` at its commit 4161915); the track of
twelve sentences and the second voice from that project under its present name,
~/GitHub/listening_and_seeing (``synthetic_voice.py`` and ``bench/picture_load.py`` at its commit 3853d9d).
"""

from __future__ import annotations

import threading
import time

import numpy as np

from limits import EVENT_S
from so101_smolvla_sam3.voice.speech import SyntheticVoice

OFFSET = 1028  # the constant this machine's built-in microphone adds to its samples
SPEECH_PEAK = 0.1  # of full scale: quiet speech
EVERY_S, TAIL_S = 10.0, 20.0  # the track: one sentence every ten seconds, then twenty without one
TALK_DB = -20.0  # the second voice's level against the commands, in decibels
# The twelve sentences of the reference's measurement: (sentence, the call it must give or None).
TRACK = [
    ("stop robot", ("stop", "", "")),
    ("pick up the ball", ("pick_place", "ball", "")),
    ("go home", ("home", "", "")),
    ("wave hello", ("wave", "", "")),
    ("fetch the cube", ("fetch_block", "", "")),
    ("show me your best dance moves", ("dance", "", "")),
    ("learn the stack", ("learn_stack", "", "")),
    ("rebuild the stack", ("rebuild_stack", "", "")),
    ("put the red cube in the box", ("pick_place", "red cube", "box")),
    ("pick up the small red cube and put it in the box", ("pick_place", "small red cube", "box")),
    ("do not rebuild the stack", None),
    ("who built this stack", None),
]
# Unrelated talk for the second voice; no sentence of it is an instruction to a robot.
TALK = (
    "the weather was really quite nice last weekend", "did you see the football match yesterday evening",
    "I think we should get some lunch soon", "my train was late again this morning",
    "we are flying back on friday afternoon", "the coffee at the other booth is much better",
)


def _as_microphone(sound: np.ndarray) -> bytes:
    """Float samples as the microphone's 16-bit samples, with its constant offset."""
    return np.clip(np.round(sound + OFFSET), -32768, 32767).astype("<i2").tobytes()


def talk(voice: SyntheticVoice, samples: int, rate: int, peak: float) -> np.ndarray:
    """``samples`` of the second voice, talking without a pause longer than 0.15 s, its loudest
    sample at ``peak`` of full scale."""
    one_round = np.concatenate([
        np.concatenate([voice.say(sentence, rate, "second").astype(np.float64) * (peak / voice.peak),
                        np.zeros(int(0.15 * rate))])
        for sentence in TALK
    ])
    return np.resize(one_round, samples)


def track(voice: SyntheticVoice, sentences, rate: int, every_s: float = EVERY_S, lead_s: float = 1.5,
          tail_s: float = TAIL_S, talk_db: float | None = None):
    """One sentence every ``every_s`` seconds, then ``tail_s`` without a sentence; the second voice
    talks all through it, ``talk_db`` decibels against the sentences, when that is given. Returns
    (the microphone's bytes, the second at which each sentence's last word ends)."""
    sounds = [voice.say(sentence, rate).astype(np.float64) * (SPEECH_PEAK / voice.peak) for sentence in sentences]
    total = int((lead_s + every_s * len(sounds) + tail_s) * rate)
    mix, ends = np.zeros(total), []
    for index, sound in enumerate(sounds):
        if len(sound) > every_s * rate:
            raise ValueError(f"{sentences[index]!r} is longer than {every_s} s")
        start = int((lead_s + every_s * index) * rate)
        mix[start:start + len(sound)] += sound
        ends.append((start + len(sound)) / rate)
    if talk_db is not None:
        mix += talk(voice, total, rate, SPEECH_PEAK * 10 ** (talk_db / 20))
    return _as_microphone(mix), ends


def monologue(voice: SyntheticVoice, sentences, rate: int, gap_s: float = 0.25, lead_s: float = 1.0, tail_s: float = 8.0):
    """One speaker saying the sentences one after the other with ``gap_s`` between them, shorter
    than any end-of-speech silence; then ``tail_s`` of quiet. Returns (the microphone's bytes,
    the second at which each sentence's last word ends)."""
    pieces, ends, at = [np.zeros(int(lead_s * rate))], [], int(lead_s * rate)
    for sentence in sentences:
        sound = voice.say(sentence, rate).astype(np.float64) * (SPEECH_PEAK / voice.peak)
        pieces += [sound, np.zeros(int(gap_s * rate))]
        at += len(sound)
        ends.append(at / rate)
        at += int(gap_s * rate)
    track = np.concatenate([*pieces, np.zeros(int(tail_s * rate))])
    return np.clip(np.round(track + OFFSET), -32768, 32767).astype("<i2").tobytes(), ends


EARLIEST_S = -1.0  # half a sentence may already be the command: up to a second before its last word
LATEST_S = 10.0  # a delivery later than this after the last word is not that sentence's (the next one begins)
REPEATABLE = ("stop",)  # delivered every time Gemma returns it: more of them are not false commands


def score(spoken, delivered):
    """The measurement's numbers from what was spoken and what was delivered. A pure function,
    from the reference's ``bench/score.py`` (commit 3853d9d).

    spoken: [{'say', 'call' (a tuple, or None for a sentence that is no command), 'end_s'}], in order.
    delivered: [{'at_s', 'call'}], in order. Returns {'rows', 'false_commands', 'summary'}.

    A sentence is delivered by the first unused delivery of exactly its call between EARLIEST_S
    and LATEST_S after its last word. Every other delivery is a false command, except a further
    'stop' within the same span of a spoken stop."""
    used, rows = set(), []
    for sentence in spoken:
        row = {"say": sentence["say"], "expected": sentence["call"], "end_s": sentence["end_s"],
               "delivered": False, "delay_s": None}
        if sentence["call"] is not None:
            for index, delivery in enumerate(delivered):
                delay = delivery["at_s"] - sentence["end_s"]
                if index in used or tuple(delivery["call"]) != tuple(sentence["call"]) \
                        or not EARLIEST_S <= delay <= LATEST_S:
                    continue
                used.add(index)
                if not row["delivered"]:
                    row.update(delivered=True, delay_s=round(delay, 2))
                if sentence["call"][0] not in REPEATABLE:
                    break
        rows.append(row)
    false_commands = [delivery for index, delivery in enumerate(delivered) if index not in used]
    commands = [row for row in rows if row["expected"] is not None]
    delays = sorted(row["delay_s"] for row in commands if row["delivered"])
    return {"rows": rows, "false_commands": false_commands, "summary": {
        "commands_spoken": len(commands),
        "commands_delivered": len(delays),
        "delay_s_min_median_max": spread(delays),
        "false_commands": len(false_commands),
    }}


def spread(values):
    """[min, median, max] rounded to 0.01, or None for no values."""
    values = sorted(values)
    return [round(values[0], 2), round(float(np.median(values)), 2), round(values[-1], 2)] if values else None


def stand_in_microphone(pcm: bytes, rate: int, on_end):
    """A class that stands in for ``sounddevice.RawInputStream``: ``pcm`` in the frames asked for,
    at the pace of the sample clock, as a device delivers it. ``on_end()`` is called once, when
    the track's last frame has been handed out; after it the microphone delivers its offset
    alone. The class's ``began`` is the monotonic time of the first frame."""

    class Microphone:
        began = None

        def __init__(self, **settings) -> None:
            if settings["samplerate"] != rate:
                raise ValueError(f"the stand-in microphone delivers {rate} Hz")
            self.position, self.ended = 0, False

        def __enter__(self):
            Microphone.began = time.monotonic()
            return self

        def __exit__(self, *_) -> bool:
            return False

        def read(self, samples: int):
            self.position += samples
            rest = Microphone.began + self.position / rate - time.monotonic()
            if rest > 0:
                time.sleep(rest)  # the device's own clock: a read returns when its samples have been captured
            chunk = pcm[(self.position - samples) * 2:self.position * 2]
            if len(chunk) < samples * 2:
                chunk += np.full(samples - len(chunk) // 2, OFFSET, "<i2").tobytes()
                if not self.ended:
                    self.ended = True
                    on_end()
            return chunk, False

    return Microphone


class Speaker:
    """A microphone somewhere else that sends its sound, as a browser does with the live view's button:
    ``pcm`` in frames of ``samples`` samples, each handed to ``send`` at its place on the sample clock
    (a microphone delivers no faster), then the microphone's quiet, frame after frame, until ``stop``.
    ``error`` is what ``send`` raised, when it did: the sending ends there."""

    def __init__(self, send, pcm: bytes, rate: int, samples: int) -> None:
        self._send, self._pcm, self._rate, self._samples = send, pcm, rate, samples
        self._enough = threading.Event()
        self.error: Exception | None = None
        self.frames = 0  # frames sent
        self._thread = threading.Thread(target=self._run, daemon=True, name="speaker")
        self._thread.start()

    def _run(self) -> None:
        size, quiet = self._samples * 2, np.full(self._samples, OFFSET, "<i2").tobytes()
        began = time.monotonic()
        try:
            while not self._enough.is_set():
                rest = began + self.frames * self._samples / self._rate - time.monotonic()
                if rest > 0:
                    time.sleep(rest)  # the microphone's own clock, as in ``stand_in_microphone``
                frame = self._pcm[self.frames * size:(self.frames + 1) * size]
                self._send(frame if len(frame) == size else quiet)
                self.frames += 1
        except Exception as error:  # the receiving side closed
            self.error = error

    def stop(self) -> None:
        self._enough.set()
        self._thread.join(EVENT_S)
