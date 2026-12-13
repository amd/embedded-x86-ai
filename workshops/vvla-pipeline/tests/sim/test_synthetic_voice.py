# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The voice tests' recorded voice: every sentence has its recording, and how one is made.

No server and no microphone. ``synthetic_voice.spoken`` reads a sentence's recording;
``make_voice.py`` makes one from a speech server's answer. What Gemma makes of the
recordings is ``test_voice_live.py``.
"""

from __future__ import annotations

import base64
import json

import numpy as np
import pytest

import make_voice
import synthetic_voice
import test_voice_live as live
from synthetic_voice import RATE, spoken, voice_file

pytestmark = pytest.mark.sim


def _every_sentence():
    """(sentence, voice) of everything ``test_voice_live.py`` plays."""
    speaker = {sentence for sentence, _, _ in [*live.SENTENCES, *live.TALK, *live.ON, *live.UNFINISHED]}
    return [(sentence, "speaker") for sentence in sorted(speaker)] + [
        (sentence, "second") for sentence in synthetic_voice.TALK]


@pytest.mark.parametrize("sentence, voice", _every_sentence())
def test_every_sentence_the_live_tests_speak_has_its_recording(sentence, voice):
    sound = spoken(sentence, voice, peak=0.25)
    assert np.abs(sound).max() == pytest.approx(0.25 * 32767)
    assert 0.3 * RATE < len(sound) < 3.0 * RATE, len(sound) / RATE
    # No quiet before or after the sentence: a track's times are the sentence's own.
    loud = np.flatnonzero(np.abs(sound) > 0.005 * np.abs(sound).max())
    assert loud[0] < 0.005 * RATE and len(sound) - 1 - loud[-1] < 0.005 * RATE, (loud[0], len(sound) - 1 - loud[-1])


def test_a_recording_is_found_by_the_sentences_words_however_they_are_written():
    assert voice_file("pick up the ball", "speaker").name == "pick-up-the-ball.wav"
    assert voice_file("Pick up the ball.", "speaker") == voice_file("pick up the ball", "speaker")
    assert voice_file("That is all for today, thank you.", "speaker").name == "that-is-all-for-today-thank-you.wav"
    assert voice_file("pick up the ball", "second") != voice_file("pick up the ball", "speaker")


def test_a_sentence_without_a_recording_fails_and_names_the_script_that_makes_one():
    with pytest.raises(AssertionError, match="make_voice.py"):
        spoken("this sentence was never recorded")
    with pytest.raises(AssertionError, match="no voice"):
        spoken("pick up the ball", voice="en-us")


def test_a_made_recording_is_stored_without_its_quiet_where_spoken_reads_it(tmp_path, monkeypatch):
    monkeypatch.setattr(synthetic_voice, "VOICE_DIR", tmp_path)
    rate = 24000  # the speech server's
    tone = 8000 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)  # one second
    pcm = np.concatenate([np.zeros(rate // 2), tone, np.zeros(rate)]).astype("<i2").tobytes()

    path = make_voice.store("A new sentence.", "speaker", pcm, rate)

    assert path == tmp_path / "speaker" / "a-new-sentence.wav"
    sound = spoken("a new sentence", peak=0.1)
    assert len(sound) == pytest.approx(RATE, abs=0.01 * RATE)  # the second of tone; the quiet is gone
    assert np.abs(sound).max() == pytest.approx(0.1 * 32767)


def _line(delta: dict, **more) -> bytes:
    return b"data: " + json.dumps({"choices": [{"delta": delta, **more}]}).encode()


def _sound(pcm: bytes, field: str = "audio") -> bytes:
    return _line({field: {"data": base64.b64encode(pcm).decode("ascii"), "format": "pcm", "sample_rate": 24000}})


def test_the_speech_servers_streamed_answer_becomes_one_sound():
    lines = [
        b"", _line({"content": "text the model wrote"}), _sound(b"\x01\x00\x02\x00"), b": keep-alive",
        _sound(b"\x03\x00", field="audio_chunk"), _line({}, finish_reason="stop"), b"data: [DONE]",
    ]
    assert make_voice.sound_of(lines) == (b"\x01\x00\x02\x00\x03\x00", 24000)
    # An answer without sound: ``speak`` fails on it.
    assert make_voice.sound_of([_line({"content": "no sound"}), b"data: [DONE]"]) == (b"", 0)


def test_a_request_is_bounded_by_the_sentences_length():
    assert make_voice.frame_budget("Pick up the ball.") == 46  # 1.5 frames a character, rounded up, and 20
    assert make_voice.frame_budget("word " * 400) == 1024


def test_the_script_explains_itself_when_its_arguments_are_wrong(capsys):
    assert make_voice.main([]) == 2
    assert make_voice.main(["http://127.0.0.1:1", "en-us", "Pick up the ball."]) == 2
    assert "make_voice.py" in capsys.readouterr().out
