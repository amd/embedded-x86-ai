"""The workshop's recorded voice: every sentence that is spoken anywhere has its recording, and how one is made.

No server and no microphone. ``speech.SyntheticVoice`` reads a sentence's recording;
``voice/make_voice.py`` makes one from a speech server's answer. The same files are what Gemma 4
hears on the NPU and on the integrated graphics. From ~/GitHub/listening_and_seeing
(tests/test_synthetic_voice.py at its commit 3853d9d).
"""

from __future__ import annotations

import base64
import dataclasses
import json

import numpy as np
import pytest

import spoken_track
import test_gemma_listening_integration as listening
import test_gemma_warm_up_integration as warm_up
from so101_smolvla_sam3.cube_commands import REFUSED_SENTENCES, pick_sentences
from so101_smolvla_sam3.three_cube_rollout import run_three_cube_batch
from so101_smolvla_sam3.voice import examples, make_voice
from so101_smolvla_sam3.voice.settings import SetupFailure, load_settings
from so101_smolvla_sam3.voice.speech import MAKE, RATE, SyntheticVoice, voice_file


def sent_as_one_clip() -> list[str]:
    """Every sentence that is put into a quiet clip and sent to Gemma as one request: the cube test's,
    the table of voice/examples.py, the spoken stop sentences, the picks without an object and the warm-up's."""
    sentences = {sentence for sentence, _ in [*pick_sentences(), *REFUSED_SENTENCES]}
    sentences.update(case[1] for case in examples.CASES)
    sentences.update(sentence for sentence, _, _ in examples.CLIENT_CASES)
    sentences.update([*examples.SPOKEN_STOP_ORDERS, *examples.SPOKEN_NOT_STOP_ORDERS, *examples.PICKS_WITHOUT_AN_OBJECT])
    sentences.update([warm_up.SENTENCE, warm_up.BETWEEN])
    return sorted(sentences)


def spoken_anywhere() -> list[tuple[str, str]]:
    """(sentence, voice) of everything the workshop, its tests and its measurements play."""
    speaker = set(sent_as_one_clip())
    speaker.update(sentence for sentence, _ in [*listening.SPEECH, *spoken_track.TRACK])
    return [(sentence, "speaker") for sentence in sorted(speaker)] + [
        (sentence, "second") for sentence in spoken_track.TALK
    ]


@pytest.fixture(scope="module")
def voice() -> SyntheticVoice:
    return SyntheticVoice(load_settings())


@pytest.mark.parametrize("sentence, which", spoken_anywhere())
def test_every_sentence_that_is_spoken_has_its_recording(voice, sentence, which):
    sound = voice.say(sentence, RATE, which).astype(np.float64)
    assert np.abs(sound).max() == pytest.approx(voice.peak * 32767, abs=1)
    assert 0.15 * RATE < len(sound) < 8.0 * RATE, len(sound) / RATE
    # No quiet before or after the sentence: a track's times are the sentence's own.
    loud = np.flatnonzero(np.abs(sound) > 0.005 * np.abs(sound).max())
    assert loud[0] < 0.005 * RATE and len(sound) - 1 - loud[-1] < 0.005 * RATE, (loud[0], len(sound) - 1 - loud[-1])


@pytest.mark.parametrize("sentence", sent_as_one_clip())
def test_every_sentence_that_is_sent_as_one_clip_fits_the_clip(voice, sentence):
    clip, spoken_s = voice.clip(sentence)  # a sentence that does not fit is a SetupFailure
    assert 0.15 < spoken_s <= voice.clip_s - voice.lead_s


def test_a_recording_is_found_by_the_sentences_words_however_they_are_written(voice):
    directory = voice.directory
    assert voice_file("pick up the ball", "speaker", directory) == directory / "speaker" / "pick-up-the-ball.wav"
    assert voice_file("Pick up the ball.", "speaker", directory) == voice_file("pick up the ball", "speaker", directory)
    assert voice_file("That is all for today, thank you.", "speaker", directory).name == "that-is-all-for-today-thank-you.wav"
    assert voice_file("don't stop", "speaker", directory).name == "don't-stop.wav"
    assert voice_file("pick up the ball", "second", directory) != voice_file("pick up the ball", "speaker", directory)


def test_a_sentence_without_a_recording_fails_and_names_what_makes_one(voice):
    with pytest.raises(SetupFailure, match="no recording of 'this sentence was never recorded'") as failure:
        voice.say("this sentence was never recorded", RATE)
    assert MAKE in str(failure.value) and "make_voice" in MAKE
    with pytest.raises(SetupFailure, match="no voice 'en-us'"):
        voice.say("pick up the ball", RATE, "en-us")


def test_a_spoken_batch_with_a_sentence_that_has_no_recording_stops_before_anything_is_loaded(tmp_path):
    """The three-cube runner with --spoken and a sentence file of the user's own."""
    sentences = [[{"say": "put the red cube in the box", "cube": "red"},
                  {"say": "grab the purple one for me", "cube": None}]]
    with pytest.raises(SetupFailure, match="no recording of 'grab the purple one for me'") as failure:
        run_three_cube_batch(1, destination=tmp_path / "batch", pictures="unedited", sentences=sentences, spoken=True)
    assert MAKE in str(failure.value)
    assert not (tmp_path / "batch").exists()  # no folder, no Gemma server, no SmolVLA


def test_the_same_sentence_is_the_same_sound_every_time_and_another_sentence_is_another(voice):
    first = voice.clip("put the red cube in the box")
    for other in ("learn the stack", "stop robot"):
        voice.clip(other)
    assert voice.clip("put the red cube in the box") == first
    assert SyntheticVoice(voice.settings).clip("put the red cube in the box") == first  # another object, the same files
    assert voice.clip("stop robot")[0] != first[0]


def test_a_made_recording_is_stored_without_its_quiet_where_the_voice_reads_it(tmp_path):
    settings = load_settings()
    rate = 24000  # the speech server's
    tone = 8000 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)  # one second
    pcm = np.concatenate([np.zeros(rate // 2), tone, np.zeros(rate)]).astype("<i2").tobytes()

    path = make_voice.store("A new sentence.", "speaker", pcm, rate, tmp_path)

    assert path == tmp_path / "speaker" / "a-new-sentence.wav"
    # A voice whose recordings are that directory reads it.
    elsewhere = dataclasses.replace(settings, synthetic_voice={**settings.synthetic_voice, "peak": 0.1})
    reader = SyntheticVoice(elsewhere)
    reader.directory = tmp_path
    sound = reader.say("a new sentence", RATE)
    assert len(sound) == pytest.approx(RATE, abs=0.01 * RATE)  # the second of tone; the quiet is gone
    assert np.abs(sound.astype(np.float64)).max() == pytest.approx(0.1 * 32767, abs=1)
    with pytest.raises(SetupFailure, match="only quiet"):
        make_voice.store("Nothing.", "speaker", bytes(2 * rate), rate, tmp_path)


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
    with pytest.raises(SetupFailure, match="did not send pcm"):
        make_voice.sound_of([_line({"audio": {"data": "AAAA", "format": "wav", "sample_rate": 24000}})])
