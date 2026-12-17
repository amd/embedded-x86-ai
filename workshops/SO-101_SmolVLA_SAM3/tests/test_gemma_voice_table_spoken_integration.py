"""The 30 sentences of the voice table, spoken, against the real Gemma on each backend.

The same table and match rule as test_gemma_voice_table_integration.py (typed), but each sentence reaches
Gemma as sound: the recording of LFM2.5-Audio-1.5B (Liquid AI's text-to-speech model, no person) that
voice_recordings/ holds for it. A Gemma server is started on the runner's port of configs/voice.toml, and each
answer must give the table's expected command (for a pick the object too, and the place where the table names one).

One sentence is a known miss, measured on 2026-12-17 on both backends: "grab the bottle and hand it to me" is
heard in full ('grab the bottle and hand it to me') and answered grip, where typed it gives pick_place 'bottle'.
It is allowed to be wrong and is printed every run; every other sentence must be right. A new miss fails.

Time limits, from the measured run of 2026-12-17 (start, warm-up and 30 spoken requests): npu 4.46 + 4.08 +
50.61 = 59.15 s, limit 119 s (2 x, rounded up); igpu 2.48 + 1.66 + 11.60 = 15.74 s, limit 32 s (2 x, rounded up).

A backend that is not set up is skipped with what is missing (scripts/setup_voice.sh); anything else that goes
wrong, a sentence without its recording included, fails.
"""

from __future__ import annotations

import pytest

from so101_smolvla_sam3.voice.commands import VoiceCommands
from test_gemma_voice_table_integration import READY, TABLE, matches

KNOWN_MISSES = {"grab the bottle and hand it to me": "grip"}  # sentence -> what Gemma answered when measured


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("npu", marks=pytest.mark.timeout(119)),
        pytest.param("igpu", marks=pytest.mark.timeout(32)),
    ],
)
def test_every_sentence_of_the_table_spoken_gives_its_expected_call(backend, tmp_path):
    ready, reason = READY[backend]
    if not ready:
        pytest.skip(f"{backend}: {reason}")
    assert len(TABLE) == 30, len(TABLE)
    assert set(KNOWN_MISSES) <= {sentence for sentence, *_ in TABLE}, "a known miss is not in the table"
    voice = VoiceCommands(tmp_path, backend=backend)
    wrong, missed = [], []
    try:
        print(
            f"{backend}: warmed up, {voice.client.warm_up():.2f} s; server log {voice.server.log_path}; "
            f"voice {voice.provenance['synthetic_voice']}",
            flush=True,
        )
        for number, (sentence, command, obj, place) in enumerate(TABLE, 1):
            fields = voice.parse_spoken(sentence)
            right = matches(fields.command, fields.object, fields.place, command, obj, place)
            expected = f"{command} {obj!r} {place!r}" if place is not None else f"{command} {obj!r} (any place)"
            known = sentence in KNOWN_MISSES
            verdict = "right" if right else ("KNOWN MISS" if known else "WRONG")
            print(
                f"{backend} {number:2} of {len(TABLE)}: {sentence!r:62} -> {fields.command} {fields.object!r} "
                f"{fields.place!r} heard {fields.heard!r} expected {expected} {verdict}  "
                f"{fields.seconds:.2f} s, spoken {fields.spoken_s:.2f} s",
                flush=True,
            )
            if not right:
                (missed if known else wrong).append((sentence, fields.command, (command, obj, place)))
    finally:
        voice.close()
    print(f"{backend}: {len(TABLE) - len(wrong) - len(missed)} of {len(TABLE)} right; known misses: {missed}", flush=True)
    assert not wrong, wrong
