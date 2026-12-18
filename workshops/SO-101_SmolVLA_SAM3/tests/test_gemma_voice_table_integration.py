"""The 30 sentences of the voice table, typed, against the real Gemma on each backend.

The table is the tool-call test's sentences (examples.CASES, each with its place) and the client's own list
(examples.CLIENT_CASES, which names no place for a pick): 30 sentences in all, the table of the removed
notebook voice_control_test.ipynb, section 5, ported on 2026-12-17. Each sentence is sent typed to a Gemma
server this test starts on the runner's port of configs/voice.toml, and its answer must give the expected
command; for a pick the object too, and the place where the table names one. Every one must be right.

Time limits, measured on this machine on 2026-12-17 with one request per backend (a cold start, the warm-up,
then one typed sentence): npu 4.28 s start, 4.26 s warm-up, 2.01 s per request; igpu 6.79 s start, 1.67 s
warm-up, 0.52 s per request. Projected for 30 sentences: npu 4.28 + 4.26 + 30 x 2.01 = 68.8 s, limit 140 s
(2 x the projection, rounded up); igpu 6.79 + 1.67 + 30 x 0.52 = 24.1 s, limit 50 s (2 x, rounded up).

A backend that is not set up is skipped with what is missing (scripts/setup_voice.sh); anything else that goes
wrong fails.
"""

from __future__ import annotations

import pytest

from so101_smolvla_sam3.voice import examples
from so101_smolvla_sam3.voice.client import GemmaClient
from so101_smolvla_sam3.voice.commands import voice_ready
from so101_smolvla_sam3.voice.intents import ParsedCommand
from so101_smolvla_sam3.voice.server import GemmaServer
from so101_smolvla_sam3.voice.settings import BACKENDS, load_settings

READY = {backend: voice_ready(backend) for backend in BACKENDS}


def _table() -> list[tuple[str, str, str, str | None]]:
    """(sentence, command, object, place) of each row; the place is None where the client's list names none."""
    rows = [(sentence, command, obj, place) for _, sentence, command, obj, place in examples.CASES]
    listed = {sentence for sentence, *_ in rows}
    rows += [
        (sentence, intent.value, obj or "", None if intent.value == "pick_place" else "")
        for sentence, intent, obj in examples.CLIENT_CASES
        if sentence not in listed
    ]
    return rows


TABLE = _table()


def matches(got_command: str, got_object: str, got_place: str, command: str, obj: str, place: str | None) -> bool:
    """The command; for pick_place also the object, and the place where the table names one.

    The one match rule of the table; the spoken test (test_gemma_voice_table_spoken_integration.py) uses it too."""
    if got_command != command:
        return False
    if command != "pick_place":
        return True
    return examples.same(got_object, obj) and (place is None or examples.same(got_place, place))


def _right(got: ParsedCommand, command: str, obj: str, place: str | None) -> bool:
    return matches(got.intent.value, got.params.get("object", ""), got.place, command, obj, place)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("npu", marks=pytest.mark.timeout(140)),
        pytest.param("igpu", marks=pytest.mark.timeout(50)),
    ],
)
def test_every_sentence_of_the_table_typed_gives_its_expected_call(backend, tmp_path):
    ready, reason = READY[backend]
    if not ready:
        pytest.skip(f"{backend}: {reason}")
    assert len(TABLE) == 30, len(TABLE)
    settings = load_settings()
    server = GemmaServer(tmp_path, port=settings.runner_port, settings=settings, backend=backend).start()
    client = GemmaClient(server.base, settings, backend=backend)
    wrong = []
    try:
        print(f"{backend}: warmed up, {client.warm_up():.2f} s; server log {server.log_path}", flush=True)
        for number, (sentence, command, obj, place) in enumerate(TABLE, 1):
            got = client.parse(sentence)
            right = _right(got, command, obj, place)
            expected = f"{command} {obj!r} {place!r}" if place is not None else f"{command} {obj!r} (any place)"
            print(
                f"{backend} {number:2} of {len(TABLE)}: {sentence!r:62} -> {got.call} expected {expected} "
                f"{'right' if right else 'WRONG'}  {client.last_total_s:.2f} s",
                flush=True,
            )
            if not right:
                wrong.append((sentence, got.call, (command, obj, place)))
    finally:
        client.close()
        server.close()
    assert not wrong, wrong
