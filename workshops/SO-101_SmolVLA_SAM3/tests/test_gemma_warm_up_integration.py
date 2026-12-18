"""After the client's warm-up, the first command takes what a later one takes: the real Gemma, each backend.

A server of the test's own is started on the runner's port of configs/voice.toml and warmed up the way the
demo's start does (``GemmaClient.warm_up``). The first command follows the warm-up at once (its clip is
made before), then another command, then the first one's sentence again. The first and the later request
are the same sentence, sent the same way, each read to its end and each following a request that was read
to its end, so they differ in one thing only: which came first.

Why "at once": a warm-up may leave the server busy behind it. The warm-up this one replaced, one typed
request that ended at its call, did: FastFlowLM was still cancelling it ("NPU busy, request queued"), and
llama-server gave the first command its other request slot, which had read nothing.

Once per backend that is set up; a backend that is not set up is skipped with what is missing
(scripts/setup_voice.sh), anything else that goes wrong fails. The server needs its processor to itself.
"""

from __future__ import annotations

import pytest

from so101_smolvla_sam3.voice.client import GemmaClient
from so101_smolvla_sam3.voice.commands import voice_ready
from so101_smolvla_sam3.voice.server import GemmaServer
from so101_smolvla_sam3.voice.settings import BACKENDS, load_settings
from so101_smolvla_sam3.voice.speech import SyntheticVoice

READY = {backend: voice_ready(backend) for backend in BACKENDS}
pytestmark = pytest.mark.skipif(
    not any(ready for ready, _ in READY.values()),
    reason="voice: " + "; ".join(f"{backend}: {reason}" for backend, (_, reason) in READY.items()),
)

SENTENCE = "put the green cube in the bin"
BETWEEN = "pick up the red cube"
# What the first command may take more than the later one: 15 % and 0.05 s. Measured on 2026-11-30,
# seconds to the call, first against later (TESTING_LEDGER.md of that date). With the warm-up as it is:
# FastFlowLM spoken 1.50 against 1.46, typed 0.80 against 0.81; llama-server spoken 0.37 against 0.35,
# typed 0.22 against 0.21. With the warm-up it replaced, this test run against it: FastFlowLM spoken 1.91
# against 1.47, typed 1.21 against 0.81; llama-server spoken 1.07 against 0.35, typed 0.82 against 0.22.
SHARE, EXTRA_S = 1.15, 0.05


@pytest.fixture(params=BACKENDS)
def fresh(request, tmp_path):
    """A Gemma server of the test's own that has answered nothing yet, and its client."""
    backend = request.param
    ready, reason = READY[backend]
    if not ready:
        pytest.skip(f"{backend}: {reason}")
    settings = load_settings()
    server = GemmaServer(tmp_path, port=settings.runner_port, settings=settings, backend=backend).start()
    client = GemmaClient(server.base, settings, backend=backend)
    try:
        yield client
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize("how", ("spoken", "typed"))
def test_the_first_command_after_the_warm_up_is_as_fast_as_a_later_one(fresh, how):
    client = fresh
    voice = SyntheticVoice(client.settings)
    clips = {sentence: voice.clip(sentence)[0] for sentence in (SENTENCE, BETWEEN)}  # before the warm-up

    def to_the_call(sentence: str) -> float:
        """One command, its answer read to the end; the seconds the client counted to its call."""
        answer = client.parse_audio(clips[sentence]) if how == "spoken" else client.parse(sentence)
        assert answer.intent.value == "pick_place", (sentence, answer)
        return client.last_call_s

    warm = client.warm_up()
    first = to_the_call(SENTENCE)  # at once after the warm-up
    between = to_the_call(BETWEEN)
    later = to_the_call(SENTENCE)
    print(
        f"{client.backend} {how}: warm-up of {client.request_slots} request slot(s) {warm:.2f} s; seconds to the "
        f"call, the first command {first:.2f}, the next {between:.2f}, the first one's sentence again {later:.2f}"
    )
    assert first <= SHARE * later + EXTRA_S, (first, later)
