"""The reference's twelve-sentence track through this workshop's listener, against the real Gemma.

From the workshop's folder, one run (about two and a half minutes):

    env PYTHONPATH=src .venv/bin/python vla_testing/diagnostics/spoken_track_delays.py <npu|igpu> <quiet|talk> <out dir>

A stand-in microphone plays, in real time and in the recorded voice, twelve sentences, one every
ten seconds and then twenty seconds without one (``tests/spoken_track.py``: ``TRACK``, ``track``);
ten of them are commands, two are not. ``talk`` lets a second recorded voice talk all through it,
20 dB under the commands. The sound goes through the real ``Listener`` to a Gemma server this
script starts on the runner's port of ``configs/voice.toml`` and ends again. It is the measurement
of ``~/GitHub/listening_and_seeing`` (``bench/picture_load.py --pictures none`` at its commit
3853d9d), whose figures of 13 December 2026 are the ones to reach: 10 of 10 commands, no false
command, the median delay on the NPU 1.36 s in a quiet room and 1.63 s beside the second voice,
on the integrated graphics 0.44 s and 0.46 s.

A delivery is the listener's ``on_call``: the moment Gemma has written the call. Its delay is
counted from the last sample of the sentence's last word (``tests/spoken_track.py``: ``score``).

Written to the out directory: ``summary.json`` (the counts, the delays, one row per sentence),
``listener.log`` (the listener's line for every answer) and the server's log. One line is
printed per delivered command. Exit status: 0 the track was played to its end, 2 a setup failure
(nothing was measured).
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSHOP / "tests"))  # the track and its scoring are the tests' own

from spoken_track import TALK_DB, TRACK, score, stand_in_microphone, track  # noqa: E402

from so101_smolvla_sam3.voice.client import GemmaClient  # noqa: E402
from so101_smolvla_sam3.voice.commands import voice_ready  # noqa: E402
from so101_smolvla_sam3.voice.intents import INTENT_SYSTEM_PROMPT  # noqa: E402
from so101_smolvla_sam3.voice.microphone import Listener  # noqa: E402
from so101_smolvla_sam3.voice.server import GemmaServer  # noqa: E402
from so101_smolvla_sam3.voice.settings import BACKENDS, SetupFailure, load_settings  # noqa: E402
from so101_smolvla_sam3.voice.speech import SyntheticVoice  # noqa: E402

ROOMS = ("quiet", "talk")


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] not in BACKENDS or argv[2] not in ROOMS:
        print(f"usage: {argv[0]} <{'|'.join(BACKENDS)}> <{'|'.join(ROOMS)}> <out dir>", file=sys.stderr)
        return 2
    backend, room, out = argv[1], argv[2], Path(argv[3])
    ready, reason = voice_ready(backend)
    if not ready:
        print(f"SETUP FAILURE: {backend}: {reason}", file=sys.stderr)
        return 2
    import sounddevice

    out.mkdir(parents=True)
    settings = load_settings()
    rate = int(settings.listening["sample_rate"])
    try:
        sound, ends = track(SyntheticVoice(settings), [say for say, _ in TRACK], rate,
                            talk_db=TALK_DB if room == "talk" else None)
    except SetupFailure as failure:
        print(f"SETUP FAILURE: {failure}", file=sys.stderr)
        return 2
    seconds = len(sound) / 2 / rate
    ended = threading.Event()
    Microphone = stand_in_microphone(sound, rate, ended.set)  # the track's last frame ends the run
    sounddevice.RawInputStream = Microphone
    listening = logging.getLogger("so101_smolvla_sam3.voice.microphone")
    listening.setLevel(logging.INFO)
    listening.addHandler(logging.FileHandler(out / "listener.log", encoding="utf-8"))
    print(f"{backend}, {room}: a track of {seconds:.1f} s with {len(TRACK)} sentences", flush=True)

    deliveries, words = [], []

    def delivered(call, since_request: float) -> None:
        at = time.monotonic() - Microphone.began
        deliveries.append({"at_s": round(at, 3), "call": list(call.call), "request_s": round(since_request, 3)})
        print(f"delivery {len(deliveries)} at {at:6.2f} s of {seconds:.1f} s: {call.call}", flush=True)

    started = time.monotonic()
    try:
        server = GemmaServer(out, port=settings.runner_port, settings=settings, backend=backend).start()
    except SetupFailure as failure:
        print(f"SETUP FAILURE: {failure}", file=sys.stderr)
        return 2
    client = GemmaClient(server.base, settings, backend=backend)
    try:
        print(f"server ready after {time.monotonic() - started:.1f} s; warm-up {client.warm_up():.2f} s; "
              f"its log {server.log_path}", flush=True)
        listener = Listener(client, settings=settings).start(
            on_call=delivered,
            on_command=lambda whole: words.append(
                {"at_s": round(time.monotonic() - Microphone.began, 3), "call": list(whole.call),
                 "heard": whole.transcript}),
        )
        try:
            if not listener.opened.wait(30) or listener.error is not None:
                print(f"SETUP FAILURE: the stand-in microphone did not open: {listener.error}", file=sys.stderr)
                return 2
            # One bounded wait for the microphone's own event: the track's last frame was handed out.
            if not ended.wait(seconds + 30):
                print("SETUP FAILURE: the track did not play to its end", file=sys.stderr)
                return 2
        finally:
            listener.stop()
    finally:
        client.close()
        server.close()

    spoken = [{"say": say, "call": call, "end_s": round(end, 2)} for (say, call), end in zip(TRACK, ends)]
    result = score(spoken, deliveries)
    summary = {
        "backend": backend, "room": room, "talk_db": TALK_DB if room == "talk" else None,
        "track_seconds": round(seconds, 1),
        "window_s": float(settings.listening["window_s"]),
        "longest_sound_s": float(settings.request["longest_sound_s"]),
        "instructions_sha256": hashlib.sha256(INTENT_SYSTEM_PROMPT.encode()).hexdigest()[:12],
        **result["summary"],
        "microphone_overflows": listener.overflows,
        "rows": result["rows"], "false_command_rows": result["false_commands"], "words_heard": words,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("rows", "false_command_rows", "words_heard")}, indent=1))
    for row in result["rows"]:
        print(f"   {row['say']!r:52} expected {row['expected']}: "
              + (f"delivered {row['delay_s']} s after the last word" if row["delivered"]
                 else ("NOT DELIVERED" if row["expected"] else "no command expected")))
    for delivery in result["false_commands"]:
        print(f"   FALSE COMMAND at {delivery['at_s']} s: {delivery['call']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
