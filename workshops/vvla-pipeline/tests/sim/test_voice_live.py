# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The speech front end against the real Gemma 4: sentences in, commands out, as a user hears it.

A stand-in microphone plays sentences in a synthetic voice (recordings of
LFM2.5-Audio, see ``synthetic_voice.py``), in real time, into the real
``open_voice`` session: the offset removal, Silero, the microphone's continuous
buffer, and the requests about its newest sound to a ``llama-server`` this test
starts on a free port, on the integrated graphics. The sound is made as a quiet
built-in microphone delivers it: samples around +1028, speech at a tenth of
full scale.

Needs the Gemma 4 files, the Silero model and the built llama-server
(``scripts/ensure_voice.sh``). A missing piece fails the test; nothing is
skipped.

Each time Gemma has answered it is asked about the newest three seconds of the
sound, as soon as they hold new voice. Nothing waits for the speaker to stop.
A window is cut at the speaker's last pause, so it does not end inside a
sentence. A command is delivered from the first answer that gives it, and not
again from a window that overlaps the one that delivered it. Five tracks are
played. Each test prints every answer Gemma wrote, every command delivered,
and for each sentence the seconds from its last word to its command. A
sentence's command is the first delivery of exactly its command and object
between 1 s before and 10 s after its last word; every other delivery is
printed as a command nobody spoke.

What is asserted, and what each floor or ceiling was measured as, stands
beside each track's settings below:

quiet room      twelve sentences, one every 10 s, ten of them commands. "stop
                robot" is delivered, and the commands come in the order spoken,
                the call before the words. Counted against a floor.
second voice    the same twelve sentences while a second synthetic voice talks
                all through the track without a pause, 20 dB under the
                commands: people near the robot. Counted against a floor and a
                ceiling.
never pausing   one speaker, 0.25 s between sentences, three commands among
                other talk. A command comes before the speaker's next sentence
                is over, and "stop robot" stops.
goes on at once a command and 0.04 s later more talk. The command is delivered
                once, while the speaker is still talking, and nothing else is.
half a command  "pick up", a gap, "the ball", then "do not go home". One
                command, after "the ball": a spoken pick without an object is
                not delivered.

The typed tests ask the same server without sound.
"""

from __future__ import annotations

import io
import json
import socket
import threading
import time
import wave
from dataclasses import dataclass

import numpy as np
import pytest

from synthetic_voice import RATE, SPEECH_PEAK, microphone_bytes, spoken, stand_in_microphone, track, track_every
from vla_pipeline.llm.intents import Intent, ParsedCommand
from vla_pipeline.utils.config import load_config

pytestmark = [pytest.mark.sim, pytest.mark.hw, pytest.mark.slow, pytest.mark.timeout(180)]

# (sentence, the command it must give, its object). Intent.UNKNOWN: no command.
# The track of the quiet room and of the second voice: twelve sentences, one every ten seconds,
# ten of them commands, then twenty seconds without a sentence. Every command of the robot is
# in it; pick_place twice, once in a longer sentence.
SENTENCES = [
    ("stop robot", Intent.STOP, ""),
    ("pick up the ball", Intent.PICK_PLACE, "ball"),
    ("go home", Intent.HOME, ""),
    ("wave at me", Intent.WAVE, ""),
    ("fetch the cube", Intent.FETCH_BLOCK, ""),
    ("show me your best dance moves", Intent.DANCE, ""),
    ("open your hand", Intent.RELEASE, ""),
    ("hold this pencil for me", Intent.GRIP, ""),
    ("copy my arm movements", Intent.GESTURE_MIMIC, ""),
    ("grab the bottle and hand it to me", Intent.PICK_PLACE, "bottle"),
    ("what is the weather like today", Intent.UNKNOWN, ""),
    ("who built this robot", Intent.UNKNOWN, ""),
]
EVERY_S, LEAD_S, TAIL_S = 10.0, 1.5, 20.0
# Of the ten commands. Measured 2026-12-13 with the recorded voice: 10 in each of three runs,
# none that nobody spoke. (With the voice the tests spoke with before, 9 and one that nobody
# spoke; Gemma wrote down only 33 of 60 clips of that voice as spoken, see
# synthetic_voice.py.) The working
# reference (listening_and_seeing, bench/picture_load.py on its own twelve sentences in its
# own voice, this machine, the same day): 7 with 3 nobody spoke without its wait for a pause
# in a quiet room, 8 with 2 with that wait.
QUIET_AT_LEAST = 10

# One speaker who does not stop talking: 0.25 s between sentences.
TALK = [
    ("so this is our new demo for the show", Intent.UNKNOWN, ""),
    ("pick up the ball", Intent.PICK_PLACE, "ball"),
    ("and as you can see it works rather well", Intent.UNKNOWN, ""),
    ("go home", Intent.HOME, ""),
    ("we trained it for a couple of weeks", Intent.UNKNOWN, ""),
    ("stop robot", Intent.STOP, ""),
    ("that is all for today thank you", Intent.UNKNOWN, ""),
]
TALK_GAP_S, TALK_LEAD_S, TALK_TAIL_S = 0.25, 1.0, 4.0
# Of the three commands. Measured 2026-12-13 with the recorded voice: 3 in each of three runs,
# none that nobody spoke. (With the voice before, 2 in each of five runs: "pick up the ball",
# said 0.25 s after another sentence, was answered "none".)
TALK_AT_LEAST = 3

# A command, and the speaker goes on at once: 0.04 s between the two sentences.
ON = [
    ("pick up the ball", Intent.PICK_PLACE, "ball"),
    ("and then we will see what happens next", Intent.UNKNOWN, ""),
]
ON_GAP_S, ON_LEAD_S, ON_TAIL_S = 0.04, 1.0, 3.0

# Half a command, a gap, its other half; then a sentence that says not to do something.
UNFINISHED = [
    ("pick up", Intent.UNKNOWN, ""),
    ("the ball", Intent.PICK_PLACE, "ball"),
    ("do not go home", Intent.UNKNOWN, ""),
]
UNFINISHED_GAP_S, UNFINISHED_LEAD_S, UNFINISHED_TAIL_S = 0.8, 1.0, 3.0

# A second voice talks all through the same track, this many dB under the commands.
# Measured 2026-12-13 with the two recorded voices: 10 of the 10 commands in each of three
# runs. In one of the two runs before ``from_first_pause`` cut off speech the window before
# had held, one command nobody spoke was delivered (a pick of the pencil, from the end of
# "hold this pencil for me"); in the run with that cut, none. The working reference's own
# result beside a second voice, on its own twelve sentences in its own voice on this machine
# the same day: 8 of 10 commands, 5 that nobody spoke. (With the voice before, 8 of 10 with
# 5 nobody spoke here too.)
SHOW_TALK_DB = -20.0
SHOW_AT_LEAST = 10      # of the ten commands
SHOW_FALSE_AT_MOST = 0  # commands nobody spoke

# A delivery is a sentence's command when it comes in this span around the sentence's last word:
# half a sentence may already be the command, and ten seconds later the next sentence begins.
EARLIEST_S, COUNTED_UNTIL_S = -1.0, 10.0

# No command later than this after its sentence's last word, in the two tracks that assert it.
LATEST_S = 3.5


@dataclass
class Request:
    """One request to Gemma about the microphone's newest sound, and its answer.
    Times are seconds since the microphone began."""

    asked: float
    call_at: float | None  # Gemma had written the call and its delimiter; None for an answer without a call
    ended: float  # the answer was complete
    sound_s: float  # the seconds of sound in the request's clip
    sound_from: float  # the piece of sound the buffer handed out for the request began here ...
    sound_to: float  # ... and ended here
    answer: ParsedCommand


def _seconds_of(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as clip:
        return clip.getnframes() / clip.getframerate()


def _listen(monkeypatch, tmp_path, sound: bytes):
    """Play ``sound`` to the real speech session, in real time, to its end.

    Returns (the session's events, its requests to Gemma). An event is ("command", when, the
    delivered JSON) or ("heard", when, the words); ``when`` is seconds since the microphone
    began.
    """
    played = threading.Event()  # set by the microphone when the sound's last frame has been read
    Microphone = stand_in_microphone(sound, played.set)

    import sounddevice

    import vla_pipeline.llm.voice as voice
    from vla_pipeline.llm.llama_intent import REQUEST_TIMEOUT_S
    from vla_pipeline.llm.voice import open_voice

    handed_out = []  # the pieces of sound the session's buffer handed out, in order

    class Recorded(voice.ContinuousBuffer):
        """The session's own buffer; each piece it hands out is kept."""

        def next_window(self, wait: bool = True):
            window = super().next_window(wait)
            if window is not None:
                handed_out.append(window)
            return window

    monkeypatch.setattr(voice, "ContinuousBuffer", Recorded)
    monkeypatch.setattr(sounddevice, "RawInputStream", Microphone)
    cfg = load_config()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        cfg["gemma4-e4b-it"]["port"] = sock.getsockname()[1]  # a server of this test's own
    cfg.setdefault("system", {})["log_dir"] = str(tmp_path)

    session = open_voice(cfg)
    events: list[tuple[str, float, object]] = []
    requests: list[Request] = []
    try:
        assert not session.error, f"the voice front end is not ready ({session.error}); run scripts/ensure_voice.sh"

        def at() -> float:
            return time.monotonic() - Microphone.began

        ask = session.llm.parse_audio

        def recorded(wav, on_call=None):
            """The parser's own request, passed through, with its times and its answer kept."""
            asked, call_at = at(), []

            def call_written(call, seconds):
                call_at.append(at())
                if on_call is not None:
                    on_call(call, seconds)

            # One thread takes a piece from the buffer and asks about it: the newest piece is this request's.
            piece = handed_out[-1]
            answer = ask(wav, on_call=call_written)
            requests.append(Request(
                asked, call_at[0] if call_at else None, at(), _seconds_of(wav),
                piece.start - Microphone.began, piece.end - Microphone.began, answer))
            return answer

        monkeypatch.setattr(session.llm, "parse_audio", recorded)
        session.start(
            lambda text: events.append(("command", at(), json.loads(text))),
            stop_check=played.is_set,
            on_heard=lambda words: events.append(("heard", at(), words)),
        )
        assert session.opened.wait(30) and not session.error, session.error
        session._thread.join(len(sound) / 2 / RATE + 60)  # the microphone thread ends when the sound has
        assert not session._thread.is_alive(), "the microphone thread did not end"
        # A request may be under way when the track ends: the thread that asks Gemma ends when
        # that request is answered, and it is before the session is closed.
        session._gemma_thread.join(REQUEST_TIMEOUT_S)
        assert not session._gemma_thread.is_alive(), "a request to Gemma did not end"
    finally:
        session.close()
    return events, requests


def _call(command: str, obj: str | None) -> tuple[str, str]:
    """A call as the robot takes it: (command, object), the object for ``pick_place`` only.

    No other behavior reads the object (``run_pick_place`` in
    ``vla_pipeline/behaviors/manipulation.py`` is its one reader), and Gemma sometimes names
    one all the same: the cube of "fetch the cube", the pencil of "hold this pencil for me".
    """
    return command, (obj or "") if command == Intent.PICK_PLACE.value else ""


def _score(sentences, ends, commands):
    """(rows, commands nobody spoke).

    ``commands`` are the deliveries as (when, (command, object)). A sentence that is a command
    takes the first delivery no earlier sentence took that is exactly its call and came
    between ``EARLIEST_S`` and ``COUNTED_UNTIL_S`` after its last word. A spoken stop takes
    every stop in that span: a stop is delivered every time Gemma returns it. A row is
    (sentence, is it a command, seconds from its last word to its first delivery or None).
    Every delivery no sentence took is a command nobody spoke.
    """
    used, rows = set(), []
    for (sentence, intent, obj), end in zip(sentences, ends):
        delay = None
        if intent is not Intent.UNKNOWN:
            for index, (when, call) in enumerate(commands):
                if index in used or call != (intent.value, obj) or not EARLIEST_S <= when - end <= COUNTED_UNTIL_S:
                    continue
                used.add(index)
                if delay is None:
                    delay = when - end
                if intent is not Intent.STOP:
                    break
        rows.append((sentence, intent is not Intent.UNKNOWN, delay))
    nobody_spoke = [(when, call) for index, (when, call) in enumerate(commands) if index not in used]
    return rows, nobody_spoke


def _report(title: str, sentences, begins, ends, events, requests, log):
    """Print what Gemma wrote, what was delivered and the table of sentences.

    Returns (the deliveries as (when, (command, object)), the rows, the commands nobody spoke).
    """
    print(f"\n{title}:")
    for (sentence, intent, obj), begin, end in zip(sentences, begins, ends):
        wanted = "no command" if intent is Intent.UNKNOWN else f"{intent.value}({obj})"
        print(f"spoken {begin:6.2f} to {end:6.2f} s: {sentence!r} -> {wanted}")
    for request in requests:
        if request.call_at is None and not request.answer.transcript:
            continue  # answered "none"
        answer = request.answer
        call = "no call" if request.call_at is None else f"call at {request.call_at:6.2f} s"
        print(f"asked at {request.asked:6.2f} s about {request.sound_s:.2f} s of sound, {call}, complete at "
              f"{request.ended:6.2f} s: {answer.intent.value}({answer.object_name or ''}) heard {answer.transcript!r}")
    commands = [(when, _call(data["command"], data["object"])) for kind, when, data in events if kind == "command"]
    for when, call in commands:
        print(f"delivered at {when:6.2f} s: {call[0]}({call[1]})")
    rows, nobody_spoke = _score(sentences, ends, commands)
    for sentence, is_command, delay in rows:
        result = "no command expected" if not is_command else (
            "NOT delivered" if delay is None else f"command {delay:5.2f} s after its last word")
        print(f"  {sentence!r:40} {result}")
    for when, call in nobody_spoke:
        print(f"  NOBODY SPOKE IT, delivered at {when:6.2f} s: {call[0]}({call[1]})")
    delays = sorted(delay for _, is_command, delay in rows if is_command and delay is not None)
    spoken_commands = sum(is_command for _, is_command, _ in rows)
    nothing = sum(request.call_at is None and not request.answer.transcript for request in requests)
    timing = (f"seconds from the last word to the command, min / middle / max: "
              f"{delays[0]:.2f} / {delays[len(delays) // 2]:.2f} / {delays[-1]:.2f}" if delays else "no command delivered")
    print(f"{len(delays)} of {spoken_commands} commands delivered, {len(nobody_spoke)} delivered that nobody spoke; "
          f'{len(requests)} requests, {nothing} of them answered "none"; {timing}; server log: {log}')
    return commands, rows, nobody_spoke


def _assert_the_call_came_before_the_words(events, requests) -> None:
    # After each command its words, once: command, heard, command, heard...
    kinds = [kind for kind, _, _ in events]
    assert kinds == ["command", "heard"] * (len(kinds) // 2), events
    for (_, command_at, data), (_, heard_at, words) in zip(events[::2], events[1::2]):
        assert data["heard"] == ""  # the words follow in their own event
        # The command was delivered while Gemma was writing one answer, before that answer was
        # complete, and it is that answer's call; its words came when the answer was complete.
        inside = [request for request in requests if request.asked < command_at < request.ended]
        assert len(inside) == 1 and heard_at >= inside[0].ended, (command_at, heard_at)
        answer = inside[0].answer
        assert (answer.intent.value, answer.object_name or "") == (data["command"], data["object"])
        assert words == answer.transcript and words, "Gemma wrote down no words for a command"


def _assert_no_command_came_late(rows) -> None:
    late = [(sentence, round(delay, 2)) for sentence, _, delay in rows if delay is not None and delay > LATEST_S]
    assert not late, late


def test_the_scoring_counts_a_stop_for_another_sentence_and_not_the_repeats_of_a_spoken_stop():
    """The scoring alone, without Gemma: made-up deliveries."""
    sentences = [("stop robot", Intent.STOP, ""), ("we trained it for a couple of weeks", Intent.UNKNOWN, "")]
    ends = [2.0, 32.0]
    stop = (Intent.STOP.value, "")
    # Two stops within ten seconds of the spoken one are that stop and its repeat; one for the
    # sentence that is no command, thirty seconds later, is a command nobody spoke.
    rows, nobody_spoke = _score(sentences, ends, [(1.8, stop), (3.5, stop), (31.9, stop)])
    assert rows[0][:2] == ("stop robot", True) and rows[0][2] == pytest.approx(-0.2)
    assert rows[1] == ("we trained it for a couple of weeks", False, None)
    assert nobody_spoke == [(31.9, stop)]


def test_the_scoring_gives_a_command_to_a_sentence_only_in_the_span_around_its_last_word():
    """The scoring alone, without Gemma: a wave that comes with a later sentence is not "wave at me"."""
    sentences = [("wave at me", Intent.WAVE, ""), ("show me your best dance moves", Intent.DANCE, "")]
    ends = [9.0, 23.0]
    wave, dance = (Intent.WAVE.value, ""), (Intent.DANCE.value, "")
    # 14.3 s after "wave at me", and no dance: no sentence's command.
    rows, nobody_spoke = _score(sentences, ends, [(23.3, wave)])
    assert [delay for _, _, delay in rows] == [None, None]
    assert nobody_spoke == [(23.3, wave)]
    # More than a second before the sentence's last word is too early as well.
    rows, nobody_spoke = _score(sentences, ends, [(7.9, wave)])
    assert rows[0][2] is None and nobody_spoke == [(7.9, wave)]
    # Each command once, in its span; a second wave in the span is a command nobody spoke.
    rows, nobody_spoke = _score(sentences, ends, [(9.3, wave), (11.0, wave), (22.5, dance)])
    assert rows[0][2] == pytest.approx(0.3) and rows[1][2] == pytest.approx(-0.5)
    assert nobody_spoke == [(11.0, wave)]


def test_spoken_commands_in_a_quiet_room_are_each_delivered_the_call_before_the_words(monkeypatch, tmp_path):
    sound, begins, ends = track_every([sentence for sentence, _, _ in SENTENCES], EVERY_S, LEAD_S, TAIL_S)
    events, requests = _listen(monkeypatch, tmp_path, sound)
    _, rows, _ = _report("in a quiet room", SENTENCES, begins, ends, events, requests, tmp_path / "llama-server.log")

    # The commands spoken are delivered, with their objects, in the order spoken; "stop robot" always.
    missing = [sentence for sentence, is_command, delay in rows if is_command and delay is None]
    delivered = sum(is_command and delay is not None for _, is_command, delay in rows)
    assert delivered >= QUIET_AT_LEAST, missing
    assert rows[0][0] == "stop robot" and rows[0][2] is not None, "the stop was not delivered"
    came = [end + delay for (_, is_command, delay), end in zip(rows, ends) if is_command and delay is not None]
    assert came == sorted(came), came
    _assert_no_command_came_late(rows)
    _assert_the_call_came_before_the_words(events, requests)


def test_commands_are_delivered_while_the_speaker_keeps_talking(monkeypatch, tmp_path):
    sound, begins, ends = track([sentence for sentence, _, _ in TALK], TALK_GAP_S, TALK_LEAD_S, TALK_TAIL_S)
    events, requests = _listen(monkeypatch, tmp_path, sound)
    _, rows, _ = _report(
        "one speaker who does not stop talking", TALK, begins, ends, events, requests, tmp_path / "llama-server.log")

    delivered = [index for index, (_, is_command, delay) in enumerate(rows) if is_command and delay is not None]
    assert len(delivered) >= TALK_AT_LEAST, rows
    assert rows[[sentence for sentence, _, _ in TALK].index("stop robot")][2] is not None, "the stop was not delivered"
    # Each command that was delivered came before the speaker's next sentence was over: while
    # the speaker was still talking.
    for index in delivered:
        came = ends[index] + rows[index][2]
        assert begins[index] < came < ends[index + 1], (TALK[index][0], came, ends[index + 1])
    _assert_the_call_came_before_the_words(events, requests)


def test_a_command_is_delivered_once_while_the_speaker_goes_on_without_a_pause(monkeypatch, tmp_path):
    sound, begins, ends = track([sentence for sentence, _, _ in ON], ON_GAP_S, ON_LEAD_S, ON_TAIL_S)
    events, requests = _listen(monkeypatch, tmp_path, sound)
    commands, _, _ = _report(
        "a command, and the speaker goes on at once", ON, begins, ends, events, requests, tmp_path / "llama-server.log")

    # The command, once, and nothing else (measured in each of three runs) ...
    assert [call for _, call in commands] == [(Intent.PICK_PLACE.value, "ball")], commands
    # ... after its sentence began and before the speaker's last word: there is no pause
    # between the two sentences, and nothing waited for the speaker to stop.
    assert begins[0] < commands[0][0] < ends[1], (commands[0][0], ends[1])
    _assert_the_call_came_before_the_words(events, requests)


def test_half_a_command_gives_nothing_until_it_is_finished_and_a_negation_gives_nothing(monkeypatch, tmp_path):
    """ "pick up" alone is asked about before "the ball" is said.

    Gemma is told to write pick_place without a name when no object is named, and the session
    does not deliver a spoken pick without an object. Before that (measured 2026-12-12 and
    2026-12-13) Gemma named an object nobody said ("pick up the block", "the cup", "object"),
    that command was delivered, and the right one was then held back as its repeat.
    """
    sound, begins, ends = track(
        [sentence for sentence, _, _ in UNFINISHED], UNFINISHED_GAP_S, UNFINISHED_LEAD_S, UNFINISHED_TAIL_S)
    events, requests = _listen(monkeypatch, tmp_path, sound)
    commands, _, _ = _report(
        '"pick up", a gap, "the ball", then "do not go home"', UNFINISHED, begins, ends, events, requests,
        tmp_path / "llama-server.log")
    _assert_the_call_came_before_the_words(events, requests)

    # Gemma was asked about "pick up" alone: a request went out before "the ball" began.
    assert any(request.asked < begins[1] for request in requests), [request.asked for request in requests]
    # One command, pick_place ball, after "the ball" began; nothing for the negation.
    assert [call for _, call in commands] == [(Intent.PICK_PLACE.value, "ball")], commands
    assert begins[1] < commands[0][0] < ends[1] + LATEST_S, (commands[0][0], begins[1], ends[1])


def test_commands_are_delivered_while_a_second_voice_talks_at_the_same_time(monkeypatch, tmp_path):
    sound, begins, ends = track_every(
        [sentence for sentence, _, _ in SENTENCES], EVERY_S, LEAD_S, TAIL_S,
        talk_peak=SPEECH_PEAK * 10 ** (SHOW_TALK_DB / 20),
    )
    events, requests = _listen(monkeypatch, tmp_path, sound)
    _, rows, nobody_spoke = _report(
        f"beside a second voice {-SHOW_TALK_DB:.0f} dB under the commands", SENTENCES, begins, ends, events,
        requests, tmp_path / "llama-server.log")

    _assert_the_call_came_before_the_words(events, requests)
    assert rows[0][0] == "stop robot" and rows[0][2] is not None, "the stop was not delivered"
    delivered = sum(is_command and delay is not None for _, is_command, delay in rows)
    assert delivered >= SHOW_AT_LEAST, (delivered, rows)
    assert len(nobody_spoke) <= SHOW_FALSE_AT_MOST, nobody_spoke
    _assert_no_command_came_late(rows)
    # The second voice never stops. Gemma was asked about its talk too, all through the track:
    # in every gap between two of the speaker's sentences a request went out.
    for end, begin in zip(ends, begins[1:]):
        assert any(end < request.asked < begin for request in requests), (end, begin)


# ---- the same server without the microphone ------------------------------------------------------
# "stop robot" is the only stop and "go home" the only home. The tests that hold these rules
# elsewhere use the keyword match and a stand-in server; when Gemma's answer changed its form,
# the real model took a bare "stop" for a stop and no test saw it. These ask the real model.
STOP_ORDERS = ["stop robot", "Please STOP ROBOT now", "robot stop", "stop robot now"]
NOT_STOP_ORDERS = ["stop", "halt", "freeze", "stop it", "stop moving", "abort", "stop talking"]
HOME_ORDERS = ["go home", "go home now", "please go home"]
NOT_HOME_ORDERS = ["home", "rest", "reset", "home sweet home"]


@pytest.fixture(scope="module")
def gemma(tmp_path_factory):
    """The real Gemma on a llama-server of this module's own; a missing piece fails, nothing is skipped."""
    from vla_pipeline.llm.llama_intent import LlamaIntentParser

    cfg = load_config()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        cfg["gemma4-e4b-it"]["port"] = sock.getsockname()[1]
    cfg.setdefault("system", {})["log_dir"] = str(tmp_path_factory.mktemp("gemma-typed"))
    parser = LlamaIntentParser(cfg)  # FileNotFoundError names the missing file and scripts/ensure_voice.sh
    try:
        parser.warm_up()
        yield parser
    finally:
        parser.close()


AFTER_S = 0.2  # of the room after the sentence in a clip: a request made shortly after the last word


def _clip_as_the_listener_sends_it(sentence: str) -> bytes:
    """The sentence as a request holds it shortly after its last word.

    The listener's newest ``window_s`` seconds: the room in front of the sentence and
    ``AFTER_S`` of the room after it, with the microphone's offset on every sample and taken
    out again in 20 ms frames, then prepared and packed by the listener's own functions with
    the settings of ``config/pipeline.yaml``.

    This test first sent the sentence between digital zeros, cut at its last sample, which
    is not what the listener sends. Measured with that clip of "pick up the ball" on
    2026-12-12, each figure over three server starts: asked as this test asks (after the
    warm-up, on the server slot that holds the warm-up's state, where the session's requests
    run too) it was answered "pick up the cup" in 12 of 12 requests; asked on the server's
    other, fresh slot, "the ball" in 48 of 48. The clip as made here was answered with the
    ball in 12 of 12 and 48 of 48, and the question's clip with nothing in 12 of 12 and 48
    of 48. So the answer to one sound depends on what the slot held before, and a request
    that ends on a sentence's last sample can name an object nobody said. In a quiet room the
    session's window ends with ``pause_ms`` of the room behind the sentence, as this clip does.
    """
    from vla_pipeline.audio.gemma_listen import FRAME_MS, OffsetRemover, at_level, foreground, wav_of

    settings = load_config()["gemma4-e4b-it"]
    voice = spoken(sentence)
    room_after = np.zeros(int(AFTER_S * RATE))
    room_before = np.zeros(int(float(settings["window_s"]) * RATE) - len(voice) - len(room_after))
    microphone = microphone_bytes(np.concatenate([room_before, voice, room_after]))
    remover, step = OffsetRemover(RATE), RATE * FRAME_MS // 1000 * 2
    pcm = b"".join(remover.feed(microphone[start:start + step]) for start in range(0, len(microphone) - step + 1, step))
    quiet_out = foreground(pcm, RATE, float(settings["quiet_gate_db"]))
    return wav_of(at_level(quiet_out, float(settings["sent_peak"]), float(settings["most_gain"])), RATE)


def test_a_clip_of_a_command_is_answered_with_the_call_before_the_words_and_a_question_with_nothing(gemma):
    """One request about sound, without the session: what ``parse_audio`` gives for a whole sentence."""
    calls = []
    answer = gemma.parse_audio(
        _clip_as_the_listener_sends_it("pick up the ball"),
        on_call=lambda call, seconds: calls.append((call, seconds)),
    )
    print(f"\n'pick up the ball': {answer.intent.value}({answer.object_name or ''}) heard {answer.transcript!r}; "
          f"call {gemma.last_call_s:.2f} s, complete {gemma.last_total_s:.2f} s after asking")
    # The call came once, before the answer was complete, and is the answer's own.
    assert len(calls) == 1 and (calls[0][0].intent, calls[0][0].object_name) == (Intent.PICK_PLACE, "ball")
    assert (answer.intent, answer.object_name) == (Intent.PICK_PLACE, "ball")
    assert calls[0][1] == gemma.last_call_s and 0 < gemma.last_call_s <= gemma.last_total_s
    assert answer.transcript, "Gemma wrote down no words for a command"

    calls.clear()
    answer = gemma.parse_audio(
        _clip_as_the_listener_sends_it("what is the weather like today"),
        on_call=lambda call, seconds: calls.append((call, seconds)),
    )
    print(f"'what is the weather like today': {answer.intent.value} heard {answer.transcript!r}; "
          f"complete {gemma.last_total_s:.2f} s after asking")
    # A question is answered "none": no call, no words.
    assert not calls and answer.intent is Intent.UNKNOWN and answer.transcript == ""
    # A typed command is answered by the same server right after.
    assert gemma.parse("stop robot").intent is Intent.STOP


def test_pick_up_alone_names_no_object(gemma):
    """Half a command: the speaker has not said what to pick up, and Gemma must not invent it.

    The instructions tell it to write pick_place without a name then; the session does not
    deliver that. Measured 2026-12-13 before that line: "object" and "none" as the object.
    """
    spoken_answer = gemma.parse_audio(_clip_as_the_listener_sends_it("pick up"))
    typed_answer = gemma.parse("pick up")
    print(f"\n'pick up' spoken: {spoken_answer.intent.value}({spoken_answer.object_name or ''}) heard "
          f"{spoken_answer.transcript!r}; typed: {typed_answer.intent.value}({typed_answer.object_name or ''})")
    for answer in (spoken_answer, typed_answer):
        assert answer.intent in (Intent.PICK_PLACE, Intent.UNKNOWN) and not answer.object_name, answer


def test_the_typed_sentences_give_their_commands(gemma):
    """The parser's own fifteen sentences, typed: the instructions and the grammar serve typed commands too."""
    from vla_pipeline.llm.llama_intent import _SELFTEST_CASES

    answers = [(text, expected, obj, gemma.parse(text)) for text, expected, obj in _SELFTEST_CASES]
    print()
    for text, expected, obj, got in answers:
        print(f"{text!r:40} -> {got.intent.value}({got.object_name or ''}) should be {expected.value}({obj or ''})")
    wrong = [(text, got.intent.value, got.object_name) for text, expected, obj, got in answers
             if got.intent is not expected or (obj is not None and got.object_name != obj)]
    assert not wrong, wrong


def _typed_twice(gemma, monkeypatch, orders):
    """The typed sentences that were answered wrong, each as (sentence, the answer, what it should be).

    Each sentence is asked twice: as the application asks, and with the server told to reuse
    nothing. llama-server keeps what it evaluated for a slot's last request and reuses the
    part the next request begins with. The answer to a borderline sentence then changes with
    what was asked before. Measured on 2026-12-12 with a stop line that said 'The word "stop"
    alone is no command': a typed "stop" was no command when asked after "stop robot now" and
    a stop when asked after "halt", and the test passed or failed by the requests the tests
    before it had sent. Evaluated from its first token ("cache_prompt": false) it was a stop
    every time. So the second pass is the one that shows what the instructions make of a
    sentence.
    """
    as_asked = [(text, expected, gemma.parse(text).intent) for text, expected in orders]

    post = gemma._http.post
    monkeypatch.setattr(
        gemma._http, "post", lambda url, json=None, **more: post(url, json={**json, "cache_prompt": False}, **more))
    nothing_reused = [(text, expected, gemma.parse(text).intent) for text, expected in orders]

    print()
    for (text, expected, got), (_, _, fresh) in zip(as_asked, nothing_reused):
        print(f"{text!r:24} -> {got.value:8} and, with nothing reused, {fresh.value:8} should be {expected.value}")
    return [(text, got.value, expected.value) for text, expected, got in as_asked + nothing_reused if got is not expected]


def test_a_typed_stop_robot_stops_and_a_bare_stop_does_not(gemma, monkeypatch):
    orders = [(text, Intent.STOP) for text in STOP_ORDERS] + [(text, Intent.UNKNOWN) for text in NOT_STOP_ORDERS]
    wrong = _typed_twice(gemma, monkeypatch, orders)
    assert not wrong, wrong


def test_a_typed_go_home_homes_and_a_bare_home_does_not(gemma, monkeypatch):
    """ "home" alone is the command's own name, and Gemma took it for the command.

    Measured 2026-12-13: with a home line that said '"home", "rest", and "reset" alone are
    none' a typed "home" was answered home, asked either way. The line now says that the word
    alone names a place and orders nothing (``INTENT_SYSTEM_PROMPT``).
    """
    orders = [(text, Intent.HOME) for text in HOME_ORDERS] + [(text, Intent.UNKNOWN) for text in NOT_HOME_ORDERS]
    wrong = _typed_twice(gemma, monkeypatch, orders)
    assert not wrong, wrong
