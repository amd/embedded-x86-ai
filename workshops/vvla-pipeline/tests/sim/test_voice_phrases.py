# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""Stop and home phrases, the microphone's offset, an answer read as it is written, and the session.

No microphone and no model download. "stop robot" is the only stop phrase.
"go home" is the only home phrase. Which piece of the microphone's sound
Gemma is asked about, and when, is tested in ``test_gemma_listen.py``. The
real Gemma is asked in ``test_voice_live.py``; the stand-in server here proves
the client's reading of an answer only.
"""

from __future__ import annotations

import base64
import json
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from vla_pipeline.audio.gemma_listen import FRAME_MS, OffsetRemover, dbfs
from vla_pipeline.llm.intents import (
    DELIMITER,
    NO_COMMAND,
    Intent,
    ParsedCommand,
    call_from_partial,
    command_from_json,
    keyword_parse,
    words_from_answer,
)
from vla_pipeline.llm.llama_intent import LlamaIntentParser, answer_pieces
from vla_pipeline.llm.voice import VoiceSession
from vla_pipeline.main import is_stop
from vla_pipeline.utils.config import load_config

# llama.cpp's grammar lexer: a name is letters, digits, and '-'. '_' ends the
# name, and '"' ends a string even inside a character class. Both made
# llama-server reject intent.gbnf with "expecting newline or end".
_GRAMMAR_NAME = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")

pytestmark = pytest.mark.sim


def test_stop_robot_is_the_only_stop_phrase():
    assert is_stop("stop robot")
    assert is_stop("Please STOP ROBOT now")
    for text in ("stop", "halt", "freeze", "stop it", "stop talking", "abort"):
        assert not is_stop(text), text


def test_stop_json_is_a_stop_without_a_second_parse():
    raw = '{"command": "stop", "object": ""}'
    assert is_stop(raw)
    cmd = command_from_json(raw)
    assert cmd is not None and cmd.intent.value == "stop"
    assert command_from_json("pick up the ball") is None


def test_heard_phrase_is_kept_with_the_command():
    raw = '{"command": "pick_place", "object": "football", "heard": "pick up the football"}'
    cmd = command_from_json(raw)
    assert cmd is not None
    assert cmd.intent.value == "pick_place"
    assert cmd.object_name == "football"
    assert cmd.transcript == "pick up the football"


def test_go_home_is_the_only_home_phrase():
    assert keyword_parse("go home").intent.value == "home"
    for text in ("home", "rest", "reset", "reset position"):
        assert keyword_parse(text).intent.value != "home", text


def test_keyword_pick_still_names_the_object():
    cmd = keyword_parse("pick up the ball")
    assert cmd.intent.value == "pick_place"
    assert cmd.object_name == "ball"


# ---- the microphone's sound as Gemma gets it -----------------------------------------------------


@pytest.mark.parametrize("rate", [16000, 48000])
def test_the_microphones_constant_offset_is_taken_out_and_the_speech_is_left(rate):
    step = rate * FRAME_MS // 1000
    time_s = np.arange(rate) / rate
    tone = 2000 * np.sin(2 * np.pi * 300 * time_s)  # in the range of speech
    samples = np.round(tone + 1028).astype("<i2")  # a built-in microphone: samples around +1028
    frames = [samples[i:i + step].tobytes() for i in range(0, rate, step)]
    assert -31 < dbfs(frames[10]) < -22  # with the offset in, the level is the offset's and the tone's together

    remover = OffsetRemover(rate)
    cleaned = np.concatenate([np.frombuffer(remover.feed(frame), "<i2") for frame in frames]).astype(float)
    assert abs(cleaned[rate // 2:].mean()) < 2  # the offset is gone
    assert abs(np.abs(cleaned[rate // 2:]).max() - 2000) < 30  # the tone is as loud as it was
    assert np.abs(cleaned[:step]).max() < 2100  # no thump at the start: it begins settled on the first sample

    # Silence with the offset reads as silence, not as -30 dBFS.
    quiet = OffsetRemover(rate)
    offset_only = np.full(step, 1028, "<i2").tobytes()
    assert dbfs(offset_only) > -31 and dbfs(quiet.feed(offset_only)) < -90
    # After a break in the frames it settles anew on the next first sample.
    quiet.reset()
    assert dbfs(quiet.feed(np.full(step, -500, "<i2").tobytes())) < -90


def test_the_listening_settings_fit_together():
    g = load_config()["gemma4-e4b-it"]
    for key in ("quiet_gate_db", "min_dbfs", "vad_threshold", "sent_peak", "most_gain"):
        assert key in g, key
    # These are the only durations among the settings.
    durations = {key for key in g if key.endswith(("_ms", "_s"))}
    assert durations == {"window_s", "pause_ms", "new_voice_ms", "max_age_s"}, durations
    # Whole 20 ms frames. A click is shorter than a pause, and a window holds several pauses.
    for key in ("pause_ms", "new_voice_ms"):
        assert g[key] > 0 and g[key] % FRAME_MS == 0, key
    assert g["new_voice_ms"] <= g["pause_ms"] < g["window_s"] * 1000
    assert g["quiet_gate_db"] >= 0 and 0 < g["sent_peak"] <= 1 and g["most_gain"] >= 1 and g["max_age_s"] > 0
    # One place of the server answers the requests about sound, another typed commands.
    assert g["parallel"] >= 2


def test_reset_button_is_the_orange_control_at_the_bottom():
    from vla_pipeline.console import RESET_BUTTON, TILE_H, TILE_W, VIEW_H, hits_reset_button, pointer_hits_reset

    x, y, w, h = RESET_BUTTON
    assert hits_reset_button(x, y)
    assert hits_reset_button(x + w - 1, y + h - 1)
    assert not hits_reset_button(x - 1, y)
    assert not hits_reset_button(x, y + h)
    image = (TILE_W * 3, TILE_H + VIEW_H)
    # Pointer already in image pixels.
    assert pointer_hits_reset(x + 4, y + 4, image, (0, 0, *image))
    # Pointer in a half-size window whose origin is not the image origin.
    assert pointer_hits_reset((x + 4) // 2, (y + 4) // 2, image, (80, 120, image[0] // 2, image[1] // 2))
    assert not pointer_hits_reset(10, 10, image, (80, 120, image[0] // 2, image[1] // 2))


# ---- the grammar ---------------------------------------------------------------------------------


def _llama_grammar_fault(grammar: str) -> str | None:
    """The fault llama.cpp reports, or None when this file would parse.

    Names stop at '_' (``heard_char`` is read as the rule ``heard``). A
    double quote inside ``[^"]`` ends the string instead of the class.
    """
    i, n = 0, len(grammar)
    while i < n:
        ch = grammar[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "#":
            while i < n and grammar[i] not in "\r\n":
                i += 1
            continue
        if ch == '"':
            i += 1
            while i < n and grammar[i] != '"':
                i += 2 if grammar[i] == "\\" and i + 1 < n else 1
            i += 1
            continue
        if ch == "[":
            i += 1
            if i < n and grammar[i] == "^":
                i += 1
            while i < n and grammar[i] != "]":
                if grammar[i] == '"':
                    return "quote inside a character class"
                i += 1
            i += 1
            continue
        if ch in _GRAMMAR_NAME:
            while i < n and grammar[i] in _GRAMMAR_NAME:
                i += 1
            if i < n and grammar[i] == "_":
                return "name stops before '_'"
            continue
        i += 1
    return None


def test_intent_grammar_is_one_llama_cpp_accepts():
    grammar = Path("config/intent.gbnf").read_text(encoding="utf-8")
    assert _llama_grammar_fault(grammar) is None
    # The answer is the word for no command, or the call, the delimiter and the words: the command first.
    rules = [line for line in grammar.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    assert rules[0].split() == f'root ::= "{NO_COMMAND}" | call'.split()
    assert rules[1].split() == f'call ::= cmd " {DELIMITER} " said'.split()
    # The grammar names every command, and no other. "unknown" is not among them: its answer is "none".
    cmd_rule = grammar[grammar.index("cmd     ::="):grammar.index("# Object")]
    assert sorted(part.strip('"') for part in cmd_rule.split() if part.startswith('"')) == sorted(
        intent.value for intent in Intent if intent is not Intent.UNKNOWN)
    # Only pick_place is followed by an object.
    assert '"pick_place" obj' in cmd_rule and cmd_rule.count(" obj") == 1
    # The two forms that made llama-server answer 400 for every spoken command.
    assert _llama_grammar_fault("heard_char ::= [a-z]\n") == "name stops before '_'"
    assert _llama_grammar_fault('hchar ::= [^"a]\n') == "quote inside a character class"


# ---- the answer read as it is written: the call the moment its delimiter is in -------------------

ANSWER = "pick_place water bottle | Pick up the water bottle"
CALL_ENDS = ANSWER.index(DELIMITER) + 1  # the delimiter completes the call; the words follow


def test_the_call_is_read_from_the_text_so_far_once_its_delimiter_is_in():
    for length in range(CALL_ENDS):
        assert call_from_partial(ANSWER[:length]) is None, ANSWER[:length]
    for length in range(CALL_ENDS, len(ANSWER) + 1):
        call = call_from_partial(ANSWER[:length])
        assert call.intent is Intent.PICK_PLACE and call.params == {"object": "water bottle"}
        assert call.transcript == ""  # the words are not in the call: they are written after it
    assert words_from_answer(ANSWER) == "Pick up the water bottle"
    assert words_from_answer(ANSWER[:CALL_ENDS]) == "" and words_from_answer("") == ""
    # A command without an object has no object in its parameters; a command the model may
    # not name is unknown; the answer "none" is no call, and neither is an empty answer.
    stop = call_from_partial("stop | stop robot")
    assert stop.intent is Intent.STOP and stop.params == {}
    assert call_from_partial("stop ") is None  # the delimiter is not in yet
    assert call_from_partial("fly | fly away").intent is Intent.UNKNOWN
    assert call_from_partial(NO_COMMAND) is None and words_from_answer(NO_COMMAND) == ""
    assert call_from_partial("") is None and call_from_partial("not a call") is None
    # More than two words are no object: the grammar writes two at most.
    assert call_from_partial("pick_place big red ball | get it") is None


def _events(*pieces: str) -> list[bytes]:
    lines = [b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() for piece in pieces]
    return [*lines, b"", b"data: [DONE]", b"data: " + json.dumps({"choices": [{"delta": {"content": "late"}}]}).encode()]


def test_the_servers_events_give_the_answers_pieces_up_to_done():
    assert list(answer_pieces(_events("stop", " |", " stop robot"))) == ["stop", " |", " stop robot"]
    assert list(answer_pieces(_events())) == []  # an answer of nothing
    with pytest.raises(RuntimeError, match="llama-server reported: no model"):
        list(answer_pieces([b'data: {"error": "no model"}']))


class StreamingStandIn:
    """A stand-in for llama-server's answer to a request: it writes ``answer`` up to the end
    of the call, then waits for ``go`` before it writes the rest. Plumbing only; the real
    server is asked in ``test_voice_live.py``."""

    def __init__(self, answer: str = ANSWER) -> None:
        self.answer = answer
        self.go = threading.Event()
        self.done = threading.Event()  # set when the server has finished with a request
        self.released: list[bool] = []
        self.requests: list[dict] = []
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                stand_in.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    call_ends = stand_in.answer.find(DELIMITER) + 1
                    self._send(stand_in.answer[:call_ends])
                    # Held until the client's on_call says it has the call (or the test's bound).
                    stand_in.released.append(stand_in.go.wait(10))
                    self._send(stand_in.answer[call_ends:])
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client closed: it wanted the call only
                finally:
                    stand_in.done.set()

            def _send(self, text):
                for character in text:
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": character}}]}).encode() + b"\n\n")
                self.wfile.flush()

            def log_message(self, *_):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def close(self) -> None:
        self.go.set()
        self.server.shutdown()
        self.thread.join()


def _parser(port: int) -> LlamaIntentParser:
    cfg = load_config()
    cfg["gemma4-e4b-it"].update(host="127.0.0.1", port=port, autostart=False)
    return LlamaIntentParser(cfg)


def test_a_typed_request_hands_over_the_call_while_the_rest_is_still_unwritten_and_ends_there():
    stand_in = StreamingStandIn()
    parser = _parser(stand_in.port)
    try:
        calls = []

        def on_call(call, seconds):
            calls.append((call, seconds))
            stand_in.go.set()  # only now may the server write the rest

        typed = parser.parse("pick up the water bottle", on_call=on_call)
        # The server was released by on_call, not by its bound: the call came before the rest.
        # (The library's default read buffer of 512 bytes would hold the call back here.)
        assert stand_in.done.wait(10) and stand_in.released == [True]
        assert len(calls) == 1 and (calls[0][0].intent, calls[0][0].params) == (typed.intent, typed.params)
        assert typed.intent is Intent.PICK_PLACE and typed.params == {"object": "water bottle"}
        # A typed sentence is its own words: the sentence as typed stands in the result.
        assert typed.transcript == "pick up the water bottle"
        assert calls[0][1] == parser.last_call_s and 0 < parser.last_call_s <= parser.last_total_s
        assert stand_in.requests[0]["stream"] is True and stand_in.requests[0]["grammar"] == parser.grammar
        assert stand_in.requests[0]["messages"][1] == {"role": "user", "content": "pick up the water bottle"}
    finally:
        parser.close()
        stand_in.close()


def test_a_request_about_sound_hands_over_the_call_before_the_words_and_is_read_to_its_end():
    stand_in = StreamingStandIn()
    parser = _parser(stand_in.port)
    try:
        calls = []

        def on_call(call, seconds):
            calls.append((call, seconds))
            stand_in.go.set()  # only now may the server write the words

        clip = b"RIFF a clip of the microphone's sound"
        answer = parser.parse_audio(clip, on_call=on_call)
        # The call came while the words were still unwritten; the words are in the result.
        assert stand_in.done.wait(10) and stand_in.released == [True]
        assert len(calls) == 1 and calls[0][0].transcript == ""
        assert (answer.intent, answer.params) == (Intent.PICK_PLACE, {"object": "water bottle"})
        assert answer.transcript == "Pick up the water bottle"
        assert 0 < parser.last_call_s <= parser.last_total_s
        # The request holds one line of text and the clip from the user, and brings the grammar.
        request = stand_in.requests[0]
        line, part = request["messages"][1]["content"]
        assert line == {"type": "text", "text": "Classify the spoken robot instruction in this audio."}
        assert part["type"] == "input_audio" and part["input_audio"]["format"] == "wav"
        assert base64.b64decode(part["input_audio"]["data"]) == clip
        assert request["stream"] is True and request["grammar"] == parser.grammar
    finally:
        parser.close()
        stand_in.close()


@pytest.mark.parametrize("answer", [NO_COMMAND, ""])
def test_the_answer_none_is_no_command_and_so_is_an_empty_answer(answer, caplog):
    stand_in = StreamingStandIn(answer=answer)
    stand_in.go.set()  # there is no call to wait for
    parser = _parser(stand_in.port)
    try:
        calls = []
        spoken = parser.parse_audio(b"RIFF", on_call=lambda call, seconds: calls.append(call))
        typed = parser.parse("what is the weather like today", on_call=lambda call, seconds: calls.append(call))
        assert calls == [] and parser.last_call_s is None
        assert (spoken.intent, spoken.transcript) == (Intent.UNKNOWN, "")
        assert (typed.intent, typed.transcript) == (Intent.UNKNOWN, "what is the weather like today")
        # Neither is an answer that could not be read.
        assert "Unparseable" not in caplog.text
    finally:
        parser.close()
        stand_in.close()


WAIT = object()  # the stand-in microphone goes on when the session has answered what was said so far
FRAME = bytes(640)  # 20 ms at 16 kHz
QUIET = (FRAME, False)
VOICE = (FRAME, True)


# 0.1 s of voice, then the wait for the session: that much new voice gives the session
# exactly one window to ask about, and the microphone stands still meanwhile.
NEW_VOICE = [VOICE] * 5 + [WAIT]


def _run_session(monkeypatch, pieces, script, on_level=None):
    """The speech session with a stand-in parser and a stand-in microphone.

    ``pieces`` is what the microphone hands out: (frame, is it voice) items and ``WAIT``. It
    hands them out as fast as they are read; its clock is the number of frames, 20 ms each,
    and the session's clock is set to it. At a ``WAIT`` it goes on when the session has
    answered what was said so far (``on_busy(False)``), so the order of what happens is the
    same in every run. ``script`` holds Gemma's answer to each request in turn: None for the
    answer "none", (call, the words it heard, the seconds the answer comes late), or the
    failure of the request.

    Returns (what happened in order, the busy flags, the session).
    """
    script = iter(script)
    order = []
    answered = threading.Semaphore(0)  # one each time the session has nothing left to ask about

    class Clock:
        frames = 0  # read from the microphone so far
        late = 0.0  # seconds a late answer has added

        @staticmethod
        def monotonic() -> float:
            return Clock.frames * 0.02 + Clock.late

    class Parser:
        """A stand-in for the parser's request about a clip."""

        def parse_audio(self, wav, on_call=None):
            assert wav[:4] == b"RIFF"
            order.append(("asked", (len(wav) - 44) // 640))  # the frames of sound in the clip
            result = next(script)
            if isinstance(result, Exception):
                raise result
            if result is None:
                order.append("complete")
                return ParsedCommand(Intent.UNKNOWN)
            call, words, late = result
            Clock.late += late
            on_call(call, 0.2)
            order.append("complete")
            return ParsedCommand(call.intent, call.params, words)

        def close(self):
            pass

    rate, frame = 16000, FRAME
    frames = iter(pieces)
    finished = threading.Event()

    class Microphone:
        def __init__(self, **settings):
            assert settings["latency"] == "low" and settings["samplerate"] == rate

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, samples):
            item = next(frames, None)
            if item is WAIT:
                if not answered.acquire(timeout=10):
                    raise RuntimeError("the session did not answer what was said")
                item = next(frames, None)
            if item is None:
                finished.set()
                return frame, False
            Clock.frames += 1
            Detector.speech = item[1]
            return item[0], False

    class Detector:
        speech = False
        threshold = 0.5

        def __init__(self, *_):
            pass

        def feed(self, pcm, sample_rate):
            return 1.0 if Detector.speech else 0.0

        def reset(self):
            pass

    import sounddevice

    from vla_pipeline.llm import voice

    monkeypatch.setattr(sounddevice, "RawInputStream", Microphone)
    monkeypatch.setattr(voice, "_Silero", Detector)
    monkeypatch.setattr(voice, "time", types.SimpleNamespace(monotonic=Clock.monotonic))
    cfg = load_config()
    g = cfg["gemma4-e4b-it"]
    g["min_dbfs"] = -200  # the stand-in frames are digital silence; the detector decides
    # What the talk and the late answer of the tests below are made for.
    assert (g["window_s"], g["max_age_s"], g["pause_ms"], g["new_voice_ms"]) == (3, 10, 200, 100)
    session = VoiceSession("gemma4-e4b-it", None, Parser())
    session._cfg, session._gemma_cfg = cfg, g

    busy = []
    session.start(
        lambda text: order.append(("command", json.loads(text))),
        on_level=on_level,
        on_busy=lambda now: (busy.append(now), None if now else answered.release()),
        stop_check=finished.is_set,
        on_heard=lambda words: order.append(("heard", words)),
    )
    # Set by the microphone when the session has answered the last piece of talk.
    assert finished.wait(30), order
    session.stop()
    return order, busy, session


def test_the_session_asks_about_the_newest_sound_and_delivers_a_command_once_from_the_first_answer(monkeypatch):
    ball = ParsedCommand(Intent.PICK_PLACE, {"object": "ball"})
    stop, wave = ParsedCommand(Intent.STOP), ParsedCommand(Intent.WAVE)
    pieces = (
        [QUIET] * 5 + NEW_VOICE         # request 1: frames 0 to 9
        + NEW_VOICE * 5                 # requests 2 to 6: each holds 5 frames more, up to frames 0 to 34
        + [QUIET] * 150 + NEW_VOICE     # request 7: the newest 150 frames, 3 s after the others
        + NEW_VOICE                     # request 8
    )
    script = [
        # Request 1. Voice has arrived: Gemma is asked at once, and the command is delivered
        # from this first answer.
        (ball, "pick up the ball", 0.0),
        # Request 2. Its window overlaps the one that delivered the command and gives the same
        # command: a repeat, not delivered.
        (ball, "pick up the ball", 0.0),
        # Requests 3 and 4. A stop is delivered every time.
        (stop, "stop robot", 0.0), (stop, "stop robot", 0.0),
        # Request 5 fails: no command, and listening goes on.
        RuntimeError("llama-server reported: out of memory"),
        # Request 6. The answer comes 11 s after its sound: too old to be delivered.
        (wave, "wave at me", 11.0),
        # Request 7. Its window begins after the end of the one that delivered the ball: the
        # same command, said again, is delivered again.
        (ball, "pick up the ball", 0.0),
        # Request 8. Gemma answers "none".
        None,
    ]
    order, busy, session = _run_session(monkeypatch, pieces, script)

    picked = {"command": "pick_place", "object": "ball", "heard": ""}
    stopped = {"command": "stop", "object": "", "heard": ""}
    # ("asked", n): a request about a clip of n frames, the newest sound as it is: the silence
    # in front of the voice is in it, and at most 150 frames (3 s). Nothing is asked without
    # new voice.
    assert order == [
        # The command comes with the call, the words when the answer is complete.
        ("asked", 10), ("command", picked), "complete", ("heard", "pick up the ball"),
        ("asked", 15), "complete",
        ("asked", 20), ("command", stopped), "complete", ("heard", "stop robot"),
        ("asked", 25), ("command", stopped), "complete", ("heard", "stop robot"),
        ("asked", 30),
        ("asked", 35), "complete",
        ("asked", 150), ("command", picked), "complete", ("heard", "pick up the ball"),
        ("asked", 150), "complete",
    ]
    # Busy while Gemma is asked, once for each request.
    assert busy == [True, False] * 8 and session.transcribing is False


def test_a_spoken_pick_without_an_object_is_not_delivered_and_the_pick_with_its_object_is(monkeypatch):
    """ "pick up", and the object is said a moment later: Gemma writes a pick without a name first."""
    nameless = ParsedCommand(Intent.PICK_PLACE)
    ball = ParsedCommand(Intent.PICK_PLACE, {"object": "ball"})
    order, busy, session = _run_session(
        monkeypatch, [QUIET] * 5 + NEW_VOICE * 2, [(nameless, "pick up", 0.0), (ball, "pick up the ball", 0.0)],
    )
    assert order == [
        # No command, and no words handed on.
        ("asked", 10), "complete",
        # The next window overlaps that one. Its pick is delivered: the one before gave none.
        ("asked", 15), ("command", {"command": "pick_place", "object": "ball", "heard": ""}), "complete",
        ("heard", "pick up the ball"),
    ]
    assert busy == [True, False] * 2 and session.transcribing is False


def test_after_three_failed_requests_in_a_row_gemma_is_not_asked_any_more(monkeypatch):
    failure = RuntimeError("llama-server is gone")
    unanswered = [VOICE] * 5 + [QUIET] * 10  # nobody answers this voice: the microphone does not wait
    order, busy, session = _run_session(
        monkeypatch, [QUIET] * 5 + NEW_VOICE * 3 + unanswered, [failure, failure, failure],
    )
    assert order == [("asked", 10), ("asked", 15), ("asked", 20)]
    assert busy == [True, False] * 3 and session.transcribing is False


def test_the_microphone_level_handed_to_the_console_is_linear(monkeypatch):
    """The consoles take a linear level (1 is full scale) and turn it into decibels themselves."""
    # 20 ms of a 1 kHz tone at a tenth of full scale: its level is 0.1 / sqrt(2).
    tone = np.round(3277 * np.sin(2 * np.pi * 1000 * np.arange(320) / 16000)).astype("<i2").tobytes()
    levels = []
    _run_session(monkeypatch, [QUIET, (tone, False)], [], on_level=lambda level, voice: levels.append((level, voice)))
    assert levels[0] == (pytest.approx(1e-6), False)  # digital silence: the floor
    assert levels[1] == (pytest.approx(0.1 / 2 ** 0.5, rel=0.03), False)


def test_the_notebook_says_so_when_the_parser_finds_no_command(capsys):
    """The notebook's parser is the pipeline's, with the pipeline's Intent class: its "unknown"
    is no command there too. The cell that takes one sentence, without a microphone."""
    from common.twin_voice import VoiceCommands

    voice = VoiceCommands.__new__(VoiceCommands)  # no console, twin or server: only what listen() prints
    voice.mic = types.SimpleNamespace(error="no input device", kind="gemma4-e4b-it")
    voice.llm, voice._parse_intent = None, keyword_parse
    voice.listen(example="what is the weather like today")
    printed = capsys.readouterr().out
    assert "The keyword match found no command in it" in printed and "picked" not in printed
    voice.listen(example="pick up the ball")
    assert "The keyword match picked: pick_place (object: ball)" in capsys.readouterr().out
