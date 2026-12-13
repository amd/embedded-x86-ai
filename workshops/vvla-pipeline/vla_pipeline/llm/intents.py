# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""Command intents shared by the LLM parser, orchestrator, and behaviors.

This revision makes the command set **extensible**: a command is an
``Intent`` plus a parameter dict (``ParsedCommand``), and behaviors register
themselves on a :class:`CommandRegistry` instead of being hardcoded in the
orchestrator's dispatch. Adding a new voice command =

1. add the enum member + one line in :data:`INTENT_SYSTEM_PROMPT`,
2. add its name to ``config/intent.gbnf``'s ``cmd`` rule,
3. decorate a handler with ``@registry.register(Intent.MY_COMMAND)``.

``STOP`` is special: the orchestrator matches it with plain keywords on the
raw transcript (no LLM round trip) so the safety stop is as fast as possible,
and it interrupts any running behavior via the shared stop event.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class Intent(str, Enum):
    """Recognized voice-command intents, plus STOP and UNKNOWN sentinels."""

    GESTURE_MIMIC = "gesture_mimic"
    FETCH_BLOCK = "fetch_block"
    PICK_PLACE = "pick_place"
    DANCE = "dance"
    GRIP = "grip"
    RELEASE = "release"
    WAVE = "wave"
    HOME = "home"
    STOP = "stop"
    UNKNOWN = "unknown"

    @classmethod
    def from_string(cls, value: str) -> "Intent":
        """Parse value into an Intent, or UNKNOWN if it doesn't match a member."""
        try:
            return cls(value.strip().lower())
        except ValueError:
            return cls.UNKNOWN


@dataclass
class ParsedCommand:
    """An intent plus its parameters (e.g. the object name for pick_place)."""

    intent: Intent
    params: dict[str, str] = field(default_factory=dict)
    transcript: str = ""

    @property
    def object_name(self) -> str | None:
        """Object name parameter, if any (used by pick_place)."""
        return self.params.get("object")


# The only spoken stop. A bare "stop" is crowd noise on a tradeshow floor.
# Matched as a phrase: a check for the word "stop" would also fire on
# "stop talking".
STOP_KEYWORDS = ("stop robot",)


# Gemma's answer is the word "none", or one line (config/intent.gbnf fixes it):
#   <command>[ <object>] | <the words the person said>
# The command and its object come first and end with the delimiter: the call is complete
# there and is acted on while the words are still being written. "none" is no command:
# nothing is delivered for it.
DELIMITER = "|"
NO_COMMAND = "none"

# The command, for pick_place its object of one or two words, and the delimiter.
_CALL_SO_FAR = re.compile(r"\s*([a-z_]+)((?: [a-z]+){0,2}) " + re.escape(DELIMITER))


def call_from_partial(text: str) -> ParsedCommand | None:
    """The call (command, object), once the answer's text so far holds its delimiter; None before.

    The words follow the delimiter and are not in the call (``words_from_answer``).
    """
    found = _CALL_SO_FAR.match(text or "")
    if found is None:
        return None
    command, obj = found.groups()
    params = {"object": obj.strip()} if obj.strip() else {}
    return ParsedCommand(Intent.from_string(command), params=params)


def words_from_answer(text: str) -> str:
    """The words Gemma wrote after the delimiter; empty for an answer without one."""
    return (text or "").partition(DELIMITER)[2].strip()


def command_from_json(text: str) -> ParsedCommand | None:
    """A command the speech front end already resolved, handed on as a JSON object, or None."""
    raw = (text or "").strip()
    if not raw.startswith("{"):
        return None
    try:
        data = json.loads(raw)
        command = data["command"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    params: dict[str, str] = {}
    obj = str(data.get("object", "") or "").strip()
    if obj:
        params["object"] = obj
    heard = str(data.get("heard", "") or "").strip()
    return ParsedCommand(Intent.from_string(str(command)), params=params, transcript=heard)


_KEYWORD_ROUTES = [
    (r"\bstop robot\b", "stop", None),
    (r"\b(release|open|drop)\b|\blet go\b", "release", None),
    (r"\b(copy|mirror|follow|mimic)\b", "gesture_mimic", None),
    (r"\b(block|cube)\b", "fetch_block", None),
    (r"\b(pick|grab|bring|fetch|get)\b", "pick_place", "OBJECT"),
    (r"\b(dance|groove|party|moves)\b", "dance", None),
    (r"\b(hold|take)\b", "grip", None),
    (r"\b(wave|hi|hello|greet)\b", "wave", None),
    (r"\bgo home\b", "home", None),
]
_OBJECT_WORDS = (
    "ball", "bottle", "cup", "mug", "phone", "apple", "banana", "book",
    "toothbrush", "remote", "orange", "teddy",
)


def keyword_parse(text: str) -> ParsedCommand:
    """Keyword stand-in used when the language model is not available."""
    low = (text or "").lower()
    for pattern, command, obj_mode in _KEYWORD_ROUTES:
        if re.search(pattern, low):
            params = {}
            if obj_mode == "OBJECT":
                obj = next((word for word in _OBJECT_WORDS if word in low), "")
                if obj:
                    params["object"] = obj
            return ParsedCommand(Intent.from_string(command), params=params, transcript=text)
    return ParsedCommand(Intent.UNKNOWN, transcript=text)


class CommandRegistry:
    """Maps intents to behavior entry points; the orchestrator just dispatches.

    Handlers receive ``(ctx, cmd: ParsedCommand)`` where ``ctx`` is the
    orchestrator's :class:`~vla_pipeline.main.PipelineContext` (arm, cameras,
    models, shared state, stop_check).
    """

    def __init__(self) -> None:
        self._handlers: dict[Intent, Callable] = {}

    def register(self, intent: Intent):
        """Return a decorator that registers fn as the handler for intent."""

        def deco(fn: Callable) -> Callable:
            """Register fn as the handler for intent, raising if one is already registered."""
            if intent in self._handlers:
                raise ValueError(f"handler for {intent} already registered")
            self._handlers[intent] = fn
            return fn

        return deco

    def get(self, intent: Intent) -> Callable | None:
        """Return the handler registered for intent, or None."""
        return self._handlers.get(intent)

    def intents(self) -> list[Intent]:
        """Return the list of intents that have a registered handler."""
        return list(self._handlers)


# System prompt for the intent LLM. Kept here so the parser and any eval scripts share one
# source of truth. The grammar (config/intent.gbnf) guarantees the output shape; this prompt
# steers the choice. The same prompt serves the sound of the microphone (a clip of its last
# seconds, asked about again and again while people talk) and a typed sentence.
#
# The first two paragraphs are those of the working reference (listening_and_seeing,
# commands.py), with this workshop's line where the reference says "the command's words".
# For what is no command Gemma writes the word "none", as in the reference. Measured on the
# real model on 2026-12-13, on the 343 clips the listener sent to Gemma while the twelve
# sentences of tests/sim/test_voice_live.py were played beside a second voice; every text was
# asked about the same clips, and 8 of the 10 spoken commands were delivered with each:
#   Gemma told to write nothing at all for no command     18 commands that nobody had spoken
#   the same text, with "none" for no command              9
#   this text                                              3
#   the reference's own instructions and answer words      5
# With the object held to a fixed list of names the first two counts did not change, and
# without the words after the command the count was 4 where it was 3 with them: neither is
# where the false commands come from.
#
# The lines for fetch_block and dance are worded as in the reference ("fetch the cube",
# "show its dance moves"). Measured the same day on the same clips: with the dance line 9 of
# the 10 commands were delivered beside the second voice, without it 8 ("show me your best
# dance moves" was answered gesture_mimic), with 3 commands that nobody had spoken either
# way; the fetch line changed no count.
#
# The two example lines stay: without them 7 of the 10 commands were delivered, not 8 (the
# same measurement). The first example is a sentence that no test speaks or types: with "grab
# the water bottle and hand it to me" there, a typed "grab the bottle and hand it to me" was
# answered with the object "water bottle" (2026-12-12).
#
# The pick_place line tells Gemma to write the command without a name when no object is
# named. Measured on the real model on 2026-12-13 with seven clips of "pick up" alone in a
# recorded voice, each evaluated from its first token. With the line ending at "after the
# command." Gemma wrote a pick with an object nobody said ("object", "none") for 4 clips and
# "none" for 3. Told to answer "none" there, it still wrote such a pick for 6. With this
# line it wrote pick_place without a name for all 7, and the clips of the 19 other sentences
# of tests/sim/test_voice_live.py, three of each, were answered as before (57 of 57). The
# speech session does not deliver a spoken pick without an object (vla_pipeline/llm/voice.py);
# a typed one reaches the behavior, which asks what to pick up.
#
# The "stop" line says the two words together, and "none" for the word alone.
# tests/sim/test_voice_live.py asks the real model the stop sentences, typed, each also
# evaluated from its first token: with the server's reuse of earlier requests on, the answer
# to a typed "stop" changed with what had been asked before (2026-12-12).
#
# The "home" line says that the word alone names a place and orders nothing. Measured on the
# real model on 2026-12-13, typed, each sentence evaluated from its first token: with a line
# that ended '"home", "rest", and "reset" alone are none', and with the stop line's wording
# ('For the word "home" alone answer none'), a typed "home" was answered home. With this
# line it is none, also with the server's reuse on in two orders, and so are "home sweet
# home" and "i am going home", which were home before. "stop moving" stands in the stop line
# because it was answered stop with this home line and without it there. With both lines the
# 14 typed sentences of the two lines, 26 typed sentences that stand in neither, the
# parser's fifteen, and three clips of each of the 20 spoken sentences of
# tests/sim/test_voice_live.py in two orders were all answered right.
INTENT_SYSTEM_PROMPT = """\
You are the command router for a robot arm on a crowded floor. Other people
are talking. Ignore background conversation, a second speaker, questions,
quotes, negations, and anything not addressed to the robot: those are
"none". Map a clear instruction to exactly one command and answer ONLY
with one line: the command's name, for pick_place the object the user
names (one or two plain words), then " | ", then the words the user said
to the robot.
First decide whether the speaker orders the robot to do something now.
A sentence that says NOT to do something ("do not wave", "don't grab
that", "never mind") is "none". A question ("is the ball in the box",
"can it dance") is "none". A remark about things ("the cube is red",
"that looks nice") is "none".
The line looks like this:
pick_place red cup | bring me the red cup
wave | say hi to everybody

Commands:
- gesture_mimic: the user wants the arm to copy / mirror / follow their own
  arm and hand movements ("copy me", "mirror my hand", "follow my arm").
- fetch_block: the user wants the block/cube from its usual spot brought to
  them ("get me the block", "bring the cube here", "fetch the cube").
- pick_place: the user names an object to pick up / grab / hand over
  ("pick up the ball", "grab the bottle and give it to me"). Write the
  object's name after the command, in the user's own word. When the user
  names no object ("pick up"), write pick_place without a name.
- dance: the user wants the robot to dance / groove / party / show its
  dance moves.
- grip: the user is handing the robot something to hold ("hold this",
  "take this pencil", "grab what I give you").
- release: the user wants the jaws opened, here, so they can take the
  object or drop it ("release", "open", "drop it", "let go",
  "open your hand").
- wave: the user wants a wave / greeting ("wave at me", "say hi").
- home: the speaker says the two words "go home" together ("go home",
  "go home now"). The word "home" alone names a place and orders
  nothing: answer none for it, and for "rest" and "reset".
- stop: the speaker says the two words "stop robot" together ("stop
  robot", "robot stop", "stop robot now"). For the word "stop" alone
  answer none, and answer none for "halt", "freeze", "stop it",
  "stop moving", "abort", and "stop talking".
- none: anything else.
"""
