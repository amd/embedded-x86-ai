"""Continuous listening without an end-of-speech event.

Gemma answers one request at a time. Whoever asks it calls
``RollingAudio.next_window()`` each time the previous request is finished and
gets the newest sound at once, as long as speech has arrived that no earlier
window held. Nothing waits for the speaker to stop, so it works where someone
is always talking. A window is cut at the speaker's last pause, and one that
holds no new speech before that cut is not handed out: the voice detector's
word on every frame says so. Overlapping windows hold the same sentence several
times, and a window can end in the middle of a sentence; ``CommandFilter``
decides what of Gemma's answers is delivered as a command.

Taken over on 2026-11-27 from ``~/GitHub/voice_intent`` (``continuous.py`` at
its commit ``4161915``), on the user's word; the logic and its measurements
are that project's (its README, RESEARCH_LEDGER.md section 3). That project is
now ``~/GitHub/listening_and_seeing``; on 2026-12-14 its changes up to commit
``3853d9d`` were taken over: nothing waits in a quiet room any more, and a
window says how much of it the window before it held (``held_before_s``).
Left out: the signal "someone is talking" for a proxy in front of the server,
which this workshop does not have, the second-answer confirmation, which that
project's client switches off, and ``window_since``, which nothing there calls
but its own tests.
"""

from __future__ import annotations

import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

FRAME_MS = 20
Call = tuple[str, str, str]  # (command, object, place)


@dataclass(frozen=True)
class AudioWindow:
    id: str
    pcm: bytes
    sample_rate: int
    start: float  # monotonic time of its first sample
    end: float  # monotonic time at which its last frame was captured
    cut: bool = False  # it was cut at the speaker's last pause and the speaker went on after it
    held_before_s: float = 0.0  # its first seconds that the window handed out before this one held too


class RollingAudio:
    """The newest sound of the microphone, and whether it holds speech not yet handed out.

    ``feed`` is called by the capture loop for every 20 ms frame. ``next_window``
    is called by the one thread that asks Gemma: it blocks until at least
    ``min_voice_ms`` of speech has arrived that no handed-out window held (a
    click wakes nothing), and returns the newest ``window_s`` seconds, cut at
    the speaker's last pause when ``end_at_pause`` is given (``AudioWindow.cut``
    then says whether the speaker went on after it). A window whose part before
    the cut holds no speech that an earlier window did not hold is not handed
    out: the wait goes on. ``from_start`` puts the sound from an earlier moment
    in front of a window, as far as ``history_s`` holds it. ``close`` ends the
    wait.
    """

    def __init__(
        self,
        sample_rate: int,
        window_s: float,
        min_voice_ms: int = 100,
        history_s: float | None = None,
        end_at_pause: Callable[[bytes, list[bool]], bytes] | None = None,
        pause_ms: int = 200,
    ) -> None:
        """``end_at_pause(pcm, speech) -> pcm``: returns the beginning of a window up to the
        speaker's last pause, so that it does not end inside a sentence
        (``microphone.up_to_last_pause``). ``speech`` says for each 20 ms frame of ``pcm`` whether
        the voice detector took it for speech. The speech it holds back is not lost: it counts as
        not handed out, and the wait of ``next_window`` also ends when ``pause_ms`` without speech
        have followed it, so that the sentence is handed out whole even when nobody says anything
        more.

        What lies before the cut is handed out only when it holds speech that no earlier window
        held. When someone begins to speak in a quiet room, the cut falls in front of the first
        word, and what is before it is the room's silence: asked about that, Gemma answers "no
        command" and the sentence waits for the request's end (measured in listening_and_seeing
        on the NPU, 2026-12-13: 11 such requests of 1.15 to 1.35 s in twelve sentences). Which
        frame is speech is the voice detector's word, given with each frame in ``feed``. Nothing
        waits for a length of talk or of silence here. (Measured there in November: holding
        windows back after every pause of 0.2 s, or by the amount of new speech, sent fewer
        windows beside a second voice and lost 3 of 8 commands.)

        While the microphone has not yet run for ``window_s`` (or since a ``reset``), the cut is
        made as if quiet had come before the first frame: the cut leaves a short sound as it is,
        and a sentence begun right after the start would go out in halves."""
        self.sample_rate = sample_rate
        self._end_at_pause = end_at_pause
        self._pause_frames = max(1, round(pause_ms / FRAME_MS))
        self._held_back = False  # the last window was cut and speech followed the cut
        self._quiet = 0  # frames without speech in a row, up to the newest
        self._handed_out_until = float("-inf")  # capture time of the last frame of the last window
        self._discontinuity = float("-inf")  # the moment of the last break in the sound (``reset``)
        self._window_frames = round(window_s * 1000 / FRAME_MS)
        self._frames: deque = deque(
            maxlen=max(self._window_frames, round((history_s or window_s) * 1000 / FRAME_MS))
        )  # (pcm, captured_at, is_speech)
        self._min_voice_frames = max(1, round(min_voice_ms / FRAME_MS))
        self._unsent = 0  # speech frames that no handed-out window held
        self._closed = False
        self._changed = threading.Condition()

    def feed(self, pcm: bytes, is_speech: bool, captured_at: float) -> None:
        with self._changed:
            self._frames.append((pcm, captured_at, is_speech))
            if is_speech:
                self._unsent += 1
                self._quiet = 0
            else:
                self._quiet += 1
            if self._something_to_hand_out():
                self._changed.notify()

    def _something_to_hand_out(self) -> bool:
        """New speech has arrived, or the pause after speech that was held back has."""
        return self._unsent >= self._min_voice_frames or (
            self._held_back and self._quiet >= self._pause_frames
        )

    def next_window(self) -> AudioWindow | None:
        """The newest window, once it holds speech no earlier one held; None after ``close``."""
        with self._changed:
            while True:
                self._changed.wait_for(lambda: self._closed or self._something_to_hand_out())
                if self._closed:
                    return None
                # Woken by the pause after held-back speech: that speech goes out now, uncut, whatever
                # the cut would make of the window (otherwise the same cut could hold it back for ever).
                after_pause = self._held_back and self._quiet >= self._pause_frames
                self._unsent, self._held_back = 0, False
                frames = list(self._frames)[-self._window_frames:]
                if self._end_at_pause is not None and not after_pause:
                    # For the cut, the sound from before the microphone opened (or before a reset)
                    # is quiet.
                    size, missing = len(frames[0][0]), self._window_frames - len(frames)
                    sound = bytes(missing * size) + b"".join(frame[0] for frame in frames)
                    speech = [False] * missing + [frame[2] for frame in frames]
                    kept = max(0, len(self._end_at_pause(sound, speech)) // size - missing)
                    # Speech after the cut is in no window yet: it is handed out when more speech
                    # or the pause after it has arrived.
                    self._held_back = any(frame[2] for frame in frames[kept:])
                    frames = frames[:kept]
                # By the voice detector: does what is left hold speech that no window held? If not
                # (silence in front of a sentence that has just begun, or a sentence asked about
                # already), asking now would ask about nothing new; the wait goes on.
                if not any(frame[2] and frame[1] > self._handed_out_until for frame in frames):
                    continue
                start = frames[0][1] - FRAME_MS / 1000
                before = self._handed_out_until
                self._handed_out_until = frames[-1][1]
                # How much of this window the previous one already held, from its start.
                # ``microphone.from_first_pause`` uses it to drop the tail of a sentence already
                # asked about.
                return self._window(frames, cut=self._held_back, held_before_s=max(0.0, before - start))

    def from_start(self, start: float, window: AudioWindow) -> AudioWindow:
        """``window`` with the sound from ``start`` on in front of it, as far as the history holds
        it: for asking about a sentence whole whose beginning an earlier window held. Changes
        nothing of what is handed out next."""
        with self._changed:
            frames = [frame for frame in self._frames if start < frame[1] <= window.end]
        if not frames or frames[0][1] - FRAME_MS / 1000 >= window.start:
            return window
        new_start = frames[0][1] - FRAME_MS / 1000
        return AudioWindow(
            window.id, b"".join(frame[0] for frame in frames), self.sample_rate,
            new_start, window.end, window.cut,
            window.held_before_s + (window.start - new_start),  # an earlier window held what is put in front
        )

    def _window(self, frames, cut: bool = False, held_before_s: float = 0.0) -> AudioWindow:
        return AudioWindow(
            uuid.uuid4().hex, b"".join(frame[0] for frame in frames), self.sample_rate,
            frames[0][1] - FRAME_MS / 1000, frames[-1][1], cut, held_before_s,
        )

    def reset(self, at: float) -> None:
        """Forget the sound, after a discontinuity at the moment ``at`` such as a device overflow.
        A window handed out before it is no longer current."""
        with self._changed:
            self._frames.clear()
            self._unsent, self._held_back, self._quiet = 0, False, 0
            self._discontinuity = at

    def current(self, window: AudioWindow) -> bool:
        """Whether the sound has gone on without a break since the window began: an answer about
        a window from before a break is not acted on."""
        with self._changed:
            return window.start >= self._discontinuity

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()


class CommandFilter:
    """What of Gemma's answers, one per window, is delivered as a command.

    ``judge`` is called with every answer, in the order the windows were asked,
    and returns one of:

    ``'command'``  deliver it.
    ``'repeat'``   the same command was delivered from a window this one overlaps: such a
                   window may still hold the same spoken sentence, or what is left of it
                   (a window that has lost the sentence's first words gives other arguments).
                   Held back until a window begins after the end of the delivering one. No
                   time constant. Consequence: the same command said twice within one window
                   length is delivered once.
    ``'waiting'``  a command of ``extend`` without a place, from a window after which the speaker
                   went on (``window.cut``): "pick up the small red cube" may go on with "and put
                   it in the box". It is not delivered yet. Whoever asks Gemma asks about the
                   next window with the sound from this window's start in front
                   (``waiting_since``). If that answer is again such a command, it is delivered
                   in its place; if it is another answer, ``released_by`` hands the waiting
                   command out to be delivered after all. One answer is waited for, not more.
    ``'none'``     no command (``unknown``), or a command of ``extend`` without an object:
                   "pick up" before its object has been said. Gemma is told to write the pick
                   without an object then, and can (``intents``); the command comes from the
                   window that holds the object too. (``listening_and_seeing`` has this line in
                   the same place; the wording to Gemma and the answer's shape that make it
                   work are the ``vvla-pipeline`` workshop's, taken over on 2026-12-14.)

    Commands in ``always`` (the emergency stop) are delivered every time: stopping twice does
    no harm, and holding a stop back does.
    """

    def __init__(
        self, always: tuple[str, ...] = ("stop",), none: str = "unknown", extend: tuple[str, ...] = ()
    ) -> None:
        self._always, self._none, self._extend = frozenset(always), none, frozenset(extend)
        self._delivered_until: dict[str, float] = {}  # command -> the end of the window that delivered it
        self._waiting: tuple[Call, AudioWindow] | None = None  # a command without a place that may go on

    def waiting_since(self) -> float | None:
        """The start of the window whose command waits for the rest of its sentence; None: none waits."""
        return None if self._waiting is None else self._waiting[1].start

    def released_by(self, call: Call) -> tuple[Call, AudioWindow] | None:
        """To be called with every answer before ``judge``: (call, window) of the waiting command
        when this answer is no command of ``extend``, so that it is delivered now; else None."""
        waiting = self._waiting
        if waiting is None or call[0] in self._extend:
            return None
        self._waiting = None
        self._delivered_until[waiting[0][0]] = waiting[1].end
        return waiting

    def judge(self, call: Call, window: AudioWindow) -> str:
        command = call[0]
        if command == self._none or (command in self._extend and not call[1]):
            return "none"
        if command in self._always:
            return "command"
        until = self._delivered_until.get(command)
        if until is not None and window.start < until:
            return "repeat"
        if command in self._extend and not call[2] and window.cut and self._waiting is None:
            self._waiting = (call, window)
            return "waiting"
        self._waiting = None
        self._delivered_until[command] = window.end
        return "command"
