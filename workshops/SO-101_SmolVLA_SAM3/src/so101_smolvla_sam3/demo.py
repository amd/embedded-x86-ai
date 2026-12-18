"""The demo's session: commands in, picks run one at a time, one state for the picture.

``DemoSession`` owns the state the picture is drawn from: an immutable
:class:`Snapshot` replaced whole, the transcript, the voice level, and one
``changed`` event the renderer blocks on. One worker thread runs requests on
the shared pick-and-place loop (``pick_place.PickPlaceScene``), one at a time
with at most one waiting behind it (a newer request replaces the waiting one):
a typed sentence is first given to Gemma on that thread, a spoken one arrives
with Gemma's call already, the moment Gemma had written it and before the
words it heard; a new layout is a request too, so only the worker
ever touches the scene. Nothing here sleeps to wait: the worker blocks on a
condition and ends when the session closes, callers of ``wait_idle`` block
once on the ``idle`` event.

``DemoStack`` builds the real parts (the Gemma server and client, SAM 3, SmolVLA,
the SAPIEN scene, the microphone) around a session and closes them.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from so101_smolvla_sam3.bin_layouts import BIN_CUBE_COLORS
from so101_smolvla_sam3.demo_console import Snapshot, VoiceLevel, cubes_in_bin
from so101_smolvla_sam3.process_lifetime import KERNEL_ROLE, Registry, end_other_kernels
from so101_smolvla_sam3.pick_place import (
    DEFAULT_STEPS_PER_PICK,
    PickCommand,
    PickPlaceScene,
    PlanView,
    StepView,
    command_from_fields,
)
from so101_smolvla_sam3.voice.commands import SPOKEN, TYPED, CommandFields
from so101_smolvla_sam3.voice.intents import ParsedCommand

logger = logging.getLogger(__name__)

TRANSCRIPT_LINES = 40
# What the picture's transcript says once the demo listens, by whose microphone it is (the label of
# ``voice.microphone.MachineMicrophone`` or ``BrowserMicrophone``), and what the notebook's live cell
# prints under the picture.
LISTENING = {
    "": "listening to this machine's microphone; say a command",
    "browser": "listening to the microphone of the browser that shows this view; say a command",
}
HOW_TO_SPEAK = {
    "": "Listening to the microphone of the machine this kernel runs on: say a command there, or type one into the box.",
    "browser": (
        "Listening to the microphone of the browser that shows this view: allow it when your browser asks, "
        "then say a command. Or type one into the box."
    ),
}
# A command whose steps end with the cube in the gripper goes on until the cube is placed; at
# this many steps it gives up and the arm is driven home (the user, 2026-11-24: "after 1000
# steps the robot should give up and go back to the default/home position").
GIVE_UP_AFTER = 1000
# The two events of a command, in the order they happen. Gemma writes the call first and the
# words it heard after it; each is shown the moment it is complete.
COMMAND_RECEIVED = "command received"
TRANSCRIPT_RECEIVED = "transcript received"


@dataclass(frozen=True)
class CommandRequest:
    """A sentence to run: typed (Gemma is asked on the worker) or spoken (Gemma's fields came with it)."""

    sentence: str
    how: str  # TYPED or SPOKEN
    parsed: ParsedCommand | None = None
    seconds: float = 0.0  # Gemma's time for a spoken sentence


@dataclass(frozen=True)
class LayoutRequest:
    seed: int


def fields_from_parsed(parsed: ParsedCommand, sentence: str, how: str, seconds: float) -> CommandFields:
    """Gemma's answer as the fields the pick-and-place loop reads."""
    return CommandFields(
        sentence=sentence,
        how=how,
        command=parsed.intent.value,
        object=parsed.params.get("object", ""),
        place=parsed.params.get("place", ""),
        heard=parsed.transcript,
        seconds=seconds,
    )


class DemoSession:
    """The state of the demo and the one worker that changes the scene."""

    def __init__(self, scene: PickPlaceScene, parse: Callable[[str], ParsedCommand], *, seed: int) -> None:
        self.scene = scene
        self.parse = parse  # a typed sentence to Gemma's answer
        self.seed = seed
        self.snapshot = Snapshot(
            seed=seed, status="starting", outline_source=scene.outline_source,
            steps_per_pick=scene.steps_per_pick,
        )
        self.voice = VoiceLevel()
        self._transcript: deque = deque(maxlen=TRANSCRIPT_LINES)
        self.changed = threading.Event()  # something to draw
        # A command or its transcript was received: the renderer draws now, not at its next frame.
        self.urgent = threading.Event()
        self.events: deque = deque(maxlen=TRANSCRIPT_LINES)  # (name, monotonic time, text) of each event
        self.idle = threading.Event()  # no request runs and none waits
        self.results: list[dict] = []
        # Where the picture is served and who draws it (demo_page.DemoPage, demo_view.DemoView): one
        # of each per session. The first view makes the page; a later view takes over the drawing
        # and keeps the page, so an output shown earlier goes on working. Closed with the session.
        self.page = None
        self.view = None
        # A browser asks to send its own microphone's sound (the page's "sound" address): this is
        # called with the sample rate and the samples per frame, and gives what the browser's
        # frames are written into, or None. Set by the stack when it listens to the browser's
        # microphone (``DemoStack.listen``); None while it listens to this machine's.
        self.hear_browser = None
        # ``voice`` is written by three threads (the microphone's, the request's, the one that
        # starts the listening), each its own fields: one at a time, so that none writes back
        # what another has just changed.
        self._voice_fields = threading.Lock()
        # One request runs, at most one waits behind it; a newer one replaces the waiting one.
        # ``_pending`` holds the requests not yet claimed by the worker: the one it is about to
        # take and, at most, one more. All of it lives under one condition, so a request is
        # never lost before it started and ``idle`` is never set while one waits.
        self._state = threading.Condition()
        self._current = None
        self._pending: list = []
        self._stopping = False
        self._worker = threading.Thread(target=self._serve, daemon=True, name="demo-picks")

    # -- what the picture reads ------------------------------------------------

    @property
    def transcript(self) -> tuple:
        return tuple(self._transcript)

    def say(self, text: str, kind: str = "note") -> None:
        self._transcript.append((text, kind))
        self.changed.set()

    def _update(self, **fields) -> None:
        self.snapshot = replace(self.snapshot, **fields)
        self.changed.set()

    # -- the microphone's callbacks (other threads) -----------------------------

    def _voice(self, **fields) -> None:
        with self._voice_fields:
            self.voice = replace(self.voice, **fields)
        self.changed.set()

    def on_level(self, level: float, speaking: bool) -> None:
        self._voice(available=True, level=level, speaking=speaking, time=time.monotonic())

    def on_busy(self, busy: bool) -> None:
        self._voice(busy=busy)

    def microphone_failed(self, error: str) -> None:
        self._voice(available=False, error=error, source="")
        self.say("no microphone: type a command", "error")

    def microphone_opened(self, sound) -> None:
        """The listener reads ``sound`` from now on, to its stop: this machine's microphone
        (``MachineMicrophone``) or the browser's (``BrowserMicrophone``), which is silent until
        a browser that shows the live view sends its microphone."""
        self._voice(available=True, error=None, source=sound.label)
        self.say(LISTENING[sound.label], "note")

    # -- the two events of a command ----------------------------------------------

    def _emit(self, name: str, text: str, kind: str, seconds: float | None) -> None:
        """One event of a command: logged, kept in ``events``, written into the transcript, and
        the picture is drawn for it at once (``urgent`` cuts the renderer's frame pause short)."""
        took = "" if seconds is None else f"  ({seconds:.2f} s)"
        logger.info("%s%s: %s", name, took, text)
        self.events.append((name, time.monotonic(), text))
        self._transcript.append((text + took, kind))
        self.urgent.set()
        self.changed.set()

    def command_received(self, parsed: ParsedCommand, seconds: float = 0.0) -> None:
        """Event 1 of a spoken command: Gemma has written the call (command, object, place).

        Called by the Listener the moment the call is complete, while Gemma still writes the
        words it heard. The picture shows the call at once, on this thread, also while another
        pick still runs; the pick itself waits its turn on the worker. ``transcript_received``
        follows with the words. An answer that already holds its words gives both events here."""
        sentence = parsed.transcript or "(spoken)"
        pick = command_from_fields(fields_from_parsed(parsed, sentence, SPOKEN, seconds), sentence)
        self._emit(COMMAND_RECEIVED, f"-> {pick.command}", "call", seconds)
        if parsed.transcript:
            self.transcript_received(parsed)
        self._request(CommandRequest(sentence, SPOKEN, parsed, seconds))

    def transcript_received(self, parsed: ParsedCommand, seconds: float | None = None) -> None:
        """Event 2 of a spoken command: Gemma has written the words it heard, the whole answer.

        The picture shows the words at once: a second update after the call's. Nothing is
        shown for an answer whose words Gemma could not make out."""
        if parsed.transcript:
            self._emit(TRANSCRIPT_RECEIVED, f"you: {parsed.transcript}", "you", seconds)

    # -- requests --------------------------------------------------------------

    def start(self) -> "DemoSession":
        observation = self.scene.observation
        if observation is None:
            raise RuntimeError("start the scene's layout first")
        self._show_layout(observation)
        self.idle.set()
        self._worker.start()
        return self

    def submit(self, sentence: str) -> None:
        """A typed sentence; Gemma is asked on the worker thread."""
        sentence = sentence.strip()
        if sentence:
            self._request(CommandRequest(sentence, TYPED))

    def new_layout(self, seed: int) -> None:
        self._request(LayoutRequest(seed))

    def wait_idle(self, timeout_s: float) -> bool:
        """One bounded wait until no request runs or waits."""
        return self.idle.wait(timeout_s)

    def wait_results(self, count: int, timeout_s: float) -> bool:
        """One bounded wait until ``count`` commands have ended, refused ones included (``results``
        holds that many). For a spoken command, which is asked for at a time the caller does not
        know: ``wait_idle`` returns at once while it has not been heard yet."""
        with self._state:
            return self._state.wait_for(lambda: len(self.results) >= count, timeout_s)

    def close(self, timeout_s: float = 600) -> None:
        """End the worker and the page. The running pick is finished first: waits for it at most
        ``timeout_s``, and raises when the worker still runs then (the page stays open, and a second
        call waits again) rather than say that the session has ended."""
        with self._state:
            self._stopping = True
            self._state.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=timeout_s)
        if self._worker.is_alive():
            raise RuntimeError(f"the worker that runs the picks is still running {timeout_s:g} s after the close")
        if self.page is not None:
            self.page.close()  # after the view's last picture: the streams end on it

    def _request(self, request) -> None:
        dropped = None
        with self._state:
            # Behind the running request, or the one the worker is about to take, one may wait.
            waiting = 1 if self._current is None and self._pending else 0
            if len(self._pending) > waiting:
                dropped = self._pending.pop()
            self._pending.append(request)
            self.idle.clear()
            self._state.notify_all()
        if dropped is not None:
            self.say("replaced the waiting command", "note")
        self.changed.set()

    # -- the worker --------------------------------------------------------------

    def _serve(self) -> None:
        while True:
            with self._state:
                # Blocks until a request waits or the session closes.
                self._state.wait_for(lambda: self._pending or self._stopping)
                if self._stopping:
                    return
                request = self._pending.pop(0)
                self._current = request
            try:
                if isinstance(request, LayoutRequest):
                    self._run_layout(request)
                else:
                    self._run_command(request)
            except Exception as exc:  # the picture tells; the worker lives on
                self.say(f"error: {exc}", "error")
                self._update(status=f"error: {exc}"[:60])
            with self._state:
                self._current = None
                if not self._pending:
                    self.idle.set()
                self._state.notify_all()  # a wait for a command's result looks again (``wait_results``)

    def _show_layout(self, observation) -> None:
        facts = self.scene.env.facts
        self.snapshot = Snapshot(
            seed=self.seed, status="idle; say or type a command",
            outline_source=self.scene.outline_source, steps_per_pick=self.scene.steps_per_pick,
            pictures={"top": observation.top, "wrist": observation.wrist},
            opening=float(observation.state[5]), cubes_in_bin=cubes_in_bin(facts),
        )
        self.changed.set()

    def _run_layout(self, request: LayoutRequest) -> None:
        self.seed = request.seed
        self._update(status=f"new layout, seed {request.seed}...", command=None, cube=None, step=None, plans={})
        observation = self.scene.start_layout(request.seed, request.seed)
        self.say(f"new layout, seed {request.seed}", "note")
        self._show_layout(observation)

    def _run_command(self, request: CommandRequest) -> None:
        if request.parsed is None:
            # Typed: the sentence is its own words and is shown before Gemma is asked; the call
            # is the same event as a spoken one's, the moment Gemma has written it.
            self._emit(TRANSCRIPT_RECEIVED, f"you: {request.sentence}", "you", None)
            self._update(status="asking Gemma...")
            began = time.perf_counter()
            parsed = self.parse(request.sentence)
            seconds = time.perf_counter() - began
            fields = fields_from_parsed(parsed, request.sentence, request.how, seconds)
            pick = command_from_fields(fields, request.sentence)
            self._emit(COMMAND_RECEIVED, f"-> {pick.command}", "call", seconds)
        else:
            # Spoken: ``command_received`` showed the call when it arrived, ``transcript_received``
            # shows the words.
            fields = fields_from_parsed(request.parsed, request.sentence, request.how, request.seconds)
            pick = command_from_fields(fields, request.sentence)
        if pick.cube is None:
            self.say(f"refused: {pick.refusal}; nothing moves", "error")
            self._update(status=f"refused: {pick.refusal}"[:60])
            result = self.scene.run_command(pick)
            self.results.append(result)
            return
        self.say(f"picking the {pick.cube} cube", "note")
        self._update(status=f"picking the {pick.cube} cube", command=pick.command, cube=pick.cube, step=0,
                     placed_at=None, in_bin=False, contact=False, grasped=False)
        result = self.scene.run_command(pick, observer=self)
        self.results.append(result)
        placed = result["first_success_step"]
        if result["gave_up"]:
            # Said first: the arm stands at its start pose because a program drove it there.
            self.say(
                f"{pick.cube} cube: gave up after {result['steps']} steps; a program opened the gripper "
                f"and drove the arm home ({result['home_steps']} steps)",
                "error",
            )
        elif result["steps"] > self.scene.steps_per_pick:
            self.say(
                f"{pick.cube} cube: in the gripper when its {self.scene.steps_per_pick} steps ended; "
                f"went on to step {result['steps']}",
                "note",
            )
        self.say(
            f"{pick.cube} cube: {'placed, rule held at step ' + str(placed) if placed is not None else 'not placed'}; "
            f"in the bin at the end: {'yes' if result['in_bin_at_end'] else 'no'}",
            "note",
        )
        self._update(status="idle; say or type a command", command=None, cube=None, step=None,
                     cubes_in_bin=cubes_in_bin(self.scene.env.facts))

    # -- the loop's observer (worker thread) ----------------------------------------

    def on_plan(self, view: PlanView) -> None:
        self._update(plans=dict(view.feeds))

    def on_step(self, view: StepView) -> None:
        observation = view.observation
        placed = self.snapshot.placed_at
        if view.success and placed is None:
            placed = view.step
        if view.going_home:
            status = f"gave up on the {view.cube} cube; a program drives the arm home"
        elif view.step >= view.steps_per_pick:
            status = f"{view.cube} cube in the gripper past {view.steps_per_pick} steps: step {view.step + 1}"
        else:
            status = f"picking the {view.cube} cube: step {view.step + 1} of {view.steps_per_pick}"
        self._update(
            step=view.step,
            pictures={"top": observation.top, "wrist": observation.wrist},
            opening=float(observation.state[5]),
            contact=view.contact, grasped=view.grasped, in_bin=view.in_bin, placed_at=placed,
            status=status + ("; in the bin" if view.in_bin else ""),
        )


class DemoStack:
    """The real parts around a session: Gemma, SAM 3, SmolVLA, the SAPIEN scene, the microphone.

    The demo ends with the kernel that started it: the Gemma server through the operating system's
    parent-death signal, the two workers at the end of their pipe (``process_lifetime``). What is left in
    spite of that, or because the notebook was closed in a browser while its kernel went on, is ended by the
    next ``start``: the stack this kernel started before, and every process of an earlier start that the
    registry file still names (``begin``)."""

    # The stack this kernel started last and has not stopped: the one place that knows it, so that a
    # second start of the notebook's first cell ends it instead of meeting its Gemma server on the port.
    _running: "DemoStack | None" = None

    def __init__(
        self,
        seed: int = 0,
        *,
        pictures: str = "others-painted",
        steps_per_pick: int = DEFAULT_STEPS_PER_PICK,
        give_up_after: int | None = None,
        log_dir: Path | str = "logs",
        layouts_per_scene: int = 3,
    ) -> None:
        self.seed = seed
        self.pictures = pictures
        self.steps_per_pick = steps_per_pick
        # With the default steps the demo's ceiling; with fewer (the tests' short commands) the
        # same share above them.
        self.give_up_after = give_up_after or steps_per_pick * GIVE_UP_AFTER // DEFAULT_STEPS_PER_PICK
        self.log_dir = Path(log_dir)
        self.registry = Registry(self.log_dir / "demo-processes.json")  # what a later start may end
        self.layouts_per_scene = layouts_per_scene
        self.server = self.client = self.sam3 = self.env = self.scene = self.session = self.listener = None
        self.warmed: dict[str, float] | None = None  # the seconds of the start's warm-up of SAM 3 and SmolVLA

    def begin(self, say: Callable[[str], None] = print) -> None:
        """Before a start: end what an earlier start left, and say what was ended.

        First the stack this kernel started before (the notebook's first cell run again, after its live
        view was closed with the browser), stopped as ``close`` stops it. Then every process of an earlier
        start that the registry still names and that still runs as the process it names: the leftovers of a
        kernel that was killed in the middle of a start, or of another kernel (``Registry.end_leftovers``).
        A process that has ended, or whose number another program holds now, is left alone."""
        previous = DemoStack._running
        DemoStack._running = self
        if previous is not None and previous is not self:
            say("ending the demo that this kernel started before:")
            try:
                previous.close(say)
            except RuntimeError as error:
                say(f"{error}; ending what is left of it by its process numbers")
        end_other_kernels(say=say)
        self.registry.end_leftovers(say)
        # Record this kernel so a later start in another kernel ends this one (and its in-process
        # microphone listener) cleanly instead of leaving a competing listener and defunct children.
        self.registry.note(KERNEL_ROLE, os.getpid())

    def start(self, say: Callable[[str], None] = print) -> "DemoStack":
        from so101_smolvla_sam3.policy_env import create_policy_environment
        from so101_smolvla_sam3.sam3_outlines import Sam3Outlines
        from so101_smolvla_sam3.sapien_config import THREE_CUBE_TASK
        from so101_smolvla_sam3.sapien_rollout import _action, _load_policy
        from so101_smolvla_sam3.voice.client import GemmaClient
        from so101_smolvla_sam3.voice.server import GemmaServer
        from so101_smolvla_sam3.voice.settings import load_settings

        settings = load_settings()
        self.begin(say)
        try:
            began = time.perf_counter()
            self.server = GemmaServer(self.log_dir, settings=settings).start()
            self.registry.note("Gemma server", self.server.pid)
            self.client = GemmaClient(self.server.base, settings)
            say(f"Gemma 4 server at {self.server.base} after {time.perf_counter() - began:.1f} s; log {self.server.log_path}")
            # The first request of every request slot pays for the instructions being read into the
            # model: here, not at the user's first command (GemmaClient.warm_up).
            say(f"Gemma 4 warmed up, one clip of silence per request slot, {self.client.warm_up():.1f} s")
            began = time.perf_counter()
            self.sam3 = Sam3Outlines()
            self.registry.note("SAM 3 worker", self.sam3.pid)
            say(f"SAM 3 worker ready after {time.perf_counter() - began:.1f} s")
            began = time.perf_counter()
            checkpoint, policy, pre, post = _load_policy()
            say(f"SmolVLA {checkpoint.name} loaded after {time.perf_counter() - began:.1f} s")
            began = time.perf_counter()
            # The horizon only sets the simulator's truncation flag; room for several commands.
            self.env = create_policy_environment(
                "sapien",
                horizon=self.steps_per_pick * len(BIN_CUBE_COLORS) * self.layouts_per_scene,
                task_mode=THREE_CUBE_TASK,
            )
            self.registry.note("SAPIEN scene", self.env.pid)
            self.scene = PickPlaceScene(
                self.env, policy, pre, post, pictures=self.pictures, sam3=self.sam3,
                steps_per_pick=self.steps_per_pick, give_up_after=self.give_up_after, act=_action, record=False,
            )
            self.scene.start_layout(self.seed, self.seed)
            say(f"SAPIEN scene, layout seed {self.seed}, after {time.perf_counter() - began:.1f} s")
            # The first run of SAM 3 and of SmolVLA is slow: here, not at the user's first command.
            warmed = self.warmed = self.scene.warm_up()
            say(
                f"SAM 3 warmed up with one outline of both cameras, {warmed['sam3']:.1f} s; "
                f"SmolVLA with one plan, {warmed['smolvla']:.1f} s"
            )
            # A typed sentence is its own words: the request ends when Gemma has written the call.
            self.session = DemoSession(
                self.scene, lambda sentence: self.client.parse(sentence, words=False), seed=self.seed
            ).start()
        except BaseException:
            try:
                self.close(lambda _: None)
            except Exception:
                logger.exception("cleanup after failed DemoStack.start failed")
            raise
        return self

    def listen(self, device=None, wait_s: float = 10.0) -> bool:
        """Start listening; False, with the reason in the picture, when the microphone cannot be
        opened. ``how_to_speak`` then says what the user has to do to be heard.

        Whose microphone is decided here, once, and holds until the stop. In a kernel of the
        notebooks' server (``demo_page.relay_route``) it is the microphone of the browser that
        shows the live view: the server passes that browser's sound on, and the person sits at
        the browser, which may run on another computer than this kernel. In every other kernel
        (VS Code, Cursor, a terminal), whose page can send no sound, it is this machine's.

        Asked again while it listens (the notebook's live cell run a second time), it starts
        nothing: a second listener would send every sentence to Gemma twice."""
        from so101_smolvla_sam3.demo_page import relay_route
        from so101_smolvla_sam3.voice.microphone import BrowserMicrophone, Listener

        if self.listener is not None and self.listener.opened.is_set() and self.listener.error is None:
            return True
        if self.listener is not None:
            self.listener.stop()  # the one that could not open
        session = self.session
        # Two events per command: the call the moment Gemma has written it (the pick starts on
        # it), then the whole answer with the words Gemma heard and the seconds it took.
        client = self.client
        listener = self.listener = Listener(client, device=device, browser=relay_route() is not None)
        # A browser that asks to send its sound is given the listener's microphone, when that is
        # the browser's; set before the listener starts, and never changed while it runs.
        session.hear_browser = listener.sound.sender if isinstance(listener.sound, BrowserMicrophone) else None
        listener.start(
            on_call=session.command_received,
            on_command=lambda answer: session.transcript_received(answer, client.last_total_s),
            on_level=session.on_level, on_busy=session.on_busy,
        )
        # One bounded wait for the microphone thread's own word that the microphone streams, or
        # why it does not.
        error = listener.error if listener.opened.wait(wait_s) else f"not opened within {wait_s:.0f} s"
        if error is not None:
            try:
                listener.stop()
            except Exception:
                logger.exception("stopping failed microphone listener")
            session.hear_browser = None
            session.microphone_failed(error)
            return False
        session.microphone_opened(listener.sound)
        return True

    @property
    def how_to_speak(self) -> str:
        """What the user has to do to be heard, as one sentence: the notebook's live cell prints it."""
        listener = self.listener
        if listener is None or not listener.opened.is_set() or listener.error is not None:
            return "No microphone could be opened: type a command into the box."
        return HOW_TO_SPEAK[listener.sound.label]

    def close(self, say: Callable[[str], None] = print) -> None:
        """Stop every part that runs, one after the other, and say after each whether it stopped.

        Every part is tried, whatever happened to the one before it. A part that was not started,
        or is stopped already, is said to be "not running". Raises ``RuntimeError`` that names the
        parts that did not stop, after all were tried; those are kept, so that a second call tries
        them again."""
        failed: list[str] = []

        def stop(what: str, part, close, role: str | None = None) -> bool:
            if part is None:
                say(f"{what}: not running")
                return True
            try:
                close(part)
            except Exception as error:
                say(f"{what}: NOT stopped ({error})")
                failed.append(what)
                return False
            if role is not None:
                self.registry.forget(role)  # nothing of it is left for a later start to end
            say(f"{what}: stopped")
            return True

        # The live view belongs to the session; it ends first, so that its last picture says "stopped".
        stop("live view and the browser's microphone", self.session.view if self.session else None,
             lambda part: part.close())
        if stop("microphone listener", self.listener, lambda part: part.stop()):
            self.listener = None
        if stop("demo session (the picks, the picture's server)", self.session, lambda part: part.close()):
            self.session = None
        if stop("SAM 3 worker", self.sam3, lambda part: part.close(), "SAM 3 worker"):
            self.sam3 = None
        if stop("SAPIEN scene", self.env, lambda part: part.close(), "SAPIEN scene"):
            self.env = None
        if stop("Gemma client", self.client, lambda part: part.close()):
            self.client = None
        if stop("Gemma server", self.server, lambda part: part.close(), "Gemma server"):
            self.server = None
        if failed:
            raise RuntimeError("not stopped: " + ", ".join(failed))
        self.registry.forget(KERNEL_ROLE)
        if DemoStack._running is self:
            DemoStack._running = None
