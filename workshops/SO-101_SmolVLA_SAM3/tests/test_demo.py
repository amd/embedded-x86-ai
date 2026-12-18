"""demo.DemoSession and demo_view.DemoView in the stand-in scene: the queue, the state, the picture.

The picture and the controls are asked of the session's page over HTTP, as the notebook's output asks.
"""

from __future__ import annotations

import threading
import urllib.error
import urllib.request
from urllib.parse import quote

import pytest

from so101_smolvla_sam3.demo import COMMAND_RECEIVED, TRANSCRIPT_RECEIVED, DemoSession
from so101_smolvla_sam3.pick_place import PickPlaceScene
from so101_smolvla_sam3.voice.intents import Intent, ParsedCommand
from test_three_cube_rollout import StandInPolicy, StandInScene

ANSWERS = {
    "put the green cube in the bin": ParsedCommand(Intent.PICK_PLACE, {"object": "green cube", "place": "bin"}, "put the green cube in the bin"),
    "put the red cube in the bin": ParsedCommand(Intent.PICK_PLACE, {"object": "red cube", "place": "bin"}, "put the red cube in the bin"),
    "grab the blue one": ParsedCommand(Intent.PICK_PLACE, {"object": "blue one"}, "grab the blue one"),
    "learn the stack": ParsedCommand(Intent.LEARN_STACK, {}, "learn the stack"),
}


def act(policy, pre, post, observation, task_text):
    return observation.state


class Gemma:
    """Gemma's answers for the test's sentences; ``hold`` keeps a request waiting until released."""

    def __init__(self) -> None:
        self.hold = threading.Event()
        self.hold.set()
        self.entered = threading.Event()  # set when a request has reached Gemma
        self.asked: list[str] = []

    def parse(self, text: str) -> ParsedCommand:
        self.entered.set()
        self.hold.wait()
        self.asked.append(text)
        return ANSWERS.get(text, ParsedCommand(Intent.UNKNOWN, {}, text))


def _session():
    scene, gemma = StandInScene(), Gemma()
    loop = PickPlaceScene(scene, StandInPolicy(), None, None, pictures="others-painted", steps_per_pick=3, act=act, record=False)
    loop.start_layout(4, 10)
    session = DemoSession(loop, gemma.parse, seed=4).start()
    return scene, gemma, session


def _kinds(session, kind):
    return [text for text, k in session.transcript if k == kind]


def _next_frame(stream) -> bytes:
    """The next picture of a stream: what stands before the next line that separates two parts, with the
    head of the part after it (``demo_page`` says why the page sends the two at once after a frame). The
    stream begins with such a line and head, before which nothing stands. Bounded reads: the connection
    has a time limit."""
    while True:
        data = b""
        while (line := stream.readline()) != b"--frame\r\n":
            assert line, "the stream ended within a frame"
            data += line
        assert stream.readline() == b"Content-Type: image/jpeg\r\n"
        assert stream.readline() == b"\r\n"
        if data:
            assert data.endswith(b"\r\n")
            return data[:-2]


def _stream(page):
    """A connection to the page's picture, as an image of the notebook's output opens it, and a
    function that reads its next frame."""
    response = urllib.request.urlopen(page.base + "/picture", timeout=10)
    assert response.headers["Content-Type"] == "multipart/x-mixed-replace; boundary=frame"

    def next_frame() -> bytes:
        return _next_frame(response)

    return response, next_frame


def _ask(page, action, text=None):
    """An action as the notebook's output asks for it: the answer is the page's one-pixel picture."""
    url = page.url(action) + ("" if text is None else "&text=" + quote(text))
    with urllib.request.urlopen(url, timeout=30) as response:
        assert response.headers["Content-Type"] == "image/gif"
        return response.read()


def test_a_typed_command_runs_one_pick_and_the_state_follows_it():
    scene, gemma, session = _session()
    try:
        assert session.idle.is_set() and session.snapshot.status.startswith("idle")
        assert set(session.snapshot.pictures) == {"top", "wrist"} and session.snapshot.opening == 0.0
        session.submit("put the green cube in the bin")
        assert session.wait_idle(10)
        assert gemma.asked == ["put the green cube in the bin"] and scene.targets == ["green"]
        assert session.results[-1]["cube"] == "green" and session.results[-1]["in_bin_at_end"]
        assert session.snapshot.cubes_in_bin == ("green",) and session.snapshot.cube is None
        assert set(session.snapshot.plans) == {"top", "wrist"}
        assert _kinds(session, "you") == ["you: put the green cube in the bin"]
        assert _kinds(session, "call")[0].startswith("-> pick_place(object: green cube, place: bin)")
        assert any(text.startswith("green cube: placed, rule held at step 1") for text in _kinds(session, "note"))
    finally:
        session.close()


def test_a_wait_for_a_commands_result_returns_when_that_command_has_ended_and_not_while_none_was_asked_for():
    """``wait_results``: for a spoken command, which the session is asked for at a time the waiting
    side does not know. ``wait_idle`` returns at once while nothing was asked for."""
    _, _, session = _session()
    try:
        assert session.wait_idle(10) and not session.wait_results(1, 0)  # idle, and no command has ended
        waited = []
        waiter = threading.Thread(target=lambda: waited.append(session.wait_results(1, 60)), daemon=True)
        waiter.start()
        session.submit("put the green cube in the bin")
        waiter.join(10)  # woken by the command's end, long before its own limit
        assert waited == [True] and session.results[-1]["cube"] == "green"
        assert not session.wait_results(2, 0)
    finally:
        session.close()


def _late_session(placed_after):
    from test_pick_place import LateScene

    scene, gemma = LateScene(gripped_after=3, placed_after=placed_after), Gemma()
    loop = PickPlaceScene(scene, StandInPolicy(), None, None, pictures="others-painted", steps_per_pick=3,
                          give_up_after=8, act=act, record=False)
    loop.start_layout(4, 10)
    return DemoSession(loop, gemma.parse, seed=4).start()


def test_a_command_that_goes_on_past_its_steps_says_so_and_ends_idle_with_the_cube_in_the_bin():
    session = _late_session(placed_after=5)
    try:
        session.submit("grab the blue one")
        assert session.wait_idle(10)
        notes = _kinds(session, "note")
        assert "blue cube: in the gripper when its 3 steps ended; went on to step 5" in notes
        assert "blue cube: placed, rule held at step 4; in the bin at the end: yes" in notes
        assert session.snapshot.status.startswith("idle") and session.snapshot.cubes_in_bin == ("blue",)
        assert not session.snapshot.grasped and _kinds(session, "error") == []
    finally:
        session.close()


def test_a_command_that_gives_up_says_that_a_program_drove_the_arm_home():
    session = _late_session(placed_after=None)
    try:
        statuses = []
        on_step = session.on_step

        def keep_status(view):
            on_step(view)
            statuses.append(session.snapshot.status)

        session.on_step = keep_status
        session.submit("grab the blue one")
        assert session.wait_idle(10)
        assert _kinds(session, "error") == [
            "blue cube: gave up after 8 steps; a program opened the gripper and drove the arm home (20 steps)"
        ]
        assert "blue cube: not placed; in the bin at the end: no" in _kinds(session, "note")
        assert statuses[2] == "picking the blue cube: step 3 of 3"
        assert statuses[3] == "blue cube in the gripper past 3 steps: step 4"
        assert statuses[8] == statuses[-1] == "gave up on the blue cube; a program drives the arm home"
        assert session.snapshot.status.startswith("idle") and not session.snapshot.grasped
    finally:
        session.close()


def test_a_spoken_command_arrives_with_gemmas_fields_and_is_not_asked_again():
    scene, gemma, session = _session()
    try:
        session.command_received(ANSWERS["grab the blue one"], 0.9)
        assert session.wait_idle(10)
        assert gemma.asked == [] and scene.targets == ["blue"]
        assert session.results[-1]["gemma"]["how"] == "synthetic voice"
        assert _kinds(session, "you") == ["you: grab the blue one"]
    finally:
        session.close()


def test_a_spoken_call_starts_the_pick_before_its_words_and_the_words_are_said_when_they_come():
    scene, gemma, session = _session()
    try:
        # The call as the listener hands it over the moment Gemma has written it: no words yet.
        session.command_received(ParsedCommand(Intent.PICK_PLACE, {"object": "blue one"}), 1.4)
        assert session.wait_idle(10)
        assert gemma.asked == [] and scene.targets == ["blue"]
        assert _kinds(session, "you") == []  # nothing is made up for the words
        assert _kinds(session, "call")[0].startswith("-> pick_place(object: blue one)  (1.40 s)")
        # The whole answer follows: its words, and no second pick.
        session.transcript_received(ANSWERS["grab the blue one"])
        assert _kinds(session, "you") == ["you: grab the blue one"]
        assert session.wait_idle(10) and scene.targets == ["blue"]
        session.transcript_received(ParsedCommand(Intent.PICK_PLACE, {"object": "blue one"}))  # words not made out
        assert _kinds(session, "you") == ["you: grab the blue one"]
    finally:
        session.close()


def test_the_picture_is_told_of_the_call_when_it_arrives_and_again_of_the_words_while_the_worker_is_busy():
    scene, gemma, session = _session()
    try:
        gemma.hold.clear()  # the worker is held inside a typed request: it cannot say anything
        session.submit("put the green cube in the bin")
        # The typed sentence is shown before Gemma has answered; its call is not there yet.
        assert gemma.entered.wait(10)
        assert _kinds(session, "you") == ["you: put the green cube in the bin"] and _kinds(session, "call") == []

        # A spoken call arrives: the picture has it when command_received returns, on the caller's thread.
        session.changed.clear()
        session.command_received(ParsedCommand(Intent.PICK_PLACE, {"object": "blue one"}), 1.4)
        assert session.changed.is_set()
        assert _kinds(session, "call") == ["-> pick_place(object: blue one)  (1.40 s)"]
        assert _kinds(session, "you") == ["you: put the green cube in the bin"]  # its words are not there yet
        assert scene.targets == []  # nothing moved: the worker is still held

        # The words follow: a second update of the picture.
        session.changed.clear()
        session.transcript_received(ANSWERS["grab the blue one"])
        assert session.changed.is_set()
        assert _kinds(session, "you") == ["you: put the green cube in the bin", "you: grab the blue one"]

        gemma.hold.set()
        assert session.wait_idle(10)
        assert scene.targets == ["green", "blue"]
        # The spoken call was shown once, when it arrived; the worker did not write it again.
        calls = _kinds(session, "call")
        assert len(calls) == 2 and sum(call.startswith("-> pick_place(object: blue one)") for call in calls) == 1
        # The events, by name, in the order they happened: the typed sentence, the spoken call,
        # its words, and the typed sentence's call when Gemma was let go.
        assert [(name, text) for name, _, text in session.events] == [
            (TRANSCRIPT_RECEIVED, "you: put the green cube in the bin"),
            (COMMAND_RECEIVED, "-> pick_place(object: blue one)"),
            (TRANSCRIPT_RECEIVED, "you: grab the blue one"),
            (COMMAND_RECEIVED, "-> pick_place(object: green cube, place: bin)"),
        ]
        times = [at for _, at, _ in session.events]
        assert times == sorted(times)
    finally:
        gemma.hold.set()
        session.close()


def test_a_command_and_its_transcript_are_drawn_when_they_happen_not_at_the_next_frame():
    from so101_smolvla_sam3.demo_view import DemoView

    scene, _, session = _session()
    # One frame every 30 s: a draw that waits for the frame pause cannot come within the bounds below.
    view = DemoView(session, fps=1 / 30)
    try:
        view.show()
        session.say("a note")  # an ordinary change: drawn, then the frame pause begins
        assert view.drawn.wait(10)
        frames = view.frames
        for event in (
            lambda: session.command_received(ParsedCommand(Intent.LEARN_STACK, {}), 1.4),
            lambda: session.transcript_received(ANSWERS["learn the stack"], 2.1),
        ):
            view.drawn.clear()
            event()
            assert view.drawn.wait(10)  # the draw the event caused, inside the 30 s pause
            assert view.frames > frames
            frames = view.frames
        calls = _kinds(session, "call")
        assert len(calls) == 1 and calls[0].startswith("-> learn_stack") and calls[0].endswith("  (1.40 s)")
        assert _kinds(session, "you") == ["you: learn the stack  (2.10 s)"]
        # Both events ended the pause through the session's own event, which the draw clears.
        assert [name for name, _, _ in session.events] == [COMMAND_RECEIVED, TRANSCRIPT_RECEIVED]
    finally:
        view.close()
        session.close()


def test_a_refused_sentence_moves_nothing_and_says_why():
    scene, _, session = _session()
    try:
        session.submit("learn the stack")
        assert session.wait_idle(10)
        assert scene.targets == [] and session.results[-1]["cube"] is None
        assert _kinds(session, "error") == ["refused: not a pick command but 'learn_stack'; nothing moves"]
        assert session.snapshot.status.startswith("refused")
    finally:
        session.close()


def test_idle_stays_false_while_a_request_waits_and_a_second_waiting_command_replaces_the_first():
    scene, gemma, session = _session()
    try:
        gemma.hold.clear()  # the first request waits inside Gemma
        session.submit("put the green cube in the bin")
        session.submit("grab the blue one")  # waits in the queue
        session.submit("put the red cube in the bin")  # replaces it
        assert not session.wait_idle(0.2)
        assert "replaced the waiting command" in _kinds(session, "note")
        gemma.hold.set()
        assert session.wait_idle(10)
        assert scene.targets == ["green", "red"]
        assert gemma.asked == ["put the green cube in the bin", "put the red cube in the bin"]
    finally:
        session.close()


def test_a_new_layout_resets_the_scene_from_the_worker_and_the_picture_starts_over():
    scene, _, session = _session()
    try:
        session.submit("put the green cube in the bin")
        assert session.wait_idle(10) and session.snapshot.plans
        session.new_layout(7)
        assert session.wait_idle(10)
        assert scene.seed == 7 and session.snapshot.seed == 7 and session.snapshot.plans == {}
        assert session.snapshot.status.startswith("idle") and session.scene.layout_steps == 0
    finally:
        session.close()
    assert not session._worker.is_alive()


def test_the_view_draws_on_change_only_and_closes_its_thread():
    from so101_smolvla_sam3.demo_view import DemoView

    scene, gemma, session = _session()
    view = DemoView(session, fps=50.0)
    try:
        view.show()
        assert view.page.frame[:2] == b"\xff\xd8"
        view.drawn.clear()
        session.submit("put the green cube in the bin")
        assert session.wait_idle(10)
        assert view.drawn.wait(5)
        drawn_once = view.frames
        assert drawn_once >= 1
        # Nothing changes: the pacing lets any pending change through, then the thread blocks.
        view.drawn.clear()
        assert not view.drawn.wait(0.3) or view.frames <= drawn_once + 1
        view.close()
        assert not view._thread.is_alive()
        # A command typed into a closed view is not taken. With Gemma held, a taken command would
        # leave the session busy from the moment the page's answer is back.
        gemma.hold.clear()
        _ask(view.page, "command", "put the red cube in the bin")
        assert session.idle.is_set() and gemma.asked == ["put the green cube in the bin"]
    finally:
        gemma.hold.set()
        view.close()
        session.close()


def test_a_closed_view_shows_the_stopped_picture_not_its_last_frame():
    from so101_smolvla_sam3.demo_console import compose, jpeg
    from so101_smolvla_sam3.demo_view import DemoView

    _, _, session = _session()
    view = DemoView(session, fps=50.0)
    try:
        view.show()
        first = view.page.frame  # drawn before any microphone frame: it says "no microphone"
        view.close()
        stopped = jpeg(compose(session.snapshot, session.transcript, session.voice, 0.0, stopped=True))
        assert view.page.frame == stopped and stopped != first
        view.close()  # a second close changes nothing
        assert view.page.frame == stopped
        # A page that connects now, as after the notebook was moved, is shown that picture at once.
        response, next_frame = _stream(view.page)
        assert next_frame() == stopped
        response.close()
    finally:
        session.close()


def test_what_stands_between_two_frames_is_sent_with_the_frame_before_it_not_with_the_next_one():
    """A browser draws a frame of the stream when what follows it has arrived: Firefox at the line that
    separates two parts, Chromium at the head of the next part (Firefox 161 and Chrome for Testing 158,
    2026-12-16; ``test_demo_view_in_firefox``, ``test_demo_view_in_chromium``). Until then the page sent
    both with the frame that followed: every picture showed one frame late, and a frame after which none
    came, like the one that says "stopped", was never drawn."""
    from so101_smolvla_sam3.demo_page import DemoPage

    page = DemoPage()
    try:
        one, two = b"\xff\xd8 one", b"\xff\xd8 the second"
        between = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        page.show(one)
        response = urllib.request.urlopen(page.base + "/picture", timeout=10)
        # One bounded read of exactly these bytes each: it fails, at the connection's time limit, when
        # the line and the head after the frame have not been sent.
        expected = between + one + b"\r\n" + between
        assert response.read(len(expected)) == expected
        page.show(two)
        expected = two + b"\r\n" + between
        assert response.read(len(expected)) == expected
        response.close()
    finally:
        page.close()


def test_the_picture_reaches_every_page_that_connects_also_one_that_connects_later():
    """A page that draws the HTML output later (JupyterLab's page loaded again, a second browser tab):
    it connects while the demo runs, and is
    sent the newest picture at once, without anything having to change first."""
    from so101_smolvla_sam3.demo_view import DemoView

    _, _, session = _session()
    view = DemoView(session, fps=50.0)
    try:
        view.show()
        first_page, first_next = _stream(view.page)
        assert first_next() == view.page.frame and view.page.frame[:2] == b"\xff\xd8"
        view.drawn.clear()
        session.say("a note")  # one change: one draw
        assert view.drawn.wait(10)
        newest = view.page.frame
        assert first_next() == newest  # pushed to the open page when it was drawn
        later_page, later_next = _stream(view.page)
        assert later_next() == newest  # and the first thing a page gets that connects after it
        assert view.page.streams == 2
        first_page.close()
        later_page.close()
    finally:
        view.close()
        session.close()
    # The session closed its page: nothing answers there any more.
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(view.page.base + "/picture", timeout=10)


def test_the_text_box_and_the_button_act_through_the_page_and_a_wrong_address_does_nothing():
    from so101_smolvla_sam3.demo_page import PIXEL
    from so101_smolvla_sam3.demo_view import DemoView

    scene, gemma, session = _session()
    view = DemoView(session, fps=50.0)
    try:
        view.show()
        # The HTML output, which every kernel shows that VS Code or Cursor did not start, asks this page
        # and uses no notebook widget (tests/test_demo_view_in_an_editors_kernel.py has the editor's kernel).
        page = view.html()
        assert f'<img src="{view.page.base}/picture"' in page and "widget" not in page
        assert view.page.url("new_layout") in page
        assert f"{view.page.base}/do?action=command&text=" in page
        assert "action=stop" not in page and "<button" in page and page.count("<button") == 1  # no stop button

        assert _ask(view.page, "command", "put the green cube in the bin") == PIXEL
        assert session.wait_idle(10)
        assert gemma.asked == ["put the green cube in the bin"] and scene.targets == ["green"]
        _ask(view.page, "new_layout")
        assert session.wait_idle(10) and scene.seed == 5 and session.snapshot.seed == 5

        # Without the page's token, or with an action it does not know: 404, and nothing is asked of Gemma.
        port = view.page.base.split(":")[2].split("/")[0]
        for url in (f"http://127.0.0.1:{port}/not-the-token/do?action=command&text=grab%20the%20blue%20one",
                    view.page.url("something else"), view.page.base + "/elsewhere",
                    view.page.url("stop"), view.page.url("stop_everything")):  # the actions that were buttons
            with pytest.raises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(url.replace(" ", "%20"), timeout=10)
            assert refused.value.code == 404
        assert gemma.asked == ["put the green cube in the bin"]
        assert view._thread.is_alive()  # nothing the page can be asked ends the view
    finally:
        view.close()
        session.close()


def test_the_view_prints_example_commands_under_its_controls_and_each_is_a_sentence_of_the_cube_test():
    from so101_smolvla_sam3.bin_layouts import BIN_CUBE_COLORS
    from so101_smolvla_sam3.cube_commands import TEMPLATES, pick_sentences
    from so101_smolvla_sam3.demo_view import EXAMPLE_COMMANDS, DemoView

    # One example per cube, each a sentence the cube test measures typed and spoken, and none of
    # the wording the recorded voice is answered "none" for.
    cube_of = dict(pick_sentences())
    assert sorted(cube_of[sentence] for sentence in EXAMPLE_COMMANDS) == sorted(BIN_CUBE_COLORS)
    assert TEMPLATES[-1].startswith("next, ")
    assert not {TEMPLATES[-1].format(colour=colour) for colour in BIN_CUBE_COLORS} & set(EXAMPLE_COMMANDS)

    scene, gemma, session = _session()
    view = DemoView(session)
    try:
        page = view.html()
        last_control = page.index(">new layout</button>")
        assert page.index("<img ") < page.index("<input ") < last_control
        for sentence in EXAMPLE_COMMANDS:
            assert page.index(f"&ldquo;{sentence}&rdquo;") > last_control
        assert page.index("Name one cube per command: red, green or blue.") > last_control
    finally:
        view.close()
        session.close()


def test_a_second_view_of_a_session_takes_over_the_drawing_and_keeps_the_page():
    """The notebook's live cell run again: one picture goes on, at the same address."""
    from so101_smolvla_sam3.demo_view import DemoView

    _, _, session = _session()
    first = DemoView(session, fps=50.0).show()
    second = DemoView(session, fps=50.0)
    try:
        address = first.page.base
        second.show()
        assert second.page is first.page and second.page.base == address and session.view is second
        assert not first._thread.is_alive()  # the first view draws no more
        response, next_frame = _stream(second.page)
        assert next_frame() == second.page.frame
        second.drawn.clear()
        session.say("a note")
        assert second.drawn.wait(10)
        assert next_frame() == second.page.frame  # the second view's draw, on the page both use
        response.close()
    finally:
        second.close()
        session.close()


@pytest.mark.parametrize("first_error, listeners", [(None, 1), ("no such device", 2)])
def test_listening_asked_for_again_opens_no_second_microphone(monkeypatch, first_error, listeners):
    """The live cell run again while the microphone is open starts no second listener (every sentence
    would go to Gemma twice); after a listener that could not open, asking again does try again."""
    import so101_smolvla_sam3.voice.microphone as microphone
    from so101_smolvla_sam3.demo import DemoStack

    started = []

    class Listener:
        def __init__(self, client, device=None, browser=False) -> None:
            self.opened, self.error = threading.Event(), None
            self.sound = microphone.MachineMicrophone(16000, 320)  # never opened here

        def start(self, **callbacks):
            started.append(sorted(callbacks))
            self.error = first_error if len(started) == 1 else None
            self.opened.set()
            return self

        def stop(self) -> None:
            stopped.append(True)

    stopped = []
    monkeypatch.setattr(microphone, "Listener", Listener)
    _, _, session = _session()
    stack = DemoStack()
    stack.session, stack.client = session, object()
    try:
        assert stack.listen() is (first_error is None)
        if first_error is not None:
            assert stopped == [True]
        assert stack.listen() is True
        assert len(started) == listeners
    finally:
        session.close()


def test_the_view_draws_voice_updates_without_spawning_watchdog_timer_threads():
    """Repeated microphone-level redraws must not spawn per-frame Timer threads."""
    from so101_smolvla_sam3.demo_view import DemoView

    _, _, session = _session()
    view = DemoView(session, fps=100.0)
    try:
        view.show()
        before = threading.active_count()
        for _ in range(10):
            view.drawn.clear()
            session.on_level(0.5, True)
            assert view.drawn.wait(5)
        after = threading.active_count()
        assert after <= before
        assert not any(isinstance(t, threading.Timer) for t in threading.enumerate())
    finally:
        view.close()
        session.close()


STOPPED_LINES = [
    "live view and the browser's microphone: stopped",
    "microphone listener: stopped",
    "demo session (the picks, the picture's server): stopped",
    "SAM 3 worker: stopped",
    "SAPIEN scene: stopped",
    "Gemma client: stopped",
    "Gemma server: stopped",
]


def _stack_of(session, ended, broken=()):
    """A stack whose Gemma, SAM 3, scene and listener are stand-ins that record their end in ``ended``;
    the ones named in ``broken`` raise when they are stopped. The session is the real one."""
    from so101_smolvla_sam3.demo import DemoStack

    class Part:
        def __init__(self, name: str) -> None:
            self.name = name

        def end(self) -> None:
            if self.name in broken:
                raise RuntimeError(f"{self.name} refuses")
            ended.append(self.name)

        close = stop = end

    stack = DemoStack()
    stack.session = session
    stack.listener, stack.sam3, stack.env, stack.client, stack.server = (
        Part(name) for name in ("listener", "sam3", "env", "client", "server")
    )
    return stack


def test_closing_the_stack_stops_every_part_says_so_for_each_and_a_second_close_finds_nothing_running():
    """What ``DemoStack.close`` says, and what a new start prints for the demo before it: one line per part,
    in the order they stop."""
    from so101_smolvla_sam3.demo_view import DemoView

    _, _, session = _session()
    ended, said = [], []
    stack = _stack_of(session, ended)
    view = DemoView(session, fps=50.0).show()
    stack.close(said.append)
    assert said == STOPPED_LINES
    assert ended == ["listener", "sam3", "env", "client", "server"]
    assert view._closing.is_set() and not view._thread.is_alive() and not session._worker.is_alive()
    with pytest.raises(urllib.error.URLError):  # the session's page is closed with it
        urllib.request.urlopen(view.page.base + "/picture", timeout=10)
    assert stack.session is stack.listener is stack.sam3 is stack.env is stack.client is stack.server is None
    # Run again, as the cell can be: nothing runs, nothing fails, and every line says so.
    said.clear()
    stack.close(said.append)
    assert said == [line.rsplit(":", 1)[0] + ": not running" for line in STOPPED_LINES]
    assert ended == ["listener", "sam3", "env", "client", "server"]


def test_a_part_that_does_not_stop_is_named_the_others_are_stopped_all_the_same_and_a_second_close_tries_it_again():
    _, _, session = _session()
    ended, said = [], []
    broken = {"sam3"}
    stack = _stack_of(session, ended, broken)
    with pytest.raises(RuntimeError, match="^not stopped: SAM 3 worker$"):
        stack.close(said.append)
    expected = list(STOPPED_LINES)
    expected[0] = "live view and the browser's microphone: not running"  # no view was shown
    expected[3] = "SAM 3 worker: NOT stopped (sam3 refuses)"
    assert said == expected
    assert ended == ["listener", "env", "client", "server"]  # everything after the failure was tried
    assert stack.sam3 is not None and stack.env is stack.client is stack.server is stack.listener is stack.session is None
    broken.clear()  # whatever held it is over
    said.clear()
    stack.close(said.append)
    assert [line for line in said if "SAM 3" in line] == ["SAM 3 worker: stopped"]
    assert ended[-1] == "sam3" and stack.sam3 is None


def test_a_session_whose_worker_does_not_end_says_so_and_ends_when_asked_again():
    """A pick or a Gemma request that outlasts the close: the session is not ended, and the close says it."""
    _, gemma, session = _session()
    try:
        gemma.hold.clear()  # the worker is held inside a typed request
        session.submit("put the green cube in the bin")
        assert gemma.entered.wait(10)
        with pytest.raises(RuntimeError, match="still running 0.2 s after the close"):
            session.close(timeout_s=0.2)
        assert session._worker.is_alive()
    finally:
        gemma.hold.set()
        session.close()
    assert not session._worker.is_alive()
