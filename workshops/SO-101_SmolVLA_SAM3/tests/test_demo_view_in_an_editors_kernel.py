"""The live view in a kernel that VS Code or Cursor started: notebook widgets, over the kernel's connection.

On 2026-12-17 the live view showed "The picture does not reach this page" in Cursor. Cursor was connected
to the kernel's machine over SSH, the cell's output was the HTML output whose picture points at 127.0.0.1,
and Cursor's notebook page asks that address on the computer its window runs on. The page's server
answered on the kernel's machine; from Cursor the same address was refused. No test had a notebook page
on another computer than the kernel without the notebooks' server between them.

What reaches such a page whatever lies between it and the kernel is the kernel's own connection, on which
notebook widgets talk (``demo_page`` quotes the editor's makers). So these tests stand where the editor's
page stands: each starts a kernel with the variable by which a kernel knows that the editor started it,
runs the notebook's cells there on the stand-in scene, reads what the kernel publishes, and sends what a
page sends when a text is entered or a button pressed. No port of the kernel is asked, and no model runs.

Not covered: that Cursor or VS Code draws these widgets. No editor runs in a test.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
from pathlib import Path

import pytest
from jupyter_client.manager import KernelManager

from limits import EVENT_S, PROCESS_S, Deadline
from so101_smolvla_sam3.demo_page import EDITOR_ENVS, RELAY_ENV, RELAY_ROUTE, by_kernel_connection
from so101_smolvla_sam3.demo_view import EXAMPLE_COMMANDS, DemoView
from test_demo import STOPPED_LINES, _session

WORKSHOP = Path(__file__).resolve().parents[1]
WIDGET = "application/vnd.jupyter.widget-view+json"

# What the notebook's cells do, on the stand-in scene of tests/test_demo.py.
START_CELL = """
import hashlib, json
from so101_smolvla_sam3.demo_console import compose, jpeg
from so101_smolvla_sam3.demo_view import DemoView
from test_demo import _session, _stack_of
scene, gemma, session = _session()
stack = _stack_of(session, [])  # the real session, stand-ins for Gemma's server, SAM 3, the scene and the listener
sha = lambda picture: hashlib.sha256(picture).hexdigest()
"""
LIVE_CELL = "view = DemoView(session, fps=50.0).show()"
# What ends the demo that an earlier start of the notebook left in the same kernel (``DemoStack.begin`` calls
# it): ``DemoStack.close``. No cell of the notebook runs it; the utilization window is not part of it.
STOP_CELL = "stack.close()"


class Page:
    """The notebook page of an editor, as far as the kernel is concerned: it holds what the kernel
    published (``models`` is each widget's state, as the page would draw it) and sends what a page sends."""

    def __init__(self, client) -> None:
        self.client = client
        self.models: dict[str, dict] = {}  # by the widget's id: its state, as the kernel last gave it
        self.shown: list[dict] = []  # what cells showed: each output's data, by its kind
        self.pictures: list[str] = []  # the hash of every picture that arrived, in order
        self.said = ""  # everything the kernel published but pictures, as text: no address is to stand in it

    def _take(self, message: dict) -> None:
        kind, content = message["msg_type"], message["content"]
        self.said += json.dumps(content, default=str)
        if kind == "display_data":
            self.shown.append(content["data"])
        elif kind in ("comm_open", "comm_msg") and "state" in content["data"]:
            state = self.models.setdefault(content["comm_id"], {})
            state.update(content["data"]["state"])
            for path, data in zip(content["data"].get("buffer_paths", []), message["buffers"]):
                state[path[0]] = bytes(data)
                if state.get("_model_name") == "ImageModel" and state[path[0]]:
                    self.pictures.append(hashlib.sha256(state[path[0]]).hexdigest())

    def _next(self, deadline: Deadline) -> dict:
        try:
            message = self.client.get_iopub_msg(timeout=deadline.left())
        except queue.Empty:
            raise deadline.missed() from None
        self._take(message)
        return message

    def run(self, code: str, within_s: float = EVENT_S) -> str:
        """Run a cell to its end and give what it printed. An error in it fails the test."""
        request = self.client.execute(code)
        deadline, printed = Deadline(within_s, f"the cell {code.strip()[:60]!r} to end"), ""
        while True:
            message = self._next(deadline)
            if message["parent_header"].get("msg_id") != request:
                continue
            if message["msg_type"] == "stream":
                printed += message["content"]["text"]
            elif message["msg_type"] == "error":
                raise AssertionError("\n".join(message["content"]["traceback"]))
            elif message["msg_type"] == "status" and message["content"]["execution_state"] == "idle":
                return printed

    def until(self, what: str, holds) -> None:
        """Read what the kernel publishes until ``holds()``: one await for a message the kernel owes."""
        deadline = Deadline(EVENT_S, what)
        while not holds():
            self._next(deadline)

    def one(self, model: str, **state) -> str:
        """The id of the one widget of that kind (and with that state) the kernel has made."""
        found = [
            comm for comm, has in self.models.items()
            if has.get("_model_name") == model and all(has.get(name) == value for name, value in state.items())
        ]
        assert len(found) == 1, (model, state, [has.get("_model_name") for has in self.models.values()])
        return found[0]

    def _sends(self, comm: str, data: dict) -> None:
        session = self.client.session
        session.send(self.client.shell_channel.socket, session.msg("comm_msg", {"comm_id": comm, "data": data}))

    def enters(self, text: str) -> None:
        """A text typed into the text box and Enter: the box's widget sends its new value."""
        self._sends(self.one("TextModel"), {"method": "update", "state": {"value": text}, "buffer_paths": []})

    def presses(self, button: str) -> None:
        """A press of the button of that name: its widget sends a click."""
        self._sends(self.one("ButtonModel", description=button), {"method": "custom", "content": {"event": "click"}})


@pytest.fixture
def page():
    """A kernel as the editor starts it: the workshop's environment, the editor's variable (a kernel
    that Cursor started has VSCODE_CWD), no notebooks' server. In it the notebook's first two cells have
    run, on the stand-in scene."""
    environment = {name: value for name, value in os.environ.items() if name != RELAY_ENV}
    environment |= {"VSCODE_CWD": str(WORKSHOP), "PYTHONPATH": os.pathsep.join([str(WORKSHOP / "src"), str(WORKSHOP / "tests")])}
    manager = KernelManager(kernel_name="python3")
    manager.start_kernel(env=environment, cwd=str(WORKSHOP))
    client = manager.client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=PROCESS_S)
        page = Page(client)
        page.run(START_CELL, PROCESS_S)  # it loads the scene's libraries
        page.run(LIVE_CELL)
        yield page
        page.run("view.close(); session.close()")
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)


def test_the_live_cell_shows_widgets_whose_picture_is_the_demos_and_nothing_that_asks_the_kernels_page(page):
    # The cell's one output is a widget: no HTML, and with it no address of the page on 127.0.0.1, which
    # the editor's page would ask on the computer its window runs on.
    assert [sorted(data) for data in page.shown] == [[WIDGET, "text/plain"]], page.shown
    assert "127.0.0.1" not in page.said and "<img" not in page.said, page.said
    # The same view as the HTML output: the picture, the text box, the one button, the example commands.
    # There is no stop button, and no stop cell either: the demo ends with its kernel.
    page.one("ImageModel"), page.one("TextModel")
    page.one("ButtonModel", description="new layout")
    assert sum(has.get("_model_name") == "ButtonModel" for has in page.models.values()) == 1
    examples = page.models[page.one("HTMLModel")]["value"]
    assert all(sentence in examples for sentence in EXAMPLE_COMMANDS), examples
    # The picture the widget holds is the one the demo drew, a JPEG.
    drawn = page.run("print(sha(view.page.frame))").strip()
    page.until("the picture the demo drew to arrive", lambda: drawn in page.pictures)
    assert page.models[page.one("ImageModel")]["value"][:2] == b"\xff\xd8"


def test_a_command_entered_in_the_box_is_taken_and_the_box_emptied_and_the_button_acts(page):
    box = page.one("TextModel")
    page.enters("put the green cube in the bin")
    done = "assert session.wait_idle(10); print(json.dumps([gemma.asked, scene.targets, scene.seed, session.snapshot.seed]))"
    assert json.loads(page.run(done)) == [["put the green cube in the bin"], ["green"], 4, 4]
    page.until("the box to be emptied", lambda: page.models[box]["value"] == "")

    page.presses("new layout")
    assert json.loads(page.run(done))[2:] == [5, 5]


def test_closing_the_stack_stops_everything_prints_what_stopped_and_shows_nothing_to_press(page):
    """2026-12-17: the "stop everything" button stayed on "stopping everything" and printed nothing. Closing
    the stack (what a new start does to an earlier one) stops the demo: its lines are the output, and the
    widget has no button for it."""
    done = "assert session.wait_idle(10); print(json.dumps([gemma.asked, scene.targets]))"
    page.enters("put the green cube in the bin")
    assert json.loads(page.run(done)) == [["put the green cube in the bin"], ["green"]]
    # Until the stop every picture went to the widget as it was drawn, not the last one alone.
    before, shown = len(page.pictures), len(page.shown)
    assert before > 1, before

    assert page.run(STOP_CELL).splitlines() == STOPPED_LINES
    assert page.shown[shown:] == []  # the cell shows nothing: no widget, nothing to press
    # The view is closed, and the last picture the widget gets is the one that says so.
    stopped = "print(view._closing.is_set(), sha(jpeg(compose(session.snapshot, session.transcript, session.voice, 0.0, stopped=True))))"
    closed, picture = page.run(stopped).split()
    assert closed == "True"
    page.until("the picture that says stopped to arrive", lambda: picture in page.pictures[before:])
    assert page.pictures[-1] == picture
    # A text entered after the stop is not taken; a second close finds nothing running.
    page.enters("put the red cube in the bin")
    assert json.loads(page.run(done))[0] == ["put the green cube in the bin"]
    assert page.run(STOP_CELL).splitlines() == [line.rsplit(":", 1)[0] + ": not running" for line in STOPPED_LINES]


# Which kernels show widgets. The environments are the ones read on 2026-12-17 (names only): of a kernel
# that Cursor started on a machine it was connected to over SSH, of a kernel of an editor on its own
# machine as Plotly and Panel detect it, of a shell in Cursor's terminal (where notebooks/run_notebooks.sh
# and the tests of a person run), and of a kernel of the notebooks' server that was started by a program
# of the editor itself.
@pytest.mark.parametrize(
    ("environment", "widgets"),
    [
        ({"VSCODE_CWD": "/home/someone", "VSCODE_IPC_HOOK_CLI": "/run/user/1001/vscode-ipc.sock"}, True),
        ({"VSCODE_PID": "4242"}, True),
        ({"VSCODE_IPC_HOOK_CLI": "/run/user/1001/vscode-ipc.sock", "TERM_PROGRAM": "vscode"}, False),
        ({}, False),
        ({"VSCODE_CWD": "/home/someone", RELAY_ENV: RELAY_ROUTE}, False),
    ],
    ids=["a kernel of the editor", "a kernel of an editor on its own machine", "the editor's terminal", "no editor",
         "a kernel of the notebooks' server"],
)
def test_which_kernels_show_widgets_and_which_the_html_output(monkeypatch, environment, widgets):
    for name in (*EDITOR_ENVS, RELAY_ENV, "VSCODE_IPC_HOOK_CLI", "TERM_PROGRAM"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert by_kernel_connection() is widgets

    # What the two cells show follows it. Without widgets it is the HTML output, as before: of the
    # page itself, or, in a kernel of the notebooks' server, of that server's relay.
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    _, _, session = _session()
    try:
        view = DemoView(session, fps=50.0).show()
        kinds = [type(output).__name__ for output in shown]
        if widgets:
            assert kinds == ["VBox"] and view.picture is not None, kinds
            assert view.picture.value == view.page.frame
        else:
            assert kinds == ["HTML"] and view.picture is None, kinds
            asks = f"{RELAY_ROUTE}/{view.page.port}/" if RELAY_ENV in environment else f'<img src="{view.page.base}/picture"'
            assert asks in shown[0].data, shown[0].data
        view.close()
    finally:
        session.close()
