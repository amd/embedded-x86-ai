"""notebooks/pick_place_demo.ipynb, run the way a person runs it: its kernel, the real Gemma, SAM 3 and SAPIEN.

Every cell runs in a row, as "Run All" runs them. The test's first cell then types the session's first command
and checks that the warm-up of the start worked (below); the start cell and the live cell run once more, as a
person runs "Run All" a second time in the same kernel; two more cells of the test follow. The notebook has
no cell that stops anything (the section "3. Stop the Demo" is gone since 2026-12-17: a last cell that stops
the demo ended the demo of every person who ran all cells, 2026-11-23 and again 2026-12-17, with "stopped, run
the live cell again" in the picture), so the demo is running when the test's cells run.
Section 1 has to bring up every part. Its second run has to end the first demo first, and say what stopped
(``DemoStack.begin``). Section 2 has to open the microphone: this machine has one, so a microphone that does
not open fails the test. The warm-up check: the command's first outline and first plan each took less than
half of what the warm-up's run of that model took (on the first start only: in a kernel that starts the demo
again, SmolVLA's libraries are warm already). After the second start the test's next cell checks the
microphone in the running demo: frames keep reaching the session, the picture keeps being drawn on them, the
panel says it is listening, no read overflowed, and Gemma's server still answers. Its last cell says which
processes are the demo's. The
kernel is then shut down by nbconvert, with nothing that stops the demo, and the test awaits the end of
Gemma's server, the SAM 3 worker and the simulator's worker, each on its own (``process_lifetime``). (Until
2026-11-23 the notebook also ran one typed command and
a new layout from cells, its sections 4 and 5; the user had them removed, so a command now goes through the
live cell's text box or the microphone only. Until 2026-12-01 a section "2. Compute placement" stood between
the start and the live cell; its table repeated the README's, and the sections after it moved up by one.) Skipped while Gemma, the SAM 3 environment or the SAPIEN twin is
not set up; anything else that goes wrong fails. Needs a display for the utilization window, a microphone and
nothing answering on the Gemma port. Jupyter's data and settings go to a temporary directory, as in the
launcher's tests. The utilization window is shown by the start cell and ends with the kernel: after the kernel's end
this test checks that no window of the demo is left on the display.

That test runs the notebook on the machine itself: on a display, without a browser, and it reads the picture
from inside the kernel. On 2026-12-16 the notebook failed twice for a person at another computer, while that
test passed: JupyterLab was started with notebooks/run_notebooks.sh in a terminal of an editor connected over
SSH, so its kernel had no display (the start cell raised where it opens the utilization table), and the
browser reached the machine through JupyterLab's port only (the live view showed "The picture is not being
served"). The second test runs the notebook that way: the launcher's JupyterLab without a display, the cells
run over its port as JupyterLab runs them, and the picture and a typed command asked on that port only, at
the address the cell's output names for a JupyterLab page. At the end the test kills the kernel (SIGKILL: it
runs nothing, no ``finally`` and no ``atexit``) and awaits the end of each part of the demo, which only the
operating system can end then.

The same day the person's spoken command was not heard: the kernel had opened its own machine's microphone.
The second test therefore also speaks a command the way that person's browser sends its microphone since
(the live view's output, ``demo_view._microphone``): the suite's recorded voice, in frames of 20 ms at the
pace of their sample clock, on a WebSocket to JupyterLab's port. Gemma has to hear it and the arm has to
put that cube into the bin. The browser itself is not in this test: that it captures and sends is
``test_demo_view_in_firefox`` and ``test_demo_view_in_chromium``.

The third test has the browser in it, with the real models: the notebook runs as in the second test, and
then a browser on this machine draws the live cell's output in JupyterLab's page, with nothing pressed,
and the recorded voice's sentence is played into a sound device of 48 kHz that the browser captures
(``sound_device``, as in ``test_browser_microphone_device``, which has a stand-in for Gemma). So Gemma
hears what the browser made of the sound, after its echo cancellation, noise suppression and gain control,
resampled by the browser to 16 kHz. The sentence is "pick up the <colour> cube", once for each of the
three cubes, each on the layout of the start, and the cube it names has to end in the bin: on 2026-12-16
a person said "pick up the green cube" three times and the arm picked the blue cube, then none, then the
green one, while the test spoke one sentence, for the green cube. One case for each cube in Chromium and
in Firefox, six cases on one start of the demo. Skipped without the sound server's programs, and each
case without its browser. The voice is the suite's recorded one: a person's voice is in no test.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import signal
import subprocess
import uuid
from pathlib import Path
from urllib.parse import quote

import pytest

import chromium
import sound_device
from limits import BROWSER_S, PROCESS_S, end
from notebook_helpers import _code_after, _errors, _gemma_answers, _printed
from so101_smolvla_sam3.demo import HOW_TO_SPEAK, LISTENING
from so101_smolvla_sam3.demo_console import FRAME_SHAPE
from so101_smolvla_sam3.demo_page import PIXEL, RELAY_ROUTE
from so101_smolvla_sam3.bin_layouts import BIN_CUBE_COLORS
from so101_smolvla_sam3.cube_commands import TEMPLATES
from so101_smolvla_sam3.demo_view import EXAMPLE_COMMANDS, MICROPHONE_ON
from so101_smolvla_sam3.models import load_models
from so101_smolvla_sam3.sapien_config import SAPIEN_PYTHON, SAPIEN_SOURCE
from so101_smolvla_sam3.utilization_meters import close_meters, running_facts
from so101_smolvla_sam3.voice.commands import voice_ready
from so101_smolvla_sam3.voice.speech import SyntheticVoice
from spoken_track import Speaker, monologue
from test_browser_microphone_device import _chromium, _firefox
from test_demo import STOPPED_LINES
from test_demo_page_relay import RATE, SAMPLES, SOUND, Kernel, _next_frame, jupyterlab
from test_demo_view_in_firefox import DRAW, HAD_A_KEY_OR_CLICK, MICROPHONE, STATE
from test_notebooks_launcher import KERNEL, LAUNCHER, NOTEBOOKS, VENV, WORKSHOP, _environment
from test_process_lifetime import ended_within, kill_quietly

NOTEBOOK = NOTEBOOKS / "pick_place_demo.ipynb"
RUN_LIMIT_S = 900  # the stack loads (about 1 min), the live picture, the closes

SETTINGS = load_models()["outlines"]  # the SAM 3 section of configs/models.toml
SAM3_READY = (WORKSHOP / ".venv-sam3" / "bin" / "python").is_file() and (
    Path(os.path.expanduser(SETTINGS["compiled_dir"])) / "ARTIFACT_MANIFEST.json"
).is_file()
VOICE_READY, VOICE_REASON = voice_ready()

pytestmark = [
    pytest.mark.skipif(
        not SAPIEN_PYTHON.is_file() or not (SAPIEN_SOURCE / ".git").is_dir(),
        reason="run scripts/setup_sapien_env.sh to install the real SAPIEN backend",
    ),
    pytest.mark.skipif(not SAM3_READY, reason="run scripts/setup_sam3_env.sh and build the reference's model files"),
    pytest.mark.skipif(not VOICE_READY, reason=f"voice: {VOICE_REASON}"),
]


# The test's first cell, run after every cell of the notebook: the microphone in the running demo. Each wait
# is one bounded wait for the view's own event that it has drawn; at rest the microphone's frames are the
# only thing that makes it draw.
MICROPHONE_CHECK = '''
import json, time, urllib.request
from so101_smolvla_sam3.demo_console import voice_state
def _first_picture():
    # What a page gets that connects to the demo's picture now: the notebook's own output, and a
    # second one for a page that draws the output later, as JupyterLab's page loaded again (one bounded read each).
    with urllib.request.urlopen(view.page.base + "/picture", timeout=10) as stream:
        # The stream begins with the line that separates two parts and a part's head; the picture is
        # what stands before the next such line.
        assert [stream.readline() for _ in range(3)] == [b"--frame\\r\\n", b"Content-Type: image/jpeg\\r\\n", b"\\r\\n"]
        picture = b""
        while (line := stream.readline()) != b"--frame\\r\\n":
            assert line, "the stream ended within a frame"
            picture += line
        return picture[:-2]
_pictures = [_first_picture(), _first_picture()]
_listener, _session = stack.listener, stack.session
_frame_before, _drawn_before, _draws = _session.voice.time, view.frames, 0
for _ in range(10):
    view.drawn.clear()
    if not view.drawn.wait(5):
        break
    _draws += 1
_voice = _session.voice
print("MICROPHONE " + json.dumps({
    "opened": _listener.opened.is_set(), "error": _listener.error, "overflows": _listener.overflows,
    "threads_alive": [thread.is_alive() for thread in _listener._threads],
    "available": _voice.available, "panel": voice_state(_voice, time.monotonic())[0],
    "draws_awaited": _draws, "frames_drawn": view.frames - _drawn_before,
    "a_later_frame_arrived": _voice.time > _frame_before,
    "gemma_answers": stack.server.answers(),
    "pages_given_the_picture": [picture[:2] == b"\\xff\\xd8" and len(picture) > 10000 for picture in _pictures],
    "listening_again": stack.listen(), "the_same_listener": stack.listener is _listener,
}))
'''
# The test's second cell: the first command of the session, typed as into the text box, run to its end
# (one bounded wait for the session's own event that it is idle). What the warm-up of the start took and
# what the command's first plan took are the stack's and the pick loop's own figures.
FIRST_COMMAND = '''
import json
stack.session.submit("put the red cube in the bin")
_ended = stack.session.wait_idle(300)
_record = stack.scene.record
print("WARMUP " + json.dumps({
    "command_ended": _ended,
    "cube": stack.session.results[-1]["cube"] if stack.session.results else None,
    "warm_up_outline_s": stack.warmed["sam3"], "warm_up_plan_s": stack.warmed["smolvla"],
    "first_command_outline_s": sum(camera["seconds"] for camera in _record.sam3_found[0].values()),
    "first_command_plan_s": _record.plan_seconds[0],
    "plans_of_the_command": len(_record.plan_seconds),
}))
'''
# The test's third cell, and what the other tests ask a kernel at their end: which processes are the demo's
# (the parts the operating system has to end with the kernel), and which is the kernel itself.
PARTS = '''
import json, os
print("PARTS " + json.dumps({"kernel": os.getpid(), "parts": {
    "Gemma server": stack.server.pid, "SAM 3 worker": stack.sam3.pid, "SAPIEN scene": stack.env.pid}}))
'''


def _parts_of(printed: str) -> dict:
    return json.loads(printed.split("PARTS ", 1)[1])


def _every_part_ends(parts: dict) -> None:
    """One wait for the end of each part, on its own (``ended_within``: a descriptor that becomes readable
    when the process ends), bounded by ``PROCESS_S``. A part that did not end is killed, so that it does not
    outlive the test, and the test fails naming it."""
    alive = [name for name, pid in parts.items() if not ended_within(pid, PROCESS_S)]
    for name in alive:
        kill_quietly(parts[name])
    assert not alive, f"still running {PROCESS_S:g} s after the kernel ended: {alive}"


def test_run_all_leaves_the_demo_running_a_second_run_ends_the_first_demo_and_the_kernels_end_ends_the_second(tmp_path):
    assert os.environ.get("DISPLAY"), "the utilization window needs a display"
    assert not _gemma_answers(), "something already answers on the Gemma port; stop it before this test"
    env = _environment(tmp_path)
    # The kernel as a person's kernel runs: without pytest's variable. With it in its environment the
    # kernel does not show what its child processes write (ipykernel/iostream.py: "Pytest set its own
    # capture. Don't redirect from within pytest"), and the SAM 3 worker, its launcher and the simulator
    # worker are child processes: their lines, and anything they write to standard error, were missing
    # from the cell this test reads (2026-11-24).
    env.pop("PYTEST_CURRENT_TEST", None)
    subprocess.run([str(LAUNCHER), "--kernel-only"], env=env, check=True, timeout=120)

    # After the notebook's cells: its start cell and its live cell once more (a person who runs all cells a
    # second time in the same kernel), then the test's three cells. The notebook has no cell that stops the demo.
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    template = next(c for c in notebook["cells"] if c["cell_type"] == "code")
    assert "".join(template["source"]).count("DemoStack(") == 1  # the template is the start cell
    first_run = len(notebook["cells"])
    def test_cell(source: str) -> dict:
        cell = copy.deepcopy(template)
        cell["source"] = source
        return cell

    again = [copy.deepcopy(template), copy.deepcopy(_code_after(notebook["cells"], "## 2."))]
    # The first command comes before the second start: the warm-up it checks is the cold process's. In a kernel
    # that starts the demo a second time SmolVLA's libraries are warm already (the second start's own warm-up
    # plan took 0.16 s, the first command's plan 0.19 s, 2026-12-17), so there it shows nothing.
    ordered = [test_cell(FIRST_COMMAND), *again, test_cell(MICROPHONE_CHECK), test_cell(PARTS)]
    for cell in ordered:
        cell.update(metadata={}, outputs=[], execution_count=None)
        if "id" in cell:
            cell["id"] = uuid.uuid4().hex[:8]
    notebook["cells"] += ordered

    out = tmp_path / "executed.ipynb"
    ran = subprocess.run(
        [str(VENV / "bin" / "jupyter"), "nbconvert", "--to", "notebook", "--execute",
         f"--ExecutePreprocessor.kernel_name={KERNEL}", f"--ExecutePreprocessor.timeout={RUN_LIMIT_S}",
         "--output", out.stem, "--output-dir", str(out.parent), "--stdin"],
        env=env, cwd=NOTEBOOKS, input=json.dumps(notebook), capture_output=True, text=True,
        timeout=RUN_LIMIT_S + 60,
    )
    executed = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"cells": []}
    parts = _parts_of(_printed(executed["cells"][-1])) if executed["cells"] and "PARTS " in _printed(executed["cells"][-1]) else None
    try:
        assert ran.returncode == 0, ran.stdout + ran.stderr
        cells = executed["cells"]
        for cell in cells:
            if cell["cell_type"] == "code":
                assert not _errors(cell), "".join(cell["source"])
    finally:
        if parts is not None:
            # Nothing in the notebook stopped the demo: the kernel's end (nbconvert shuts it down after the last
            # cell) is what ends Gemma's server, the SAM 3 worker and the simulator's worker.
            _every_part_ends(parts["parts"])
        # The utilization window ends with its kernel (the start cell's output shows it was opened, asserted
        # below). Its end is an event: the window's process descriptor, bounded like the other parts' ends.
        window = running_facts()
        window_left_open = window is not None and "pid" in window and not ended_within(int(window["pid"]), PROCESS_S)
        if window_left_open:
            close_meters()  # the test leaves no window on the display, whatever it found
    assert not window_left_open, "the utilization window outlived the notebook's kernel"
    assert not _gemma_answers(), "the notebook left its Gemma server running"

    start_cell = _code_after(cells, "## 1.")
    started = _printed(start_cell)
    for part in ("Gemma 4 server at", "Gemma 4 warmed up", "SAM 3 worker ready", "SmolVLA", "SAPIEN scene, layout seed 0",
                 "SAM 3 warmed up with one outline of both cameras", "SmolVLA with one plan",
                 "utilization and power table on display"):  # this test has a display: the table has to be shown
        assert part in started, started
    # The start says nothing on standard error: a notebook shows that as if something had gone wrong.
    # Until 2026-11-23 it held uv's line about its environment, two deprecation notices of libraries, the
    # simulator's warning about a CUDA device it was never going to get (twice) and progress bars.
    on_standard_error = "".join(
        "".join(output["text"]) for output in start_cell["outputs"]
        if output["output_type"] == "stream" and output["name"] == "stderr"
    )
    assert on_standard_error == "", on_standard_error
    # The weights' loading is said in plain lines: SmolVLA's language model, and SAM 3 once per camera.
    assert started.count("Loading weights: ") == 3, started
    live_cell = _code_after(cells, "## 2.")
    live = _printed(live_cell)
    # This kernel is not one of the notebooks' server: it listens to this machine's microphone, which has to open.
    assert HOW_TO_SPEAK[""] in live, live
    # This kernel was not started by VS Code or Cursor (tests/conftest.py takes their variables out of the
    # environment), so what the live cell shows is an ordinary output that points at the demo's own page,
    # and no cell shows a notebook widget. tests/test_demo_view_in_an_editors_kernel.py has the editor's kernel.
    shown = "".join(
        "".join(output["data"].get("text/html", "")) for output in live_cell["outputs"]
        if output["output_type"] == "display_data"
    )
    assert '<img src="http://127.0.0.1:' in shown and '/picture"' in shown, shown
    assert not any(
        "application/vnd.jupyter.widget-view+json" in output.get("data", {})
        for cell in cells for output in cell.get("outputs", [])
    )
    # The second run of the start cell ended the first demo and said what stopped, before anything started.
    # The lines of the worker programs, which the first demo's SAM 3 worker writes into the cell while it
    # ends, stand between them: so the lines are asserted in their order, not as the first lines.
    second_start = _printed(cells[first_run + 1]).splitlines()
    assert not any("left over" in line or "NOT ended" in line or "NOT stopped" in line for line in second_start), second_start
    new_demo = next((line for line in second_start if "Gemma 4 server at" in line), None)
    said = ["ending the demo that this kernel started before:", *STOPPED_LINES, new_demo]
    assert all(line in second_start for line in said), (said, second_start)
    at = [second_start.index(line) for line in said]
    assert at == sorted(at), f"the earlier demo is stopped before the new one starts: {said} at {at}"
    for part in ("SAM 3 worker ready", "SAPIEN scene, layout seed 0", "SmolVLA with one plan"):
        assert any(part in line for line in second_start), (part, second_start)
    # No second microphone and no second window: the live cell run again shows the new demo.
    assert HOW_TO_SPEAK[""] in _printed(cells[first_run + 2])
    commanded, checked = _printed(cells[first_run]), _printed(cells[first_run + 3])
    print(checked.strip())
    print(commanded.strip())
    # The warm-up worked: the slow first run of SAM 3 and of SmolVLA was the start's, not the first
    # command's. Each model's first run in a command took less than half of what its warm-up run took
    # (measured 2026-11-23: 0.4 s against 6.8 s for SAM 3's two pictures, 0.2 s against 1.3 s for the plan).
    warm = json.loads(commanded.split("WARMUP ", 1)[1])
    assert warm["command_ended"] and warm["cube"] == "red", warm
    assert warm["plans_of_the_command"] >= 1, warm
    assert 0.0 < warm["first_command_outline_s"] < 0.5 * warm["warm_up_outline_s"], warm
    assert 0.0 < warm["first_command_plan_s"] < 0.5 * warm["warm_up_plan_s"], warm
    microphone = json.loads(checked.split("MICROPHONE ", 1)[1])
    assert microphone["opened"] and microphone["error"] is None, microphone
    assert microphone["threads_alive"] == [True, True], microphone
    # Frames keep coming and reach the picture: the panel is live, not a first frame left standing.
    assert microphone["available"] and microphone["a_later_frame_arrived"], microphone
    assert microphone["draws_awaited"] == 10 and microphone["frames_drawn"] >= 10, microphone
    assert microphone["panel"] in ("listening", "hearing you", "asking Gemma..."), microphone
    assert microphone["overflows"] == 0, microphone
    assert microphone["gemma_answers"], microphone
    # The picture reaches a page that connects, and a second one (a page that draws the output later).
    assert microphone["pages_given_the_picture"] == [True, True], microphone
    # The live cell run again opens no second microphone.
    assert microphone["listening_again"] is True and microphone["the_same_listener"] is True, microphone
    # Three processes of their own, none of them the kernel: what the kernel's end has to end.
    assert len(set(parts["parts"].values())) == 3 and parts["kernel"] not in parts["parts"].values(), parts


# What the second test asks the kernel after the typed command: the session's own event that it is idle
# (one bounded wait), and which cube the command was for.
COMMAND_ENDED = '''
import json
_ended = stack.session.wait_idle(300)
print("COMMAND " + json.dumps({
    "ended": _ended, "cube": stack.session.results[-1]["cube"] if stack.session.results else None,
    "said": [text for text, kind in stack.session.transcript if kind == "you"],
}))
'''

# The command the second test speaks, after the typed one for the red cube: the first of the commands the
# live view prints as examples, for the green cube.
SPOKEN = EXAMPLE_COMMANDS[0]
# What the second test asks the kernel before it speaks: how many commands have ended.
RESULTS = 'print("RESULTS %d" % len(stack.session.results))'
# And after it has spoken, while the browser's sound still comes: the session's own wait for one more
# command's end (one bounded wait; the session is asked for a spoken command when Gemma has heard it, a
# time this test does not know), then which cube it was for, what Gemma heard, and whose microphone the
# session reads.
SPOKEN_ENDED = '''
import json
_ended = stack.session.wait_results(%d, 300)
print("SPOKEN " + json.dumps({
    "ended": _ended, "cube": stack.session.results[-1]["cube"] if stack.session.results else None,
    "in_bin_at_end": stack.session.results[-1]["in_bin_at_end"] if stack.session.results else None,
    "said": [text for text, kind in stack.session.transcript if kind == "you"],
    "notes": [text for text, kind in stack.session.transcript if kind == "note"],
    "source": stack.session.voice.source, "error": stack.listener.error,
}))
'''


def test_from_another_computer_the_cells_run_without_a_display_and_the_live_view_is_reached_on_jupyterlabs_port(tmp_path):
    assert not _gemma_answers(), "something already answers on the Gemma port; stop it before this test"
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]

    def source(heading: str) -> str:
        return "".join(_code_after(cells, heading)["source"])

    # The launcher as in a terminal over SSH: no display. Without pytest's variable, as in the first test.
    with jupyterlab(tmp_path, without=("DISPLAY", "WAYLAND_DISPLAY", "PYTEST_CURRENT_TEST")) as server:
        kernel = Kernel(server, notebook=NOTEBOOK.name, timeout_s=RUN_LIMIT_S)
        try:
            started = kernel.run(source("## 1."))
            assert started["error"] is None, started["error"]
            for part in ("Gemma 4 server at", "SAM 3 worker ready", "SAPIEN scene, layout seed 0", "SmolVLA with one plan",
                         "no utilization and power table: this kernel has no display"):
                assert part in started["printed"], started["printed"]
            assert "utilization and power table on display" not in started["printed"], started["printed"]

            live = kernel.run(source("## 2."))
            assert live["error"] is None, live["error"]
            # The output names, for a JupyterLab page, the page's address on JupyterLab's own server.
            relayed = re.search(r"baseUrl\+'(%s/\d+/[\w-]+)'" % RELAY_ROUTE, live["html"])
            assert relayed, live["html"]
            page = f"{server.base}/{relayed.group(1)}"
            with server.get(page + "/picture") as stream:  # what the browser's picture asks
                picture = _next_frame(stream)
            assert picture[:2] == b"\xff\xd8" and len(picture) > 10000, len(picture)

            # A command typed into the text box, as the output sends it.
            with server.get(page + "/do?action=command&text=" + quote("put the red cube in the bin") + "&n=1") as answer:
                assert answer.read() == PIXEL
            ended = kernel.run(COMMAND_ENDED)
            assert ended["error"] is None, ended["error"]
            command = json.loads(ended["printed"].split("COMMAND ", 1)[1])
            assert command["ended"] and command["cube"] == "red", command
            print(ended["printed"].strip())

            # A command spoken at the other computer, as the live view's output sends that browser's
            # microphone: on a WebSocket to JupyterLab's port, in the recorded voice.
            before = int(kernel.run(RESULTS)["printed"].split("RESULTS ", 1)[1])
            pcm, _ = monologue(SyntheticVoice(), [SPOKEN], RATE)
            browser = server.socket(f"{page}/{SOUND}")
            speaker = Speaker(browser.send_binary, pcm, RATE, SAMPLES)
            try:
                ended = kernel.run(SPOKEN_ENDED % (before + 1))
            finally:
                speaker.stop()
                browser.close()
            assert ended["error"] is None, ended["error"]
            assert speaker.error is None, speaker.error  # the server took the sound to the end
            spoken = json.loads(ended["printed"].split("SPOKEN ", 1)[1])
            assert spoken["ended"] and spoken["cube"] == "green" and spoken["in_bin_at_end"], spoken
            # Read from the browser's sound, not from this machine's microphone; the live cell had printed
            # how to turn the browser's microphone on, and the picture's transcript had said it.
            assert spoken["source"] == "browser" and spoken["error"] is None, spoken
            assert HOW_TO_SPEAK["browser"] in live["printed"], live["printed"]
            assert LISTENING["browser"] in spoken["notes"], spoken
            print(ended["printed"].strip(), f"({speaker.frames} frames of 20 ms sent)")

            # The kernel is killed (SIGKILL: no ``finally``, no ``atexit``), as a closed editor window or a
            # restart that has run out of patience kills it. Only the operating system can end the demo's parts
            # then: the Gemma server by its parent-death signal, the SAM 3 worker and the simulator's worker
            # by the end of the stream from their starter.
            asked = kernel.run(PARTS)
            assert asked["error"] is None, asked["error"]
            ids = _parts_of(asked["printed"])
            os.kill(ids["kernel"], signal.SIGKILL)
            _every_part_ends(ids["parts"])
            assert not _gemma_answers(), "the notebook left its Gemma server running"
        finally:
            # Whatever failed above: the kernel ends, and with it what it started.
            kernel.close()


# What the third test asks the kernel before a browser speaks. The scene is put back to the layout of the
# start (one bounded wait for the session's own event that it is idle), so that each browser's command meets
# the same three cubes. And the session's answer to a browser that asks to send its sound is told to the
# test, as an event: the page's connection is open before the demo's page has been asked for a sender.
BEFORE_A_BROWSER_SPEAKS = '''
import json, threading
_take, _taken = stack.session.hear_browser, threading.Event()
def _hear_browser(rate, samples):
    _sender = _take(rate, samples)
    if _sender is not None:
        _taken.set()
    return _sender
stack.session.hear_browser = _hear_browser
stack.session.new_layout(0)
print("LAYOUT " + json.dumps({
    "ended": stack.session.wait_idle(120), "seed": stack.session.seed, "results": len(stack.session.results),
}))
'''
# After the output was drawn: one bounded wait for that event, the browser's sender taken.
A_BROWSER_SENDS = '''
print("SENDS " + json.dumps({"taken": _taken.wait(%d)}))
stack.session.hear_browser = _take
'''
# While the sentence is played into the browser's microphone: the session's own wait for one more command's
# end (one bounded wait), then which cube it was for and what Gemma heard. 120 s: the two commands of the
# second test, typed and spoken, ended within the 128 s of its whole run of 2026-12-16, the start included.
A_BROWSER_WAS_HEARD = '''
_ended = stack.session.wait_results(%d, 120)
_last = stack.session.results[-1] if _ended else {}
print("HEARD " + json.dumps({
    "ended": _ended, "cube": _last.get("cube"), "in_bin_at_end": _last.get("in_bin_at_end"),
    "said": [text for text, kind in stack.session.transcript if kind == "you"],
    "errors": [text for text, kind in stack.session.transcript if kind == "error"],
    "source": stack.session.voice.source, "error": stack.listener.error, "overflows": stack.listener.overflows,
}))
'''


@pytest.fixture(scope="module")
def running_demo(tmp_path_factory):
    """The notebook run as in the second test, in the launcher's JupyterLab without a display, and left
    running for the tests that speak into a browser: the server, the kernel, the live cell's output and
    the address of the demo's page on JupyterLab's port. At the end the server shuts the kernel down, and the
    demo's parts have to end with it: nothing in the notebook stops them."""
    assert not _gemma_answers(), "something already answers on the Gemma port; stop it before this test"
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    ids = None
    with jupyterlab(tmp_path_factory.mktemp("jupyter"), without=("DISPLAY", "WAYLAND_DISPLAY", "PYTEST_CURRENT_TEST")) as server:
        kernel = Kernel(server, notebook=NOTEBOOK.name, timeout_s=RUN_LIMIT_S)
        try:
            ran = {}
            for heading in ("## 1.", "## 2."):
                ran[heading] = kernel.run("".join(_code_after(cells, heading)["source"]))
                assert ran[heading]["error"] is None, ran[heading]["error"]
            live = ran["## 2."]
            assert HOW_TO_SPEAK["browser"] in live["printed"], live["printed"]
            relayed = re.search(r"baseUrl\+'(%s/\d+/[\w-]+)'" % RELAY_ROUTE, live["html"])
            assert relayed, live["html"]
            page = f"{server.base}/{relayed.group(1)}"
            yield server, kernel, live["html"], page
            asked = kernel.run(PARTS)
            assert asked["error"] is None, asked["error"]
            ids = _parts_of(asked["printed"])
        finally:
            # Whatever failed above: the kernel ends, and with it what it started.
            kernel.close()
            if ids is not None:
                _every_part_ends(ids["parts"])
                assert not _gemma_answers(), "the notebook left its Gemma server running"


# The sentence the third test speaks into a browser's microphone, for each of the three cubes: the one a
# person said on 2026-12-16 ("pick up the green cube").
PICK_UP = TEMPLATES[6]
assert PICK_UP.format(colour="green") == "pick up the green cube"
# What the microphone's line under the picture says now, for the message of a failed wait.
LINE = "const [css, done] = arguments; done(document.querySelector(css).textContent);"


@pytest.mark.skipif(sound_device.available() is not None, reason=str(sound_device.available()))
@pytest.mark.parametrize("colour", BIN_CUBE_COLORS)
@pytest.mark.parametrize("start", [
    pytest.param(_chromium, id="chromium", marks=pytest.mark.skipif(chromium.available() is not None, reason=str(chromium.available()))),
    pytest.param(_firefox, id="firefox", marks=pytest.mark.skipif(
        shutil.which("firefox") is None or shutil.which("geckodriver") is None, reason="not installed: firefox and geckodriver")),
])
def test_from_another_computer_each_cube_named_into_a_browsers_microphone_is_the_cube_the_real_gemma_has_picked(running_demo, tmp_path, start, colour):
    server, kernel, html, _ = running_demo
    sentence = PICK_UP.format(colour=colour)

    def asked(code: str, word: str) -> dict:
        ran = kernel.run(code)
        assert ran["error"] is None, ran["error"]
        return json.loads(ran["printed"].split(word + " ", 1)[1])

    browser = player = None
    with sound_device.microphone() as device:
        try:
            browser = start(device)  # skips Firefox's case where it would capture another source than the test's
            layout = asked(BEFORE_A_BROWSER_SPEAKS, "LAYOUT")
            assert layout["ended"] and layout["seed"] == 0, layout
            # The live cell's output in JupyterLab's page, as in the tests of the view. Nothing is pressed.
            browser.open(f"{server.base}/lab?token={server.token}")
            browser.run(DRAW, html, FRAME_SHAPE[1])
            sends = asked(A_BROWSER_SENDS % BROWSER_S, "SENDS")
            assert sends["taken"], f"the demo was asked for no sender; under the picture: {browser.run(LINE, MICROPHONE)!r}"
            # The sentence, spoken into the device the browser captures.
            pcm, _ = monologue(SyntheticVoice(), [sentence], sound_device.RATE, lead_s=1.0, tail_s=4.0)
            player = device.play(pcm, tmp_path / "spoken.wav")
            heard = asked(A_BROWSER_WAS_HEARD % (layout["results"] + 1), "HEARD")
            print("HEARD", repr(sentence), json.dumps(heard))
            assert heard["ended"], f"no command within 120 s of {sentence!r}: {heard}; under the picture: {browser.run(LINE, MICROPHONE)!r}"
            assert heard["cube"] == colour and heard["in_bin_at_end"], (sentence, heard)
            assert heard["source"] == "browser" and heard["error"] is None and not heard["errors"], heard
            # The browser still sends, and the page has had no key and no click.
            assert browser.run(STATE, MICROPHONE, "on") == MICROPHONE_ON
            assert browser.run(HAD_A_KEY_OR_CLICK) is False
        finally:
            if player is not None:
                end(player)
            if browser is not None:
                browser.close()
