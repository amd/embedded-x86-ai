"""notebooks/voice_control_test.ipynb, run the way a person runs it: its registered kernel and the real Gemma server.

Two runs, both with nbconvert of the workshop's own .venv:

1. The notebook file, run by tests/notebook_display_updates.py: the class `jupyter nbconvert
   --execute` runs a notebook with, which also keeps every redraw the kernel sends. It leaves out the cells
   tagged "skip-execution", the two that need a person at the microphone; they have to come out of the run as
   the file holds them, whether that is empty or a person's own saved run. Every other cell has to run without
   an error, and section 5 has to report every typed sentence right. The count for the synthetic voice is
   printed (pytest -rP shows it) and not required: the user's decision of 2026-11-21, because the synthetic
   voice of that time gave two different sounds for one sentence (the recorded voice of 2026-12-14 gives
   one). The table of section 5 has to grow while the cell runs:
   one redraw per sentence, each with one row more than the one before.
2. A short notebook made of the notebook's own cells, run by `jupyter nbconvert --execute`: setup, start of
   Gemma, a second start of the server (has to be refused), a cell that sets MIC to a microphone that does not
   exist, the live-session cell (has to stop with its error), stop of Gemma.

Needed on the machine: the set-up voice path on the backend of configs/models.toml (scripts/setup_voice.sh: the
packages in .venv, then llama-server and the Gemma files in the Hugging Face cache, or FastFlowLM and its
model), the recordings of the synthetic voice (voice_recordings/, files of this repository), and nothing
answering on the Gemma port. A missing piece fails the tests; nothing is
skipped. Jupyter's data and settings go to a temporary directory, as in the launcher's tests, so the user's
own kernels are not touched. The server's log is notebooks/logs/llama-server.log or flm-server.log.
"""
import copy
import json
import re
import subprocess
import urllib.error
import urllib.request
import uuid

import pytest

from so101_smolvla_sam3.voice.server import RUNTIMES
from so101_smolvla_sam3.voice.settings import load_settings
from test_notebooks_launcher import KERNEL, LAUNCHER, NOTEBOOKS, VENV, WORKSHOP, _environment

NOTEBOOK = NOTEBOOKS / "voice_control_test.ipynb"
REDRAW_KEEPER = WORKSHOP / "tests" / "notebook_display_updates.py"
SKIP_TAG = "skip-execution"
# Ends a run that hangs. The whole notebook took 66 s when it was first run (2026-11-21, 60 requests to Gemma).
RUN_LIMIT_S = 600


def _gemma_answers() -> bool:
    """Whether a server answers on the default port of configs/voice.toml, the notebook's."""
    settings = load_settings()
    server, path = settings.server, RUNTIMES[settings.backend].health_path
    try:
        urllib.request.urlopen(f"http://{server['host']}:{server['port']}{path}", timeout=5).close()
    except urllib.error.HTTPError:
        return True  # it answers, with an error status
    except OSError:
        return False
    return True


@pytest.fixture(scope="module")
def jupyter(tmp_path_factory) -> dict:
    """The environment of the runs, with the notebooks' kernel registered by the launcher itself."""
    env = _environment(tmp_path_factory.mktemp("jupyter"))
    subprocess.run([str(LAUNCHER), "--kernel-only"], env=env, check=True, timeout=120)
    return env


def _execute(env: dict, out, source=None, allow_errors: bool = False, redraws=None) -> dict:
    """Run a notebook in the notebooks directory and return it as executed.

    source: the notebook's JSON text, handed to nbconvert on its standard input; without it, the notebook file.
    redraws: a file to write the kernel's redraws to; then the notebook file is run by REDRAW_KEEPER."""
    assert not _gemma_answers(), "something already answers on the Gemma port; stop it before this test"
    tools = VENV / "bin"
    if redraws is not None:
        assert source is None and not allow_errors
        command = [str(tools / "python"), str(REDRAW_KEEPER), KERNEL, str(NOTEBOOK), str(out), str(redraws)]
    else:
        command = [str(tools / "jupyter"), "nbconvert", "--to", "notebook", "--execute",
                   f"--ExecutePreprocessor.kernel_name={KERNEL}", "--output", out.stem, "--output-dir", str(out.parent)]
        command += ["--allow-errors"] if allow_errors else []
        command += ["--stdin"] if source is not None else [str(NOTEBOOK)]
    ran = subprocess.run(command, env=env, cwd=NOTEBOOKS, input=source, capture_output=True, text=True,
                         timeout=RUN_LIMIT_S)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert not _gemma_answers(), "the notebook left its Gemma server running"
    return json.loads(out.read_text(encoding="utf-8"))


def _code_after(cells: list, heading: str) -> dict:
    """The first code cell after the markdown cell whose text starts with the heading."""
    for n, cell in enumerate(cells):
        if cell["cell_type"] == "markdown" and "".join(cell["source"]).startswith(heading):
            return next(c for c in cells[n + 1:] if c["cell_type"] == "code")
    raise AssertionError(f"no section {heading!r} in the notebook")


def _printed(cell: dict) -> str:
    return "".join("".join(o["text"]) for o in cell["outputs"] if o["output_type"] == "stream")


def _errors(cell: dict) -> list:
    return [(o["ename"], o["evalue"]) for o in cell["outputs"] if o["output_type"] == "error"]


def _row_numbers(table: str) -> list:
    """The numbers in the first column of a Markdown table's rows."""
    return [int(n) for n in re.findall(r"^\| (\d+) \|", table, flags=re.M)]


def test_notebook_runs_every_typed_sentence_gives_its_call_and_the_table_grows(jupyter, tmp_path):
    executed = _execute(jupyter, tmp_path / "executed.ipynb", redraws=tmp_path / "redraws.json")
    code = [c for c in executed["cells"] if c["cell_type"] == "code"]
    in_file = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert len(code) == len(in_file)
    left_out, numbers = 0, []
    for cell, before in zip(code, in_file):
        if SKIP_TAG in cell["metadata"].get("tags", []):
            # Not run: the cell comes out as the file holds it. In git that is empty; after a person has run the
            # microphone sections and saved the notebook, it is their own run.
            assert cell == before, "".join(cell["source"])
            left_out += 1
        else:
            assert not _errors(cell), "".join(cell["source"])
            numbers.append(cell["execution_count"])
    assert left_out == 2  # sections 6 and 7, which need a person
    # Every other cell ran, in order, and the two left out took no number.
    assert numbers == list(range(1, len(numbers) + 1))

    table = _printed(_code_after(executed["cells"], "## 5."))
    typed = re.search(r"^typed: (\d+) of (\d+) right", table, flags=re.M)
    spoken = re.search(r"^spoken, synthetic voice: (\d+) of (\d+) right.*$", table, flags=re.M)
    assert typed and spoken, table
    print(typed.group(0))
    print(spoken.group(0))
    assert int(typed.group(2)) >= 30  # the table of section 1
    assert typed.group(1) == typed.group(2), table
    assert _printed(_code_after(executed["cells"], "## 8.")) == "Gemma stopped.\n"

    # The table grows while the cell of section 5 runs: the kernel sends one redraw per sentence, the first with
    # row 1, each later one with one row more, and the last one is the table the notebook keeps.
    section5 = _code_after(executed["cells"], "## 5.")
    position = executed["cells"].index(section5)
    sent = json.loads((tmp_path / "redraws.json").read_text(encoding="utf-8"))
    tables = [redraw["data"]["text/markdown"] for redraw in sent if redraw["cell"] == position]
    sentences = int(typed.group(2))
    assert [_row_numbers(text) for text in tables] == [list(range(1, n + 1)) for n in range(1, sentences + 1)]
    kept, = [o for o in section5["outputs"] if o["output_type"] == "display_data"]
    assert "".join(kept["data"]["text/markdown"]) == tables[-1]
    print(f"table of section 5: {len(tables)} redraws, rows 1 to {sentences}")


def test_live_cell_stops_with_an_error_without_a_microphone_and_a_second_server_is_refused(jupyter, tmp_path):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    setup = next(c for c in cells if c["cell_type"] == "code")
    start, live, stop = (_code_after(cells, heading) for heading in ("## 2.", "## 7.", "## 8."))

    def added(source: str) -> dict:
        cell = copy.deepcopy(stop)
        cell.update(source=source, metadata={}, outputs=[], execution_count=None)
        if "id" in cell:
            cell["id"] = uuid.uuid4().hex[:8]
        return cell

    live = copy.deepcopy(live)
    live["metadata"] = {}  # without the tag that leaves it out
    second_start = added("GemmaServer(LOG_DIR, settings=settings).start()")
    no_microphone = added("MIC = 'no-such-microphone'")  # what a user does to choose another input
    notebook["cells"] = [setup, start, second_start, no_microphone, live, stop]

    executed = _execute(jupyter, tmp_path / "executed.ipynb", source=json.dumps(notebook), allow_errors=True)
    ran_setup, ran_start, ran_second, ran_mic, ran_live, ran_stop = executed["cells"]
    for cell in (ran_setup, ran_start, ran_mic, ran_stop):
        assert not _errors(cell), "".join(cell["source"])
    (name, message), = _errors(ran_second)
    assert name == "SetupFailure" and message.startswith("SETUP FAILURE: something already answers")
    # The message names the process that holds the port: the server the cell before it started.
    assert "It is process " in message and RUNTIMES[load_settings().backend].name in message, message
    (name, message), = _errors(ran_live)
    assert name == "RuntimeError"
    assert message.startswith("The microphone or the voice activity detection could not be opened"), message
    assert "Listening" not in _printed(ran_live)
    assert _printed(ran_stop) == "Gemma stopped.\n"
