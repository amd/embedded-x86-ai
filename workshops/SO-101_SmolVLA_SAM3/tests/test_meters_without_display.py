"""The utilization and power table where the caller's process has no display: the demo goes on without it.

2026-12-16: the demo notebook's start cell ended with open_meters()'s RuntimeError, after every component had
started, in a kernel of an editor connected to the machine over SSH (DISPLAY not set). The other tests run
the notebook with a display.

No model and no window: the real window program is started without DISPLAY and ends before it loads Qt; the
other cases use a stand-in for the launcher. The lock file lies in a temporary directory, so a table that
runs on the machine is not seen.
"""
from __future__ import annotations

import contextlib
import io
import json
import stat
import tempfile
from pathlib import Path

import pytest

from so101_smolvla_sam3.utilization_meters import (
    LOCK_NAME,
    NO_DISPLAY,
    open_meters,
    open_meters_if_display,
    running_facts,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "pick_place_demo.ipynb"
NO_TABLE = "no utilization and power table: this kernel has no display"


@pytest.fixture
def no_display(monkeypatch, tmp_path):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def launchers():
    """A folder where a stand-in launcher can run. /tmp is mounted noexec on some machines (this one), so
    the folder lies under the workshop's .pytest_cache, as in test_process_lifetime.py."""
    cache = Path(__file__).resolve().parents[1] / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        yield Path(folder)


def _launcher(folder: Path, script: str) -> Path:
    path = folder / "launcher.sh"
    path.write_text("#!/usr/bin/env bash\n" + script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_without_a_display_the_real_window_program_says_so_and_the_demo_gets_none(no_display):
    with pytest.raises(RuntimeError, match=NO_DISPLAY):
        open_meters()
    assert open_meters_if_display() is None
    assert running_facts(no_display / LOCK_NAME) is None  # nothing was left running


def test_a_window_program_that_ends_for_another_reason_still_raises(no_display, launchers):
    broken = _launcher(launchers, "echo 'could not connect to display :7'; exit 1\n")
    with pytest.raises(RuntimeError, match="could not connect to display :7"):
        open_meters_if_display(launcher=broken)


def test_a_window_program_that_is_shown_gives_its_facts(no_display, launchers):
    shown = _launcher(launchers, "echo 'shown pid=11 display=:7 window=5 renderer=gpu host=here log=l lock=k'\n")
    facts = open_meters_if_display(launcher=shown)
    assert facts == {"pid": 11, "display": ":7", "window": 5, "renderer": "gpu", "host": "here", "log": "l", "lock": "k"}


def _start_cell_from_the_table_on() -> str:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = "".join(next(cell for cell in cells if cell["cell_type"] == "code")["source"])
    assert "open_meters()" not in source  # the call that raises without a display
    return source[source.index("meters = "):]


def test_the_demo_notebooks_start_cell_says_that_there_is_no_table_and_does_not_fail(no_display):
    """The cell's own lines from the table on, run without a display with the real window program."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(_start_cell_from_the_table_on(), {"open_meters_if_display": open_meters_if_display})
    assert printed.getvalue().startswith(NO_TABLE), printed.getvalue()


def test_the_demo_notebooks_start_cell_names_the_display_when_the_table_is_shown():
    facts = {"display": ":7", "host": "here", "renderer": "gpu"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(_start_cell_from_the_table_on(), {"open_meters_if_display": lambda: facts})
    assert printed.getvalue() == "utilization and power table on display :7 of here (renderer gpu)\n"
