"""The words of notebooks/pick_place_demo.ipynb that other files depend on. No model and no kernel.

- Every mention of the README is a link by relative path (``../README.md#...``) to a section the README has;
  the flow diagram is one of them, a section of its own ("Flow diagram") whose heading stands directly above
  the diagram. A relative path, so that the link names no repository and no branch: until 2026-12-16 it was a
  web address, which named a fork and its branch. In an editor a relative link opens the README as text,
  where the diagram is not drawn; on GitHub it is drawn.
- Its sections are numbered 1, 2 in a row: tests/test_demo_notebook.py finds the cells by those numbers.
- No cell of it tears anything down, so "Run All" leaves the demo running; the notebook says how the demo
  ends (with its kernel) and that section 1 ends what an earlier start left.
- It has one table. The stages in full and the compute placement are the README's tables; until 2026-12-01 the
  notebook repeated both.
- The stages of that table are the README's, by number and name, and the README's flow diagram numbers one box
  for each. The README's table is where a stage is named; the notebook and the diagram follow it.
- Every number of seconds in its section "## Timing" is a figure of TESTING_LEDGER.md, rounded to a tenth, or
  follows from such figures and the code's step counts.
- Section 2 says where the live view prints its example commands, and the command it quotes itself is one
  of them (demo_view.EXAMPLE_COMMANDS).
- Section 2 and the live cell say whose microphone listens, that the live view starts the microphone of a
  browser by itself, and what its line under the picture then reads (demo_view.MICROPHONE_ON). The
  prerequisites and section 2 say, in bold, that VS Code and Cursor hear no microphone of another computer.
- Three words stay apart through the whole notebook: a command is what the user says or types, the robot
  command is what Gemma generates from it, and a pick is the arm's run.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from so101_smolvla_sam3.demo import GIVE_UP_AFTER
from so101_smolvla_sam3.demo_view import EXAMPLE_COMMANDS, MICROPHONE_ON
from so101_smolvla_sam3.pick_place import DEFAULT_STEPS_PER_PICK

WORKSHOP = Path(__file__).resolve().parents[1]
NOTEBOOK = WORKSHOP / "notebooks" / "pick_place_demo.ipynb"
README = WORKSHOP / "README.md"
LEDGER = WORKSHOP / "TESTING_LEDGER.md"
DIAGRAM_SECTION = "### Flow diagram"  # GitHub names its link target flow-diagram
# Per figure of the section "## Timing": the words of the ledger it is taken from, the figure as the ledger
# has it, and the figure as the section states it (the ledger's, rounded to the section's decimals).
LIVE_PICKS = "**11.3 / 11.6 / 11.7 s**"  # job live-picks-232349, 2026-12-15
SAM3_LIVE = "48 outlines in 5.75 s, a mean of 0.12 s per camera"  # the same job
NPU_QUIET = "**1.23 / 1.38 / 1.79**"  # track-3.sh, 2026-12-14
NPU_SECOND_VOICE = "**1.49 / 1.85 / 2.94**"  # the same run
FROM_THE_LEDGER = (
    (LIVE_PICKS, "11.3", "11.3"), (LIVE_PICKS, "11.7", "11.7"),
    (NPU_QUIET, "1.23", "1.2"), (NPU_QUIET, "1.79", "1.8"),
    (NPU_SECOND_VOICE, "1.49", "1.5"), (NPU_SECOND_VOICE, "2.94", "2.9"),
    (SAM3_LIVE, "0.12", "0.12"),
)


def _markdown() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"]


def _targets(readme: str) -> set:
    """What a link into the README can name: the README's own anchors, and its headings as GitHub
    names them (lower case, punctuation dropped, a hyphen for every space)."""
    prose = re.sub(r"```.*?```", "", readme, flags=re.DOTALL)  # a "#" line inside a code block is no heading
    names = set(re.findall(r'<a id="([^"]+)"></a>', prose))
    for heading in re.findall(r"^#{1,6} (.+)$", prose, flags=re.MULTILINE):
        names.add(re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-"))
    return names


def test_every_mention_of_the_readme_is_a_link_to_a_place_the_readme_has_the_flow_diagram_among_them():
    text = "\n".join(_markdown())
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links and all(link.startswith("../README.md#") for link in links), links
    assert "github.com" not in text and "/blob/" not in text  # no repository and no branch is named
    assert text.count("../README.md") == len(links)  # the README is linked, not named as a path beside a link
    readme = README.read_text(encoding="utf-8")
    targets = _targets(readme)
    named = []
    for link in links:
        address, _, name = link.partition("#")
        assert (NOTEBOOK.parent / address).resolve() == README, link
        assert name in targets, f"{link}: the README has no such place"
        named.append(name)
    assert {"flow-diagram", "why-sam-3-is-needed", "compute-placement", "live-demo",
            "use-case-pick-the-cube-the-user-names-and-place-it-in-the-bin"} <= set(named), named

    # The flow diagram is a section of its own: its heading stands directly above the diagram, and the
    # places the notebook links to are sections by name, not anchors nobody sees.
    assert readme.count(DIAGRAM_SECTION + "\n") == 1
    what_follows = readme.split(DIAGRAM_SECTION + "\n", 1)[1].lstrip()
    assert what_follows.startswith("```mermaid\nflowchart"), what_follows[:80]
    assert "<a id=" not in readme
    assert "### Why SAM 3 is needed\n" in readme


def test_the_sections_are_numbered_in_a_row_and_the_notebook_has_one_table():
    markdown = _markdown()
    numbers = [number for cell in markdown for number in re.findall(r"^## (\d+)\. ", cell, flags=re.MULTILINE)]
    assert numbers == ["1", "2"], numbers
    # A Markdown table has one line of dashes between bars under its header.
    tables = [line for cell in markdown for line in cell.splitlines() if re.fullmatch(r"\|(-+\|)+", line.replace(" ", ""))]
    assert len(tables) == 1, tables
    header = markdown[0].splitlines()[markdown[0].splitlines().index(tables[0]) - 1]
    assert header == "| Stage | Model or program | Runs on |", header


def _stages(text: str) -> list[str]:
    """The first cell of every table row that begins with a stage's number: "1. Listen to the environment", ..."""
    return re.findall(r"^\| (\d+\. [^|]+?) \|", text, flags=re.MULTILINE)


def test_the_notebooks_stages_are_the_readmes_and_the_flow_diagram_has_a_box_for_each():
    readme = README.read_text(encoding="utf-8")
    stages = _stages(readme.split("\n### Automated testing", 1)[0])  # the stage table of the section "Use case"
    assert [stage.split(".")[0] for stage in stages] == [str(number) for number in range(1, len(stages) + 1)], stages
    assert len(stages) == 6 and stages[0] == "1. Listen to the environment", stages
    assert stages[1] == "2. Understand the command", stages
    assert _stages(_markdown()[0]) == stages
    # In the notebook's table the column "Runs on" names the runtime in brackets after the processor.
    listen = next(line for line in _markdown()[0].splitlines() if line.startswith("| 1. "))
    assert listen.endswith("| CPU (ONNX Runtime) |") and "VAD (voice activity detection)" in listen, listen
    diagram = readme.split("```mermaid", 1)[1].split("```", 1)[0]
    assert re.findall(r"<b>(\d+)\. ", diagram) == [str(number) for number in range(1, len(stages) + 1)], diagram


def _timing_section() -> str:
    text = "\n".join(_markdown())
    assert text.count("## Timing") == 1
    return text[text.index("## Timing"):].split("\n## ")[0]


def _bullets(section: str) -> list[str]:
    return [line for line in section.splitlines() if line.startswith("- ")]


def test_every_number_of_seconds_in_the_timing_section_is_a_figure_of_the_ledger_or_follows_from_them():
    section = _timing_section()
    assert "`../TESTING_LEDGER.md`" in section
    ledger = LEDGER.read_text(encoding="utf-8")
    sourced = set()
    for words, in_the_ledger, in_the_section in FROM_THE_LEDGER:
        assert words in ledger and in_the_ledger in words, f"the ledger no longer says: {words}"
        decimals = len(in_the_section.partition(".")[2])
        assert f"{float(in_the_ledger):.{decimals}f}" == in_the_section, (in_the_ledger, in_the_section)
        sourced.add(in_the_section)

    pick = next(line for line in _bullets(section) if "simulation steps" in line)
    assert "11.3 to 11.7 s of wall-clock time" in pick
    assert f"its {DEFAULT_STEPS_PER_PICK} simulation steps" in pick
    assert f"after {DEFAULT_STEPS_PER_PICK} steps" in pick and f"to {GIVE_UP_AFTER} steps at most" in pick

    stated = set(re.findall(r"(\d+(?:\.\d+)?) s\b", section))
    stated |= {low for low, _ in re.findall(r"(\d+(?:\.\d+)?) to (\d+(?:\.\d+)?) s\b", section)}
    assert stated == sourced


def test_the_timing_section_calls_the_arms_run_a_pick_and_what_gemma_generates_the_robot_command():
    section = _timing_section()
    bullets = _bullets(section)
    pick = next(line for line in bullets if "simulation steps" in line)
    assert pick.startswith("- One pick takes the arm")
    gemma = next(line for line in bullets if "Gemma" in line)
    assert "Gemma generates the robot command" in gemma
    # "command" stands for nothing else in the section.
    assert "command" not in section.replace("robot command", "")


def test_the_whole_notebook_keeps_the_three_words_apart():
    """No sentence of the notebook gives the arm's run or Gemma's answer the bare word "command"."""
    text = "\n".join(_markdown())
    assert (f"**How a pick ends.** A pick runs for {DEFAULT_STEPS_PER_PICK} simulation steps." in text
            and f"because {GIVE_UP_AFTER} steps are reached, the pick is abandoned" in text)
    assert text.count("the robot command it generated") == 2  # the status panel and the transcript
    bare = text.replace("robot command", "")
    for arms_run in (r"commands? (runs?|takes?|continues?|ends?|is abandoned)", r"current command",
                     r"command it (derived|generated|returned)", r"returns the command"):
        assert not re.search(arms_run, bare), arms_run


def test_section_2_says_where_the_example_commands_are_printed_and_quotes_one_of_them():
    section = next(cell for cell in _markdown() if cell.startswith("## 2. Live Demo"))
    give_a_command = section.split("**What happens.**")[0]
    assert "example commands under the text box and the button" in give_a_command
    quoted = re.findall(r'"([^"]+)"', give_a_command.split("Whose microphone")[0])
    assert quoted and all(sentence in EXAMPLE_COMMANDS for sentence in quoted)


def test_section_2_and_the_live_cell_say_whose_microphone_listens_and_that_a_browsers_starts_with_nothing_pressed():
    """2026-12-16: in the browser of another computer the notebook said "say a command", and nothing heard it.

    The kernel opens the microphone (``DemoStack.listen``), so it is the one of the kernel's machine. A
    browser on another computer sends its own, in JupyterLab only, and the live view starts that by
    itself (``demo_view._first_frame``): the section names no button for it, and quotes what the line
    under the picture reads when the microphone is sent."""
    section = next(cell for cell in _markdown() if cell.startswith("## 2. Live Demo"))
    give_a_command = section.split("**What happens.**")[0]
    assert "**In JupyterLab** (started with `notebooks/run_notebooks.sh`) it is the microphone of the computer your browser runs on" in give_a_command
    assert "The live view starts it by itself, with nothing to press: allow the microphone when the browser asks" in give_a_command
    assert f'The line under the picture then reads "{MICROPHONE_ON}"' in give_a_command
    assert "running this cell again turns it on" in give_a_command
    assert "**In VS Code or Cursor** the demo listens to the microphone of the machine this notebook's kernel runs on" in give_a_command
    # 2026-12-17: the user asked whether the notebook in the editor can use the microphone of the computer
    # the editor's window runs on. It cannot (the README's "Live demo" names VS Code's source), and the
    # notebook says so where the editor is chosen and where a command is given, in bold, with the way out.
    prerequisites = _markdown()[0].split("## Prerequisites")[1].split("\n## ")[0]
    assert "**Limitation of VS Code and Cursor: no voice from another computer.**" in prerequisites
    assert "hears only the microphone of the machine the notebook's kernel runs on" in prerequisites
    in_bold = [part for part in re.findall(r"\*\*([^*]+)\*\*", give_a_command) if part.startswith("It cannot listen")]
    assert len(in_bold) == 1, give_a_command
    for place in (prerequisites, in_bold[0]):
        assert "editor gives a notebook no access to a microphone" in place, place
        assert "from another computer, for example over SSH" in place, place
        assert "you type your commands" in place and "use JupyterLab" in place, place
    controls = section.split("**Controls.**")[1].split("**How a pick ends.**")[0]
    assert re.findall(r"^- \*\*([^*]+)\*\*", controls, re.M) == ["new layout"]  # the view's one button
    assert "section 3" not in "\n".join(_markdown()).lower()  # there is no stop cell to run
    assert "use this browser's microphone" not in "\n".join(_markdown())
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    live = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "stack.listen()" in "".join(c["source"]))
    # The cell prints the stack's own sentence on how to be heard, whichever microphone it is.
    assert live.rstrip().endswith("stack.listen()\nprint(stack.how_to_speak)")


def test_no_cell_tears_the_demo_down_so_run_all_leaves_it_running_and_the_notebook_says_how_it_ends():
    """2026-12-17, the second time (the first: 2026-11-23): a last cell that stopped the demo when it was run
    ended the demo of everyone who ran all cells, and the live cell then read "stopped". The demo ends with
    its kernel (``process_lifetime``); the next start ends what is left (``DemoStack.begin``). So no cell
    stops, closes or ends anything, and the live cell is the last one."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    for source in code:
        for teardown in ("stack.close", "close_meters", "view.close", ".stop(", "Everything is stopped"):
            assert teardown not in source, (teardown, source)
    assert code[-1].rstrip().endswith("stack.listen()\nprint(stack.how_to_speak)")  # the live cell comes last
    text = "\n".join(_markdown())
    assert "Stop the Demo" not in text and "StopControl" not in NOTEBOOK.read_text(encoding="utf-8")
    assert "**Ending the demo.** There is no stop cell. The demo ends when its kernel ends" in text
    assert "section 1 ends what an earlier start left" in text
    start = next(cell for cell in _markdown() if cell.startswith("## 1. Start the Demo Components"))
    assert "ends them first and says which" in start
