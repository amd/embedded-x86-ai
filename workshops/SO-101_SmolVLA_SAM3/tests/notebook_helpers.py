"""What the notebook tests share: whether a Gemma server answers, and what an executed notebook's cells hold."""

import urllib.error
import urllib.request

from so101_smolvla_sam3.voice.server import RUNTIMES
from so101_smolvla_sam3.voice.settings import load_settings


def _gemma_answers() -> bool:
    """Whether a server answers on the default port of configs/voice.toml."""
    settings = load_settings()
    server, path = settings.server, RUNTIMES[settings.backend].health_path
    try:
        urllib.request.urlopen(f"http://{server['host']}:{server['port']}{path}", timeout=5).close()
    except urllib.error.HTTPError:
        return True  # it answers, with an error status
    except OSError:
        return False
    return True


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
