"""The Gemma 4 E4B server, on the backend of the settings: started here, with its settings, and stopped here.

``igpu`` is ``llama-server`` on the integrated graphics, the build of
``scripts/setup_voice.sh`` for this machine's own graphics target.

``npu`` is FastFlowLM's ``flm serve`` on the NPU; the graphics stays with
SmolVLA and SAM 3.

Both run in the caller's environment as it is.

Either way ``start`` returns when the server has logged its readiness line
(one bounded wait, no retry loop) and answers at its health address. A port
something already answers on is refused, and the refusal names the process
that listens there and its parent (``port_holder``), read from /proc.
"""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import requests

from so101_smolvla_sam3.process_lifetime import TERM_WAIT_S, ends_with_its_starter
from so101_smolvla_sam3.voice.settings import Settings, SetupFailure, flm_binary, gemma_file, load_settings


@dataclass(frozen=True)
class Runtime:
    """What differs between the two servers: the one place for it."""

    name: str
    ready_line: str  # what the server logs once its model is loaded and it serves requests
    health_path: str  # a GET that answers 200 while it serves
    log_name: str
    recorded: tuple[str, ...]  # the keys of the backend's own section a result's provenance records


RUNTIMES = {
    "igpu": Runtime(
        "llama-server", "listening on http://", "/health", "llama-server.log",
        ("context", "n_gpu_layers", "parallel", "no_warmup"),
    ),
    "npu": Runtime(
        "flm serve", "WebServer started on port", "/v1/models", "flm-server.log",
        ("model", "pmode", "context"),
    ),
}


def server_answers(host: str, port: int, timeout_s: float = 0.5, path: str = "/health") -> bool:
    """Whether something answers 200 at the server's health address."""
    try:
        return requests.get(f"http://{host}:{port}{path}", timeout=timeout_s).status_code == 200
    except requests.RequestException:
        return False


_LISTENING = "0A"  # the state column of /proc/net/tcp for a socket that accepts connections


def _open_files(pid: int) -> set[str]:
    """What the process's open files are, as /proc names them; empty for another user's process."""
    directory = f"/proc/{pid}/fd"
    found = set()
    try:
        names = os.listdir(directory)
    except OSError:
        return found
    for name in names:
        try:
            found.add(os.readlink(f"{directory}/{name}"))
        except OSError:  # closed since it was listed
            pass
    return found


def _command_line(pid: int) -> str:
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return "no longer running"
    return " ".join(word.decode(errors="replace") for word in words if word) or "no command line"


def _parent(pid: int) -> int | None:
    try:
        lines = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return next((int(line.split()[1]) for line in lines if line.startswith("PPid:")), None)


def port_holder(port: int) -> str | None:
    """Who listens on a local TCP port, for a person to read: each process's number and command
    line, and its parent's. None when /proc shows no such process (nothing listens, the process is
    another user's, or this is not Linux).

    Read once from the kernel's own tables: the listening sockets of /proc/net/tcp and tcp6, then
    the processes whose open files hold one of them."""
    sockets = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(table).read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()  # number, local address:port, remote, state, ..., the socket's inode as the tenth
            if len(fields) > 9 and fields[3] == _LISTENING and int(fields[1].rsplit(":", 1)[1], 16) == port:
                sockets.add(f"socket:[{fields[9]}]")
    if not sockets:
        return None
    holders = []
    for pid in sorted(int(name) for name in os.listdir("/proc") if name.isdigit()):
        if sockets & _open_files(pid):
            parent = _parent(pid)
            child_of = f", a child of process {parent} ({_command_line(parent)})" if parent else ""
            holders.append(f"process {pid} ({_command_line(pid)}){child_of}")
    return "; ".join(holders) or None


class GemmaServer:
    """One server process; ``start`` returns when it listens, ``close`` ends it."""

    def __init__(
        self, log_dir: Path, *, port: int | None = None, settings: Settings | None = None, backend: str | None = None
    ) -> None:
        self.settings = settings or load_settings()
        self.backend = backend or self.settings.backend
        if self.backend not in RUNTIMES:
            raise SetupFailure(f"unknown backend {self.backend!r}; one of {', '.join(RUNTIMES)}")
        self.runtime = RUNTIMES[self.backend]
        self.options: dict = self.settings.backends[self.backend]  # the backend's own section
        self.host: str = self.settings.server["host"]
        self.port: int = int(self.settings.server["port"] if port is None else port)
        self.base = f"http://{self.host}:{self.port}"
        self.log_path = Path(log_dir) / self.runtime.log_name
        self._process: subprocess.Popen | None = None
        self._relay: threading.Thread | None = None
        self._log = None

    def answers(self) -> bool:
        return server_answers(self.host, self.port, path=self.runtime.health_path)

    @property
    def pid(self) -> int:
        """The server's process number (``setpriv`` runs the server in its own process)."""
        if self._process is None:
            raise RuntimeError("the server was not started")
        return self._process.pid

    @property
    def recorded_settings(self) -> dict:
        """What a result's provenance records: the backend, the port, the temperature, and the backend's own."""
        return {
            "backend": self.backend,
            "port": self.port,
            "temperature": self.settings.request["temperature"],
            **{key: self.options[key] for key in self.runtime.recorded},
        }

    def command(self) -> list[str]:
        """The server's command line, from the settings and the model's place."""
        if self.backend == "igpu":
            server_bin = self.settings.server_bin
            if not os.access(server_bin, os.X_OK):
                raise SetupFailure(f"no llama-server at {server_bin}; run scripts/setup_voice.sh")
            command = [
                str(server_bin),
                "--model", str(gemma_file(self.settings, "model")),
                "--mmproj", str(gemma_file(self.settings, "mmproj")),
                "--host", self.host,
                "--port", str(self.port),
                "--n-gpu-layers", str(self.options["n_gpu_layers"]),
                "--ctx-size", str(self.options["context"]),
                "--parallel", str(self.options["parallel"]),
                "--threads", os.environ.get("OMP_NUM_THREADS", "4"),
            ]
            if self.options["no_warmup"]:
                command.append("--no-warmup")
            return command
        command = [
            str(flm_binary(self.settings)), "serve", str(self.options["model"]),
            "--host", self.host,
            "--port", str(self.port),
            "--pmode", str(self.options["pmode"]),
        ]
        if self.options["context"] is not None:
            command += ["-c", str(int(self.options["context"]))]
        return command

    def start(self) -> "GemmaServer":
        """Start the server and return when it listens. Refuses a port something already answers on,
        and names the process that holds it."""
        if self.answers():
            holder = port_holder(self.port) or "a process /proc does not show (it may be another user's)"
            raise SetupFailure(
                f"something already answers at {self.base}; its settings are unknown. It is {holder}. "
                "Stop it before starting again."
            )
        command = self.command()
        name = self.runtime.name
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        # Through setpriv: the operating system ends the server with the thread that starts it, also
        # when that process is killed and runs nothing (process_lifetime).
        self._process = subprocess.Popen(
            ends_with_its_starter(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        ready = threading.Event()
        process, log, ready_line = self._process, self._log, self.runtime.ready_line

        def relay() -> None:
            """The server's output to its log; its readiness line, or its exit, sets ``ready``."""
            for line in process.stdout:
                log.write(line)
                log.flush()
                if ready_line in line:
                    ready.set()
            ready.set()

        self._relay = threading.Thread(target=relay, daemon=True, name=f"{self.runtime.log_name}-relay")
        self._relay.start()
        try:
            # One bounded wait for the server's own readiness line, not a retry loop.
            timeout_s = float(self.options["ready_timeout_s"])
            if not ready.wait(timeout_s):
                raise TimeoutError(
                    f"{name} did not log {ready_line!r} within {timeout_s:.0f} s (log: {self.log_path})"
                )
            if process.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with status {process.wait()} while starting. Last log lines:\n"
                    f"{self._log_tail()}\n(full log: {self.log_path})"
                )
            if not self.answers():
                raise RuntimeError(
                    f"{name} logged readiness but {self.base}{self.runtime.health_path} does not answer"
                )
        except BaseException:
            self.close()
            raise
        return self

    def _log_tail(self, lines: int = 20) -> str:
        try:
            return "".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-lines:])
        except OSError:
            return "(no server log)"

    def close(self) -> None:
        """End the server process, if this object started one."""
        process = self._process
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=TERM_WAIT_S)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            else:
                process.wait()
        self._process = None
        if self._relay is not None and self._relay.is_alive():
            self._relay.join(timeout=TERM_WAIT_S)
        self._relay = None
        if process is not None and process.stdout is not None and not process.stdout.closed:
            try:
                process.stdout.close()
            except OSError:
                pass
        if self._log is not None and not self._log.closed:
            self._log.close()
