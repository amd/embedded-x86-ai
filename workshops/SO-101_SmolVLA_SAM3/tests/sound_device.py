"""A microphone of this machine's sound server that a test speaks into: for a browser that captures a
sound device, not its stand-in.

The browsers' stand-in microphones (``firefox``, ``chromium``) hand the page samples that the browser
makes itself, at the rate the page asks for. A person's browser captures a sound device: 48 kHz here,
through the browser's echo cancellation, noise suppression and gain control, resampled to the rate the
page asks for. On 2026-12-16 the button for the browser's microphone was reported as not working, and
no test had pressed it in a browser that captures a device.

The device is a loopback of PipeWire, the sound server of Ubuntu 24.04: ``pw-loopback`` makes a sink
and a source, and what is played into the sink (``play``) is what the source delivers. The source is
the microphone; a browser started with ``environment()`` captures it. The loopback is one process,
which ends with the test: nothing is left in the sound server.

Which source a browser captures when a page asks for "the" microphone, measured on 2026-12-16 with a
second source in the sound server: Chromium 158 takes the one named in ``PULSE_SOURCE``; Firefox 161
takes the sound server's default source and delivered the other source's silence. So a test with
Firefox asks ``Microphone.others`` first: on a machine that has a microphone of its own, Firefox would
capture that one.

A test that needs it is skipped where the sound server or its programs are missing (``available``).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import uuid
import wave
from pathlib import Path

from limits import EVENT_S, end, ended_after

PROGRAMS = ("pw-dump", "pw-loopback", "pw-mon", "pw-play", "stdbuf")
RATE = 48000  # samples per second of the sound played into the microphone, as a sound device's


def _runtime() -> Path:
    """The folder of this user's sound server (a shell over SSH does not always set the variable)."""
    return Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")


def available() -> str | None:
    """None when a microphone can be made, otherwise what is missing."""
    missing = [name for name in PROGRAMS if shutil.which(name) is None]
    if missing:
        return f"not installed: {', '.join(missing)}"
    for socket in ("pipewire-0", "pulse/native"):  # the server itself, and its side for PulseAudio's programs
        if not (_runtime() / socket).exists():
            return f"no sound server of this user: {_runtime() / socket} is missing"
    return None


def _sources(env: dict) -> list[str]:
    """The names of the sources the sound server has now (its own list, read once)."""
    listed = subprocess.run(["pw-dump"], env=env, capture_output=True, text=True, timeout=EVENT_S, check=True)
    nodes = [(entry.get("info") or {}).get("props") or {} for entry in json.loads(listed.stdout)
             if entry.get("type") == "PipeWire:Interface:Node"]
    return [str(node.get("node.name")) for node in nodes if str(node.get("media.class", "")).startswith("Audio/Source")]


class Microphone:
    def __init__(self, sink: str, source: str, others: list[str]) -> None:
        self.sink, self.source = sink, source
        self.others = others  # the sources the sound server had before this one

    def environment(self) -> dict:
        """The variables with which a browser captures this microphone when a page asks for "the"
        microphone: Chromium takes the source named in ``PULSE_SOURCE``; Firefox takes the sound
        server's default source, which is this one when there is no other (``others``)."""
        return {"XDG_RUNTIME_DIR": str(_runtime()), "PULSE_SOURCE": self.source}

    def play(self, pcm: bytes, path: Path) -> subprocess.Popen:
        """Speak ``pcm`` (16-bit mono at ``RATE``) into the microphone, at the sound's own pace. The
        process that plays it: it ends when the sound has been played."""
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(RATE)
            handle.writeframes(pcm)
        return subprocess.Popen(["pw-play", "--target", self.sink, str(path)],
                                env={**os.environ, "XDG_RUNTIME_DIR": str(_runtime())})


@contextlib.contextmanager
def microphone():
    """A microphone of the sound server for as long as the block runs."""
    name = f"so101-test-{uuid.uuid4().hex[:8]}"
    env = {**os.environ, "XDG_RUNTIME_DIR": str(_runtime())}
    made = Microphone(f"{name}-sink", f"{name}-microphone", _sources(env))
    # The sound server's own report of every object that appears: read until it names both ends of the
    # loopback. Without them within the limit the watcher is ended, its output ends, and the test fails.
    watcher = subprocess.Popen(["stdbuf", "-oL", "pw-mon", "--no-colors", "--hide-params"], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    loopback = subprocess.Popen(
        ["pw-loopback",
         f"--capture-props=media.class=Audio/Sink node.name={made.sink} audio.position=[MONO]",
         f"--playback-props=media.class=Audio/Source node.name={made.source} audio.position=[MONO]"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wanted = {f'node.name = "{made.sink}"', f'node.name = "{made.source}"'}
        with ended_after(watcher, EVENT_S):
            for line in watcher.stdout:
                wanted.discard(line.strip())
                if not wanted:
                    break
        assert not wanted, f"the sound server did not report {sorted(wanted)}"
        end(watcher)  # it has said what it was asked for; it would go on writing into a pipe nobody reads
        yield made
    finally:
        for process in (watcher, loopback):
            end(process)
