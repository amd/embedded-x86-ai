# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The one speech front end for the pipeline and the digital-twin notebook.

``voice_intent`` in ``config/pipeline.yaml`` is ``gemma4-e4b-it``. The
microphone is read all the time into a buffer. Each time Gemma 4 on
llama-server has finished one request it is asked about the newest
``window_s`` seconds, as soon as they hold voice (Silero) no earlier window
held (``vla_pipeline/audio/gemma_listen.py``). Nothing waits for the speaker
to stop. A window is cut at the speaker's last pause, so that it does not end
inside a sentence; what follows the cut is in the next window. Gemma writes
the word "none", or the command and its object, a delimiter, and the words it
heard; for "none" nothing is delivered. A command is delivered from the first answer that gives it; the same command
from a window that overlaps that one is a repeat and is not delivered again.
A spoken pick without an object ("pick up" before its object has been said) is
not delivered.
It is reported in two parts: the call (command and object) to ``on_text`` the
moment Gemma has written the delimiter, then the words Gemma heard to
``on_heard``.
"""

from __future__ import annotations

import json
import logging
import threading
import time

from vla_pipeline.audio.gemma_listen import (
    FRAME_MS,
    CommandFilter,
    ContinuousBuffer,
    OffsetRemover,
    Window,
    at_level,
    dbfs,
    foreground,
    from_first_pause,
    up_to_last_pause,
    wav_of,
)
from vla_pipeline.llm.intents import Intent, ParsedCommand, keyword_parse
from vla_pipeline.utils.config import resolve

logger = logging.getLogger(__name__)

VOICE_INTENTS = ("gemma4-e4b-it",)
# After this many requests in a row that failed, Gemma is not asked any more: a server that
# is gone refuses every request at once, and every new piece of voice would start the next one.
FAILURES_IN_A_ROW = 3


class VoiceSession:
    """A parser plus the microphone thread that feeds it."""

    def __init__(self, kind: str, parse, llm=None, error: str | None = None):
        self.kind = kind
        self.parse = parse
        self.llm = llm
        self.error = error
        self.opened = threading.Event()
        self.transcribing = False  # Gemma is being asked about voice that has arrived
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gemma_thread: threading.Thread | None = None

    def start(
        self, on_text, on_level=None, on_busy=None, on_drop=None, stop_check=None, on_heard=None,
    ) -> "VoiceSession":
        """Begin listening.

        ``on_text`` receives a command as a JSON string the moment Gemma has written the call
        (command and object) and its delimiter; its ``heard`` is empty. ``on_heard`` then
        receives the words Gemma heard, when the answer is complete: once for every command
        delivered, empty when the answer broke off before them. ``on_busy(True)`` is called
        when Gemma begins to be asked about a piece of sound and ``on_busy(False)`` when it
        has answered.
        """
        if self.error:
            self.opened.set()
            return self
        target = self._gemma
        self._thread = threading.Thread(
            target=target, args=(on_text, on_level, on_busy, on_drop, stop_check, on_heard),
            daemon=True, name="voice",
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Ask the microphone thread to exit and wait for it and for the thread that talks to Gemma."""
        self._stop.set()
        for thread in (self._thread, self._gemma_thread):
            if thread is not None:
                thread.join(timeout=2.0)

    def close(self) -> None:
        """Stop the microphone and the language server this session started."""
        self.stop()
        if self.llm is not None:
            self.llm.close()

    def _gemma(self, on_text, on_level, on_busy, on_drop, stop_check, on_heard) -> None:
        import sounddevice as sd

        g = self._gemma_cfg
        rate = int((self._cfg.get("audio") or {}).get("sample_rate", 16000))
        samples = rate * FRAME_MS // 1000
        # The microphone's newest sound, all the time, cut at the speaker's last pause.
        pause_ms = int(g["pause_ms"])
        sound = ContinuousBuffer(
            rate, window_s=float(g["window_s"]), pause_ms=pause_ms, new_voice_ms=int(g["new_voice_ms"]),
            end_at_pause=lambda pcm: up_to_last_pause(pcm, rate, pause_ms),
        )
        # Used by the thread that asks Gemma only: it judges every answer, in the order asked.
        calls = CommandFilter(always=(Intent.STOP.value,), none=Intent.UNKNOWN.value)
        offset = OffsetRemover(rate)

        try:
            vad = _Silero(str(resolve(g["vad_model"])), float(g["vad_threshold"]))
        except Exception as exc:
            self.error = str(exc)
            self.opened.set()
            logger.error("Silero VAD unavailable: %s", exc)
            return
        threshold = float(g["min_dbfs"])
        max_age = float(g["max_age_s"])
        gate_db, peak, most_gain = float(g["quiet_gate_db"]), float(g["sent_peak"]), float(g["most_gain"])

        def busy(now: bool) -> None:
            if now == self.transcribing:
                return
            self.transcribing = now
            if on_busy is not None:
                on_busy(now)

        def ask(window: Window) -> None:
            """One request about ``window``. A command is delivered the moment Gemma has written its call."""
            delivered = []

            def call_written(call: ParsedCommand, seconds: float) -> None:
                # Runs the moment the delimiter is written, before the words have been read.
                if call.intent is Intent.PICK_PLACE and not call.object_name:
                    # "pick up" before its object has been said: Gemma is told to write no name
                    # then. No command yet; it comes from the window that holds the object too.
                    logger.info("Gemma answered a pick without an object: not delivered")
                    return
                verdict = calls.judge(call.intent.value, window)
                if verdict != "command":
                    # "repeat": a window that overlaps the one that delivered this command.
                    logger.info("Gemma answered %r: %s, not delivered", call.intent.value, verdict)
                    return
                age = time.monotonic() - window.end
                if age > max_age:
                    logger.warning("Gemma's answer came %.1f s after its sound: not delivered", age)
                    return
                delivered.append(call)
                logger.info(
                    "Command %r %r %.2f s after the newest sound Gemma was asked about (the call %.2f s after asking)",
                    call.intent.value, call.object_name or "", age, seconds,
                )
                on_text(json.dumps({"command": call.intent.value, "object": call.object_name or "", "heard": ""}))

            words = ""
            try:
                # For this request alone: a window that begins inside speech is taken from the
                # speaker's first pause on, quiet talk in the background is silenced, the level raised.
                pcm = from_first_pause(window.pcm, rate, pause_ms, held_before_s=window.held_before_s)
                clip = wav_of(at_level(foreground(pcm, rate, gate_db), peak, most_gain), rate)
                words = self.llm.parse_audio(clip, on_call=call_written).transcript
            finally:
                # Once for every command delivered, also when the answer broke off after its
                # call: a listener can wait for it.
                if delivered and on_heard is not None:
                    on_heard(words)

        def ask_gemma() -> None:
            """One request at a time: the microphone's newest sound, whenever it holds new voice."""
            failures = 0
            while failures < FAILURES_IN_A_ROW:
                window = sound.next_window()  # blocks until the microphone loop has fed new voice, or closes
                if window is None:
                    break
                busy(True)
                try:
                    ask(window)
                    failures = 0
                except Exception:
                    failures += 1
                    logger.exception("Asking Gemma failed; this sound gives no command")
                    if failures >= FAILURES_IN_A_ROW:
                        logger.error("Gemma failed %d requests in a row: spoken commands are off", failures)
                finally:
                    busy(False)

        self._gemma_thread = threading.Thread(target=ask_gemma, daemon=True, name="gemma")
        self._gemma_thread.start()
        try:
            try:
                # latency "low": the sound library's default for input is its "high" figure
                # (34.8 ms against 8.7 ms on a Strix Halo laptop's default device).
                stream = sd.RawInputStream(
                    samplerate=rate, blocksize=samples, channels=1, dtype="int16",
                    device=(self._cfg.get("audio") or {}).get("mic_device"), latency="low",
                )
            except Exception as exc:
                self.error = str(exc)
                self.opened.set()
                logger.error("Microphone unavailable: %s", exc)
                return
            self.opened.set()
            with stream:
                while not self._stop.is_set() and not (stop_check is not None and stop_check()):
                    buffer, overflow = stream.read(samples)  # blocks on sound
                    now = time.monotonic()
                    if overflow:
                        # Sound was lost between two reads: what was collected does not continue.
                        sound.reset()
                        vad.reset()
                        offset.reset()
                        continue
                    # The offset comes out first: the level, the detector and Gemma get the sound itself.
                    pcm = offset.feed(bytes(buffer))
                    level = dbfs(pcm)
                    prob = vad.feed(pcm, rate)
                    voice = prob >= vad.threshold and level >= threshold
                    if on_level is not None:
                        on_level(max(0.0, min(1.0, (level + 60) / 60)), voice)
                    sound.feed(pcm, voice, now)  # wakes the thread that asks Gemma when a piece is ready
        finally:
            # The thread that asks Gemma ends when the request it has under way is answered.
            sound.close()


class _Silero:
    """Streaming Silero voice-activity detection on the CPU."""

    def __init__(self, model_path: str, threshold: float):
        import os

        import numpy as np
        import onnxruntime

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Silero VAD model not found: {model_path}")
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            model_path, providers=("CPUExecutionProvider",), sess_options=options,
        )
        self._outputs = tuple(item.name for item in self._session.get_outputs())
        self.threshold = threshold
        self._np = np
        self.reset()

    def reset(self) -> None:
        np = self._np
        self._buffer = np.zeros(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(64, dtype=np.float32)
        self.prob = 0.0

    def feed(self, pcm: bytes, sample_rate: int) -> float:
        np = self._np
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        stride = max(1, sample_rate // 16000)
        if stride > 1:
            samples = samples[::stride]
        self._buffer = np.concatenate((self._buffer, samples))
        while self._buffer.size >= 512:
            chunk = self._buffer[:512]
            audio = np.concatenate((self._context, chunk))[np.newaxis]
            outputs = self._session.run(
                self._outputs, {"input": audio, "state": self._state, "sr": np.array(16000, np.int64)},
            )
            self._state, self._context, self.prob = outputs[1], chunk[-64:], float(outputs[0].reshape(-1)[0])
            self._buffer = self._buffer[512:]
        return self.prob


def open_voice(cfg: dict, *, device=None) -> VoiceSession:
    """Build the speech front end selected by ``cfg['voice_intent']``."""
    kind = cfg.get("voice_intent")
    if kind not in VOICE_INTENTS:
        raise ValueError(f"voice_intent must be gemma4-e4b-it, not {kind!r}")
    try:
        from vla_pipeline.llm.llama_intent import LlamaIntentParser

        llm = LlamaIntentParser(cfg, section="gemma4-e4b-it")
    except FileNotFoundError as exc:
        logger.warning("Gemma is not ready (%s). Typed commands use the keyword match.", exc)
        session = VoiceSession(kind, keyword_parse, error=str(exc))
        return session
    # The first request pays for the instructions being read into the model: here, not at
    # the user's first command.
    logger.info("Gemma warmed up with one request, %.1f s", llm.warm_up())
    session = VoiceSession(kind, llm.parse, llm)
    session._cfg = cfg
    session._gemma_cfg = cfg["gemma4-e4b-it"]
    return session
