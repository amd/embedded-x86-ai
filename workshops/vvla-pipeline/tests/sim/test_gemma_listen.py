# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The microphone's continuous buffer, which answers are delivered, where a window is cut, and the clip of one request.

No server and no microphone. ``ContinuousBuffer`` says which sound Gemma is asked about next
and when; ``CommandFilter`` says which of its answers is delivered; ``up_to_last_pause`` and
``from_first_pause`` say where the speaker's pauses are. The whole path with the real Gemma
is ``test_voice_live.py``.
"""

from __future__ import annotations

import io
import threading
import wave

import numpy as np
import pytest

from vla_pipeline.audio.gemma_listen import (
    CommandFilter,
    ContinuousBuffer,
    Window,
    at_level,
    foreground,
    from_first_pause,
    up_to_last_pause,
    wav_of,
)

pytestmark = pytest.mark.sim

RATE = 16000
FRAME_BYTES = RATE * 20 // 1000 * 2


def frame(number: int) -> bytes:
    """A 20 ms frame whose bytes say which one it is."""
    return bytes([number % 256]) * FRAME_BYTES


def frames(first: int, after_last: int) -> bytes:
    return b"".join(frame(number) for number in range(first, after_last))


def feed(buffer: ContinuousBuffer, voice_flags, first: int = 0) -> None:
    """One frame per flag, 20 ms apart, numbered from ``first``. Frame n is captured at (n + 1) * 0.02 s."""
    for number, voice in enumerate(voice_flags, first):
        buffer.feed(frame(number), voice, (number + 1) * 0.02)


def listener(window_s: float = 3.0, end_at_pause=None) -> ContinuousBuffer:
    """In frames: 150 of sound kept, 10 are a pause, 5 are new voice."""
    return ContinuousBuffer(RATE, window_s=window_s, pause_ms=200, new_voice_ms=100, end_at_pause=end_at_pause)


def now(buffer: ContinuousBuffer) -> Window | None:
    """The window Gemma would be asked about at this moment; None when there is none."""
    return buffer.next_window(wait=False)


def up_to_frame(number: int):
    """A stand-in for the cut at the speaker's last pause: the sound before frame ``number``,
    when the sound holds that frame."""
    def cut(pcm: bytes) -> bytes:
        at = next((index for index in range(0, len(pcm), FRAME_BYTES) if pcm[index] == number), None)
        return pcm if at is None else pcm[:at]
    return cut


# ---- the buffer: which sound Gemma is asked about, and when --------------------------------------


def test_nothing_is_asked_while_nobody_speaks_and_a_click_is_no_window():
    buffer = listener()
    feed(buffer, [False] * 100)
    assert now(buffer) is None
    # 80 ms that the detector takes for voice, then quiet: less than 100 ms of voice is a click.
    feed(buffer, [True] * 4 + [False] * 60, first=100)
    assert now(buffer) is None
    with pytest.raises(ValueError, match="Invalid PCM frame length"):
        buffer.feed(bytes(10), True, 1.0)


def test_the_newest_seconds_are_handed_out_as_they_are_as_soon_as_new_voice_has_arrived():
    buffer = listener()
    feed(buffer, [False] * 50 + [True] * 4)
    assert now(buffer) is None
    # 100 ms of voice: the sound so far, the silence in front of the voice too. Nothing waited
    # for the speaker to pause or to stop.
    feed(buffer, [True], first=54)
    assert now(buffer) == Window(frames(0, 55), start=pytest.approx(0.0), end=pytest.approx(55 * 0.02))
    # The same sound is not asked about a second time, however long the silence after it.
    feed(buffer, [False] * 60, first=55)
    assert now(buffer) is None
    # Every 100 ms of new voice is the next window; 80 ms are not.
    feed(buffer, [True] * 4, first=115)
    assert now(buffer) is None
    feed(buffer, [True], first=119)
    assert now(buffer).pcm == frames(0, 120)
    # Talk longer than the buffer is asked about as its newest three seconds.
    feed(buffer, [True] * 100, first=120)
    window = now(buffer)
    assert window.pcm == frames(70, 220) and window.start == pytest.approx(70 * 0.02)
    assert window.end == pytest.approx(220 * 0.02)


def test_a_window_says_how_much_of_it_the_window_before_held():
    buffer = listener()
    feed(buffer, [False] * 50 + [True] * 5)
    assert now(buffer).held_before_s == 0.0  # the first window: nothing was handed out before it
    feed(buffer, [False] * 60 + [True] * 5, first=55)
    assert now(buffer).held_before_s == pytest.approx(55 * 0.02)  # frames 0 to 54 were in the first one
    # Frames 70 to 219; the window before ended with frame 119.
    feed(buffer, [True] * 100, first=120)
    assert now(buffer).held_before_s == pytest.approx(50 * 0.02)
    # After a silence longer than the buffer a window holds nothing that was handed out before.
    feed(buffer, [False] * 200 + [True] * 5, first=220)
    assert now(buffer).held_before_s == 0.0


def test_a_window_ends_at_the_speakers_last_pause_and_what_follows_is_in_the_next_one():
    # The speaker's last pause ends before frame 112.
    buffer = listener(end_at_pause=up_to_frame(112))
    feed(buffer, [True] * 100 + [False] * 12 + [True] * 20)  # talk, a pause of 0.24 s, and the talk goes on
    window = now(buffer)
    assert window.pcm == frames(0, 112) and window.end == pytest.approx(112 * 0.02)
    # More of the sentence that was cut off: there is nothing new before the cut, so nothing is
    # asked. The sentence is not asked about in halves.
    feed(buffer, [True] * 5, first=132)
    assert now(buffer) is None
    # The speaker stops. 0.2 s later what was held back is asked about, uncut, also when nobody
    # says anything more.
    feed(buffer, [False] * 9, first=137)
    assert now(buffer) is None
    feed(buffer, [False], first=146)
    assert now(buffer).pcm == frames(0, 147)
    # Nothing is held back now: silence alone gives no window.
    feed(buffer, [False] * 30, first=147)
    assert now(buffer) is None


def test_a_new_pause_with_voice_behind_it_gives_the_next_window_up_to_that_pause():
    cut_at = [45]

    def cut(pcm: bytes) -> bytes:
        return up_to_frame(cut_at[0])(pcm)

    buffer = listener(end_at_pause=cut)
    feed(buffer, [True] * 30 + [False] * 15 + [True] * 10)  # a sentence, a pause, the next one begins
    assert now(buffer).pcm == frames(0, 45)
    # The speaker goes on without a pause: a window now would end at the same cut.
    feed(buffer, [True] * 40, first=55)
    assert now(buffer) is None
    # A new pause, which ends before frame 110, and voice after it: now there is something new.
    cut_at[0] = 110
    feed(buffer, [False] * 15 + [True] * 5, first=95)
    window = now(buffer)
    assert window.pcm == frames(0, 110) and window.end == pytest.approx(110 * 0.02)


def test_after_lost_sound_the_buffer_is_empty():
    buffer = listener()
    feed(buffer, [False] * 50 + [True] * 30)
    buffer.reset()
    # The voice from before the loss is gone and counts for nothing.
    feed(buffer, [False] * 10, first=80)
    assert now(buffer) is None
    feed(buffer, [True] * 5, first=90)
    assert now(buffer).pcm == frames(80, 95)  # nothing from before the loss is in front of it


def test_the_thread_that_asks_is_woken_by_new_voice_and_by_the_microphones_end():
    buffer = listener()
    feed(buffer, [False] * 50)
    handed_out = []
    asker = threading.Thread(target=lambda: handed_out.append(buffer.next_window()))
    asker.start()
    feed(buffer, [True] * 5, first=50)  # the microphone's thread: this is what wakes the asker
    asker.join(10)
    assert not asker.is_alive() and handed_out[0].pcm == frames(0, 55)
    # No new voice: the next wait ends when the microphone has stopped, with None.
    asker = threading.Thread(target=lambda: handed_out.append(buffer.next_window()))
    asker.start()
    buffer.close()
    asker.join(10)
    assert not asker.is_alive() and handed_out[1] is None
    assert buffer.next_window() is None and now(buffer) is None


# ---- which of Gemma's answers is delivered -------------------------------------------------------


def window(start: float, end: float) -> Window:
    return Window(b"", start, end)


def test_a_command_is_delivered_once_while_windows_overlap_and_again_after():
    calls = CommandFilter()
    assert calls.judge("wave", window(0, 3)) == "command"
    assert calls.judge("wave", window(1, 4)) == "repeat"      # begins before the delivering window ended
    assert calls.judge("unknown", window(2, 5)) == "none"
    assert calls.judge("wave", window(2.9, 5.9)) == "repeat"  # still overlaps the delivering window
    assert calls.judge("wave", window(3, 6)) == "command"     # no longer holds that sound: said again
    assert calls.judge("home", window(3.5, 6.5)) == "command"  # another command, though the windows overlap
    assert calls.judge("wave", window(5, 8)) == "repeat"      # the wave's own window still overlaps


def test_stop_is_delivered_every_time():
    calls = CommandFilter()
    assert calls.judge("stop", window(0, 3)) == calls.judge("stop", window(1, 4)) == "command"


# ---- where the speaker's pauses are --------------------------------------------------------------


def speech(count: int) -> bytes:
    return tone(3000, count)


def pause(count: int) -> bytes:
    """Frames 40 dB under the speech: the room."""
    return tone(30, count)


def test_sound_is_cut_at_the_end_of_the_speakers_last_pause():
    # A sentence, a pause of 0.2 s, and 0.4 s of the next sentence: the sound up to the pause's end.
    pcm = speech(50) + pause(10) + speech(20)
    assert up_to_last_pause(pcm, RATE, 200) == pcm[:60 * FRAME_BYTES]
    # Of two pauses the last one; a longer pause is kept whole.
    pcm = speech(20) + pause(10) + speech(20) + pause(15) + speech(20)
    assert up_to_last_pause(pcm, RATE, 200) == pcm[:65 * FRAME_BYTES]
    # As it is: sound that ends in a pause, ...
    pcm = speech(50) + pause(10)
    assert up_to_last_pause(pcm, RATE, 200) == pcm
    # ... sound without a pause (0.18 s is none, and a syllable 10 dB under the speech is none), ...
    for pcm in (speech(60), speech(50) + pause(9) + speech(20), speech(30) + tone(1000, 10) + speech(20)):
        assert up_to_last_pause(pcm, RATE, 200) == pcm
    # ... and sound of which less than half a second would be left.
    pcm = speech(10) + pause(10) + speech(30)
    assert up_to_last_pause(pcm, RATE, 200) == pcm
    assert up_to_last_pause(speech(1), RATE, 200) == speech(1)


def test_a_sentence_begun_right_after_the_microphone_opened_is_not_asked_about_in_halves():
    """Measured with the real Gemma (2026-12-13): "pick up the ball", begun 0.1 s after the
    microphone opened, went out uncut after "pick up the" and gave pick_place(cup)."""
    buffer = listener(end_at_pause=lambda pcm: up_to_last_pause(pcm, RATE, 200))

    def heard(sound: bytes, voice: bool, first: int) -> None:
        for index in range(len(sound) // FRAME_BYTES):
            number = first + index
            buffer.feed(sound[index * FRAME_BYTES:(index + 1) * FRAME_BYTES], voice, (number + 1) * 0.02)

    room, sentence = pause(5), speech(40)
    heard(room, False, 0)                             # 0.1 s of the room: less than the cut keeps on its own
    heard(sentence[:20 * FRAME_BYTES], True, 5)       # the sentence has begun
    assert now(buffer).pcm == room                    # its beginning is not asked about
    heard(sentence[20 * FRAME_BYTES:], True, 25)
    assert now(buffer) is None                        # nor more of it
    heard(pause(10), False, 45)                       # the speaker's pause: now the sentence, whole
    assert now(buffer).pcm == room + sentence + pause(10)
    # The same after sound was lost: what came before the loss is quiet for the cut.
    buffer.reset()
    heard(room, False, 55)
    heard(sentence[:20 * FRAME_BYTES], True, 60)
    assert now(buffer).pcm == room


def test_sound_that_begins_inside_speech_is_cut_at_the_speakers_first_pause():
    # The end of a sentence, a pause of 0.2 s, the next sentence: from the middle of the pause on.
    pcm = speech(20) + pause(10) + speech(40)
    assert from_first_pause(pcm, RATE, 200) == pcm[25 * FRAME_BYTES:]
    # As it is: sound that begins in a pause, sound without a pause, ...
    for pcm in (pause(10) + speech(40), speech(60)):
        assert from_first_pause(pcm, RATE, 200) == pcm
    # ... sound of which less than half a second would be left, and sound with nothing said after the pause.
    for pcm in (speech(30) + pause(10) + speech(20), speech(30) + pause(40)):
        assert from_first_pause(pcm, RATE, 200) == pcm
    assert from_first_pause(speech(1), RATE, 200) == speech(1)


def test_the_end_of_a_sentence_the_window_before_held_is_not_asked_about_again():
    """Measured with the real Gemma (2026-12-13): beside a second voice, "pencil for me", the end
    of "hold this pencil for me", was asked about two seconds after that sentence had given
    its command, and was answered with a pick of the pencil."""
    # 0.6 s of a sentence's end, then nothing as loud: the room, or talk far under the speaker.
    pcm = speech(30) + pause(40)
    # The window before held this sound's first 0.6 s, the speech to its end: from the pause on.
    assert from_first_pause(pcm, RATE, 200, held_before_s=0.6) == pcm[35 * FRAME_BYTES:]
    assert from_first_pause(pcm, RATE, 200, held_before_s=2.0) == pcm[35 * FRAME_BYTES:]
    # The speech's last frame is new, or the whole sound is: a sentence longer than the window
    # is asked about by its end, as it is.
    assert from_first_pause(pcm, RATE, 200, held_before_s=0.58) == pcm
    assert from_first_pause(pcm, RATE, 200) == pcm
    # As it is as well when less than half a second would be left.
    pcm = speech(30) + pause(20)
    assert from_first_pause(pcm, RATE, 200, held_before_s=3.0) == pcm


# ---- the clip of one request ---------------------------------------------------------------------


def tone(amplitude: float, count: int = 1) -> bytes:
    """``count`` frames of a 300 Hz tone: six whole cycles a frame, so every frame is as loud."""
    samples = amplitude * np.sin(2 * np.pi * 300 * np.arange(count * 320) / RATE)
    return np.round(samples).astype("<i2").tobytes()


def loudest(pcm: bytes) -> int:
    return int(np.abs(np.frombuffer(pcm, "<i2").astype(np.int32)).max())


def test_talk_much_quieter_than_the_speech_is_silenced_in_a_request():
    # 1 s of a voice 20 dB under the speaker's, then 1 s of the speaker.
    pcm = tone(300, 50) + tone(3000, 50)
    cleaned = foreground(pcm, RATE, gate_db=8)
    # The quiet second is silence, except its last 100 ms: the quiet beginning of a word belongs
    # to the speech that follows. The speaker's second is untouched.
    assert cleaned[:45 * FRAME_BYTES] == bytes(45 * FRAME_BYTES)
    assert cleaned[45 * FRAME_BYTES:] == pcm[45 * FRAME_BYTES:]
    # Sound within the gate of the loud speech stays: a second voice 6 dB under it.
    near = tone(1500, 50) + tone(3000, 50)
    assert foreground(near, RATE, gate_db=8) == near
    # A gate of 0 changes nothing; half a frame at the end stays as it is.
    assert foreground(pcm, RATE, gate_db=0) == pcm
    assert foreground(pcm + bytes(100), RATE, gate_db=8) == cleaned + bytes(100)


@pytest.mark.parametrize("count", range(1, 13))
def test_a_request_of_a_few_frames_is_cleaned_like_a_long_one(count):
    # The first voice after a start or after lost sound is asked about with what sound there
    # is: a window of a few frames, shorter than the 100 ms kept on both sides of loud sound.
    voice = tone(3000, count)
    assert foreground(voice, RATE, gate_db=8) == voice
    if count >= 8:
        # Quiet talk more than 100 ms before the voice is silenced in a short window too.
        pcm = tone(300, count - 1) + tone(3000)
        cleaned = foreground(pcm, RATE, gate_db=8)
        assert cleaned[:(count - 6) * FRAME_BYTES] == bytes((count - 6) * FRAME_BYTES)
        assert cleaned[(count - 6) * FRAME_BYTES:] == pcm[(count - 6) * FRAME_BYTES:]


def test_a_request_is_sent_with_its_loud_samples_at_a_fixed_level():
    quiet_voice = tone(300, 50)  # about -40 dBFS
    assert abs(loudest(at_level(quiet_voice, peak=0.5, most_gain=100)) - 16384) < 200  # half of full scale
    assert abs(loudest(at_level(tone(30000, 50), peak=0.5, most_gain=100)) - 16384) < 200  # brought down too
    # The gain has a ceiling.
    assert abs(loudest(at_level(quiet_voice, peak=0.5, most_gain=20)) - 6000) < 20
    # One click does not set the level: the voice is still raised to it, and the click is clipped.
    clicked = np.frombuffer(quiet_voice, "<i2").copy()
    clicked[100] = 32000
    raised = np.abs(np.frombuffer(at_level(clicked.tobytes(), peak=0.5, most_gain=100), "<i2").astype(np.int32))
    assert raised[100] == 32767 and abs(int(np.delete(raised, 100).max()) - 16384) < 400
    # Silence, and no sound at all, are left as they are.
    assert at_level(bytes(3200), 0.5, 20) == bytes(3200) and at_level(b"", 0.5, 20) == b""


def test_a_request_is_packed_as_a_wav_clip():
    pcm = tone(3000, 5)
    with wave.open(io.BytesIO(wav_of(pcm, RATE)), "rb") as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, RATE)
        assert clip.readframes(clip.getnframes()) == pcm
