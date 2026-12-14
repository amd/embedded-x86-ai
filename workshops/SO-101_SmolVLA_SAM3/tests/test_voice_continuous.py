"""Listening without an end-of-speech event: RollingAudio, CommandFilter and a window's way to Gemma.

No server and no microphone. The tests are those of ~/GitHub/voice_intent (tests/test_continuous.py and
tests/test_units.py at its commit 4161915), for the code taken over from there on 2026-11-27, and those
of the same project under its new name, ~/GitHub/listening_and_seeing, at its commit 3853d9d, taken over
on 2026-12-14: nothing waits in a quiet room, and a window says what the window before it held.
"""

from __future__ import annotations

import io
import queue
import threading
import wave

import numpy as np
import pytest

from so101_smolvla_sam3.voice.continuous import AudioWindow, CommandFilter, RollingAudio
from so101_smolvla_sam3.voice.microphone import foreground, from_first_pause, up_to_last_pause, window_wav
from so101_smolvla_sam3.voice.settings import load_settings

RATE = 16000
FRAME = b"\x01\x00" * (RATE * 20 // 1000)
LOUD = np.round(3000 * np.sin(2 * np.pi * 300 * np.arange(RATE * 20 // 1000) / RATE)).astype("<i2").tobytes()
QUIET = bytes(len(LOUD))


def fed(audio, speech_flags, start=0.0):
    for index, is_speech in enumerate(speech_flags):
        audio.feed(bytes([index % 256]) * len(FRAME), is_speech, start + index * 0.02)


class Asking:
    """One call of ``next_window`` on a thread of its own; ``done`` is set when it has returned."""

    def __init__(self, audio: RollingAudio) -> None:
        self.got, self.done = [], threading.Event()
        threading.Thread(target=self._ask, args=(audio,), daemon=True).start()

    def _ask(self, audio) -> None:
        self.got.append(audio.next_window())
        self.done.set()


class Speaker:
    """Feeds a tone as speech and silence as a pause, one 20 ms frame after the other."""

    def __init__(self, audio: RollingAudio) -> None:
        self.audio, self.frames = audio, 0

    def say(self, pcm: bytes, frames: int, is_speech: bool) -> None:
        for _ in range(frames):
            self.audio.feed(pcm, is_speech, self.frames * 0.02)
            self.frames += 1


def cut_buffer():
    """A buffer of 3 s with the listener's real cut. Returns (the buffer, a Speaker that feeds it
    frame after frame, a queue that gets an item each time the buffer judges a window: how many
    of the window's frames are speech)."""
    judged = queue.Queue()

    def cut(pcm, speech):
        judged.put(sum(speech))
        return up_to_last_pause(pcm, RATE, speech=speech)

    audio = RollingAudio(RATE, window_s=3.0, min_voice_ms=100, end_at_pause=cut)
    return audio, Speaker(audio), judged


# ---- RollingAudio: the newest sound, and what of it no window held --------------------------------

def test_the_newest_window_is_handed_out_once_speech_has_arrived():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40)  # ten frames; two speech frames wake
    fed(audio, [False] * 12 + [True, True])
    window = audio.next_window()  # returns at once: the speech is there
    assert len(window.pcm) == 10 * len(FRAME)  # the last ten frames, not more
    assert window.pcm[-len(FRAME):] == bytes([13]) * len(FRAME)  # ending with the newest one
    assert abs(window.end - 13 * 0.02) < 1e-9 and abs(window.start - (4 * 0.02 - 0.02)) < 1e-9
    assert window.sample_rate == RATE and not window.cut


def test_the_wait_ends_on_new_speech_only_and_not_on_silence_or_a_click():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40)
    fed(audio, [True, True])
    assert audio.next_window() is not None
    asking = Asking(audio)
    fed(audio, [False] * 20 + [True], start=1.0)  # the old speech, silence and one speech frame (a click)
    assert not asking.done.is_set()
    fed(audio, [True], start=2.0)  # the second speech frame: the wait ends on this feed
    assert asking.done.wait(5) and abs(asking.got[0].end - 2.0) < 1e-9


def test_close_ends_the_wait_and_a_break_forgets_the_sound_and_what_was_handed_out_before_it():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40)
    fed(audio, [True, True])
    before = audio.next_window()
    assert audio.current(before)
    fed(audio, [True, True], start=0.04)
    audio.reset(0.1)  # a break in the microphone's frames at 0.1 s
    assert not audio.current(before)  # an answer about that window is not acted on
    asking = Asking(audio)
    assert not asking.done.is_set()  # the speech before the break wakes nothing
    fed(audio, [True, True], start=0.2)
    assert asking.done.wait(5) and audio.current(asking.got[0])  # sound from after it is current
    assert len(asking.got[0].pcm) == 2 * len(FRAME)  # and holds nothing from before
    asking = Asking(audio)
    audio.close()
    assert asking.done.wait(5) and asking.got == [None]


def test_a_sentence_held_back_by_the_cut_is_handed_out_whole_after_its_pause_without_more_speech():
    audio = RollingAudio(
        RATE, window_s=3.0, min_voice_ms=40,
        end_at_pause=lambda pcm, speech: up_to_last_pause(pcm, RATE, speech=speech),
    )
    speaker = Speaker(audio)
    # A sentence (0.6 s), a pause (0.3 s), a second sentence (0.6 s), and 0.1 s after its last word
    # Gemma is free: the window is cut at the pause, the second sentence is not in it.
    speaker.say(LOUD, 30, True), speaker.say(QUIET, 15, False), speaker.say(LOUD, 30, True), speaker.say(QUIET, 5, False)
    first = audio.next_window()
    assert len(first.pcm) == 45 * len(LOUD) and abs(first.end - 44 * 0.02) < 1e-9  # the first sentence and its pause
    assert first.cut  # the speaker went on after it
    asking = Asking(audio)
    speaker.say(QUIET, 4, False)  # 0.18 s after the last word: not yet a pause
    assert not asking.done.is_set()
    speaker.say(QUIET, 1, False)  # 0.2 s: the pause after the held-back sentence, and nobody has said more
    assert asking.done.wait(5)
    assert len(asking.got[0].pcm) == 85 * len(LOUD) and not asking.got[0].cut  # both sentences, whole
    assert asking.got[0].pcm[45 * len(LOUD):75 * len(LOUD)] == LOUD * 30
    # Nothing is held back now: silence alone wakes nothing.
    asking = Asking(audio)
    speaker.say(QUIET, 30, False)
    assert not asking.done.is_set()
    audio.close()
    assert asking.done.wait(5)


def test_a_window_that_holds_nothing_new_before_its_cut_is_not_handed_out_again():
    audio = RollingAudio(
        RATE, window_s=3.0, min_voice_ms=40,
        end_at_pause=lambda pcm, speech: up_to_last_pause(pcm, RATE, speech=speech),
    )
    speaker = Speaker(audio)
    speaker.say(LOUD, 30, True), speaker.say(QUIET, 15, False), speaker.say(LOUD, 10, True)  # a sentence, a pause, the next one begins
    first = audio.next_window()
    assert len(first.pcm) == 45 * len(LOUD)  # cut at the pause
    asking = Asking(audio)
    speaker.say(LOUD, 40, True)  # the speaker goes on, without a pause: a window now would end at the same cut
    assert not asking.done.is_set()
    speaker.say(QUIET, 15, False), speaker.say(LOUD, 5, True)  # a new pause, and speech after it: now there is something new
    assert asking.done.wait(5)
    assert len(asking.got[0].pcm) == 110 * len(LOUD) and asking.got[0].end > first.end  # up to the new pause
    audio.close()


def test_the_silence_in_front_of_a_sentence_that_has_just_begun_is_not_handed_out_and_the_sentence_is_whole():
    audio, speaker, judged = cut_buffer()
    asking = Asking(audio)  # Gemma is idle and waits for a window
    speaker.say(QUIET, 150, False)  # a quiet room for three seconds
    speaker.say(LOUD, 5, True)  # the first 0.1 s of a sentence
    # The buffer judged that window: 5 of its 150 frames are speech. The cut falls in front of the
    # sentence (by the voice detector: so little speech does not show its level), and before it
    # is silence alone. Handed out, it would be the only window this thread gets.
    assert judged.get(timeout=5) == 5
    speaker.say(LOUD, 25, True)  # the sentence goes on: 0.6 s in all
    speaker.say(QUIET, 10, False)  # and its pause, 0.2 s
    assert asking.done.wait(5)
    got = asking.got[0]
    assert len(got.pcm) == 150 * len(LOUD) and not got.cut
    assert got.pcm[110 * len(LOUD):140 * len(LOUD)] == LOUD * 30  # the sentence, whole
    assert got.pcm[140 * len(LOUD):] == QUIET * 10  # and the pause after it
    audio.close()


def test_a_sentence_begun_right_after_the_microphone_opened_is_not_handed_out_in_halves():
    audio, speaker, judged = cut_buffer()
    asking = Asking(audio)
    speaker.say(QUIET, 10, False)  # the microphone has run for 0.2 s
    speaker.say(LOUD, 5, True)  # and someone begins a sentence
    # The cut leaves a sound of 0.3 s as it is (less than half a second would be kept). Made as if
    # quiet had come before the first frame, it falls in front of the sentence.
    assert judged.get(timeout=5) == 5
    speaker.say(LOUD, 25, True)
    speaker.say(QUIET, 10, False)
    assert asking.done.wait(5)
    got = asking.got[0]
    assert len(got.pcm) == 50 * len(LOUD)  # everything so far
    assert got.pcm[10 * len(LOUD):40 * len(LOUD)] == LOUD * 30  # with the sentence whole
    audio.close()


def test_a_sentence_begun_right_after_a_break_in_the_sound_is_not_handed_out_in_halves():
    """This workshop's ``reset(at)``: after a break the buffer is as short as after the start."""
    audio, speaker, judged = cut_buffer()
    speaker.say(LOUD, 30, True), speaker.say(QUIET, 10, False)  # a sentence and its pause
    assert len(audio.next_window().pcm) == 40 * len(LOUD)
    while not judged.empty():  # the first window's own judgements
        judged.get_nowait()
    audio.reset(speaker.frames * 0.02)  # the microphone's buffer overflowed at this read
    speaker.frames += 2  # the sound of that read is lost; the next frame is captured after it
    asking = Asking(audio)
    speaker.say(QUIET, 10, False)
    speaker.say(LOUD, 5, True)  # 0.2 s after the break someone begins a sentence
    assert judged.get(timeout=5) == 5  # judged, and not handed out: before the cut is silence alone
    speaker.say(LOUD, 25, True)
    speaker.say(QUIET, 10, False)
    assert asking.done.wait(5)
    got = asking.got[0]
    assert len(got.pcm) == 50 * len(LOUD) and audio.current(got)  # nothing from before the break
    assert got.pcm[10 * len(LOUD):40 * len(LOUD)] == LOUD * 30  # and the sentence whole
    audio.close()


def test_silence_after_a_sentence_that_was_asked_about_is_nothing_new():
    audio, speaker, judged = cut_buffer()
    asking = Asking(audio)
    speaker.say(LOUD, 30, True)
    speaker.say(QUIET, 10, False)  # a sentence and its pause
    assert asking.done.wait(5) and len(asking.got[0].pcm) == 40 * len(LOUD)
    while not judged.empty():  # the first window's own judgements
        judged.get_nowait()
    asking = Asking(audio)
    speaker.say(QUIET, 50, False)  # a second of silence
    speaker.say(LOUD, 5, True)  # the next sentence begins
    # Before the cut lie the first sentence, which Gemma was asked about, and silence: later in
    # time than the first window, but no speech that it did not hold.
    assert judged.get(timeout=5) == 35
    speaker.say(LOUD, 25, True)
    speaker.say(QUIET, 10, False)
    assert asking.done.wait(5)
    got = asking.got[0]
    assert abs(got.end - 129 * 0.02) < 1e-9 and len(got.pcm) == 130 * len(LOUD)
    assert got.pcm[90 * len(LOUD):120 * len(LOUD)] == LOUD * 30  # the second sentence, whole
    assert abs(got.held_before_s - 0.8) < 1e-9  # the first window held its first 0.8 s
    audio.close()


def test_where_the_talk_never_stops_every_window_goes_out_at_once():
    audio, speaker, _ = cut_buffer()
    speaker.say(LOUD, 150, True)  # three seconds of talk without a pause
    first = audio.next_window()  # returns at once: nothing waits for the speaker to stop
    assert len(first.pcm) == 150 * len(LOUD) and not first.cut and first.held_before_s == 0
    speaker.say(LOUD, 5, True)  # 0.1 s more of it
    second = audio.next_window()  # at once again
    assert abs(second.end - 154 * 0.02) < 1e-9 and abs(second.held_before_s - 2.9) < 1e-9
    audio.close()


def test_no_setting_waits_for_a_length_of_talk_or_of_silence():
    assert "enough_speech_ms" not in load_settings().listening
    with pytest.raises(TypeError):
        RollingAudio(RATE, window_s=3.0, enough_speech_ms=1000)


def test_the_sound_from_an_earlier_start_is_put_in_front_of_a_window_without_changing_what_comes_next():
    audio = RollingAudio(RATE, window_s=0.2, min_voice_ms=40, history_s=0.6)  # windows of 10 frames, 30 kept
    fed(audio, [True] * 20)
    first = audio.next_window()  # frames 10 to 19
    fed(audio, [True] * 10, start=20 * 0.02)
    second = audio.next_window()  # frames 20 to 29
    whole = audio.from_start(first.start, second)
    assert len(whole.pcm) == 20 * len(FRAME) and whole.pcm == first.pcm + second.pcm
    assert abs(whole.start - first.start) < 1e-9 and whole.end == second.end and whole.id == second.id
    assert audio.from_start(second.start, second) is second  # nothing earlier asked for: the window itself
    assert len(audio.from_start(-1.0, second).pcm) == 30 * len(FRAME)  # no more than the history holds
    # What is put in front was held by an earlier window: the whole window says so.
    assert abs(second.held_before_s) < 1e-9 and abs(whole.held_before_s - 0.2) < 1e-9


# ---- CommandFilter: which answer is delivered ---------------------------------------------------------

def window(start, end, cut=False):
    return AudioWindow("w", b"", RATE, start, end, cut)


def test_a_command_is_delivered_once_while_windows_overlap_and_again_after():
    calls, learn = CommandFilter(), ("learn_stack", "", "")
    assert calls.judge(learn, window(0, 3)) == "command"
    assert calls.judge(learn, window(1, 4)) == "repeat"  # begins before the delivering window ended
    assert calls.judge(("unknown", "", ""), window(2, 5)) == "none"
    assert calls.judge(learn, window(2.9, 5.9)) == "repeat"  # still overlaps the delivering window
    assert calls.judge(learn, window(3, 6)) == "command"  # no longer holds that sound: said again
    assert calls.judge(("rebuild_stack", "", ""), window(3.5, 6.5)) == "command"  # another command
    # What is left of a sentence in later windows gives other arguments: held back by the command's name.
    assert calls.judge(("pick_place", "red cube", "box"), window(7, 10)) == "command"
    assert calls.judge(("pick_place", "cube", "box"), window(8, 11)) == "repeat"


def test_stop_is_delivered_every_time():
    calls, stop = CommandFilter(), ("stop", "", "")
    assert calls.judge(stop, window(0, 3)) == calls.judge(stop, window(1, 4)) == "command"


def test_a_pick_command_without_a_place_waits_when_the_speaker_went_on_and_the_whole_sentence_takes_its_place():
    calls = CommandFilter(extend=("pick_place",))
    half, whole = ("pick_place", "small red cube", ""), ("pick_place", "small red cube", "box")
    assert calls.judge(half, window(0.0, 1.8, cut=True)) == "waiting" and calls.waiting_since() == 0.0
    # The next window is asked about from the first one's start; its answer is the whole sentence.
    assert calls.released_by(whole) is None
    assert calls.judge(whole, window(0.0, 3.6)) == "command" and calls.waiting_since() is None
    assert calls.judge(whole, window(1.0, 4.0)) == "repeat"  # and it is delivered once


def test_a_waiting_pick_command_is_delivered_after_all_when_the_sentence_went_on_as_something_else():
    calls = CommandFilter(extend=("pick_place",))
    half, cut = ("pick_place", "ball", ""), window(0.0, 1.5, cut=True)
    assert calls.judge(half, cut) == "waiting"
    released = calls.released_by(("unknown", "", ""))  # what followed was other talk
    assert released == (half, cut) and calls.waiting_since() is None
    assert calls.judge(("unknown", "", ""), window(0.0, 3.5)) == "none"
    assert calls.judge(half, window(1.0, 4.0)) == "repeat"  # it counts as delivered from its own window


def test_a_pick_command_without_a_place_followed_by_a_pause_is_delivered_at_once_and_only_one_answer_is_waited_for():
    calls = CommandFilter(extend=("pick_place",))
    half = ("pick_place", "ball", "")
    assert calls.judge(half, window(0, 3)) == "command"  # the window was not cut: nobody went on
    assert calls.judge(half, window(5.0, 6.5, cut=True)) == "waiting"
    assert calls.released_by(half) is None
    assert calls.judge(half, window(5.0, 8.0, cut=True)) == "command"  # the second answer is delivered, cut or not


def test_a_pick_command_without_an_object_is_no_command_and_the_one_that_names_it_is_delivered():
    """ "pick up" asked about before its object is said: Gemma answers the pick without an object
    (listening_and_seeing's line in ``judge``; the answer's shape that lets Gemma write it is the
    vvla-pipeline workshop's)."""
    calls = CommandFilter(extend=("pick_place",))
    bare, named = ("pick_place", "", ""), ("pick_place", "ball", "")
    assert calls.judge(bare, window(0.0, 1.0)) == "none"
    assert calls.judge(bare, window(0.0, 1.0, cut=True)) == "none" and calls.waiting_since() is None  # it does not wait either
    # Nothing was delivered, so the window that holds the object too is no repeat.
    assert calls.judge(named, window(0.2, 2.0)) == "command"
    assert calls.judge(bare, window(1.0, 3.0)) == "none"  # and a pick without an object stays none after it
    # With a place and no object it is none as well.
    assert calls.judge(("pick_place", "", "box"), window(5.0, 8.0)) == "none"
    # A filter that was not told which commands carry an object leaves the call alone.
    assert CommandFilter().judge(bare, window(0.0, 1.0)) == "command"


# ---- a window on its way to Gemma ---------------------------------------------------------------------

TONE = np.sin(2 * np.pi * 300 * np.arange(2 * RATE) / RATE)
SPEECH, TALK = np.round(3000 * TONE).astype("<i2"), np.round(300 * TONE).astype("<i2")  # 20 dB apart
SOFT = np.round(950 * TONE).astype("<i2")  # 10 dB under the loud speech: an unstressed syllable


def _joined(*parts) -> bytes:
    """(samples, seconds) one after the other."""
    return np.concatenate([samples[: int(seconds * RATE)] for samples, seconds in parts]).tobytes()


def test_what_is_much_quieter_than_the_loud_speech_of_a_window_is_silenced():
    sound = _joined((TALK, 1.0), (SPEECH, 1.0), (TALK, 1.0))
    out = np.frombuffer(foreground(sound, RATE, 8), "<i2").reshape(-1, 320)
    kept = np.abs(out).max(axis=1) > 0
    assert kept[50:100].all()  # the command stays, whole
    assert not kept[:44].any() and not kept[106:].any()  # the talk is gone, but for 100 ms beside the command
    assert kept[45:50].all() and kept[100:105].all()
    assert np.array_equal(out[50:100].reshape(-1), SPEECH[:RATE])  # and it is not changed
    # Talk alone is the loudest there is: it stays. A gate of 0 changes nothing.
    alone = TALK[:RATE].tobytes()
    assert foreground(alone, RATE, 8) == alone and foreground(sound, RATE, 0) == sound
    assert foreground(b"", RATE, 8) == b""


def test_a_window_is_sent_up_to_the_loud_speakers_last_pause():
    def cut(*parts) -> float:  # the seconds of the window that are sent
        sound = _joined(*parts)
        sent = up_to_last_pause(sound, RATE)
        assert sound.startswith(sent)
        return len(sent) / 2 / RATE

    # A sentence, a pause of 0.24 s (background talk goes on in it), the beginning of the next
    # sentence: sent up to the end of the pause.
    assert cut((SPEECH, 1.0), (TALK, 0.24), (SPEECH, 0.6)) == pytest.approx(1.24)
    # The last pause counts, not an earlier one.
    assert cut((SPEECH, 0.6), (TALK, 0.24), (SPEECH, 0.6), (TALK, 0.24), (SPEECH, 0.4)) == pytest.approx(1.68)
    # A dip shorter than 200 ms is inside a word, and a quiet syllable is no pause: no cut. No pause: no cut.
    assert cut((SPEECH, 1.0), (TALK, 0.1), (SPEECH, 0.6)) == pytest.approx(1.7)
    assert cut((SPEECH, 1.0), (SOFT, 0.4), (SPEECH, 0.6)) == pytest.approx(2.0)
    assert cut((SPEECH, 1.0),) == pytest.approx(1.0)
    # The window ends in a pause (the speaker has stopped): sent whole.
    assert cut((SPEECH, 1.0), (TALK, 0.5)) == pytest.approx(1.5)
    # Less than half a second would be left: sent whole.
    assert cut((SPEECH, 0.2), (TALK, 0.24), (SPEECH, 1.0)) == pytest.approx(1.44)
    sound = _joined((SPEECH, 1.0), (TALK, 0.25), (SPEECH, 0.5))
    assert up_to_last_pause(sound, RATE, 0) == sound and up_to_last_pause(b"", RATE) == b""


def test_where_too_little_of_a_window_is_speech_to_show_its_level_the_voice_detector_says_where_the_pause_is():
    room = np.round(30 * np.sin(2 * np.pi * 300 * np.arange(RATE * 20 // 1000) / RATE)).astype("<i2").tobytes()

    def kept(frames_of_speech, detector=True) -> int:  # a 3 s window that ends with so much speech -> frames sent
        sound = room * (150 - frames_of_speech) + LOUD * frames_of_speech  # the room, 40 dB under the speech
        flags = [False] * (150 - frames_of_speech) + [True] * frames_of_speech
        sent = up_to_last_pause(sound, RATE, speech=flags if detector else None)
        assert sound.startswith(sent)
        return len(sent) // len(LOUD)

    # 2.9 s of a quiet room and the first 0.1 s of a sentence. One frame in thirty is speech, so the
    # level one frame in twenty exceeds is the room's: by the loudness alone there is no pause.
    assert kept(5, detector=False) == 150 and kept(7, detector=False) == 150
    # The voice detector knows where the speech began: the window is cut in front of it.
    assert kept(5) == 145 and kept(7) == 143
    # More than a twentieth is speech: the loudness decides, with the detector's word or without.
    assert kept(8) == 142 == kept(8, detector=False)
    assert kept(40) == 110 == kept(40, detector=False)
    # And there the detector's word is not used, also where it would say otherwise: talk without
    # a pause in its loudness is sent whole.
    talk = LOUD * 150
    assert up_to_last_pause(talk, RATE, speech=[False] * 100 + [True] * 50) == talk
    with pytest.raises(ValueError):
        up_to_last_pause(talk, RATE, speech=[True] * 10)  # not one word for each frame


def test_a_window_that_begins_inside_speech_is_sent_from_its_first_pause():
    def sent_from(*parts, held_before_s=0.0) -> float:  # the second from which the window is sent
        sound = _joined(*parts)
        sent = from_first_pause(sound, RATE, held_before_s=held_before_s)
        assert sound.endswith(sent)
        return (len(sound) - len(sent)) / 2 / RATE

    # The tail of a sentence (0.18 s), a pause of 0.24 s, the command: sent from the middle of the pause's first 0.2 s.
    assert sent_from((SPEECH, 0.18), (TALK, 0.24), (SPEECH, 1.6)) == pytest.approx(0.18 + 0.1)
    # It begins in a pause, or holds no pause: sent whole.
    assert sent_from((TALK, 0.3), (SPEECH, 1.0), (TALK, 0.3), (SPEECH, 1.0)) == 0
    assert sent_from((SPEECH, 2.0),) == 0
    # Only a pause at its end, or less than half a second after the pause: sent whole.
    assert sent_from((SPEECH, 1.5), (TALK, 0.6)) == 0
    assert sent_from((SPEECH, 1.0), (TALK, 0.24), (SPEECH, 0.3)) == 0
    assert from_first_pause(b"", RATE) == b""
    # The speech in front of the pause was in the previous window, and nothing loud follows:
    # that tail is not asked about again. The same shape with nothing already asked is sent whole.
    assert sent_from((SPEECH, 0.5), (TALK, 0.24), (TALK, 0.8), held_before_s=0.5) == pytest.approx(0.5 + 0.1)
    assert sent_from((SPEECH, 0.5), (TALK, 0.24), (TALK, 0.8)) == 0


def test_the_tail_of_a_sentence_that_the_window_before_held_does_not_reach_gemma_again():
    """The window's own ``held_before_s`` reaches the cut: the listener asks through ``window_wav``."""
    sound = _joined((SPEECH, 0.5), (TALK, 0.24), (TALK, 0.8))

    def seconds_sent(held_before_s) -> float:
        heard = AudioWindow("w", sound, RATE, 0.0, 1.54, held_before_s=held_before_s)
        with wave.open(io.BytesIO(window_wav(heard, quiet_gate_db=8, sent_peak=0.5, most_gain=20))) as handle:
            return handle.getnframes() / RATE

    assert seconds_sent(0.0) == pytest.approx(1.54)  # nothing asked before: as it is
    assert seconds_sent(0.5) == pytest.approx(1.54 - 0.6)  # the window before held the tail: from the pause on


def test_a_window_reaches_gemma_from_its_first_pause_without_the_background_and_at_the_measured_level():
    # The tail of the sentence before, a pause with background talk in it, then a quiet command.
    quiet_command = np.round(1000 * TONE).astype("<i2")
    background = np.round(100 * TONE).astype("<i2")  # 20 dB under the command
    sound = _joined((quiet_command, 0.18), (background, 0.24), (quiet_command, 1.0), (background, 0.5))
    wav = window_wav(AudioWindow("w", sound, RATE, 0.0, 1.92), quiet_gate_db=8, sent_peak=0.5, most_gain=20)
    with wave.open(io.BytesIO(wav)) as handle:
        assert (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) == (RATE, 1, 2)
        sent = np.frombuffer(handle.readframes(handle.getnframes()), "<i2").astype(float)
    assert len(sent) == len(sound) // 2 - int(0.28 * RATE)  # from the middle of the first pause on
    frames = np.abs(sent[: len(sent) // 320 * 320].reshape(-1, 320)).max(axis=1)
    assert abs(frames.max() - 0.5 * 32767) < 300  # the command at half of full scale (raised 16 times, under the most gain)
    assert (frames[:2] == 0).all() and (frames[-15:] == 0).all()  # the background talk is silence
