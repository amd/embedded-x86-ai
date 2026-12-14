"""The scoring of the spoken track (tests/spoken_track.py) on hand-written runs. No model.

From the reference, ~/GitHub/listening_and_seeing (tests/test_score.py at its commit 3853d9d).
"""

from __future__ import annotations

from spoken_track import score, spread

LEARN, PICK, STOP = ("learn_stack", "", ""), ("pick_place", "red cube", "box"), ("stop", "", "")
SPOKEN = [
    {"say": "learn the stack", "call": LEARN, "end_s": 10.0},
    {"say": "put the red cube in the box", "call": PICK, "end_s": 20.0},
    {"say": "who built this stack", "call": None, "end_s": 30.0},
    {"say": "stop robot", "call": STOP, "end_s": 40.0},
]


def test_delivered_late_wrong_and_false_commands_are_told_apart():
    result = score(SPOKEN, [
        {"at_s": 11.5, "call": LEARN},
        {"at_s": 22.0, "call": ("pick_place", "cube", "box")},  # the wrong object: not that sentence's command
        {"at_s": 31.0, "call": LEARN},  # nobody said it
        {"at_s": 41.2, "call": STOP}, {"at_s": 42.9, "call": STOP},  # stop twice: one command, no false one
    ])
    assert [(row["delivered"], row["delay_s"]) for row in result["rows"]] == [
        (True, 1.5), (False, None), (False, None), (True, 1.2)]
    assert [delivery["at_s"] for delivery in result["false_commands"]] == [22.0, 31.0]
    assert result["summary"] == {"commands_spoken": 3, "commands_delivered": 2,
                                 "delay_s_min_median_max": [1.2, 1.35, 1.5], "false_commands": 2}


def test_a_command_may_come_a_little_before_its_last_word_and_not_ten_seconds_after():
    early = score(SPOKEN[:1], [{"at_s": 9.4, "call": LEARN}])
    assert early["rows"][0]["delay_s"] == -0.6 and not early["false_commands"]
    late = score(SPOKEN[:1], [{"at_s": 20.5, "call": LEARN}])
    assert not late["rows"][0]["delivered"] and len(late["false_commands"]) == 1
    nothing = score(SPOKEN, [])
    assert nothing["summary"]["commands_delivered"] == 0 and nothing["summary"]["delay_s_min_median_max"] is None
    assert spread([3, 1, 2]) == [1, 2, 3] and spread([]) is None
