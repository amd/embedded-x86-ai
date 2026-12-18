"""The look of the utilization table's card, read from the scene drawn off screen. No window on the desktop.

The card is opaque: until 2026-12-01 it let 11 % of what lay behind it through, and text behind the window
made the table hard to read. It is a dark green close to black. The window around the card stays see-through,
for the rounded corners and the shadow.

In a file of its own: every test of test_utilization_window.py ends with close_meters(), which ends a table
that is running on the desktop; this check starts and ends none.
"""

from __future__ import annotations

import json
import os
import subprocess

from utilization_machines import WORKSHOP

LOOK_CHECK = """
import json, os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QUICK_BACKEND"] = "software"
from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication, QSurfaceFormat
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickWindow  # loaded so that the scene's root arrives as a QQuickWindow
from so101_smolvla_sam3.utilization_window import SCENE, _items_by_name
surface = QSurfaceFormat.defaultFormat()
surface.setAlphaBufferSize(8)  # as the window program asks for it
QSurfaceFormat.setDefaultFormat(surface)
app = QGuiApplication([])
engine = QQmlApplicationEngine()
engine.load(QUrl.fromLocalFile(str(SCENE)))
window = engine.rootObjects()[0]
window.setProperty("rows", [])  # no row: the card's own colour is all that is drawn where the rows would be
window.show()
app.processEvents()
picture = window.grabWindow()
card = _items_by_name(window.contentItem())["card"]
def channels(colour):
    return [colour.red(), colour.green(), colour.blue(), colour.alpha()]
x, y = int(card.property("x")), int(card.property("y"))
print(json.dumps({
    "card": channels(card.property("color")),
    "inside_the_card": channels(picture.pixelColor(x + 160, y + 100)),
    "window_corner": channels(picture.pixelColor(1, 1)),
}))
"""


def test_the_card_is_an_opaque_dark_green_and_the_window_around_it_is_see_through():
    ran = subprocess.run(
        [str(WORKSHOP / ".venv" / "bin" / "python"), "-c", LOOK_CHECK],
        cwd=WORKSHOP, env={**os.environ, "PYTHONPATH": str(WORKSHOP / "src")},
        capture_output=True, text=True, timeout=120,
    )
    assert ran.returncode == 0, ran.stderr
    look = json.loads(ran.stdout.strip().splitlines()[-1])
    red, green, blue, alpha = look["card"]
    assert alpha == 255, look  # nothing behind the card shows through it
    assert look["inside_the_card"] == look["card"], look  # and that is what reaches the screen
    # A dark green close to black: green is the strongest of the three, and none is bright.
    assert green > red and green > blue and green <= 48, look
    assert look["window_corner"][3] == 0, look  # outside the card and its shadow the window draws nothing
