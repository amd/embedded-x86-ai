"""The machines whose sources the utilization tests expect to be complete, in one place.

On a machine named here a missing source fails a test with its reason; it is not skipped. The thresholds
are what step 0 of the plan of 2026-11-22 measured on that machine (TESTING_LEDGER.md of that day).
"""

from __future__ import annotations

import socket
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]

MACHINES = {
    "xdetgmeinde-lx01": {
        # AMD Ryzen AI Max+ PRO 395, 32 logical processors, GNOME 46 on Wayland, X11 display ":0".
        "logical_processors": 32,
        # The table's caption: /proc/cpuinfo's model name without " w/ Radeon 8060S".
        "apu_name": "AMD RYZEN AI MAX+ PRO 395",
        "metrics_format": (3, 0),
        "npu_device": "/dev/accel/accel0",
        "has_display": True,
        # Firmware all-core power at 99.5 to 99.8 % utilization: 23.4 to 24.8 W (step 0, item 3); at
        # idle 5 to 10 W. A reading 2.5 s into the load, with the 1 s filter, must be above this.
        "cpu_power_full_load_w": 18.0,
        # gpu_busy_percent follows radeontop within 5 points at 30 and 70 % duty (step 0, item 2); a
        # matrix-multiplication loop without pause must read at least this.
        "gpu_busy_full_load_percent": 50.0,
        # ... and at least this many points above the reading before the load. On 2026-11-22 the
        # reading went from 2 to 91 % (TESTING_LEDGER.md of that day). The desktop alone, with an
        # editor drawing on the screen, reads 12 to 20 % (2026-12-14: the window manager, the
        # editor's drawing process and the X server, by the driver's per-process counters), so the
        # test asks for the rise and no longer for a reading under 10 % before its load (the user's
        # choice, 2026-12-14). A compute job that already fills the graphics leaves no such rise.
        "gpu_busy_rise_points": 30.0,
        # YOLO26s on the NPU: columns 32, 58, 77 to 78 % while the load ran, power 1.24 W mean
        # (step 0, item 1). Measured once by hand. The automated NPU load test was removed on
        # 2026-11-22 with the NPU runtime it borrowed from outside this workshop; no test reads
        # these two yet. Since 2026-11-23 the workshop has an NPU load of its own, Gemma 4 on
        # FastFlowLM, but it holds every column at 97 to 99 % and about 2.2 W for as long as the
        # model is loaded, requests or not (TESTING_LEDGER.md, 2026-11-23), so a load test would
        # read the held context, not the work; none is written.
        "npu_columns_mean_under_load_percent": 30.0,
        "npu_power_under_load_w": 0.5,
    },
}


def this_machine() -> dict | None:
    """The table row of the machine the tests run on, or None."""
    return MACHINES.get(socket.gethostname())
