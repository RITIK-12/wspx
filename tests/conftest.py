"""Every test computes on the CPU unless it asks for a device (``tests/lab/test_devices.py``),
so results do not depend on whether the machine running them has a GPU."""

from __future__ import annotations

import os

os.environ.setdefault("WSPX_DEVICE", "cpu")
