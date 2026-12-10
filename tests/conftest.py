"""Every test computes on the CPU unless it asks for a device (``tests/lab/test_devices.py``),
so results do not depend on whether the machine running them has a GPU; and no test reads or
writes the real OS keychain (tests of local keys put a fake one in its place)."""

from __future__ import annotations

import os

os.environ.setdefault("WSPX_DEVICE", "cpu")
os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
