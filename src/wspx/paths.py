"""Where a local wspx keeps its data: the platform's data folder.

``~/Library/Application Support/wspx`` on macOS, ``%LOCALAPPDATA%\\wspx`` on Windows and
``$XDG_DATA_HOME/wspx`` (``~/.local/share/wspx``) elsewhere; ``WSPX_HOME`` overrides it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

WINDOWS = sys.platform == "win32"
MAX_PATH = 240
"""Windows' path limit is 260 characters; longer paths need the ``\\\\?\\`` prefix."""


def data_dir() -> Path:
    override = os.environ.get("WSPX_HOME")
    if override:
        return Path(override).expanduser()
    system = str(sys.platform)  # read at call time (mypy would fix it to its own platform)
    if system == "darwin":
        return Path.home() / "Library" / "Application Support" / "wspx"
    if system == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "wspx"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "wspx"


def local_store() -> Path:
    """The store a local control plane uses."""
    return data_dir() / "store"


def engines_dir() -> Path:
    """Where the engine installer keeps the environments it builds (``engines/vllm-<build>``)."""
    return data_dir() / "engines"


def long_path(path: Path) -> Path:
    """``path``, with Windows' extended-length prefix when it would pass the 260-character
    limit (a store's object paths are deep); unchanged elsewhere."""
    if not WINDOWS:
        return path
    text = str(path.absolute())
    if len(text) < MAX_PATH or text.startswith("\\\\?\\"):
        return path
    if text.startswith("\\\\"):  # a share: \\server\share → \\?\UNC\server\share
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)
