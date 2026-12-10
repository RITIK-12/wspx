"""Child processes in a group of their own, so stopping one stops what it started too (vLLM's
engine process, a CLI agent's tools): process groups on POSIX, a new process group and
``taskkill /T`` on Windows."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from typing import Any

WINDOWS = sys.platform == "win32"


def group_kwargs() -> dict[str, Any]:
    """``Popen`` arguments that start the child in a group of its own."""
    if WINDOWS:
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)}
    return {"start_new_session": True}


def terminate(proc: subprocess.Popen[Any], *, force: bool = False) -> None:
    """Ask the child's whole group to stop, or with ``force`` make it. A group that is gone
    already is not an error."""
    if proc.pid <= 0:
        return
    if WINDOWS:
        argv = ["taskkill", "/PID", str(proc.pid), "/T", *(["/F"] if force else [])]
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(argv, capture_output=True, timeout=30, check=False)
        return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)


def stop(proc: subprocess.Popen[Any], *, timeout: float = 20.0) -> None:
    """Stop the child's group: asked first, then made to after ``timeout`` seconds."""
    if proc.poll() is not None:
        return
    terminate(proc)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        terminate(proc, force=True)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=timeout)
