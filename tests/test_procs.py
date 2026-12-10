"""Stopping a child stops what it started (vLLM's engine process, a CLI agent's tools)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from wspx import procs

GRANDCHILD = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(60)
"""


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.skipif(procs.WINDOWS, reason="POSIX process groups")
@pytest.mark.parametrize("stubborn", [False, True])
def test_stop_ends_the_whole_group(tmp_path: Path, stubborn: bool) -> None:
    script = GRANDCHILD
    if stubborn:  # ignores the polite signal: stop must force it after the timeout
        script = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + script
    pidfile = tmp_path / "pid"
    proc = subprocess.Popen([sys.executable, "-c", script, str(pidfile)], **procs.group_kwargs())
    deadline = time.monotonic() + 20
    while not pidfile.exists() or not pidfile.read_text():
        assert time.monotonic() < deadline, "the child never started its own child"
        time.sleep(0.05)
    grandchild = int(pidfile.read_text())
    procs.stop(proc, timeout=1.0)
    assert proc.poll() is not None
    deadline = time.monotonic() + 10
    while alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(grandchild)


def test_stopping_a_finished_process_is_quiet() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"], **procs.group_kwargs())
    proc.wait()
    procs.stop(proc)
    procs.terminate(proc, force=True)


def test_windows_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(procs, "WINDOWS", True)
    assert "creationflags" in procs.group_kwargs()
    ran: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **_: ran.append(argv))

    class Proc:
        pid = 4321

    procs.terminate(Proc(), force=True)  # type: ignore[arg-type]
    assert ran == [["taskkill", "/PID", "4321", "/T", "/F"]]
