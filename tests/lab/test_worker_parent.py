"""The vLLM worker stops once the lab that started it is gone (a lab killed outright cannot
stop it, and it would keep holding the GPU)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import wspx.lab.engines

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="vLLM runs on POSIX only")

WORKER = Path(wspx.lab.engines.__file__).parent / "vllm_worker.py"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_the_worker_exits_with_its_lab(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    child = textwrap.dedent(
        f"""
        import importlib.util, time
        spec = importlib.util.spec_from_file_location("worker", {str(WORKER)!r})
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        worker.exit_with_parent(0.1)
        open({str(tmp_path / "ready")!r}, "w").close()
        time.sleep(60)
        """
    )
    parent = textwrap.dedent(
        f"""
        import subprocess, sys, time, pathlib
        proc = subprocess.Popen([sys.executable, "-c", {child!r}], start_new_session=True)
        pathlib.Path({str(pid_file)!r}).write_text(str(proc.pid))
        time.sleep(60)
        """
    )
    lab = subprocess.Popen([sys.executable, "-c", parent])
    deadline = time.monotonic() + 30
    while not pid_file.exists() or not pid_file.read_text():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    worker = int(pid_file.read_text())
    while not (tmp_path / "ready").exists():  # the worker is watching
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert alive(worker)
    lab.send_signal(signal.SIGKILL)
    lab.wait()
    deadline = time.monotonic() + 10
    while alive(worker):
        assert time.monotonic() < deadline, "the worker outlived its lab"
        time.sleep(0.05)
