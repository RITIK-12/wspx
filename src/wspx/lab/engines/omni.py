"""Renders on vLLM-Omni, beside the lab.

vLLM-Omni is the vLLM project's engine for image and video generation. It runs in an
environment of its own (``wspx engines install`` builds it where the machine supports it),
so the lab starts :mod:`omni_worker` with that environment's Python and talks to it over
pipes.

Edits reach it by a restart: the worker serves a pipeline folder, and when the lab's
weights change it is started again on a folder with the edited weights. That folder links
every file of the base pipeline except the shards an edit touched, which are rewritten (and
each patched tensor checked against its hash), so an edit costs the changed shards and a
reload, not a copy of the model. vLLM-Omni's LoRA path could take low-rank edits without a
restart, but it does not yet bind every Wan2.2 layer wspx edits, on both experts.

Probes and edits use the lab's own copy of the pipeline, as they do with Diffusers.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import queue
import shutil
import subprocess
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from wspx import procs
from wspx.errors import WspxError

WORKER = Path(__file__).with_name("omni_worker.py")
START_TIMEOUT = 3600.0
"""Seconds for the worker to load a pipeline: a 14B two-expert model from disk takes minutes."""
RENDER_TIMEOUT = 3600.0


class OmniRenderer:
    """One vLLM-Omni worker serving one weight state at a time."""

    name = "vllm-omni"

    def __init__(
        self,
        python: str,
        root: Path,
        *,
        options: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
        start_timeout: float = START_TIMEOUT,
        render_timeout: float = RENDER_TIMEOUT,
    ) -> None:
        self.python = python
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.options = dict(options or {})
        """More ``Omni(...)`` arguments (the scheduler's ``flow_shift``)."""
        self.env = env
        self.start_timeout = start_timeout
        self.render_timeout = render_timeout
        self.log = self.root / "omni.log"
        self.proc: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.serving: str | None = None
        """The tree key whose weights the worker has loaded."""
        self.starts = 0
        self.dropped: set[str] = set()
        """Sampling settings this vLLM-Omni does not take (reported once)."""

    # ------------------------------------------------------------------ the worker

    def serve(self, key: str, folder: Path) -> bool:
        """Have the worker serve ``folder``, the weights of tree ``key``: started again when
        it serves other weights or has stopped. True when it (re)started."""
        if self.serving == key and self.proc is not None and self.proc.poll() is None:
            return False
        self.stop()
        # -P: not the worker's folder first on the path, where wspx's engines/vllm.py would
        # stand in for vLLM when vLLM-Omni imports it (seen on Modal: "No module pyarrow")
        cmd = [self.python, "-P", str(WORKER), str(folder), "--options", json.dumps(self.options)]
        with self.log.open("ab") as log:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                env=self.env,
                **procs.group_kwargs(),
            )
        self.lines = queue.Queue()
        out = self.proc.stdout
        assert out is not None
        lines = self.lines

        def pump() -> None:
            for line in out:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, daemon=True, name="wspx-omni-out").start()
        hello = self._read(self.start_timeout, what="start")
        if not hello.get("ready"):
            self.stop()
            raise WspxError(
                f"vLLM-Omni did not start on {folder.name}: {hello.get('error')}{self._tail()}"
            )
        self.serving = key
        self.starts += 1
        return True

    def render(self, request: dict[str, Any]) -> tuple[np.ndarray, bool]:
        """Frames (``[frames, h, w, 3]`` uint8) and whether every value was finite, for one
        request (prompt, negative, image and last_image paths, height, width, frames,
        steps, guidance, seed, and ``extra`` sampling settings it may not take)."""
        if self.proc is None or self.proc.poll() is not None:
            raise WspxError("vLLM-Omni is not running")
        out = self.root / f"frames-{uuid.uuid4().hex[:12]}.npy"
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps({**request, "op": "render", "out": str(out)}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise WspxError(f"vLLM-Omni stopped: {exc}{self._tail()}") from exc
        answer = self._read(self.render_timeout, what="render")
        if not answer.get("ok"):
            raise WspxError(f"vLLM-Omni: {answer.get('error')}")
        self.dropped.update(answer.get("dropped") or [])
        try:
            frames = np.load(out)
        finally:
            out.unlink(missing_ok=True)
        return frames, bool(answer.get("finite", True))

    def _read(self, timeout: float, *, what: str) -> dict[str, Any]:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.stop()
            raise WspxError(
                f"vLLM-Omni did not {what} within {timeout:.0f}s{self._tail()}"
            ) from None
        if line is None:
            raise WspxError(f"vLLM-Omni stopped during {what}{self._tail()}")
        try:
            data: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError:
            raise WspxError(f"vLLM-Omni wrote {line[:200]!r}") from None
        return data

    def _tail(self, n: int = 12) -> str:
        with contextlib.suppress(OSError):
            lines = self.log.read_text(errors="replace").strip().splitlines()[-n:]
            if lines:
                return f"\n{self.log}:\n" + "\n".join(lines)
        return ""

    def stop(self) -> None:
        proc, self.proc, self.serving = self.proc, None, None
        if proc is None:
            return
        if proc.poll() is None and proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                proc.stdin.flush()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=30)
        procs.stop(proc, timeout=30)
        procs.terminate(proc, force=True)  # what it started, if it outlived it

    def close(self) -> None:
        self.stop()
        for folder in self.root.glob("weights-*"):
            shutil.rmtree(folder, ignore_errors=True)

    # ------------------------------------------------------------------ weights and inputs

    def weights(self, key: str, write: Callable[[Path], None]) -> Path:
        """The folder with tree ``key``'s weights, written by ``write`` (into an empty
        folder) the first time; folders of other trees are removed, so one edited copy is
        kept at a time."""
        folder = self.root / f"weights-{key[:24]}"
        if not (folder / "model_index.json").exists():
            shutil.rmtree(folder, ignore_errors=True)  # a write that did not finish
            tmp = self.root / f".weights-{uuid.uuid4().hex[:8]}"
            try:
                write(tmp)
                os.replace(tmp, folder)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        for other in self.root.glob("weights-*"):
            if other != folder and other.name != f"weights-{(self.serving or '')[:24]}":
                shutil.rmtree(other, ignore_errors=True)
        return folder

    def image(self, data: bytes) -> str:
        """A path the worker can open for an input picture."""
        folder = self.root / "inputs"
        folder.mkdir(exist_ok=True)
        path = folder / hashlib.sha256(data).hexdigest()[:24]
        if not path.exists():
            path.write_bytes(data)
        return str(path)

    def describe(self) -> str:
        note = (
            f"vLLM-Omni renders ({self.python}); an edit restarts it on the edited weights "
            "(the shards it touched rewritten, the rest linked)"
        )
        if self.dropped:
            note += f"; this vLLM-Omni takes no {', '.join(sorted(self.dropped))}"
        return note


def options_for(pipe: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """What vLLM-Omni should be told so its renders follow the pipeline's own configuration:
    ``Omni(...)`` options (the scheduler's flow shift) and sampling settings (Wan2.2's
    boundary between its experts)."""
    options: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    scheduler = getattr(pipe, "scheduler", None)
    shift = getattr(getattr(scheduler, "config", None), "get", lambda _k: None)("flow_shift")
    if shift is not None:
        options["flow_shift"] = float(shift)
    config: Any = getattr(pipe, "config", None)
    ratio = config.get("boundary_ratio") if hasattr(config, "get") else None
    if ratio is not None:
        extra["boundary_ratio"] = float(ratio)
    return options, extra
