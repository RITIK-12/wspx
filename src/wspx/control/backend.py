"""Where labs and runners run: in-process (local) or on Modal (cloud)."""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from wspx.errors import LabCancelled, LabUnavailable, WspxError


@dataclass
class SessionRecord:
    id: str
    model: str
    driver: str | None = None
    task: str = ""
    gpu: str | None = None
    branch: str | None = None
    revision: str | None = None
    dtype: str = "bfloat16"
    trust_remote_code: bool = False
    engine: str = "hf"
    """What generates in the lab: ``hf`` (transformers) or ``vllm`` (beside it)."""
    driver_images: str = "auto"
    """``off`` when the driver model takes no images."""
    effort: str = "high"
    """The driver model's reasoning effort."""
    cpu: float | None = None
    memory: int | None = None
    """The lab's CPU cores and MiB (``[lab] cpu``, ``memory``)."""
    packages: list[str] = field(default_factory=list)
    """Python packages built into the lab image (``[lab] packages``)."""
    status: str = "idle"
    """starting (driver queued until the lab is up) · idle · running · paused · stopped · done · error"""
    tier: str = "cold"
    """hot · grace · cold"""
    grace_s: float = 900.0
    keep_warm: str = "auto"
    project: str = ""
    snapshot: str | None = None
    """Object id of the project snapshot the lab unpacks as its working directory."""
    created: float = 0.0
    fingerprint: str | None = None
    reason: str = ""
    load_seconds: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    tools_deny: list[str] = field(default_factory=list)
    """Tools the driver may not call (it is not offered them either)."""
    max_lab_s: float | None = None
    """GPU time this session may use, over all its labs, load time included."""
    lab_seconds: float = 0.0
    """GPU time used by labs that have stopped."""
    lab_since: float | None = None
    """When the current lab started (None while cold)."""
    name: str = ""
    """What the user calls it (``wspx sessions rename``)."""
    experiment: str = ""
    """The experiment it belongs to: the sidebar groups sessions by it (then by project)."""
    parent: str | None = None
    """The session it was forked from."""
    tags: list[str] = field(default_factory=list)
    snapshots: list[dict[str, Any]] = field(default_factory=list)
    """Every project snapshot the session ran with, oldest first: ``{snapshot, time}``."""
    runs: list[dict[str, Any]] = field(default_factory=list)
    """Each stretch of driving: ``{started, driver, from, hours}`` (``continue`` adds one)."""

    def lab_used(self, now: float) -> float:
        return self.lab_seconds + (now - self.lab_since if self.lab_since is not None else 0.0)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class LabHandle(Protocol):
    def call(
        self, tool: str, args: dict[str, Any], call_id: str, context: dict[str, Any]
    ) -> dict[str, Any]: ...

    def job(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """A background-job request (``POST /jobs``, ``GET /jobs/<id>``, …)."""
        ...

    def heartbeat(self, lease_s: float) -> dict[str, Any]: ...

    def stop(self) -> None: ...


class RunnerHandle(Protocol):
    def alive(self) -> bool: ...

    def stop(self) -> None: ...


class Backend(Protocol):
    def start_lab(self, record: SessionRecord, cancelled: Callable[[], bool]) -> LabHandle:
        """Start a lab and wait until it serves; give up (LabCancelled) once ``cancelled()``."""
        ...

    def start_runner(self, record: SessionRecord, env: dict[str, str]) -> RunnerHandle: ...

    def stop_all(self) -> int: ...


class _Poster(Protocol):
    def post(self, url: str, *, json: Any) -> Any: ...


def _post_tool(
    client: _Poster, tool: str, args: dict[str, Any], call_id: str, context: dict[str, Any]
) -> dict[str, Any]:
    """One tool call to a lab server. A failure inside the lab comes back as a failed result."""
    try:
        r = client.post(
            f"/tool/{tool}", json={"args": args, "call_id": call_id, "context": context}
        )
    except httpx.TimeoutException as exc:
        raise LabUnavailable(
            f"{tool} ran past the hour a direct call may take; run it as a background job: "
            f"jobs action=start tool={tool}"
        ) from exc
    except httpx.HTTPError as exc:
        raise LabUnavailable(f"the lab did not answer: {exc}") from exc
    if r.status_code >= 400:
        return {
            "summary": f"{tool}: the lab failed (HTTP {r.status_code}): {r.text[:300]}",
            "ok": False,
            "handles": [],
            "data": {},
        }
    data: dict[str, Any] = r.json()
    return data


def _job(
    client: Any, method: str, path: str, body: dict[str, Any] | None, **kw: Any
) -> dict[str, Any]:
    try:
        r = client.request(method, path, json=body, **kw)
    except httpx.HTTPError as exc:
        raise LabUnavailable(f"the lab did not answer: {exc}") from exc
    if r.status_code >= 400:
        raise WspxError(f"lab {path}: {r.json().get('error', r.text[:200])}")
    data: dict[str, Any] = r.json()
    return data


class HttpLab:
    """A lab reached over HTTP (a sandbox's encrypted port and connect token)."""

    def __init__(
        self,
        url: str,
        token: str | None,
        *,
        lab_token: str | None = None,
        on_stop: Callable[[], None] | None = None,
        timeout: float = 3600.0,
    ) -> None:
        headers = {"authorization": f"Bearer {token}"} if token else {}
        if lab_token:
            headers["x-wspx-lab-token"] = lab_token
        self.client = httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=timeout)
        self.on_stop = on_stop

    def call(
        self, tool: str, args: dict[str, Any], call_id: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        return _post_tool(self.client, tool, args, call_id, context)

    def job(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        return _job(self.client, method, path, body, timeout=60)

    def heartbeat(self, lease_s: float) -> dict[str, Any]:
        r = self.client.post("/heartbeat", json={"lease_s": lease_s}, timeout=30)
        r.raise_for_status()
        data: dict[str, Any] = r.json()
        return data

    def stop(self) -> None:
        if self.on_stop is not None:
            self.on_stop()
        self.client.close()


class InProcessLab:
    """A lab in this process, driven through the same server code and journal as the cloud."""

    def __init__(self, server: Any) -> None:
        from starlette.testclient import TestClient

        self.server = server
        self.client = TestClient(server.app())

    def call(
        self, tool: str, args: dict[str, Any], call_id: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        return _post_tool(self.client, tool, args, call_id, context)

    def job(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        return _job(self.client, method, path, body)

    def heartbeat(self, lease_s: float) -> dict[str, Any]:
        data: dict[str, Any] = self.client.post("/heartbeat", json={"lease_s": lease_s}).json()
        return data

    def stop(self) -> None:
        self.client.close()
        # a vLLM worker beside the lab is its own process: it would outlive the lab
        engine = getattr(getattr(self.server, "lab", None), "engine", None)
        close = getattr(engine, "close", None)
        if callable(close):
            close()


class ThreadRunner:
    def __init__(self, target: Callable[[], Any]) -> None:
        self._stop = threading.Event()
        self.thread = threading.Thread(target=target, name="wspx-runner", daemon=True)
        self.thread.start()

    def alive(self) -> bool:
        return self.thread.is_alive()

    def stop(self) -> None:
        self._stop.set()


class LocalBackend:
    """Labs and runners in this process: for development, tests and single-box self-hosting.

    ``lab_factory`` builds the Lab for a record (default: load the model with
    the HF loader). The lab still sees a read-only view of the store through an
    overlay, so the journal path is exercised exactly as in the cloud.
    """

    def __init__(
        self,
        store_root: str | Path,
        *,
        lab_factory: Callable[[SessionRecord, Any], Any] | None = None,
        runner_factory: Callable[[SessionRecord, dict[str, str]], Callable[[], Any]] | None = None,
    ) -> None:
        self.store_root = Path(store_root)
        self.lab_factory = lab_factory
        self.runner_factory = runner_factory
        self.labs: list[Any] = []
        """InProcessLab, or HttpLab for a ProcessBackend."""
        self.runners: list[ThreadRunner] = []

    def start_lab(
        self, record: SessionRecord, cancelled: Callable[[], bool] = lambda: False
    ) -> LabHandle:
        from wspx.lab.server import LabServer
        from wspx.store.overlay import OverlayStore

        overlay = OverlayStore(self.store_root, tempfile.mkdtemp(prefix=f"wspx-{record.id}-"))
        lab = (
            self.lab_factory(record, overlay)
            if self.lab_factory is not None
            else _load_lab(record, overlay)
        )
        handle = InProcessLab(LabServer(lab, exit_on_lapse=False))
        if cancelled():
            handle.stop()
            raise LabCancelled(f"{record.id}'s lab was stopped while it started")
        self.labs.append(handle)
        return handle

    def start_runner(self, record: SessionRecord, env: dict[str, str]) -> RunnerHandle:
        if self.runner_factory is None:
            from wspx.driver.run import run_from_env

            def target() -> Any:
                return run_from_env(env)
        else:
            target = self.runner_factory(record, env)
        runner = ThreadRunner(target)
        self.runners.append(runner)
        return runner

    def stop_all(self) -> int:
        for lab in self.labs:
            lab.stop()
        n = len(self.labs)
        self.labs.clear()
        return n


SECRET_ENV = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "WSPX_TOKEN",
    "WSPX_API_TOKEN",
    "WSPX_GATEWAY_SECRET",
    "WSPX_ADMIN_TOKEN",
)
"""Kept from a local lab's environment: the lab runs the driver's and the project's code,
and only the gateway holds provider keys (``HF_TOKEN`` stays: the lab downloads the model)."""


def lab_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """This process's environment without its secrets, plus ``extra``."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in SECRET_ENV and not (k.startswith("WSPX_COMPAT_") and k.endswith("_KEY"))
    }
    return {**env, **(extra or {})}


class ProcessBackend(LocalBackend):
    """Each session's lab in its own process on this machine (``wspx up``): a lab that crashes
    or runs out of memory takes only itself down, stopping it frees its memory and stops its
    vLLM, and it never sees the provider keys. Drivers stay threads: they only make HTTP
    calls through the gateway."""

    def __init__(
        self,
        store_root: str | Path,
        *,
        python: str | None = None,
        ready_timeout: float = 3600.0,
        **kw: Any,
    ) -> None:
        super().__init__(store_root, **kw)
        self.python = python or sys.executable
        self.ready_timeout = ready_timeout
        """Long: a lab downloads its model before it serves."""

    def start_lab(
        self, record: SessionRecord, cancelled: Callable[[], bool] = lambda: False
    ) -> LabHandle:
        from wspx import procs

        root = Path(tempfile.mkdtemp(prefix=f"wspx-{record.id}-"))
        port = _free_port()
        token = secrets.token_urlsafe(24)
        args = [
            self.python,
            "-m",
            "wspx.lab.server",
            "--model",
            record.model,
            "--session",
            record.id,
            "--store",
            str(self.store_root),
            "--overlay",
            str(root / "overlay"),
            "--workdir",
            str(root / "work"),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            record.dtype,
            "--download",
        ]
        if record.revision:
            args += ["--revision", record.revision]
        if record.branch:
            args += ["--branch", record.branch]
        if record.snapshot:
            args += ["--snapshot", record.snapshot]
        if record.trust_remote_code:
            args.append("--trust-remote-code")
        if record.engine == "hf":
            args += ["--engine", "hf"]
        from wspx.control.local import leader_is_local

        if leader_is_local(record.driver):
            args.append("--local-leader")  # the lab checks the model fits beside it
        (root / "work").mkdir()
        log_path = root / "lab.log"
        log = log_path.open("wb")
        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=lab_env({"WSPX_LAB_TOKEN": token}),
            **procs.group_kwargs(),
        )

        def stop() -> None:
            procs.stop(proc, timeout=30)
            procs.terminate(proc, force=True)
            log.close()
            shutil.rmtree(root, ignore_errors=True)

        lab = HttpLab(f"http://127.0.0.1:{port}", None, lab_token=token, on_stop=stop)
        deadline = time.monotonic() + self.ready_timeout
        while True:
            if cancelled():
                lab.stop()
                raise LabCancelled(f"{record.id}'s lab was stopped while it started")
            if proc.poll() is not None:
                tail = log_path.read_bytes()[-2000:].decode(errors="replace")
                lab.stop()
                raise RuntimeError(f"lab exited while loading: {tail}")
            try:
                if lab.client.get("/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                lab.stop()
                raise RuntimeError(
                    f"lab did not become ready in {self.ready_timeout / 60:.0f} minutes"
                )
            time.sleep(0.5)
        self.labs.append(lab)
        return lab


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def _load_lab(record: SessionRecord, store: Any) -> Any:
    """The session's lab, opened as cloud labs open theirs (:func:`wspx.lab.server.open_lab`),
    fetching the model when it is not cached yet."""
    from wspx.config import WspxConfig
    from wspx.lab.server import open_lab

    workdir = project_workdir(record, store)
    config = WspxConfig.discover(workdir) if workdir else WspxConfig()
    if record.engine == "hf":  # as a cloud session gets the lab image without vLLM
        config = config.model_copy(update={"lab": config.lab.model_copy(update={"engine": "hf"})})
    lab = open_lab(
        store,
        model=record.model,
        session=record.id,
        branch=record.branch,
        workdir=workdir,
        config=config,
        dtype=record.dtype,
        trust_remote_code=record.trust_remote_code,
        revision=record.revision,
        local_only=False,
        scratch=workdir is not None,
    )
    record.fingerprint = lab.ir.fingerprint
    return lab


def project_workdir(record: SessionRecord, store: Any) -> Path | None:
    """Unpack the session's project snapshot into a fresh working directory, if it has one."""
    if not record.snapshot:
        return None
    from wspx.project import extract

    return extract(
        store.objects.get(record.snapshot), tempfile.mkdtemp(prefix=f"wspx-{record.id}-work-")
    )
