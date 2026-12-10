"""Where labs and runners run: in-process (local) or on Modal (cloud)."""

from __future__ import annotations

import tempfile
import threading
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
        self.labs: list[InProcessLab] = []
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
