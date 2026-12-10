"""The control plane's HTTP app: REST API, SSE timelines, hook ingest, MCP and the UI.

Who may call what:

* the **user token** (CLI, UI, MCP clients) may do anything the user can;
* a **runner token** may only call tools, post events and read commands and
  the workspace for its own session;
* nobody but the user reaches limits, kill and resume. No agent tool exposes them.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from wspx import __version__
from wspx import project as project_snapshot
from wspx.auth import TokenError, check_bearer, verify
from wspx.config import Effort
from wspx.control.backend import Backend
from wspx.control.gateway_client import GatewayAdmin
from wspx.control.mcp_server import build_server
from wspx.control.media import MediaCache
from wspx.control.sessions import SessionManager
from wspx.control.tracedb import TraceDB
from wspx.errors import WspxError
from wspx.store import Store
from wspx.store.objects import is_oid, oid_of

PROVIDER_CAPS = {
    "anthropic": "https://platform.claude.com/settings/limits",
    "openai": "https://platform.openai.com/settings/organization/limits",
    "google": "https://aistudio.google.com/spend",
    "modal": "https://modal.com/settings/usage",
}
_CALL_RE = re.compile(r"\[call (c_[0-9a-f]+)\]")


@dataclass
class ControlSettings:
    store_root: str
    api_token: str
    secret: str
    """Shared with the gateway; signs runner and LLM session tokens."""
    gateway_url: str = ""
    gateway_admin_token: str = ""
    public_url: str = ""
    tick_seconds: float = 30.0
    private_root: str = ""
    """The control plane's own folder (trace, labels, graded runs, the open model's full
    records), which no lab mounts. Default: a folder beside the store."""
    deny_tools: tuple[str, ...] = ()
    """Tools turned off for every session's driver (locally: ``run``, unless
    ``--allow-run``)."""
    allow_project_tools: bool = True
    """Whether sessions may bring project tools (code that runs in the lab)."""

    @property
    def private(self) -> Path:
        if self.private_root:
            return Path(self.private_root)
        store = Path(self.store_root)
        return store.parent / f"{store.name}-private"

    @classmethod
    def from_env(cls) -> ControlSettings:
        return cls(
            private_root=os.environ.get("WSPX_PRIVATE")
            or ("/private" if Path("/private").is_dir() else ""),
            store_root=os.environ.get("WSPX_STORE", "/store"),
            api_token=os.environ["WSPX_API_TOKEN"],
            secret=os.environ["WSPX_GATEWAY_SECRET"],
            gateway_url=os.environ.get("WSPX_GATEWAY_URL", ""),
            gateway_admin_token=os.environ.get("WSPX_ADMIN_TOKEN", ""),
            public_url=os.environ.get("WSPX_PUBLIC_URL", ""),
        )


class NewSession(BaseModel):
    model: str
    driver: str | None = None
    task: str = ""
    gpu: str | None = None
    branch: str | None = None
    revision: str | None = None
    dtype: str = "bfloat16"
    trust_remote_code: bool = False
    engine: Literal["auto", "hf", "vllm", "vllm-omni"] = "auto"
    driver_images: Literal["auto", "off"] = "auto"
    effort: Effort = "high"
    cpu: float | None = Field(None, gt=0, le=64)
    memory: int | None = Field(None, gt=0, le=1_048_576)
    packages: list[str] = Field(default_factory=list, max_length=64)
    grace_s: float = Field(900.0, ge=0)
    keep_warm: str = "auto"
    project: str = ""
    snapshot: str | None = Field(None, pattern=r"^sha256:[0-9a-f]{64}$")
    tools_deny: list[str] = Field(default_factory=list)
    max_lab_s: float | None = Field(None, gt=0)
    name: str = ""
    experiment: str = ""
    tags: list[str] = Field(default_factory=list, max_length=32)
    hours: float | None = Field(None, gt=0, description="The driver's wall-clock time.")
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    """Images and files for the task, from ``POST /api/attachments``."""
    tools: list[dict[str, Any]] = Field(default_factory=list)
    """The project's own tools (``[[driver.tools]]``)."""
    mcp: list[dict[str, Any]] = Field(default_factory=list)
    """Remote MCP servers and the tools of theirs allowed (``[[driver.mcp]]``)."""


class ToolCall(BaseModel):
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None
    turn: int | None = None
    source: str = "driver"


def create_app(
    settings: ControlSettings,
    backend: Backend,
    *,
    gateway: GatewayAdmin | None = None,
    start_ticker: bool = True,
) -> FastAPI:
    store = Store(settings.store_root)
    private = settings.private
    trace = TraceDB(_trace_path(Path(settings.store_root), private))
    media_cache = MediaCache()
    if gateway is None and settings.gateway_url and settings.gateway_admin_token:
        gateway = GatewayAdmin(settings.gateway_url, settings.gateway_admin_token)
    manager = SessionManager(
        store,
        trace,
        backend,
        gateway=gateway,
        secret=settings.secret,
        control_url=settings.public_url,
        gateway_url=settings.gateway_url,
        private=private,
        deny_tools=settings.deny_tools,
        allow_project_tools=settings.allow_project_tools,
    )

    def bearer(request: Request) -> str | None:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:]
        return request.query_params.get("token")

    def user(request: Request) -> None:
        if not check_bearer(settings.api_token, bearer(request)):
            raise HTTPException(401, "user token required")

    def session_caller(request: Request) -> str:
        """``"user"`` or ``"runner"``; a runner token only works for its own session."""
        token = bearer(request)
        if check_bearer(settings.api_token, token):
            return "user"
        try:
            claims = verify(settings.secret, token or "", scope="runner")
        except TokenError:
            raise HTTPException(401, "token required") from None
        if claims.session != request.path_params.get("sid"):
            raise HTTPException(403, "this runner token is for another session")
        return "runner"

    def guarded(fn: Callable[..., Any]) -> Any:
        try:
            return fn()
        except WspxError as exc:
            raise HTTPException(400, str(exc)) from None

    async def offload(fn: Callable[..., Any]) -> Any:
        """``guarded`` on a worker thread: for async endpoints whose work blocks (Modal, I/O)."""
        return await run_in_threadpool(guarded, fn)

    # ------------------------------------------------------------------ MCP

    def mcp_fetch(session: str, oid: str) -> tuple[bytes, str]:
        return manager.attachment(session, oid)

    def mcp_call(
        session: str | None, name: str, args: dict[str, Any], meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        meta = meta or {}
        source = "driver" if meta.get("source") == "driver" else "mcp"
        if session is None:
            running = [
                r.id
                for r in manager.records.values()
                if r.status in ("starting", "idle", "running")
            ]
            if len(running) != 1:
                return {
                    "summary": "pick a session: set the X-Wspx-Session header (see `wspx connect`)",
                    "ok": False,
                }
            session = running[0]
        try:
            context = {"request_meta": meta["request_meta"]} if meta.get("request_meta") else None
            return {
                **manager.tool(session, name, args, source=source, context=context),
                "session": session,
            }
        except WspxError as exc:
            return {"summary": str(exc), "ok": False}

    def mcp_tools_for(session: str | None) -> list[dict[str, Any]]:
        """What a session's driver is offered: wspx's tools without the denied ones, plus the
        project's own tools and its allowed remote MCP tools."""
        from wspx.tools import mcp_tools

        if session is None or session not in manager.records:
            return mcp_tools()
        record = manager.records[session]
        out = [t for t in mcp_tools() if t["name"] not in record.tools_deny]
        for extra in manager.extra_tools(record).values():
            offered = extra.offered()
            if offered["name"] in record.tools_deny:
                continue
            out.append(
                {
                    "name": offered["name"],
                    "description": offered.get("description", ""),
                    "inputSchema": offered.get("parameters") or {"type": "object"},
                }
            )
        return out

    from mcp.server.transport_security import TransportSecuritySettings

    mcp_server = build_server(mcp_call, fetch=mcp_fetch, tools_for=mcp_tools_for)
    mcp_inner = mcp_server.streamable_http_app(
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    async def mcp_app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            auth = headers.get("authorization", "")
            token = auth[7:] if auth.lower().startswith("bearer ") else None
            trusted: list[tuple[bytes, bytes]] = []
            if not check_bearer(settings.api_token, token):
                # a session's own CLI driver: its runner token binds it to that session
                try:
                    claims = verify(settings.secret, token or "", scope="runner")
                except TokenError:
                    response = JSONResponse({"error": "token required"}, status_code=401)
                    await response(scope, receive, send)
                    return
                trusted = [
                    (b"x-wspx-session", claims.session.encode()),
                    (b"x-wspx-source", b"driver"),
                ]
            kept = [
                (k, v)
                for k, v in scope.get("headers", [])
                if k.lower() not in (b"x-wspx-source",)
                and not (trusted and k.lower() == b"x-wspx-session")
            ]
            scope = {**scope, "headers": kept + trusted}
            if trusted:  # a query parameter cannot move a runner to another session
                scope["query_string"] = b""
        await mcp_inner(scope, receive, send)

    # ------------------------------------------------------------------ lifecycle

    stop = threading.Event()

    def ticker() -> None:
        manager.sync_halt()  # here, not at import: a cold gateway must not delay startup
        while not stop.wait(settings.tick_seconds):
            try:
                manager.tick()
            except Exception as exc:
                print(f"wspx control: tick failed: {exc}", flush=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with mcp_inner.router.lifespan_context(mcp_inner):
            thread = threading.Thread(target=ticker, daemon=True) if start_ticker else None
            if thread is not None:
                thread.start()
            yield
            stop.set()

    app = FastAPI(
        title="wspx", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.state.manager = manager
    app.state.trace = trace
    app.mount("/mcp", mcp_app)

    # ------------------------------------------------------------------ sessions

    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "halted": manager.halted}

    @app.get("/api/sessions", dependencies=[Depends(user)])
    def list_sessions() -> dict[str, Any]:
        return {"sessions": [r.to_dict() for r in manager.records.values()]}

    @app.post("/api/sessions", dependencies=[Depends(user)])
    def new_session(body: NewSession) -> dict[str, Any]:
        data = body.model_dump()
        hours = data.pop("hours", None)
        record = guarded(lambda: manager.create(**data, hours=hours))
        return record.to_dict()  # type: ignore[no-any-return]

    @app.patch("/api/sessions/{sid}", dependencies=[Depends(user)])
    async def update_session(sid: str, request: Request) -> dict[str, Any]:
        """Rename a session, or set its experiment or tags."""
        body = await request.json()
        record = await offload(lambda: manager.update(sid, body))
        return record.to_dict()  # type: ignore[no-any-return]

    @app.post("/api/projects", dependencies=[Depends(user)])
    async def upload_project(request: Request) -> dict[str, Any]:
        """Store a project snapshot (a gzipped tar from ``wspx.project``) by content hash."""
        data = await request.body()
        if len(data) > project_snapshot.MAX_BYTES:
            raise HTTPException(413, "project snapshot too large")
        infos = await offload(lambda: project_snapshot.members(data))
        return {"snapshot": await offload(lambda: store.objects.put(data)), "files": len(infos)}

    @app.post("/api/objects/missing", dependencies=[Depends(user)])
    async def missing_objects(request: Request) -> dict[str, Any]:
        """Which of these content ids the store lacks (for chunked project uploads)."""
        oids = (await request.json()).get("oids") or []
        if not isinstance(oids, list) or len(oids) > 20_000:
            raise HTTPException(400, "oids: a list of at most 20,000 ids")
        return {
            "missing": [o for o in dict.fromkeys(oids) if not (is_oid(o) and store.objects.has(o))]
        }

    @app.put("/api/objects/{oid}", dependencies=[Depends(user)])
    async def put_object(oid: str, request: Request) -> dict[str, Any]:
        """One chunk, stored under its content id (which the body must hash to)."""
        data = await request.body()
        if len(data) > project_snapshot.CHUNK:
            raise HTTPException(413, f"chunks are at most {project_snapshot.CHUNK // 2**20} MB")
        if oid_of(data) != oid:
            raise HTTPException(400, "the body does not hash to this id")
        await offload(lambda: store.objects.put(data))
        return {"oid": oid}

    @app.post("/api/projects/manifest", dependencies=[Depends(user)])
    async def project_from_manifest(request: Request) -> dict[str, Any]:
        """A project snapshot from chunks already in the store (``wspx new`` uploads only the
        chunks the store lacks)."""
        files = (await request.json()).get("files") or []
        missing = sorted(
            {c for f in files for c in f.get("chunks", []) if not store.objects.has(c)}
        )
        if missing:
            raise HTTPException(409, f"{len(missing)} chunk(s) not uploaded yet: {missing[:3]}")
        data = await offload(lambda: project_snapshot.assemble(files, store.objects.get))
        return {"snapshot": await offload(lambda: store.objects.put(data)), "files": len(files)}

    @app.get("/api/sessions/{sid}", dependencies=[Depends(user)])
    def get_session(sid: str) -> dict[str, Any]:
        record = guarded(lambda: manager.get(sid))
        out = record.to_dict()
        if manager.gateway is not None:
            try:
                out["usage"] = manager.gateway.usage(session=sid)
            except WspxError as exc:
                out["usage"] = {"error": str(exc)}
        return out  # type: ignore[no-any-return]

    @app.post("/api/sessions/{sid}/tools/{name}")
    def tool(
        sid: str, name: str, body: ToolCall, caller: str = Depends(session_caller)
    ) -> dict[str, Any]:
        source = (
            body.source
            if caller == "runner"
            else (body.source if body.source != "driver" else "human")
        )
        result: dict[str, Any] = guarded(
            lambda: manager.tool(
                sid, name, body.args, call_id=body.call_id, source=source, turn=body.turn
            )
        )
        return result

    @app.post("/api/sessions/{sid}/events")
    async def runner_event(
        sid: str, request: Request, _caller: str = Depends(session_caller)
    ) -> dict[str, Any]:
        event = await request.json()
        await offload(lambda: manager.runner_event(sid, event))
        return {"ok": True}

    @app.put("/api/sessions/{sid}/driver-state")
    async def put_driver_state(
        sid: str, runner: str, request: Request, _caller: str = Depends(session_caller)
    ) -> dict[str, Any]:
        body = await request.body()
        await offload(lambda: manager.trace.put_driver_state(sid, runner, body))
        return {"ok": True}

    @app.get("/api/sessions/{sid}/driver-state")
    def driver_state(sid: str, runner: str, _caller: str = Depends(session_caller)) -> Response:
        state = manager.trace.driver_state(sid, runner)
        if state is None:
            return Response(status_code=204)
        return Response(state, media_type="application/octet-stream")

    @app.post("/api/attachments", dependencies=[Depends(user)])
    async def upload_attachment(request: Request, name: str = "attachment") -> dict[str, Any]:
        """An image or file to give a session (with its task, or a steering message)."""
        data = await request.body()
        kind = request.headers.get("content-type", "application/octet-stream").split(";")[0]
        meta: dict[str, Any] = await offload(
            lambda: manager.upload(data, name=name, media_type=kind)
        )
        return meta

    @app.get("/api/sessions/{sid}/attachments/{oid}")
    def get_attachment(sid: str, oid: str, _caller: str = Depends(session_caller)) -> Response:
        """An attachment this session's tools returned or it was given; nothing else."""
        data, kind = guarded(lambda: manager.attachment(sid, oid))
        return Response(
            data, media_type=kind, headers={"cache-control": "private, max-age=86400, immutable"}
        )

    @app.get("/api/sessions/{sid}/commands")
    def commands(sid: str, _caller: str = Depends(session_caller)) -> dict[str, Any]:
        manager.touch(sid)
        return {"commands": manager.take_commands(sid)}

    @app.get("/api/sessions/{sid}/workspace")
    def workspace(sid: str, _caller: str = Depends(session_caller)) -> dict[str, Any]:
        return {"workspace": manager.workspace.get(sid, "")}

    @app.get("/api/sessions/{sid}/timeline", dependencies=[Depends(user)])
    def timeline(sid: str, since: int = 0) -> dict[str, Any]:
        return {"events": trace.events(sid, since)}

    @app.get("/api/sessions/{sid}/stream", dependencies=[Depends(user)])
    async def stream(sid: str, request: Request, since: int = 0) -> StreamingResponse:
        guarded(lambda: manager.get(sid))

        async def events() -> AsyncIterator[bytes]:
            manager.viewers[sid] += 1
            last = since
            try:
                while not await request.is_disconnected():
                    manager.touch(sid)
                    rows = trace.events(sid, last)
                    for row in rows:
                        last = row["id"]
                        yield f"id: {row['id']}\nevent: {row['kind']}\ndata: {json.dumps(row)}\n\n".encode()
                    if not rows:
                        yield b": keep-alive\n\n"
                    await asyncio.sleep(0.5)
            finally:
                manager.viewers[sid] -= 1

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/api/calls/{call_id}", dependencies=[Depends(user)])
    def call(call_id: str) -> dict[str, Any]:
        found = trace.call(call_id)
        if found is None:
            raise HTTPException(404, "no such call")
        return found

    # ------------------------------------------------------------------ views for the UI

    from wspx.control import views

    def _fp(sid: str) -> str | None:
        return guarded(lambda: manager.get(sid)).fingerprint  # type: ignore[no-any-return]

    @app.get("/api/sessions/{sid}/architecture", dependencies=[Depends(user)])
    def architecture(sid: str) -> dict[str, Any]:
        return views.architecture(store, _fp(sid))

    @app.get("/api/sessions/{sid}/commits", dependencies=[Depends(user)])
    def commits(sid: str, all: bool = False) -> dict[str, Any]:
        return views.commits(store, _fp(sid), sid, mine_only=not all)

    @app.get("/api/sessions/{sid}/runs", dependencies=[Depends(user)])
    def runs(sid: str) -> dict[str, Any]:
        return views.runs(store, _fp(sid), sid, grading=manager.grading)

    @app.get("/api/sessions/{sid}/renders", dependencies=[Depends(user)])
    def session_renders(sid: str) -> dict[str, Any]:
        return views.renders(store, _fp(sid), sid)

    @app.get("/api/sessions/{sid}/renders/{oid}", dependencies=[Depends(user)])
    def render_media(sid: str, oid: str) -> Response:
        """A video or picture of one of this session's renders."""
        kind = guarded(lambda: views.render_object(store, _fp(sid), sid, oid))
        return Response(
            store.objects.get(oid),
            media_type=kind,
            headers={"cache-control": "private, max-age=86400, immutable"},
        )

    @app.post("/api/sessions/{sid}/runs", dependencies=[Depends(user)])
    async def post_run(sid: str, request: Request) -> dict[str, Any]:
        """Results from a scorer outside wspx, in the run shape (suite, tree, checks): they
        show in the Evals tab next to the lab's own."""
        guarded(lambda: manager.get(sid))
        body = await request.json()
        out: dict[str, Any] = await offload(lambda: manager.grading.post_run(sid, body))
        manager.trace.event(sid, "eval", {"posted": out, "suite": body.get("suite")})
        return out

    @app.post("/api/sessions/{sid}/exports", dependencies=[Depends(user)])
    async def start_export(sid: str, request: Request) -> dict[str, Any]:
        """An export by the user: outside the lab, kept on the exports volume, and pushed to
        the Hub when ``hf_repo`` is given with ``confirm`` (the repo name again)."""
        body = await request.json() if await request.body() else {}
        allowed = {"kind", "name", "rev", "hf_repo", "private", "confirm", "max_rank", "base_model"}
        unknown = set(body) - allowed
        if unknown:
            raise HTTPException(400, f"unknown export option {sorted(unknown)[0]}")
        out: dict[str, Any] = await offload(lambda: manager.export(sid, **body, source="human"))
        return out

    @app.get("/api/sessions/{sid}/exports", dependencies=[Depends(user)])
    def list_exports(sid: str) -> dict[str, Any]:
        return {"exports": guarded(lambda: manager.get(sid)).extra.get("exports", [])}

    @app.get("/api/exports/{sid}/{name}/{file:path}", dependencies=[Depends(user)])
    def export_file(sid: str, name: str, file: str) -> StreamingResponse:
        """An exported file, streamed from the exports volume (never as an attachment)."""
        record = guarded(lambda: manager.get(sid))
        known = {e.get("name"): e for e in record.extra.get("exports", [])}
        if name not in known or file not in (known[name].get("files") or []):
            raise HTTPException(404, "no such export file")
        reader = getattr(manager.backend, "export_file", None)
        if reader is None:
            raise HTTPException(404, "exports live with the cloud deployment")
        return StreamingResponse(
            reader(f"{sid}/{name}/{file}"), media_type="application/octet-stream"
        )

    @app.get("/api/labels", dependencies=[Depends(user)])
    def list_labels() -> dict[str, Any]:
        return {"labels": manager.grading.list_labels()}

    @app.put("/api/labels/{suite}", dependencies=[Depends(user)])
    async def set_labels(suite: str, request: Request) -> dict[str, Any]:
        """A suite's labels, kept here and never in a lab: JSON (a list of {id, label} or
        one {id: label} object) or JSONL."""
        raw = (await request.body()).decode()
        try:
            text = raw.strip()
            rows: Any = (
                json.loads(text)
                if text[:1] in "[{" and "\n{" not in text
                else [json.loads(line) for line in text.splitlines() if line.strip()]
            )
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"labels: not JSON or JSONL ({exc})") from None
        n = guarded(lambda: manager.grading.set_labels(suite, rows))
        return {"suite": suite, "items": n}

    @app.delete("/api/labels/{suite}", dependencies=[Depends(user)])
    def delete_labels(suite: str) -> dict[str, Any]:
        return {"deleted": guarded(lambda: manager.grading.delete_labels(suite))}

    @app.get("/api/calls/{call_id}/model_io", dependencies=[Depends(user)])
    def call_model_io(call_id: str) -> dict[str, Any]:
        """Every exchange the open model had in a call, in full (the trace shows them
        shortened)."""
        found = manager.grading.model_io(call_id)
        if found is None:
            raise HTTPException(404, "no records kept for that call")
        return {"records": found}

    @app.get("/api/sessions/{sid}/export", dependencies=[Depends(user)])
    def export_session(sid: str) -> dict[str, Any]:
        """The session's whole record: its trace from the start, commits, evals and spend."""
        record = guarded(lambda: manager.get(sid))
        out: dict[str, Any] = {
            "format": "wspx-session/1",
            "wspx": __version__,
            "exported": time.time(),
            "session": record.to_dict(),
            "events": trace.trace(sid),
        }
        parts: dict[str, Callable[[], Any]] = {
            "commits": lambda: views.commits(store, _fp(sid), sid),
            "evals": lambda: views.runs(store, _fp(sid), sid),
        }
        if manager.gateway is not None:
            parts["usage"] = lambda: manager.gateway.usage(session=sid)  # type: ignore[union-attr]
        for key, part in parts.items():
            try:
                out[key] = part()
            except Exception as exc:  # a missing part must not lose the rest of the record
                out[key] = {"error": str(exc)}
        return out

    @app.get("/api/sessions/{sid}/media", dependencies=[Depends(user)])
    async def session_media(sid: str, path: str) -> Response:
        """An image or video a prompt in this session named, from its project snapshot."""
        record = guarded(lambda: manager.get(sid))
        if not record.snapshot:
            raise HTTPException(404, "this session has no project files")
        snapshot = record.snapshot
        try:
            found, kind = await offload(
                lambda: media_cache.file(lambda: store.objects.get(snapshot), snapshot, path)
            )
        except FileNotFoundError:
            raise HTTPException(404, f"{path}: not in this session's project") from None
        except WspxError as exc:
            raise HTTPException(400, str(exc)) from None
        # a session's snapshot never changes, so the file at a path never does
        return FileResponse(
            found, media_type=kind, headers={"cache-control": "private, max-age=86400, immutable"}
        )

    @app.get("/api/sessions/{sid}/handles", dependencies=[Depends(user)])
    def handles(sid: str) -> dict[str, Any]:
        return views.handles(store, sid)

    @app.get("/api/objects/{oid}", dependencies=[Depends(user)])
    def json_object(oid: str) -> Any:
        return guarded(lambda: views.json_object(store, oid))

    # registered after the session routes above, which it would otherwise shadow
    @app.post("/api/sessions/{sid}/{action}", dependencies=[Depends(user)])
    async def control(sid: str, action: str, request: Request) -> dict[str, Any]:
        body = await request.json() if await request.body() else {}
        actions: dict[str, Callable[[], Any]] = {
            "pause": lambda: manager.pause(sid, body.get("reason", "paused by user")),
            "resume": lambda: manager.resume(sid),
            "stop": lambda: manager.kill(sid),
            "inject": lambda: manager.command(
                sid, "inject", body.get("text", ""), attachments=body.get("attachments")
            ),
            "start": lambda: manager.start_driver(sid),
            "continue": lambda: manager.continue_(
                sid,
                start=body.get("from"),
                hours=body.get("hours"),
                driver=body.get("driver"),
                snapshot=body.get("snapshot"),
                task=body.get("task"),
            ),
        }
        if action == "fork":
            child = await offload(
                lambda: manager.fork(
                    sid,
                    start=body.get("from") or "HEAD",
                    name=body.get("name") or "",
                    driver=body.get("driver"),
                    task=body.get("task"),
                )
            )
            return {"ok": True, "session": child.to_dict()}
        if action not in actions:
            raise HTTPException(404, f"unknown action {action}")
        await offload(actions[action])
        return {"ok": True, "session": manager.get(sid).to_dict()}

    # ------------------------------------------------------------------ spend and safety

    def need_gateway() -> GatewayAdmin:
        if manager.gateway is None:
            raise HTTPException(503, "no gateway configured")
        return manager.gateway

    @app.get("/api/keys", dependencies=[Depends(user)])
    def get_keys() -> dict[str, Any]:
        return {"keys": guarded(lambda: need_gateway().keys())}

    @app.post("/api/keys/reload", dependencies=[Depends(user)])
    def reload_keys() -> dict[str, Any]:
        return {"reloaded": guarded(lambda: need_gateway().recycle())}

    @app.get("/api/limits", dependencies=[Depends(user)])
    def get_limits() -> dict[str, Any]:
        return {"limits": guarded(lambda: need_gateway().limits())}

    @app.post("/api/limits", dependencies=[Depends(user)])
    async def set_limit(request: Request) -> dict[str, Any]:
        body = await request.json()
        return await offload(lambda: need_gateway().set_limit(body))  # type: ignore[no-any-return]

    @app.delete("/api/limits/{limit_id}", dependencies=[Depends(user)])
    def remove_limit(limit_id: str) -> dict[str, Any]:
        return {"removed": guarded(lambda: need_gateway().remove_limit(limit_id))}

    @app.post("/api/prices", dependencies=[Depends(user)])
    async def set_price(request: Request) -> dict[str, Any]:
        body = await request.json()
        await offload(
            lambda: need_gateway().price(body["model"], float(body["input"]), float(body["output"]))
        )
        return {"ok": True}

    @app.get("/api/usage", dependencies=[Depends(user)])
    def usage(session: str | None = None, since: float = 0.0) -> dict[str, Any]:
        return guarded(lambda: need_gateway().usage(session, since))  # type: ignore[no-any-return]

    @app.post("/api/kill", dependencies=[Depends(user)])
    async def kill(request: Request) -> dict[str, Any]:
        body = await request.json() if await request.body() else {}
        return {"stopped": await offload(lambda: manager.kill(body.get("session")))}

    @app.post("/api/resume", dependencies=[Depends(user)])
    async def resume(request: Request) -> dict[str, Any]:
        body = await request.json() if await request.body() else {}
        await offload(lambda: manager.resume(body.get("session")))
        return {"ok": True}

    @app.get("/api/doctor", dependencies=[Depends(user)])
    def doctor() -> dict[str, Any]:
        limits: list[dict[str, Any]] | str
        try:
            limits = need_gateway().limits()
        except HTTPException as exc:
            limits = str(exc.detail)
        except WspxError as exc:
            limits = str(exc)
        running = [
            r.to_dict()
            for r in manager.records.values()
            if r.tier != "cold" or r.status == "running"
        ]
        return {
            "halted": manager.halted,
            "limits": limits,
            "active": running,
            "provider_caps": PROVIDER_CAPS,
            "note": "wspx sets no limits by default; provider caps are set in each provider's console",
        }

    # ------------------------------------------------------------------ hooks from external agents

    @app.post("/api/ingest/{client}", dependencies=[Depends(user)])
    async def ingest(client: str, request: Request, session: str | None = None) -> dict[str, Any]:
        payload = await request.json()
        sid = session or request.headers.get("x-wspx-session") or "external"
        text = json.dumps(payload.get("tool_response") or payload.get("tool_output") or "")
        joined = _CALL_RE.search(text)
        trace.event(
            sid,
            "hook",
            {
                "client": client,
                "event": payload.get("hook_event_name") or payload.get("event"),
                "tool": payload.get("tool_name"),
                "call_id": joined.group(1) if joined else None,
                "payload": payload,
            },
            source=client,
        )
        translated = await offload(lambda: manager.ingest_hook(sid, client, payload))
        return {"ok": True, "joined": joined.group(1) if joined else None, "events": translated}

    # ------------------------------------------------------------------ UI

    @app.get("/", response_class=HTMLResponse)
    def index() -> Response:
        ui = files("wspx.control").joinpath("ui/index.html")
        if ui.is_file():
            return HTMLResponse(ui.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<!doctype html><title>wspx</title><p>wspx control plane is running.</p>"
        )

    @app.get("/assets/{name}")
    def asset(name: str) -> Response:
        path = files("wspx.control").joinpath(f"ui/assets/{name}")
        if "/" in name or not path.is_file():
            raise HTTPException(404)
        kind = (
            "text/javascript"
            if name.endswith(".js")
            else "text/css"
            if name.endswith(".css")
            else "application/octet-stream"
        )
        return Response(
            path.read_bytes(),
            media_type=kind,
            headers={"cache-control": "public, max-age=31536000"},
        )

    app.state.started = time.time()
    return app


def _trace_path(store_root: Path, private: Path) -> Path:
    """The trace database, in the control plane's private folder. One kept in the store
    (wspx before 0.3) is moved there: labs mount the store, and the trace holds held-out
    items and the open model's answers to them."""
    new = private / "trace.db"
    old = store_root / "trace.db"
    if old.is_file() and not new.exists():
        new.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        import sqlite3

        src = sqlite3.connect(str(old))
        dst = sqlite3.connect(str(new))
        with dst:
            src.backup(dst)
        src.close()
        dst.close()
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(OSError):
                Path(f"{old}{suffix}").unlink()
        with contextlib.suppress(Exception):
            shutil.rmtree(store_root / "trace.db.lock", ignore_errors=True)
    return new


def create_app_from_env() -> FastAPI:
    """Factory for ``uvicorn --factory`` (self-hosting with in-process labs)."""
    from wspx.control.backend import LocalBackend

    settings = ControlSettings.from_env()
    return create_app(settings, LocalBackend(settings.store_root))
