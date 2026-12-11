"""The lab server: one session's lab, reachable only through the control plane.

It runs inside the GPU sandbox with no secrets and no outbound network. The
control plane reaches it over an encrypted port with a connect token and
renews its lease; if renewals stop (the control plane crashed, hung or was
deleted) the process exits on its own when the lease lapses. Every response
carries the store journal, which the control plane persists.

``python -m wspx.lab.server --model /models/<id> --session s_… --store /store``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from wspx.lab.offload import device_of, release_gpu
from wspx.lab.session import Lab
from wspx.store import Store
from wspx.store.overlay import OverlayStore
from wspx.tools.dispatch import call

DEFAULT_LEASE_S = 300.0


def _clean(value: Any) -> Any:
    """JSON-safe: NaN and infinities become null; anything else unknown becomes its string."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _clean(dataclasses.asdict(value))
    return value


class _JSON(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(
            _clean(content), default=str, allow_nan=False, separators=(",", ":")
        ).encode()


class JobCancelled(BaseException):
    """Raised inside a background job's thread to stop it (a BaseException, so no tool's
    ``except Exception`` swallows it; ``finally`` blocks, such as restoring weights, run)."""


@dataclasses.dataclass
class Job:
    id: str
    tool: str
    args: dict[str, Any]
    call_id: str
    context: dict[str, Any]
    status: str = "queued"
    """queued · running · done · failed · cancelled"""
    started: float = 0.0
    finished: float | None = None
    result: dict[str, Any] | None = None
    thread: threading.Thread | None = None

    def view(self, progress: Any = None) -> dict[str, Any]:
        out = {
            "job": self.id,
            "tool": self.tool,
            "status": self.status,
            "started": self.started,
            "finished": self.finished,
            "seconds": (self.finished or time.time()) - self.started if self.started else 0.0,
        }
        if self.status == "running" and progress is not None:
            out["progress"] = progress
        return out


class LabServer:
    def __init__(
        self,
        lab: Lab,
        *,
        lease_s: float = DEFAULT_LEASE_S,
        token: str | None = None,
        exit_on_lapse: bool = True,
    ) -> None:
        self.lab = lab
        self.lease_expires = time.time() + lease_s
        self.token = token
        self.exit_on_lapse = exit_on_lapse
        self._lock = threading.Lock()
        self.started = time.time()
        self.calls = 0
        self.network = ""
        """What the startup check found: ``blocked`` when nothing outside answers."""
        self.jobs: dict[str, Job] = {}
        """Background jobs: one tool call each, run behind the same lock as any call."""

    # ------------------------------------------------------------------ lease

    def renew(self, lease_s: float) -> None:
        self.lease_expires = max(self.lease_expires, time.time() + lease_s)

    def watchdog(self, interval: float = 10.0) -> threading.Thread:
        def loop() -> None:
            while True:
                time.sleep(interval)
                if time.time() > self.lease_expires:
                    print("wspx lab: lease lapsed; shutting down", file=sys.stderr, flush=True)
                    if self.exit_on_lapse:
                        os._exit(0)
                    return

        thread = threading.Thread(target=loop, name="wspx-lease", daemon=True)
        thread.start()
        return thread

    # ------------------------------------------------------------------ handlers

    def run_call(self, name: str, body: dict[str, Any]) -> dict[str, Any]:
        """One tool call, with the lab's lock held by the caller."""
        self.lab.context = dict(body.get("context") or {})
        self.lab.context["call_id"] = body.get("call_id")
        self.lab.io.begin(name)
        try:
            result = call(self.lab, name, body.get("args") or {})
        finally:
            model_io = self.lab.io.drain()
            attachments = self.lab.take_attachments()
            release_gpu()  # what the call left cached is vLLM's room for its next push
        self.calls += 1
        return {
            "summary": result.budgeted(self.lab.config.lab.output_chars),
            "data": result.data,
            "handles": result.handles,
            "ok": result.ok,
            "attachments": attachments,
            "journal": self.journal(),
            "workspace": self.workspace(),
            "fingerprint": self.lab.ir.fingerprint,
            # the open model's trace: for the user only, never the driver
            "model_io": model_io,
        }

    # ------------------------------------------------------------------ jobs

    def start_job(self, tool: str, body: dict[str, Any]) -> Job:
        """Run one tool call in the background; its result waits until it is collected."""
        import secrets

        job = Job(
            "j_" + secrets.token_hex(5),
            tool,
            dict(body.get("args") or {}),
            str(body.get("call_id") or ""),
            dict(body.get("context") or {}),
        )

        def work() -> None:
            with self._lock:
                job.status, job.started = "running", time.time()
                try:
                    job.result = self.run_call(
                        tool, {"args": job.args, "call_id": job.call_id, "context": job.context}
                    )
                    job.status = "done" if job.result.get("ok", True) else "failed"
                except JobCancelled:
                    job.status = "cancelled"
                    job.result = {
                        "summary": f"{tool}: cancelled",
                        "ok": False,
                        "data": {},
                        "handles": [],
                        "journal": self.journal(),
                    }
                finally:
                    job.finished = time.time()
                    self.lab.progress = None

        job.thread = threading.Thread(target=work, name=f"wspx-job-{job.id}", daemon=True)
        self.jobs[job.id] = job
        job.thread.start()
        return job

    def cancel_job(self, job: Job) -> None:
        """Stop a running job by raising :class:`JobCancelled` in its thread."""
        import ctypes

        if job.status not in ("queued", "running") or job.thread is None:
            return
        if job.status == "queued":
            job.status = "cancelled"
        ident = job.thread.ident
        if ident is not None:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(ident), ctypes.py_object(JobCancelled)
            )

    def job_states(self) -> dict[str, str]:
        return {j.id: j.status for j in self.jobs.values()}

    def journal(self) -> dict[str, Any]:
        store = self.lab.store
        return store.journal.drain() if isinstance(store, OverlayStore) else {}

    def workspace(self) -> str:
        lab = self.lab
        head = lab.repo.head(lab.session)
        branch = lab.repo.current_branch(lab.session) or "(detached)"
        lines = [
            f"branch {branch} · HEAD {head[7:14] if head else '(base)'} · {len(lab.staged)} staged"
        ]
        lines.append(lab.handles.table(limit=30))
        return "\n".join(lines)

    def _authorized(self, request: Request) -> bool:
        """The lab's own token, in its own header (``Authorization`` carries Modal's connect token)."""
        if self.token is None:
            return True
        import hmac

        return hmac.compare_digest(request.headers.get("x-wspx-lab-token", ""), self.token)

    def app(self) -> Starlette:
        async def health(_request: Request) -> Response:
            return _JSON(
                {
                    "ok": True,
                    "session": self.lab.session,
                    "arch": self.lab.ir.arch,
                    "lease_expires": self.lease_expires,
                    "uptime": time.time() - self.started,
                    "calls": self.calls,
                    "network": self.network,
                }
            )

        async def heartbeat(request: Request) -> Response:
            if not self._authorized(request):
                return _JSON({"error": "unauthorized"}, status_code=401)
            body = await request.json() if await request.body() else {}
            self.renew(float(body.get("lease_s", DEFAULT_LEASE_S)))
            # Never wait here for a tool call to finish: blocking on the lock would stall the
            # event loop, and a heartbeat that times out makes the control plane think the lab
            # is gone. A busy lab renews its lease; that call's response carries the journal.
            if not self._lock.acquire(blocking=False):
                return _JSON(
                    {
                        "lease_expires": self.lease_expires,
                        "busy": True,
                        "progress": self.lab.progress,
                        "jobs": self.job_states(),
                    }
                )
            try:
                journal, workspace = self.journal(), self.workspace()
            finally:
                self._lock.release()
            return _JSON(
                {
                    "lease_expires": self.lease_expires,
                    "jobs": self.job_states(),
                    "journal": journal,
                    "workspace": workspace,
                    "fingerprint": self.lab.ir.fingerprint,
                    "network": self.network,
                }
            )

        async def tool(request: Request) -> Response:
            if not self._authorized(request):
                return _JSON({"error": "unauthorized"}, status_code=401)
            name = request.path_params["name"]
            body = await request.json()

            def run() -> dict[str, Any]:
                with self._lock:
                    return self.run_call(name, body)

            return _JSON(await run_in_threadpool(run))

        async def start_job(request: Request) -> Response:
            if not self._authorized(request):
                return _JSON({"error": "unauthorized"}, status_code=401)
            body = await request.json()
            job = self.start_job(str(body["tool"]), body)
            return _JSON(job.view())

        async def jobs(request: Request) -> Response:
            if not self._authorized(request):
                return _JSON({"error": "unauthorized"}, status_code=401)
            return _JSON({"jobs": self.job_states()})

        async def job(request: Request) -> Response:
            if not self._authorized(request):
                return _JSON({"error": "unauthorized"}, status_code=401)
            found = self.jobs.get(request.path_params["job"])
            if found is None:
                return _JSON({"error": "no such job (the lab may have restarted)"}, status_code=404)
            out = found.view(self.lab.progress)
            if found.result is not None:
                out["result"] = found.result  # its journal stays until the control plane acks
            return _JSON(out)

        async def ack_job(request: Request) -> Response:
            """The control plane applied a finished job's journal: never send it again (a
            replayed journal could move a branch back)."""
            if not self._authorized(request):
                return _JSON({"error": "unauthorized"}, status_code=401)
            found = self.jobs.get(request.path_params["job"])
            if found is not None and found.result is not None:
                found.result = {k: v for k, v in found.result.items() if k != "journal"}
            return _JSON({"ok": True})

        async def cancel_job(request: Request) -> Response:
            if not self._authorized(request):
                return _JSON({"error": "unauthorized"}, status_code=401)
            found = self.jobs.get(request.path_params["job"])
            if found is None:
                return _JSON({"error": "no such job"}, status_code=404)
            self.cancel_job(found)
            return _JSON(found.view())

        return Starlette(
            routes=[
                Route("/health", health),
                Route("/heartbeat", heartbeat, methods=["POST"]),
                Route("/tool/{name:str}", tool, methods=["POST"]),
                Route("/jobs", start_job, methods=["POST"]),
                Route("/jobs", jobs, methods=["GET"]),
                Route("/jobs/{job:str}", job, methods=["GET"]),
                Route("/jobs/{job:str}/cancel", cancel_job, methods=["POST"]),
                Route("/jobs/{job:str}/ack", ack_job, methods=["POST"]),
            ]
        )


NETWORK_PROBES = [
    ("1.1.1.1", 443),
    ("8.8.8.8", 53),
    ("huggingface.co", 443),
    ("api.anthropic.com", 443),
]


def network_check(timeout: float = 3.0) -> str:
    """Try to open a connection to a few public hosts: ``blocked`` when none answers.

    The result is recorded with the lab's start in the session's trace, as evidence of what
    the lab could reach.
    """
    import socket

    reached = []
    for host, port in NETWORK_PROBES:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                reached.append(f"{host}:{port}")
        except OSError:
            continue
    return "blocked" if not reached else "open (reached " + ", ".join(reached) + ")"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wspx-lab")
    parser.add_argument(
        "--model", required=True, help="model directory (or Hugging Face id when run locally)"
    )
    parser.add_argument("--session", required=True)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--store", required=True, help="the store volume (read-only in the cloud)")
    parser.add_argument("--overlay", default="/tmp/wspx-overlay")
    parser.add_argument("--workdir", default="/workspace")
    parser.add_argument(
        "--snapshot", default=None, help="object id of the project to unpack into --workdir"
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--host", default="0.0.0.0", help="127.0.0.1 for a lab on the user's own machine"
    )
    parser.add_argument("--lease", type=float, default=DEFAULT_LEASE_S)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch the model when it is not cached (a local lab; the cloud downloads first)",
    )
    parser.add_argument(
        "--engine", choices=("auto", "hf"), default="auto", help="hf: transformers generates"
    )
    parser.add_argument(
        "--local-leader",
        action="store_true",
        help="the session's leader is a model server on this machine (a local lab)",
    )
    args = parser.parse_args(argv)

    import uvicorn

    from wspx.config import WspxConfig
    from wspx.project import extract

    store: Store = OverlayStore(args.store, args.overlay)
    workdir = Path(args.workdir)
    if args.snapshot:
        extract(store.objects.get(args.snapshot), workdir)
    config = WspxConfig.discover(workdir)
    if args.engine == "hf":  # as a cloud session gets the lab image without vLLM
        config = config.model_copy(update={"lab": config.lab.model_copy(update={"engine": "hf"})})
    fit = ""
    if args.host == "127.0.0.1":  # a local lab shares the machine with everything on it
        fit = fit_warning(
            args.model,
            revision=args.revision,
            local_only=not args.download,
            device=config.lab.device,
            local_leader=args.local_leader,
        )
        if fit:
            print(f"wspx lab: {fit}", file=sys.stderr, flush=True)
    lab = open_lab(
        store,
        model=args.model,
        session=args.session,
        branch=args.branch,
        workdir=workdir,
        config=config,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
        local_only=not args.download,
        scratch=bool(args.snapshot),
    )
    if fit:
        lab.engine.notes.append(fit)
    server = LabServer(lab, lease_s=args.lease, token=os.environ.get("WSPX_LAB_TOKEN"))
    if args.host == "127.0.0.1":  # a lab on the user's own machine has its network
        server.network = "this machine's own (a local lab)"
    else:
        server.network = network_check()
        print(f"wspx lab: outbound network {server.network}", file=sys.stderr, flush=True)
    server.watchdog()
    uvicorn.run(server.app(), host=args.host, port=args.port, log_level="warning")


FIT_HEADROOM = 1.2
"""What a model needs beyond its weights to run (activations, caches), as a share of them."""


def fit_warning(
    model: str,
    *,
    revision: str | None = None,
    local_only: bool = True,
    device: str | None = None,
    local_leader: bool = False,
) -> str:
    """A warning when the model's weights will not fit in what the lab's device has free
    now (with a leader's model server on this machine already loaded), else ``""``."""
    from wspx.lab import devices
    from wspx.lab.loader import resolve_source

    try:
        path = resolve_source(model, revision=revision, local_only=local_only)
    except Exception:  # the load reports a model it cannot find
        return ""
    files = list(path.rglob("*.safetensors")) or list(path.rglob("*.bin"))
    need = sum(f.stat().st_size for f in files)
    where = devices.default(device)
    free = devices.free_memory(where)
    if not need or free is None or need * FIT_HEADROOM <= free:
        return ""
    place = "the GPU has" if where.startswith("cuda") else "this machine has"
    text = f"the model's weights are {need / 2**30:.1f} GB and {place} {free / 2**30:.1f} GB free"
    if local_leader:
        return (
            f"{text} beside the leader's model server: the lab may run out of memory. Use a "
            "smaller (quantized) leader model, or a frontier API as the leader (anthropic:, "
            "openai: or google:)"
        )
    return f"{text}: the lab may run out of memory"


def open_lab(
    store: Store,
    *,
    model: str,
    session: str,
    branch: str | None = None,
    workdir: Path | None = None,
    config: Any = None,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    revision: str | None = None,
    local_only: bool = True,
    scratch: bool = False,
) -> Lab:
    """Load the model and open its lab: the one path cloud labs (:func:`main`) and local
    ones (``wspx serve``) share, so both get the processor, the checkpoint folder, the
    ``[lab]`` engine and the model's attention and experts settings."""
    from wspx.config import WspxConfig
    from wspx.lab.diffusion import ir_kwargs, pipe_of
    from wspx.lab.ir.capture import build_ir
    from wspx.lab.loader import load_hf
    from wspx.lab.media import probe_inputs
    from wspx.lab.sdk import _cached_ir, _save_ir

    config = config or WspxConfig()
    args = argparse.Namespace(
        model=model,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        revision=revision,
        local_only=local_only,
    )
    omni_python, omni_why = _plan_omni(config, args)
    engine_plan, why_not, sizes, on_disk = _plan_engines(config, args)
    weights = served = None
    if engine_plan is not None:
        # vLLM holds the model: the lab keeps a skeleton and reads values from the checkpoint
        loaded, weights, served = _skeleton(args, config, engine_plan)
    else:
        loaded = load_hf(
            model,
            revision=revision,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            local_only=local_only,
            device="cuda:0" if omni_python else config.lab.device,
            attn_implementation=config.model.attn_implementation,
            experts_implementation=config.model.experts_implementation,
            streamed=omni_python is not None,  # vLLM-Omni holds the GPU copy
        )
    ir = _cached_ir(store, loaded.fingerprint)
    if ir is None:
        ir = build_ir(
            loaded.model,
            fingerprint=loaded.fingerprint,
            hash_params=False,
            vision_inputs=probe_inputs(loaded.processor, device_of(loaded.model)),
            **ir_kwargs(loaded.model),
        )
        _save_ir(store, ir)
    lab = Lab(
        loaded.model,
        ir,
        store,
        session=session,
        branch=branch,
        tokenizer=loaded.tokenizer,
        base_reader=loaded.base_reader if loaded.readable else None,
        workdir=workdir,
        config=config,
        processor=loaded.processor,
        scratch=scratch,
        source_dir=loaded.path,
        weights=weights,
        served=served,
        pipeline=pipe_of(loaded.model),
    )
    if lab.pipe is not None:
        why_not = omni_why  # Diffusers renders it; say why not vLLM-Omni, when it could have
        if omni_python is not None:
            try:
                _start_omni(lab, omni_python)
            except Exception as exc:
                if config.lab.engine == "vllm-omni":
                    raise
                why_not = (
                    f"vLLM-Omni did not start ({type(exc).__name__}: {str(exc)[:300]}); "
                    "Diffusers renders in the lab"
                )
    if engine_plan is not None and loaded.path is not None:
        try:
            lab.engine = _start_vllm(lab, loaded, config, engine_plan, on_disk, sizes, args)
        except Exception as exc:
            if config.lab.engine == "vllm":
                raise
            why_not = (
                f"vLLM did not start ({type(exc).__name__}: {str(exc)[:300]}); transformers "
                "generates from the checkpoint a layer at a time, slowly; restart the lab "
                "with engine = 'hf' to hold the model in memory"
            )
    if why_not:
        lab.engine.notes.append(why_not)
        what = "" if lab.pipe is not None else "transformers generates: "  # why_not says
        print(f"wspx lab: {what}{why_not}", file=sys.stderr, flush=True)
    return lab


def _plan_omni(config: Any, args: Any) -> tuple[str | None, str]:
    """Whether vLLM-Omni renders this lab's diffusion pipeline: its Python (``None``: the
    lab's Diffusers renders), and why not when it might have."""
    if config.lab.engine not in ("auto", "vllm-omni"):
        return None, ""
    import torch

    from wspx.engines import find_python
    from wspx.errors import WspxError
    from wspx.lab.diffusion import is_pipeline
    from wspx.lab.loader import resolve_source

    path = resolve_source(args.model, revision=args.revision, local_only=args.local_only)
    if not is_pipeline(path):
        if config.lab.engine == "vllm-omni":
            raise WspxError(
                f"engine = 'vllm-omni' renders diffusion pipelines; {args.model} is not one "
                "(no model_index.json)"
            )
        return None, ""
    python = find_python("vllm-omni")
    why = ""
    if python is None:
        why = "vLLM-Omni is not installed here (`wspx engines install`); Diffusers renders"
    elif not torch.cuda.is_available():
        why = "vLLM-Omni needs a CUDA or ROCm GPU; Diffusers renders"
    if why and config.lab.engine == "vllm-omni":
        raise WspxError(f"engine = 'vllm-omni': {why.split(';')[0]}")
    return (None, why) if why else (python, "")


def _start_omni(lab: Any, python: str) -> Any:
    """vLLM-Omni beside this lab, serving the base pipeline: the lab's copy stays in host
    memory, its blocks run on the GPU one at a time."""
    import atexit
    import tempfile

    from wspx.lab.engines.omni import OmniRenderer, options_for, plan_for

    if lab.source_dir is None:
        raise RuntimeError("vLLM-Omni serves a pipeline folder; this pipeline has none")
    options, _ = options_for(lab.pipe)
    how = plan_for(lab.config.lab.omni, lab.pipe, lab.config.render.values())
    root = Path(tempfile.mkdtemp(prefix="wspx-omni-"))
    renderer = OmniRenderer(
        python,
        root,
        options={**options, **how.options},
        offload=how.offload,
        adaptive=how.adaptive,
    )
    atexit.register(renderer.close)  # a lab that ends any way frees vLLM-Omni's GPU memory
    if not lab.tree.state.tensors():  # edited weights load at the first render
        renderer.serve(lab.tree_key(), Path(lab.source_dir))
    lab.renderer = renderer
    print(f"wspx lab: {renderer.describe()}", file=sys.stderr, flush=True)
    return renderer


def _skeleton(args: Any, config: Any, engine_plan: Any) -> tuple[Any, Any, Any]:
    """The model without its weights, values read from the checkpoint, and layers run on the
    GPU one at a time: vLLM holds the only copy."""
    from wspx.lab.loader import load_skeleton
    from wspx.lab.offload import stream
    from wspx.lab.served import Served
    from wspx.lab.weights import CheckpointReader, LiveWeights, load_buffers

    loaded = load_skeleton(
        args.model,
        revision=args.revision,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        local_only=args.local_only,
        attn_implementation=config.model.attn_implementation,
        experts_implementation=config.model.experts_implementation,
    )
    device = "cuda:0"  # one GPU, or the first of several (vLLM takes the last)
    assert loaded.path is not None  # a checkpoint folder: vLLM serves it
    served = Served.open(loaded.model, loaded.path, keep_scales=config.model.quant_scales == "keep")
    reader = CheckpointReader(
        loaded.model,
        loaded.path,
        served=served,
        dtypes={n: p.dtype for n, p in loaded.model.named_parameters()},
    )
    weights = LiveWeights(loaded.model, reader)
    load_buffers(loaded.model, reader, device)
    streamed = stream(loaded.model, device, weights=weights)
    print(f"wspx lab: {streamed.describe()}", file=sys.stderr, flush=True)
    return loaded, weights, served


def _plan_engines(config: Any, args: Any) -> tuple[Any, str, tuple[int, int, int], int]:
    """Whether vLLM serves this lab and where each engine runs, decided before either loads:
    the plan (``None``: transformers generates), why not, transformers' sizes and the
    checkpoint's bytes on disk."""
    if config.lab.engine == "hf":
        return None, "", (0, 0, 0), 0
    from wspx.errors import WspxError
    from wspx.lab.diffusion import is_pipeline
    from wspx.lab.engines.vllm import can_serve
    from wspx.lab.engines.vllm import plan as plan_engine
    from wspx.lab.loader import float_sizes, resolve_source

    path = resolve_source(args.model, revision=args.revision, local_only=args.local_only)
    if is_pipeline(path):
        why = "Diffusers renders diffusion pipelines here"
        if config.lab.engine == "vllm":
            raise WspxError(f"engine = 'vllm' cannot serve {args.model}: {why}")
        return None, why, (0, 0, 0), 0
    if config.lab.engine == "auto":
        ok, why = can_serve(path)
        if not ok:
            return None, why, (0, 0, 0), 0
    on_disk = sum(f.stat().st_size for f in path.glob("*.safetensors"))
    sizes = float_sizes(
        args.model,
        revision=args.revision,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        local_only=args.local_only,
    )
    _, outside, largest = sizes
    try:
        # the lab holds no copy: what lies outside the layer stacks, and a layer in flight
        engine_plan = plan_engine(
            config.lab.vllm,
            checkpoint_bytes=on_disk,
            hf_bytes=None,
            resident_bytes=outside + 2 * largest,
            weightless=True,
            layer_bytes=_layer_bytes(path),
        )
    except WspxError as exc:
        if config.lab.engine == "vllm":
            raise
        return None, str(exc), sizes, on_disk
    return engine_plan, "", sizes, on_disk


def _layer_bytes(path: Any) -> int:
    """The checkpoint's largest layer as stored: the plan keeps room for pushing it."""
    from wspx.lab import checkpoint

    return checkpoint.largest_layer_bytes(checkpoint.read_source(path))


def _start_vllm(
    lab: Any,
    loaded: Any,
    config: Any,
    engine_plan: Any,
    on_disk: int,
    sizes: tuple[int, int, int],
    args: Any,
) -> Any:
    """The vLLM worker beside this lab, once transformers holds its share of the GPU."""
    import atexit

    import torch

    from wspx.lab.engines.vllm import VLLMEngine, plan

    if engine_plan.vllm_gpu == 0:  # one GPU: plan again with what the lab holds
        engine_plan = plan(
            config.lab.vllm,
            checkpoint_bytes=on_disk,
            hf_bytes=None,
            resident_bytes=torch.cuda.memory_allocated(0) + 2 * sizes[2],
            weightless=True,
            layer_bytes=_layer_bytes(loaded.path),
        )
    print(engine_plan.describe(), file=sys.stderr, flush=True)
    engine = VLLMEngine(
        loaded.model,
        tree=lab.tree,
        ir=lab.ir,
        source=loaded.path,
        settings=config.lab.vllm,
        plan=engine_plan,
        state_key=lab.tree_key,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        log=Path(lab.workdir) / ".wspx-vllm.log" if not lab.scratch else None,
    )
    atexit.register(engine.close)
    if config.lab.vllm.agreement_prompts:
        engine.ensure(lab.text)  # compared once at start, before anything is edited
    print(engine.describe(), file=sys.stderr, flush=True)
    return engine


if __name__ == "__main__":
    main()
