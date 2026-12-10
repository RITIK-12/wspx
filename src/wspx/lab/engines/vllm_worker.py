"""wspx's vLLM worker, started by the lab with vLLM's own Python.

vLLM pins its own torch and transformers, so this file imports nothing from wspx. The lab
runs ``<vllm python> vllm_worker.py --port P --token-file F -- <vllm engine args>`` and
talks to it on localhost only:

- ``POST /generate`` takes token ids (or a rendered prompt with its images and videos) and
  streams one JSON line per finished request, so the lab can report progress;
- ``POST /weights/{init,start,update,finish}`` take the lab's edited tensors over CUDA IPC
  through vLLM's own weight-transfer engine, under the checkpoint's tensor names, one layer
  per update (vLLM reloads layer by layer and keeps the layers not sent; ``wspx_vllm_ext``,
  copied next to this file, lets strict model loaders take part of a checkpoint);
- ``GET /ready``, ``GET /info`` and ``GET /checksums`` say what it is serving.
"""

# No ``from __future__ import annotations``: FastAPI reads the endpoints' annotations, and
# ``Request`` is imported inside build_app, so as strings they would not resolve and
# ``request`` would be taken for a query parameter (every POST answered 422).

import argparse
import asyncio
import base64
import contextlib
import hashlib
import inspect
import io
import json
import math
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

# IPC handles arrive pickled (vLLM's documented HTTP form); the worker listens on localhost
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

STATE: dict[str, Any] = {"engine": None, "error": None, "started": time.time()}


def _parser() -> Any:
    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:  # older layouts
        from vllm.utils import FlexibleArgumentParser
    return FlexibleArgumentParser()


def _engine(engine_argv: list[str]) -> Any:
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    parser = AsyncEngineArgs.add_cli_args(_parser())
    args = AsyncEngineArgs.from_cli_args(parser.parse_args(engine_argv))
    return AsyncLLMEngine.from_engine_args(args)


def _gpu() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {}
    props = torch.cuda.get_device_properties(0)
    return {
        "name": torch.cuda.get_device_name(0),
        "uuid": str(props.uuid),
        "capability": f"{props.major}.{props.minor}",
        "memory": props.total_memory,
    }


def _image(data: str) -> Any:
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(data))) as im:
        return im.convert("RGB")


def _video(spec: dict[str, Any]) -> Any:
    import numpy as np

    frames = np.load(io.BytesIO(base64.b64decode(spec["npy"])))
    fps = float(spec.get("fps") or 2.0)
    n = int(frames.shape[0])
    meta = {
        "fps": fps,
        "total_num_frames": n,
        "duration": n / fps,
        "frames_indices": list(range(n)),
        "video_backend": "wspx",
    }
    return (frames, meta)


def _prompt(req: dict[str, Any], salt: str | None = None) -> Any:
    """One request as vLLM takes it. ``salt``: the weights it runs on. Cached KV blocks and
    encoded images are then shared only by requests on the same weights (seen live: a push
    whose cache reset did not take served images partly from the old weights)."""
    from vllm import TokensPrompt

    keys = _prompt_keys()
    if "ids" in req:
        prompt = TokensPrompt(prompt_token_ids=[int(t) for t in req["ids"]])
        if salt and "cache_salt" in keys:
            prompt["cache_salt"] = salt
        return prompt
    data: dict[str, Any] = {}
    uuids: dict[str, list[str]] = {}
    if req.get("images"):
        data["image"] = [_image(i) for i in req["images"]]
        uuids["image"] = [_uuid(salt, i) for i in req["images"]]
    if req.get("videos"):
        data["video"] = [_video(v) for v in req["videos"]]
        uuids["video"] = [_uuid(salt, json.dumps(v, sort_keys=True)) for v in req["videos"]]
    out: dict[str, Any] = {"prompt": req["prompt"]}
    if data:
        out["multi_modal_data"] = data
        if salt and "multi_modal_uuids" in keys:
            out["multi_modal_uuids"] = uuids
    if salt and "cache_salt" in keys:
        out["cache_salt"] = salt
    return out


def _uuid(salt: str | None, content: str) -> str:
    """An image's cache key: what it is, and the weights it is encoded with."""
    return f"{salt or 'base'}:{hashlib.sha256(content.encode()).hexdigest()}"


def _prompt_keys() -> set[str]:
    """What this vLLM's prompts take (``cache_salt``, ``multi_modal_uuids``)."""
    try:
        from vllm.inputs import TextPrompt
    except Exception:
        return set()
    return set(getattr(TextPrompt, "__required_keys__", set())) | set(
        getattr(TextPrompt, "__optional_keys__", set())
    )


def _sampling(engine: Any, body: dict[str, Any], seed: int | None = None) -> Any:
    """One request's sampling settings. ``seed``: the request's own (the lab derives it from
    the call's seed and the request itself, so an item samples the same in any batch)."""
    from vllm import SamplingParams

    # the checkpoint's generation config (repetition penalty and the like), as transformers
    # applies it; then the call's own settings
    defaults = dict(engine.model_config.get_diff_sampling_param() or {})
    defaults.pop("max_new_tokens", None)
    temperature = float(body.get("temperature", 0.0))
    params = {
        **{k: v for k, v in defaults.items() if k in SamplingParams.__struct_fields__},
        "max_tokens": int(body.get("max_tokens", 64)),
        "temperature": temperature,
        "top_p": float(body.get("top_p", 1.0)) if temperature > 0 else 1.0,
        "top_k": 0,
        "seed": int(body.get("seed", 0) if seed is None else seed),
        "skip_special_tokens": False,
    }
    if body.get("watch"):
        params["logprob_token_ids"] = [int(t) for t in body["watch"]]
    return SamplingParams(**params)


def _row(i: int, out: Any, watch: list[int]) -> dict[str, Any]:
    first = out.outputs[0]
    watched: list[list[float]] = []
    for step in first.logprobs or []:
        watched.append([float(step[w].logprob) if w in step else -math.inf for w in watch])
    spec = getattr(first, "spec_decode_metrics", None)
    return {
        "i": i,
        "ids": [int(t) for t in first.token_ids],
        "watched": watched if watch else [],
        "finish": str(first.finish_reason or "stop"),
        "prompt_tokens": len(out.prompt_token_ids or []),
        "spec": dict(vars(spec)) if spec is not None and hasattr(spec, "__dict__") else None,
    }


async def _rpc(engine: Any, method: str, empty: Any) -> Any:
    """The extension's answer from the model process (rank 0), or ``empty``."""
    try:
        out = await engine.collective_rpc(method)
    except Exception:
        return empty
    return out[0] if out else empty


async def _patched(engine: Any) -> list[str]:
    """The strict loaders the extension patched in vLLM's model process."""
    try:
        out = await engine.collective_rpc("wspx_patched_loaders")
    except Exception:
        return []
    return sorted({name for rank in out or [] for name in rank or []})


def build_app(engine_argv: list[str], token: str) -> Any:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    @asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[None]:
        try:
            STATE["engine"] = _engine(engine_argv)
        except Exception as exc:  # reported on /ready, so the lab can show why
            STATE["error"] = f"{type(exc).__name__}: {exc}"
        yield
        engine = STATE.get("engine")
        if engine is not None:
            engine.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(Exception)
    async def failed(_: Request, exc: Exception) -> JSONResponse:
        # the error itself, not a bare "Internal Server Error" (seen live: a CUDA
        # out-of-memory error inside vLLM's reload reached the lab as that)
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"[:4000]}, status_code=500)

    @app.middleware("http")
    async def auth(request: Request, call_next: Any) -> Any:
        if request.headers.get("authorization") != f"Bearer {token}":
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    def engine() -> Any:
        if STATE["error"]:
            raise HTTPException(500, STATE["error"])
        if STATE["engine"] is None:
            raise HTTPException(503, "loading")
        return STATE["engine"]

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        if STATE["error"]:
            raise HTTPException(500, STATE["error"])
        if STATE["engine"] is None:
            raise HTTPException(503, f"loading for {time.time() - STATE['started']:.0f}s")
        return await info()

    @app.get("/info")
    async def info() -> dict[str, Any]:
        import vllm

        e = engine()
        cfg = e.model_config
        return {
            "vllm": vllm.__version__,
            "model": cfg.model,
            "dtype": str(cfg.dtype).removeprefix("torch."),
            "quantization": cfg.quantization,
            "max_model_len": cfg.max_model_len,
            "weight_version": await e.get_weight_version(),
            "gpu": _gpu(),
            "speculative": e.vllm_config.speculative_config is not None,
            "reload_mode": os.environ.get("VLLM_RELOAD_MODE", "auto"),
            "extension": e.vllm_config.parallel_config.worker_extension_cls,
            "patched": await _patched(e),
            "load_report": await _rpc(e, "wspx_load_report", {}),
            "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT", "0") == "1",
        }

    @app.post("/generate")
    async def generate(request: Request) -> StreamingResponse:
        e = engine()
        body = await request.json()
        watch = [int(t) for t in body.get("watch", [])]
        salt = str(body["weights"]) if body.get("weights") else None
        shared = _sampling(e, body)
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async def one(i: int, req: dict[str, Any]) -> None:
            final = None
            params = shared if "seed" not in req else _sampling(e, body, int(req["seed"]))
            try:
                prompt = _prompt(req, salt)
                async for out in e.generate(prompt, params, request_id=uuid.uuid4().hex):
                    final = out
                await queue.put(_row(i, final, watch))
            except Exception as exc:  # one bad request does not lose the others
                await queue.put({"i": i, "error": f"{type(exc).__name__}: {exc}"})

        requests = body.get("requests", [])
        started = time.perf_counter()
        tasks = [asyncio.create_task(one(i, r)) for i, r in enumerate(requests)]

        async def lines() -> AsyncIterator[bytes]:
            for _ in tasks:
                yield (json.dumps(await queue.get()) + "\n").encode()
            yield (
                json.dumps({"done": True, "seconds": time.perf_counter() - started}) + "\n"
            ).encode()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/weights/{phase}")
    async def weights(phase: str, request: Request) -> dict[str, Any]:
        from vllm.distributed.weight_transfer.base import (
            WeightTransferInitRequest,
            WeightTransferUpdateRequest,
        )

        e = engine()
        body = await request.json() if phase in ("init", "update", "finish") else {}
        if phase == "init":
            await e.init_weight_transfer_engine(
                WeightTransferInitRequest(init_info={"packed": bool(body.get("packed"))})
            )
        elif phase == "start":
            await e.start_weight_update()
        elif phase == "update":
            await e.update_weights(WeightTransferUpdateRequest(update_info=body["update_info"]))
        elif phase == "finish":
            await e.finish_weight_update(body.get("version"))
            last = await _rpc(e, "wspx_last_update", {})
            # cached KV blocks (and encoded images) were computed with the old weights; a
            # prompt sharing a prefix with an earlier one must not reuse them
            resets: dict[str, str] = {}
            for reset in ("reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache"):
                fn = getattr(e, reset, None)
                if fn is None:
                    resets[reset] = "absent"
                    continue
                try:
                    done = await fn()
                    # reset_prefix_cache says False when blocks are still held
                    resets[reset] = "not reset" if done is False else "ok"
                except Exception as exc:
                    resets[reset] = f"failed: {type(exc).__name__}: {exc}"[:300]
            return {"ok": True, "update": last, "resets": resets}
        else:
            raise HTTPException(404, f"no weight phase {phase!r}")
        return {"ok": True}

    @app.post("/sleep")
    async def sleep(request: Request) -> dict[str, Any]:
        """Give the GPU back for a while: weights to host memory, the KV cache freed."""
        e = engine()
        body = await request.json() if await request.body() else {}
        await e.sleep(level=int(body.get("level", 1)))
        return {"ok": True, "sleeping": True}

    @app.post("/wake")
    async def wake() -> dict[str, Any]:
        e = engine()
        await e.wake_up()
        for reset in ("reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache"):
            fn = getattr(e, reset, None)
            if fn is not None:
                with contextlib.suppress(Exception):
                    await fn()
        return {"ok": True, "sleeping": False}

    @app.post("/digests")
    async def digests(request: Request) -> dict[str, Any]:
        """vLLM's own values of the parameters some checkpoint tensors fill (their sums)."""
        body = await request.json()
        e = engine()
        is_sleeping = getattr(e, "is_sleeping", None)
        asleep = is_sleeping() if is_sleeping is not None else False
        if inspect.isawaitable(asleep):
            asleep = await asleep
        if asleep:
            return {"digests": {}, "error": "asleep: its weights wait in host memory"}
        try:
            out = await e.collective_rpc("wspx_digests", args=(list(body.get("names", [])),))
        except Exception as exc:
            return {"digests": {}, "error": f"{type(exc).__name__}: {exc}"[:300]}
        first = (out[0] if out else None) or {}
        return {"digests": first.get("found", {}), "unmatched": first.get("unmatched", {})}

    @app.get("/weights/incomplete")
    async def incomplete() -> dict[str, Any]:
        """Modules the running update has given only part of their tensors."""
        out = await engine().collective_rpc("wspx_incomplete")
        ranks = [r for r in out or [] if isinstance(r, dict)]
        return {
            "modules": sorted({m for r in ranks for m in r.get("modules", [])}),
            "need": sorted({n for r in ranks for n in r.get("need", [])}),
        }

    @app.get("/checksums")
    async def checksums() -> Any:
        return await engine().compute_weight_checksums()

    return app


def exit_with_parent(interval: float = 2.0) -> None:
    """Stop this worker, and the engine processes it started, once the lab that started it is
    gone: a lab killed outright (SIGKILL, a crash) cannot stop them itself, and they would
    keep holding the GPU. The worker leads its own process group (the lab starts it so)."""
    import signal
    import threading

    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(interval)
        if hasattr(os, "killpg") and os.getpgid(0) == os.getpid():
            with contextlib.suppress(OSError):
                os.killpg(os.getpid(), signal.SIGTERM)
        os._exit(1)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    ours, engine_argv = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token-file", required=True)
    args = parser.parse_args(ours)
    with open(args.token_file) as fh:
        token = fh.read().strip()
    exit_with_parent()

    import uvicorn

    uvicorn.run(build_app(engine_argv, token), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
