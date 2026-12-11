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

``[lab.omni]`` sets how vLLM-Omni renders: :func:`plan` turns it into ``Omni(...)``
arguments for this machine (offload when the weights crowd the GPU, guidance batched on one
GPU or split over two, sequence parallelism over the rest, Cache-DiT when asked).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wspx import procs
from wspx.errors import WspxError

WORKER = Path(__file__).with_name("omni_worker.py")
START_TIMEOUT = 3600.0
"""Seconds for the worker to load a pipeline: a 14B two-expert model from disk takes minutes."""
RENDER_TIMEOUT = 3600.0

OFFLOADS = ("none", "model", "layer")
OFFLOAD_ARGS: dict[str, dict[str, Any]] = {
    "none": {},
    "model": {"enable_cpu_offload": True},
    "layer": {"enable_layerwise_offload": True},
}
PLACEMENT = frozenset(
    {
        "enable_cpu_offload",
        "enable_layerwise_offload",
        "enable_distributed_layerwise_offload",
        "diffusion_offload_config",
        "pin_cpu_memory",
        "enable_multithread_weight_load",
        "num_weight_load_threads",
        "gpu_memory_utilization",
        "log_level",
    }
)
"""``Omni(...)`` arguments that move weights or set up the engine, not what a render
computes: renders under any of them are the same, so they are not part of a render's key."""
OFFLOAD_SHARE = 0.6
"""``offload = "auto"`` offloads by component when the weights take more than this share of
the GPU."""


class OmniRenderer:
    """One vLLM-Omni worker serving one weight state at a time."""

    name = "vllm-omni"

    def __init__(
        self,
        python: str,
        root: Path,
        *,
        options: dict[str, Any] | None = None,
        offload: str = "none",
        adaptive: bool = False,
        env: dict[str, str] | None = None,
        start_timeout: float = START_TIMEOUT,
        render_timeout: float = RENDER_TIMEOUT,
    ) -> None:
        if offload not in OFFLOADS:
            raise ValueError(f"offload is one of {', '.join(OFFLOADS)}, not {offload!r}")
        self.python = python
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.options = dict(options or {})
        """More ``Omni(...)`` arguments (the scheduler's ``flow_shift``, [lab.omni]'s)."""
        self.offload = offload
        """Weights held in host memory while not in use: ``none``, ``model``, ``layer``."""
        self.adaptive = adaptive
        """Offload a step further when a render runs out of GPU memory, and render again."""
        self.env = env
        self.start_timeout = start_timeout
        self.render_timeout = render_timeout
        self.log = self.root / "omni.log"
        self.proc: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.serving: str | None = None
        """The tree key whose weights the worker has loaded."""
        self.loaded: tuple[str, Path] | None = None
        """The tree key and folder the worker was last started on."""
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
        self.loaded = (key, folder)
        # -P: not the worker's folder first on the path, where wspx's engines/vllm.py would
        # stand in for vLLM when vLLM-Omni imports it (seen on Modal: "No module pyarrow")
        args = json.dumps(self.arguments())
        cmd = [self.python, "-P", str(WORKER), str(folder), "--options", args]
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
        steps, guidance, seed, and ``extra`` sampling settings it may not take). A render
        that runs out of GPU memory runs again with more offloaded, when that is allowed."""
        while True:
            try:
                return self._render(request)
            except WspxError as exc:
                if "out of memory" not in str(exc).lower() or not self._offload_more():
                    raise

    def _offload_more(self) -> bool:
        """Restart the worker on the same weights with more of them offloaded; False when
        that is not allowed or nothing more can be."""
        at = OFFLOADS.index(self.offload)
        if not self.adaptive or at + 1 >= len(OFFLOADS) or self.loaded is None:
            return False
        self.offload = OFFLOADS[at + 1]
        key, folder = self.loaded
        print(
            "wspx lab: a render ran out of GPU memory; vLLM-Omni restarts with "
            f"{_OFFLOAD_SAYS[self.offload]}",
            file=sys.stderr,
            flush=True,
        )
        self.stop()
        self.serve(key, folder)
        return True

    def _render(self, request: dict[str, Any]) -> tuple[np.ndarray, bool]:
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

    # ------------------------------------------------------------------ settings

    def arguments(self) -> dict[str, Any]:
        """Everything ``Omni(...)`` is started with besides the model."""
        return {**OFFLOAD_ARGS[self.offload], **self.options}

    def ident(self) -> dict[str, Any]:
        """The arguments that change what a render computes: part of a render's key."""
        return {k: v for k, v in sorted(self.options.items()) if k not in PLACEMENT}

    def settings(self) -> list[str]:
        """The arguments in words."""
        args = self.arguments()
        said = []
        if args.get("enable_layerwise_offload") or args.get("enable_distributed_layerwise_offload"):
            said.append(_OFFLOAD_SAYS["layer"])
        elif args.get("enable_cpu_offload"):
            said.append(_OFFLOAD_SAYS["model"])
        if self.adaptive and self.offload != OFFLOADS[-1]:
            said.append("more offloaded if a render runs out of GPU memory")
        if int(args.get("cfg_parallel_size", 1)) > 1:
            said.append(f"guidance branches on {args['cfg_parallel_size']} GPUs")
        elif args.get("enable_cfg_batching"):
            said.append("guidance branches batched")
        sequence = int(args.get("ulysses_degree", 1)) * int(args.get("ring_degree", 1))
        if sequence > 1:
            said.append(f"each step split over {sequence} GPUs")
        if args.get("cache_backend", "none") != "none":
            said.append(f"{args['cache_backend']} (approximate)")
        if args.get("vae_use_tiling"):
            said.append("VAE tiled")
        said.append("eager" if args.get("enforce_eager") else "compiled")
        return said

    def describe(self) -> str:
        note = (
            f"vLLM-Omni renders ({self.python}): {', '.join(self.settings())}; an edit "
            "restarts it on the edited weights (the shards it touched rewritten, the rest "
            "linked)"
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


_OFFLOAD_SAYS = {
    "none": "every weight on the GPU",
    "model": "weights offloaded by component",
    "layer": "weights offloaded by layer",
}


@dataclass
class Plan:
    """How vLLM-Omni is started for one lab: ``Omni(...)`` arguments, where its weights
    start, and whether they may be offloaded further."""

    options: dict[str, Any] = field(default_factory=dict)
    offload: str = "none"
    adaptive: bool = False


def plan(
    section: Any,
    *,
    weight_bytes: int,
    heads: int | None,
    gpus: int,
    gpu_bytes: int,
    guided: bool,
) -> Plan:
    """``[lab.omni]`` (:class:`wspx.config.OmniSection`) on this machine: ``weight_bytes``
    of pipeline weights as vLLM-Omni holds them, ``heads`` attention heads in a denoiser
    block, ``gpus`` GPUs of ``gpu_bytes`` each, and whether every render preset uses
    guidance."""
    options: dict[str, Any] = {}
    cfg = section.cfg_parallel
    if cfg == "auto":
        cfg = 2 if gpus >= 2 and guided else 1
    sequence = section.sequence_parallel
    if sequence == "auto":  # Ulysses splits the heads: as many GPUs as divide them
        left = max(1, gpus // cfg)
        sequence = 1 if heads is None else max(d for d in range(1, left + 1) if heads % d == 0)
    if cfg * sequence > gpus:
        raise WspxError(
            f"[lab.omni] cfg_parallel {cfg} x sequence_parallel {sequence} needs "
            f"{cfg * sequence} GPUs; this lab has {gpus}"
        )
    if cfg > 1:
        options["cfg_parallel_size"] = cfg
    elif section.cfg_batching:
        options["enable_cfg_batching"] = True
    if sequence > 1:
        options["ulysses_degree"] = sequence
    if section.cache != "none":
        options["cache_backend"] = section.cache
        if section.cache_config:
            options["cache_config"] = dict(section.cache_config)
    if not section.compile:
        options["enforce_eager"] = True
    if section.vae_tiling:
        options["vae_use_tiling"] = True
    options.update(section.options)
    custom = any(key in section.options for key in PLACEMENT if "offload" in key)
    offload = section.offload
    if offload == "auto":
        offload = "model" if gpu_bytes and weight_bytes > OFFLOAD_SHARE * gpu_bytes else "none"
    return Plan(options, offload, adaptive=section.offload == "auto" and not custom)


def pipeline_size(pipe: Any) -> tuple[int, int | None]:
    """A pipeline's weights in bytes as vLLM-Omni holds them (bfloat16), and the attention
    heads of its denoiser's blocks."""
    import torch

    modules: Iterable[Any] = (getattr(pipe, "components", None) or {}).values()
    count = 0
    seen: set[int] = set()
    for module in modules:
        if isinstance(module, torch.nn.Module):
            for param in module.parameters():
                if id(param) not in seen:
                    seen.add(id(param))
                    count += param.numel()
    config = getattr(getattr(pipe, "transformer", None), "config", None)
    heads = getattr(config, "num_attention_heads", None)
    return 2 * count, int(heads) if heads else None


def plan_for(section: Any, pipe: Any, presets: Iterable[Any]) -> Plan:
    """:func:`plan` for this machine's GPUs and this pipeline."""
    import torch

    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_bytes = torch.cuda.get_device_properties(0).total_memory if gpus else 0
    weight_bytes, heads = pipeline_size(pipe)
    guided = all(float(p.guidance) > 1.0 for p in presets)
    return plan(
        section,
        weight_bytes=weight_bytes,
        heads=heads,
        gpus=max(gpus, 1),
        gpu_bytes=gpu_bytes,
        guided=guided,
    )
