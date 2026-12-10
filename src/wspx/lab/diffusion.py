"""Diffusers pipelines as wspx models.

A folder or repo with ``model_index.json`` loads through Diffusers. Its ``nn.Module``
components (``transformer``, ``transformer_2``, ``text_encoder``, ``vae``, ...) become one
module, :class:`Pipeline`, whose parameters carry the component's name
(``transformer_2.blocks.12.attn2.to_k.weight``). The pipeline holds the same module objects,
so an edit made through the lab is what the pipeline renders with.

The model map is traced from the denoisers' own calls: a short run of the pipeline (two
steps at a small size) records each denoiser's call arguments, and the IR replays them. A
two-expert model like Wan2.2 A14B runs a step on each side of its switch point, so both
experts are traced.

Keys carry the component: the main denoiser's (the first) are bare (``L12.attn2.to_k``),
every other component's are prefixed, ``transformer_2:L12.attn2.to_k`` for another
denoiser's layer stack and ``vae:decoder.conv_in`` elsewhere.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from wspx.errors import ModelLoadError

SEPARATOR = ":"
"""Between a component and its key: ``transformer_2:L12.attn2.to_k``."""
DENOISERS = ("transformer", "transformer_2", "transformer_3", "unet", "prior", "decoder")
"""Components that predict noise (or velocity), the main one first."""
PROBE_STEPS = 2
CANARY_SEED = 1234


def is_pipeline(path: Path | None) -> bool:
    return path is not None and (Path(path) / "model_index.json").is_file()


def pipeline_class(path: Path) -> str:
    data = json.loads((Path(path) / "model_index.json").read_text())
    return str(data.get("_class_name", "DiffusionPipeline"))


def _first_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    sample = getattr(out, "sample", None)
    if isinstance(sample, torch.Tensor):
        return sample
    if isinstance(out, tuple | list) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise ModelLoadError(f"a denoiser returned {type(out).__name__}, not a tensor")


def _detached(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_detached(v) for v in value)
    if isinstance(value, list):
        return [_detached(v) for v in value]
    if isinstance(value, dict):
        return {k: _detached(v) for k, v in value.items()}
    return value


@dataclass
class Call:
    """One recorded denoiser call: which component, and its arguments."""

    component: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any] = field(default_factory=dict)


class Pipeline(torch.nn.Module):
    """A Diffusers pipeline's ``nn.Module`` components as one module.

    ``forward`` replays the recorded denoiser calls (:attr:`calls`) and returns their
    predictions, flattened and joined: what the model map traces and the denoiser canary
    compares."""

    pipe: Any
    """The Diffusers pipeline (not a submodule: its modules are this module's)."""

    def __init__(self, pipe: Any, denoisers: list[str]) -> None:
        super().__init__()
        object.__setattr__(self, "pipe", pipe)  # not a submodule: its modules are added below
        self.denoisers = list(denoisers)
        self.components: dict[str, str] = {}
        """Component → its class."""
        for name, component in sorted(pipe.components.items()):
            if isinstance(component, torch.nn.Module):
                self.add_module(name, component)
                self.components[name] = type(component).__name__
        if not self.denoisers:
            raise ModelLoadError(
                f"{type(pipe).__name__} has no denoiser among its components "
                f"({', '.join(self.components)})"
            )
        self.calls: list[Call] = []

    @property
    def main(self) -> str:
        return self.denoisers[0]

    def forward(self, calls: list[Call] | None = None) -> torch.Tensor:
        outs = []
        for call in calls if calls is not None else self.calls:
            out = getattr(self, call.component)(*call.args, **{**call.kwargs, "return_dict": False})
            outs.append(_first_tensor(out).flatten().float())
        if not outs:
            raise ModelLoadError("no denoiser calls were recorded for this pipeline")
        return torch.cat(outs)

    def record(self, inputs: dict[str, Any] | None = None, *, steps: int = PROBE_STEPS) -> None:
        """Run the pipeline briefly and keep each denoiser's first call; a denoiser the run
        did not reach (a switch point outside it) replays another's arguments, which take the
        same shapes."""
        seen: dict[str, Call] = {}
        handles = []
        for name in self.denoisers:

            def hook(_module: Any, args: Any, kwargs: Any, name: str = name) -> None:
                if name not in seen:
                    seen[name] = Call(name, _detached(tuple(args)), _detached(dict(kwargs)))

            module = getattr(self, name)
            handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))
        try:
            with torch.no_grad():
                self.pipe(**(inputs or probe_inputs(self.pipe)), num_inference_steps=steps)
        finally:
            for handle in handles:
                handle.remove()
        if not seen:
            raise ModelLoadError(f"{type(self.pipe).__name__}: the probe run called no denoiser")
        first = next(iter(seen.values()))
        self.calls = [
            seen.get(name) or Call(name, first.args, first.kwargs) for name in self.denoisers
        ]

    def info(self) -> dict[str, Any]:
        """What ``arch`` shows about the pipeline."""
        sizes = {
            name: sum(p.numel() for p in getattr(self, name).parameters())
            for name in self.components
        }
        out: dict[str, Any] = {
            "pipeline": type(self.pipe).__name__,
            "components": {n: [c, sizes[n]] for n, c in self.components.items()},
            "denoisers": self.denoisers,
        }
        boundary = getattr(getattr(self.pipe, "config", None), "boundary_ratio", None)
        if boundary is not None:
            out["boundary_ratio"] = float(boundary)
        return out


def denoisers_of(pipe: Any) -> list[str]:
    found = [n for n in DENOISERS if isinstance(pipe.components.get(n), torch.nn.Module)]
    return found


def probe_inputs(pipe: Any) -> dict[str, Any]:
    """The smallest call the pipeline accepts: a short prompt, the smallest size its VAE and
    patches allow, the fewest frames, and blank images where it takes them."""
    import inspect

    params = inspect.signature(pipe.__call__).parameters
    found: Any = (
        getattr(pipe, "vae_scale_factor_spatial", None)
        or getattr(pipe, "vae_scale_factor", None)
        or 8
    )
    spatial = int(found)
    size = spatial * 4
    inputs: dict[str, Any] = {"prompt": "a probe", "output_type": "latent"}
    if "height" in params:
        inputs["height"] = size
    if "width" in params:
        inputs["width"] = size
    if "num_frames" in params:
        inputs["num_frames"] = int(getattr(pipe, "vae_scale_factor_temporal", 4)) + 1
    if "generator" in params:
        inputs["generator"] = torch.Generator().manual_seed(0)
    if "max_sequence_length" in params:
        inputs["max_sequence_length"] = 16
    if "image" in params:
        from PIL import Image

        inputs["image"] = Image.new("RGB", (size, size), (127, 127, 127))
    return inputs


def component_of(name: str) -> tuple[str, str]:
    """``transformer_2.blocks.0.x.weight`` → (``transformer_2``, ``blocks.0.x.weight``)."""
    component, _, rest = name.partition(".")
    return component, rest


def rename_keys(pipeline: Pipeline) -> Callable[[dict[str, Any]], None]:
    """The structure's keys with components: bare for the main denoiser, ``c:L<i>.<rest>``
    for another denoiser's layer stack, ``c:<rest>`` for anything else."""
    from wspx.lab.ir.structure import strip_weight

    main = pipeline.main
    others = [d for d in pipeline.denoisers if d != main]

    def rename(structure: dict[str, Any]) -> None:
        keys: dict[str, str] = structure["keys"]
        stack = structure.get("stack") or {}
        main_prefix = f"{stack.get('path', '')}." if stack else ""
        stacks: dict[str, tuple[str, list[str]]] = {}
        for record in structure.get("others", []):
            path = str(record["path"])
            component = path.split(".", 1)[0]
            if component in others and component not in stacks:
                stacks[component] = (path, [])
        children: dict[str, list[str]] = {}
        for name, current in list(keys.items()):
            component, rest = component_of(name)
            if main_prefix and name.startswith(main_prefix):
                continue  # the main stack: L<i>.<rest>
            if component in stacks:
                path = stacks[component][0]
                if name.startswith(path + "."):
                    child, _, inner = name[len(path) + 1 :].partition(".")
                    order = children.setdefault(component, [])
                    if child not in order:
                        order.append(child)
                    index = order.index(child)
                    inner = strip_weight(inner)
                    keys[name] = f"{component}{SEPARATOR}L{index}" + (f".{inner}" if inner else "")
                    continue
            if current in ("embed", "unembed"):
                continue
            short = strip_weight(rest) or rest
            keys[name] = short if component == main else f"{component}{SEPARATOR}{short}"
        # the ends of the stack are the main denoiser's own (the other experts run after it
        # in the traced calls, but they are not its output head)
        for end in ("stem", "final"):
            structure[end] = [n for n in structure.get(end, []) if component_of(n)[0] == main]
        norm = structure.get("final_norm")
        if norm is not None and not str(norm).startswith(main + "."):
            structure["final_norm"] = None
            structure["final_norm_params"] = []
        if structure.get("hidden") is None and stack:
            structure["hidden"] = _width(pipeline, str(stack.get("path", "")))
        structure["pipeline"] = pipeline.info()

    return rename


def _width(pipeline: Pipeline, path: str) -> int | None:
    """The width of the main stack's stream (what grep splits writers by): its first block's
    output on the main denoiser's recorded call. A pipeline has no token embedding or
    ``hidden_size`` to read it from."""
    try:
        blocks = pipeline.get_submodule(path)
    except AttributeError:
        return None
    first = next(iter(blocks.children()), None)
    call = next((c for c in pipeline.calls if c.component == pipeline.main), None)
    if first is None or call is None:
        return None
    seen: list[int] = []
    handle = first.register_forward_hook(
        lambda _m, _a, out: seen.append(int(_first_tensor(out).shape[-1]))
    )
    try:
        with torch.no_grad():
            pipeline([call])
    finally:
        handle.remove()
    return seen[0] if seen else None


@dataclass
class LoadedPipeline:
    pipeline: Pipeline
    readable: dict[str, tuple[Path, str]]


def load_pipeline(
    path: Path,
    *,
    dtype: torch.dtype,
    device: str | None,
    local_only: bool = True,
    streamed: bool = False,
) -> LoadedPipeline:
    """The pipeline in ``path``, on ``device``, its denoiser calls recorded. ``streamed``:
    its layer blocks stay in host memory and run on ``device`` one at a time (vLLM-Omni
    holds the GPU copy)."""
    try:
        from diffusers import DiffusionPipeline
    except ImportError as exc:
        raise ModelLoadError(
            "this is a Diffusers pipeline (model_index.json): pip install 'wspx[diffusion]'"
        ) from exc
    from wspx.lab import devices

    load: Any = DiffusionPipeline.from_pretrained
    pipe = load(str(path), dtype=dtype, local_files_only=local_only)
    target = devices.default(device)
    if not streamed:
        pipe.to(target)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    pipeline = Pipeline(pipe, denoisers_of(pipe))
    pipeline.eval()
    if streamed:
        import sys

        from wspx.lab.offload import stream

        placed = stream(pipeline, target)
        print(f"wspx lab: {placed.describe()}", file=sys.stderr, flush=True)
    pipeline.record()
    return LoadedPipeline(pipeline, verbatim(path, pipeline))


def verbatim(path: Path, pipeline: Pipeline) -> dict[str, tuple[Path, str]]:
    """Component parameters stored under their own name and shape in the component's folder
    (the base values ``transplant source="base"`` and the canary read)."""
    from wspx.lab.loader import _verbatim_tensors

    out: dict[str, tuple[Path, str]] = {}
    for name in pipeline.components:
        folder = Path(path) / name
        if not folder.is_dir():
            continue
        found = _verbatim_tensors(folder, getattr(pipeline, name))
        out.update({f"{name}.{k}": v for k, v in found.items()})
    return out


@dataclass
class Canary:
    """How far the edited denoisers' predictions moved from the base's on the recorded
    calls: ``rel`` is ‖edited − base‖ / ‖base‖ over every denoiser."""

    rel: float
    per_denoiser: dict[str, float]
    finite: bool


def canary(pipeline: Pipeline, base: dict[str, torch.Tensor] | None) -> tuple[Canary, Any]:
    """The canary against ``base`` (the base's predictions, from an earlier call), and this
    call's predictions per denoiser (to keep as ``base`` when this is the base)."""
    preds: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for call in pipeline.calls:
            preds[call.component] = pipeline([call]).cpu()
    if base is None:
        return Canary(
            0.0, dict.fromkeys(preds, 0.0), all(bool(p.isfinite().all()) for p in preds.values())
        ), preds
    per = {}
    num = den = 0.0
    for name, pred in preds.items():
        ref = base[name]
        diff = float((pred - ref).norm())
        size = float(ref.norm()) or 1.0
        per[name] = diff / size
        num += diff**2
        den += size**2
    finite = all(bool(p.isfinite().all()) for p in preds.values())
    return Canary((num / den) ** 0.5 if den else 0.0, per, finite), preds


def ir_kwargs(model: Any) -> dict[str, Any]:
    """What ``build_ir`` needs for a pipeline: its recorded calls replay as the example
    inputs, and its keys carry components."""
    if not isinstance(model, Pipeline):
        return {}
    return {"example_inputs": {}, "rename": rename_keys(model)}


def pipe_of(model: Any) -> Any:
    """The Diffusers pipeline behind a :class:`Pipeline` (``None`` for other models)."""
    return model.pipe if isinstance(model, Pipeline) else None
