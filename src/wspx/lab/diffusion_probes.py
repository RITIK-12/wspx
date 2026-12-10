"""Probes on a diffusion pipeline, over its denoising steps.

Everything here runs the lab's live modules, so it sees the working tree.

- :class:`PromptReader`: what a layer reads from a prompt, the input of a cross-attention
  key or value projection when its denoiser reads a phrase (per token, or averaged). grep's
  ``prompt("…")`` and the ``concept_remap`` edit use it.
- :class:`StepRun`: one pipeline run that knows which denoiser call is running, by
  component, step and branch (0 is the prompt, 1 the negative prompt of classifier-free
  guidance), so a probe keeps only the steps a :class:`Window` selects, on the prompt's
  branch.
- :class:`AttentionTap`: queries and keys as an attention processor hands them to Diffusers'
  attention dispatch (rotary embeddings applied), for attention maps.
- The x0 lens (:func:`x0` and :func:`decode`): the clean video a step predicts, decoded.
"""

from __future__ import annotations

import inspect
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from wspx.errors import WspxError

# --------------------------------------------------------------------------- windows


@dataclass(frozen=True)
class Window:
    """Which denoising steps a probe keeps: step indices, or timesteps as a fraction of the
    schedule (1.0 is pure noise)."""

    first: int | None = None
    last: int | None = None
    t_low: float | None = None
    t_high: float | None = None
    spec: str = "every step"

    def holds(self, step: int, t: float) -> bool:
        if self.first is not None and self.last is not None and not self.first <= step <= self.last:
            return False
        return not (
            self.t_low is not None
            and self.t_high is not None
            and not self.t_low <= t <= self.t_high
        )


def window(spec: str | int | None) -> Window:
    """``5`` (one step), ``0-9`` (steps, from 0) or ``t0.8-1.0`` (timesteps as a fraction of
    the schedule's 1000)."""
    if spec is None or str(spec).strip().lower() in ("", "all"):
        return Window()
    text = str(spec).strip().replace(" ", "")
    m = re.fullmatch(r"t(\d*\.?\d+)-(\d*\.?\d+)", text)
    if m:
        lo, hi = sorted((float(m.group(1)), float(m.group(2))))
        if not 0.0 <= lo <= hi <= 1.0:
            raise WspxError(f"steps {spec!r}: timesteps are fractions from 0 to 1, e.g. t0.8-1.0")
        return Window(t_low=lo, t_high=hi, spec=f"timesteps {lo:g}-{hi:g}")
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", text)
    if m:
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if b < a:
            raise WspxError(f"steps {spec!r}: the range runs from low to high")
        return Window(first=a, last=b, spec=f"step {a}" if a == b else f"steps {a}-{b}")
    raise WspxError(
        f"steps {spec!r}: a step (5), a range of steps from 0 (0-9), or timesteps as a fraction "
        "of the schedule (t0.8-1.0, where 1.0 is pure noise)"
    )


# --------------------------------------------------------------------------- one run


@dataclass(frozen=True)
class Now:
    """The denoiser call that is running."""

    component: str
    step: int
    branch: int
    """0: the prompt; 1: the negative prompt (classifier-free guidance)."""
    t: float
    """The timestep as a fraction of the schedule (1.0 is pure noise)."""


def _timestep(args: tuple[Any, ...], kwargs: dict[str, Any]) -> float:
    t = kwargs.get("timestep", args[1] if len(args) > 1 else None)
    if isinstance(t, torch.Tensor):
        return float(t.detach().float().max())
    return float(t) if t is not None else 0.0


def first_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    sample = getattr(out, "sample", None)
    if isinstance(sample, torch.Tensor):
        return sample
    if isinstance(out, tuple | list) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise WspxError(f"a module returned {type(out).__name__}, not a tensor")


class StepRun:
    """One pipeline run whose probes see which denoiser call is running.

    Hooks added with :meth:`on` run only on kept calls: the prompt's branch, on a step the
    window holds. ``keep_io`` also keeps each call's latent input and prediction, for the
    guidance gap and the x0 lens."""

    def __init__(self, pipeline: Any, win: Window | None = None, *, keep_io: bool = False) -> None:
        self.pipeline = pipeline
        self.window = win or Window()
        self.keep_io = keep_io
        self.now: Now | None = None
        self.timesteps: list[float] = []
        self.calls: list[Now] = []
        self.kept: list[Now] = []
        self.latents: dict[int, torch.Tensor] = {}
        """Step → the latent the denoiser read (its first ``out_channels`` channels)."""
        self.preds: dict[tuple[int, int], torch.Tensor] = {}
        """(step, branch) → the denoiser's prediction."""
        self.grid: dict[str, tuple[int, int, int]] = {}
        """Component → its token grid (frames, height, width) in patches."""
        self._handles: list[Any] = []

    def active(self) -> bool:
        now = self.now
        return now is not None and now.branch == 0 and self.window.holds(now.step, now.t)

    def __enter__(self) -> StepRun:
        for name in self.pipeline.denoisers:
            module = getattr(self.pipeline, name)
            self._handles.append(
                module.register_forward_pre_hook(self._pre(name, module), with_kwargs=True)
            )
            self._handles.append(module.register_forward_hook(self._post))
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.now = None

    def _pre(self, component: str, module: Any) -> Callable[..., None]:
        def hook(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            value = _timestep(args, kwargs)
            if value not in self.timesteps:
                self.timesteps.append(value)
            step = self.timesteps.index(value)
            branch = sum(1 for c in self.calls if c.step == step)
            self.now = Now(component, step, branch, value / 1000.0)
            self.calls.append(self.now)
            if self.active():
                self.kept.append(self.now)
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if isinstance(hidden, torch.Tensor) and hidden.dim() == 5:
                patch = getattr(getattr(module, "config", None), "patch_size", None) or (1, 2, 2)
                f, h, w = hidden.shape[2:]
                pt, ph, pw = (int(p) for p in patch)
                self.grid[component] = (f // pt, h // ph, w // pw)
                if self.keep_io and branch == 0:
                    out_ch = int(getattr(module.config, "out_channels", hidden.shape[1]))
                    self.latents[step] = hidden[:, :out_ch].detach().float().clone()

        return hook

    def _post(self, _m: Any, _args: Any, output: Any) -> None:
        now = self.now
        if now is not None and self.keep_io:
            self.preds[(now.step, now.branch)] = first_tensor(output).detach().float().clone()
        self.now = None

    def on(
        self,
        module: torch.nn.Module,
        fn: Callable[[Now, tuple[Any, ...], Any], Any],
        *,
        replace: bool = False,
    ) -> None:
        """Call ``fn(now, inputs, output)`` after ``module`` runs on a kept call; with
        ``replace``, what it returns (when not None) replaces the module's output."""

        def hook(_m: Any, inputs: tuple[Any, ...], output: Any) -> Any:
            if not self.active():
                return None
            assert self.now is not None
            out = fn(self.now, inputs, output)
            return out if replace else None

        self._handles.append(module.register_forward_hook(hook))

    def go(self, args: dict[str, Any]) -> Any:
        from wspx.lab.renders import call

        with torch.no_grad():
            return call(self.pipeline.pipe, args)

    def require_kept(self, what: str) -> None:
        if self.kept:
            return
        ran = sorted({(c.component, c.step) for c in self.calls if c.branch == 0})
        steps = ", ".join(f"{c}@{s}" for c, s in ran[:12]) or "none"
        raise WspxError(
            f"{what}: no denoiser call in {self.window.spec} (the run's steps, as component@step: "
            f"{steps}{' …' if len(ran) > 12 else ''})"
        )

    def gaps(self) -> dict[int, float]:
        """Step → |prompt − negative prompt prediction| / |prompt prediction|."""
        out: dict[int, float] = {}
        for (step, branch), pred in self.preds.items():
            if branch == 0 and (step, 1) in self.preds:
                other = self.preds[(step, 1)]
                out[step] = float((pred - other).norm() / pred.norm().clamp_min(1e-12))
        return out

    def guided(self, step: int, args: dict[str, Any]) -> torch.Tensor:
        """The step's guided prediction, as the pipeline combines it."""
        cond = self.preds[(step, 0)]
        if (step, 1) not in self.preds:
            return cond
        component = next(c.component for c in self.calls if c.step == step)
        scale = float(args.get("guidance_scale", 1.0))
        if component != self.pipeline.denoisers[0] and args.get("guidance_scale_2") is not None:
            scale = float(args["guidance_scale_2"])
        uncond = self.preds[(step, 1)]
        return uncond + scale * (cond - uncond)


def module_of(pipeline: Any, param_or_module: str) -> torch.nn.Module:
    name = param_or_module
    if name.endswith((".weight", ".bias")):
        name = name.rsplit(".", 1)[0]
    try:
        module: torch.nn.Module = pipeline.get_submodule(name)
    except AttributeError as exc:
        raise WspxError(f"{param_or_module}: no such module in the pipeline") from exc
    return module


# --------------------------------------------------------------------------- what a layer reads


def _device(pipe: Any) -> torch.device:
    found = getattr(pipe, "_execution_device", None)
    if isinstance(found, torch.device):
        return found
    encoder = getattr(pipe, "text_encoder", None)
    if isinstance(encoder, torch.nn.Module):
        return next(encoder.parameters()).device
    return torch.device("cpu")


def max_length(pipe: Any) -> int | None:
    """The prompt length the pipeline encodes to by default (``max_sequence_length``)."""
    param = inspect.signature(pipe.__call__).parameters.get("max_sequence_length")
    if param is None or not isinstance(param.default, int):
        return None
    return int(param.default)


def encode(pipe: Any, phrase: str) -> tuple[torch.Tensor, int]:
    """The text states a pipeline gives its denoisers for ``phrase`` (``[1, L, d]``), and how
    many are real tokens (the rest is padding)."""
    fn = getattr(pipe, "encode_prompt", None)
    if fn is None:
        raise WspxError(
            f"{type(pipe).__name__} has no encode_prompt, so what its layers read from a "
            "prompt is not known"
        )
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {"prompt": phrase}
    if "do_classifier_free_guidance" in params:
        kwargs["do_classifier_free_guidance"] = False
    length = max_length(pipe)
    if "max_sequence_length" in params and length:
        kwargs["max_sequence_length"] = length
    if "device" in params:
        kwargs["device"] = _device(pipe)
    with torch.no_grad():
        out = fn(**kwargs)
    embeds = out[0] if isinstance(out, tuple | list) else out
    if not isinstance(embeds, torch.Tensor) or embeds.dim() != 3:
        raise WspxError(
            f"{type(pipe).__name__}.encode_prompt returned no [1, tokens, width] states"
        )
    return embeds, _real_tokens(pipe, phrase, embeds)


def _real_tokens(pipe: Any, phrase: str, embeds: torch.Tensor) -> int:
    length = int(embeds.shape[1])
    norms = embeds[0].float().norm(dim=-1)
    nonzero = int((norms > 0).sum())
    if 0 < nonzero < length and bool((norms[:nonzero] > 0).all()):
        return nonzero  # padding states are zeroed (Wan)
    tok = getattr(pipe, "tokenizer", None)
    if tok is not None:
        try:
            ids = tok(phrase, add_special_tokens=True, truncation=True, max_length=length)
            return max(1, min(length, len(ids["input_ids"])))
        except Exception:  # a tokenizer that takes other arguments: every state counts
            pass
    return length


class PromptReader:
    """What each layer reads from a phrase: its input when the denoiser reads the phrase's
    text states. A layer whose input is not the text (self-attention, feed-forward) reads
    nothing from it (``None``)."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline
        self._encoded: dict[str, tuple[torch.Tensor, int]] = {}
        self._states: dict[tuple[str, str], torch.Tensor | None] = {}

    def encoded(self, phrase: str) -> tuple[torch.Tensor, int]:
        if phrase not in self._encoded:
            self._encoded[phrase] = encode(self.pipeline.pipe, phrase)
        return self._encoded[phrase]

    def states(self, phrase: str, params: list[str]) -> dict[str, torch.Tensor | None]:
        """Param → ``[tokens, in]``: its module's input at the phrase's real tokens."""
        todo: dict[str, list[str]] = {}
        for param in params:
            if (phrase, param) not in self._states:
                todo.setdefault(param.split(".", 1)[0], []).append(param)
        for component, group in todo.items():
            if component not in self.pipeline.denoisers:
                self._states.update({(phrase, p): None for p in group})
                continue
            got = self._read(component, phrase, group)
            self._states.update({(phrase, p): got.get(p) for p in group})
        return {p: self._states[(phrase, p)] for p in params}

    def vector(self, phrase: str, param: str) -> torch.Tensor | None:
        found = self.states(phrase, [param])[param]
        return None if found is None else found.mean(0)

    def _read(self, component: str, phrase: str, params: list[str]) -> dict[str, torch.Tensor]:
        call = next((c for c in self.pipeline.calls if c.component == component), None)
        if call is None or not isinstance(call.kwargs.get("encoder_hidden_states"), torch.Tensor):
            raise WspxError(
                f"{component}: its recorded call takes no encoder_hidden_states, so what it "
                "reads from a prompt is not known"
            )
        root = getattr(self.pipeline, component)
        first = next(root.parameters())
        embeds, n = self.encoded(phrase)
        recorded = call.kwargs["encoder_hidden_states"]
        batch = int(recorded.shape[0])
        # the recorded call's dtype: the first parameter may be one Diffusers keeps in
        # float32 (Wan's scale_shift_table) while the layers that read the text are bf16
        context = embeds.to(first.device, recorded.dtype).expand(batch, -1, -1)
        length = int(context.shape[1])
        got: dict[str, torch.Tensor] = {}
        handles = []
        for param in params:
            name = param.split(".", 1)[1].rsplit(".", 1)[0]
            try:
                module = root.get_submodule(name)
            except AttributeError:
                continue

            def hook(_m: Any, inputs: tuple[Any, ...], param: str = param) -> None:
                if param not in got and inputs and isinstance(inputs[0], torch.Tensor):
                    got[param] = inputs[0].detach()

            handles.append(module.register_forward_pre_hook(hook))
        try:
            with torch.no_grad():
                root(
                    *call.args,
                    **{**call.kwargs, "encoder_hidden_states": context, "return_dict": False},
                )
        finally:
            for handle in handles:
                handle.remove()
        return {
            p: x[0, :n].float()
            for p, x in got.items()
            if x.dim() == 3 and int(x.shape[1]) == length
        }


def phrases_in(expression: str) -> list[str]:
    """The phrases of ``prompt("…")`` calls in a grep expression."""
    from wspx.lab.grep import Binary, Call, Node, Unary, parse

    found: list[str] = []

    def walk(node: Node) -> None:
        if isinstance(node, Call):
            if node.func == "prompt":
                found.append(str(node.arg))
            elif node.func == "abs":
                walk(node.arg)
        elif isinstance(node, Unary):
            walk(node.operand)
        elif isinstance(node, Binary):
            walk(node.left)
            walk(node.right)

    walk(parse(expression))
    return list(dict.fromkeys(found))


def aligned(source: torch.Tensor, dest: torch.Tensor) -> torch.Tensor:
    """``dest``'s rows paired with each of ``source``'s by relative position (first with
    first, last with last): the same rows when the two have as many tokens."""
    n, m = int(source.shape[0]), int(dest.shape[0])
    if n == m:
        return dest
    if n == 1:
        return dest[-1:]
    index = [round(i * (m - 1) / (n - 1)) for i in range(n)]
    return dest[index]


# --------------------------------------------------------------------------- attention


class AttentionTap:
    """Queries and keys of chosen attention modules, as their processors hand them to
    Diffusers' attention dispatch (rotary embeddings applied): ``on(label, query, key,
    scale)`` with ``[batch, tokens, heads, head_dim]`` tensors."""

    def __init__(
        self,
        modules: dict[str, torch.nn.Module],
        on: Callable[[str, torch.Tensor, torch.Tensor, float | None, bool], None],
        *,
        active: Callable[[], bool] = lambda: True,
    ) -> None:
        self.modules = modules
        self.on = on
        """``on(label, query, key, scale, cross)``: ``cross`` when the module was given
        another sequence to attend to (the text), not its own tokens."""
        self.active = active
        self.current: str | None = None
        self.cross = False
        self._patched: list[tuple[Any, Any]] = []
        self._handles: list[Any] = []

    def __enter__(self) -> AttentionTap:
        owners: dict[str, Any] = {}
        for label, module in self.modules.items():
            proc = getattr(module, "processor", None)
            owner = sys.modules.get(type(proc).__module__) if proc is not None else None
            if owner is None or not callable(getattr(owner, "dispatch_attention_fn", None)):
                raise WspxError(
                    f"{label}: its attention processor ({type(proc).__name__}) does not go "
                    "through Diffusers' attention dispatch, so its maps cannot be read"
                )
            owners[owner.__name__] = owner
            self._handles.append(
                module.register_forward_pre_hook(self._enter(label), with_kwargs=True)
            )
            self._handles.append(module.register_forward_hook(self._leave))
        for owner in owners.values():
            original = owner.dispatch_attention_fn

            def wrapped(
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                *args: Any,
                _original: Any = original,
                **kwargs: Any,
            ) -> Any:
                if self.current is not None and self.active():
                    scale = kwargs.get("scale")
                    if scale is None and len(args) > 3:
                        scale = args[3]
                    self.on(self.current, query.detach(), key.detach(), scale, self.cross)
                return _original(query, key, value, *args, **kwargs)

            owner.dispatch_attention_fn = wrapped
            self._patched.append((owner, original))
        return self

    def _enter(self, label: str) -> Callable[..., None]:
        def hook(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            context = kwargs.get("encoder_hidden_states", args[1] if len(args) > 1 else None)
            self.current, self.cross = label, isinstance(context, torch.Tensor)

        return hook

    def _leave(self, _m: Any, _a: Any, _o: Any) -> None:
        self.current, self.cross = None, False

    def __exit__(self, *exc: object) -> None:
        for owner, original in self._patched:
            owner.dispatch_attention_fn = original
        for handle in self._handles:
            handle.remove()
        self._patched.clear()
        self._handles.clear()


def _probs(
    query: torch.Tensor, key: torch.Tensor, scale: float | None, chunk: int = 1024
) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Softmax attention of batch 0, one head and a chunk of queries at a time:
    ``(head, first query, probs [chunk, keys])``."""
    q = query[0].float()
    k = key[0].float()
    s = float(scale) if scale is not None else q.shape[-1] ** -0.5
    for h in range(q.shape[1]):
        kh = k[:, h]
        for start in range(0, q.shape[0], chunk):
            yield h, start, torch.softmax(q[start : start + chunk, h] @ kh.T * s, dim=-1)


def key_mass(query: torch.Tensor, key: torch.Tensor, scale: float | None) -> torch.Tensor:
    """Each key's share of attention, averaged over heads and queries: ``[keys]``."""
    total = torch.zeros(key.shape[1], device=query.device)
    for _h, _s, p in _probs(query, key, scale):
        total += p.sum(0)
    return total / (query.shape[1] * query.shape[2])


def query_mass(
    query: torch.Tensor, key: torch.Tensor, scale: float | None, keys: list[int]
) -> torch.Tensor:
    """Each query's attention to ``keys`` together, averaged over heads: ``[queries]``."""
    total = torch.zeros(query.shape[1], device=query.device)
    for _h, start, p in _probs(query, key, scale):
        total[start : start + p.shape[0]] += p[:, keys].sum(-1)
    return total / query.shape[2]


def frame_mass(
    query: torch.Tensor, key: torch.Tensor, scale: float | None, per_frame: int
) -> torch.Tensor:
    """Self-attention between frames: ``[query frame, key frame]``, each row the share of
    its queries' attention on each frame, averaged over heads."""
    frames = query.shape[1] // per_frame
    which = torch.arange(key.shape[1], device=query.device) // per_frame
    out = torch.zeros(frames, frames, device=query.device)
    for _h, start, p in _probs(query, key, scale):
        to_frames = torch.zeros(p.shape[0], frames, device=p.device).index_add_(1, which, p)
        rows = torch.arange(start, start + p.shape[0], device=p.device) // per_frame
        out.index_add_(0, rows, to_frames)
    return out / (per_frame * query.shape[2])


# --------------------------------------------------------------------------- x0 lens


def flow_matching(pipe: Any) -> bool:
    sched = getattr(pipe, "scheduler", None)
    cfg = getattr(sched, "config", None)
    return type(sched).__name__.startswith("FlowMatch") or (
        cfg is not None
        and (
            getattr(cfg, "prediction_type", None) == "flow_prediction"
            or bool(getattr(cfg, "use_flow_sigmas", False))
        )
    )


def x0(latent: torch.Tensor, pred: torch.Tensor, t: float) -> torch.Tensor:
    """The clean latent a flow-matching step predicts: ``x_t − σ·v``, σ the timestep's
    fraction."""
    return latent - t * pred


def decode(pipe: Any, latents: torch.Tensor) -> np.ndarray:
    """Latents to frames (``[frames, h, w, 3]`` uint8), the way the pipeline decodes."""
    vae = getattr(pipe, "vae", None)
    if vae is None:
        raise WspxError(f"{type(pipe).__name__} has no vae to decode with")
    cfg = vae.config
    first = next(vae.parameters())
    z = latents.to(first.device, getattr(vae, "dtype", first.dtype))  # as the pipeline decodes
    mean, std = getattr(cfg, "latents_mean", None), getattr(cfg, "latents_std", None)
    if mean is not None and std is not None and z.dim() == 5:
        shape = (1, z.shape[1], 1, 1, 1)
        z = z * torch.tensor(std).view(shape).to(z) + torch.tensor(mean).view(shape).to(z)
    elif getattr(cfg, "scaling_factor", None) is not None:
        z = z / float(cfg.scaling_factor) + float(getattr(cfg, "shift_factor", None) or 0.0)
    else:
        raise WspxError(f"{type(vae).__name__}: no latent scaling in its config to decode with")
    with torch.no_grad():
        out = vae.decode(z, return_dict=False)[0]
    video = out.float().clamp(-1, 1) * 0.5 + 0.5
    # [b, c, f, h, w] for a video, [b, c, h, w] for an image
    arr = video[0].permute(1, 2, 3, 0) if video.dim() == 5 else video[0].permute(1, 2, 0)[None]
    frames: np.ndarray = (arr.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return frames


# --------------------------------------------------------------------------- heatmaps


def heat(values: np.ndarray, edge: int = 96) -> np.ndarray:
    """A ``[h, w]`` map as an RGB image (black through red to yellow), scaled to the map's own
    range and enlarged to about ``edge`` pixels on its longer side."""
    v = values.astype(np.float32)
    lo, hi = float(np.min(v)), float(np.max(v))
    v = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
    rgb = np.stack([np.clip(v * 2, 0, 1), np.clip(v * 2 - 1, 0, 1), np.zeros_like(v)], -1)
    scale = max(1, edge // max(v.shape))
    rgb = rgb.repeat(scale, 0).repeat(scale, 1)
    return (rgb * 255.0 + 0.5).astype(np.uint8)
