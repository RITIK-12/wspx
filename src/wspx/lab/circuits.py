"""Probes agents built by hand: attention patterns per loop pass, and activation patching.

**Sites.** A site is a module's output on one of its calls:

- ``resid.L6@2``: layer 6's output on its second pass (``resid.L6`` is the first);
- ``L6@2.self_attn.q_proj``: what that tensor's module outputs on layer 6's second pass
  (a key or address, as anywhere; without ``@k``, the first pass).

**attention**: the attention weights each head of a layer's attention gives the keys, on one
pass, from a query position: the strongest keys with their tokens, the mass no key took (an
attention sink's share, when the model has one), and the entropy. The weights are taken after
the softmax, so a relative position bias and any other term in the logits are in them.

**patch**: run a prompt with one site's output replaced by another site's (another pass, or
the same site on another prompt), and see how the answer moves: the KL at the last token, the
top tokens before and after, and a chosen token's log probability.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

from wspx.errors import WspxError
from wspx.lab import analysis
from wspx.lab.ir.model_ir import ModelIR
from wspx.lab.offload import device_of
from wspx.lab.probe import _first_tensor, call_of_pass

_RESID = re.compile(r"^resid\.L(\d+)(?:@(\d+))?$")
_PASSED = re.compile(r"^L(\d+)@(\d+)\.(.+)$")
_LAYER = re.compile(r"^L(\d+)(?:@(\d+))?$")


@dataclass
class Site:
    label: str
    module: str
    pass_: int
    param: str | None = None
    """A tensor of the module, for the pass → call mapping of looped layers."""

    def call(self, ir: ModelIR, calls: int) -> int | None:
        if self.param is None:
            return self.pass_ - 1 if self.pass_ <= calls else None
        return call_of_pass(ir, self.param, self.pass_, calls)


def layer_path(ir: ModelIR, i: int) -> str:
    stack = ir.structure.get("stack")
    if not stack:
        raise WspxError("this model has no layer stack: name a module's tensor instead")
    children = stack["children"]
    if not 0 <= i < len(children):
        raise WspxError(f"L{i}: the stack has layers L0-L{len(children) - 1}")
    return f"{stack['path']}.{children[i]}" if stack["path"] else children[i]


def resolve_site(ir: ModelIR, resolve: Callable[[str], list[Any]], spec: str) -> Site:
    spec = spec.strip()
    m = _RESID.match(spec)
    if m:
        i, k = int(m.group(1)), int(m.group(2) or 1)
        return Site(spec, layer_path(ir, i), k)
    m = _PASSED.match(spec)
    address, k = (f"L{m.group(1)}.{m.group(3)}", int(m.group(2))) if m else (spec, 1)
    targets = resolve(address)
    if not targets:
        raise WspxError(f"{spec}: names no tensor")
    param = targets[0].param
    return Site(spec, ir.params[param].module, k, param)


class _Softmaxes(torch.overrides.TorchFunctionMode):
    """The 4-D softmaxes run while a module runs, ``[batch, heads, queries, keys]``: the
    attention probabilities of an attention that does not return its weights."""

    def __init__(self) -> None:
        super().__init__()
        self.found: list[torch.Tensor] = []

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        name = getattr(func, "__name__", "")
        if name in ("softmax", "_softmax") and isinstance(out, torch.Tensor) and out.dim() == 4:
            self.found.append(out.detach())
        return out


@contextlib.contextmanager
def _softmax_calls(
    model: torch.nn.Module, modules: list[str]
) -> Iterator[dict[str, list[torch.Tensor]]]:
    """Per module call, the last 4-D softmax it ran (its attention probabilities)."""
    seen: dict[str, list[torch.Tensor]] = {m: [] for m in modules}
    modes: dict[str, _Softmaxes] = {}
    handles = []
    for name in modules:
        mod = model.get_submodule(name)

        def enter(_m: Any, _a: Any, key: str = name) -> None:
            mode = _Softmaxes()
            mode.__enter__()  # type: ignore[no-untyped-call]
            modes[key] = mode

        def leave(_m: Any, _a: Any, _o: Any, key: str = name) -> None:
            mode = modes.pop(key, None)
            if mode is None:
                return
            mode.__exit__(None, None, None)  # type: ignore[no-untyped-call]
            if mode.found:
                seen[key].append(mode.found[-1])

        handles.append(mod.register_forward_pre_hook(enter))
        handles.append(mod.register_forward_hook(leave))
    try:
        yield seen
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def _calls(model: torch.nn.Module, modules: list[str]) -> Iterator[dict[str, list[Any]]]:
    """Every output of each module, in call order."""
    seen: dict[str, list[Any]] = {m: [] for m in modules}
    handles = []
    for name in modules:
        mod = model.get_submodule(name)

        def hook(_m: Any, _a: Any, out: Any, key: str = name) -> None:
            seen[key].append(out)

        handles.append(mod.register_forward_hook(hook))
    try:
        yield seen
    finally:
        for h in handles:
            h.remove()


def _replace_first(out: Any, new: torch.Tensor) -> Any:
    if isinstance(out, torch.Tensor):
        return new
    if isinstance(out, tuple):
        items = list(out)
        for i, item in enumerate(items):
            if isinstance(item, torch.Tensor):
                items[i] = new
                return tuple(items)
    if hasattr(out, "last_hidden_state"):
        out.last_hidden_state = new
        return out
    raise WspxError("this site's output holds no tensor to patch")


# --------------------------------------------------------------------------- attention


def attention_modules(model: torch.nn.Module, ir: ModelIR, layer: int) -> list[str]:
    """The attention modules of a layer: those whose class name says attention and that hold
    the layer's query or key projections (or are the only such module)."""
    path = layer_path(ir, layer)
    found: list[str] = []
    for name, mod in model.named_modules():
        if not name.startswith(path + ".") or "attention" not in type(mod).__name__.lower():
            continue
        if any(found_name and name.startswith(found_name + ".") for found_name in found):
            continue  # a nested part of one already found
        found.append(name)
    if not found:
        raise WspxError(f"L{layer} has no module named like an attention")
    return found


@contextlib.contextmanager
def _eager(model: torch.nn.Module) -> Iterator[None]:
    """transformers' eager attention, which returns its weights (sdpa and flash do not)."""
    config = getattr(model, "config", None)
    configs = [
        c
        for c in [config, *(getattr(config, k, None) for k in ("text_config", "vision_config"))]
        if c is not None
    ]
    before = [getattr(c, "_attn_implementation", None) for c in configs]
    try:
        for c in configs:
            with contextlib.suppress(Exception):
                c._attn_implementation = "eager"
        yield
    finally:
        for c, b in zip(configs, before, strict=True):
            with contextlib.suppress(Exception):
                c._attn_implementation = b


def attention_weights(out: Any) -> torch.Tensor | None:
    """An attention module's weights, ``[batch, heads, queries, keys]``, from its output."""
    if isinstance(out, tuple):
        for item in out[1:]:
            if isinstance(item, torch.Tensor) and item.dim() == 4:
                return item
    return None


@dataclass
class HeadPattern:
    head: int
    keys: list[tuple[int, str, float]]
    """(position, token, weight) of the strongest keys."""
    sink: float
    """Weight no key took (a sink's share; 0 for a model without one)."""
    entropy: float
    self_weight: float


@dataclass
class Pattern:
    label: str
    module: str
    query: int
    query_token: str
    heads: list[HeadPattern] = field(default_factory=list)

    def render(self, limit: int = 32) -> str:
        lines = [
            f"{self.label} ({self.module}) · query position {self.query} {self.query_token!r} · "
            f"{len(self.heads)} head(s)"
        ]
        for h in self.heads[:limit]:
            keys = ", ".join(f"{p}:{t!r} {w:.2f}" for p, t, w in h.keys)
            lines.append(
                f"  h{h.head}: {keys} · sink {h.sink:.2f} · entropy {h.entropy:.2f} · self {h.self_weight:.2f}"
            )
        if len(self.heads) > limit:
            lines.append(f"  … {len(self.heads) - limit} more heads (heads=[…] picks them)")
        return "\n".join(lines)


def attention_pattern(
    model: torch.nn.Module,
    ir: ModelIR,
    text: Any,
    prompt: Any,
    *,
    layer: str,
    heads: list[int] | None = None,
    query: int = -1,
    top: int = 5,
) -> list[Pattern]:
    m = _LAYER.match(layer.strip())
    if not m:
        raise WspxError(f"layer {layer!r}: use L9 or L9@2 (its second pass)")
    i, k = int(m.group(1)), int(m.group(2) or 1)
    modules = attention_modules(model, ir, i)
    batch = text.batch([prompt], device_of(model))
    ids, mask = batch
    with (
        torch.no_grad(),
        _eager(model),
        _calls(model, modules) as seen,
        _softmax_calls(model, modules) as softmaxes,
    ):
        model(
            input_ids=ids,
            attention_mask=mask,
            use_cache=False,
            output_attentions=True,
            **batch.extra,
        )
    tokens = [text.decode([int(t)]) for t in ids[0].tolist()]
    out: list[Pattern] = []
    runs = 0
    for name in modules:
        calls = [attention_weights(c) for c in seen[name]]
        returned = [c for c in calls if c is not None]
        # an attention that does not return its weights: the softmax it ran (seen live:
        # Inkling's attention returns none, even in eager mode)
        found = returned or [s for s in softmaxes[name] if s.shape[-2] == len(tokens)]
        if not found:
            continue  # not an attention over the prompt (a gate named like one)
        runs = max(runs, len(found))
        if k > len(found):
            continue
        w = found[k - 1][0].float()  # (heads, queries, keys)
        q = query if query >= 0 else w.shape[1] + query
        if not 0 <= q < w.shape[1]:
            raise WspxError(f"query {query}: the prompt has {w.shape[1]} positions")
        offset = 0  # keys past the prompt's (sinks appended to the logits) count as the sink
        pattern = Pattern(
            f"L{i}@{k}" if k > 1 else f"L{i}", name, q, tokens[q] if q < len(tokens) else ""
        )
        for h in range(w.shape[0]) if heads is None else heads:
            if not 0 <= h < w.shape[0]:
                raise WspxError(f"head {h}: {name} has {w.shape[0]} heads")
            row = w[h, q, : len(tokens)]
            total = float(row.sum())
            vals, idx = row.topk(min(top, row.numel()))
            keys = []
            for v, j in zip(vals.tolist(), idx.tolist(), strict=True):
                pos = j - offset
                tok = tokens[pos] if 0 <= pos < len(tokens) else "(sink)"
                keys.append((pos, tok, float(v)))
            p = row.clamp_min(1e-12) / max(total, 1e-12)
            entropy = float(-(p * p.log()).sum())
            self_w = float(row[q + offset]) if q + offset < row.numel() else 0.0
            pattern.heads.append(HeadPattern(h, keys, max(0.0, 1.0 - total), entropy, self_w))
        out.append(pattern)
    if not out:
        if runs:
            raise WspxError(f"L{i} ran {runs} time(s) on this prompt, not {k}")
        raise WspxError(
            f"no attention in L{i} gave its weights or a softmax over the prompt's keys; this "
            "model's attention cannot be read this way"
        )
    return out


# --------------------------------------------------------------------------- patching


@dataclass
class PatchResult:
    source: str
    target: str
    kl: float
    before: list[tuple[str, float]]
    after: list[tuple[str, float]]
    token: str | None = None
    token_before: float | None = None
    token_after: float | None = None
    positions: str = "all"

    def render(self) -> str:
        lines = [
            f"patched {self.target} with {self.source} ({self.positions}): KL at the last token "
            f"{self.kl:.4g}",
            "  before: " + ", ".join(f"{t!r} {p:.3f}" for t, p in self.before),
            "  after:  " + ", ".join(f"{t!r} {p:.3f}" for t, p in self.after),
        ]
        if self.token is not None and self.token_before is not None:
            lines.append(
                f"  log p({self.token!r}): {self.token_before:.3f} → {self.token_after:.3f} "
                f"({(self.token_after or 0) - self.token_before:+.3f})"
            )
        return "\n".join(lines)


def patch_activation(
    model: torch.nn.Module,
    ir: ModelIR,
    text: Any,
    prompt: Any,
    *,
    source: Site,
    target: Site,
    source_prompt: Any = None,
    positions: list[int] | None = None,
    token: str | None = None,
    top: int = 5,
) -> PatchResult:
    """``prompt`` run with ``target``'s output replaced by ``source``'s (from ``source_prompt``
    when given, else the same prompt)."""
    device = device_of(model)
    batch = text.batch([prompt], device)
    ids, mask = batch
    modules = sorted({source.module, target.module})
    with torch.no_grad(), _calls(model, modules) as seen:
        clean = analysis.forward(model, ir, ids, mask, batch.extra)[0, -1].float()
    src_seen = seen
    if source_prompt is not None:
        sbatch = text.batch([source_prompt], device)
        with torch.no_grad(), _calls(model, [source.module]) as other:
            analysis.forward(model, ir, sbatch.ids, sbatch.mask, sbatch.extra)
        src_seen = {**seen, source.module: other[source.module]}
    s_calls = src_seen[source.module]
    s_call = source.call(ir, len(s_calls))
    if s_call is None or s_call >= len(s_calls):
        raise WspxError(f"{source.label}: that pass did not run ({len(s_calls)} call(s))")
    t_count = len(seen[target.module])
    t_call = target.call(ir, t_count)
    if t_call is None or t_call >= t_count:
        raise WspxError(f"{target.label}: that pass did not run ({t_count} call(s))")
    value = _first_tensor(s_calls[s_call])
    shape_t = _first_tensor(seen[target.module][t_call])
    if value is None or shape_t is None:
        raise WspxError("a site's output holds no tensor")
    value = value.detach()
    if positions is None and value.shape != shape_t.shape:
        raise WspxError(
            f"{source.label} is {tuple(value.shape)} and {target.label} {tuple(shape_t.shape)}: "
            "patch the same kind of site, or pick positions (e.g. [-1]) on prompts of other lengths"
        )
    counter = {"n": 0}

    def hook(_m: Any, _a: Any, out: Any) -> Any:
        n = counter["n"]
        counter["n"] += 1
        if n != t_call:
            return None
        current = _first_tensor(out)
        assert current is not None
        if positions is None:
            new = value.to(current.dtype)
        else:
            new = current.clone()
            seq = current.shape[1] if current.dim() >= 3 else current.shape[0]
            sseq = value.shape[1] if value.dim() >= 3 else value.shape[0]
            for p in positions:
                tp, sp = p % seq, p % sseq
                if current.dim() >= 3:
                    new[:, tp] = value[:, sp].to(current.dtype)
                else:
                    new[tp] = value[sp].to(current.dtype)
        return _replace_first(out, new)

    handle = model.get_submodule(target.module).register_forward_hook(hook)
    try:
        with torch.no_grad():
            patched = analysis.forward(model, ir, ids, mask, batch.extra)[0, -1].float()
    finally:
        handle.remove()
    p, q = torch.log_softmax(clean, -1), torch.log_softmax(patched, -1)
    kl = float((p.exp() * (p - q)).sum())

    def tops(lp: torch.Tensor) -> list[tuple[str, float]]:
        vals, idx = lp.exp().topk(top)
        return [(text.decode([int(i)]), float(v)) for v, i in zip(vals, idx, strict=True)]

    result = PatchResult(
        source.label + (" (source prompt)" if source_prompt is not None else ""),
        target.label,
        kl if math.isfinite(kl) else math.inf,
        tops(p),
        tops(q),
        positions="all positions" if positions is None else f"positions {positions}",
    )
    if token is not None:
        bare = token.lstrip("#")
        tid = int(bare) if text.tokenizer is None and bare.isdigit() else text.token_id(token)
        result.token, result.token_before, result.token_after = token, float(p[tid]), float(q[tid])
    return result
