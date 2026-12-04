"""``fit_lowrank``'s pieces: teacher-forced batches (image prompts included) and low-rank
paths on selected experts of a stack.

Seen live (0.3.1, ERQA): an agent spent four ``run`` calls reading wspx's source to learn
that ``fit_lowrank`` ran image prompts without their pixels and refused expert stacks,
about 93% of Inkling 2 Mini's parameters, so it could not learn image-conditioned
behaviour on a multimodal benchmark.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from wspx.errors import PatchError
from wspx.lab.media import is_media
from wspx.lab.text import Prompt, Text

TOKENS_PER_CHUNK = 8192
"""At most this many positions (rows × width) per forward pass: the logits and the saved
activations of an image prompt are large, so long prompts share a pass with fewer others."""


@dataclass
class Chunk:
    """Pairs teacher-forced in one forward pass: each row is a prompt and its completion,
    left-padded, so every completion ends at the last column."""

    ids: torch.Tensor
    mask: torch.Tensor
    extra: dict[str, torch.Tensor]
    rows: torch.Tensor
    """The row of each completion token."""
    cols: torch.Tensor
    """The position whose logits predict it."""
    targets: torch.Tensor
    lengths: torch.Tensor
    """Each row's completion length."""

    @property
    def pairs(self) -> int:
        return int(self.ids.shape[0])

    def nll(self, logits: torch.Tensor) -> torch.Tensor:
        """The sum over rows of each row's mean negative log likelihood of its completion."""
        picked = logits[self.rows, self.cols].float()
        logp = torch.log_softmax(picked, dim=-1).gather(1, self.targets[:, None])[:, 0]
        per_row = torch.zeros(self.pairs, device=logp.device).index_add(0, self.rows, -logp)
        return (per_row / self.lengths).sum()


def chunks(
    text: Text,
    pairs: Sequence[tuple[Prompt, list[int]]],
    *,
    batch: int,
    device: torch.device | str,
    tokens: int = TOKENS_PER_CHUNK,
) -> list[Chunk]:
    """The pairs in forward passes of up to ``batch`` rows (and ``tokens`` positions):
    image and chat prompts with their pixel inputs, token-id and text prompts apart from
    them (a processor batch takes no token ids)."""
    lengths = [len(_prompt_ids(text, p)) + len(c) for p, c in pairs]
    out: list[Chunk] = []
    for media in (False, True):
        group = [i for i, (p, _) in enumerate(pairs) if is_media(p) == media]
        part: list[int] = []
        for i in group:
            width = max([lengths[j] for j in part] + [lengths[i]])
            if part and (len(part) >= batch or (len(part) + 1) * width > tokens):
                out.append(_chunk(text, [pairs[j] for j in part], device))
                part = []
            part.append(i)
        if part:
            out.append(_chunk(text, [pairs[j] for j in part], device))
    return out


def _prompt_ids(text: Text, prompt: Prompt) -> list[int]:
    if is_media(prompt):
        batch = text._batch([prompt])
        return [int(t) for t in batch.ids[0][batch.mask[0].bool()].tolist()]
    return text.ids(prompt)


def _chunk(text: Text, part: list[tuple[Prompt, list[int]]], device: torch.device | str) -> Chunk:
    rendered = text._batch([p for p, _ in part])
    ids, mask = rendered.ids, rendered.mask.bool()
    full = [ids[i][mask[i]].tolist() + c for i, (_, c) in enumerate(part)]
    width = max(len(r) for r in full)
    rows = len(part)
    new_ids = torch.full((rows, width), text.pad_id, dtype=torch.long)
    new_mask = torch.zeros((rows, width), dtype=torch.long)
    for i, r in enumerate(full):
        new_ids[i, width - len(r) :] = torch.tensor(r)
        new_mask[i, width - len(r) :] = 1
    extra: dict[str, torch.Tensor] = {}
    for key, value in rendered.extra.items():
        if value.dim() >= 2 and value.shape[:2] == ids.shape and not value.is_floating_point():
            # per token (token types): laid out again with the rows, 0 on the completion
            laid = value.new_zeros((rows, width, *value.shape[2:]))
            for i, (_, c) in enumerate(part):
                real = value[i][mask[i]]
                laid[i, width - len(c) - len(real) : width - len(c)] = real
            extra[key] = laid.to(device)
        else:
            extra[key] = value.to(device)
    r_idx, c_idx, targets = [], [], []
    for i, (_, c) in enumerate(part):
        for j, token in enumerate(c):
            r_idx.append(i)
            c_idx.append(width - len(c) - 1 + j)
            targets.append(token)
    return Chunk(
        new_ids.to(device),
        new_mask.to(device),
        extra,
        torch.tensor(r_idx, device=device),
        torch.tensor(c_idx, device=device),
        torch.tensor(targets, device=device),
        torch.tensor([len(c) for _, c in part], dtype=torch.float32, device=device),
    )


# --------------------------------------------------------------------------- experts


def experts_of(selector: Any, count: int, address: str) -> list[int]:
    """The experts an address selects along a stack's first dim."""
    if isinstance(selector, int):
        picked = [selector]
    elif isinstance(selector, slice):
        picked = list(range(count))[selector]
    elif isinstance(selector, list | tuple):
        picked = [int(e) for e in selector]
    else:
        raise PatchError(f"{address}: select experts with an index, a list or a slice")
    bad = [e for e in picked if not -count <= e < count]
    if bad:
        raise PatchError(f"{address}: no expert {bad[0]} (the stack has {count})")
    return sorted({e % count for e in picked})


_GETITEM = {torch.Tensor.__getitem__}
_TRANSPOSE = {
    torch.Tensor.t,
    torch.t,
    torch.Tensor.transpose,
    torch.transpose,
    torch.Tensor.T.__get__,  # type: ignore[attr-defined]
    torch.Tensor.mT.__get__,  # type: ignore[attr-defined]
}
_LINEAR = {F.linear}
_MATMUL = {torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__, torch.mm, torch.Tensor.mm}


class ExpertPaths(TorchFunctionMode):
    """Adds ``U Vᵀ`` (in float) to each product with a selected expert's slice of a stack.

    A model's own per-expert loop (``_eager_experts``) takes ``w[e]`` and multiplies by
    it; the slice is tagged where it is taken (``__getitem__`` on the stack), followed
    through transposes, and the product gets the low-rank path beside it, as an
    ``nn.Linear`` target gets it from a forward hook. A function mode sits above autograd,
    so the factors learn. ``factors[(param, e)] = (U, V)``: ``Δ w[e] = U Vᵀ``."""

    def __init__(
        self,
        params: dict[str, torch.Tensor],
        factors: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        super().__init__()
        self.factors = factors
        self.hits: set[tuple[str, int]] = set()
        """(param, expert) pairs whose slice a product used: routed to by some prompt."""
        self._by_id = {id(p): n for n, p in params.items()}
        self._tagged: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def watch(self, name: str, param: torch.Tensor) -> None:
        """``name``'s tensor as its module holds it now (a streamed model may hold another
        object between passes)."""
        self._by_id = {i: n for i, n in self._by_id.items() if n != name}
        self._by_id[id(param)] = name

    def clear(self) -> None:
        self._tagged.clear()

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        if not args or not isinstance(out, torch.Tensor):
            return out
        first = args[0]
        if func in _GETITEM and id(first) in self._by_id and len(args) > 1:
            name = self._by_id[id(first)]
            expert = _index(args[1])
            factor = self.factors.get((name, expert)) if expert is not None else None
            if factor is not None and expert is not None and out.dim() == 2:
                self._tagged[id(out)] = (out, factor[0], factor[1])
                self.hits.add((name, expert))
        elif func in _TRANSPOSE and id(first) in self._tagged and out.dim() == 2:
            _, left, right = self._tagged[id(first)]
            self._tagged[id(out)] = (out, right, left)
        elif len(args) > 1 and id(args[1]) in self._tagged:
            _, left, right = self._tagged[id(args[1])]  # Δ(this operand) = left rightᵀ
            x = args[0]
            if func in _LINEAR:  # x Δᵀ
                return out + ((x.to(right.dtype) @ right) @ left.T).to(out.dtype)
            if func in _MATMUL:  # x Δ
                return out + ((x.to(left.dtype) @ left) @ right.T).to(out.dtype)
        return out


def _index(selector: Any) -> int | None:
    if isinstance(selector, int):
        return selector
    if (
        isinstance(selector, torch.Tensor)
        and selector.dim() == 0
        and not selector.is_floating_point()
    ):
        return int(selector)
    return None
