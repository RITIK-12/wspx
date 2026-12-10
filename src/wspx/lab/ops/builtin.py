"""Built-in ops. Each compiles against the current weights into concrete deltas."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from wspx.errors import PatchError
from wspx.lab import patch
from wspx.lab.ir.model_ir import Target
from wspx.lab.ops import OpContext, merge_only
from wspx.lab.patch import TensorDelta
from wspx.lab.tensors import Index, normalize_index, select


def _free_dims(index: Index) -> list[int]:
    return [d for d, s in enumerate(index) if not isinstance(s, int)]


def _index(ctx: OpContext, target: Target) -> Index:
    return normalize_index(target.index, len(ctx.ir.params[target.param].shape))


def _narrow(index: Index, dim: int, picks: list[int] | None, size: int) -> Index:
    if picks is None:
        return index
    current = index[dim]
    base = list(range(*current.indices(size))) if isinstance(current, slice) else list(current)  # type: ignore[arg-type]
    try:
        chosen = [base[i] for i in picks]
    except IndexError:
        raise PatchError(f"unit index out of range (0-{len(base) - 1})") from None
    return (*index[:dim], chosen, *index[dim + 1 :])


def _lowrank_on(
    ctx: OpContext, target: Target, index: Index, along: dict[int, torch.Tensor], **meta: Any
) -> TensorDelta:
    """Build ``Δ[index] = a ⊗ b`` where ``along`` maps two param dims to their vectors."""
    free = _free_dims(index)
    if len(free) != 2:
        raise PatchError(f"{target.address}: needs a 2-D block, selection leaves {len(free)} dims")
    first, second = free
    if set(along) != {first, second}:
        raise PatchError(
            f"{target.address}: vectors given for dims {sorted(along)}, block has {free}"
        )
    shape = ctx.ir.params[target.param].shape
    return patch.lowrank(
        target.param,
        tuple(shape),
        ctx.base_hash(target.param),
        along[first],
        along[second],
        index=index,
        **meta,
    )


def _layout(ctx: OpContext, target: Target) -> tuple[int, int]:
    role = target.role or ctx.ir.primary_role(target.param)
    shape = ctx.ir.params[target.param].shape
    if role is not None and role.in_dim is not None and role.out_dim is not None:
        return role.in_dim, role.out_dim
    if len(shape) == 2:
        return 1, 0  # nn.Linear convention when the graph said nothing
    raise PatchError(f"{target.address}: unknown matrix layout")


def _residual_side(ctx: OpContext, target: Target) -> str:
    """Whether the residual stream is this weight's output ("out") or its input ("in")."""
    role = target.role or ctx.ir.primary_role(target.param)
    if role is None:
        return "out"
    if role.kind in ("reader", "router", "unembed"):
        return "in"
    if role.kind == "expert":
        return "out" if ctx.ir.expert_writes_stream(target.param) else "in"
    return "out"


def _per_expert(ctx: OpContext, targets: list[Target]) -> list[Target]:
    """A 3-D expert tensor as one matrix per expert: rank-1 ops act on one matrix at a time."""
    out: list[Target] = []
    for target in targets:
        role = target.role or ctx.ir.primary_role(target.param)
        index = _index(ctx, target)
        if role is None or role.experts is None or not isinstance(index[0], slice):
            out.append(target)
            continue
        n = ctx.ir.params[target.param].shape[0]
        key = ctx.ir.key_of(target.param)
        for e in range(*index[0].indices(n)):
            out.append(Target(target.param, (e, *index[1:]), f"{key}[{e}]", target.role))
    return out


# --------------------------------------------------------------------------- primitives


def ablate(ctx: OpContext, targets: Any, *, units: list[int] | None = None) -> list[TensorDelta]:
    """Zero the selected weights (``units`` narrows the unit axis: columns of writers, rows of readers)."""
    return set_(ctx, targets, value=0.0, units=units)


def set_(
    ctx: OpContext,
    targets: Any,
    *,
    value: float | torch.Tensor = 0.0,
    units: list[int] | None = None,
) -> list[TensorDelta]:
    """Set the selected weights to ``value``."""
    out = []
    for target in ctx.targets(targets):
        index = _unit_index(ctx, target, units)
        current = select(ctx.weight(target.param), index)
        new = torch.as_tensor(value, dtype=torch.float32, device=current.device).expand_as(current)
        out.append(
            patch.dense(
                target.param,
                tuple(ctx.ir.params[target.param].shape),
                ctx.base_hash(target.param),
                new - current,
                index=index,
                kind="set",
            )
        )
    return out


def scale(
    ctx: OpContext, targets: Any, *, factor: float, units: list[int] | None = None
) -> list[TensorDelta]:
    """Multiply the selected weights by ``factor``."""
    out = []
    for target in ctx.targets(targets):
        index = _unit_index(ctx, target, units)
        current = select(ctx.weight(target.param), index)
        out.append(
            patch.dense(
                target.param,
                tuple(ctx.ir.params[target.param].shape),
                ctx.base_hash(target.param),
                (factor - 1.0) * current,
                index=index,
                kind="scale",
                factor=factor,
            )
        )
    return out


def _unit_index(ctx: OpContext, target: Target, units: list[int] | None) -> Index:
    index = _index(ctx, target)
    if units is None:
        return index
    shape = ctx.ir.params[target.param].shape
    if len(shape) == 1:
        return _narrow(index, 0, units, shape[0])
    in_dim, out_dim = _layout(ctx, target)
    dim = in_dim if _residual_side(ctx, target) == "out" else out_dim
    return _narrow(index, dim, units, shape[dim])


# --------------------------------------------------------------------------- directional


def project_out(
    ctx: OpContext,
    direction: Any,
    targets: Any,
    *,
    cols: list[int] | None = None,
    strength: float = 1.0,
) -> list[TensorDelta]:
    """Remove ``direction`` from what each target writes to (or reads from) the residual stream.

    Writers: ``W ← W − s·d dᵀ W`` on the selected units; readers: ``W ← W − s·(W d) dᵀ``.
    Each is a rank-1 delta.
    """
    d = ctx.direction(direction)
    d = d / d.norm()
    out = []
    for target in _per_expert(ctx, ctx.targets(targets)):
        shape = ctx.ir.params[target.param].shape
        in_dim, out_dim = _layout(ctx, target)
        side = _residual_side(ctx, target)
        index = _index(ctx, target)
        if cols is not None:
            unit_dim = in_dim if side == "out" else out_dim
            index = _narrow(index, unit_dim, cols, shape[unit_dim])
        block = select(ctx.weight(target.param), index)
        free = _free_dims(index)
        res_dim = out_dim if side == "out" else in_dim
        other = in_dim if side == "out" else out_dim
        if res_dim not in free or other not in free:
            raise PatchError(f"{target.address}: the selection must keep both matrix dims")
        dd = d.to(block.device)
        # Express the block as (residual, other) to compute the projection.
        mat = block if free.index(res_dim) == 0 else block.T
        if mat.shape[0] != dd.numel():
            raise PatchError(
                f"{target.address}: direction has {dd.numel()} dims, residual side has {mat.shape[0]}"
            )
        coeff = mat.T @ dd  # what each unit writes/reads along d
        along = {res_dim: -strength * dd, other: coeff}
        out.append(_lowrank_on(ctx, target, index, along, op="project_out", strength=strength))
    return out


def bake_steer(ctx: OpContext, direction: Any, *, scale: float, at: int | str) -> list[TensorDelta]:
    """Add ``scale · d`` to the residual stream after block ``at`` (``14`` or ``"L14"``), permanently.

    Uses a writer bias in that block when one exists; at block 0 the token
    embedding works too (every row shifts by the same vector).
    """
    at = _block(at)
    d = ctx.direction(direction)
    d = d / d.norm()
    biases = [r for r in _writer_biases(ctx) if r.block == at]
    if biases:
        role = biases[-1]
        shape = ctx.ir.params[role.param].shape
        return [
            patch.dense(
                role.param,
                tuple(shape),
                ctx.base_hash(role.param),
                (scale * d).to(torch.float32),
                op="bake_steer",
                at=at,
            )
        ]
    embed = ctx.ir.semantics.embed
    if at in (0, -1) and embed is not None:
        shape = ctx.ir.params[embed].shape
        ones = torch.ones(shape[0], dtype=torch.float32, device=d.device)
        return [
            patch.lowrank(
                embed, tuple(shape), ctx.base_hash(embed), ones, scale * d, op="bake_steer", at=at
            )
        ]
    with_bias = sorted({r.block for r in _writer_biases(ctx) if r.block is not None})
    where = (
        f"blocks with one: {', '.join(f'L{b}' for b in with_bias)}"
        if with_bias
        else "this model has no writer biases"
    )
    name = direction if isinstance(direction, str) else "the direction"
    hint = (
        ". Without a bias, no weight adds a constant vector at every token; these edits move "
        f"the residual along {name} instead. Amplify it where it is already written: grep "
        f"'cos({name}) > 0.1' in {_writer_keys(ctx, at)} (or a range of blocks), then project_out "
        f"{name} on those units with strength below 0 (-1 doubles their component). Or "
        "rank_one_write one writer so that an input it sees writes more of it"
    )
    if embed is not None:
        rows = ctx.weight(embed).float().norm(dim=-1).median()
        hint += (
            f". at=0 shifts every token embedding: that is before block 0, not after "
            f"block {at}, so a direction found deeper in the model may mean something else "
            f"there, and scale is an absolute norm (embedding rows have median norm "
            f"{float(rows):.3g}); on a vision-language model image tokens do not come from "
            "the embedding, so they are not shifted"
        )
    raise PatchError(f"block {at} has no writer bias to carry a steering vector ({where}){hint}")


def rank_one_write(
    ctx: OpContext,
    target: Any,
    *,
    key: Any,
    value: Any,
    cov: torch.Tensor | None = None,
) -> list[TensorDelta]:
    """ROME-style: make ``W k = v*`` with the smallest change, ``Δ = (v* − W k)(C⁻¹k)ᵀ / (kᵀC⁻¹k)``."""
    (t,) = ctx.targets(target)
    in_dim, out_dim = _layout(ctx, t)
    index = _index(ctx, t)
    block = select(ctx.weight(t.param), index)
    free = _free_dims(index)
    mat = block if free.index(out_dim) == 0 else block.T  # (out, in)
    k = ctx.direction(key).to(mat.device)
    v_star = ctx.direction(value).to(mat.device)
    n_out, n_in = mat.shape
    residual_side = "output" if _residual_side(ctx, t) == "out" else "input"
    for what, vec, size, space in (("key", k, n_in, "input"), ("value", v_star, n_out, "output")):
        if vec.shape != (size,):
            raise PatchError(
                f"{t.address}: {what} has {vec.numel()} dims, but it must be a vector in the "
                f"weight's {space} space ({size}); key goes in the input space ({n_in}), value "
                f"in the output space ({n_out}). The residual stream is this weight's "
                f"{residual_side}, so a residual direction such as dir:name fits "
                f"{'value' if residual_side == 'output' else 'key'}."
            )
    if cov is not None and tuple(cov.shape) != (n_in, n_in):
        raise PatchError(f"{t.address}: cov must be ({n_in}, {n_in}), got {tuple(cov.shape)}")
    ck = torch.linalg.solve(cov.to(mat.device).float(), k) if cov is not None else k
    residual = v_star - mat @ k
    along = {out_dim: residual / float(k @ ck), in_dim: ck}
    return [_lowrank_on(ctx, t, index, along, op="rank_one_write")]


def transplant(ctx: OpContext, targets: Any, *, source: str = "base") -> list[TensorDelta]:
    """Copy the selected weights from ``source``: ``"base"`` (the unedited model) or a loaded model.

    From ``"base"`` this restores a region exactly as stored (bf16, fp16), whatever edits
    are applied; a float32 tensor whose edits were far larger than its values can keep an
    error of one float32 rounding step.
    """
    if source == "base":
        return _restore_base(ctx, targets)
    if source not in ctx.sources:
        loaded = ", ".join(sorted(ctx.sources)) or "none"
        raise PatchError(f"no source model {source!r} is loaded (base, or loaded: {loaded})")
    src_ir, src_model = ctx.sources[source]
    src_params = dict(src_model.named_parameters())
    out = []
    for target in ctx.targets(targets):
        matches = src_ir.resolve(target.address)
        match = next(
            (m for m in matches if m.index == target.index), matches[0] if matches else None
        )
        if match is None:
            raise PatchError(f"{target.address}: no matching weight in {source}")
        index = _index(ctx, target)
        src = select(
            src_params[match.param].detach().float(), normalize_index(match.index, len(index))
        )
        cur = select(ctx.weight(target.param), index)
        if src.shape != cur.shape:
            raise PatchError(
                f"{target.address}: shape {tuple(src.shape)} in {source}, {tuple(cur.shape)} here"
            )
        out.append(_set_to(ctx, target.param, index, src, source=source, compact=False))
    return out


def _restore_base(ctx: OpContext, targets: Any) -> list[TensorDelta]:
    out = []
    for target in ctx.targets(targets):
        index = _index(ctx, target)
        cur = select(ctx.weight(target.param), index)
        src = select(ctx.tree.base(target.param).detach().float(), index).to(cur.device)
        if torch.equal(src, cur):
            continue
        out.append(_set_to(ctx, target.param, index, src, source="base", compact=True))
    return out


def _set_to(
    ctx: OpContext, name: str, index: Any, values: torch.Tensor, *, source: str, compact: bool
) -> TensorDelta:
    """The delta that makes ``name[index]`` hold ``values`` as stored (rounded to its dtype).

    The tree stores ``cast(fp32(base) + Σ Δ)``, so the delta is taken against that unrounded
    sum, not the rounded live weight: from the live bf16 weight, its rounding error stayed
    in the result (a base restored to within 0.2%, seen on Wan2.2). The sum's own float32
    rounding can still miss by an ulp; the miss is added back while that changes anything."""
    shape = tuple(ctx.ir.params[name].shape)
    unrounded = select(ctx.tree.preview(name, [], dtype=torch.float32), index)
    want = values.to(unrounded.device)
    stored = select(ctx.tree.preview(name, [], dtype=None), index)
    want_stored = want.to(stored.dtype).float()
    diff = want - unrounded
    for _ in range(4):
        delta = patch.dense(
            name,
            shape,
            ctx.base_hash(name),
            diff,
            index=index,
            kind="set",
            op="transplant",
            source=source,
        )
        if compact:
            delta = patch.compact(delta)
        got = select(ctx.tree.preview(name, [delta]), index).float().to(want.device)
        miss = want_stored - got
        if not bool(miss.any()):
            break
        diff = diff + miss
    return delta


def _block(at: int | str) -> int:
    """A block index from ``14``, ``"14"`` or ``"L14"`` (``-1``: before block 0, the embedding)."""
    if isinstance(at, int):
        return at
    text = at.strip()
    number = text[1:] if text[:1] in ("L", "l") else text
    try:
        return int(number)
    except ValueError:
        raise PatchError(f"at={at!r}: expected a block number such as 14 or 'L14'") from None


@merge_only
def orthogonalize(
    ctx: OpContext, deltas: list[TensorDelta], *, against: list[TensorDelta], side: str = "out"
) -> list[TensorDelta]:
    """Project each delta off the output (or input) subspace of ``against`` on the same tensor.

    ``Δ_B′ = (I − U_A U_Aᵀ) Δ_B``: B can no longer write what A writes.
    """
    out = []
    for delta in deltas:
        mine = [a for a in against if a.tensor == delta.tensor]
        if len(delta.shape) == 3:
            # A 3-D expert tensor is one matrix per expert: project each expert's delta off what
            # the other side wrote with that expert. Seen live: as one tensor it crashed.
            out.append(_orthogonalize_experts(delta, mine, side))
            continue
        basis = _subspace(mine, side)
        if basis is None:
            out.append(delta)
            continue
        if delta.kind == "lowrank" and delta.index is None and side == "out":
            assert delta.u is not None
            u = delta.u - basis @ (basis.T @ delta.u)
            out.append(
                patch.lowrank(
                    delta.tensor,
                    delta.shape,
                    delta.base,
                    u,
                    delta.v,  # type: ignore[arg-type]
                    scale=delta.scale,
                    op="orthogonalize",
                )
            )
            continue
        full = delta.dense()
        mat = full if side == "out" else full.T
        proj = mat - basis @ (basis.T @ mat)
        out.append(
            patch.compact(
                patch.dense(
                    delta.tensor,
                    delta.shape,
                    delta.base,
                    proj if side == "out" else proj.T,
                    op="orthogonalize",
                )
            )
        )
    del ctx
    return out


def _orthogonalize_experts(
    delta: TensorDelta, against: list[TensorDelta], side: str, tol: float = 1e-6
) -> TensorDelta:
    if not against:
        return delta
    full = delta.dense()
    other = torch.zeros(delta.shape)
    for a in against:
        a.add_into(other)
    touched = torch.nonzero(full.flatten(1).abs().sum(1) * other.flatten(1).abs().sum(1))
    for e in touched.reshape(-1).tolist():
        mat = other[e] if side == "out" else other[e].T
        u, sv, _ = torch.linalg.svd(mat, full_matrices=False)
        basis = u[:, sv > tol * max(float(sv.max()), 1e-30)]
        mine = full[e] if side == "out" else full[e].T
        proj = mine - basis @ (basis.T @ mine)
        full[e] = proj if side == "out" else proj.T
    return patch.compact(
        patch.dense(delta.tensor, delta.shape, delta.base, full, op="orthogonalize")
    )


def _subspace(deltas: list[TensorDelta], side: str, tol: float = 1e-6) -> torch.Tensor | None:
    if not deltas:
        return None
    cols = []
    for d in deltas:
        if d.kind == "lowrank" and d.index is None:
            assert d.u is not None
            assert d.v is not None
            cols.append(d.u if side == "out" else d.v)
        else:
            full = d.dense()
            mat = full if side == "out" else full.T
            u, s, _ = torch.linalg.svd(mat, full_matrices=False)
            cols.append(u[:, s > tol * max(float(s.max()), 1e-30)])
    stacked = torch.cat(cols, dim=1)
    q, r = torch.linalg.qr(stacked)
    keep = r.diagonal().abs() > tol * max(float(r.diagonal().abs().max()), 1e-30)
    basis: torch.Tensor = q[:, keep]
    return basis


def placebo_delta(
    ctx: OpContext, name: str, live: torch.Tensor, *, rel: float, seed: int
) -> TensorDelta:
    """A random-direction change to ``name`` of relative norm ``rel``: rank one on a matrix
    (one expert's, chosen at random, on a stack of experts), dense on a vector."""
    gen = torch.Generator().manual_seed(int(seed))
    shape = tuple(ctx.ir.params[name].shape)
    base = ctx.base_hash(name)
    if live.dim() <= 1:
        noise = torch.randn(live.shape, generator=gen)
        noise *= rel * float(live.norm()) / max(float(noise.norm()), 1e-30)
        return patch.dense(name, shape, base, noise.to(live.device), kind="dense", op="placebo")
    index: tuple[Any, ...] = ()
    mat = live
    while mat.dim() > 2:  # a stack of experts: one of them
        pick = int(torch.randint(mat.shape[0], (1,), generator=gen))
        index = (*index, pick)
        mat = mat[pick]
    u = torch.randn(mat.shape[0], generator=gen)
    v = torch.randn(mat.shape[1], generator=gen)
    scale = rel * float(mat.norm()) / max(float(u.norm() * v.norm()), 1e-30)
    full_index = (*index, slice(None), slice(None)) if index else None
    return patch.lowrank(
        name, shape, base, u * scale, v, index=full_index, op="placebo", seed=int(seed)
    )


def placebo(
    ctx: OpContext, targets: Any, *, strength: float = 0.01, seed: int = 0
) -> list[TensorDelta]:
    """A control edit that should not matter: a random direction on each target, of relative
    norm ``strength`` (rank one on matrices). Score it like any edit to see how far noise
    alone moves a benchmark; ``test null=N`` and ``compare null=N`` run N of them for you."""
    return [
        placebo_delta(ctx, t.param, ctx.weight(t.param), rel=strength, seed=seed * 7919 + i)
        for i, t in enumerate(ctx.targets(targets))
    ]


def fit_write(
    ctx: OpContext,
    target: Any,
    *,
    inputs: Any,
    outputs: Any,
    rank: int = 1,
    ridge: float = 1e-3,
) -> list[TensorDelta]:
    """Fit a rank-``rank`` change so the weight maps each input to its output:
    ``(W + Δ) xᵢ ≈ yᵢ``, least squares with a ridge of ``ridge`` (relative to the inputs'
    scale), the best rank-``rank`` fit kept (reduced-rank regression). ``inputs`` are vectors
    in the weight's input space and ``outputs`` in its output space (lists of vectors,
    ``dir:`` handles, or n×d tensors from a script)."""
    (t,) = ctx.targets(target)
    in_dim, out_dim = _layout(ctx, t)
    index = _index(ctx, t)
    block = select(ctx.weight(t.param), index)
    free = _free_dims(index)
    mat = block if free.index(out_dim) == 0 else block.T  # (out, in)
    x = _rows(ctx, inputs).to(mat.device)
    y = _rows(ctx, outputs).to(mat.device)
    n_out, n_in = mat.shape
    if x.shape[0] != y.shape[0]:
        raise PatchError(f"fit_write: {x.shape[0]} inputs but {y.shape[0]} outputs")
    if x.shape[1] != n_in or y.shape[1] != n_out:
        raise PatchError(
            f"{t.address}: inputs must be {n_in}-dim (its input space) and outputs {n_out}-dim "
            f"(its output space); got {x.shape[1]} and {y.shape[1]}"
        )
    if rank < 1:
        raise PatchError("fit_write: rank must be at least 1")
    residual = y - x @ mat.T  # what each input still misses
    gram = x.T @ x
    lam = ridge * float(gram.diagonal().mean().clamp_min(1e-12))
    full = torch.linalg.solve(gram + lam * torch.eye(n_in, device=x.device), x.T @ residual)
    # reduced-rank: keep the output directions that carry most of the fitted change
    _, _, vh = torch.linalg.svd(x @ full, full_matrices=False)
    keep = vh[: min(rank, vh.shape[0])].T  # (out, k)
    along = {out_dim: keep, in_dim: full @ keep}
    return [_lowrank_on(ctx, t, index, along, op="fit_write", rank=int(keep.shape[1]))]


def fit_lowrank(
    ctx: OpContext,
    targets: Any,
    *,
    prompts: list[Any],
    completions: list[Any],
    rank: int = 4,
    steps: int = 30,
    lr: float = 0.001,
    decay: float = 0.0001,
    batch: int = 8,
) -> list[TensorDelta]:
    """Low-rank changes on several linear layers and selected experts of a stack, learnt by
    gradient steps so the model writes each completion after its prompt (chats with images
    included; ``batch`` pairs share a pass). It runs forward and backward passes, so the lab
    runs it (``edit op="fit_lowrank"``); an op has no model to run."""
    raise PatchError("fit_lowrank runs in the lab: edit op='fit_lowrank'")


def _rows(ctx: OpContext, value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().float().reshape(-1, value.shape[-1])
    if isinstance(value, list | tuple) and value and isinstance(value[0], int | float):
        return ctx.direction(list(value))[None, :]
    rows = [ctx.direction(v) for v in value]
    if not rows:
        raise PatchError("fit_write needs at least one input and output")
    return torch.stack(rows)


def concept_remap(
    ctx: OpContext,
    targets: Any,
    *,
    concept: Any,
    to: Any,
    preserve: Any = None,
    strength: float = 1.0,
    ridge: float = 0.1,
) -> list[TensorDelta]:
    """A diffusion model's closed-form cross-attention edit (TIME, UCE): what the keys and
    values in ``targets`` read from ``concept`` becomes what they read from ``to``, with
    ``preserve`` phrases held, by ridge least squares (``fit_write`` on each matrix). It
    runs the text encoder and the denoisers to read the phrases, so the lab runs it
    (``edit op="concept_remap"``)."""
    raise PatchError("concept_remap runs in the lab: edit op='concept_remap'")


BUILTIN: dict[str, Callable[..., list[TensorDelta]]] = {
    "ablate": ablate,
    "set": set_,
    "scale": scale,
    "project_out": project_out,
    "bake_steer": bake_steer,
    "rank_one_write": rank_one_write,
    "transplant": transplant,
    "orthogonalize": orthogonalize,
    "placebo": placebo,
    "fit_write": fit_write,
    "fit_lowrank": fit_lowrank,
    "concept_remap": concept_remap,
}


def _writer_biases(ctx: OpContext) -> list[Any]:
    """Biases of the stream's writers: a bias whose module also holds a writer weight.
    Seen live: they were found by short name (``….o.bias``), which a key (``….o_proj.bias``)
    is not."""
    writers = {
        (r.block, ctx.ir.params[r.param].module)
        for r in ctx.ir.roles
        if r.kind == "writer" and r.split is None
    }
    return [
        r
        for r in ctx.ir.roles
        if r.kind == "bias"
        and r.split is None
        and (
            (r.block, ctx.ir.params[r.param].module) in writers
            or r.address.endswith((".o.bias", ".down.bias", ".out.bias"))
        )
    ]


def _writer_keys(ctx: OpContext, at: int) -> str:
    """Block ``at``'s writers by key, for a hint (seen live: it named ``L11.mlp.down``, a short
    name Inkling does not have)."""
    from wspx.lab.probe import expert_writers

    params = {r.param for r in ctx.ir.roles if r.kind == "writer" and r.block == at}
    params |= {
        p for p in expert_writers(ctx.ir) if ctx.ir.structure.get("layer_of", {}).get(p) == at
    }
    keys = sorted(ctx.ir.key_of(p) for p in params)
    return ", ".join(keys[:4]) if keys else f"L{at}"
