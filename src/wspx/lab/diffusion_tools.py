"""The lab's probes and lab-run edit on a diffusion model.

``activations``, ``contrast``, ``trace``, ``attention`` and ``patch`` run the pipeline at a
render preset (``render={"image": …, "preset": …, "seed": …, "steps": …}``) and keep the
steps the window selects, on the prompt's branch of classifier-free guidance. Sites are a
denoiser's blocks: ``L12`` (the main denoiser), ``transformer_2:L12`` (another), or a module
in one (``L12.attn2``). ``concept_remap`` is the closed-form cross-attention edit (TIME,
UCE): built on ``fit_write``, it makes the keys and values a concept's text produces those
of another's, holding preserved phrases where they are.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from wspx.errors import GrepError, PatchError, WspxError
from wspx.lab import diffusion_probes as dp
from wspx.lab import renders
from wspx.lab.diffusion import SEPARATOR
from wspx.lab.grep import GrepResult, Hit

if TYPE_CHECKING:
    from wspx.lab.analysis import Direction
    from wspx.lab.patch import TensorDelta
    from wspx.lab.session import Lab

RENDER_KEYS = ("image", "last_image", "preset", "seed", "steps", "negative")
LENS_STEPS = 4
"""Steps the x0 lens decodes by default, spread over the kept ones."""

_SITE = re.compile(r"(?:(?P<comp>[A-Za-z_]\w*):)?L(?P<index>\d+)(?P<rest>(?:\.[\w.]+)?)")


# --------------------------------------------------------------------------- inputs


def _pipe(lab: Lab) -> Any:
    """The lab's model, a :class:`wspx.lab.diffusion.Pipeline`."""
    return lab.model


def as_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    raise WspxError("a diffusion model's prompts are text: describe the scene, action and look")


def probe_args(
    lab: Lab, prompt: Any, render: dict[str, Any] | None, *, frames: bool = False
) -> tuple[dict[str, Any], dp.Window, str]:
    """The pipeline call for a probe on ``prompt`` (a preset's size, steps and guidance, a
    seed and the render's images), the step window, and a label for both."""
    r = dict(render or {})
    extra = sorted(set(r) - set(RENDER_KEYS))
    if extra:
        raise WspxError(f"render: unknown {', '.join(extra)}; it takes {', '.join(RENDER_KEYS)}")
    name = str(r.get("preset") or "loop")
    if name not in lab.config.render:
        raise WspxError(f"no render preset {name!r}; presets: {', '.join(lab.config.render)}")
    preset = lab.config.render[name]
    seed = preset.seed if r.get("seed") is None else int(r["seed"])
    image = lab._render_image(str(r["image"]))[1] if r.get("image") else None
    last = lab._render_image(str(r["last_image"]))[1] if r.get("last_image") else None
    args = renders.call_args(
        lab.pipe,
        prompt=as_text(prompt),
        preset=preset,
        seed=seed,
        image=image,
        last_image=last,
        negative=str(r.get("negative") or ""),
    )
    if not frames:
        args["output_type"] = "latent"
    win = dp.window(r.get("steps"))
    return args, win, f"{name} preset, seed {seed}, {win.spec}"


@dataclass
class Site:
    component: str
    label: str
    module: torch.nn.Module
    index: int


def stack_of(lab: Lab, component: str) -> str:
    """The module path of ``component``'s layer stack (``transformer_2.blocks``)."""
    path = str((lab.ir.structure.get("stack") or {}).get("path") or "")
    if "." not in path:
        raise WspxError("this pipeline's model map has no layer stack to address blocks in")
    return f"{component}.{path.split('.', 1)[1]}"


def site(lab: Lab, address: str | int) -> Site:
    """``L12``, ``12``, ``transformer_2:L12`` or a module in a block, ``L12.attn2``."""
    text = str(address).strip()
    if text.isdigit():
        text = f"L{text}"
    m = _SITE.fullmatch(text)
    if m is None:
        raise WspxError(
            f"{address!r}: a block (L12; transformer_2:L12 for another denoiser) or a module in "
            "one (L12.attn2)"
        )
    main = _pipe(lab).main
    component = m.group("comp") or main
    if component not in _pipe(lab).denoisers:
        raise WspxError(f"{component}: not a denoiser ({', '.join(_pipe(lab).denoisers)})")
    index, rest = int(m.group("index")), m.group("rest") or ""
    stack = dp.module_of(_pipe(lab), stack_of(lab, component))
    size = len(stack)  # type: ignore[arg-type]
    prefix = "" if component == main else f"{component}{SEPARATOR}"
    if not 0 <= index < size:
        raise WspxError(f"{prefix}L{index}: {component} has blocks L0-L{size - 1}")
    module = dp.module_of(_pipe(lab), f"{stack_of(lab, component)}.{index}{rest}")
    return Site(component, f"{prefix}L{index}{rest}", module, index)


def writer_scope(lab: Lab, components: list[str] | None = None) -> str:
    """The stream's writers in each denoiser's stack (or only those of ``components``)."""
    from wspx.lab.session import _writer_scope

    parts = [p for p in _writer_scope(lab.ir).split(",") if p]
    stacked = [p for p in parts if p.startswith("L*")]
    out: list[str] = []
    for component in components or _pipe(lab).denoisers:
        if component == _pipe(lab).main:
            out.extend(parts)
        else:
            out.extend(f"{component}{SEPARATOR}{p}" for p in stacked)
    return ",".join(dict.fromkeys(out))


def _blocks(lab: Lab, component: str) -> list[torch.nn.Module]:
    return list(dp.module_of(_pipe(lab), stack_of(lab, component)).children())


def _attention_children(block: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {
        name: m
        for name, m in block.named_modules()
        if name and hasattr(m, "to_k") and hasattr(m, "processor")
    }


def _tokens(lab: Lab, text: str, n: int) -> list[str]:
    tok = getattr(lab.pipe, "tokenizer", None)
    if tok is None:
        return [f"#{i}" for i in range(n)]
    try:
        ids = tok(text, add_special_tokens=True)["input_ids"][:n]
        shown = [str(t).replace("▁", " ").strip() or str(t) for t in tok.convert_ids_to_tokens(ids)]
    except Exception:  # a tokenizer without these: positions
        return [f"#{i}" for i in range(n)]
    return shown + [f"#{i}" for i in range(len(shown), n)]


# --------------------------------------------------------------------------- activations


def activations(
    lab: Lab, prompts: list[Any], scope: str | None, render: dict[str, Any] | None
) -> GrepResult:
    """Linear layers' input features ranked by mean |activation| over the video's tokens and
    the window's steps (the prompt's branch)."""
    from wspx.lab.session import _selected_units

    if not prompts:
        raise WspxError("activations needs prompts")
    targets = lab.resolve(scope or writer_scope(lab))
    units: list[str] = []
    skipped: list[str] = []
    for param in dict.fromkeys(t.param for t in targets):
        module = dp.module_of(_pipe(lab), param)
        if isinstance(module, torch.nn.Linear) and param.endswith(".weight"):
            units.append(param)
        else:
            skipped.append(f"{lab.ir.key_of(param)} (not a linear layer's weight)")
    if not units:
        raise GrepError(
            "activations ranks the input features of linear layers; the scope has none"
            + (f" (skipped: {', '.join(skipped[:5])})" if skipped else "")
        )
    started = time.perf_counter()
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, float] = {}
    spec = ""
    for prompt in prompts:
        args, win, _ = probe_args(lab, prompt, render)
        spec = win.spec
        with dp.StepRun(_pipe(lab), win) as run:
            for param in units:

                def fn(
                    _now: dp.Now, inputs: tuple[Any, ...], _out: Any, param: str = param
                ) -> None:
                    x = inputs[0].detach().float()
                    flat = x.reshape(-1, x.shape[-1]).abs()
                    part = flat.sum(0)
                    sums[param] = sums[param] + part if param in sums else part
                    counts[param] = counts.get(param, 0.0) + float(flat.shape[0])

                run.on(dp.module_of(_pipe(lab), param), fn)
            run.go(args)
            run.require_kept("activations")
    picked = _selected_units(lab.ir, targets)
    scores: list[Hit] = []
    for param in units:
        key = lab.ir.key_of(param)
        if param not in sums:
            skipped.append(f"{key} (did not run in {spec})")
            continue
        allowed = picked.get(param, (None, None))[1]
        mean = (sums[param] / counts[param]).tolist()
        scores.extend(
            Hit(f"{key}[:, {j}]", param, None, j, s)
            for j, s in enumerate(mean)
            if allowed is None or j in allowed
        )
    if not scores:
        raise GrepError(
            f"no layer in the scope ran in {spec}: "
            + "; ".join(skipped[:4])
            + (" …" if len(skipped) > 4 else "")
        )
    scores.sort(key=lambda h: -h.score)
    return GrepResult(
        f"mean |activation| on {len(prompts)} prompt(s) over {spec}",
        scope or "writers",
        "col",
        len(scores),
        scores,
        list(scores),
        time.perf_counter() - started,
        skipped,
    )


# --------------------------------------------------------------------------- contrast


def contrast(
    lab: Lab,
    positive: list[Any],
    negative: list[Any],
    *,
    name: str,
    layer: int | str | None,
    render: dict[str, Any] | None,
) -> tuple[Direction, str]:
    """Difference of means of a block's output (over the video's tokens and the window's
    steps) between two prompt sets on the same inputs and seed; and the writers' scope of
    the block's denoiser."""
    from wspx.lab import analysis

    if not positive or not negative:
        raise WspxError("contrast needs prompts on both sides")
    main_blocks = len(_blocks(lab, _pipe(lab).main))
    where = site(lab, main_blocks // 2 if layer is None else layer)
    spec = ""

    def means(prompts: list[Any]) -> torch.Tensor:
        nonlocal spec
        rows = []
        for prompt in prompts:
            args, win, _ = probe_args(lab, prompt, render)
            spec = win.spec
            acc: list[torch.Tensor] = []

            def fn(
                _now: dp.Now, _inputs: tuple[Any, ...], out: Any, acc: list[torch.Tensor] = acc
            ) -> None:
                h = dp.first_tensor(out).detach().float()
                acc.append(h.reshape(-1, h.shape[-1]).mean(0))

            with dp.StepRun(_pipe(lab), win) as run:
                run.on(where.module, fn)
                run.go(args)
                run.require_kept(f"contrast at {where.label}")
            if not acc:
                ran = sorted({c.step for c in run.calls if c.component == where.component})
                raise WspxError(
                    f"{where.label} did not run in {win.spec}: {where.component} runs on steps "
                    f"{_steps(ran)}"
                )
            rows.append(torch.stack(acc).mean(0))
        return torch.stack(rows)

    pos, neg = means(positive), means(negative)
    vector = pos.mean(0) - neg.mean(0)
    separation, held = analysis._held_out_separation(pos, neg)
    provenance = f"contrast.{where.label}-out.n{len(positive) + len(negative)}"
    d = analysis.Direction(
        name,
        vector,
        where.index,
        provenance,
        len(positive),
        len(negative),
        separation,
        held,
        f"{where.label} output over {spec}",
    )
    return d, writer_scope(lab, [where.component])


def _steps(steps: list[int]) -> str:
    if not steps:
        return "none"
    runs: list[str] = []
    start = prev = steps[0]
    for s in [*steps[1:], None]:
        if s is not None and s == prev + 1:
            prev = s
            continue
        runs.append(str(start) if start == prev else f"{start}-{prev}")
        if s is not None:
            start = prev = s
    return ", ".join(runs)


# --------------------------------------------------------------------------- trace


@dataclass
class StepTrace:
    step: int
    t: float
    component: str
    resid: list[float]
    """Mean token norm after each block."""
    text: list[float] = field(default_factory=list)
    """Cross-attention share of each text position (real tokens, then padding together),
    averaged over blocks, heads and the video's tokens."""
    gap: float | None = None


@dataclass
class Traced:
    steps: list[StepTrace]
    tokens: list[str]
    lens: dict[int, np.ndarray]
    """Step → decoded x0 frames."""
    label: str
    lens_note: str = ""


def _trace_once(
    lab: Lab, prompt: str, render: dict[str, Any] | None, lens: list[int] | None
) -> Traced:
    args, win, label = probe_args(lab, prompt, render)
    pipe = lab.pipe
    embeds, n = dp.encode(pipe, prompt)
    text_len = int(embeds.shape[1])
    blocks = {c: _blocks(lab, c) for c in _pipe(lab).denoisers}
    resid: dict[int, dict[int, float]] = {}
    text: dict[int, list[torch.Tensor]] = {}
    attn_modules: dict[str, torch.nn.Module] = {}
    for component, mods in blocks.items():
        for i, block in enumerate(mods):
            for name, m in _attention_children(block).items():
                attn_modules[f"{component}|{i}|{name}"] = m

    with dp.StepRun(_pipe(lab), win, keep_io=True) as run:
        for mods in blocks.values():
            for i, block in enumerate(mods):

                def fn(now: dp.Now, _inputs: tuple[Any, ...], out: Any, i: int = i) -> None:
                    h = dp.first_tensor(out).detach().float()
                    resid.setdefault(now.step, {})[i] = float(h.norm(dim=-1).mean())

                run.on(block, fn)

        def on_attn(
            _label: str, q: torch.Tensor, k: torch.Tensor, scale: float | None, cross: bool
        ) -> None:
            if cross and int(k.shape[1]) == text_len and run.now is not None:
                text.setdefault(run.now.step, []).append(dp.key_mass(q, k, scale))

        tap = dp.AttentionTap(attn_modules, on_attn, active=run.active) if attn_modules else None
        if tap is not None:
            with tap:
                run.go(args)
        else:
            run.go(args)
        run.require_kept("trace")
    gaps = run.gaps()
    steps: list[StepTrace] = []
    for now in run.kept:
        per = resid.get(now.step, {})
        row = StepTrace(
            now.step,
            now.t,
            now.component,
            [per[i] for i in sorted(per)],
            gap=gaps.get(now.step),
        )
        if now.step in text:
            mass = torch.stack(text[now.step]).mean(0)
            row.text = [*mass[:n].tolist(), float(mass[n:].sum())]
        steps.append(row)
    decoded: dict[int, np.ndarray] = {}
    note = ""
    if dp.flow_matching(pipe):
        kept = [s.step for s in steps]
        chosen = (
            [s for s in lens if s in kept]
            if lens is not None
            else [kept[i] for i in renders.picks(len(kept), LENS_STEPS)]
        )
        for step in chosen:
            now = next(c for c in run.kept if c.step == step)
            clean = dp.x0(run.latents[step], run.guided(step, args), now.t)
            try:
                decoded[step] = dp.decode(pipe, clean)
            except WspxError as exc:
                note = f"x0 lens: {exc}"
                break
    else:
        note = f"x0 lens: {type(pipe.scheduler).__name__} is not a flow-matching scheduler"
    return Traced(steps, _tokens(lab, prompt, n), decoded, label, note)


def trace(
    lab: Lab,
    prompt: Any,
    render: dict[str, Any] | None,
    *,
    vs_state: Any = None,
    vs: str | None = None,
    top: int = 5,
) -> tuple[str, dict[str, Any], list[tuple[bytes, str, str]]]:
    """Per kept step: the stream's norm after each block, the guidance gap, the text tokens
    cross-attention reads most, and the x0 lens. With ``vs_state``, the same against another
    tree, as changes."""
    text = as_text(prompt)
    here = _trace_once(lab, text, render, None)
    other = None
    if vs_state is not None:
        with lab.at_state(vs_state):
            other = _trace_once(lab, text, render, sorted(here.lens))
    head = (
        f"diffusion trace of {_pipe(lab).info()['pipeline']} on {lab._weights_label()} "
        f"({here.label}; the prompt's branch)" + (f", against {vs}" if other is not None else "")
    )
    lines = [head]
    width = max((len(s.resid) for s in here.steps), default=0)
    lines.append(
        "step  t      denoiser       |h| first → last block (largest)          guidance gap  "
        "text read most"
    )
    theirs = {s.step: s for s in other.steps} if other is not None else {}
    for s in here.steps:
        lines.append(_trace_line(s, here.tokens, top, theirs.get(s.step)))
    if here.steps and any(s.text for s in here.steps):
        pad = [s.text[-1] for s in here.steps if s.text]
        lines.append(
            f"padding positions take {sum(pad) / len(pad):.0%} of cross-attention on average "
            "(the text states after the prompt's tokens)"
        )
    attachments: list[tuple[bytes, str, str]] = []
    if here.lens:
        rows, labels = [], []
        for step, frames in sorted(here.lens.items()):
            picks = renders.keyframes(frames)
            rows.append([frames[i] for i in picks])
            labels.append(f"step {step}")
            if other is not None and step in other.lens:
                rows.append([other.lens[step][i] for i in picks])
                labels.append(f"step {step} ({vs})")
        attachments.append(
            (renders.grid(rows, labels), "x0-lens.png", "the clean video each step predicts")
        )
        lines.append(
            "attached: the x0 lens (first, middle and last frame of the clean video predicted "
            f"at steps {', '.join(str(k) for k in sorted(here.lens))}"
            + (f"; each followed by {vs}'s" if other is not None else "")
            + ")"
        )
    if here.lens_note:
        lines.append(here.lens_note)
    data = {
        "steps": [s.__dict__ for s in here.steps],
        "tokens": here.tokens,
        "blocks": width,
        **({"vs": [s.__dict__ for s in other.steps]} if other is not None else {}),
    }
    return "\n".join(lines), data, attachments


def _trace_line(s: StepTrace, tokens: list[str], top: int, other: StepTrace | None) -> str:
    if s.resid:
        big = int(np.argmax(s.resid))
        norms = f"{s.resid[0]:8.2f} → {s.resid[-1]:8.2f} (L{big} {s.resid[big]:.2f})"
        if other is not None and other.resid and len(other.resid) == len(s.resid):
            change = [(a - b) / b if b else 0.0 for a, b in zip(s.resid, other.resid, strict=True)]
            j = int(np.argmax(np.abs(change)))
            norms += f" Δ L{j} {change[j]:+.0%}"
    else:
        norms = "(no block ran)"
    gap = f"{s.gap:.3f}" if s.gap is not None else "—"
    if other is not None and s.gap is not None and other.gap is not None:
        gap = f"{other.gap:.3f}→{s.gap:.3f}"
    words = ""
    if s.text:
        real = s.text[:-1]
        order = sorted(range(len(real)), key=lambda i: -real[i])[:top]
        words = ", ".join(f"{tokens[i]!r} {real[i]:.3f}" for i in order)
    return f"{s.step:>4}  {s.t:.3f}  {s.component:<13}  {norms:<40}  {gap:<12}  {words}"


# --------------------------------------------------------------------------- attention


def attention(
    lab: Lab,
    prompt: Any,
    *,
    layer: str,
    heads: list[int] | None,
    token: str | None,
    render: dict[str, Any] | None,
    top: int = 5,
) -> tuple[str, dict[str, Any], list[tuple[bytes, str, str]]]:
    """One block's attention over the window's steps: which prompt tokens cross-attention
    reads, where on the frames a token is read (a heatmap per latent frame), and how
    self-attention spreads across frames."""
    text = as_text(prompt)
    where = site(lab, layer)
    mods = _attention_children(where.module) or (
        {"": where.module} if hasattr(where.module, "to_k") else {}
    )
    if not mods:
        raise WspxError(f"{where.label} holds no attention module")
    args, win, label = probe_args(lab, text, render)
    embeds, n = dp.encode(lab.pipe, text)
    text_len = int(embeds.shape[1])
    tokens = _tokens(lab, text, n)
    cross_q: list[torch.Tensor] = []
    cross_k: list[torch.Tensor] = []
    scales: list[float | None] = []
    frames: dict[str, list[torch.Tensor]] = {}
    grid: tuple[int, int, int] | None = None

    def pick(x: torch.Tensor) -> torch.Tensor:
        if heads is None:
            return x
        bad = [h for h in heads if not 0 <= h < x.shape[2]]
        if bad:
            raise WspxError(f"heads {bad}: {where.label} has heads 0-{x.shape[2] - 1}")
        return x[:, :, heads]

    with dp.StepRun(_pipe(lab), win) as run:

        def on(
            name: str, q: torch.Tensor, k: torch.Tensor, scale: float | None, cross: bool
        ) -> None:
            nonlocal grid
            grid = run.grid.get(where.component)
            if cross:
                if int(k.shape[1]) == text_len:
                    cross_q.append(pick(q))
                    cross_k.append(pick(k))
                    scales.append(scale)
            elif grid is not None and grid[0] * grid[1] * grid[2] == int(q.shape[1]):
                frames.setdefault(name, []).append(
                    dp.frame_mass(pick(q), pick(k), scale, grid[1] * grid[2])
                )

        with dp.AttentionTap(mods, on, active=run.active):
            run.go(args)
        run.require_kept(f"attention at {where.label}")
    if not cross_q and not frames:
        raise WspxError(f"{where.label} did not run in {win.spec}")
    lines = [f"attention at {where.label} ({label}; the prompt's branch)"]
    data: dict[str, Any] = {"site": where.label, "tokens": tokens}
    attachments: list[tuple[bytes, str, str]] = []
    if cross_q:
        mass = torch.stack(
            [dp.key_mass(q, k, s) for q, k, s in zip(cross_q, cross_k, scales, strict=True)]
        ).mean(0)
        real = mass[:n].tolist()
        order = sorted(range(n), key=lambda i: -real[i])
        lines.append(
            "cross-attention reads: "
            + ", ".join(f"{tokens[i]!r} {real[i]:.3f}" for i in order[:top])
            + f"; padding {float(mass[n:].sum()):.3f}"
        )
        data["text"] = real
        data["padding"] = float(mass[n:].sum())
        chosen = _token_positions(tokens, token) if token else order[:1]
        if not chosen:
            raise WspxError(f"{token!r} is not among the prompt's tokens ({', '.join(tokens)})")
        if grid is not None and grid[0] * grid[1] * grid[2] == int(cross_q[0].shape[1]):
            maps = torch.stack(
                [
                    dp.query_mass(q, k, s, chosen)
                    for q, k, s in zip(cross_q, cross_k, scales, strict=True)
                ]
            ).mean(0)
            per_frame = maps.reshape(grid).cpu().numpy()
            tiles = [dp.heat(per_frame[f]) for f in range(grid[0])]
            words = "+".join(tokens[i] for i in chosen)
            attachments.append(
                (
                    renders.grid([tiles], [words]),
                    "cross-attention.png",
                    f"where {words} is read, one tile per latent frame",
                )
            )
            lines.append(
                f"attached: where {words!r} is read on each of {grid[0]} latent frames "
                f"({grid[1]}×{grid[2]} patches; brighter is more)"
            )
            data["map"] = per_frame.tolist()
    for name, mats in frames.items():
        mat = torch.stack(mats).mean(0).cpu().numpy()
        self_share = float(np.diag(mat).mean())
        lines.append(
            f"self-attention ({name or 'attn'}): a frame's queries keep {self_share:.0%} of their "
            f"attention on their own frame; to the first frame {float(mat[:, 0].mean()):.0%}"
        )
        data[f"frames.{name}"] = mat.tolist()
        attachments.append(
            (
                renders.png(dp.heat(mat, edge=160)),
                f"frames-{name or 'attn'}.png",
                "row: a query frame; column: the frame it attends to",
            )
        )
    return "\n".join(lines), data, attachments


def _token_positions(tokens: list[str], word: str) -> list[int]:
    want = word.strip().lower()
    exact = [i for i, t in enumerate(tokens) if t.lower() == want]
    return exact or [i for i, t in enumerate(tokens) if want and want in t.lower()]


# --------------------------------------------------------------------------- patch


def patch(
    lab: Lab,
    prompt: Any,
    *,
    source: str,
    target: str,
    source_prompt: Any = None,
    render: dict[str, Any] | None,
) -> tuple[str, dict[str, Any], list[tuple[bytes, str, str]]]:
    """``prompt`` rendered with ``target``'s output, on the window's steps, replaced by
    ``source``'s on the same step (from ``source_prompt``, same inputs and seed): the change
    in each step's guided prediction and in the final video."""
    text = as_text(prompt)
    src_text = as_text(source_prompt) if source_prompt is not None else text
    src, dst = site(lab, source), site(lab, target)
    args_src, win, label = probe_args(lab, src_text, render)
    saved: dict[int, torch.Tensor] = {}

    def keep(now: dp.Now, _inputs: tuple[Any, ...], out: Any) -> None:
        saved[now.step] = dp.first_tensor(out).detach().clone()

    with dp.StepRun(_pipe(lab), win) as run:
        run.on(src.module, keep)
        run.go(args_src)
        run.require_kept("patch")
    if not saved:
        raise WspxError(f"{src.label} did not run in {win.spec}")
    args, _, _ = probe_args(lab, text, render, frames=True)
    with dp.StepRun(_pipe(lab), win, keep_io=True) as clean:
        clean_frames, _ = renders.frames_of(lab.pipe, clean.go(args))
    replaced: list[int] = []

    def swap(now: dp.Now, _inputs: tuple[Any, ...], out: Any) -> Any:
        value = saved.get(now.step)
        if value is None:
            return None
        current = dp.first_tensor(out)
        if value.shape != current.shape:
            raise WspxError(
                f"{src.label} gives {tuple(value.shape)}, {dst.label} {tuple(current.shape)}: "
                "patch between sites of one shape"
            )
        replaced.append(now.step)
        value = value.to(current.dtype)
        return value if isinstance(out, torch.Tensor) else (value, *tuple(out)[1:])

    args, _, _ = probe_args(lab, text, render, frames=True)
    with dp.StepRun(_pipe(lab), win, keep_io=True) as patched:
        patched.on(dst.module, swap, replace=True)
        patched_frames, finite = renders.frames_of(lab.pipe, patched.go(args))
    if not replaced:
        raise WspxError(
            f"{dst.label} did not run on the steps {src.label} was kept on ({_steps(sorted(saved))})"
        )
    changes: dict[int, float] = {}
    for step in sorted({c.step for c in clean.calls if c.branch == 0}):
        if (step, 0) in clean.preds and (step, 0) in patched.preds:
            a, b = clean.guided(step, args), patched.guided(step, args)
            changes[step] = float((b - a).norm() / a.norm().clamp_min(1e-12))
    pixel = float(
        np.abs(patched_frames.astype(np.float32) - clean_frames.astype(np.float32)).mean()
    )
    before, after = renders.motion_stats(clean_frames), renders.motion_stats(patched_frames)
    origin = f"{src_text!r}" if source_prompt is not None else "the same prompt"
    lines = [
        f"patched {dst.label} with {src.label} from {origin} on steps {_steps(sorted(set(replaced)))} "
        f"({label})",
        "change in the guided prediction per step: "
        + ", ".join(f"{s}: {v:.3g}" for s, v in changes.items()),
        f"final video: mean pixel change {pixel:.2f} (0-255)"
        + (f"; motion {before['motion']:.2f} → {after['motion']:.2f}" if before and after else "")
        + ("" if finite else "; ! the patched render had NaN or inf values"),
        "attached: contact sheets of the render without and with the patch",
    ]
    attachments = [
        (renders.contact_sheet(clean_frames)[0], "unpatched-sheet.png", "without the patch"),
        (renders.contact_sheet(patched_frames)[0], "patched-sheet.png", "with the patch"),
    ]
    data = {
        "source": src.label,
        "target": dst.label,
        "steps": sorted(set(replaced)),
        "prediction_change": changes,
        "pixel_change": pixel,
    }
    return "\n".join(lines), data, attachments


# --------------------------------------------------------------------------- concept_remap


def concept_remap(
    lab: Lab,
    targets: Any,
    *,
    concept: str | list[str],
    to: str | list[str],
    preserve: str | list[str] | None = None,
    strength: float = 1.0,
    ridge: float = 0.1,
) -> tuple[list[TensorDelta], dict[str, Any]]:
    """Make what cross-attention keys and values read from ``concept`` what they read from
    ``to``: each concept token's state, mapped through the weight, goes to the weight times
    the paired destination state (paired by relative position: first with first, last with
    last); ``preserve`` phrases' states keep their outputs. A ridge (relative to the inputs'
    scale) holds the weight near where it was. ``strength`` scales the move (1 is all the
    way). Closed form, per matrix, through ``fit_write``."""
    from wspx.lab.ops import builtin

    if lab.pipe is None:
        raise PatchError("concept_remap edits a diffusion model's cross-attention")
    sources = [concept] if isinstance(concept, str) else [str(c) for c in concept]
    dests = [to] if isinstance(to, str) else [str(d) for d in to]
    if len(dests) == 1 and len(sources) > 1:
        dests = dests * len(sources)
    if not sources or len(sources) != len(dests):
        raise PatchError("concept_remap: one destination (to) per concept, or one for all")
    keep = [preserve] if isinstance(preserve, str) else [str(p) for p in preserve or []]
    if not math.isfinite(float(strength)) or not math.isfinite(float(ridge)) or ridge <= 0:
        raise PatchError("concept_remap: strength must be finite and ridge above 0")
    ctx = lab._ctx()
    found = ctx.targets(targets)
    reader = dp.PromptReader(_pipe(lab))
    params = list(dict.fromkeys(t.param for t in found))
    deltas: list[TensorDelta] = []
    moved: list[float] = []
    rows = 0
    for t in found:
        if not t.is_whole or len(lab.ir.params[t.param].shape) != 2:
            raise PatchError(f"{t.address}: concept_remap edits whole 2-D matrices")
        xs, xd, xp = [], [], []
        for s, d in zip(sources, dests, strict=True):
            a = reader.states(s, params)[t.param]
            b = reader.states(d, params)[t.param]
            if a is None or b is None:
                raise PatchError(
                    f"{t.address} does not read the prompt: concept_remap edits what "
                    "cross-attention keys and values read (e.g. L*.attn2.to_k, L*.attn2.to_v)"
                )
            xs.append(a)
            xd.append(dp.aligned(a, b))
        for p in keep:
            c = reader.states(p, params)[t.param]
            if c is not None:
                xp.append(c)
        weight = ctx.weight(t.param)
        x_src, x_dst = torch.cat(xs).to(weight.device), torch.cat(xd).to(weight.device)
        y_src = x_src @ weight.T
        goal = y_src + float(strength) * (x_dst @ weight.T - y_src)
        inputs, outputs = [x_src], [goal]
        if xp:
            x_keep = torch.cat(xp).to(weight.device)
            inputs.append(x_keep)
            outputs.append(x_keep @ weight.T)
        x, y = torch.cat(inputs), torch.cat(outputs)
        rows = int(x_src.shape[0])
        found_deltas = builtin.fit_write(
            ctx, t, inputs=x, outputs=y, rank=min(int(x.shape[0]), *weight.shape), ridge=ridge
        )
        deltas.extend(found_deltas)
        gap = float((goal - y_src).norm())
        if gap > 0:
            change = torch.zeros_like(weight)
            for delta in found_deltas:
                delta.add_into(change)
            moved.append(float(((x_src @ (weight + change).T) - y_src).norm()) / gap)
    info = {
        "matrices": len(found),
        "concept_tokens": rows,
        "preserve_phrases": len(keep),
        "moved": float(np.mean(moved)) if moved else 0.0,
    }
    return deltas, info
