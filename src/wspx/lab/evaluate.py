"""The model object suites receive: generation and scoring on the current weights."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

import torch

from wspx.lab import analysis
from wspx.lab.check import perplexity, token_kl
from wspx.lab.engines import Completion, Engine
from wspx.lab.ir.model_ir import ModelIR
from wspx.lab.media import is_media
from wspx.lab.offload import device_of
from wspx.lab.text import Prompt, Text


@dataclass
class Generation:
    """One generated answer, with how sure the model was of chosen tokens along the way."""

    text: str
    ids: list[int]
    watch: list[str] = field(default_factory=list)
    """The watched tokens, in the order of each step's values."""
    watched: list[list[float]] = field(default_factory=list)
    """Per generated token: log p of each watched token at that step."""
    ends: list[int] = field(default_factory=list)
    """Character offset in ``text`` where each generated token ends."""

    def step_at(self, char: int) -> int | None:
        """The step whose token covers character ``char`` of the text."""
        return next((i for i, end in enumerate(self.ends) if end > char), None)

    def logp(self, step: int, token: str) -> float:
        return self.watched[step][self.watch.index(token)]


class Rendering:
    """A render a suite asked for: its numbers, and the stored sheet, keyframes and video a
    judge looks at (``expect.judge_media``)."""

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record
        self.prompt: str = record["prompt"]
        self.seed: int = int(record["seed"])
        self.preset: str = record["preset"]
        self.frames: int = int(record["frames"])
        self.size: tuple[int, int] = (int(record["size"][0]), int(record["size"][1]))
        self.finite: bool = bool(record["finite"])
        self.stats: dict[str, float] = dict(record.get("stats") or {})
        """``motion`` (mean change between frames, 0-255), ``frozen`` (share of frame pairs
        that barely change) and ``flicker`` (spread of the brightness change)."""

    @property
    def motion(self) -> float:
        return float(self.stats.get("motion", 0.0))

    @property
    def frozen(self) -> float:
        return float(self.stats.get("frozen", 0.0))

    @property
    def flicker(self) -> float:
        return float(self.stats.get("flicker", 0.0))

    def media(self) -> list[str]:
        """Object ids a judge sees: the contact sheet and keyframes (or the image)."""
        if "image" in self.record:
            return [self.record["image"]["oid"]]
        return [self.record["sheet"]["oid"], *(k["oid"] for k in self.record["keyframes"])]

    def describe(self) -> str:
        w, h = self.size
        what = f"a {self.frames}-frame video" if self.frames > 1 else "an image"
        text = f"{what} ({w}×{h}) rendered for the prompt {self.prompt!r}"
        if self.frames > 1:
            text += (
                "; the first picture is a contact sheet of frames "
                f"{', '.join(map(str, self.record['sheet']['frames']))}, then the first, middle "
                f"and last frames; motion {self.motion:.2f} (0-255), frozen frame pairs "
                f"{self.frozen:.0%}, flicker {self.flicker:.2f}"
            )
        return text + ("" if self.finite else "; it had NaN or inf values")


class SuiteModel:
    """Passed to ``@suite`` functions. Everything runs on the live working tree."""

    def __init__(
        self,
        model: torch.nn.Module,
        ir: ModelIR,
        text: Text,
        at_base: Callable[[], AbstractContextManager[Any]],
        *,
        engine: Engine | None = None,
        completer: Callable[..., list[dict[str, Any]]] | None = None,
        renderer: Callable[..., dict[str, Any]] | None = None,
        drift: Callable[[], dict[str, float]] | None = None,
        drift_limit: float = 0.10,
    ) -> None:
        self._model = model
        self._drift = drift
        """A diffusion model's canary: each denoiser's predictions against the base's."""
        self.drift_limit = drift_limit
        """The largest relative change ``check`` allows (``[check] max_denoiser_rel``)."""
        self._completer = completer
        self._renderer = renderer
        """The lab's renders (a diffusion model), kept and cached as the ``render`` tool's."""
        """The lab's batch API (:meth:`wspx.lab.session.Lab.complete`), for benchmarks."""
        self._engine = engine or Engine(model)
        """Generation goes through the lab's engine; scoring (logits) runs on transformers."""
        self._ir = ir
        self._text = text
        self._at_base = at_base
        self._base_cache: dict[str, Any] = {}

    @property
    def is_diffusion(self) -> bool:
        return self._renderer is not None

    def denoiser_drift(self) -> dict[str, float]:
        """Each denoiser's predictions on the recorded calls against the base's, as a
        relative change (``inf`` when they are not finite): a diffusion model's canary."""
        if self._drift is None:
            raise ValueError(
                "denoiser_drift is for diffusion models; a language model has kl_vs_base"
            )
        return self._drift()

    def canary_prompts(self) -> list[Prompt]:
        """The fixed canary: text prompts with a tokenizer, seeded token ids without one."""
        from wspx.testing.builtin import CANARY_PROMPTS

        if self._text.tokenizer is not None:
            return list(CANARY_PROMPTS)
        gen = torch.Generator().manual_seed(1234)
        vocab = self._ir.vocab_size or 2
        return [
            torch.randint(0, vocab, (16,), generator=gen).tolist()
            for _ in range(len(CANARY_PROMPTS))
        ]

    def render(
        self,
        prompt: str,
        *,
        image: str | None = None,
        last_image: str | None = None,
        preset: str = "loop",
        seed: int | None = None,
        negative: str = "",
    ) -> Rendering:
        """A diffusion model's render of ``prompt`` on these weights, at a ``[render.<name>]``
        preset with a fixed seed (give each item its own, and runs pair by it). Images are
        paths in the project, the suite's own folder included."""
        if self._renderer is None:
            raise ValueError("render is for diffusion models; a language model generates")
        record = self._renderer(
            prompt,
            image=str(image) if image is not None else None,
            last_image=str(last_image) if last_image is not None else None,
            preset=preset,
            seed=seed,
            negative=negative,
        )
        return Rendering(record)

    def generate(
        self, prompt: Prompt, *, max_tokens: int = 64, temperature: float = 0.0, seed: int = 0
    ) -> str:
        ids = self._engine.generate(
            self._text, [prompt], max_tokens=max_tokens, temperature=temperature, seed=seed
        )[0]
        eos = self._text.eos_id
        if eos is not None and eos in ids:
            ids = ids[: ids.index(eos)]
        return self._text.decode(ids)

    def complete(
        self,
        prompts: Sequence[Any],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        template: dict[str, Any] | None = None,
    ) -> list[Completion]:
        """Answers for many prompts at once through the lab's engine (vLLM batches them),
        each sampled with a seed of its own: ``text``, ``reasoning`` and ``answer``."""
        if self._completer is None:
            raise ValueError("this suite model has no batch API")
        rows = self._completer(
            list(prompts),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            template=template,
        )
        return [
            Completion(
                r["text"],
                list(r["ids"]),
                r["finish"],
                int(r["prompt_tokens"]),
                r.get("reasoning"),
                r.get("answer") or "",
            )
            for r in rows
        ]

    def generate_many(
        self,
        prompts: Sequence[Prompt],
        *,
        max_tokens: int = 64,
        batch_size: int = 8,
        watch: Sequence[str | int] = (),
    ) -> list[Generation]:
        """Greedy answers for many prompts at once, recording log p of the ``watch`` tokens.

        Rows stop at the end-of-sequence token. Image and video prompts work as anywhere else.
        """
        ids = [self._text.token_id(t) for t in watch]
        names = [t if isinstance(t, str) else self._text.decode([t]) for t in watch]
        out: list[Generation] = []
        eos = self._text.eos_id
        stops = {eos} if eos is not None else set()
        stops |= set(_generation_eos(self._model))
        for start in range(0, len(prompts), max(1, batch_size)):
            rows = self._engine.generate_scored(
                self._text,
                list(prompts[start : start + batch_size]),
                max_tokens=max_tokens,
                watch=ids,
            )
            for generated, scores in rows:
                cut = next((i for i, t in enumerate(generated) if t in stops), len(generated))
                kept = generated[:cut]
                ends = [len(self._text.decode(kept[: i + 1])) for i in range(len(kept))]
                out.append(Generation(self._text.decode(kept), kept, names, scores[:cut], ends))
        return out

    def _logits(self, prompts: Sequence[Prompt]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = device_of(self._model)
        batch = self._text.batch(prompts, device)
        ids, mask = batch
        with torch.no_grad():
            return analysis.forward(self._model, self._ir, ids, mask, batch.extra), ids, mask

    def logprob(self, prompt: Prompt, continuation: Prompt) -> float:
        """Total log-probability of ``continuation`` after ``prompt``."""
        if isinstance(continuation, str):
            if self._text.tokenizer is None:
                raise ValueError("text continuations need a tokenizer; pass token ids")
            c = list(self._text.tokenizer(continuation, add_special_tokens=False)["input_ids"])
        else:
            c = [int(t) for t in continuation]
        if is_media(prompt):
            if not isinstance(continuation, str):
                raise ValueError("an image or video prompt takes a text continuation")
            given: Any = self._text.media.resolve(prompt) if self._text.media else prompt
            full = {**given, "reply": str(given.get("reply") or "") + continuation}
            logits, ids, _ = self._logits([full])
            logp = torch.log_softmax(logits[0].float(), dim=-1)
            row = ids[0].tolist()
            start = len(row) - len(c)
            return float(sum(logp[start - 1 + i, row[start + i]] for i in range(len(c))))
        p = self._text.ids(prompt)
        logits, _, _ = self._logits([p + c])
        logp = torch.log_softmax(logits[0].float(), dim=-1)
        start = len(p)
        return float(sum(logp[start - 1 + i, tok] for i, tok in enumerate(c)))

    def logit_diff(self, prompt: Prompt, good: str | int, bad: str | int) -> float:
        logits, _, _ = self._logits([prompt])
        last = logits[0, -1].float()
        return float(last[self._text.token_id(good)] - last[self._text.token_id(bad)])

    def kl_vs_base(self, prompt: Prompt) -> float:
        logits, _, mask = self._logits([prompt])
        key = repr(prompt)
        if key not in self._base_cache:
            with self._at_base():
                self._base_cache[key] = self._logits([prompt])[0]
        return token_kl(self._base_cache[key], logits, mask)

    def perplexity(self, texts: Sequence[Prompt]) -> float:
        values = []
        for t in texts:
            logits, ids, mask = self._logits([t])
            values.append(math.log(perplexity(logits, ids, mask)))
        return math.exp(sum(values) / len(values))

    def base_perplexity(self, texts: Sequence[Prompt]) -> float:
        key = "ppl:" + repr(list(texts))
        if key not in self._base_cache:
            with self._at_base():
                self._base_cache[key] = self.perplexity(texts)
        return float(self._base_cache[key])


def _generation_eos(model: torch.nn.Module) -> list[int]:
    """End-of-turn ids from the model's generation config (chat models often have several)."""
    config = getattr(model, "generation_config", None)
    eos = getattr(config, "eos_token_id", None)
    if eos is None:
        return []
    return [int(e) for e in (eos if isinstance(eos, list | tuple) else [eos])]
