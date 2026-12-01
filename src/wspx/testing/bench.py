"""The base class every benchmark extends.

A benchmark supplies what is particular to it: its items (inputs, and labels unless the
control plane keeps them), how an item becomes a prompt, how an answer is read out of the
model's text, how an answer scores, and each item's category. The base class supplies the
rest, the same for every benchmark:

- runs of three sizes (``small``, ``subset``, ``full``, or a number of items), the same
  items in the same order every time;
- ``samples`` answers per item, each sampled with a seed of its own, scored by their mean;
- per-item checks, so ``test vs=`` and ``compare`` pair items (bootstrap CI, flips both
  ways, per-category changes) and the null band applies;
- results cached by weights, generation through the lab's engine (vLLM checks that it serves
  the weights first), and labels held outside the lab when ``labels = "external"``.

Benchmarks are found in the project's test folders (any subclass defined there) and in
installed packages, under the ``wspx.evals`` entry point::

    [project.entry-points."wspx.evals"]
    erqa = "mypkg.erqa:ERQA"
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, ClassVar

from wspx.errors import WspxError
from wspx.testing import grade
from wspx.testing.api import Check, Split, Suite, expect

SIZES = ("small", "subset", "full")
ENTRY_POINTS = "wspx.evals"


class Benchmark:
    """Subclass, set ``name``, and implement :meth:`items`. Override the rest as needed."""

    name: ClassVar[str] = ""
    split: ClassVar[Split] = "dev"
    blind: ClassVar[bool] = False
    seed: ClassVar[int] = 0
    samples: ClassVar[int] = 1
    temperature: ClassVar[float] = 0.0
    top_p: ClassVar[float] = 1.0
    max_tokens: ClassVar[int] = 512
    template: ClassVar[dict[str, Any] | None] = None
    """Chat-template settings for every prompt, e.g. ``{"reasoning_effort": "high"}``."""
    labels: ClassVar[str] = "lab"
    """``lab``: each item holds its ``label``. ``external``: the control plane holds them
    (``wspx evals labels set``) and grades with ``grade``; the lab never sees one."""
    grade: ClassVar[str] = "exact"
    """How an answer meets its label: exact, normalized, choice, number or regex."""
    small: ClassVar[int] = 20
    subset: ClassVar[int] = 100
    threshold: ClassVar[float | None] = None

    # ---------------------------------------------------------------- what a benchmark supplies

    def items(self) -> Iterable[Mapping[str, Any]]:
        """The dataset: one mapping per item, with ``id`` (stable), what :meth:`prompt` needs
        (by default ``prompt``), ``label`` unless labels are external, and ``category``."""
        raise NotImplementedError

    def prompt(self, item: Mapping[str, Any]) -> Any:
        """The prompt for an item: text, token ids or an image/video prompt."""
        return item["prompt"]

    def parse(self, item: Mapping[str, Any], text: str) -> str:
        """The answer in the model's text (its reasoning is already split off)."""
        return text.strip()

    def score(self, item: Mapping[str, Any], answer: str) -> float:
        """An answer's score from 0 to 1 (labels in the lab only)."""
        return grade.grade_one(answer, item["label"], self.grade)

    def category(self, item: Mapping[str, Any]) -> str | None:
        value = item.get("category")
        return None if value is None else str(value)

    # ---------------------------------------------------------------- what the base supplies

    def item_id(self, item: Mapping[str, Any], i: int) -> str:
        return str(item.get("id", i))

    def select(self, size: str | int = "full") -> list[Mapping[str, Any]]:
        """The items of a run of this size: a fixed shuffle's first n, so every run of a size
        has the same items, and a smaller run's items are in every larger one."""
        every = list(self.items())
        if size == "full":
            return every
        if isinstance(size, str) and not size.isdigit():
            if size not in SIZES:
                raise WspxError(f"size {size!r}: use small, subset, full or a number of items")
            n = self.small if size == "small" else self.subset
        else:
            n = int(size)
        order = list(range(len(every)))
        random.Random(f"{self.name}:{self.seed}").shuffle(order)
        return [every[i] for i in sorted(order[: max(1, n)])]

    def suite(self, *, size: str | int = "full", samples: int | None = None) -> Suite:
        if not self.name:
            raise WspxError(f"{type(self).__name__} needs a name")
        k = int(samples or self.samples)
        if k < 1:
            raise WspxError("samples must be at least 1")
        if self.labels not in ("lab", "external"):
            raise WspxError(f"{self.name}: labels must be 'lab' or 'external'")
        try:
            import inspect

            source = inspect.getsource(type(self))
        except (OSError, TypeError):
            source = type(self).__qualname__
        bench = self

        def run(model: Any) -> Iterator[Check]:
            yield from bench._checks(model, size, k)

        return Suite(
            self.name,
            run,
            self.split,
            self.seed,
            source,
            threshold=self.threshold,
            blind=self.blind,
            samples=k,
            size=str(size),
            labels=self.labels,
            benchmark=self.name,
        )

    def _checks(self, model: Any, size: str | int, k: int) -> Iterator[Check]:
        items = self.select(size)
        prompts = [self.prompt(item) for item in items]
        answers: list[list[str]] = [[] for _ in items]
        for j in range(k):
            outs = model.complete(
                prompts,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                seed=self.seed + j,
                template=self.template,
            )
            for i, (item, out) in enumerate(zip(items, outs, strict=True)):
                text = out.answer if getattr(out, "answer", "") else out.text
                answers[i].append(self.parse(item, text))
        for i, item in enumerate(items):
            iid = self.item_id(item, i)
            group = self.category(item)
            if self.labels == "external":
                yield expect.graded(answers[i], item=iid, grade=self.grade, group=group)
                continue
            scores = [float(self.score(item, a)) for a in answers[i]]
            mean = sum(scores) / len(scores)
            yield Check(
                mean >= 0.5,
                mean,
                "benchmark",
                f"{k} sample(s)" if k > 1 else "",
                item=iid,
                output=answers[i][0],
                group=group,
            )


def discover(namespace: Mapping[str, Any]) -> list[Benchmark]:
    """Benchmark subclasses defined in a module's namespace (not imported into it)."""
    module = namespace.get("__name__")
    out = []
    for value in namespace.values():
        if (
            isinstance(value, type)
            and issubclass(value, Benchmark)
            and value is not Benchmark
            and value.__module__ == module
            and value.name
        ):
            out.append(value())
    return out


def installed() -> list[Benchmark]:
    """Benchmarks other packages register under the ``wspx.evals`` entry point."""
    from importlib.metadata import entry_points

    out = []
    for ep in entry_points(group=ENTRY_POINTS):
        try:
            cls = ep.load()
        except Exception as exc:  # a broken plugin must not hide the others
            raise WspxError(f"the {ep.name!r} benchmark ({ep.value}) did not load: {exc}") from exc
        if isinstance(cls, type) and issubclass(cls, Benchmark):
            out.append(cls())
    return out


def describe(b: Benchmark) -> dict[str, Any]:
    """A benchmark's settings, for the UI's run form."""
    return {
        "name": b.name,
        "split": b.split,
        "blind": b.blind,
        "samples": b.samples,
        "temperature": b.temperature,
        "max_tokens": b.max_tokens,
        "labels": b.labels,
        "grade": b.grade,
        "sizes": {"small": b.small, "subset": b.subset, "full": None},
    }
