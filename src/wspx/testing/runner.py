"""Running suites: discovery, paired runs, caching and the held-out lock."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import random
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wspx.errors import HeldOutAccess, WspxError
from wspx.testing import api
from wspx.testing.api import Check, Suite

PREVIEW_FAILURES = 5


def discover(
    paths: Iterable[str | Path], root: Path | None = None, *, installed: bool = True
) -> list[Suite]:
    """Load suites from ``.py`` and ``.yaml``/``.yml`` files under ``paths`` (benchmarks
    defined there included), and benchmarks installed under the ``wspx.evals`` entry point."""
    root = root or Path.cwd()
    suites: list[Suite] = []
    for entry in paths:
        base = (root / entry) if not Path(entry).is_absolute() else Path(entry)
        files = sorted(base.rglob("*")) if base.is_dir() else [base]
        for path in files:
            if path.suffix == ".py" and not path.name.startswith("_"):
                suites.extend(_load_python(path))
            elif path.suffix in (".yaml", ".yml"):
                suites.append(_load_yaml(path))
    if installed:
        from wspx.testing import bench

        have = {s.name for s in suites}
        suites.extend(b.suite() for b in bench.installed() if b.name not in have)
    names = [s.name for s in suites]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise WspxError(f"duplicate suite names: {', '.join(sorted(dupes))}")
    return suites


def _load_python(path: Path) -> list[Suite]:
    api.collect()
    spec = importlib.util.spec_from_file_location(f"wtests_{path.stem}_{abs(hash(path))}", path)
    if spec is None or spec.loader is None:
        raise WspxError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered, so inspect finds a benchmark class's source for its hash. Seen live (0.3.3):
    # unregistered, inspect.getsource raised, the hash fell back to the class name, and runs
    # cached before a change to the benchmark's code were reused after it.
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    finally:
        sys.path.remove(str(path.parent))
    found = api.collect()
    from wspx.testing import bench

    for b in bench.discover(vars(module)):
        found.append(b.suite())
        BENCHMARKS[b.name] = b
    for s in found:
        s.path = str(path)
    return found


BENCHMARKS: dict[str, Any] = {}
"""Benchmarks found by the last discovery, by name (a run of another size or sample count
is built from them)."""


def _load_yaml(path: Path) -> Suite:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:  # pragma: no cover - PyYAML ships with the lab image via transformers
        raise WspxError("YAML suites need PyYAML") from None
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or "items" not in data:
        raise WspxError(f"{path}: a YAML suite needs 'name' and 'items'")
    return Suite(
        name=str(data.get("name", path.stem)),
        fn=None,
        split=data.get("split", "dev"),
        seed=int(data.get("seed", 0)),
        source=path.read_text(),
        items=list(data["items"]),
        path=str(path),
        threshold=data.get("threshold"),
        blind=bool(data.get("blind", False)),
    )


def yaml_checks(suite: Suite, model: Any) -> Iterable[Check]:
    for i, item in enumerate(suite.items):
        prompt = item["prompt"]
        out = model.generate(prompt, max_tokens=int(item.get("max_tokens", 64)))
        spec = item.get("expect", {})
        if not isinstance(spec, dict) or len(spec) != 1:
            raise WspxError(f"{suite.name} item {i}: 'expect' needs exactly one checker")
        ((kind, arg),) = spec.items()
        checker = getattr(api.expect, kind, None)
        if checker is None or kind in ("logprob", "logit_diff", "kl", "true"):
            raise WspxError(f"{suite.name} item {i}: unknown YAML checker {kind!r}")
        check = checker(out, arg)
        check.item = str(item.get("id", i))
        yield check


@dataclass
class RunResult:
    suite: str
    split: str
    seed: int
    tree: str
    """Hash of the weight state the run used."""
    n: int
    passed: int
    mean_score: float
    checks: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    data_hashes: dict[str, str] = field(default_factory=dict)
    cached: bool = False
    blind: bool = False
    """Aggregates only for the driver (a blind or held-out suite)."""
    engine: dict[str, Any] = field(default_factory=dict)
    """What generated the answers: engine, versions, GPU, and for vLLM its agreement with
    transformers on the same weights."""
    session: str = ""
    head: str = ""
    """The commit the weights sat on (with ``staged`` patches on top)."""
    staged: int = 0
    when: float = 0.0
    pending: int = 0
    """Checks the control plane has yet to settle (an LLM judge, external labels)."""
    size: str = "full"
    samples: int = 1
    hash: str = ""
    """The suite's content hash (with its seed, the cache key)."""
    source: str = "lab"
    """``lab``, or ``posted`` for results an external scorer sent to the control plane."""

    @property
    def aggregate_only(self) -> bool:
        return self.blind or self.split == "heldout"

    @property
    def pass_rate(self) -> float:
        return self.passed / self.n if self.n else math.nan

    def scores(self) -> list[float]:
        return [float(c["score"]) for c in self.checks]

    def to_json(self) -> bytes:
        return json.dumps(self.__dict__, sort_keys=True, default=str).encode()

    @classmethod
    def from_json(cls, data: bytes) -> RunResult:
        return cls.from_dict(json.loads(data))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunResult:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


def run_suite(
    suite: Suite, model: Any, tree: str, *, progress: Callable[[int], None] | None = None
) -> RunResult:
    random.seed(suite.seed)
    try:
        import torch

        torch.manual_seed(suite.seed)
    except ImportError:  # pragma: no cover
        pass
    api._DATA_HASHES.clear()
    started = time.perf_counter()
    checks: list[dict[str, Any]] = []
    source = yaml_checks(suite, model) if suite.fn is None else suite.fn(model)
    for i, check in enumerate(source):
        if not isinstance(check, Check):
            raise WspxError(
                f"{suite.name}: yielded {type(check).__name__}, expected a Check from expect.*"
            )
        if check.item is None:
            check.item = str(i)
        checks.append(check.to_dict())
        if progress is not None:
            progress(i + 1)
    passed = sum(1 for c in checks if c["passed"])
    scores = [c["score"] for c in checks if not math.isnan(c["score"])]
    return RunResult(
        suite=suite.name,
        split=suite.split,
        seed=suite.seed,
        tree=tree,
        n=len(checks),
        passed=passed,
        mean_score=sum(scores) / len(scores) if scores else math.nan,
        checks=checks,
        seconds=time.perf_counter() - started,
        data_hashes=dict(api._DATA_HASHES),
        blind=suite.blind,
        when=time.time(),
        pending=sum(1 for c in checks if c.get("deferred")),
        size=suite.size,
        samples=suite.samples,
        hash=suite.hash,
    )


def groups(result: RunResult) -> dict[str, tuple[int, int]]:
    """Passed and total per check group, in first-seen order (empty when the suite has none)."""
    out: dict[str, list[int]] = {}
    for c in result.checks:
        g = c.get("group")
        if g is None:
            continue
        row = out.setdefault(str(g), [0, 0])
        row[0] += int(bool(c["passed"]))
        row[1] += 1
    return {g: (p, n) for g, (p, n) in out.items()}


def balanced(result: RunResult) -> float:
    """Mean of the groups' pass rates (balanced accuracy when the groups are the classes)."""
    rates = [p / n for p, n in groups(result).values() if n]
    return sum(rates) / len(rates) if rates else math.nan


# --------------------------------------------------------------------------- paired statistics


@dataclass
class Paired:
    n: int
    mean_delta: float
    ci_low: float
    ci_high: float
    flips_up: int
    """Items that failed on the reference and pass now."""
    flips_down: int
    balanced_delta: float = math.nan
    balanced_low: float = math.nan
    balanced_high: float = math.nan
    categories: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Per group: items, pass rate here and at the reference, and items fixed and broken."""


def paired(
    current: RunResult, reference: RunResult, *, resamples: int = 2000, seed: int = 0
) -> Paired:
    """Per-item paired differences with a percentile bootstrap 95% interval."""
    ref = {c["item"]: c for c in reference.checks}
    pairs = [(c, ref[c["item"]]) for c in current.checks if c["item"] in ref]
    if not pairs:
        raise WspxError("no common items to pair; are these the same suite and seed?")
    if len({c["kind"] for c in current.checks}) > 1:
        # items scored different ways (a perplexity next to pass/fail) only compare as passes
        deltas = [float(a["passed"]) - float(b["passed"]) for a, b in pairs]
    else:
        deltas = [
            float(a["score"]) - float(b["score"])
            for a, b in pairs
            if not (math.isnan(a["score"]) or math.isnan(b["score"]))
        ]
    up = sum(1 for a, b in pairs if a["passed"] and not b["passed"])
    down = sum(1 for a, b in pairs if b["passed"] and not a["passed"])
    if not deltas:
        return Paired(len(pairs), math.nan, math.nan, math.nan, up, down, categories={})
    cats: dict[str, dict[str, Any]] = {}
    for a, b in pairs:
        g = a.get("group")
        if g is None:
            continue
        row = cats.setdefault(str(g), {"n": 0, "here": 0, "there": 0, "fixed": 0, "broken": 0})
        row["n"] += 1
        row["here"] += int(bool(a["passed"]))
        row["there"] += int(bool(b["passed"]))
        row["fixed"] += int(bool(a["passed"]) and not b["passed"])
        row["broken"] += int(bool(b["passed"]) and not a["passed"])
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choice(deltas) for _ in range(n)) / n for _ in range(resamples))
    mean = sum(deltas) / n
    lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    out = Paired(n, mean, lo, hi, up, down, categories=cats)
    by_group: dict[str, list[float]] = {}
    for a, b in pairs:
        if a.get("group") is not None:
            by_group.setdefault(str(a["group"]), []).append(float(a["passed"]) - float(b["passed"]))
    if len(by_group) > 1:
        # balanced accuracy's change, resampled within each group (the classes keep their sizes)
        def stat(rows: dict[str, list[float]]) -> float:
            return sum(sum(v) / len(v) for v in rows.values()) / len(rows)

        boots = sorted(
            stat({g: [rng.choice(v) for _ in v] for g, v in by_group.items()})
            for _ in range(resamples)
        )
        out.balanced_delta = stat(by_group)
        out.balanced_low = boots[int(0.025 * resamples)]
        out.balanced_high = boots[int(0.975 * resamples) - 1]
    return out


# --------------------------------------------------------------------------- reporting


MEASURES = {
    "kl": "KL vs base (lower is better)",
    "drift": "denoiser change vs base (lower is better)",
    "logit_diff": "logit difference",
    "judge": "judge score",
    "margin": "margin (log-odds of the right answer)",
}


@dataclass
class NullBand:
    """How far a suite's score moves under edits that should not matter: placebo edits
    (random directions on the same tensors, scaled to the same canary KL) on the reference
    weights, each scored against them."""

    suite: str
    reference: str
    """The weights the placebos sat on (a tree key)."""
    deltas: list[float]
    kl: float
    tensors: list[str] = field(default_factory=list)

    @property
    def low(self) -> float:
        return min(self.deltas) if self.deltas else math.nan

    @property
    def high(self) -> float:
        return max(self.deltas) if self.deltas else math.nan

    @property
    def finite(self) -> bool:
        """Every placebo moved the score by a number. Seen live: placebo runs whose checks
        were graded outside the lab scored NaN, and a band of NaNs was kept and sent."""
        return bool(self.deltas) and all(math.isfinite(d) for d in self.deltas)

    def contains(self, delta: float) -> bool:
        return self.low <= delta <= self.high

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "low": self.low, "high": self.high}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NullBand:
        """JSON carries NaN as null; it reads back as NaN."""
        return cls(
            data["suite"],
            data["reference"],
            [_number(d) for d in data["deltas"]],
            _number(data.get("kl")),
            list(data.get("tensors", [])),
        )


def _number(value: Any) -> float:
    return math.nan if value is None else float(value)


def load_band(raw: bytes | str | dict[str, Any] | None) -> NullBand | None:
    """A kept band, or ``None`` when there is none or it is not finite (one kept before
    0.3.2 could hold NaNs; it reads as no band)."""
    if raw is None:
        return None
    try:
        data = raw if isinstance(raw, dict) else json.loads(raw)
        band = NullBand.from_dict(data)
    except (KeyError, TypeError, ValueError):
        return None
    return band if band.finite else None


def compare(
    current: RunResult, reference: RunResult, *, null: NullBand | None = None
) -> dict[str, Any]:
    """The paired comparison as aggregates: what ``compare`` gives the driver."""
    p = paired(current, reference)
    out: dict[str, Any] = {
        "suite": current.suite,
        "n": p.n,
        "here": {"passed": current.passed, "n": current.n, "mean": current.mean_score},
        "there": {"passed": reference.passed, "n": reference.n, "mean": reference.mean_score},
        "delta": p.mean_delta,
        "ci": [p.ci_low, p.ci_high],
        "fixed": p.flips_up,
        "broken": p.flips_down,
        "categories": p.categories,
    }
    if not math.isnan(p.balanced_delta):
        out["balanced"] = {"delta": p.balanced_delta, "ci": [p.balanced_low, p.balanced_high]}
    if null is not None and null.finite:
        out["null"] = null.to_dict()
        out["outside_null"] = not null.contains(p.mean_delta)
    return out


def render_compare(agg: dict[str, Any], a: str, b: str) -> str:
    """``compare``'s answer for the driver."""
    here, there = agg["here"], agg["there"]
    lines = [
        f"{agg['suite']}: {a} {here['passed']}/{here['n']} vs {b} {there['passed']}/{there['n']} "
        f"(n={agg['n']} paired items)",
        f"  Δ {agg['delta']:+.3f} [95% CI {agg['ci'][0]:+.3f}, {agg['ci'][1]:+.3f}] · "
        f"{agg['fixed']} fixed, {agg['broken']} broken",
    ]
    if "balanced" in agg:
        bal = agg["balanced"]
        lines.append(
            f"  balanced Δ {bal['delta']:+.1%} [95% CI {bal['ci'][0]:+.1%}, {bal['ci'][1]:+.1%}]"
        )
    for g, r in list(agg.get("categories", {}).items())[:12]:
        lines.append(f"  {g}: {r['there']}→{r['here']}/{r['n']} (+{r['fixed']} −{r['broken']})")
    band = load_band(agg.get("null"))
    if band is not None:
        lines.append(null_line(band, agg["delta"]))
    else:
        lines.append("  no null band yet for these weights (compare null=3 runs one)")
    return "\n".join(lines)


def _category_line(p: Paired, label: str, limit: int = 8) -> str | None:
    if not p.categories:
        return None
    parts = []
    for g, r in list(p.categories.items())[:limit]:
        parts.append(f"{g} {r['there']}→{r['here']}/{r['n']} (+{r['fixed']} −{r['broken']})")
    more = len(p.categories) - limit
    return (
        f"  by group vs {label}: " + " · ".join(parts) + (f" · … {more} more" if more > 0 else "")
    )


def null_line(band: NullBand, delta: float | None = None) -> str:
    where = ""
    if delta is not None and not math.isnan(delta):
        where = (
            "; this change is inside it (indistinguishable from noise)"
            if band.contains(delta)
            else "; this change is outside it"
        )
    return (
        f"  null band ({len(band.deltas)} placebo edits at canary KL {band.kl:.2g} on the same "
        f"tensors): Δ {band.low:+.3f} to {band.high:+.3f}{where}"
    )


def summary(
    result: RunResult,
    *,
    vs: RunResult | None = None,
    vs_label: str | None = None,
    show_failures: int = PREVIEW_FAILURES,
    null: NullBand | None = None,
) -> str:
    """What the driver sees: aggregate, paired delta and (dev only) a few failing examples."""
    kinds = {c["kind"] for c in result.checks}
    # a mean is only meaningful over items scored the same way (not perplexity with pass/fail)
    measure = MEASURES.get(next(iter(kinds))) if len(kinds) == 1 else None
    unscored = sum(1 for c in result.checks if math.isnan(float(c["score"])))
    head = (
        f"{result.suite} [{result.split}{', blind' if result.blind else ''}] "
        f"{result.passed}/{result.n} passed ({result.pass_rate:.1%})"
        + (f" · mean {measure} {result.mean_score:.3f}" if measure else "")
        + (f" · {unscored} without an answer" if unscored and measure else "")
        + (" · cached" if result.cached else f" · {result.seconds:.1f}s")
        + (f" · vLLM {result.engine.get('vllm')}" if result.engine.get("engine") == "vllm" else "")
        + (f" · {result.samples} samples per item" if result.samples > 1 else "")
        + (f" · {result.size} run" if result.size not in ("", "full") else "")
        + (
            f" · {result.pending} check(s) not yet graded (the control plane grades them)"
            if result.pending
            else ""
        )
    )
    lines = [head]
    agreement = result.engine.get("agreement") or {}
    if agreement and agreement.get("exact", 0) < agreement.get("prompts", 0):
        lines.append(
            f"  ! vLLM and transformers agree on {agreement['exact']}/{agreement['prompts']} "
            f"greedy canary answers at these weights (first-token KL {agreement.get('kl_first')})"
        )
    slices = groups(result)
    if slices:
        lines.append(
            "  by group: "
            + " · ".join(f"{g} {p}/{n} ({p / n:.1%})" for g, (p, n) in slices.items())
            + (f" · balanced {balanced(result):.1%}" if len(slices) > 1 else "")
        )
    if vs is not None:
        p = paired(result, vs)
        label = vs_label or vs.tree[:9]
        what = "pass rate" if len(kinds) > 1 else "score"
        lines.append(
            f"  vs {label}: Δ {p.mean_delta:+.3f} [95% CI {p.ci_low:+.3f}, {p.ci_high:+.3f}] "
            f"({what} here minus at {label}"
            + (", where a higher KL is worse" if kinds == {"kl"} else "")
            + (", where a larger change is worse" if kinds == {"drift"} else "")
            + f") · {p.flips_up} fixed, {p.flips_down} broken (n={p.n})"
        )
        if not math.isnan(p.balanced_delta):
            lines.append(
                f"  balanced vs {label}: Δ {p.balanced_delta:+.1%} "
                f"[95% CI {p.balanced_low:+.1%}, {p.balanced_high:+.1%}]"
            )
        cats = _category_line(p, label)
        if cats:
            lines.append(cats)
        if null is not None and null.finite:
            lines.append(null_line(null, p.mean_delta))
    elif null is not None and null.finite:
        lines.append(null_line(null))
    if result.split == "heldout":
        lines.append("  (held-out: per-item results are visible in the UI only)")
        return "\n".join(lines)
    if result.blind:
        lines.append("  (blind: aggregates only; items, outputs and answers stay hidden)")
        return "\n".join(lines)
    failures = [c for c in result.checks if not c["passed"] and not c.get("deferred")][
        :show_failures
    ]
    for c in failures:
        out = (c.get("output") or "")[:160].replace("\n", "⏎")
        lines.append(f"  ✗ item {c['item']} [{c['kind']} {c.get('detail', '')}] → {out!r}")
    more = result.n - result.passed - len(failures)
    if more > 0:
        lines.append(f"  … {more} more failures")
    return "\n".join(lines)


def driver_view(result: RunResult) -> dict[str, Any]:
    """The result as the driver may see it. Held-out and blind runs carry aggregates only."""
    data = {k: v for k, v in result.__dict__.items() if k not in ("checks", "data_hashes")}
    slices = groups(result)
    if slices:
        data["groups"] = {g: {"passed": p, "n": n} for g, (p, n) in slices.items()}
        data["balanced"] = balanced(result)
    if not result.aggregate_only:
        data["failures"] = [c for c in result.checks if not c["passed"] and not c.get("deferred")][
            :PREVIEW_FAILURES
        ]
        data["data_hashes"] = result.data_hashes
    return data


def heldout_items(result: RunResult, *, caller: str) -> list[dict[str, Any]]:
    """Per-item held-out and blind data, for the UI only."""
    if result.aggregate_only and caller != "ui":
        raise HeldOutAccess("held-out and blind items and outputs are visible in the UI only")
    return result.checks


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    for row in rows:
        buf.write(json.dumps(row) + "\n")
    return buf.getvalue().encode()
