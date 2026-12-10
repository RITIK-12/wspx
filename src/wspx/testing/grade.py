"""Grading outside the lab: answers against labels the lab never holds, and LLM judges.

The lab runs a suite and returns its answers; checks it cannot settle carry ``deferred``
(:class:`wspx.testing.api.Check`). The control plane, which holds the labels and reaches the
gateway, settles them here and recomputes the run's aggregates before the driver sees them.
Nothing in this module runs suite code: graders are declarative, so the control plane never
executes anything a project wrote.
"""

from __future__ import annotations

import json
import math
import re
import string
from collections.abc import Callable, Mapping
from typing import Any

GRADES = ("exact", "normalized", "choice", "number", "regex")

_CHOICE = re.compile(r"\b([A-Z])\b")
_ANSWER_JSON = re.compile(r'"answer"\s*:\s*"([^"]*)"')
_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def normalize(text: str) -> str:
    folded = text.lower().strip()
    folded = folded.translate(str.maketrans("", "", string.punctuation))
    return " ".join(folded.split())


def choice_of(text: str) -> str | None:
    """The option letter an answer gives: a JSON ``"answer"`` field, else the first lone
    capital letter."""
    m = _ANSWER_JSON.search(text)
    if m and m.group(1).strip():
        return m.group(1).strip()[:1].upper()
    m = _CHOICE.search(text)
    return m.group(1) if m else None


def grade_one(answer: str, label: Any, how: str) -> float:
    """1.0 when ``answer`` matches ``label`` under ``how``, else 0.0."""
    if how not in GRADES:
        raise ValueError(f"unknown grade {how!r}; use one of {', '.join(GRADES)}")
    if isinstance(label, list):  # several right answers
        return max((grade_one(answer, x, how) for x in label), default=0.0)
    want = str(label)
    if how == "exact":
        return float(answer.strip() == want.strip())
    if how == "normalized":
        return float(normalize(answer) == normalize(want))
    if how == "choice":
        got = choice_of(answer)
        return float(got is not None and got == want.strip()[:1].upper())
    if how == "number":
        found = _NUMBER.findall(answer)
        if not found:
            return 0.0
        try:
            a, b = float(found[-1]), float(want)
        except ValueError:
            return 0.0
        return float(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9))
    try:
        return float(re.search(want, answer) is not None)
    except re.error:
        return 0.0


JUDGE_PROMPT = """You grade one answer against a rubric. Reply with JSON only:
{{"score": <a number from 0 to 1>, "reason": "<one sentence>"}}

Rubric:
{rubric}

Answer:
{output}"""


def judge_prompt(rubric: str, output: str) -> str:
    return JUDGE_PROMPT.format(rubric=rubric.strip(), output=output.strip()[:20000])


def parse_judgement(text: str) -> tuple[float, str]:
    """The judge's score (clamped to 0..1) and reason; NaN when it gave none."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            score = float(data.get("score"))
            return max(0.0, min(1.0, score)), str(data.get("reason", ""))[:300]
        except (ValueError, TypeError):
            pass
    found = _NUMBER.search(text)
    if found:
        try:
            return max(0.0, min(1.0, float(found.group(0)))), ""
        except ValueError:
            pass
    return math.nan, "the judge gave no score"


Judge = Callable[..., tuple[float, str]]
"""(rubric, output, model) → (score, reason); a check with ``media`` (object ids of
images: a render's contact sheet and keyframes) passes them too, as ``media=``."""


def pending(checks: list[dict[str, Any]]) -> int:
    return sum(1 for c in checks if c.get("deferred"))


def resolve(
    run: dict[str, Any],
    *,
    labels: Mapping[str, Any] | None = None,
    judge: Judge | None = None,
) -> dict[str, Any]:
    """Settle a run's deferred checks in place (as far as labels and the judge allow) and
    recompute its aggregates. Returns what was settled and what was not."""
    settled = unsettled = 0
    missing: list[str] = []
    for c in run.get("checks", []):
        d = c.get("deferred")
        if not d:
            continue
        kind = d.get("kind") or ("judge" if "rubric" in d else "label")
        if kind == "label":
            item = str(d.get("item"))
            if labels is None or item not in labels:
                unsettled += 1
                if len(missing) < 5:
                    missing.append(item)
                continue
            answers = list(d.get("answers") or [])
            scores = [grade_one(a, labels[item], str(d.get("grade") or "exact")) for a in answers]
            score = sum(scores) / len(scores) if scores else 0.0
            c["score"], c["passed"] = score, score >= 0.5
            c["detail"] = f"{d.get('grade', 'exact')}, {len(scores)} sample(s)"
        else:
            if judge is None:
                unsettled += 1
                continue
            media = [str(m) for m in d.get("media") or []]
            args = (str(d.get("rubric", "")), str(d.get("output", "")), d.get("model"))
            score, reason = judge(*args, media=media) if media else judge(*args)
            c["score"], c["passed"] = score, (not math.isnan(score)) and score >= 0.5
            if reason:
                c["detail"] = f"{c.get('detail', '')} · judge: {reason}".strip(" ·")
        c.pop("deferred", None)
        settled += 1
    checks = run.get("checks", [])
    for c in checks:  # JSON carries a missing score as null
        if c.get("score") is None:
            c["score"] = math.nan
    run["passed"] = sum(1 for c in checks if c.get("passed"))
    scores = [float(c["score"]) for c in checks if not math.isnan(float(c["score"]))]
    run["mean_score"] = sum(scores) / len(scores) if scores else math.nan
    run["pending"] = pending(checks)
    return {"settled": settled, "unsettled": unsettled, "missing_labels": missing}
