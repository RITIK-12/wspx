"""Benchmarks as a class, paired comparison and the null band, grading outside the lab.

Seen in the experiment: a 100-item screen and the same items in a 400-item run disagreed by
6 points, both agents read that noise as effects, and neither had a null control; the
experiment built its own eval script, scorer and comparison, so none of its evals showed in
wspx. A blind suite's labels sat in the lab, where a ``run`` script could read them.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")

from tests.lab.test_session import tiny_llama
from wspx.lab.sdk import open_lab
from wspx.lab.session import Lab
from wspx.testing import grade, runner
from wspx.testing.bench import Benchmark

BENCH = """
from wspx.testing import Benchmark


class Toy(Benchmark):
    name = "toy"
    max_tokens = 2
    small = 4
    subset = 8

    def items(self):
        return [
            {"id": f"q{i}", "prompt": [1, 9, 2, 10 + i], "label": "x", "category": "ab"[i % 2]}
            for i in range(12)
        ]

    def score(self, item, answer):
        return float(len(answer) > 0)


class Hidden(Benchmark):
    name = "hidden"
    labels = "external"
    grade = "exact"
    max_tokens = 2

    def items(self):
        return [{"id": f"h{i}", "prompt": [1, 9, 2, 20 + i]} for i in range(4)]
"""


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    (tmp_path / "work" / "wtests").mkdir(parents=True)
    (tmp_path / "work" / "wtests" / "bench.py").write_text(BENCH)
    return open_lab(tiny_llama(), store=tmp_path / "store", workdir=tmp_path / "work")


def test_a_benchmark_runs_at_three_sizes_on_the_same_items(lab: Lab) -> None:
    small = lab.test("toy", size="small").data["runs"][0]
    subset = lab.test("toy", size="subset").data["runs"][0]
    full = lab.test("toy").data["runs"][0]
    assert (small["n"], subset["n"], full["n"]) == (4, 8, 12)
    from wspx.testing.runner import BENCHMARKS

    toy = BENCHMARKS["toy"]
    small_ids = {toy.item_id(i, 0) for i in toy.select("small")}
    subset_ids = {toy.item_id(i, 0) for i in toy.select("subset")}
    assert small_ids <= subset_ids  # a smaller run's items are in every larger one
    assert toy.select("small") == toy.select("small")
    assert small["groups"]
    assert set(small["groups"]) <= {"a", "b"}


def test_samples_per_item_each_draw_their_own_answer(lab: Lab) -> None:
    out = lab.test("toy", size="small", samples=3)
    run = out.data["runs"][0]
    assert run["samples"] == 3
    assert "3 samples per item" in out.summary
    assert lab.test("toy", size="small", samples=3).data["runs"][0]["cached"]


def test_compare_gives_the_change_per_category_and_the_null_band(lab: Lab) -> None:
    lab.edit.scale("L1.mlp.down", factor=4.0)
    out = lab.compare("toy", size="small", null=2)
    agg = out.data["compare"]
    assert agg["n"] == 4
    assert set(agg["categories"]) <= {"a", "b"}
    assert len(agg["null"]["deltas"]) == 2
    assert agg["null"]["tensors"]
    assert "null band (2 placebo edits" in out.summary
    again = lab.compare("toy", size="small")
    assert again.data["compare"]["null"]["deltas"] == agg["null"]["deltas"]  # kept, not rerun
    tested = lab.test("toy", size="small", null=2)
    assert "vs HEAD" in tested.summary or "vs base" in tested.summary


def test_placebo_and_fit_write_are_ops(lab: Lab) -> None:
    p = lab.edit.placebo("L1.mlp.down", strength=0.01)
    (d,) = [lab.tree.delta(o) for o in lab.tree.state.merged[next(iter(lab.tree.state.merged))]]
    w = lab.tree.base(d.tensor).float()
    assert d.kind == "lowrank"
    assert math.isclose(
        float(torch.outer(d.u[:, 0], d.v[:, 0]).norm()) * d.scale / float(w.norm()),
        0.01,
        rel_tol=1e-3,
    )
    lab.discard()
    del p
    target = "L1.mlp.down"
    info = lab.ir.params[lab.resolve(target)[0].param]
    out_f, in_f = info.shape
    x = torch.randn(6, in_f)
    y = torch.randn(6, out_f)
    lab.edit.fit_write(target, inputs=x, outputs=y, rank=6, ridge=1e-8)
    name = lab.resolve(target)[0].param
    new = lab.tree.params[name].float()
    assert torch.allclose(x @ new.T, y, atol=1e-2)


def test_fit_lowrank_learns_a_completion_on_several_layers(lab: Lab) -> None:
    prompts = [[1, 9, 2, 11], [1, 9, 2, 12]]
    completions = [[40, 41], [42, 43]]
    ref = lab.edit_op(
        "fit_lowrank",
        # the unembedding too: the tiny random model's logits are too flat for the middle
        # layers alone to make any answer likely
        targets=["L1.mlp.down", "lm_head.weight"],
        prompts=prompts,
        completions=completions,
        rank=2,
        steps=80,
        lr=0.1,
    )
    fit = ref.report.stats["fit"]
    assert fit["loss_after"] < 0.6 * fit["loss_before"], fit
    assert len(fit["tensors"]) == 2
    assert {lab.tree.delta(o).kind for os in lab.tree.state.merged.values() for o in os} == {
        "lowrank"
    }
    assert "fit_lowrank: loss" in ref.summary


def test_external_labels_are_graded_outside_the_lab(lab: Lab) -> None:
    out = lab.test("hidden")
    run = out.data["runs"][0]
    assert run["pending"] == 4
    assert "not yet graded" in out.summary
    settle = out.data["settle"]
    assert settle
    assert settle[0]["labels"] == "external"
    raw = settle[0]["run"]
    answers = {c["item"]: c["deferred"]["answers"][0] for c in raw["checks"]}
    labels = dict(answers.items())
    labels["h0"] = "not what it said"
    report = grade.resolve(raw, labels=labels)
    assert report["settled"] == 4
    assert raw["passed"] == 3
    assert raw["pending"] == 0
    assert not any("label" in str(c) for c in settle[0]["run"]["checks"] if "deferred" in c)


def test_graders_and_judgements() -> None:
    assert grade.grade_one('{"answer": "b"}', "B", "choice") == 1.0
    assert grade.grade_one("The answer is C.", "C", "choice") == 1.0
    assert grade.grade_one("Hello, World!", "hello world", "normalized") == 1.0
    assert grade.grade_one("it is 3.0000001", "3", "number") == 1.0
    assert grade.grade_one("x", ["y", "x"], "exact") == 1.0
    assert grade.parse_judgement('{"score": 0.8, "reason": "close"}') == (0.8, "close")
    assert math.isnan(grade.parse_judgement("no idea")[0])


def test_a_judge_check_is_settled_by_whoever_holds_the_network() -> None:
    from wspx.testing.api import expect

    check = expect.judge("an answer", "is it an answer?")
    run: dict[str, Any] = {"checks": [check.to_dict()], "passed": 0, "mean_score": math.nan}
    grade.resolve(run, judge=lambda rubric, output, model: (0.9, "yes"))
    assert run["passed"] == 1
    assert run["checks"][0]["score"] == 0.9
    assert run["pending"] == 0


def test_a_null_band_contains_or_not() -> None:
    band = runner.NullBand("s", "k", [-0.02, 0.01, 0.03], 0.01)
    assert band.contains(0.0)
    assert not band.contains(0.05)
    assert "outside" in runner.null_line(band, 0.05)
    assert runner.NullBand.from_dict(band.to_dict()).deltas == band.deltas


def test_benchmark_needs_a_name() -> None:
    class Nameless(Benchmark):
        def items(self) -> list[dict[str, Any]]:
            return []

    with pytest.raises(Exception, match="needs a name"):
        Nameless().suite()
