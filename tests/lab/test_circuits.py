"""The probes agents built by hand (attention per pass, activation patching), a ``run``
script's output paged, norm changes reported as numbers, and reasoning split by any chat
format's markers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("transformers")

from tests.lab.test_session import tiny_llama
from wspx.lab.model_io import ModelIO, split_output
from wspx.lab.sdk import open_lab
from wspx.lab.session import Lab


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    (tmp_path / "work").mkdir()
    return open_lab(tiny_llama(), store=tmp_path / "store", workdir=tmp_path / "work")


def test_attention_shows_each_heads_strongest_keys(lab: Lab) -> None:
    out = lab.attention([1, 9, 2, 11, 40], layer="L1", top=3)
    pattern = out.data["patterns"][0]
    assert pattern["query"] == 4
    assert len(pattern["heads"]) == 4
    head = pattern["heads"][0]
    assert len(head["keys"]) == 3
    assert 0.0 <= head["sink"] <= 1e-4
    assert sum(w for _, _, w in head["keys"]) <= 1.0 + 1e-5
    with pytest.raises(Exception, match="ran 1 time"):
        lab.attention([1, 9, 2], layer="L1@2")


def test_patching_a_site_with_itself_changes_nothing_and_another_moves_the_answer(lab: Lab) -> None:
    same = lab.patch([1, 9, 2, 11], source="resid.L1", target="resid.L1")
    assert same.data["patch"]["kl"] < 1e-6
    moved = lab.patch([1, 9, 2, 11], source="resid.L0", target="resid.L2", token="#5")
    assert moved.data["patch"]["kl"] > 1e-4
    other = lab.patch(
        [1, 9, 2, 11],
        source="L1.mlp.down",
        target="L1.mlp.down",
        source_prompt=[1, 30, 31, 32, 33, 34],
        positions=[-1],
    )
    assert other.data["patch"]["positions"] == "positions [-1]"


def test_a_run_scripts_output_is_paged(lab: Lab, tmp_path: Path) -> None:
    script = tmp_path / "work" / "loud.py"
    script.write_text("for i in range(4000):\n    print(f'line {i:05d} ' + 'x' * 20)\n")
    out = lab.run("loud.py")
    assert out.data["pages"] > 1
    assert "line 03999" in out.summary
    assert "page=1" in out.summary
    first = lab.read_output(out.data["output"], 1)
    assert first.summary.startswith("line 00000")
    assert f"page 1 of {out.data['pages']}" in first.summary


def test_a_norm_change_is_a_number_not_a_warning(lab: Lab) -> None:
    ref = lab.edit.scale("L1.mlp.down", factor=1.2)
    assert "note L1.mlp.down_proj: relative norm change 0.2" in ref.summary
    assert "W201" not in ref.summary


def test_reasoning_is_split_by_the_formats_own_markers() -> None:
    inkling = (
        "<|message_model|><|content_thinking|>let me see<|end_message|>"
        '<|message_model|><|content_text|>{"answer":"A"}<|end_message|><|content_model_end_sampling|>'
    )
    parts = split_output(inkling)
    assert parts["reasoning"] == "let me see"
    assert parts["answer"] == '{"answer":"A"}'
    assert split_output("<think>hmm</think>B")["reasoning"] == "hmm"
    assert split_output("plain")["answer"] == "plain"


def test_every_exchange_is_kept_and_the_shown_ones_keep_their_end() -> None:
    io = ModelIO(None, lambda: "base", max_records=1, max_chars=300)
    io.begin("test")
    import torch

    ids = torch.ones(2, 4, dtype=torch.long)
    records = io.prompts([[1, 1, 1, 1], [1, 1, 1, 1]], ids, torch.ones_like(ids))
    for r in records:
        assert r is not None
        r["output"] = "start " + "x" * 1000 + " the final answer"
    out = io.drain()
    assert len(out["full"]) == 2
    assert out["omitted"] == 1
    shown = out["records"][0]["output"]
    assert shown.endswith("the final answer")
    assert len(shown) < 400


def test_attention_reads_the_softmax_when_the_module_returns_no_weights(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seen live: Inkling's attention returns no weights, even in eager mode."""
    from wspx.lab import circuits

    returned = lab.attention([1, 9, 2, 11, 40], layer="L1", top=3).data["patterns"][0]
    monkeypatch.setattr(circuits, "attention_weights", lambda out: None)
    read = lab.attention([1, 9, 2, 11, 40], layer="L1", top=3).data["patterns"][0]
    assert [h["keys"] for h in read["heads"]] == [h["keys"] for h in returned["heads"]]
