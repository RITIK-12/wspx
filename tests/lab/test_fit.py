"""fit_lowrank on image prompts and on selected experts, with pairs batched.

Seen live (0.3.1, ERQA): an agent spent four ``run`` calls reading wspx's source to learn
that ``fit_lowrank`` dropped an image prompt's pixels (it tokenized each prompt as text) and
refused expert stacks, about 93% of Inkling 2 Mini's parameters. It also ran one forward
pass per pair per step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

T = pytest.importorskip("transformers")

from tests.lab.test_session import tiny_llama  # noqa: E402
from wspx.errors import PatchError  # noqa: E402
from wspx.lab import analysis  # noqa: E402
from wspx.lab import fit as fitting  # noqa: E402
from wspx.lab.probe import _eager_experts  # noqa: E402
from wspx.lab.sdk import open_lab  # noqa: E402
from wspx.lab.session import Lab  # noqa: E402

PROMPTS = [[1, 9, 2, 11], [1, 9, 2, 12, 13, 14], [1, 9], [1, 9, 2, 15, 16]]
COMPLETIONS = [[40, 41], [42], [43, 44, 45], [46, 47]]


def tiny_moe(seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    config = T.Qwen3MoeConfig(
        vocab_size=96,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        intermediate_size=64,
        moe_intermediate_size=24,
        num_experts=16,
        num_experts_per_tok=2,
    )
    return T.AutoModelForCausalLM.from_config(config).eval()


@pytest.fixture
def moe(tmp_path: Path) -> Lab:
    (tmp_path / "work").mkdir()
    return open_lab(tiny_moe(), store=tmp_path / "store", workdir=tmp_path / "work")


def fit(lab: Lab, targets: Any, **kw: Any) -> dict[str, Any]:
    args = {"prompts": PROMPTS, "completions": COMPLETIONS, "rank": 2, "steps": 40, "lr": 0.05}
    ref = lab.edit_op("fit_lowrank", targets=targets, **{**args, **kw})
    out: dict[str, Any] = ref.report.stats["fit"]
    return out


def test_batched_pairs_fit_the_same_objective_as_one_per_pass(tmp_path: Path) -> None:
    one = open_lab(tiny_llama(), store=tmp_path / "a", workdir=tmp_path)
    many = open_lab(tiny_llama(), store=tmp_path / "b", workdir=tmp_path)
    alone = fit(one, ["L1.mlp.down", "lm_head.weight"], batch=1, steps=1)
    batched = fit(many, ["L1.mlp.down", "lm_head.weight"], batch=8, steps=1)
    assert (alone["passes"], batched["passes"]) == (4, 1)
    # left padding moves no logit (RoPE is relative, padding is masked): the same loss
    assert batched["loss_before"] == pytest.approx(alone["loss_before"], rel=1e-4)
    assert batched["loss_after"] == pytest.approx(alone["loss_after"], rel=1e-3)


def test_a_chunk_holds_each_completion_at_the_end_of_its_row(lab_text: Any) -> None:
    pairs = list(zip(PROMPTS, COMPLETIONS, strict=True))
    (chunk,) = fitting.chunks(lab_text, pairs, batch=8, device="cpu")
    width = chunk.ids.shape[1]
    assert width == max(len(p) + len(c) for p, c in pairs)
    for i, (p, c) in enumerate(pairs):
        assert chunk.ids[i, width - len(p) - len(c) :].tolist() == p + c
        assert int(chunk.mask[i].sum()) == len(p) + len(c)
    assert [chunk.ids[r, k + 1].item() for r, k in zip(chunk.rows, chunk.cols, strict=True)] == [
        t for _, c in pairs for t in c
    ]
    small = fitting.chunks(lab_text, pairs, batch=8, device="cpu", tokens=12)
    assert len(small) > 1  # long rows share a pass with fewer others
    assert sum(c.pairs for c in small) == len(pairs)


@pytest.fixture
def lab_text(tmp_path: Path) -> Any:
    return open_lab(tiny_llama(), store=tmp_path / "s", workdir=tmp_path).text


def test_the_expert_path_is_the_change_to_that_experts_slice(moe: Lab) -> None:
    name = "model.layers.1.mlp.experts.down_proj"
    param = dict(moe.model.named_parameters())[name]
    ids = torch.tensor([[1, 9, 2, 11, 12, 13, 14, 15]])
    mask = torch.ones_like(ids)
    torch.manual_seed(1)
    factors = {
        (name, e): (torch.randn(param.shape[1], 2) * 0.3, torch.randn(param.shape[2], 2) * 0.3)
        for e in range(param.shape[0])
    }
    paths = fitting.ExpertPaths({name: param}, factors)
    module = moe.model.get_submodule("model.layers.1.mlp.experts")

    def enter(*_: Any) -> None:
        paths.__enter__()

    def leave(*_: Any) -> None:
        paths.__exit__(None, None, None)

    handles = [module.register_forward_pre_hook(enter), module.register_forward_hook(leave)]
    with torch.no_grad(), _eager_experts(moe.model):
        try:
            via_paths = analysis.forward(moe.model, moe.ir, ids, mask)
        finally:
            for h in handles:
                h.remove()
        saved = param.detach().clone()
        for (_, e), (u, v) in factors.items():
            param[e] += u @ v.T
        try:
            direct = analysis.forward(moe.model, moe.ir, ids, mask)
        finally:
            param.copy_(saved)
    assert paths.hits  # the loop took slices and the path saw them
    assert torch.allclose(via_paths, direct, atol=1e-5)


def test_fit_lowrank_learns_on_selected_experts(moe: Lab) -> None:
    stats = fit(moe, ["L1.moe.experts.down", "lm_head.weight"], steps=60)
    assert stats["loss_after"] < 0.7 * stats["loss_before"], stats
    deltas = [moe.tree.delta(o) for os in moe.tree.state.merged.values() for o in os]
    on_experts = [d for d in deltas if d.tensor.endswith("experts.down_proj")]
    assert on_experts
    assert all(d.kind == "lowrank" and d.index[0] in range(16) for d in on_experts)
    routed = {d.index[0] for d in on_experts}
    assert len(routed) + len(stats["experts_unchanged"]) == 16
    assert len(stats["tensors"]) == 1 + len(routed)
    # weights of experts no prompt used are left alone
    name = "model.layers.1.mlp.experts.down_proj"
    live, base = moe.tree.params[name].float(), moe.tree.base(name).float()
    changed = {e for e in range(16) if not torch.equal(live[e], base[e])}
    assert changed == routed


def routing(lab: Lab, ids: list[int]) -> list[set[int]]:
    """The experts L1 routes each position to (its experts module's top-k argument)."""
    seen: list[torch.Tensor] = []
    module = lab.model.get_submodule("model.layers.1.mlp.experts")
    handle = module.register_forward_pre_hook(lambda _m, args: seen.append(args[1]) and None)
    x = torch.tensor([ids])
    with torch.no_grad():
        analysis.forward(lab.model, lab.ir, x, torch.ones_like(x))
    handle.remove()
    return [set(row.tolist()) for row in seen[0].reshape(len(ids), -1)]


def test_experts_no_completion_reaches_are_refused(moe: Lab) -> None:
    prompt, completion = [1, 9, 2, 11], [40]
    per_position = routing(moe, prompt + completion)
    routed = set().union(*per_position)
    idle = min(set(range(16)) - routed)
    with pytest.raises(PatchError, match="no prompt routed a token"):
        fit(
            moe,
            [f"L1.moe.experts.down[{idle}]"],
            steps=1,
            prompts=[prompt],
            completions=[completion],
        )
    # routed, but not where the completion is predicted (the prompt's last position): L1 is
    # the last layer, so no other position's expert output reaches the completion's loss
    away = sorted(routed - per_position[len(prompt) - 1])
    assert away
    with pytest.raises(PatchError, match="no completion's loss reached"):
        fit(
            moe,
            [f"L1.moe.experts.down[{away[0]}]"],
            steps=1,
            prompts=[prompt],
            completions=[completion],
        )


def test_fit_lowrank_refuses_part_of_an_experts_matrix(moe: Lab) -> None:
    with pytest.raises(PatchError, match="whole expert matrices"):
        fit(moe, ["L1.moe.experts.down[3, 1]"], steps=1)
