from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from wspx.errors import GrepError  # noqa: E402
from wspx.lab import analysis, results  # noqa: E402
from wspx.lab.grep import Environment, grep, parse, ranking_key  # noqa: E402
from wspx.lab.index import ModelIndex, build_index  # noqa: E402
from wspx.lab.ir.capture import build_ir  # noqa: E402
from wspx.lab.ir.model_ir import ModelIR  # noqa: E402
from wspx.lab.probe import Probe  # noqa: E402
from wspx.lab.text import Text  # noqa: E402


@pytest.fixture(scope="module")
def llama() -> tuple[torch.nn.Module, ModelIR]:
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=96,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    return model, build_ir(model)


def env_for(model: torch.nn.Module, ir: ModelIR, **kw: object) -> Environment:
    return Environment(ir, dict(model.named_parameters()), **kw)  # type: ignore[arg-type]


class TestParser:
    def test_precedence(self) -> None:
        tree = parse('writes(" Wait") > 0.3 and not nan or absmax > 1e3')
        assert type(tree).__name__ == "Binary"
        assert tree.op == "or"  # type: ignore[union-attr]

    def test_ranking_key(self) -> None:
        key = ranking_key(parse("colnorm > 4σ"))
        assert getattr(key, "name", None) == "colnorm"

    @pytest.mark.parametrize("text", ["", "norm >", "foo > 1", "writes()", "norm > > 1", "(norm"])
    def test_errors(self, text: str) -> None:
        with pytest.raises(GrepError):
            parse(text)


class TestGrep:
    def test_writes_with_token_ids_matches_direct_computation(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        res = grep(env_for(model, ir), "writes(5)", ir.resolve("L1.mlp.down"))
        w = model.model.layers[1].mlp.down_proj.weight.detach().float()
        g = model.model.norm.weight.detach().float()
        u = model.lm_head.weight.detach().float()[5]
        cos = ((w * g[:, None]).T @ u) / ((w * g[:, None]).norm(dim=0) * u.norm())
        best = int(cos.argmax())
        assert res.hits[0].address == f"L1.mlp.down_proj[:, {best}]"  # the exact key
        assert res.hits[0].score == pytest.approx(float(cos.max()), rel=1e-5)
        assert res.candidates == 96
        assert res.axis == "col"

    def test_sigma_threshold(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        res = grep(env_for(model, ir), "colnorm > 2σ", ir.resolve("L*.mlp.down"))
        norms = torch.cat(
            [model.model.layers[i].mlp.down_proj.weight.detach().norm(dim=0) for i in range(3)]
        )
        assert len(res.hits) == int((norms > norms.mean() + 2 * norms.std(correction=0)).sum())

    def test_reads_and_axis_and_tensor_scope(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        env = env_for(model, ir)
        assert grep(env, "reads(3)", ir.resolve("L0.attn.k")).axis == "row"
        health = grep(env, "nan or absmax > 1e3", ir.resolve("L*.attn.o"), axis="tensor")
        assert (health.candidates, len(health.hits)) == (3, 0)

    def test_unit_lengths_must_match(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        with pytest.raises(GrepError, match="residual"):
            grep(env_for(model, ir), "writes(5)", ir.resolve("L0.mlp.down"), axis="row")

    def test_result_set_roundtrip(self, llama: tuple, tmp_path: Path) -> None:  # type: ignore[type-arg]
        model, ir = llama
        res = grep(env_for(model, ir), "colnorm", ir.resolve("L*.mlp.down"))
        results.save(res, tmp_path / "r1.parquet", top=5)
        hits = results.load_hits(tmp_path / "r1.parquet")
        assert [h.address for h in hits] == [h.address for h in res.hits[:5]]
        assert len(results.load_hits(tmp_path / "r1.parquet", only_hits=False)) == 288
        view = results.views(res, {p.name: None for p in ir.params.values()})
        assert sum(view["hist"]["counts"]) == 288
        param = hits[0].param
        units = results.indices(hits, param)
        resolved = ir.resolve(
            f"{ir.primary_role(param).address}[:, @r1]",  # type: ignore[union-attr]
            handle_indices=lambda _h, _p: units,
        )
        assert resolved[0].index[1] == units


class _Kernels(torch.nn.Module):
    """A depthwise short convolution (8, 1, 3) and a (3, 4, 8) query tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.tok = torch.nn.Embedding(20, 8)
        self.conv = torch.nn.Conv1d(8, 8, 3, padding=2, groups=8)
        self.query = torch.nn.Parameter(torch.randn(3, 4, 8))
        self.head = torch.nn.Linear(8, 20, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok(ids)
        c = self.conv(x.transpose(1, 2))[..., : ids.shape[1]].transpose(1, 2)
        gate = torch.einsum("qhd,bsd->bsqh", self.query, x).mean((-1, -2)).unsqueeze(-1)
        return self.head(x + c * torch.sigmoid(gate))


@pytest.fixture(scope="module")
def kernels() -> tuple[torch.nn.Module, ModelIR]:
    torch.manual_seed(0)
    model = _Kernels().eval()
    return model, build_ir(model, example_inputs=(torch.randint(0, 20, (2, 5)),))


class TestGrepShapes:
    """Seen live on Inkling-2-Mini: rows of ``message_input.query[0]`` were labelled
    ``query[2]`` (another slice), and a scope of 3-D conv kernels said "scope contains no
    weights" although every tensor existed."""

    def test_labels_keep_every_fixed_index(self, kernels: tuple) -> None:  # type: ignore[type-arg]
        model, ir = kernels
        env = env_for(model, ir)
        rows = grep(env, "norm", ir.resolve("query[0]"), axis="row")
        assert sorted(h.address for h in rows.hits) == [f"query[0, {u}]" for u in range(4)]
        cols = grep(env, "norm", ir.resolve("query[2]"), axis="col")
        assert {h.address for h in cols.hits} == {f"query[2, :, {u}]" for u in range(8)}
        one = grep(env, "norm", ir.resolve("query[1, 3]"), axis="elem")
        assert {h.address for h in one.hits} == {f"query[1, 3, {u}]" for u in range(8)}
        whole = grep(env, "norm", ir.resolve("query[1]"), axis="tensor")
        assert [h.address for h in whole.hits] == ["query[1]"]

    def test_a_kernel_ranks_by_its_leading_index(self, kernels: tuple) -> None:  # type: ignore[type-arg]
        model, ir = kernels
        res = grep(env_for(model, ir), "absmax", ir.resolve("conv"))
        assert (res.axis, res.candidates) == ("row", 8)
        best = int(model.conv.weight.detach().abs().amax(dim=(1, 2)).argmax())
        assert res.hits[0].address == f"conv[{best}]"

    def test_a_scope_with_no_units_says_why(self, kernels: tuple) -> None:  # type: ignore[type-arg]
        model, ir = kernels
        scope = ir.resolve("conv") + ir.resolve("query")
        with pytest.raises(
            GrepError, match=r"all 2 tensor\(s\) in the scope were skipped.*no cols"
        ):
            grep(env_for(model, ir), "norm", scope, axis="col")


class TestIndexAndShow:
    def test_index_roundtrip(self, llama: tuple, tmp_path: Path) -> None:  # type: ignore[type-arg]
        model, ir = llama
        index = build_index(ir, dict(model.named_parameters()))
        index.save(tmp_path)
        again = ModelIndex.load(tmp_path)
        name = "model.layers.0.mlp.down_proj.weight"
        assert again.tensors[name].shape == [64, 96]
        assert len(again.tensors[name].spectrum) == 16
        assert len(again.unit_tokens(name, 7)) == 10

    def test_a_weight_map_keeps_the_aspect_and_the_magnitude(self) -> None:
        w = torch.zeros(300, 100)
        w[:150] = 2.0  # the top half is loud
        m = analysis.magnitude_map(w, 30)
        assert (m["rows"], m["cols"], m["of"]) == (30, 10, [300, 100])
        assert m["cells"][0][0] == pytest.approx(2.0)
        assert m["cells"][-1][-1] == pytest.approx(0.0)
        assert m["max"] == pytest.approx(2.0)
        strip = analysis.magnitude_map(torch.ones(500), 30)
        assert (strip["rows"], strip["cols"]) == (1, 120)
        kernel = analysis.magnitude_map(torch.ones(64, 1, 4), 16)
        assert (kernel["rows"], kernel["of"]) == (16, [64, 4])

    def test_show(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        info = analysis.show(
            ir,
            dict(model.named_parameters()),
            ir.resolve("L1.mlp.down[:, 3]")[0],
            text=Text(None),
            values=4000,
        )
        assert len(info["values"]) == 64  # the column has 64 values; the cap is 2048
        assert info["vocab"]
        assert "norm" in analysis.render_show(info)

    def test_show_says_when_no_token_stands_out(
        self,
        llama: tuple,  # type: ignore[type-arg]
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Seen live: final_input.query "read" tokens at cosines any random vector reaches.
        model, ir = llama
        target = ir.resolve("L1.mlp.down[:, 3]")[0]
        monkeypatch.setattr(analysis, "chance_cos", lambda vocab, width: 2.0)
        info = analysis.show(ir, dict(model.named_parameters()), target, text=Text(None))
        assert "vocab" not in info
        assert "no token stands out" in analysis.render_show(info)

    def test_chance_cos_is_what_random_directions_reach(self) -> None:
        assert analysis.chance_cos(200058, 2304) == pytest.approx(0.1029, abs=1e-3)
        torch.manual_seed(0)
        table, v = torch.randn(5000, 256), torch.randn(256)
        best = float(((table @ v) / (table.norm(dim=1) * v.norm())).max())
        assert abs(best - analysis.chance_cos(5000, 256)) < 0.06

    def test_routed_experts_come_by_router_score(self) -> None:
        # Seen live: seven experts ascending, then an eighth out of place (topk unsorted).
        scores = torch.tensor([[[0.1, 0.9, 0.5]]])
        picked = torch.tensor([[[4, 2, 7]]])
        assert analysis._last_token_experts([scores, picked]) == [2, 7, 4]
        assert analysis._last_token_experts([picked]) == [2, 4, 7]


class TestProbesAndTraces:
    def test_points_match_block_outputs(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        probe = Probe(model, ir)
        ids = torch.tensor([[1, 2, 3, 4]])
        seen: dict[int, torch.Tensor] = {}
        hooks = [
            layer.register_forward_hook(
                lambda _m, _a, out, i=i: seen.__setitem__(
                    i, out[0] if isinstance(out, tuple) else out
                )
            )
            for i, layer in enumerate(model.model.layers)
        ]
        with torch.no_grad(), probe.capture() as cap:
            model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.remove()
        for i in range(3):
            assert torch.equal(cap.points[f"resid.L{i}"], seen[i])

    def test_contrast_finds_planted_direction(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        probe, text = Probe(model, ir), Text(None)
        # the sides share their last token and vary before it: a difference every prompt has
        pos = [[1, i, 2, 10] for i in range(20, 30)]
        neg = [[1, i, 2, 60] for i in range(20, 30)]
        d = analysis.contrast(model, ir, probe, text, pos, neg, name="x", layer=1)
        assert d.provenance == "contrast.L1-resid.n20"
        assert d.separation is not None
        assert d.separation > 1.0
        assert d.held_out is not None
        assert d.held_out[1] == 20
        assert d.held_out[0] >= 18
        assert "held-out separation" in d.describe_separation()

    def test_contrast_separation_is_held_out(self, llama: tuple) -> None:  # type: ignore[type-arg]
        """Seen live: 1-vs-1 contrasts reported huge separations that meant nothing."""
        model, ir = llama
        probe, text = Probe(model, ir), Text(None)
        one = analysis.contrast(model, ir, probe, text, [[1, 9, 2, 10]], [[1, 9, 2, 60]], name="a")
        assert one.separation is None
        assert one.held_out is None
        assert "not measured (1 vs 1 prompts" in one.describe_separation()
        # the same token mix on both sides: in-sample this separates perfectly in a wide
        # residual stream; held out it does not
        gen = torch.Generator().manual_seed(0)
        mixed = torch.randint(10, 90, (12, 4), generator=gen).tolist()
        noise = analysis.contrast(model, ir, probe, text, mixed[:6], mixed[6:], name="n", layer=1)
        assert noise.separation is not None
        assert noise.separation < 1.0

    def test_traces(self, llama: tuple) -> None:  # type: ignore[type-arg]
        model, ir = llama
        probe, text = Probe(model, ir), Text(None)
        fwd = analysis.forward_trace(model, ir, probe, text, [1, 2, 3, 4, 5])
        assert len(fwd.arrays["resid_norm"]) == 3
        assert fwd.arrays["calls"] == ["L0", "L1", "L2"]
        assert "logit lens" in fwd.summary

        @contextlib.contextmanager
        def zero_block_1() -> Iterator[None]:
            w = model.model.layers[1].mlp.down_proj.weight
            saved = w.detach().clone()
            with torch.no_grad():
                w.zero_()
            try:
                yield
            finally:
                with torch.no_grad():
                    w.copy_(saved)

        diff = analysis.diff_trace(model, ir, probe, text, [1, 2, 3, 4, 5], switch=zero_block_1())
        assert diff.data["first_divergence"] == "L1"
        attr = analysis.attribution_trace(
            model, ir, probe, text, [1, 2, 3, 4, 5], [1, 2, 3, 4, 6], top=4
        )
        assert len(attr.data["ranking"]) >= 4
        assert all(p.requires_grad for p in model.parameters())


def test_expert_probes_see_what_each_routed_expert_read_and_wrote() -> None:
    """trace and activations read experts through their per-expert slices: what the capture
    says each routed expert read must be the tokens routed to it, and what each fed its down
    projection at the last token, times its routing weight, must add up to the experts
    module's own output there."""
    from tests.lab.test_fit import tiny_moe
    from wspx.lab.ir.capture import build_ir
    from wspx.lab.probe import expert_inputs, expert_writers, expert_writes

    model = tiny_moe()
    ir = build_ir(model)
    up, down = (f"model.layers.1.mlp.experts.{n}" for n in ("gate_up_proj", "down_proj"))
    assert down in expert_writers(ir)
    assert up not in expert_writers(ir)
    module = model.get_submodule(ir.params[down].module)
    ids = torch.tensor([[3, 9, 27, 81, 5, 7]])
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    outputs: list[torch.Tensor] = []
    hooks = [
        module.register_forward_pre_hook(
            lambda _m, args: seen.append((args[0].detach().clone(), args[1].detach().clone()))
        ),
        module.register_forward_hook(lambda _m, _a, out: outputs.append(out.detach().clone())),
    ]
    try:
        with torch.no_grad(), expert_inputs(model, ir, [up]) as read:
            model(input_ids=ids)
        with torch.no_grad(), expert_writes(model, ir) as wrote:
            model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()
    hidden, routed = seen[0]
    n = ir.params[up].shape[0]
    want, count = torch.zeros(n, hidden.shape[-1]), torch.zeros(n)
    for token, experts in zip(hidden.reshape(-1, hidden.shape[-1]), routed, strict=True):
        for e in experts.tolist():
            want[e] += token.abs().float()
            count[e] += 1
    assert torch.equal(read.counts[up].cpu(), count)
    assert torch.allclose(read.sums[up].cpu(), want, atol=1e-4)
    (experts,) = wrote.calls[down]
    assert experts  # the last token was routed to some experts
    weight = model.get_parameter(down).detach().float()
    total = sum(w * (weight[e] @ a) for e, (a, w) in experts.items())
    assert torch.allclose(
        total, outputs[-1].reshape(-1, outputs[-1].shape[-1])[-1].float(), atol=1e-5
    )
