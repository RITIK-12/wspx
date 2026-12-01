"""The compile step is exact (§8, S1), checked on tiny random-init models built from real configs.

These architectures are regression fixtures, not a list of supported models: any
PyTorch model compiles the same way. For each one, every tensor must be exercised and
get exactly one structural key; ``L{i}`` must be the layer stack's i-th child; the
layer count must match the config; and every short name kept from the traced graph
must land inside the layer it names. No downloads are needed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

transformers = pytest.importorskip("transformers")

from wspx.lab.ir.capture import build_ir  # noqa: E402

pytestmark = pytest.mark.slow

C = {"vocab_size": 128, "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}


def lm(config: Callable[[], Any]) -> Callable[[], Any]:
    return lambda: transformers.AutoModelForCausalLM.from_config(config())


T = transformers
LLMS: dict[str, tuple[Callable[[], Any], list[str]]] = {
    "llama": (
        lm(lambda: T.LlamaConfig(**C, intermediate_size=96, num_key_value_heads=2, head_dim=16)),
        [
            "L0.attn.q",
            "L0.attn.k",
            "L0.attn.v",
            "L0.attn.o",
            "L1.mlp.gate",
            "L1.mlp.up",
            "L1.mlp.down",
        ],
    ),
    "qwen3": (
        lm(lambda: T.Qwen3Config(**C, intermediate_size=96, num_key_value_heads=2, head_dim=16)),
        ["L0.attn.q_norm", "L0.attn.k_norm", "L1.mlp.down"],
    ),
    "qwen3_moe": (
        lm(
            lambda: T.Qwen3MoeConfig(
                **C,
                intermediate_size=96,
                moe_intermediate_size=32,
                num_experts=64,
                num_experts_per_tok=2,
                num_key_value_heads=2,
                head_dim=16,
            )
        ),
        ["L0.moe.router", "L0.moe.experts.gate", "L0.moe.experts.up", "L1.moe.experts.down"],
    ),
    "qwen3_5": (
        lm(
            lambda: T.Qwen3_5TextConfig(
                **C,
                intermediate_size=96,
                num_key_value_heads=2,
                head_dim=16,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                layer_types=["linear_attention", "full_attention"],
            )
        ),
        ["L0.ssm.out", "L1.attn.q", "L1.mlp.down"],
    ),
    "gemma3": (
        lm(
            lambda: T.Gemma3TextConfig(
                **C, intermediate_size=96, num_key_value_heads=2, head_dim=16, sliding_window=8
            )
        ),
        ["L0.attn.post_norm", "L0.mlp.post_norm", "L1.attn.q_norm"],
    ),
    "gemma4": (
        lm(
            lambda: T.Gemma4TextConfig(
                **C, intermediate_size=96, num_key_value_heads=2, head_dim=16
            )
        ),
        ["L0.attn.q", "L0.attn.o", "L0.attn.post_norm", "L1.mlp.gate", "L1.mlp.down"],
    ),
    "mistral": (
        lm(lambda: T.MistralConfig(**C, intermediate_size=96, num_key_value_heads=2, head_dim=16)),
        ["L1.mlp.gate"],
    ),
    "mixtral": (
        lm(
            lambda: T.MixtralConfig(
                **C,
                intermediate_size=96,
                num_local_experts=4,
                num_experts_per_tok=2,
                num_key_value_heads=2,
                head_dim=16,
            )
        ),
        ["L0.moe.router", "L1.moe.experts.down"],
    ),
    "phi3": (
        lm(lambda: T.Phi3Config(**C, intermediate_size=96, num_key_value_heads=4, pad_token_id=0)),
        ["L0.attn.qkv", "L0.attn.q", "L0.mlp.gate_up", "L0.mlp.gate", "L0.mlp.up"],
    ),
    "olmo2": (
        lm(lambda: T.Olmo2Config(**C, intermediate_size=96, num_key_value_heads=2)),
        ["L0.attn.q_norm", "L1.mlp.down"],
    ),
    "gpt_oss": (
        lm(
            lambda: T.GptOssConfig(
                **C,
                intermediate_size=32,
                num_local_experts=4,
                num_experts_per_tok=2,
                num_key_value_heads=2,
                head_dim=16,
                sliding_window=8,
            )
        ),
        ["L0.attn.sinks", "L0.moe.router.bias", "L0.moe.experts.gate", "L0.moe.experts.down.bias"],
    ),
    "deepseek_v3": (
        lm(
            lambda: T.DeepseekV3Config(
                **C,
                intermediate_size=96,
                moe_intermediate_size=32,
                n_routed_experts=8,
                n_shared_experts=1,
                num_experts_per_tok=2,
                n_group=2,
                topk_group=1,
                first_k_dense_replace=1,
                num_key_value_heads=4,
                q_lora_rank=32,
                kv_lora_rank=16,
                qk_rope_head_dim=8,
                qk_nope_head_dim=8,
                v_head_dim=16,
            )
        ),
        ["L0.attn.q", "L0.attn.kv", "L0.mlp.down", "L1.moe.router", "L1.moe.shared.down"],
    ),
    "gpt2": (
        lm(lambda: T.GPT2Config(vocab_size=128, n_embd=64, n_layer=2, n_head=4, n_positions=64)),
        ["pos_embed", "L0.attn.qkv", "L0.attn.q.bias", "L1.mlp.up", "L1.mlp.down"],
    ),
    "falcon": (
        lm(
            lambda: T.FalconConfig(
                vocab_size=128,
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                new_decoder_architecture=False,
                multi_query=True,
                parallel_attn=True,
            )
        ),
        ["L0.attn.qkv", "L0.attn.o", "L0.mlp.up", "L0.mlp.down"],
    ),
    "jamba": (
        lm(
            lambda: T.JambaConfig(
                **C,
                intermediate_size=96,
                num_key_value_heads=2,
                num_experts=4,
                num_experts_per_tok=2,
                expert_layer_period=2,
                expert_layer_offset=1,
                attn_layer_period=2,
                attn_layer_offset=1,
                mamba_d_state=8,
                mamba_d_conv=4,
                mamba_expand=2,
                use_mamba_kernels=False,
            )
        ),
        ["L0.ssm.out", "L1.attn.o", "L1.moe.router"],
    ),
    "bamba": (
        lm(
            lambda: T.BambaConfig(
                **C,
                intermediate_size=96,
                num_key_value_heads=2,
                attn_layer_indices=[1],
                mamba_n_heads=4,
                mamba_d_head=32,
                mamba_d_state=8,
                mamba_n_groups=1,
                mamba_chunk_size=8,
            )
        ),
        ["L0.ssm.out", "L1.attn.o"],
    ),
    "mamba": (
        lm(
            lambda: T.MambaConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2, state_size=4)
        ),
        ["L0.ssm.in", "L0.ssm.out", "L1.ssm.out"],
    ),
}

VISION: dict[str, tuple[Callable[[], Any], list[str]]] = {
    "vit": (
        lambda: T.ViTForImageClassification(
            T.ViTConfig(
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=64,
                image_size=16,
                patch_size=8,
                num_labels=5,
            )
        ),
        ["L0.attn.q", "L1.mlp.down", "unembed"],
    ),
    "resnet": (
        lambda: T.ResNetForImageClassification(
            T.ResNetConfig(
                embedding_size=8,
                hidden_sizes=[8, 16],
                depths=[1, 1],
                layer_type="basic",
                num_labels=5,
            )
        ),
        ["L0.conv.conv1", "L0.conv.conv2", "L1.shortcut.proj", "unembed"],
    ),
}


RESIDUAL_ADDS = {
    "llama": ["self_attn", "mlp"],
    "gpt2": ["attn", "mlp"],
    "falcon": ["self_attention", "mlp"],  # parallel: both branches add to one stream
    "gemma3": ["post_attention_layernorm", "post_feedforward_layernorm"],
    "mamba": ["mixer"],
}
"""Sublayers whose output a layer adds back to its stream, as the op graph shows it."""


def _check(model: Any, expected: list[str], *, lm: bool, arch: str = "") -> None:
    torch.manual_seed(0)
    ir = build_ir(model.eval())
    assert ir.unexercised == [], ir.render_info()
    stack = ir.structure["stack"]
    assert stack is not None, ir.render_info()

    # One structural key per tensor, all distinct, each pointing where it says.
    keyed = [r for r in ir.roles if r.address == ir.key_of(r.param)]
    assert sorted(r.param for r in keyed) == sorted(ir.params)
    assert len({r.address for r in keyed}) == len(keyed)
    prefix = f"{stack['path']}." if stack["path"] else ""
    for role in keyed:
        if role.block is not None:
            child = stack["children"][role.block]
            assert role.param.startswith(f"{prefix}{child}."), (role.address, role.param)
            assert role.address == f"L{role.block}" or role.address.startswith(f"L{role.block}.")
    # Short names from the traced graph survive only inside their own layer.
    layer_of = ir.structure["layer_of"]
    for role in ir.roles:
        if role.block is not None and role.address != ir.key_of(role.param):
            assert layer_of.get(role.param) == role.block, (role.address, role.param)

    addresses = {r.address for r in ir.roles}
    missing = [a for a in expected if a not in addresses]
    assert not missing, (missing, sorted(addresses))
    for address in expected:
        assert ir.resolve(address)
    if lm:
        for variant in stack["variants"]:
            adds = [b["name"] for b in variant["blocks"] if b["adds"]]
            assert adds, variant["blocks"]
            if arch in RESIDUAL_ADDS:
                assert adds == RESIDUAL_ADDS[arch]
        text = model.config.get_text_config()
        assert stack["size"] == text.num_hidden_layers
        assert stack["runs"] == [1] * stack["size"]
        assert set(ir.graphs) == {"prefill", "decode"}
        assert ir.num_blocks == stack["size"]
        assert ir.semantics.embed is not None
        assert ir.semantics.unembed is not None
        assert ir.resolve("embed")
        assert ir.resolve("unembed")


@pytest.mark.parametrize("arch", sorted(LLMS))
def test_language_models(arch: str) -> None:
    factory, expected = LLMS[arch]
    _check(factory(), expected, lm=True, arch=arch)


@pytest.mark.parametrize("arch", sorted(VISION))
def test_vision_models(arch: str) -> None:
    factory, expected = VISION[arch]
    _check(factory(), expected, lm=False)


def test_all_experts_exercised_with_more_experts_than_slots() -> None:
    """128 experts, 32 tokens × top-2 = 64 slots per pass: forced routing must still cover all."""
    model = T.AutoModelForCausalLM.from_config(
        T.Qwen3MoeConfig(
            **{**C, "num_hidden_layers": 1},
            intermediate_size=96,
            moe_intermediate_size=16,
            num_experts=128,
            num_experts_per_tok=2,
            num_key_value_heads=2,
            head_dim=16,
        )
    )
    ir = build_ir(model.eval())
    experts = ir.coverage["model.layers.0.mlp.experts.gate_up_proj"]
    assert (experts.rows_seen, experts.rows_total) == (128, 128)
    assert ir.capture["passes"] >= 3


def _tiny_inkling() -> Any:
    """Inkling-2-Mini's layout at toy width: 24 layers, 6-17 looped three times, 8 experts."""
    local = [i for i in range(24) if i % 6 != 5]
    text = {
        "model_type": "inkling2_loop_text",
        "vocab_size": 256,
        "unpadded_vocab_size": 250,
        "hidden_size": 64,
        "num_hidden_layers": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 24,  # 4 heads × 24 ≠ width 64, as in the real model (24 × 128 vs 2304)
        "swa_head_dim": 24,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "d_rel": 4,
        "local_layer_ids": local,
        "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "intermediate_size": 32,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 8},
    }
    vision = {
        "model_type": "inkling2_vision",
        "text_hidden_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "projection_hidden_dim": 64,
        "posemb_grid_size": 4,
    }
    config = T.AutoConfig.for_model("inkling2_loop", text_config=text, vision_config=vision)
    torch.manual_seed(0)
    return T.AutoModelForImageTextToText.from_config(config).eval()


@pytest.fixture(scope="module")
def inkling() -> Any:
    return _tiny_inkling()


def test_a_looped_transformer_compiles_to_its_physical_layers(inkling: Any) -> None:
    """Inkling-2-Mini (seen live): 24 layers whose middle 12 run three times, attention
    residuals every 6 layers and a short convolution inside each attention. The traced
    graph read 96 blocks; the module tree and the call log give 24 layers and the loop."""
    model = inkling
    ir = build_ir(model)
    stack = ir.structure["stack"]
    assert (stack["path"], stack["size"]) == ("model.language_model.layers", 24)
    assert stack["runs"] == [1] * 6 + [3] * 12 + [1] * 6
    assert stack["segments"] == [[0, 5, 1], [6, 17, 3], [18, 23, 1]]
    assert stack["calls"] == 48
    # layer 0, sliding, full attention, looped sliding, looped full
    assert [v["layers"][0] for v in stack["variants"]] == [0, 1, 5, 6, 11]
    assert ir.key_of("model.language_model.layers.9.self_attn.o_proj.linear.weight") == (
        "L9.self_attn.o_proj.linear"
    )
    experts = ir.primary_role("model.language_model.layers.9.mlp.experts.down_proj")
    assert experts is not None
    assert (experts.kind, experts.experts) == ("expert", 8)
    router = ir.primary_role("model.language_model.layers.9.mlp.gate.weight")
    assert router is not None
    assert router.kind == "router"
    assert ir.structure["final_norm"] == "model.language_model.norm"
    # Seen live: the traced names are off on Inkling, and `final_norm` came only from them
    assert [t.param for t in ir.resolve("final_norm")] == ["model.language_model.norm.weight"]
    assert "final_norm (model.language_model.norm.weight, " in ir.render_info()
    assert ir.semantics.unembed == "lm_head.weight"
    # Seen live: the loop gates' projections, model-width but fed to tanh, were "writers"
    # and topped every writer ranking. The op graph shows where their output goes.
    layer = "model.language_model.layers.9"
    kind = {n: r.kind for n in ir.params if (r := ir.primary_role(n)) is not None}
    assert kind[f"{layer}.q_message_gate.forget_gate_proj.weight"] == "gate"
    assert kind[f"{layer}.mlp_message_gate.message_gate_proj.weight"] == "gate"
    assert kind[f"{layer}.self_attn.o_proj.linear.weight"] == "writer"
    assert kind[f"{layer}.self_attn.o_proj.gate_proj.weight"] == "reader"
    assert "gate = model-width output that only passes through sigmoid" in ir.render_info()
    # The UI's layer diagram: each layer type's sublayers in the order they run, from the op
    # graph. Short convolutions whose weights are used without calling their module still
    # land right after the block they follow.
    looped = next(v for v in stack["variants"] if 9 in v["layers"])
    blocks = {b["name"]: b for b in looped["blocks"]}
    names = [b["name"] for b in looped["blocks"]]
    assert names.index("self_attn") < names.index("post_attention_convolution") < names.index("mlp")
    assert names.index("mlp") < names.index("post_mlp_convolution")
    assert "attends" in blocks["self_attn"]["flags"]
    assert blocks["mlp"]["flags"] == ["routes"]
    assert blocks["mlp"]["writes"]
    assert blocks["q_message_gate"]["flags"] == ["gates"]
    assert blocks["input_layernorm"]["flags"] == ["norms"]
    # Residual adds, from the data flow: each mixer and the short convolution after it.
    assert [b["name"] for b in looped["blocks"] if b["adds"]] == [
        "self_attn",
        "post_attention_convolution",
        "mlp",
        "post_mlp_convolution",
    ]
    assert sum(len(b["tensors"]) for b in looped["blocks"]) == len(looped["tensors"])
    info = ir.render_info()
    assert "L6-17 run 3 times with the same weights" in info
    assert "24 layers, L0-L23" in info
    # The traced graph's short names named the wrong layers here, so none survive.
    assert all(r.address == ir.key_of(r.param) or r.block is None for r in ir.roles)


def test_probes_see_every_pass_of_a_loop(inkling: Any, tmp_path: Any) -> None:
    """Seen live on Inkling-2-Mini: trace showed 24 rows for 48 layer calls (pass 1 of the
    loop only), routes for L0-5 only and from the wrong token, activations rejected
    ``L6@2`` and contrast read ``layer 30`` as out of range with no way to pick a pass."""
    from wspx.errors import WspxError
    from wspx.lab.sdk import open_lab

    (tmp_path / "work").mkdir()
    lab = open_lab(inkling, store=tmp_path / "store", workdir=tmp_path / "work")
    prompt = [3, 9, 27, 81, 5]

    fwd = lab.trace(prompt, top=2)
    calls = fwd.data["calls"]
    assert len(calls) == 48
    assert calls[:7] == ["L0", "L1", "L2", "L3", "L4", "L5", "L6@1"]
    assert calls[18:20] == ["L6@2", "L7@2"]
    assert calls[-7] == "L17@3"
    assert "48 layer calls" in fwd.summary
    routes = fwd.data["routes"]
    assert set(routes) == set(calls)  # every layer call, looped passes included
    assert all(len(experts) == 2 for experts in routes.values())  # top-2 of 8, last token
    lines = {line.split()[0]: line for line in fwd.summary.splitlines() if line.startswith("L")}
    assert "·" in lines["L9@3"]
    writers = [address for address, _ in fwd.data["writers"]]
    assert writers
    assert not any("message_gate" in w for w in writers)

    lab.edit.scale("L8.self_attn.o_proj.linear[:, 3]", factor=0.5)
    diff = lab.trace(prompt, vs="base")
    assert diff.data["first_divergence"] == "L8@1"
    assert "L5:0 " in diff.summary  # exactly unchanged before the edit
    assert "L8@3:" in diff.summary

    one = lab.activations([prompt], scope="L9@2.self_attn.o_proj.linear", top=3)
    every = lab.activations([prompt], scope="L9.self_attn.o_proj.linear", top=3)
    assert "pass 2" in one.result.expression
    assert "averaged over every pass" in every.result.expression
    assert [h.score for h in one.result.hits] != [h.score for h in every.result.hits]
    missing = lab.activations([prompt], scope="L2@2.self_attn.o_proj.linear", top=3)
    assert missing.result.hits == []
    assert "no pass 2" in " ".join(missing.result.skipped)

    d = lab.contrast(
        [prompt, [4, 9, 27, 81, 5]], [[7, 7, 7, 1, 2], [8, 8, 8, 1, 2]], name="loop", layer="L9@3"
    )
    assert d.direction.provenance.startswith("contrast.L9@3-")
    with pytest.raises(WspxError, match="pick its pass with L<n>@<k>"):
        lab.contrast([prompt], [[7, 7, 7, 1, 2]], name="far", layer=30)
    with pytest.raises(WspxError, match="pass 4 does not exist"):
        lab.contrast([prompt], [[7, 7, 7, 1, 2]], name="far", layer="L9@4")


def test_what_a_driver_found_on_inkling_at_dev13(
    inkling: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seen live on Inkling-2-Mini (Fable, dev13): arch said the loop's message gates run 3×
    (they run on passes 2 and 3 only); activations called a gate's first call "pass 1" and
    could not rank expert tensors; the last logit-lens row was read as the model's prediction;
    grep counted 7,187 "tensors" in a model of 1091; sliding layers' query vectors were
    "vector" and full layers' "reader"; arch's long config line pushed out what followed."""
    import re

    from wspx.lab import analysis
    from wspx.lab.sdk import open_lab

    (tmp_path / "work").mkdir()
    lab = open_lab(inkling, store=tmp_path / "store", workdir=tmp_path / "work")
    ir = lab.ir
    prompt = [3, 9, 27, 81, 5]
    layer = "model.language_model.layers.9."

    gate = f"{layer}q_message_gate.down_proj.weight"
    assert ir.passes_of(gate) == [2, 3]
    assert (ir.runs_of(gate), ir.layer_runs_of(gate)) == (2, 3)
    assert ir.passes_of(f"{layer}self_attn.q_proj.linear.weight") == [1, 2, 3]
    assert len(ir.structure["passes"]) == 144  # 12 gate tensors in each of L6-17
    assert "runs 2×" in lab.arch("L9.q_message_gate.down_proj").summary
    bare = lab.arch().summary
    assert "144 tensors run on pass(es) 2, 3 only" in bare
    assert bare.splitlines()[-1].startswith("config: ")  # last, and capped
    assert len(bare.splitlines()[-1]) <= 1500

    first = lab.activations([prompt], scope="L9@1.q_message_gate.down_proj", top=3)
    assert first.result.hits == []
    assert "runs on pass(es) 2, 3 of its layer; no pass 1" in " ".join(first.result.skipped)
    assert lab.activations([prompt], scope="L9@2.q_message_gate.down_proj", top=3).result.hits

    experts = lab.activations([prompt], scope="L9.mlp.experts.down_proj", top=5)
    best = experts.result.hits[0]
    assert re.fullmatch(r"L9\.mlp\.experts\.down_proj\[\d, :, \d+\]", best.address)
    assert best.expert is not None
    assert "a token was routed to" in experts.result.expression
    # Seen live (dev14): a ranking that keeps 4,096 of 78,336 read "4,096 of 78,336 matched"
    from wspx.lab import session as session_module

    monkeypatch.setattr(session_module, "EXPERT_UNITS_KEPT", 10)
    capped = lab.activations([prompt], scope="L9.mlp.experts.down_proj", top=5).summary
    assert re.search(r"top 5 of [\d,]+ cols ranked by mean \|activation\|", capped)
    assert "(the result set keeps the best 10)" in capped
    assert "matched" not in capped
    assert "only experts a token was routed to count" in capped

    monkeypatch.setattr(analysis, "LENS_KL", 0.0)
    traced = lab.trace(prompt, top=2)
    assert any(line.startswith("output ") for line in traced.summary.splitlines())
    assert "is not the model's prediction" in traced.summary
    assert "final_input.query act there" in traced.summary

    ranked = lab.grep("norm > 0", scope="L9.mlp.experts.*", axis="tensor", top=3)
    assert "16 tensors and experts" in ranked.summary  # 2 tensors × 8 experts
    assert "2 tensors in the scope; each expert" in ranked.summary
    assert "16 ranked, top 3 shown" in lab.handles.table()

    assert ir.primary_role(f"{layer}attention_input.query").kind == "reader"
    assert ir.primary_role("model.language_model.final_input.query").kind == "reader"
    assert ir.primary_role("model.language_model.layers.5.attention_input.query").kind == "reader"


def test_expert_inputs_are_what_each_expert_was_routed(inkling: Any) -> None:
    """activations' per-expert inputs, against the experts module's own input and routing."""
    from wspx.lab.probe import expert_inputs

    model = inkling.eval()
    ir = build_ir(model)
    up = "model.language_model.layers.9.mlp.experts.gate_up_proj"
    module = model.get_submodule(ir.params[up].module)
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    hook = module.register_forward_pre_hook(
        lambda _m, args: calls.append((args[0].detach().clone(), args[1].detach().clone()))
    )
    try:
        with torch.no_grad(), expert_inputs(model, ir, [up], only=2) as got:
            model(input_ids=torch.tensor([[3, 9, 27, 81, 5, 7]]))
    finally:
        hook.remove()
    hidden, routed = calls[1]  # pass 2 of L9
    n = ir.params[up].shape[0]
    want = torch.zeros(n, hidden.shape[-1])
    count = torch.zeros(n)
    for token, experts in zip(hidden.reshape(-1, hidden.shape[-1]), routed, strict=True):
        for e in experts.tolist():
            if e < n:
                want[e] += token.abs().float()
                count[e] += 1
    assert torch.equal(got.counts[up].cpu(), count)
    assert torch.allclose(got.sums[up].cpu(), want, atol=1e-4)


def test_expert_writes_add_up_to_the_experts_output(inkling: Any, tmp_path: Any) -> None:
    """Seen live on Inkling (Haiku, dev14): every "top writers" list (trace, diff trace,
    contrast) left out the experts, which do all of the model's MLP writing. What the capture
    says each routed expert fed its down projection at the last token, times its routing
    weight, must add up to the experts module's own output there, on every pass."""
    from wspx.lab.probe import expert_writers, expert_writes
    from wspx.lab.sdk import open_lab

    model = inkling.eval()
    ir = build_ir(model)
    down = "model.language_model.layers.9.mlp.experts.down_proj"
    assert down in expert_writers(ir)
    assert "model.language_model.layers.9.mlp.experts.gate_up_proj" not in expert_writers(ir)
    module = model.get_submodule(ir.params[down].module)
    outputs: list[torch.Tensor] = []
    hook = module.register_forward_hook(lambda _m, _a, out: outputs.append(out.detach().clone()))
    try:
        with torch.no_grad(), expert_writes(model, ir) as got:
            model(input_ids=torch.tensor([[3, 9, 27, 81, 5, 7]]))
    finally:
        hook.remove()
    calls = got.calls[down]
    assert len(calls) == len(outputs) == 3  # L9 runs three times
    weight = model.get_parameter(down).detach().float()
    for experts, out in zip(calls, outputs, strict=True):
        assert experts  # the last token was routed to some experts
        total = sum(w * (weight[e] @ a) for e, (a, w) in experts.items())
        assert torch.allclose(total, out.reshape(-1, out.shape[-1])[-1].float(), atol=1e-5)

    # in this random model attention writes most; quiet it so the experts lead
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("self_attn.o_proj.linear.weight"):
                param.mul_(0.01)
    (tmp_path / "work").mkdir()
    lab = open_lab(model, store=tmp_path / "store", workdir=tmp_path / "work")
    writers = [a for a, _ in lab.trace([3, 9, 27, 81, 5], top=5).data["writers"]]
    assert any(".mlp.experts.down_proj[" in a and a.endswith(" @2") for a in writers)
    d = lab.contrast([[3, 9, 27]], [[81, 5, 7]], name="d")
    assert d.handle.startswith("dir:d(")
    ranked = str(d.writers)
    assert "tensors and experts" in ranked or ".mlp.experts.down_proj[" in ranked
    assert "d-writers" in ranked

    # an edited expert writes differently on the same input: L9's first pass reads what it
    # read at base, and its writes move by exactly the edit
    from wspx.lab import analysis

    lab.edit.scale("L9.mlp.experts.down_proj", factor=1.5)
    ids = torch.tensor([[3, 9, 27, 81, 5]])
    with torch.no_grad():
        with expert_writes(lab.model, lab.ir) as here:
            analysis.forward(lab.model, lab.ir, ids, torch.ones_like(ids))
        n_here = analysis._write_norms(lab.model, lab.ir, [], here)
        with lab.at_base(), expert_writes(lab.model, lab.ir) as there:
            analysis.forward(lab.model, lab.ir, ids, torch.ones_like(ids))
            n_there = analysis._write_norms(lab.model, lab.ir, [], there)
    moved = dict(analysis._moved_expert_units(lab.ir, here, there, n_here, n_there, top=500))
    e, (a, w) = next(iter(here.calls[down][0].items()))
    j = int((w * a * n_here[(down, e)]).abs().argmax())
    write = float(w * a[j] * n_here[(down, e)][j])
    assert moved[f"L9.mlp.experts.down_proj[{e}, :, {j}] @1"] == pytest.approx(write / 3, rel=1e-4)
    shown = lab.trace([3, 9, 27, 81, 5], vs="base", top=5).summary
    assert "most-moved units (what each writes at the last token" in shown


def test_what_fable_found_on_inkling_at_0_1_0(inkling: Any, tmp_path: Any) -> None:
    """Seen live (Fable on Inkling, 0.1.0): project_out on an expert tensor read the stream as
    its 1152-wide input, whole tensor or one expert; cols=@rN of expert hits would have taken
    column j of every expert; bake_steer's hint named L11.mlp.down; the diff trace did not
    name the edited unit; contrast's count hid which writers it ranked; show grid printed
    nothing."""
    from wspx.lab.sdk import open_lab
    from wspx.tools.dispatch import call

    (tmp_path / "work").mkdir()
    lab = open_lab(inkling, store=tmp_path / "store", workdir=tmp_path / "work")
    down = "model.language_model.layers.10.mlp.experts.down_proj"
    assert lab.ir.expert_writes_stream(down)
    assert not lab.ir.expert_writes_stream(
        "model.language_model.layers.10.mlp.experts.gate_up_proj"
    )
    d = lab.contrast([[3, 9, 27], [5, 7, 11]], [[81, 5, 7], [2, 4, 6]], name="d", layer=11)
    assert "ranked over: " in d.summary
    assert "L*.mlp.experts.down_proj (24 tensors" in d.summary
    ranked = d.writers.result  # type: ignore[union-attr]
    assert ranked.is_ranking
    assert len(ranked.hits) == min(4096, ranked.candidates)

    w = lab.model.get_parameter(down)
    v = lab.direction("dir:d")
    v = (v / v.norm()).to(w.device)
    before = w.detach().float().clone()
    one = call(
        lab,
        "edit",
        {
            "op": "project_out",
            "args": {
                "direction": "dir:d",
                "targets": "L10.mlp.experts.down_proj[2]",
                "strength": 1.0,
            },
        },
    )
    assert one.ok, one.summary
    after = w.detach().float()
    assert (v @ after[2]).abs().max() < 1e-4  # expert 2 no longer writes along d
    assert torch.equal(after[3], before[3])  # the others are untouched
    call(lab, "vcs", {"action": "discard"})

    every = call(
        lab,
        "edit",
        {
            "op": "project_out",
            "args": {"direction": "dir:d", "targets": "L10.mlp.experts.down_proj", "strength": 1.0},
        },
    )
    assert every.ok, every.summary
    assert (v @ w.detach().float()).abs().max() < 1e-4  # every expert
    call(lab, "vcs", {"action": "discard"})

    hits = lab.grep("abs(cos(dir:d))", scope="L10.mlp.experts.down_proj", top=3)
    picked = {(h.expert, h.unit) for h in hits.result.hits[:3]}
    narrowed = call(
        lab,
        "edit",
        {
            "op": "project_out",
            "args": {
                "direction": "dir:d",
                "targets": "L10.mlp.experts.down_proj",
                "cols": hits.handle,
                "strength": 1.0,
            },
        },
    )
    assert narrowed.ok, narrowed.summary
    changed = (w.detach().float() != before).any(dim=1).nonzero().tolist()  # (expert, col)
    assert {tuple(x) for x in changed} == picked  # those experts' columns, nothing else

    shown = lab.trace([3, 9, 27, 81, 5], vs="base", top=5).summary
    assert "edited units (their weights differ)" in shown
    edited = next(line for line in shown.splitlines() if line.startswith("edited units"))
    assert "L10.mlp.experts.down_proj[" in edited
    call(lab, "vcs", {"action": "discard"})

    refused = call(
        lab, "edit", {"op": "bake_steer", "args": {"direction": "dir:d", "scale": 0.5, "at": 11}}
    )
    assert not refused.ok
    assert "L11.mlp.down " not in refused.summary
    assert "L11.self_attn.o_proj.linear" in refused.summary

    grid = lab.show("L11.mlp.experts.down_proj[3]", grid=8)
    assert "map: " in str(grid)


def test_what_fable_found_on_inkling_at_0_1_1(inkling: Any, tmp_path: Any) -> None:
    """Seen live (Fable on Inkling, 0.1.1): orthogonalize crashed on an expert tensor and the
    merge overlap took most of a minute; activations ranked every expert when the scope named
    one; contrast printed a -0.44 writer as +0.44; checks compared all 128 experts for a
    one-column edit; diff listed experts and columns apart, with rank n/a."""
    from wspx.lab.sdk import open_lab
    from wspx.tools.dispatch import call

    (tmp_path / "work").mkdir()
    lab = open_lab(inkling, store=tmp_path / "store", workdir=tmp_path / "work")

    def vcs(**args: Any) -> str:
        out = call(lab, "vcs", args)
        assert out.ok, out.summary
        return out.summary

    prompt = [3, 9, 27, 81, 5]
    one = lab.activations([prompt], scope="L9.mlp.experts.down_proj[2]", top=50)
    assert {h.expert for h in one.result.hits} <= {2}
    cols = lab.activations([prompt], scope="L9.self_attn.o_proj.linear[:, 4:8]", top=50)
    assert {h.unit for h in cols.result.hits} <= {4, 5, 6, 7}

    d = lab.contrast(
        [[3, 9, 27], [5, 7, 11], [2, 4, 6]], [[81, 5, 7], [2, 8, 9], [1, 1, 3]], name="d", layer=11
    )
    assert "shown with its sign" in d.summary
    signed = lab.grep("cos(dir:d)", scope=d.writers.result.scope, keep=50000)  # type: ignore[union-attr]
    truth = {(h.param, h.expert, h.unit): h.score for h in signed.result.hits}
    for h in d.writers.hits:  # type: ignore[union-attr]
        assert h.score == pytest.approx(truth[(h.param, h.expert, h.unit)], abs=1e-4)

    vcs(action="branch", name="ours")
    halved = call(
        lab,
        "edit",
        {"op": "scale", "args": {"targets": "L10.mlp.experts.down_proj[3]", "factor": 0.5}},
    )
    # judged per expert: half of expert 3, not 1/16 of 8 experts (a number, not a warning)
    assert "relative norm change 0.5" in halved.summary
    call(
        lab,
        "edit",
        {"op": "scale", "args": {"targets": "L10.mlp.experts.down_proj[2, :, 1]", "factor": 0.9}},
    )
    call(
        lab,
        "edit",
        {"op": "scale", "args": {"targets": "L10.mlp.experts.down_proj[5, :, 3]", "factor": 0.9}},
    )
    vcs(action="commit", message="ours", force=True)
    shown = vcs(action="diff", a="base", b="HEAD")
    assert "rank" in shown
    assert "per expert" in shown
    vcs(action="checkout", rev="base")
    vcs(action="branch", name="theirs")
    call(
        lab,
        "edit",
        {"op": "scale", "args": {"targets": "L10.mlp.experts.down_proj[2, :, 1]", "factor": 1.2}},
    )
    vcs(action="commit", message="theirs", force=True)
    two = vcs(action="diff", a="base", b="HEAD")
    assert "L10.mlp.experts.down_proj" in two
    assert "[2, :, 1]" in two
    tip = lab.repo.resolve("ours")
    for strategy in ("orthogonalize", "ties"):
        vcs(action="branch", name=f"try-{strategy}", rev=tip)
        merged = call(
            lab,
            "vcs",
            {
                "action": "merge",
                "name": "theirs",
                "strategies": {"L10.mlp.experts.down_proj": strategy},
            },
        )
        assert merged.ok, merged.summary
        assert f"L10.mlp.experts.down_proj: {strategy}" in merged.summary
        assert "(merge of " in vcs(action="log", n=1)
