"""What is tested is what vLLM serves.

Seen live on Inkling-2-Mini: four full evals were identical to their parent's on 400 of 400
items, because vLLM's reload dropped the edits (the vision tower's layer scale, and the
attention's q/r norm scales), while ``check`` measured transformers and reported the change.
Every push is now checked on the canary on vLLM itself, and a test or eval refuses weights
vLLM is not known to serve. A fake worker stands in for vLLM (no GPU here).
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")

from tests.lab.test_engines import PROMPTS, FakeTransport, vllm_lab
from wspx.errors import WspxError
from wspx.lab import analysis
from wspx.lab.engines import item_seed


class DroppingTransport(FakeTransport):
    """vLLM that takes every pushed tensor but those whose names match ``drop``."""

    def __init__(self, worker: Any, drop: str) -> None:
        super().__init__(worker)
        self.drop = drop

    def send(
        self, http: Any, chunks: Iterable[dict[str, torch.Tensor]], *a: Any, **k: Any
    ) -> tuple[int, int]:
        kept = ({n: t for n, t in c.items() if self.drop not in n} for c in chunks)
        return super().send(http, kept, *a, **k)


def test_an_edit_vllm_takes_passes_the_canary_on_vllm_itself(tmp_path: Path) -> None:
    lab, _worker, _transport = vllm_lab(tmp_path, agreement_prompts=2)
    lab.edit.scale("lm_head.weight", factor=8.0)  # sharpens every answer: a clear canary shift
    lab.generate(PROMPTS, max_tokens=2)
    served = lab.engine.served  # type: ignore[attr-defined]
    assert served is not None
    assert served["ok"], served
    assert served["weights"] == lab.engine.weights() != "base"  # type: ignore[attr-defined]
    row = served["canaries"]["text"]
    assert row["staged_kl"] > 0.002
    assert row["served_kl"] >= 0.25 * row["staged_kl"]
    run = lab.test("canary").data["runs"][0]
    assert run["engine"]["served"]["weights"] == run["engine"]["weights"]  # never stale


def test_an_edit_vllm_drops_is_refused_and_check_says_so(tmp_path: Path) -> None:
    """The canary on vLLM itself catches it, where vLLM cannot report its own values."""
    lab, worker, _ = vllm_lab(tmp_path, agreement_prompts=2)
    worker.digests = False
    lab.engine.transport = DroppingTransport(worker, "lm_head")  # type: ignore[attr-defined]
    lab.edit.scale("lm_head.weight", factor=8.0)
    report = lab.check()
    assert any(d.code == "E111" for d in report.diagnostics), report.summary()
    assert "vLLM does not serve these weights" in report.summary()
    with pytest.raises(WspxError, match="does not serve these weights"):
        lab.generate(PROMPTS, max_tokens=2)
    with pytest.raises(WspxError, match="does not serve these weights"):
        lab.complete(PROMPTS, max_tokens=2)  # what a run script's eval calls
    lab.discard()  # back at the base, which vLLM holds: served again
    lab.generate(PROMPTS, max_tokens=2)


def test_an_edit_whose_values_vllm_never_took_fails_the_push(tmp_path: Path) -> None:
    """vLLM's own value of each edited tensor, before and after the push: one it left as it
    was never landed, whatever the canary says (seen live: the q/r norm scales)."""
    lab, worker, _ = vllm_lab(tmp_path, agreement_prompts=0)
    lab.engine.transport = DroppingTransport(worker, "layers.1.mlp.down")  # type: ignore[attr-defined]
    lab.edit.scale("L1.mlp.down", factor=2.0)
    with pytest.raises(
        WspxError, match=r"did not take the edit: its values for .*layers\.1\.mlp\.down"
    ):
        lab.generate(PROMPTS, max_tokens=2)
    lab.discard()
    lab.generate(PROMPTS, max_tokens=2)  # vLLM holds the parent there: fine


def test_an_edit_vllm_took_is_checked_in_its_own_values(tmp_path: Path) -> None:
    lab, _worker, _ = vllm_lab(tmp_path, agreement_prompts=0)
    lab.edit.scale("L1.mlp.down", factor=2.0)
    lab.generate(PROMPTS, max_tokens=2)
    landed = lab.engine.landed  # type: ignore[attr-defined]
    assert landed["checked"] >= 1, landed
    assert landed["missed"] == [], landed


def test_a_push_of_what_vllm_already_holds_is_not_a_dropped_edit() -> None:
    from wspx.lab.engines.vllm import _same_digest

    held = {"sum": 1.0, "abs": 10.0, "numel": 4}
    assert _same_digest((1.0, 10.0, 4), held)
    assert _same_digest((1.02, 10.05, 4), held)  # bf16 rounding of what was sent
    assert not _same_digest((1.0, 20.0, 4), held)  # a scale by two
    assert not _same_digest((1.0, 10.0, 8), held)  # another shape (a padded vocabulary)


def test_a_module_the_reload_dropped_fails_the_push(tmp_path: Path) -> None:
    """The worker reports modules sent tensors that loaded none (the extension's check)."""
    lab, _worker, transport = vllm_lab(tmp_path, agreement_prompts=0)
    name = next(n for n, _ in lab.model.named_parameters() if ".layers.1.mlp.down" in n)
    transport.finished = {"update": {"dropped": [f"model.layers.1.mlp.down (Linear): {name}"]}}  # type: ignore[attr-defined]
    lab.edit.scale("L1.mlp.down", factor=2.0)
    with pytest.raises(WspxError, match="did not take the edit"):
        lab.generate(PROMPTS, max_tokens=2)
    transport.finished = {}  # type: ignore[attr-defined]
    lab.discard()
    lab.generate(PROMPTS, max_tokens=2)  # the parent is what it holds there: fine


def test_each_item_samples_with_its_own_seed_whatever_its_batch(tmp_path: Path) -> None:
    assert item_seed(0, [1, 2, 3]) == item_seed(0, [1, 2, 3])
    assert item_seed(0, [1, 2, 3]) != item_seed(0, [1, 2, 4]) != item_seed(1, [1, 2, 4])
    lab, worker, _ = vllm_lab(tmp_path, agreement_prompts=0)
    lab.engine.complete(lab.text, [PROMPTS[0]], max_tokens=2, temperature=1.0, seed=7)  # type: ignore[attr-defined]
    lab.engine.complete(lab.text, [PROMPTS[1], PROMPTS[0]], max_tokens=2, temperature=1.0, seed=7)  # type: ignore[attr-defined]
    alone, together = worker.requests[-2]["requests"], worker.requests[-1]["requests"]
    assert alone[0]["seed"] == together[1]["seed"]  # the same item, anywhere in any batch
    assert together[0]["seed"] != together[1]["seed"]
    greedy = lab.engine.complete(lab.text, [PROMPTS[0]], max_tokens=2, temperature=0.0)  # type: ignore[attr-defined]
    assert greedy
    assert "seed" not in worker.requests[-1]["requests"][0]


def test_transformers_samples_an_item_the_same_in_any_batch(tmp_path: Path) -> None:
    from tests.lab.test_session import tiny_llama
    from wspx.lab.text import Text

    model = tiny_llama()
    text = Text()
    a, b = [1, 9, 2, 11], [1, 9, 2, 12]  # one length: no padding between the batches
    alone = analysis.generate_scored(model, text, [a], max_tokens=8, temperature=1.0, seed=3)
    paired = analysis.generate_scored(model, text, [b, a], max_tokens=8, temperature=1.0, seed=3)
    assert alone[0][0] == paired[1][0]


def test_the_extension_gives_every_loader_a_param_argument() -> None:
    """vLLM's reload hands a buffered tensor back as ``param``; ``lambda p, w`` wrote into
    the placeholder it was given first (Inkling2Attention's q_scale and r_scale)."""
    from wspx.lab.engines import vllm_ext

    class Attn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_scale = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
            self.q_scale.weight_loader = lambda p, w: p.data.copy_(w)  # type: ignore[attr-defined]

    m = Attn()
    named = vllm_ext._name_loaders(m)
    assert named == ["q_scale"]
    loader = m.q_scale.weight_loader  # type: ignore[attr-defined]
    assert next(iter(inspect.signature(loader).parameters)) == "param"
    bound = inspect.signature(loader).bind(torch.empty(4, device="meta"), torch.ones(4))
    bound.arguments["param"] = m.q_scale  # what the reload does
    loader(*bound.args, **bound.kwargs)
    assert torch.equal(m.q_scale.data, torch.ones(4))
    assert vllm_ext._name_loaders(m) == []  # once only


def test_the_extension_keeps_plain_modules_loaded_past_their_loaders_out_of_the_reload() -> None:
    """The Inkling2 vision tower copies its weights in itself (default_weight_loader on
    params[name]): during a reload that wrote into placeholders, and the old weights came
    back. Plain modules like it are kept out of the reload, so the copies land."""
    from wspx.lab.engines import vllm_ext

    model = torch.nn.ModuleDict(
        {
            "visual": torch.nn.Linear(2, 2),
            "lm": torch.nn.Linear(2, 2),
            "quant": torch.nn.Linear(2, 2),
        }
    )
    model["quant"].quant_method = object()  # type: ignore[assignment]
    vllm_ext.SOURCES.clear()
    vllm_ext.SOURCES.update({"lm.weight": {"lm.weight"}, "lm.bias": {"lm.bias"}})
    vllm_ext.KEPT_OUT.clear()
    vllm_ext.UNRELOADABLE.clear()
    try:
        vllm_ext._keep_out_direct(model)
        assert getattr(model["visual"], "_skip_layerwise_reload", False)
        assert not getattr(model["lm"], "_skip_layerwise_reload", False)
        assert "quant" in vllm_ext.UNRELOADABLE  # reported: an update cannot reach it
    finally:
        vllm_ext.SOURCES.clear()
        vllm_ext.KEPT_OUT.clear()
        vllm_ext.UNRELOADABLE.clear()


def test_arch_says_what_each_precision_does_on_this_engine(tmp_path: Path) -> None:
    lab, _, _ = vllm_lab(tmp_path, agreement_prompts=0)
    out = lab.arch()
    assert "editing (served by vLLM 0.34.0):" in out.summary
    assert "every precision exact" in out.summary
    rows = out.data["editing"]
    assert rows
    assert rows[0]["merged"] == "exact"


def test_vcs_diff_shows_behaviour_on_a_vllm_lab(tmp_path: Path) -> None:
    lab, _, _ = vllm_lab(tmp_path, agreement_prompts=0)
    lab.edit.scale("L1.mlp.down", factor=1.2)
    lab.commit("scaled")
    lab.test("canary")
    lab.edit.scale("L1.mlp.down", factor=1.2)
    lab.commit("scaled again")
    lab.test("canary")
    text = lab.diff("HEAD~1", "HEAD").summary
    assert "canary" in text, text


def test_the_canary_shift_is_carried_by_likely_tokens_not_the_tail() -> None:
    """Seen live: in log-probabilities the tail's swings set the direction, and an expert
    edit vLLM took read as moving a third of the way along transformers' change."""
    from wspx.lab.engines.vllm import _shift

    base = [[-0.1, -2.5, -30.0, -45.0]]
    tail = _shift(base, [[-0.1, -2.5, -15.0, -50.0]])  # only unlikely tokens move
    head = _shift(base, [[-0.4, -1.3, -30.0, -45.0]])  # the answer itself moves
    assert float(tail.norm()) < 1e-3
    assert float(head.norm()) > 0.05


def test_the_reload_placeholders_get_a_param_argument_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM records each layer's tensors on the meta device, their loaders with them, before
    the cold start; its reload loads through those (seen live: q/r scales never landed)."""
    import sys
    import types

    from wspx.lab.engines import vllm_ext

    class Attn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_scale = torch.nn.Parameter(torch.zeros(4), requires_grad=False)

    m = Attn()
    meta = torch.nn.Parameter(torch.empty(4, device="meta"), requires_grad=False)
    meta.weight_loader = lambda p, w: p.data.copy_(w)  # type: ignore[attr-defined]
    info = types.SimpleNamespace(restore_metadata=({"q_scale": meta}, {}))
    layerwise = types.ModuleType("vllm.model_executor.model_loader.reload.layerwise")
    layerwise.LAYERWISE_INFO = {m: info}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, layerwise.__name__, layerwise)
    assert vllm_ext._name_meta_loaders(m) == [".q_scale (reload placeholder)"]
    loader = meta.weight_loader  # type: ignore[attr-defined]
    bound = inspect.signature(loader).bind(meta, torch.ones(4))
    bound.arguments["param"] = m.q_scale  # what the reload does, now that it can
    loader(*bound.args, **bound.kwargs)
    assert torch.equal(m.q_scale.data, torch.ones(4))
    assert vllm_ext._name_meta_loaders(m) == []  # once


def _fake_vllm(monkeypatch: pytest.MonkeyPatch, keys: set[str]) -> None:
    import sys
    import types
    from typing import TypedDict

    class TokensPrompt(TypedDict, total=False):
        prompt_token_ids: list[int]
        cache_salt: str

    vllm = types.ModuleType("vllm")
    vllm.TokensPrompt = TokensPrompt  # type: ignore[attr-defined]
    inputs = types.ModuleType("vllm.inputs")
    inputs.TextPrompt = type(  # type: ignore[attr-defined]
        "TextPrompt", (), {"__required_keys__": {"prompt"}, "__optional_keys__": keys}
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)


def test_every_request_carries_the_weights_it_runs_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM then reuses cached KV blocks and encoded images only on the same weights."""
    import base64

    from wspx.lab.engines import vllm_worker

    _fake_vllm(monkeypatch, {"cache_salt", "multi_modal_uuids", "multi_modal_data"})
    monkeypatch.setattr(vllm_worker, "_image", lambda data: f"image {data}")
    image = base64.b64encode(b"png").decode()
    a = vllm_worker._prompt({"prompt": "Look", "images": [image]}, "abc:1")
    b = vllm_worker._prompt({"prompt": "Look", "images": [image]}, "def:2")
    assert a["cache_salt"] == "abc:1"
    assert b["cache_salt"] == "def:2"
    assert a["multi_modal_uuids"]["image"][0].startswith("abc:1:")
    assert a["multi_modal_uuids"]["image"] != b["multi_modal_uuids"]["image"]
    ids = vllm_worker._prompt({"ids": [1, 2]}, "abc:1")
    assert ids["cache_salt"] == "abc:1"
    _fake_vllm(monkeypatch, {"multi_modal_data"})  # an older vLLM: plain prompts
    old = vllm_worker._prompt({"prompt": "Look", "images": [image]}, "abc:1")
    assert "cache_salt" not in old
    assert "multi_modal_uuids" not in old


def test_the_lab_names_the_weights_each_generation_runs_on(tmp_path: Path) -> None:
    lab, worker, _ = vllm_lab(tmp_path, agreement_prompts=0)
    lab.generate(PROMPTS, max_tokens=2)
    before = worker.requests[-1]["weights"]
    lab.edit.scale("L1.mlp.down", factor=2.0)
    lab.generate(PROMPTS, max_tokens=2)
    after = worker.requests[-1]["weights"]
    assert before.startswith("base")
    assert after != before


def test_the_worker_routes_digests_past_the_weight_phases() -> None:
    """Seen live: ``POST /weights/{phase}`` took ``/weights/digests``, and the check of what
    vLLM holds never ran."""
    from fastapi.testclient import TestClient

    from wspx.lab.engines import vllm_worker

    class Engine:
        async def is_sleeping(self) -> bool:
            return False

        async def collective_rpc(self, method: str, args: tuple[Any, ...] = ()) -> list[Any]:
            assert method == "wspx_digests"
            return [{"found": {n: {"sum": 1.0} for n in args[0]}, "unmatched": {"x": "why"}}]

    old = dict(vllm_worker.STATE)
    vllm_worker.STATE.update(engine=Engine(), error=None)
    try:
        client = TestClient(vllm_worker.build_app([], "t"))
        r = client.post("/digests", json={"names": ["a"]}, headers={"authorization": "Bearer t"})
    finally:
        vllm_worker.STATE.clear()
        vllm_worker.STATE.update(old)
    assert r.status_code == 200, r.text
    assert r.json() == {"digests": {"a": {"sum": 1.0}}, "unmatched": {"x": "why"}}


def test_a_cache_reset_that_did_not_take_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from fastapi.testclient import TestClient

    from wspx.lab.engines import vllm_worker

    base = types.ModuleType("vllm.distributed.weight_transfer.base")
    base.WeightTransferInitRequest = dict  # type: ignore[attr-defined]
    base.WeightTransferUpdateRequest = dict  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, base.__name__, base)

    class Engine:
        async def finish_weight_update(self, version: Any) -> None:
            return None

        async def collective_rpc(self, method: str, args: tuple[Any, ...] = ()) -> list[Any]:
            return [{}]

        async def reset_prefix_cache(self) -> bool:
            return False  # blocks still held

        async def reset_mm_cache(self) -> None:
            return None

    old = dict(vllm_worker.STATE)
    vllm_worker.STATE.update(engine=Engine(), error=None)
    try:
        client = TestClient(vllm_worker.build_app([], "t"))
        r = client.post(
            "/weights/finish", json={"version": "v1"}, headers={"authorization": "Bearer t"}
        )
    finally:
        vllm_worker.STATE.clear()
        vllm_worker.STATE.update(old)
    assert r.status_code == 200, r.text
    assert r.json()["resets"] == {
        "reset_prefix_cache": "not reset",
        "reset_mm_cache": "ok",
        "reset_encoder_cache": "absent",
    }


def test_values_vllm_holds_but_answers_otherwise_on_are_named_as_such(tmp_path: Path) -> None:
    """Seen live: vLLM held Inkling's edited vision layer scale (its own values said so) and
    its image answer did not move with transformers'. The check says the engines differ,
    not that the push was lost, and still refuses a test there."""
    import copy

    lab, worker, _ = vllm_lab(tmp_path, agreement_prompts=2)
    worker.frozen = copy.deepcopy(worker.model)
    lab.edit.scale("lm_head.weight", factor=8.0)
    report = lab.check()
    assert any(d.code == "E111" for d in report.diagnostics), report.summary()
    assert "vLLM holds the values pushed" in report.summary()
    assert "compute this part of the model differently" in report.summary()
    with pytest.raises(WspxError, match="vLLM holds the values pushed"):
        lab.complete(PROMPTS, max_tokens=2)


INKLING_IMAGE = "<|content_image|><|unused_200054|>"


def test_inkling_image_prompts_reach_vllm_without_a_stray_pad() -> None:
    # Seen live (0.3.1): the image canary was 38 tokens in vLLM and 37 in transformers. The
    # chat template writes the marker and one pad, which transformers' processor expands;
    # vLLM's expands the marker into marker and pads, and kept the template's pad as text.
    from types import SimpleNamespace

    from wspx.lab.engines.vllm import VLLMEngine, vllm_text

    rendered = f"<|message_user|>{INKLING_IMAGE}{INKLING_IMAGE}<|content_text|>Which?"
    sent = vllm_text(rendered, ["Inkling2LoopForConditionalGeneration"], "<|unused_200054|>")
    assert sent == "<|message_user|><|content_image|><|content_image|><|content_text|>Which?"
    assert vllm_text(rendered, ["Qwen3VLForConditionalGeneration"], "<|image_pad|>") == rendered
    assert vllm_text(rendered, None, None) == rendered

    class Media:
        processor = SimpleNamespace(image_token="<|unused_200054|>")

        def resolve(self, prompt: Any) -> Any:
            return prompt

        def _render(self, prompt: Any) -> Any:
            return rendered, [], []

    engine = SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(architectures=["Inkling2LoopForConditionalGeneration"])
        )
    )
    text = SimpleNamespace(media=Media())
    batch = SimpleNamespace(mask=torch.ones(1, 7, dtype=torch.long))
    (request,) = VLLMEngine._requests(engine, text, [{"messages": []}], batch)  # type: ignore[arg-type]
    assert request["prompt"] == sent
    assert request["expect"] == 7  # transformers' length, still checked against vLLM's


def test_the_check_line_says_how_far_apart_the_engines_start() -> None:
    from wspx.diagnostics import Report

    report = Report()
    report.stats.update(
        canary_kl=0.007,
        served={
            "canaries": {
                "image": {"served_kl": 0.021, "staged_kl": 0.005, "base_gap": 0.0123},
            }
        },
    )
    line = report.summary().splitlines()[1]
    assert "image 0.021 (transformers 0.005; engines 0.012 apart at base)" in line, line
