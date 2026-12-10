"""Diffusion pipelines as models: a tiny random-init Wan2.2-style pipeline (two experts and a
switch point, no downloads) through the model map, addressing, edits, check, vcs and export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("ftfy")

from tests.lab.tiny_pipelines import wan22_i2v  # noqa: E402
from wspx.errors import WspxError  # noqa: E402
from wspx.lab.sdk import open_lab  # noqa: E402


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return wan22_i2v(tmp_path_factory.mktemp("wan") / "pipe")


@pytest.fixture
def lab(checkpoint: Path, tmp_path: Path) -> Any:
    return open_lab(
        str(checkpoint), store=tmp_path / "store", dtype="float32", device="cpu", workdir=tmp_path
    )


def params(lab: Any) -> dict[str, Any]:
    return {k: v.detach().clone() for k, v in lab.model.named_parameters()}


class TestMap:
    def test_components_and_both_experts_are_traced(self, lab: Any) -> None:
        info = lab.ir.structure["pipeline"]
        assert info["pipeline"] == "WanImageToVideoPipeline"
        assert info["denoisers"] == ["transformer", "transformer_2"]
        assert set(info["components"]) == {"transformer", "transformer_2", "text_encoder", "vae"}
        assert info["boundary_ratio"] == pytest.approx(0.875)
        assert [c.component for c in lab.model.calls] == ["transformer", "transformer_2"]
        text = str(lab.arch())
        assert "WanImageToVideoPipeline · components:" in text
        assert "transformer_2 takes over below timestep 875 of 1000" in text
        for name in ("transformer", "transformer_2"):
            block = f"{name}.blocks.0.attn2.to_k.weight"
            assert lab.ir.coverage[block].exercised

    def test_arch_lists_a_block_of_either_expert(self, lab: Any) -> None:
        for block, prefix in (("L1", "L1."), ("transformer_2:L1", "transformer_2:L1.")):
            text = lab.arch(block).summary
            assert text.startswith(f"27 tensor(s) match {block}.*"), text[:80]
            assert f"{prefix}attn2.to_k " in text

    def test_keys_carry_the_component(self, lab: Any) -> None:
        key = lab.ir.key_of
        assert key("transformer.blocks.1.attn2.to_k.weight") == "L1.attn2.to_k"
        assert key("transformer.proj_out.weight") == "proj_out"
        assert key("transformer_2.blocks.1.attn2.to_k.weight") == "transformer_2:L1.attn2.to_k"
        assert key("transformer_2.proj_out.weight") == "transformer_2:proj_out"
        assert key("vae.decoder.conv_in.weight") == "vae:decoder.conv_in"
        assert lab.ir.structure["final_norm"] is None or lab.ir.structure["final_norm"].startswith(
            "transformer."
        )

    @pytest.mark.parametrize(
        ("address", "params"),
        [
            ("L1.attn2.to_k", ["transformer.blocks.1.attn2.to_k.weight"]),
            ("transformer_2:L1.attn2.to_k", ["transformer_2.blocks.1.attn2.to_k.weight"]),
            (
                "transformer_2:L*.attn2.to_v",
                [f"transformer_2.blocks.{i}.attn2.to_v.weight" for i in (0, 1)],
            ),
            ("vae:decoder.conv_in", ["vae.decoder.conv_in.weight"]),
            (
                "transformer_2.blocks.0.ffn.net.2.weight",
                ["transformer_2.blocks.0.ffn.net.2.weight"],
            ),
        ],
    )
    def test_addresses(self, lab: Any, address: str, params: list[str]) -> None:
        assert [t.param for t in lab.ir.resolve(address)] == params

    def test_the_model_map_is_cached_with_its_keys(self, checkpoint: Path, tmp_path: Path) -> None:
        first = open_lab(str(checkpoint), store=tmp_path / "s", dtype="float32", device="cpu")
        again = open_lab(str(checkpoint), store=tmp_path / "s", dtype="float32", device="cpu")
        assert again.ir.fingerprint == first.ir.fingerprint
        assert again.ir.key_of("transformer_2.blocks.0.attn2.to_k.weight") == (
            "transformer_2:L0.attn2.to_k"
        )


class TestEdits:
    def test_the_pipeline_renders_the_working_tree(self, lab: Any) -> None:
        lab.edit.scale("transformer_2:L0.attn2.to_v", factor=1.5)
        mine = lab.model.transformer_2.blocks[0].attn2.to_v.weight
        assert lab.pipe.transformer_2.blocks[0].attn2.to_v.weight is mine

    def test_check_measures_each_expert(self, lab: Any) -> None:
        lab.edit.scale("transformer_2:L0.attn2.to_v", factor=1.5)
        stats = lab.check().stats
        assert stats["denoiser_rel.transformer"] == 0.0
        assert stats["denoiser_rel.transformer_2"] > 0.0
        lab.discard()
        lab.edit.scale("L0.attn2.to_v", factor=3.0)
        report = lab.check()
        assert report.stats["denoiser_rel.transformer"] > 0.0
        assert report.stats["denoiser_rel.transformer_2"] == 0.0

    def test_drift_and_non_finite(self, lab: Any) -> None:
        from wspx.config import CheckSection
        from wspx.errors import CheckFailed
        from wspx.lab.check import denoiser_report
        from wspx.lab.diffusion import Canary

        lab.edit.scale("transformer_2:proj_out", factor=10.0)
        assert "W304" in {d.code for d in lab.check().diagnostics}
        lab.discard()
        with pytest.raises(CheckFailed, match="E107"):  # refused before the canary runs
            lab.edit.set("L0.attn2.to_v[0, 0]", value=float("inf"))
        report = denoiser_report(Canary(float("nan"), {"transformer": 1.0}, False), CheckSection())
        assert [d.code for d in report.diagnostics] == ["E107"]

    def test_the_canary_says_what_it_cannot_see(self, lab: Any) -> None:
        lab.edit.scale("vae:decoder.conv_in", factor=0.9)
        notes = [d.message for d in lab.check().diagnostics if d.code == "W304"]
        assert any("does not see edits to vae" in m for m in notes)

    def test_vcs_and_a_closed_form_fit(self, lab: Any) -> None:
        lab.edit.fit_write(
            "transformer_2:L1.attn2.to_k",
            inputs=torch.randn(4, 16),
            outputs=torch.randn(4, 16),
        )
        lab.commit("fit expert 2")
        lab.edit.transplant("transformer_2:L1.attn2.to_k", source="base")
        lab.commit("back to base")
        base = open_lab(
            str(lab.source_dir), store=lab.store, dtype="float32", device="cpu", session="other"
        )
        name = "transformer_2.blocks.1.attn2.to_k.weight"
        assert torch.equal(dict(lab.model.named_parameters())[name], params(base)[name])
        diff = str(lab.diff("HEAD~2", "HEAD~1"))
        assert "transformer_2:L1.attn2.to_k" in diff

    def test_language_tools_say_so(self, lab: Any) -> None:
        with pytest.raises(WspxError, match="use render"):
            lab.engine.generate(lab.text, ["a cat"])

    def test_the_canary_suite_scores_the_denoisers(self, lab: Any) -> None:
        # test, compare and bisect fell back to the language canary and refused (seen on Wan2.2)
        lab.edit.scale("transformer_2:L0.attn2.to_v", factor=1.5)
        lab.commit("scale one expert")
        result = lab.test("canary", vs="base")
        assert result.ok
        assert "canary [dev] 2/2 passed" in result.summary
        assert "denoiser change vs base" in result.summary
        assert "where a larger change is worse" in result.summary
        items = {c["item"]: c for c in lab.test("canary", caller="ui").data["runs"][0]["checks"]}
        assert set(items) == {"canary-transformer", "canary-transformer_2"}
        assert items["canary-transformer"]["score"] == pytest.approx(0.0, abs=1e-6)
        assert 0.0 < items["canary-transformer_2"]["score"] <= 0.10
        assert "canary: base 2/2 vs HEAD 2/2" in lab.compare("canary", a="base", b="HEAD").summary
        assert "does not regress" in lab.bisect("canary").summary
        lab.edit.scale("transformer_2:L0.attn2.to_v", factor=40.0)
        failed = lab.test("canary").summary
        assert "canary [dev] 1/2 passed" in failed, failed


class TestExport:
    def _edited(self, lab: Any) -> dict[str, Any]:
        lab.edit.scale("transformer_2:L0.attn2.to_v", factor=1.5)
        lab.edit.fit_write("L1.attn2.to_k", inputs=torch.randn(4, 16), outputs=torch.randn(4, 16))
        lab.edit.scale("text_encoder:encoder.block.0.layer.1.DenseReluDense.wo", factor=0.9)
        lab.commit("three components")
        return params(lab)

    def _same(self, folder: Path, head: dict[str, Any]) -> None:
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(str(folder), dtype=torch.float32)
        for component in ("transformer", "transformer_2", "text_encoder", "vae"):
            for name, value in getattr(pipe, component).named_parameters():
                assert torch.equal(value, head[f"{component}.{name}"]), f"{component}.{name}"

    def test_merged_reloads_in_diffusers(self, lab: Any, tmp_path: Path) -> None:
        head = self._edited(lab)
        lab.export("merged", "merged")
        out = tmp_path / "merged"
        assert (out / "model_index.json").is_file()
        assert (out / "transformer" / "diffusion_pytorch_model.safetensors").is_file()
        assert (out / "scheduler").is_dir()
        self._same(out, head)

    def test_patch_applies_per_component(self, lab: Any, tmp_path: Path) -> None:
        from wspx.lab.export import apply_patch

        head = self._edited(lab)
        lab.export("patch", "patch")
        patch = tmp_path / "patch"
        assert sorted(p.name for p in patch.iterdir() if p.is_dir()) == [
            "text_encoder",
            "transformer",
            "transformer_2",
        ]
        info = apply_patch(lab.source_dir, patch, tmp_path / "applied")
        assert info["components"] == ["text_encoder", "transformer", "transformer_2"]
        self._same(tmp_path / "applied", head)

    def test_language_formats_are_refused(self, lab: Any) -> None:
        with pytest.raises(WspxError, match="patch, merged or bundle"):
            lab.export("peft", "adapter")
