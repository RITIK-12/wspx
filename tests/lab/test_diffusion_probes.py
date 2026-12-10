"""Probes on a diffusion model over its denoising steps, grep's prompt() and the
concept_remap edit, on a tiny random-init Wan2.2-style pipeline (two experts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("ftfy")

from tests.lab.tiny_pipelines import wan22_i2v  # noqa: E402
from wspx.config import WspxConfig  # noqa: E402
from wspx.errors import GrepError, PatchError, WspxError  # noqa: E402
from wspx.lab import diffusion_probes as dp  # noqa: E402
from wspx.lab.sdk import open_lab  # noqa: E402

TINY = "[render.tiny]\nwidth = 32\nheight = 32\nframes = 5\nsteps = 4\nfps = 4\n"
R = {"image": "examples/first.png", "preset": "tiny"}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return wan22_i2v(tmp_path_factory.mktemp("wan") / "pipe")


@pytest.fixture
def lab(checkpoint: Path, tmp_path: Path) -> Any:
    from PIL import Image

    work = tmp_path / "work"
    (work / "examples").mkdir(parents=True)
    Image.new("RGB", (40, 40), (200, 40, 40)).save(work / "examples" / "first.png")
    return open_lab(
        str(checkpoint),
        store=tmp_path / "store",
        dtype="float32",
        device="cpu",
        workdir=work,
        config=WspxConfig.from_toml(TINY),
    )


class TestWindows:
    @pytest.mark.parametrize(
        ("spec", "holds", "misses"),
        [
            (None, [(0, 1.0), (9, 0.0)], []),
            ("3", [(3, 0.5)], [(2, 0.5), (4, 0.5)]),
            ("0-2", [(0, 1.0), (2, 0.1)], [(3, 0.9)]),
            ("t0.8-1.0", [(0, 1.0), (5, 0.8)], [(1, 0.79)]),
        ],
    )
    def test_holds(self, spec: str | None, holds: list[Any], misses: list[Any]) -> None:
        w = dp.window(spec)
        assert all(w.holds(s, t) for s, t in holds)
        assert not any(w.holds(s, t) for s, t in misses)

    @pytest.mark.parametrize("spec", ["5-2", "t1.2-0.5", "late"])
    def test_refused(self, spec: str) -> None:
        with pytest.raises(WspxError, match="steps"):
            dp.window(spec)

    def test_aligned_pairs_by_relative_position(self) -> None:
        src, dst = torch.zeros(3, 2), torch.arange(10.0).reshape(5, 2)
        assert dp.aligned(src, dst)[:, 0].tolist() == [0.0, 4.0, 8.0]
        assert torch.equal(dp.aligned(dst, dst), dst)
        assert dp.aligned(src[:1], dst).tolist() == [[8.0, 9.0]]


class TestPromptGrep:
    def test_ranks_rows_of_what_reads_the_text(self, lab: Any) -> None:
        hits = lab.grep('prompt("anime cat")', top=200)
        keys = {h.address.split("[")[0] for h in hits}
        assert keys == {
            f"{p}L{i}.attn2.{kv}"
            for p in ("", "transformer_2:")
            for i in (0, 1)
            for kv in ("to_k", "to_v")
        }
        assert hits.result.axis == "row"
        assert all(-1.0 <= h.score <= 1.0 for h in hits)

    def test_the_vector_is_what_the_layer_reads(self, lab: Any) -> None:
        reader = dp.PromptReader(lab.model)
        param = "transformer.blocks.0.attn2.to_k.weight"
        states = reader.states("anime cat", [param])[param]
        assert states is not None
        embeds, n = dp.encode(lab.pipe, "anime cat")
        expected = lab.model.transformer.condition_embedder.text_embedder(embeds)[0, :n]
        torch.testing.assert_close(states, expected.float())
        assert reader.states("anime", ["transformer.blocks.0.attn1.to_k.weight"]) == {
            "transformer.blocks.0.attn1.to_k.weight": None
        }

    def test_a_bf16_pipeline_reads_the_prompt(self, checkpoint: Path, tmp_path: Path) -> None:
        # Diffusers keeps Wan's scale_shift_table in float32 when the rest loads in bf16;
        # the prompt states took its dtype and the bf16 layers refused them (seen on Wan2.2)
        lab = open_lab(str(checkpoint), store=tmp_path / "s", dtype="bfloat16", device="cpu")
        assert next(lab.model.transformer.parameters()).dtype == torch.float32
        hits = lab.grep('prompt("anime")', scope="*.attn2.to_v", top=3)
        assert 'rows ranked by prompt("anime")' in hits.summary

    def test_refusals(self, lab: Any, tiny_lm: Any, tmp_path: Path) -> None:
        with pytest.raises(GrepError, match="no tensor in the scope reads the prompt"):
            lab.grep('prompt("anime")', scope="L*.ffn.net.2")
        with pytest.raises(GrepError, match="takes a phrase in quotes"):
            lab.grep("prompt(12)")
        lm = open_lab(tiny_lm, store=tmp_path / "lm", example_inputs=torch.zeros(1, 4).long())
        with pytest.raises(GrepError, match="prompt\\(\\) is for diffusion models"):
            lm.grep('prompt("anime")', scope="L*.*")


class TestProbes:
    def test_activations_keep_the_window(self, lab: Any) -> None:
        hits = lab.activations(["an anime cat"], scope="transformer_2:L1.ffn.net.2", render=R)
        assert hits.hits[0].address.startswith("transformer_2:L1.ffn.net.2[:, ")
        assert "over every step" in hits.summary
        with pytest.raises(GrepError, match="did not run in step 0"):
            lab.activations(
                ["an anime cat"],
                scope="transformer_2:L1.ffn.net.2",
                render={**R, "steps": "0"},
            )

    def test_contrast_saves_a_direction_and_ranks_its_writers(self, lab: Any) -> None:
        d = lab.contrast(
            ["an anime cat", "anime the cat"],
            ["a photo of a cat", "the photo"],
            name="anime",
            layer=1,
            render=R,
        )
        assert d.vector.shape == (16,)
        assert "dir:anime" in d.summary
        assert d.direction.separation is not None
        assert not isinstance(d.writers, str)
        assert all("[:, " in h.address for h in d.writers.hits)  # what each unit writes
        lab.edit.project_out("dir:anime", ["L*.attn2.to_out.0"])
        with pytest.raises(WspxError, match="transformer_2 runs on steps 1-3"):
            lab.contrast(
                ["an anime cat"],
                ["a photo"],
                name="x",
                layer="transformer_2:L0",
                render={**R, "steps": "0"},
            )

    def test_trace_per_step_with_the_x0_lens(self, lab: Any) -> None:
        result = lab.trace("an anime cat", render=R)
        steps = result.data["steps"]
        assert [s["step"] for s in steps] == [0, 1, 2, 3]
        assert [s["component"] for s in steps] == ["transformer"] + ["transformer_2"] * 3
        assert all(len(s["resid"]) == 2 and s["gap"] is not None for s in steps)
        assert all(len(s["text"]) == 4 for s in steps)  # 3 tokens, then padding
        (lens,) = lab.take_attachments()
        assert lens["name"] == "x0-lens.png"
        assert lens["height"] > lens["width"]  # a row per lens step
        assert result.handles[0].startswith("t_")

    def test_trace_against_base(self, lab: Any) -> None:
        lab.edit.scale("L1.attn2.to_out.0", factor=4.0)
        result = lab.trace("an anime cat", vs="base", render={**R, "steps": "0"})
        assert "against base" in result.summary
        assert "Δ L" in result.summary
        assert len(result.data["vs"]) == 1

    def test_attention_maps(self, lab: Any) -> None:
        result = lab.attention("an anime cat", layer="L1", token="cat", render=R)
        assert "cross-attention reads:" in result.summary
        assert "where 'cat' is read on each of 2 latent frames" in result.summary
        assert len(result.data["map"]) == 2
        assert len(result.data["frames.attn1"]) == 2
        names = [a["name"] for a in lab.take_attachments()]
        assert names == ["cross-attention.png", "frames-attn1.png"]
        with pytest.raises(WspxError, match="not among the prompt's tokens"):
            lab.attention("an anime cat", layer="L1", token="dog", render=R)
        with pytest.raises(WspxError, match="transformer_2 has blocks L0-L1"):
            lab.attention("an anime cat", layer="transformer_2:L7", render=R)

    def test_patch_from_itself_changes_nothing(self, lab: Any) -> None:
        same = lab.patch("an anime cat", source="L1", target="L1", render=R)
        assert same.data["pixel_change"] == 0.0
        assert set(same.data["prediction_change"].values()) == {0.0}
        lab.take_attachments()
        other = lab.patch(
            "a photo of a cat",
            source="L1",
            target="L1",
            source_prompt="an anime cat",
            render=R,
        )
        assert other.data["steps"] == [0]
        assert other.data["prediction_change"][0] > 0.0
        assert [a["name"] for a in lab.take_attachments()] == [
            "unpatched-sheet.png",
            "patched-sheet.png",
        ]

    def test_probes_take_text_and_a_render(self, lab: Any) -> None:
        with pytest.raises(WspxError, match="prompts are text"):
            lab.trace([1, 2, 3], render=R)
        with pytest.raises(WspxError, match="render: unknown size"):
            lab.trace("a cat", render={**R, "size": 3})
        with pytest.raises(WspxError, match="WanImageToVideoPipeline needs a first image"):
            lab.trace("a cat", render={"preset": "tiny"})

    def test_tools_pass_the_render(self, lab: Any) -> None:
        from wspx.tools.dispatch import call

        result = call(
            lab,
            "attention",
            {"prompt": "an anime cat", "layer": "L0", "render": {**R, "steps": "0"}},
        )
        assert result.ok, result.summary
        assert "step 0" in result.summary


class TestConceptRemap:
    def test_maps_the_concept_and_holds_what_is_preserved(self, lab: Any) -> None:
        reader = dp.PromptReader(lab.model)
        param = "transformer.blocks.0.attn2.to_v.weight"
        before = lab.model.get_parameter(param).detach().clone()
        x_photo = reader.states("photo", [param])[param]
        x_anime = reader.states("anime", [param])[param]
        x_cat = reader.states("cat", [param])[param]
        p = lab.edit.concept_remap(
            ["L*.attn2.to_k", "L*.attn2.to_v"], concept="photo", to="anime", preserve="cat"
        )
        assert "concept_remap: 1 concept token(s) on 4 matrices" in p.summary
        after = lab.model.get_parameter(param).detach()
        gap = (x_anime @ before.T - x_photo @ before.T).norm()
        moved = (x_anime @ before.T - x_photo @ after.T).norm()
        assert float(moved) < 0.5 * float(gap)
        held = (x_cat @ after.T - x_cat @ before.T).norm() / (x_cat @ before.T).norm()
        assert float(held) < 0.05

    def test_refusals(self, lab: Any) -> None:
        with pytest.raises(PatchError, match="does not read the prompt"):
            lab.edit.concept_remap("L0.attn1.to_k", concept="photo", to="anime")
        with pytest.raises(PatchError, match="one destination"):
            lab.edit.concept_remap("L0.attn2.to_k", concept=["a", "b"], to=["c", "d", "e"])
        with pytest.raises(PatchError, match="ridge above 0"):
            lab.edit.concept_remap("L0.attn2.to_k", concept="a", to="b", ridge=0.0)

    def test_language_models_have_no_cross_attention(self, tiny_lm: Any, tmp_path: Path) -> None:
        lm = open_lab(tiny_lm, store=tmp_path / "lm", example_inputs=torch.zeros(1, 4).long())
        with pytest.raises(PatchError, match="cross-attention"):
            lm.edit.concept_remap("L0.qkv", concept="a", to="b")
