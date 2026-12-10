"""Renders of a diffusion model: a tiny random-init Wan2.2-style pipeline rendered at a tiny
preset, with its video, contact sheet and keyframes kept and cached by weights and inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("ftfy")
pytest.importorskip("av")

from tests.lab.tiny_pipelines import wan22_i2v  # noqa: E402
from wspx.config import WspxConfig  # noqa: E402
from wspx.errors import WspxError  # noqa: E402
from wspx.lab import renders  # noqa: E402
from wspx.lab.sdk import open_lab  # noqa: E402

TINY = "[render.tiny]\nwidth = 32\nheight = 32\nframes = 5\nsteps = 2\nfps = 4\n"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return wan22_i2v(tmp_path_factory.mktemp("wan") / "pipe")


@pytest.fixture
def lab(checkpoint: Path, tmp_path: Path) -> Any:
    from PIL import Image

    work = tmp_path / "work"
    (work / "examples").mkdir(parents=True)
    Image.new("RGB", (40, 40), (200, 40, 40)).save(work / "examples" / "first.png")
    Image.new("RGB", (40, 40), (40, 40, 200)).save(work / "examples" / "last.png")
    (work / "wtests").mkdir()
    Image.new("RGB", (40, 40), (0, 0, 0)).save(work / "wtests" / "hidden.png")
    return open_lab(
        str(checkpoint),
        store=tmp_path / "store",
        dtype="float32",
        device="cpu",
        workdir=work,
        config=WspxConfig.from_toml(TINY),
    )


class TestFrames:
    def test_motion_frozen_and_flicker(self) -> None:
        still = np.full((4, 8, 8, 3), 100, dtype=np.uint8)
        stats = renders.motion_stats(still)
        assert stats == {"motion": 0.0, "frozen": 1.0, "flicker": 0.0}
        moving = np.stack([np.full((8, 8, 3), v, dtype=np.uint8) for v in (0, 50, 60, 200)])
        stats = renders.motion_stats(moving)
        assert stats["frozen"] == 0.0
        assert stats["motion"] == pytest.approx((50 + 10 + 140) / 3)
        assert stats["flicker"] > 0
        assert renders.motion_stats(still[:1]) == {}

    def test_picks_spread_and_keep_the_ends(self) -> None:
        assert renders.picks(5, 12) == [0, 1, 2, 3, 4]
        chosen = renders.picks(81, 12)
        assert chosen[0] == 0
        assert chosen[-1] == 80
        assert len(chosen) == 12
        assert renders.keyframes(np.zeros((81, 2, 2, 3), dtype=np.uint8)) == [0, 40, 80]

    def test_sheet_and_video(self) -> None:
        frames = np.random.default_rng(0).integers(0, 255, (9, 33, 47, 3), dtype=np.uint8)
        sheet, chosen, size = renders.contact_sheet(frames)
        assert sheet.startswith(b"\x89PNG")
        assert chosen == list(range(9))
        assert size == (4 * 47, 3 * 33)
        video = renders.mp4(frames, 8)
        assert video[4:8] == b"ftyp"  # odd sizes are cropped to even ones


class TestRender:
    def test_image_to_video(self, lab: Any) -> None:
        result = lab.render("an anime cat", image="examples/first.png", preset="tiny", seed=3)
        assert result.ok
        assert "WanImageToVideoPipeline on base at tiny (32×32, 5 frames, 2 steps" in result.summary
        assert "seed 3" in result.summary
        assert "motion" in result.summary
        out = lab.take_attachments()
        kinds = [a["media_type"] for a in out]
        assert kinds == ["image/png"] * 4 + ["video/mp4"]
        sheet, *frames, video = out
        assert sheet["name"].endswith("-sheet.png")
        assert sheet["caption"] == "frames 0, 1, 2, 3, 4"
        assert (sheet["width"], sheet["height"]) == (4 * 32, 2 * 32)
        assert [f["caption"] for f in frames] == ["frame 0", "frame 2", "frame 4"]
        assert lab.store.objects.get(video["oid"])[4:8] == b"ftyp"
        data = result.data
        assert data["frames"] == 5
        assert data["size"] == [32, 32]
        assert data["finite"] is True
        assert len(data["images"]["image"]) == 64

    def test_the_same_render_is_kept(self, lab: Any) -> None:
        first = lab.render("an anime cat", image="examples/first.png", preset="tiny")
        lab.take_attachments()
        again = lab.render("an anime cat", image="examples/first.png", preset="tiny")
        assert "cached" not in first.summary
        assert "cached" in again.summary
        assert again.data["video"]["oid"] == first.data["video"]["oid"]
        assert len(lab.take_attachments()) == 5
        other = lab.render("an anime cat", image="examples/first.png", preset="tiny", seed=1)
        assert "cached" not in other.summary
        assert other.data["key"] != first.data["key"]

    def test_edits_render_again(self, lab: Any) -> None:
        before = lab.render("an anime cat", image="examples/first.png", preset="tiny")
        lab.edit.scale("proj_out", factor=3.0)
        after = lab.render("an anime cat", image="examples/first.png", preset="tiny")
        assert "cached" not in after.summary
        assert "on edited tree" in after.summary
        assert after.data["video"]["oid"] != before.data["video"]["oid"]

    def test_the_ui_lists_renders_of_the_same_inputs_by_weights(self, lab: Any) -> None:
        from wspx.control import views
        from wspx.errors import StoreError
        from wspx.store import short

        base = lab.render("an anime cat", image="examples/first.png", preset="tiny")
        lab.edit.scale("proj_out", factor=3.0)
        edited = lab.render("an anime cat", image="examples/first.png", preset="tiny")
        lab.commit("Scale proj_out")
        lab.render("a cat turns", image="examples/first.png", preset="tiny")
        fp = lab.ir.fingerprint
        groups = views.renders(lab.store, fp, lab.session)["groups"]
        assert [g["prompt"] for g in groups] == ["a cat turns", "an anime cat"]
        cat = groups[1]
        assert cat["inputs"] == {"image": "examples/first.png"}
        assert [r["base"] for r in cat["renders"]] == [True, False]
        assert cat["renders"][0]["labels"] == ["base"]
        assert cat["renders"][1]["labels"] == [short(lab.log().data["commits"][0])]
        assert cat["renders"][1]["video"] == edited.data["video"]["oid"]
        video = base.data["video"]["oid"]
        assert views.render_object(lab.store, fp, lab.session, video) == "video/mp4"
        sheet = base.data["sheet"]["oid"]
        assert views.render_object(lab.store, fp, lab.session, sheet) == "image/png"
        with pytest.raises(StoreError, match="not one of this session's renders"):
            views.render_object(lab.store, fp, lab.session, "sha256:" + "0" * 64)
        # another session sees base and commits, not this one's staged renders
        lab.edit.scale("proj_out", factor=0.5)
        lab.render("staged only", image="examples/first.png", preset="tiny")
        mine = views.renders(lab.store, fp, lab.session)["groups"]
        theirs = views.renders(lab.store, fp, "someone-else")["groups"]
        assert "staged only" in [g["prompt"] for g in mine]
        assert "staged only" not in [g["prompt"] for g in theirs]

    def test_status_names_the_engine(self, lab: Any) -> None:
        assert "engine: Diffusers renders in the lab" in lab.status().summary

    def test_first_and_last_image(self, lab: Any) -> None:
        result = lab.render(
            "a cat turns", image="examples/first.png", last_image="examples/last.png", preset="tiny"
        )
        assert set(result.data["images"]) == {"image", "last_image"}

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"preset": "nope"}, "no render preset 'nope'; presets: loop, final, tiny"),
            ({"image": "wtests/hidden.png"}, "test suites are hidden from tools"),
            ({"image": "../outside.png"}, "render images come from the project"),
            ({"image": "examples/missing.png"}, "no such image in the project"),
        ],
    )
    def test_refusals(self, lab: Any, kwargs: dict[str, Any], message: str) -> None:
        with pytest.raises(WspxError, match=message.replace("(", r"\(").replace(")", r"\)")):
            lab.render("a cat", **{"preset": "tiny", **kwargs})

    def test_image_to_video_needs_its_image(self, lab: Any) -> None:
        with pytest.raises(WspxError, match="WanImageToVideoPipeline needs a first image"):
            lab.render("a cat", preset="tiny")

    def test_not_an_image(self, lab: Any) -> None:
        (lab.workdir / "examples" / "notes.txt").write_text("hello")
        with pytest.raises(WspxError, match="not an image"):
            lab.render("a cat", image="examples/notes.txt", preset="tiny")

    def test_language_models_do_not_render(self, tiny_lm: Any, tmp_path: Path) -> None:
        lm = open_lab(tiny_lm, store=tmp_path / "store", example_inputs=torch.zeros(1, 4).long())
        with pytest.raises(WspxError, match="render is for diffusion models"):
            lm.render("a cat")

    def test_the_tool(self, lab: Any) -> None:
        from wspx.tools.dispatch import call

        result = call(
            lab, "render", {"prompt": "a cat", "image": "examples/first.png", "preset": "tiny"}
        )
        assert result.ok
        assert "attached: contact sheet, keyframes 0, 2, 4 and the video" in result.summary


SUITE = """
from wspx.testing import expect, suite


@suite
def looks(model):
    for i, prompt in enumerate(["an anime cat", "a cat waves"]):
        r = model.render(prompt, image="wtests/hidden.png", preset="tiny", seed=i)
        yield expect.true(r.finite and r.frozen < 1.0, "moves", score=r.motion)
        yield expect.judge_media(r, "Does it look like anime?")


@suite
def moves(model):
    for i in range(2):
        r = model.render("a cat", image="wtests/hidden.png", preset="tiny", seed=i)
        yield expect.true(r.finite, "finite", score=r.motion)
"""


class TestMediaSuites:
    def test_a_suite_renders_and_defers_its_judge(self, lab: Any) -> None:
        from wspx.control.grading import Grading

        (lab.workdir / "wtests" / "looks.py").write_text(SUITE)
        result = lab.test("looks")
        (entry,) = result.data["settle"]
        judged = [c for c in entry["run"]["checks"] if c.get("deferred")]
        assert len(judged) == 2
        media = judged[0]["deferred"]["media"]
        assert len(media) == 4  # the contact sheet and three keyframes
        assert all(lab.store.objects.has(oid) for oid in media)
        assert "rendered for the prompt 'an anime cat'" in judged[0]["deferred"]["output"]
        assert lab.take_attachments() == []  # a suite's renders never reach the caller

        seen: list[list[bytes]] = []
        grading = Grading(lab.workdir / "private")

        def ask(session: str, model: str, prompt: str, images: Any = None) -> str:
            seen.append(list(images or []))
            return '{"score": 0.75, "reason": "anime enough"}'

        grading._ask = ask  # type: ignore[method-assign]
        out = {"summary": result.summary, "ok": True, "data": result.data}
        assert grading.settle("s", None, out, store=lab.store) == 1
        assert len(seen) == 2
        assert all(len(images) == 4 and images[0].startswith(b"\x89PNG") for images in seen)
        assert "looks [dev] 4/4 passed" in out["summary"]  # the judge's 0.75 passes

    def test_suites_pair_runs_and_size_a_null_band_by_the_denoiser(self, lab: Any) -> None:
        (lab.workdir / "wtests" / "looks.py").write_text(SUITE)
        lab.edit.scale("transformer_2:proj_out", factor=1.5)
        result = lab.test("moves", vs="base", null=2)
        assert "moves" in result.summary
        assert "null band" in result.summary or "noise" in result.summary
        gap = lab._canary_kl(lab._state_for("base"), lab.tree.state)
        assert 0.0 < gap < 1.0

    def test_language_models_have_no_render(self, tiny_lm: Any, tmp_path: Path) -> None:
        from wspx.lab.evaluate import SuiteModel

        lm = open_lab(tiny_lm, store=tmp_path / "store", example_inputs=torch.zeros(1, 4).long())
        model = SuiteModel(lm.model, lm.ir, lm.text, lm.at_base)
        with pytest.raises(ValueError, match="render is for diffusion models"):
            model.render("a cat")
