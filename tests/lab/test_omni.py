"""Renders on vLLM-Omni beside the lab: the worker, restarts on edited weights, and the fall
back to Diffusers.

vLLM-Omni runs only on Linux GPUs, so these tests start the real worker with a stand-in
``vllm_omni`` package that renders with Diffusers on the CPU, as the lab does. Its frames
must then equal the lab's own, before and after an edit: that is what shows the edited
weights reached the engine."""

from __future__ import annotations

import os
import sys
import textwrap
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
from wspx.lab.engines import omni_worker  # noqa: E402
from wspx.lab.engines.omni import OmniRenderer, options_for  # noqa: E402
from wspx.lab.sdk import open_lab  # noqa: E402

TINY = "[render.tiny]\nwidth = 32\nheight = 32\nframes = 5\nsteps = 2\nfps = 4\n"

FAKE_INIT = """
import os

import torch
import vllm  # vLLM-Omni imports vLLM first (its patch module)

if not getattr(vllm, "STAND_IN", False):  # wspx's engines/vllm.py shadowed it (seen live)
    raise ImportError(f"vllm is {vllm.__file__}, not vLLM")


class Out:
    def __init__(self, images):
        self.images = images


class Omni:
    def __init__(self, model, **options):
        if os.environ.get("FAKE_OMNI_FAIL"):
            raise RuntimeError("no GPU here")
        from diffusers import DiffusionPipeline

        self.options = options
        self.pipe = DiffusionPipeline.from_pretrained(model, dtype=torch.float32)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, prompt, params):
        media = prompt.get("multi_modal_data", {})
        args = {
            "prompt": prompt["prompt"],
            "height": params.height,
            "width": params.width,
            "num_frames": params.num_frames,
            "num_inference_steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "generator": params.generator,
            "output_type": "np",
            **media,
        }
        if params.negative_prompt:
            args["negative_prompt"] = params.negative_prompt
        video = self.pipe(**args).frames[0]
        return [Out(list(video))]  # one array per frame, as export_to_video takes them
"""

FAKE_DATA = """
from dataclasses import dataclass
from typing import Any


@dataclass
class OmniDiffusionSamplingParams:
    height: int = 480
    width: int = 832
    num_frames: int = 81
    num_inference_steps: int = 50
    guidance_scale: float = 5.0
    negative_prompt: str | None = None
    generator: Any = None
"""


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return wan22_i2v(tmp_path_factory.mktemp("wan") / "pipe")


@pytest.fixture(scope="module")
def fake_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("fake")
    pkg = root / "vllm_omni"
    (pkg / "inputs").mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent(FAKE_INIT))
    (pkg / "inputs" / "__init__.py").write_text("")
    (pkg / "inputs" / "data.py").write_text(textwrap.dedent(FAKE_DATA))
    (root / "vllm").mkdir()
    (root / "vllm" / "__init__.py").write_text("STAND_IN = True\n")
    path = os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])
    return {**os.environ, "PYTHONPATH": path}


def make_lab(checkpoint: Path, tmp_path: Path, engine: str = "auto") -> Any:
    from PIL import Image

    work = tmp_path / "work"
    (work / "examples").mkdir(parents=True)
    Image.new("RGB", (40, 40), (200, 40, 40)).save(work / "examples" / "first.png")
    config = WspxConfig.from_toml(TINY + f'[lab]\nengine = "{engine}"\n')
    return open_lab(
        str(checkpoint),
        store=tmp_path / "store",
        dtype="float32",
        device="cpu",
        workdir=work,
        config=config,
    )


def with_omni(lab: Any, root: Path, env: dict[str, str]) -> OmniRenderer:
    options, _ = options_for(lab.pipe)
    renderer = OmniRenderer(sys.executable, root, options=options, env=env, start_timeout=300)
    lab.renderer = renderer
    return renderer


def render(lab: Any, **kw: Any) -> Any:
    return lab.render("an anime cat", image="examples/first.png", preset="tiny", **kw)


class TestOmni:
    def test_renders_what_diffusers_renders_before_and_after_an_edit(
        self, checkpoint: Path, tmp_path: Path, fake_env: dict[str, str]
    ) -> None:
        lab = make_lab(checkpoint, tmp_path)
        renderer = with_omni(lab, tmp_path / "omni", fake_env)
        try:
            base = render(lab)
            assert renderer.starts == 1
            assert renderer.dropped == {"boundary_ratio"}  # this stand-in does not take it
            status = lab.status().summary
            assert "engine: vLLM-Omni renders" in status
            assert "this vLLM-Omni takes no boundary_ratio" in status
            again = render(lab, seed=7)
            assert renderer.starts == 1  # same weights: no restart
            assert "cached" not in again.summary

            lab.edit.scale("proj_out", factor=3.0)
            edited = render(lab)
            assert renderer.starts == 2  # the edit restarted it on the edited weights
            folder = next((tmp_path / "omni").glob("weights-*"))
            assert (folder / "transformer_2").is_symlink()  # untouched: linked
            assert (folder / "transformer" / "config.json").is_symlink()
            shards = list((folder / "transformer").glob("*.safetensors"))
            assert shards
            assert not any(s.is_symlink() for s in shards)  # the touched shard is rewritten
            assert edited.data["sheet"]["oid"] != base.data["sheet"]["oid"]

            # the lab's Diffusers renders the same frames, before and after the edit
            lab.renderer = None
            mine_edited = render(lab)
            assert mine_edited.data["sheet"]["oid"] == edited.data["sheet"]["oid"]
            lab.discard()
            mine_base = render(lab)
            assert mine_base.data["sheet"]["oid"] == base.data["sheet"]["oid"]
        finally:
            renderer.close()
        assert renderer.proc is None
        assert not list((tmp_path / "omni").glob("weights-*"))

    def test_renders_are_kept_apart_by_engine(
        self, checkpoint: Path, tmp_path: Path, fake_env: dict[str, str]
    ) -> None:
        lab = make_lab(checkpoint, tmp_path)
        renderer = with_omni(lab, tmp_path / "omni", fake_env)
        try:
            on_omni = render(lab)
        finally:
            renderer.close()
        lab.renderer = None
        on_diffusers = render(lab)
        assert "cached" not in on_diffusers.summary
        assert on_omni.data["engine"] == "vllm-omni"
        assert on_diffusers.data["engine"] == "diffusers"

    def test_auto_falls_back_to_diffusers(
        self, checkpoint: Path, tmp_path: Path, fake_env: dict[str, str]
    ) -> None:
        lab = make_lab(checkpoint, tmp_path)
        with_omni(lab, tmp_path / "omni", {**fake_env, "FAKE_OMNI_FAIL": "1"})
        result = render(lab)
        assert lab.renderer is None
        assert result.data["engine"] == "diffusers"
        assert any("vLLM-Omni failed" in n and "no GPU here" in n for n in lab.engine.notes)

    def test_vllm_omni_does_not_fall_back(
        self, checkpoint: Path, tmp_path: Path, fake_env: dict[str, str]
    ) -> None:
        lab = make_lab(checkpoint, tmp_path, engine="vllm-omni")
        with_omni(lab, tmp_path / "omni", {**fake_env, "FAKE_OMNI_FAIL": "1"})
        with pytest.raises(
            WspxError, match="vLLM-Omni did not start on pipe: RuntimeError: no GPU"
        ):
            render(lab)


class TestPlan:
    def test_where_vllm_omni_renders(
        self, checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import argparse

        from wspx import engines
        from wspx.lab import server

        def args(model: Any) -> argparse.Namespace:
            return argparse.Namespace(model=str(model), revision=None, local_only=True)

        def cfg(engine: str) -> WspxConfig:
            return WspxConfig.from_toml(f'[lab]\nengine = "{engine}"\n')

        monkeypatch.setattr(engines, "find_python", lambda engine="vllm", **_: None)
        python, why = server._plan_omni(cfg("auto"), args(checkpoint))
        assert python is None
        assert "not installed here" in why
        with pytest.raises(WspxError, match="engine = 'vllm-omni': vLLM-Omni is not installed"):
            server._plan_omni(cfg("vllm-omni"), args(checkpoint))
        assert server._plan_omni(cfg("hf"), args(checkpoint)) == (None, "")

        lm = tmp_path / "lm"  # a checkpoint folder without model_index.json
        lm.mkdir()
        (lm / "config.json").write_text("{}")
        assert server._plan_omni(cfg("auto"), args(lm)) == (None, "")
        with pytest.raises(WspxError, match="renders diffusion pipelines"):
            server._plan_omni(cfg("vllm-omni"), args(lm))

        monkeypatch.setattr(engines, "find_python", lambda engine="vllm", **_: "/x/python")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert server._plan_omni(cfg("auto"), args(checkpoint)) == ("/x/python", "")

    def test_sessions_take_the_engine(self) -> None:
        from wspx.control.sessions import check_engine_gpu, wants_vllm

        check_engine_gpu("vllm-omni", "H100")
        assert wants_vllm("vllm-omni", "H100")
        with pytest.raises(WspxError, match="engine = 'vllm-omni' needs a GPU"):
            check_engine_gpu("vllm-omni", None)
        with pytest.raises(WspxError, match="use 'auto', 'hf', 'vllm' or 'vllm-omni'"):
            check_engine_gpu("omni", "H100")

    def test_options_follow_the_pipeline(self, checkpoint: Path, tmp_path: Path) -> None:
        lab = make_lab(checkpoint, tmp_path)
        options, extra = options_for(lab.pipe)
        shift = lab.pipe.scheduler.config.get("flow_shift")
        assert options == ({"flow_shift": float(shift)} if shift is not None else {})
        ratio = lab.pipe.config.get("boundary_ratio")
        assert extra == ({"boundary_ratio": float(ratio)} if ratio is not None else {})


class TestWorkerFrames:
    def test_every_output_shape_becomes_frames(self) -> None:
        from PIL import Image

        video = np.random.default_rng(0).random((5, 8, 6, 3), dtype=np.float32)
        assert omni_worker._frames(video).shape == (5, 8, 6, 3)
        assert omni_worker._frames([video]).shape == (5, 8, 6, 3)
        assert omni_worker._frames(list(video)).shape == (5, 8, 6, 3)
        assert omni_worker._frames(video[None]).shape == (5, 8, 6, 3)
        assert omni_worker._frames(np.moveaxis(video, -1, 1)).shape == (5, 8, 6, 3)
        frames = [Image.new("RGB", (6, 8), (255, 0, 0)) for _ in range(3)]
        out = omni_worker._frames(frames)
        assert out.shape == (3, 8, 6, 3)
        assert float(out[..., 0].max()) == 1.0
        as_bytes = torch.full((2, 8, 6, 3), 255, dtype=torch.uint8)
        assert float(omni_worker._frames(as_bytes).max()) == 1.0
        half = torch.full((2, 8, 6, 3), 0.5, dtype=torch.bfloat16)
        assert float(omni_worker._frames(half).max()) == 0.5
        with pytest.raises(ValueError, match="frames of shape"):
            omni_worker._frames(np.zeros((4, 4)))
