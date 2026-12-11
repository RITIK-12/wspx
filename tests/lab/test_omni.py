"""Renders on vLLM-Omni beside the lab: the worker, restarts on edited weights, and the fall
back to Diffusers.

vLLM-Omni runs only on Linux GPUs, so these tests start the real worker with a stand-in
``vllm_omni`` package that renders with Diffusers on the CPU, as the lab does. Its frames
must then equal the lab's own, before and after an edit: that is what shows the edited
weights reached the engine."""

from __future__ import annotations

import json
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
from wspx.lab.engines import omni, omni_worker  # noqa: E402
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
        if os.environ.get("FAKE_OMNI_ARGS"):  # every start's arguments, one line each
            import json

            with open(os.environ["FAKE_OMNI_ARGS"], "a") as f:
                f.write(json.dumps(options, sort_keys=True) + "\\n")
        self.pipe = DiffusionPipeline.from_pretrained(model, dtype=torch.float32)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, prompt, params):
        fits = os.environ.get("FAKE_OMNI_FITS")  # the offload a render needs to fit
        if fits == "model" and not (
            self.options.get("enable_cpu_offload") or self.options.get("enable_layerwise_offload")
        ):
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.32 GiB.")
        if fits == "never":
            raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB.")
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


def with_omni(lab: Any, root: Path, env: dict[str, str], **kw: Any) -> OmniRenderer:
    options, _ = options_for(lab.pipe)
    options.update(kw.pop("options", {}))
    renderer = OmniRenderer(sys.executable, root, options=options, env=env, start_timeout=300, **kw)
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

    def test_options_reach_omni_and_key_its_renders(
        self, checkpoint: Path, tmp_path: Path, fake_env: dict[str, str]
    ) -> None:
        seen = tmp_path / "args.jsonl"
        env = {**fake_env, "FAKE_OMNI_ARGS": str(seen)}
        lab = make_lab(checkpoint, tmp_path)
        renderer = with_omni(
            lab, tmp_path / "omni", env, options={"enable_cfg_batching": True}, offload="model"
        )
        try:
            batched = render(lab)
            started = json.loads(seen.read_text().splitlines()[0])
            assert started["enable_cfg_batching"] is True
            assert started["enable_cpu_offload"] is True
            assert batched.data["engine_options"]["enable_cfg_batching"] is True
            assert "enable_cpu_offload" not in batched.data["engine_options"]  # placement only
            assert "guidance branches batched" in lab.status().summary
            assert "weights offloaded by component" in lab.status().summary

            renderer.offload = "none"  # where the weights are does not change the frames
            assert "cached" in render(lab).summary
            renderer.options["vae_use_tiling"] = True  # how they are decoded does
            assert "cached" not in render(lab).summary
        finally:
            renderer.close()

    def test_a_render_out_of_gpu_memory_offloads_more(
        self, checkpoint: Path, tmp_path: Path, fake_env: dict[str, str]
    ) -> None:
        seen = tmp_path / "args.jsonl"
        env = {**fake_env, "FAKE_OMNI_ARGS": str(seen), "FAKE_OMNI_FITS": "model"}
        lab = make_lab(checkpoint, tmp_path)
        renderer = with_omni(lab, tmp_path / "omni", env, adaptive=True)
        try:
            first = render(lab)
            assert renderer.offload == "model"
            assert renderer.starts == 2  # restarted once, on the same weights
            starts = [json.loads(line) for line in seen.read_text().splitlines()]
            assert "enable_cpu_offload" not in starts[0]
            assert starts[1]["enable_cpu_offload"] is True
            lab.renderer = None  # the same frames Diffusers renders
            assert render(lab).data["sheet"]["oid"] == first.data["sheet"]["oid"]
        finally:
            renderer.close()

    def test_offload_stops_where_it_is_told(
        self, checkpoint: Path, tmp_path: Path, fake_env: dict[str, str]
    ) -> None:
        lab = make_lab(checkpoint, tmp_path, engine="vllm-omni")
        env = {**fake_env, "FAKE_OMNI_FITS": "model"}
        renderer = with_omni(lab, tmp_path / "fixed", env)  # adaptive off: no second try
        try:
            with pytest.raises(WspxError, match="out of memory"):
                render(lab)
            assert renderer.starts == 1
        finally:
            renderer.close()
        renderer = with_omni(
            lab, tmp_path / "never", {**fake_env, "FAKE_OMNI_FITS": "never"}, adaptive=True
        )
        try:
            with pytest.raises(WspxError, match="out of memory"):
                render(lab)
            assert renderer.offload == "layer"  # tried every level, then gave up
            assert renderer.starts == 3
        finally:
            renderer.close()


GIB = 1 << 30


def section(**kw: Any) -> Any:
    from wspx.config import OmniSection

    return OmniSection(**kw)


def planned(sec: Any = None, **kw: Any) -> omni.Plan:
    facts = {"weight_bytes": 20 * GIB, "heads": 40, "gpus": 1, "gpu_bytes": 80 * GIB}
    return omni.plan(sec or section(), **{**facts, "guided": True, **kw})


class TestOmniPlan:
    def test_one_gpu_batches_the_guidance_branches(self) -> None:
        how = planned()
        assert how.options == {"enable_cfg_batching": True}
        assert (how.offload, how.adaptive) == ("none", True)

    def test_weights_that_crowd_the_gpu_start_offloaded(self) -> None:
        how = planned(weight_bytes=64 * GIB)  # Wan2.2 A14B on an 80 GB A100
        assert (how.offload, how.adaptive) == ("model", True)
        assert planned(weight_bytes=40 * GIB).offload == "none"
        assert planned(section(offload="layer")).offload == "layer"
        assert not planned(section(offload="none")).adaptive

    def test_more_gpus_split_the_guidance_then_each_step(self) -> None:
        assert planned(gpus=2).options == {"cfg_parallel_size": 2}
        assert planned(gpus=4).options == {"cfg_parallel_size": 2, "ulysses_degree": 2}
        assert planned(gpus=8).options == {"cfg_parallel_size": 2, "ulysses_degree": 4}
        assert planned(gpus=8, heads=12).options["ulysses_degree"] == 4
        assert planned(gpus=8, heads=10).options["ulysses_degree"] == 2  # divides the heads
        assert "ulysses_degree" not in planned(gpus=8, heads=None).options
        unguided = planned(gpus=2, guided=False).options
        assert unguided == {"enable_cfg_batching": True, "ulysses_degree": 2}
        assert planned(section(cfg_parallel=1, sequence_parallel=1), gpus=8).options == {
            "enable_cfg_batching": True
        }
        with pytest.raises(WspxError, match="needs 8 GPUs; this lab has 2"):
            planned(section(cfg_parallel=2, sequence_parallel=4), gpus=2)

    def test_cache_compile_tiling_and_more_options(self) -> None:
        how = planned(
            section(
                cache="cache_dit",
                cache_config={"residual_diff_threshold": 0.12},
                compile=False,
                vae_tiling=True,
                cfg_batching=False,
                options={"diffusion_attention_backend": "FLASH_ATTN"},
            )
        )
        assert how.options == {
            "cache_backend": "cache_dit",
            "cache_config": {"residual_diff_threshold": 0.12},
            "enforce_eager": True,
            "vae_use_tiling": True,
            "diffusion_attention_backend": "FLASH_ATTN",
        }

    def test_an_offload_of_its_own_is_kept(self) -> None:
        how = planned(section(options={"enable_layerwise_offload": True}), weight_bytes=64 * GIB)
        assert how.options["enable_layerwise_offload"] is True
        assert not how.adaptive

    def test_the_pipeline_size(self, checkpoint: Path, tmp_path: Path) -> None:
        lab = make_lab(checkpoint, tmp_path)
        weight_bytes, heads = omni.pipeline_size(lab.pipe)
        params = {
            id(p): p.numel()
            for m in lab.pipe.components.values()
            if isinstance(m, torch.nn.Module)
            for p in m.parameters()
        }
        assert weight_bytes == 2 * sum(params.values())
        assert heads == lab.pipe.transformer.config.num_attention_heads

    def test_the_config_section(self) -> None:
        config = WspxConfig.from_toml(
            '[lab.omni]\noffload = "model"\ncfg_parallel = 2\ncache = "cache_dit"\n'
            "[lab.omni.cache_config]\nmax_warmup_steps = 6\n"
        )
        assert config.lab.omni.offload == "model"
        assert config.lab.omni.cfg_parallel == 2
        assert config.lab.omni.cache_config == {"max_warmup_steps": 6}
        assert WspxConfig().lab.omni.sequence_parallel == "auto"
        with pytest.raises(Exception, match="cfg_parallel"):
            WspxConfig.from_toml("[lab.omni]\ncfg_parallel = 0\n")
        with pytest.raises(Exception, match="cache"):
            WspxConfig.from_toml('[lab.omni]\ncache = "tea_cache"\n')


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
