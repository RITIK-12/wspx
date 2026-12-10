"""Where the lab computes: CUDA, then MPS, then the CPU, and the tools on Apple's GPU."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.lab.test_session import NEG, POS, tiny_llama
from wspx.config import WspxConfig
from wspx.errors import WspxError
from wspx.lab import devices
from wspx.lab.sdk import open_lab

transformers = pytest.importorskip("transformers")

mps = pytest.mark.skipif(not devices.mps_available(), reason="needs an Apple GPU (MPS)")


class TestChoice:
    def test_auto_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("WSPX_DEVICE", raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert devices.default() == "cuda:0"
        assert devices.device_map() == "auto"  # spread over every GPU
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(devices, "mps_available", lambda: True)
        assert devices.default() == "mps"
        assert devices.device_map() == "mps"
        monkeypatch.setattr(devices, "mps_available", lambda: False)
        assert devices.default() == "cpu"
        assert devices.device_map() is None

    def test_override_and_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setenv("WSPX_DEVICE", "cpu")
        assert devices.default() == "cpu"
        assert devices.default("cuda:1") == "cuda:1"
        assert devices.device_map("cuda:1") == "cuda:1"
        assert devices.default("auto") == "cpu"  # [lab] device = "auto" defers to the env
        monkeypatch.setenv("WSPX_DEVICE", "auto")
        assert devices.device_map("auto") == "auto"

    def test_unavailable_or_unknown_devices_are_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(devices, "mps_available", lambda: False)
        with pytest.raises(WspxError, match="no CUDA GPU"):
            devices.default("cuda")
        with pytest.raises(WspxError, match="no Apple GPU"):
            devices.default("mps")
        with pytest.raises(WspxError, match="expected auto"):
            devices.default("tpu")

    def test_config_field(self) -> None:
        assert WspxConfig().lab.device == "auto"
        assert WspxConfig.model_validate({"lab": {"device": "cuda:2"}}).lab.device == "cuda:2"
        with pytest.raises(ValueError, match="device"):
            WspxConfig.model_validate({"lab": {"device": "gpu"}})

    def test_dtype_kept_off_mps(self) -> None:
        assert devices.supported_dtype(torch.bfloat16, "cpu") == torch.bfloat16
        assert devices.supported_dtype(torch.bfloat16, None) == torch.bfloat16


@mps
class TestOnMPS:
    def test_tools_on_an_apple_gpu(self, tmp_path: Path) -> None:
        (tmp_path / "work").mkdir()
        lab = open_lab(tiny_llama().to("mps"), store=tmp_path / "store", workdir=tmp_path / "work")
        # each tool runs on the GPU's tensors without moving them by hand
        lab.grep("colnorm > 1σ", scope="L*.mlp.down", top=3)
        lab.contrast(POS, NEG, name="d", layer=2)  # its statistic is float64
        lab.trace([1, 9, 2, 10])
        lab.activations([[1, 9, 2, 10]])
        lab.attention([1, 9, 2, 11, 40], layer="L1", top=3)
        lab.patch([1, 9, 2, 11], source="resid.L0", target="resid.L2")
        lab.generate([[1, 9, 2, 10]], max_tokens=4)
        lab.edit.project_out("dir:d", "L*.mlp.down")
        target = "L1.mlp.down"
        out_f, in_f = lab.ir.params[lab.resolve(target)[0].param].shape
        x, y = torch.randn(6, in_f), torch.randn(6, out_f)
        lab.edit.fit_write(target, inputs=x, outputs=y, rank=6, ridge=1e-8)
        new = lab.tree.params[lab.resolve(target)[0].param].float().cpu()
        assert torch.allclose(x @ new.T, y, atol=5e-2)
        lab.check()
        lab.commit("on mps")
        lab.test("canary")
        lab.export("merged", "out")
        assert (tmp_path / "work" / "out" / "model.safetensors").is_file()

    def test_a_checkpoint_loads_onto_mps(self, tmp_path: Path) -> None:
        tiny_llama().save_pretrained(str(tmp_path / "m"))
        lab = open_lab(str(tmp_path / "m"), store=tmp_path / "store", device="mps")
        assert next(lab.model.parameters()).device.type == "mps"
        lab.generate([[1, 9, 2, 10]], max_tokens=2)
