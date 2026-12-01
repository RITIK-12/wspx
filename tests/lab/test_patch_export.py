"""The patch is the shippable unit: only the changed tensors (their changed rows), a
manifest, and ``wspx apply`` writing the base with it, byte for byte what ``merged`` writes.

Seen in the experiment: the median edit touched 0.002% of the parameters, but the only
export that could leave the lab was a full copy of the model, and none could leave it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
from safetensors.torch import load_file

from tests.lab.test_session import tiny_llama
from wspx.errors import WspxError
from wspx.lab.export import MANIFEST, PATCH_FILE, apply_patch
from wspx.lab.sdk import open_lab


def tensors(folder: Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for f in sorted(folder.glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


@pytest.mark.parametrize("weights", ["resident", "checkpoint"])
def test_a_patch_applied_to_the_base_is_the_merged_export(tmp_path: Path, weights: str) -> None:
    ckpt = tmp_path / "base"
    # stored as the lab holds it (bf16): a patch is exact against the checkpoint it was made on
    tiny_llama().to(torch.bfloat16).save_pretrained(ckpt)
    (tmp_path / "work").mkdir()
    lab = open_lab(str(ckpt), store=tmp_path / "store", workdir=tmp_path / "work", weights=weights)
    lab.edit.scale("L1.mlp.down", factor=1.5, units=[3, 7])
    lab.commit("two columns")
    lab.edit.scale("L2.self_attn.o_proj", factor=0.5)
    out = lab.export("patch", str(tmp_path / "p"))
    assert out.ok, out.summary
    manifest = json.loads((tmp_path / "p" / MANIFEST).read_text())
    assert manifest["format"] == "wspx.patch/1"
    assert manifest["commit"]
    assert manifest["staged"] == 1
    names = {e["name"] for e in manifest["tensors"]}
    assert names == {
        "model.layers.1.mlp.down_proj.weight",
        "model.layers.2.self_attn.o_proj.weight",
    }
    stored = load_file(str(tmp_path / "p" / PATCH_FILE))
    down = next(e for e in manifest["tensors"] if "down_proj" in e["name"])
    assert down["cols"] == [3, 7]
    assert stored[down["name"]].shape == (48, 2)
    lab.export("merged", str(tmp_path / "m"))
    apply_patch(ckpt, tmp_path / "p", tmp_path / "applied")
    applied, merged = tensors(tmp_path / "applied"), tensors(tmp_path / "m")
    assert set(applied) == set(merged)
    for name, t in merged.items():
        assert torch.equal(applied[name], t), name


def test_apply_refuses_a_patch_for_another_model(tmp_path: Path) -> None:
    ckpt = tmp_path / "base"
    tiny_llama().save_pretrained(ckpt)
    (tmp_path / "work").mkdir()
    lab = open_lab(str(ckpt), store=tmp_path / "store", workdir=tmp_path / "work")
    lab.edit.scale("L1.mlp.down", factor=1.5)
    lab.export("patch", str(tmp_path / "p"))
    manifest = json.loads((tmp_path / "p" / MANIFEST).read_text())
    manifest["tensors"][0]["sha256"] = "0" * 64
    (tmp_path / "p" / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(WspxError, match="hash differs"):
        apply_patch(ckpt, tmp_path / "p", tmp_path / "bad")


def test_an_export_runs_outside_the_lab_from_the_store_alone(tmp_path: Path) -> None:
    """The exporter (a function of its own on Modal) reads the store read-only and the base
    from the models volume, and writes to the exports volume."""
    from wspx.cloud.exporter import list_exports, run_export

    ckpt = tmp_path / "base"
    tiny_llama().to(torch.bfloat16).save_pretrained(ckpt)
    (tmp_path / "work").mkdir()
    lab = open_lab(str(ckpt), store=tmp_path / "store", workdir=tmp_path / "work", session="s_1")
    lab.edit.scale("L1.mlp.down", factor=1.5)
    lab.commit("one")
    lab.edit.scale("L2.mlp.down", factor=1.5)  # staged: part of HEAD's working tree
    before = sorted(p.relative_to(tmp_path / "store") for p in (tmp_path / "store").rglob("*"))
    info = run_export(
        {"session": "s_1", "model": str(ckpt), "kind": "patch", "name": "first"},
        store_root=str(tmp_path / "store"),
        exports=tmp_path / "exports",
    )
    after = sorted(p.relative_to(tmp_path / "store") for p in (tmp_path / "store").rglob("*"))
    assert before == after  # the store is only read
    assert set(info["files"]) >= {"manifest.json", "patch.safetensors"}
    manifest = json.loads((tmp_path / "exports" / "s_1" / "first" / "manifest.json").read_text())
    assert len(manifest["tensors"]) == 2
    assert manifest["staged"] == 1
    assert list_exports("s_1", exports=tmp_path / "exports")[0]["name"] == "first"
    with pytest.raises(WspxError, match="exists already"):
        run_export(
            {"session": "s_1", "model": str(ckpt), "name": "first"},
            store_root=str(tmp_path / "store"),
            exports=tmp_path / "exports",
        )
