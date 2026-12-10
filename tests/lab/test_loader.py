"""Loading checkpoints: tokenizers that are not there, fingerprints and weight-file names."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from wspx.errors import WspxError
from wspx.lab import checkpoint
from wspx.lab.loader import fingerprint, load_hf, load_tokenizer, usable_tokenizer
from wspx.lab.text import Text

transformers = pytest.importorskip("transformers")


def tiny_qwen3(path: Path) -> Path:
    """A Qwen3 checkpoint saved without tokenizer files (transformers 5 then builds an empty
    tokenizer for it instead of raising)."""
    cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    transformers.AutoModelForCausalLM.from_config(cfg).save_pretrained(str(path))
    return path


def word_tokenizer(path: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(
        str(path)
    )


class TestTokenizer:
    def test_a_checkpoint_without_tokenizer_files_has_none(self, tmp_path: Path) -> None:
        path = tiny_qwen3(tmp_path / "m")
        assert load_tokenizer(path) is None
        assert load_hf(str(path), dtype="float32").tokenizer is None

    def test_a_real_tokenizer_is_kept(self, tmp_path: Path) -> None:
        path = tiny_qwen3(tmp_path / "m")
        word_tokenizer(path)
        tokenizer = load_tokenizer(path)
        assert tokenizer is not None
        assert tokenizer("hello world", add_special_tokens=False)["input_ids"] == [1, 2]

    def test_usable_tokenizer(self) -> None:
        class Stub:
            def __init__(self, size: int, ids: list[int]) -> None:
                self.size, self.out = size, ids

            def __len__(self) -> int:
                return self.size

            def __call__(self, text: str, **_: Any) -> dict[str, list[int]]:
                return {"input_ids": self.out}

        assert not usable_tokenizer(Stub(1, [5]))
        assert not usable_tokenizer(Stub(100, []))
        assert usable_tokenizer(Stub(100, [5, 6]))
        assert not usable_tokenizer(object())


class TestEmptyPrompt:
    def test_text_that_encodes_to_nothing_names_the_tokenizer(self) -> None:
        class Empty:
            pad_token_id = 0
            eos_token_id = None

            def __call__(self, text: str, **_: Any) -> dict[str, list[int]]:
                return {"input_ids": []}

        with pytest.raises(WspxError, match=r"prompt 1 \('hi'\) encodes to no token ids"):
            Text(Empty()).batch([[1, 2], "hi"])

    def test_an_empty_token_list_is_named(self) -> None:
        with pytest.raises(WspxError, match=r"prompt 0 \(\[\]\) is empty"):
            Text(None).batch([[]])


def _write(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class TestFingerprint:
    def test_a_pipeline_hashes_its_component_folders(self, tmp_path: Path) -> None:
        _write(tmp_path / "model_index.json", b"{}")
        weights = tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"
        _write(weights, b"a")
        _write(tmp_path / "transformer" / "config.json", b"{}")
        before = fingerprint(tmp_path, "wan", None)
        weights.write_bytes(b"b")
        changed = fingerprint(tmp_path, "wan", None)
        assert changed != before
        (tmp_path / "transformer" / "config.json").write_bytes(b'{"x": 1}')
        assert fingerprint(tmp_path, "wan", None) != changed

    def test_hidden_folders_do_not_count(self, tmp_path: Path) -> None:
        _write(tmp_path / "model_index.json", b"{}")
        before = fingerprint(tmp_path, "wan", None)
        _write(tmp_path / ".cache" / "huggingface" / "x.json", b"{}")
        assert fingerprint(tmp_path, "wan", None) == before

    def test_other_folders_hash_only_the_top_level(self, tmp_path: Path) -> None:
        # transformers loads only the top level, and existing commits' base must not change
        _write(tmp_path / "model.safetensors", b"a")
        _write(tmp_path / "config.json", b"{}")
        before = fingerprint(tmp_path, "llama", None)
        _write(tmp_path / "original" / "params.json", b"{}")
        assert fingerprint(tmp_path, "llama", None) == before
        (tmp_path / "model.safetensors").write_bytes(b"b")
        assert fingerprint(tmp_path, "llama", None) != before


class TestWeightFileNames:
    def _shards(self, path: Path, names: list[str]) -> None:
        from safetensors.torch import save_file

        path.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            save_file({f"w{i}": torch.zeros(2)}, str(path / name))

    def test_stem_from_the_index(self, tmp_path: Path) -> None:
        names = [f"diffusion_pytorch_model-0000{i}-of-00002.safetensors" for i in (1, 2)]
        self._shards(tmp_path, names)
        index = {"weight_map": {"w0": names[0], "w1": names[1]}}
        (tmp_path / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index))
        src = checkpoint.read_source(tmp_path)
        assert src is not None
        assert src.stem == "diffusion_pytorch_model"
        assert src.index_name == "diffusion_pytorch_model.safetensors.index.json"
        assert src.weight_files == set(names)
        assert set(src.tensors) == {"w0", "w1"}

    def test_stem_from_the_files(self, tmp_path: Path) -> None:
        self._shards(tmp_path, ["diffusion_pytorch_model.safetensors"])
        src = checkpoint.read_source(tmp_path)
        assert src is not None
        assert src.stem == "diffusion_pytorch_model"

    def test_mixed_names_keep_model(self, tmp_path: Path) -> None:
        self._shards(tmp_path, ["model.safetensors", "mtp.safetensors"])
        src = checkpoint.read_source(tmp_path)
        assert src is not None
        assert src.stem == "model"
