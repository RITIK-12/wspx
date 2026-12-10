"""Loading models into the lab (§5.1.1).

1. **Resolve the source**: a local directory or a Hugging Face repo (already
   fetched into the models volume by the downloader; fetched here when run
   locally), or a custom ``nn.Module`` given as ``pkg.module:Class``.
2. **Instantiate on the meta device** to get the true parameter table at no cost.
3. **Bind the weights**; missing or unexpected keys are an error.
4. **Fingerprint**: repo, revision, modeling-code hash and checkpoint file hashes.

Base tensors that map one-to-one onto a checkpoint tensor can be re-read from
the read-only files, so the working tree's base cache may evict them.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from wspx.errors import ModelLoadError
from wspx.lab import diffusion

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


@dataclass
class Loaded:
    model: torch.nn.Module
    tokenizer: Any
    fingerprint: str
    source: str
    path: Path | None
    readable: dict[str, tuple[Path, str]] = field(default_factory=dict)
    """Parameter → (safetensors file, key) for tensors stored verbatim."""
    processor: Any = None
    """Image and video preprocessing, for vision-language models."""

    def base_reader(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        if name not in self.readable:
            raise ModelLoadError(f"{name} is not stored verbatim in the checkpoint")
        path, key = self.readable[name]
        with safe_open(str(path), framework="pt") as fh:
            tensor: torch.Tensor = fh.get_tensor(key)
        dtype = dict(self.model.named_parameters())[name].dtype
        return tensor.to(dtype)


def _load_pipeline(
    path: Path,
    source: str,
    revision: str | None,
    *,
    dtype: str,
    device: str | None,
    streamed: bool = False,
) -> Loaded:
    """A Diffusers pipeline as one module (:mod:`wspx.lab.diffusion`)."""
    from wspx.lab import devices

    torch_dtype = DTYPES.get(dtype, torch.bfloat16)
    target = devices.default(device)
    torch_dtype = devices.supported_dtype(torch_dtype, target)
    loaded = diffusion.load_pipeline(path, dtype=torch_dtype, device=target, streamed=streamed)
    return Loaded(
        loaded.pipeline, None, fingerprint(path, source, revision), source, path, loaded.readable
    )


def resolve_source(source: str, *, revision: str | None = None, local_only: bool = False) -> Path:
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - lab dependency
        raise ModelLoadError("huggingface_hub is needed to fetch models") from exc
    try:
        return Path(
            snapshot_download(
                source,
                revision=revision,
                local_files_only=local_only,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "*.py",
                    "*.model",
                    "*.txt",
                    "*.jinja",
                    "*.tiktoken",
                ],
            )
        )
    except Exception as exc:
        raise ModelLoadError(f"cannot fetch {source}: {exc}") from exc


def load_hf(
    source: str,
    *,
    revision: str | None = None,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    device: str | None = None,
    local_only: bool = False,
    attn_implementation: str | None = None,
    experts_implementation: str | None = None,
    streamed: bool = False,
) -> Loaded:
    """Load a causal LM, a vision-language model or any AutoModel, and fingerprint it.

    ``device``: where it loads (:mod:`wspx.lab.devices`; default CUDA, then MPS, then CPU).
    ``streamed`` (a Diffusers pipeline): its layer blocks stay in host memory and run on
    ``device`` one at a time, leaving the GPU to an engine beside the lab."""
    from transformers import AutoConfig

    from wspx.lab import devices

    path = resolve_source(source, revision=revision, local_only=local_only)
    if diffusion.is_pipeline(path):
        return _load_pipeline(path, source, revision, dtype=dtype, device=device, streamed=streamed)
    config = AutoConfig.from_pretrained(str(path), trust_remote_code=trust_remote_code)
    where = devices.device_map(device)
    torch_dtype: Any = DTYPES.get(dtype, "auto")
    if isinstance(torch_dtype, torch.dtype):
        torch_dtype = devices.supported_dtype(torch_dtype, where if where != "auto" else None)
    auto = _auto_class(config)
    with torch.device("meta"):
        skeleton = auto.from_config(config, trust_remote_code=trust_remote_code)
    expected = {n for n, _ in skeleton.named_parameters()}
    try:
        loaded: Any = auto.from_pretrained(
            str(path),
            dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            device_map=where,
            output_loading_info=True,
            **({"attn_implementation": attn_implementation} if attn_implementation else {}),
            **(
                {"experts_implementation": experts_implementation} if experts_implementation else {}
            ),
        )
        model, info = loaded
    except Exception as exc:
        raise ModelLoadError(f"cannot load {source}: {exc}") from exc
    missing = [k for k in info.get("missing_keys", []) if k in expected]
    unexpected = list(info.get("unexpected_keys", []))
    if missing or unexpected:
        raise ModelLoadError(
            f"{source}: checkpoint does not match the architecture "
            f"(missing {missing[:5]}, unexpected {unexpected[:5]})"
        )
    model.eval()
    tokenizer = load_tokenizer(path, trust_remote_code)
    readable = _verbatim_tensors(path, model)
    processor = _processor(path, auto, trust_remote_code) if tokenizer is not None else None
    return Loaded(
        model, tokenizer, fingerprint(path, source, revision), source, path, readable, processor
    )


def load_skeleton(
    source: str,
    *,
    revision: str | None = None,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    local_only: bool = False,
    attn_implementation: str | None = None,
    experts_implementation: str | None = None,
) -> Loaded:
    """The model without its weights: parameters on the meta device (in the dtypes loading
    gives them), buffers real. For a lab whose weights vLLM holds; values are read from the
    checkpoint as they are needed (:mod:`wspx.lab.weights`)."""
    import re

    from accelerate import init_empty_weights
    from transformers import AutoConfig

    path = resolve_source(source, revision=revision, local_only=local_only)
    config = AutoConfig.from_pretrained(str(path), trust_remote_code=trust_remote_code)
    auto = _auto_class(config)
    kwargs: dict[str, Any] = {}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if experts_implementation:
        kwargs["experts_implementation"] = experts_implementation
    try:
        with init_empty_weights(include_buffers=False):
            model = auto.from_config(
                config,
                trust_remote_code=trust_remote_code,
                dtype=DTYPES.get(dtype, torch.bfloat16),
                **kwargs,
            )
    except Exception as exc:
        raise ModelLoadError(f"cannot build {source}: {exc}") from exc
    keep = [
        *(getattr(model, "_keep_in_fp32_modules", None) or []),
        *(getattr(model, "_keep_in_fp32_modules_strict", None) or []),
    ]
    if keep:  # as from_pretrained keeps them
        pattern = re.compile("|".join(rf"((^|\.){re.escape(m)}($|\.))" for m in keep))
        for name, p in model.named_parameters():
            if pattern.search(name) and p.is_floating_point():
                p.data = p.data.float()
    from wspx.lab.weights import hollow

    with contextlib.suppress(Exception):  # a tied head is the embedding (not in the checkpoint)
        model.tie_weights()
    hollow(model)
    model.eval()
    tokenizer = load_tokenizer(path, trust_remote_code)
    processor = _processor(path, auto, trust_remote_code) if tokenizer is not None else None
    return Loaded(
        model, tokenizer, fingerprint(path, source, revision), source, path, {}, processor
    )


def float_sizes(
    source: str,
    *,
    revision: str | None = None,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    local_only: bool = False,
) -> tuple[int, int, int]:
    """Bytes the model takes loaded in ``dtype``: in all, outside its layer stacks, and its
    largest layer (from a skeleton on the meta device, before anything is loaded)."""
    from transformers import AutoConfig

    from wspx.lab.offload import sizes

    path = resolve_source(source, revision=revision, local_only=local_only)
    config = AutoConfig.from_pretrained(str(path), trust_remote_code=trust_remote_code)
    with torch.device("meta"):
        skeleton = _auto_class(config).from_config(config, trust_remote_code=trust_remote_code)
    return sizes(skeleton, DTYPES.get(dtype, torch.bfloat16))


def load_tokenizer(path: Path, trust_remote_code: bool = False) -> Any:
    """The checkpoint's tokenizer, or None when it has none.

    transformers 5 does not raise for a folder without tokenizer files: it builds an empty
    tokenizer (one entry) that encodes every string to no ids. That one counts as none, so
    prompts are asked for as token ids and exports do not ship it."""
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=trust_remote_code)
    except Exception:
        return None
    return tokenizer if usable_tokenizer(tokenizer) else None


def usable_tokenizer(tokenizer: Any) -> bool:
    """Whether a tokenizer has a vocabulary and turns plain text into ids."""
    try:
        if len(tokenizer) <= 1:
            return False
        return bool(tokenizer("hello world", add_special_tokens=False)["input_ids"])
    except Exception:
        return False


def _processor(path: Path, auto: Any, trust_remote_code: bool) -> Any:
    """The checkpoint's image/video processor, when it is a vision-language model."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if auto is not AutoModelForImageTextToText:
        return None
    try:
        return AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
            str(path), trust_remote_code=trust_remote_code
        )
    except Exception:
        return None


def _auto_class(config: Any) -> Any:
    """The Auto class that matches the checkpoint's own architecture, weights and all.

    Vision-language checkpoints (Qwen3-VL, GLM-4.1V, Qwen3.5, Gemma 3) load as
    image-text-to-text models: a text-only class would reject their vision weights,
    and several have no causal-LM class at all.
    """
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
    )

    archs = list(getattr(config, "architectures", None) or [])
    kind = getattr(config, "model_type", "")
    remote = set(getattr(config, "auto_map", None) or {})
    if any(a.endswith("ForConditionalGeneration") for a in archs) and (
        kind in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
        or "AutoModelForImageTextToText" in remote
    ):
        return AutoModelForImageTextToText
    if any(a.endswith(("ForCausalLM", "LMHeadModel", "ForConditionalGeneration")) for a in archs):
        return AutoModelForCausalLM
    return AutoModel


def load_module(spec: str, weights: str | None = None, **kwargs: Any) -> Loaded:
    """``pkg.module:Class`` plus optional safetensors weights."""
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ModelLoadError(f"{spec!r}: expected 'package.module:Class'")
    try:
        cls = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ModelLoadError(f"cannot import {spec}: {exc}") from exc
    model = cls(**kwargs)
    path: Path | None = None
    if weights:
        from safetensors.torch import load_file

        path = Path(weights)
        state = load_file(str(path))
        result = model.load_state_dict(state, strict=True)
        del result
    digest = hashlib.sha256(spec.encode())
    if path is not None:
        digest.update(_file_hash(path).encode())
    model.eval()
    readable = {n: (path, n) for n, _ in model.named_parameters()} if path is not None else {}
    return Loaded(model, None, "fp:" + digest.hexdigest(), spec, path, readable)


def fingerprint(path: Path, source: str, revision: str | None) -> str:
    """repo + revision + code hash + checkpoint file hashes.

    A Diffusers pipeline (``model_index.json``) keeps each component's weights and config in
    a subfolder, so those count too and a cached model map is never reused for different
    weights. Other folders hash as they always have: transformers loads only the top level,
    and their commits' base must not change."""
    digest = hashlib.sha256()
    digest.update(f"{source}@{revision or ''}\n".encode())
    for file in sorted(path.glob("*.py")):
        digest.update(f"code {file.name} {_file_hash(file)}\n".encode())
    for file in sorted(path.glob("*.safetensors")):
        digest.update(f"weights {file.name} {_file_hash(file)}\n".encode())
    config = path / "config.json"
    if config.exists():
        digest.update(f"config {_file_hash(config)}\n".encode())
    for file in _nested_files(path):
        rel = file.relative_to(path).as_posix()
        digest.update(f"nested {rel} {_file_hash(file)}\n".encode())
    return "fp:" + digest.hexdigest()


_NESTED = (".safetensors", ".py", ".json")


def _nested_files(path: Path) -> list[Path]:
    """A pipeline's ``model_index.json`` and the weights, code and configs in its component
    folders, hidden folders such as ``.cache`` left out; none for any other folder."""
    if not (path / "model_index.json").is_file():
        return []
    out = [path / "model_index.json"]
    for file in sorted(path.rglob("*")):
        parts = file.relative_to(path).parts
        if (
            len(parts) > 1
            and not any(part.startswith(".") for part in parts)
            and file.name.endswith(_NESTED)
            and file.is_file()
        ):
            out.append(file)
    return out


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _verbatim_tensors(path: Path, model: torch.nn.Module) -> dict[str, tuple[Path, str]]:
    """Parameters whose checkpoint tensor has the same name and shape (re-readable bases)."""
    from safetensors import safe_open

    from wspx.lab.checkpoint import index_file

    index = index_file(path)
    files: dict[str, Path] = {}
    if index is not None:
        files = {k: path / v for k, v in json.loads(index.read_text())["weight_map"].items()}
    else:
        for file in path.glob("*.safetensors"):
            with safe_open(str(file), framework="pt") as fh:
                files.update(dict.fromkeys(fh.keys(), file))
    out: dict[str, tuple[Path, str]] = {}
    shapes: dict[Path, Any] = {}
    for name, param in model.named_parameters():
        found = files.get(name)
        if found is None:
            continue
        file = found
        if file not in shapes:
            with safe_open(str(file), framework="pt") as fh:
                shapes[file] = {k: fh.get_slice(k).get_shape() for k in fh.keys()}  # noqa: SIM118
        if list(shapes[file].get(name, [])) == list(param.shape):
            out[name] = (file, name)
    return out
