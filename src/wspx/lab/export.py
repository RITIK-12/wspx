"""Export (§5.5.3): patches, merged checkpoints, PEFT adapters, GGUF and portable bundles.

``patch`` (the default) is the shippable unit: only the checkpoint tensors an edit changed
(the changed rows or experts of each), in the checkpoint's own names and format, and a
manifest naming the base model, the commit and the hash of every tensor written. ``wspx
apply`` writes the base checkpoint with the patch in it, byte for byte what ``merged``
writes. ``merged`` writes the live tensors shard by shard (a quantized checkpoint keeps its
format), so the checkpoint is bit-identical to what was tested. ``peft`` is exact for
low-rank deltas and reports the error of a truncated SVD otherwise.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Iterator, Mapping, MutableMapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from wspx.errors import WspxError
from wspx.lab import checkpoint
from wspx.lab.ir.model_ir import ModelIR
from wspx.lab.patch import TensorDelta
from wspx.lab.tree import WorkingTree

SHARD_BYTES = 5 * 1024**3


def export_merged(
    model: torch.nn.Module,
    ir: ModelIR,
    out: Path,
    *,
    source: Path | None = None,
    tokenizer: Any = None,
    processor: Any = None,
    served: Any = None,
    shard_bytes: int = SHARD_BYTES,
    weights: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Sharded safetensors of the live weights under the checkpoint's own names and layouts
    (what transformers renamed or fused on load is turned back), plus every non-weight file
    of the source checkpoint: config, tokenizer, chat template, processor.

    With ``served`` (a checkpoint stored quantized, :mod:`wspx.lab.served`), tensors stored
    quantized are written in their format: edited ones as the lab requantized them, the
    rest as the source's own bytes. A tensor kept in promote mode is written in its loaded
    dtype, and ``hf_quant_config.json`` lists it so. ``weights``: the working tree's values
    when the lab holds no copy of the model (read a layer at a time as they are written)."""
    out.mkdir(parents=True, exist_ok=True)
    for stale in [*out.glob("*.safetensors"), *out.glob("*.safetensors.index.json")]:
        stale.unlink()
    persistent = _persistent_buffers(model)
    meta = dict(model.named_parameters())
    live: MutableMapping[str, torch.Tensor] = _Live(
        weights if weights is not None else meta,
        {n: b for n, b in model.named_buffers() if n in persistent},
    )
    shapes = {n: tuple(p.shape) for n, p in meta.items()}
    shapes.update({n: tuple(b.shape) for n, b in model.named_buffers() if n in persistent})
    promoted = [  # the parameter's own dtype says so, without reading its value
        n
        for n, t in meta.items()
        if t.dtype == torch.float32 and ir.params.get(n) and ir.params[n].dtype != "float32"
    ]
    src = checkpoint.read_source(source)
    dequantized = bool(
        src and src.quantized and getattr(model, "hf_quantizer", None) is None and served is None
    )
    quantized: list[str] = []
    kept_bf16: list[str] = []
    if served is not None:
        for name in sorted(live):
            shape = shapes[name]
            if not served.quantized(name, shape):
                continue
            if name in promoted:  # exact in fp32 here: written in the loaded dtype instead
                kept_bf16 += served.checkpoint_names(name, shape)
                live[name] = live[name].to(_dtype(ir.params[name].dtype))
                continue
            quantized.append(name)
        for name in quantized:
            del live[name]

    def stored() -> Iterator[dict[str, torch.Tensor]]:
        """Tensors stored quantized, one at a time as they are written: holding every one
        first held a quantized model's whole size in memory."""
        for name in quantized:
            shape = shapes[name]
            parts = served.stored(name) or served.source_parts(name, shape, torch.device("cpu"))
            yield {k: v.detach().cpu().contiguous() for k, v in parts.items()}

    written: dict[str, tuple[str, tuple[int, ...]]] = {}
    shards: list[list[str]] = []
    weight_map: dict[str, str] = {}
    pending: dict[str, torch.Tensor] = {}
    size = total = 0

    def flush() -> None:
        nonlocal pending, size
        if pending:
            tmp = f"part-{len(shards):05d}.safetensors"
            save_file(pending, str(out / tmp), metadata={"format": "pt", "wspx": ir.fingerprint})
            shards.append(sorted(pending))
            pending, size = {}, 0

    keep = {  # promote mode: fp32 on purpose, said so below
        c
        for n in promoted
        if n in live
        for c in checkpoint.names_in_checkpoint(model, n, shapes[n])
    }
    cast = 0
    for raw in itertools.chain(stored(), checkpoint.stream(model, live)):
        batch, recast = checkpoint.as_stored(src, raw, keep)
        cast += recast
        for name, t in batch.items():
            nbytes = t.numel() * t.element_size()
            if pending and size + nbytes > shard_bytes:
                flush()
            pending[name] = t
            size += nbytes
            total += nbytes
            written[name] = (checkpoint.st_dtype(t), tuple(t.shape))
    carried = _activation_scales(src, written) if served is not None else {}
    for name, t in carried.items():  # never edited: as the source stores them
        pending[name] = t
        total += t.numel() * t.element_size()
        written[name] = (checkpoint.st_dtype(t), tuple(t.shape))
    flush()
    files = []
    stem = src.stem if src else "model"  # loaders find the weights by the source's names
    for i, names in enumerate(shards):
        fname = (
            f"{stem}.safetensors"
            if len(shards) == 1
            else f"{stem}-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        )
        (out / f"part-{i:05d}.safetensors").rename(out / fname)
        files.append(fname)
        weight_map.update(dict.fromkeys(names, fname))
    warnings: list[str] = []
    notes: list[str] = []
    extras = sorted(src.extra_files) if src else []
    for name in extras:  # draft heads and the like: not loaded, so never edited
        shutil.copy2(src.path / name, out / name)  # type: ignore[union-attr]
    if len(shards) > 1 or extras:
        (out / f"{stem}.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
        )
    _copy_configs(
        model, out, src, dequantized=dequantized, tokenizer=tokenizer, processor=processor
    )
    if kept_bf16:
        _requant_config(out, kept_bf16)
    if extras:
        warnings.append(f"copied unedited (not part of the loaded model): {', '.join(extras)}")
    if cast:
        notes.append(
            f"{cast} tensor(s) transformers held in a wider float were written in the dtype the "
            "checkpoint stores them in"
        )
    if promoted:
        warnings.append(
            f"{len(promoted)} tensor(s) stored in fp32 (promote mode); runtimes that cast the "
            f"whole model to one dtype will round them: {', '.join(promoted[:4])}"
        )
    if kept_bf16:
        warnings.append(
            f"{len(kept_bf16)} tensor(s) stored quantized are written in bf16 (promote mode), "
            f"and hf_quant_config.json lists them so: {', '.join(kept_bf16[:3])}"
        )
    if src and dequantized:
        lowered = sorted(
            k
            for k, (dtype, _) in written.items()
            if k in src.tensors and src.tensors[k][0] != dtype
        )
        method = (src.quantization or {}).get("quant_method", "hf_quant_config.json")
        warnings.append(
            f"the source checkpoint is quantized ({method}) and was dequantized on load: "
            f"{len(lowered)} tensor(s) are written in their loaded dtype instead "
            f"({', '.join(lowered[:2])}{', …' if len(lowered) > 2 else ''}) and the "
            "quantization config is left out, so loaders read the export unquantized"
        )
    if src:
        warnings += checkpoint.compare(
            written, src, dequantized=dequantized, unquantized=set(kept_bf16)
        )
    return {
        "path": str(out),
        "files": files,
        "tensors": len(written),
        "warnings": warnings,
        "notes": notes,
        "names": "checkpoint" if src and src.tensors else "loaded",
    }


def _activation_scales(
    src: checkpoint.Source | None, written: dict[str, tuple[str, tuple[int, ...]]]
) -> dict[str, torch.Tensor]:
    """The source's activation and KV-cache scales (not weights, so not in the lab)."""
    from safetensors import safe_open

    from wspx.lab.codecs import ACTIVATION_AUX

    if src is None:
        return {}
    wanted = [k for k in src.tensors if k not in written and k.rsplit(".", 1)[-1] in ACTIVATION_AUX]
    out: dict[str, torch.Tensor] = {}
    for fname in sorted(src.weight_files):
        with safe_open(str(src.path / fname), framework="pt") as fh:
            keys = set(fh.keys())
            for k in wanted:
                if k in keys:
                    out[k] = fh.get_tensor(k)
    return out


class _Live(MutableMapping[str, torch.Tensor]):
    """Name → value, read from ``values`` when asked for (a lab without a copy of the model
    reads them from the checkpoint), with entries replaced or dropped as export goes."""

    def __init__(self, values: Mapping[str, torch.Tensor], extra: dict[str, torch.Tensor]) -> None:
        self.source = values
        self.names = [*values, *(n for n in extra if n not in values)]
        self.extra = dict(extra)
        self.set: dict[str, torch.Tensor] = {}
        self.gone: set[str] = set()

    def __getitem__(self, name: str) -> torch.Tensor:
        if name in self.gone:
            raise KeyError(name)
        if name in self.set:
            return self.set[name]
        if name in self.extra:
            return self.extra[name]
        value: torch.Tensor = self.source[name]
        return value

    def __setitem__(self, name: str, value: torch.Tensor) -> None:
        self.set[name] = value
        self.gone.discard(name)

    def __delitem__(self, name: str) -> None:
        self.gone.add(name)
        self.set.pop(name, None)

    def __iter__(self) -> Iterator[str]:
        return (n for n in self.names if n not in self.gone)

    def __len__(self) -> int:
        return len(self.names) - len(self.gone)


def _dtype(name: str) -> torch.dtype:
    dtype: torch.dtype = getattr(torch, name)
    return dtype


def _requant_config(out: Path, kept: list[str]) -> None:
    """Move tensors written unquantized out of their group in ``hf_quant_config.json``."""
    path = out / "hf_quant_config.json"
    if not path.is_file():
        return
    config = json.loads(path.read_text())
    groups = config.get("model", {}).get("parameter_groups", [])
    moved = set(kept)
    for g in groups:
        g["tensors"] = [t for t in g.get("tensors", []) if t not in moved]
    plain = next(
        (
            g
            for g in groups
            if g.get("compute_dtype") == "bfloat16" and not g.get("weight_block_shape")
        ),
        None,
    )
    if plain is None:
        plain = {
            "compute_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "required_activation_quantization": None,
            "tensors": [],
            "weight_block_shape": [],
            "weight_transform": "cast",
        }
        groups.append(plain)
    plain["tensors"] = sorted({*plain["tensors"], *moved})
    path.write_text(json.dumps(config, indent=2) + "\n")


def _persistent_buffers(model: torch.nn.Module) -> set[str]:
    out = set()
    for mod_name, module in model.named_modules():
        for name, _ in module.named_buffers(recurse=False):
            if name not in getattr(module, "_non_persistent_buffers_set", set()):
                out.add(f"{mod_name}.{name}" if mod_name else name)
    return out


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".h5", ".msgpack")


def _copy_configs(
    model: torch.nn.Module,
    out: Path,
    src: checkpoint.Source | None,
    *,
    dequantized: bool = False,
    tokenizer: Any = None,
    processor: Any = None,
) -> None:
    """Every non-weight file of the source (config, tokenizer, templates, processor), or,
    without one, what the loaded objects can save."""
    if src is not None:
        for path in sorted(src.path.rglob("*")):
            rel = path.relative_to(src.path)
            if (
                not path.is_file()
                or rel.parts[0].startswith(".")
                or path.name.endswith(WEIGHT_SUFFIXES)
                or path.name.endswith((".safetensors.index.json", ".bin.index.json"))
                or (dequantized and path.name == "hf_quant_config.json")
            ):
                continue
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out / rel)
        if dequantized and (out / "config.json").is_file():
            config = json.loads((out / "config.json").read_text())
            config.pop("quantization_config", None)
            for sub in config.values():  # a VLM's text config can carry its own
                if isinstance(sub, dict):
                    sub.pop("quantization_config", None)
            (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    config = getattr(model, "config", None)
    if config is not None and not (out / "config.json").exists():
        config.save_pretrained(str(out))
        if getattr(model, "hf_quantizer", None) is None:  # the weights are not quantized
            saved = json.loads((out / "config.json").read_text())
            if saved.pop("quantization_config", None) is not None:
                (out / "config.json").write_text(json.dumps(saved, indent=2) + "\n")
    generation = getattr(model, "generation_config", None)
    if generation is not None and not (out / "generation_config.json").exists():
        # a generation config that does not validate is not worth failing the export over
        with contextlib.suppress(Exception):
            generation.save_pretrained(str(out))
    saved_by = (
        (tokenizer, ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")),
        (processor, ("preprocessor_config.json", "processor_config.json")),
    )
    for obj, files in saved_by:
        if obj is None or not hasattr(obj, "save_pretrained"):
            continue
        if not any((out / f).exists() for f in files):
            # one that cannot save leaves the rest of the export usable
            with contextlib.suppress(Exception):
                obj.save_pretrained(str(out))


def export_peft(
    model: torch.nn.Module,
    ir: ModelIR,
    tree: WorkingTree,
    out: Path,
    *,
    base_model: str | None = None,
    max_rank: int = 64,
) -> dict[str, Any]:
    """A PEFT LoRA adapter equal to the working tree's edits (exact for low-rank deltas)."""
    tensors: dict[str, torch.Tensor] = {}
    ranks: dict[str, int] = {}
    errors: dict[str, float] = {}
    fan_in_fan_out: set[bool] = set()
    state = tree.state
    names = sorted(set(state.merged) | set(state.adapter))
    if not names:
        raise WspxError("nothing to export: the working tree has no edits")
    for name in names:
        role = ir.primary_role(name)
        info = ir.params[name]
        deltas = [
            tree.delta(o) for o in (*state.merged.get(name, ()), *state.adapter.get(name, ()))
        ]
        if _restored(tree, name):
            continue  # patches that cancel out (say, a transplant back to base) change nothing
        module = model.get_submodule(info.module)
        if (
            len(info.shape) != 2
            or role is None
            or role.in_dim is None
            or not hasattr(module, "weight")
            or name.rpartition(".")[2] != "weight"
        ):
            kind = f"{type(module).__name__} {role.kind}" if role else type(module).__name__
            raise WspxError(
                f"{name}: PEFT LoRA export covers linear-layer weights, and this is a {kind}; "
                "export merged (the full weights) or bundle instead"
            )
        b, a, err = _lora_factors(deltas, info.shape, role.in_dim, max_rank)
        flip = role.in_dim == 0
        fan_in_fan_out.add(flip)
        key = f"base_model.model.{info.module}"
        tensors[f"{key}.lora_A.weight"] = a.contiguous()
        tensors[f"{key}.lora_B.weight"] = b.contiguous()
        ranks[info.module] = a.shape[0]
        if err > 0:
            errors[name] = err
    if not tensors:
        raise WspxError("nothing to export: the working tree's patches cancel out")
    if len(fan_in_fan_out) > 1:
        raise WspxError(
            "edits mix nn.Linear and Conv1D layouts; PEFT needs one fan_in_fan_out setting"
        )
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    r = max(ranks.values())
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": r,
        "rank_pattern": ranks,
        "alpha_pattern": ranks,
        "target_modules": sorted(ranks),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": fan_in_fan_out.pop(),
        "inference_mode": True,
        "task_type": "CAUSAL_LM" if ir.is_lm else None,
        "init_lora_weights": True,
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return {"path": str(out), "modules": sorted(ranks), "ranks": ranks, "svd_error": errors}


def _restored(tree: WorkingTree, name: str) -> bool:
    """Whether ``name``'s patches cancel out (and add no adapter).

    Cancelled patches can leave float32 rounding residue (a transplant back to base is
    computed against the rounded weight), so "cancel" means below float32 resolution.
    """
    state = tree.state
    if state.adapter.get(name):
        return False
    weight = tree.materialize_state(name, state, dtype=torch.float32)
    base = tree.base(name).float()
    eps = torch.finfo(torch.float32).eps
    return float((weight - base).abs().max()) <= 4 * eps * float(base.abs().max())


def _lora_factors(
    deltas: list[TensorDelta], shape: tuple[int, ...], in_dim: int, max_rank: int
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """``ΔW = B A`` in PEFT's convention (B [out, r], A [r, in]); exact when every delta is low-rank."""
    if all(d.kind == "lowrank" and d.index is None for d in deltas):
        us, vs = [], []
        for d in deltas:
            assert d.u is not None
            assert d.v is not None
            us.append(d.u * d.scale)
            vs.append(d.v)
        u, v = torch.cat(us, dim=1), torch.cat(vs, dim=1)
        # Stored blocks are u (dim 0) ⊗ v (dim 1). PEFT wants B [out, r] and A [r, in] with
        # ΔW = B A for nn.Linear ([out, in]) and ΔW = (B A)ᵀ for Conv1D ([in, out]).
        b, a = (u, v.T) if in_dim == 1 else (v, u.T)
        return b.float(), a.float(), 0.0
    full = torch.zeros(shape)
    for d in deltas:
        d.add_into(full)
    mat = full if in_dim == 1 else full.T  # always factor the [out, in] matrix
    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    r = int(min(max_rank, int((s > 1e-7 * s.max()).sum()) or 1))
    b = u[:, :r] * s[:r]
    a = vh[:r]
    err = float((mat - b @ a).norm() / mat.norm().clamp_min(1e-30))
    return b, a, err


def export_gguf(merged_dir: Path, out_file: Path, *, outtype: str = "auto") -> dict[str, Any]:
    """Convert a merged export with llama.cpp's ``convert_hf_to_gguf.py``."""
    script = _find_converter()
    cmd = [
        sys.executable,
        str(script),
        str(merged_dir),
        "--outfile",
        str(out_file),
        "--outtype",
        outtype,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise WspxError(f"GGUF conversion failed:\n{proc.stderr[-2000:]}")
    return {"path": str(out_file)}


def _find_converter() -> Path:
    root = os.environ.get("LLAMA_CPP_DIR")
    candidates = [Path(root) / "convert_hf_to_gguf.py"] if root else []
    found = shutil.which("convert_hf_to_gguf.py")
    if found:
        candidates.append(Path(found))
    for path in candidates:
        if path.is_file():
            return path
    raise WspxError("GGUF export needs llama.cpp: set LLAMA_CPP_DIR to a llama.cpp checkout")


def export_bundle(
    objects: dict[str, bytes], manifest: dict[str, Any], out_file: Path
) -> dict[str, Any]:
    """A portable tarball: manifest plus every object needed to rebuild the commit on its base."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    import io

    with tarfile.open(out_file, "w:gz") as tar:
        data = json.dumps(manifest, indent=2, sort_keys=True).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        for oid, blob in sorted(objects.items()):
            info = tarfile.TarInfo(f"objects/{oid.removeprefix('sha256:')}")
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
    return {"path": str(out_file), "objects": len(objects)}


# --------------------------------------------------------------------------- patches

PATCH_FORMAT = "wspx.patch/1"
PATCH_FILE = "patch.safetensors"
MANIFEST = "manifest.json"
_ROWS_AT_MOST = 0.5
"""A tensor whose changed rows are more than this share of it is kept whole."""


def tensor_digest(t: torch.Tensor) -> str:
    """sha256 of a tensor's bytes as stored (dtype and shape are in the manifest)."""
    data = t.detach().cpu().contiguous()
    if data.dtype in (torch.bfloat16,) or str(data.dtype).startswith("torch.float8"):
        data = data.view(torch.uint8) if data.element_size() == 1 else data.view(torch.int16)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def _source_tensors(src: checkpoint.Source, names: list[str]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    for fname in sorted(src.weight_files):
        with safe_open(str(src.path / fname), framework="pt") as fh:
            keys = set(fh.keys())
            for n in names:
                if n in keys and n not in out:
                    out[n] = fh.get_tensor(n)
    return out


def export_patch(
    model: torch.nn.Module,
    ir: ModelIR,
    out: Path,
    *,
    changed: list[str],
    weights: Mapping[str, torch.Tensor],
    source: Path,
    served: Any = None,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """The checkpoint tensors the working tree changes, against the source checkpoint: the
    rows (or experts) that differ, in the checkpoint's names and stored format."""
    src = checkpoint.read_source(source)
    if src is None or not src.tensors:
        raise WspxError("a patch needs the base checkpoint's safetensors to diff against")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(model.named_parameters())
    shapes = {n: tuple(p.shape) for n, p in meta.items()}
    produced: dict[str, torch.Tensor] = {}
    promoted = {
        n
        for n in changed
        if n in meta and meta[n].dtype == torch.float32 and ir.params[n].dtype != "float32"
    }

    def quantized(name: str) -> bool:
        return bool(served is not None and served.quantized(name, shapes[name]))

    plain_changed = []
    for name in changed:
        shape = shapes[name]
        if quantized(name) and name not in promoted:
            parts = served.stored(name) or served.source_parts(name, shape, torch.device("cpu"))
            produced.update({k: v.detach().cpu().contiguous() for k, v in parts.items()})
        else:
            plain_changed.append(name)
    # a whole layer at a time: a checkpoint tensor transformers split or fused on load needs
    # its partners (unchanged tensors convert back to the base's bytes and are left out)
    group_of = {n: g for g in checkpoint.groups(sorted(shapes)) for n in g}
    needed = {m for n in plain_changed for m in group_of.get(n, [n])}
    plain = {
        n: weights[n]
        for n in sorted(needed)
        if n in shapes and (n in plain_changed or not quantized(n))
    }
    for batch in checkpoint.stream(model, plain):
        cast, _ = checkpoint.as_stored(src, batch)
        produced.update(cast)
    base = _source_tensors(src, sorted(produced))
    tensors: dict[str, torch.Tensor] = {}
    entries: list[dict[str, Any]] = []
    for name in sorted(produced):
        new = produced[name]
        entry: dict[str, Any] = {
            "name": name,
            "dtype": checkpoint.st_dtype(new),
            "shape": list(new.shape),
            "sha256": tensor_digest(new),
        }
        old = base.get(name)
        if old is not None and tuple(old.shape) == tuple(new.shape) and old.dtype == new.dtype:
            if torch.equal(old, new):
                continue
            if new.dim() >= 2:
                mask = old != new
                differs = mask.reshape(new.shape[0], -1).any(dim=1)
                rows = differs.nonzero().flatten().tolist()
                if len(rows) <= _ROWS_AT_MOST * new.shape[0]:  # rows, or experts
                    entry["rows"] = rows
                    tensors[name] = new[rows].contiguous()
                    entries.append(entry)
                    continue
                if new.dim() == 2:  # input features (a column edit changes every row)
                    cols = mask.any(dim=0).nonzero().flatten().tolist()
                    if len(cols) <= _ROWS_AT_MOST * new.shape[1]:
                        entry["cols"] = cols
                        tensors[name] = new[:, cols].contiguous()
                        entries.append(entry)
                        continue
        elif old is None:
            entry["new"] = True
        tensors[name] = new
        entries.append(entry)
    save_file(tensors, str(out / PATCH_FILE), metadata={"format": PATCH_FORMAT})
    full = {
        **manifest,
        "format": PATCH_FORMAT,
        "tensors": entries,
        "promoted": sorted(promoted),
    }
    (out / MANIFEST).write_text(json.dumps(full, indent=2, sort_keys=True))
    nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
    return {
        "path": str(out),
        "files": [PATCH_FILE, MANIFEST],
        "tensors": len(entries),
        "bytes": nbytes,
        "warnings": [],
        "notes": [
            f"{len(entries)} checkpoint tensor(s), {nbytes / 2**20:.1f} MB; `wspx apply` writes "
            "the base with it"
        ],
    }


def apply_patch(base: Path, patch_dir: Path, out: Path, *, link: bool = False) -> dict[str, Any]:
    """The base checkpoint with a patch in it, in ``out``: shards the patch touches are
    rewritten, the rest copied (``link``: linked to the base's files). Every patched tensor's
    hash is checked against the manifest."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    manifest = json.loads((patch_dir / MANIFEST).read_text())
    if manifest.get("format") == PIPELINE_PATCH_FORMAT:
        return _apply_pipeline_patch(base, patch_dir, out, manifest, link=link)
    if manifest.get("format") != PATCH_FORMAT:
        raise WspxError(f"{patch_dir}: not a wspx patch ({manifest.get('format')})")
    src = checkpoint.read_source(base)
    if src is None or not src.tensors:
        raise WspxError(f"{base}: no safetensors checkpoint here")
    stored = load_file(str(patch_dir / PATCH_FILE))
    entries = {e["name"]: e for e in manifest["tensors"]}
    missing = [n for n, e in entries.items() if n not in src.tensors and not e.get("new")]
    if missing:
        raise WspxError(f"the base has no {missing[0]}: is it the model this patch was made on?")
    out.mkdir(parents=True, exist_ok=True)
    where: dict[str, str] = {}
    for fname in sorted(src.weight_files):
        with safe_open(str(src.path / fname), framework="pt") as fh:
            for k in fh.keys():  # noqa: SIM118 - safe_open is not a mapping
                where[k] = fname
    touched = {where[n] for n in entries if n in where}
    new_only = [n for n in entries if n not in where]
    for item in src.path.iterdir():
        if item.is_file() and item.name not in touched and not (out / item.name).exists():
            _place(item, out / item.name, link=link)
    checked = 0
    for fname in sorted(touched):
        with safe_open(str(src.path / fname), framework="pt") as fh:
            metadata = fh.metadata()
            tensors = {k: fh.get_tensor(k) for k in fh.keys()}  # noqa: SIM118
        for name, e in entries.items():
            if where.get(name) != fname:
                continue
            value = stored[name]
            if "rows" in e:
                full = tensors[name].clone()
                full[e["rows"]] = value.to(full.dtype)
                value = full
            elif "cols" in e:
                full = tensors[name].clone()
                full[:, e["cols"]] = value.to(full.dtype)
                value = full
            if tensor_digest(value) != e["sha256"]:
                raise WspxError(f"{name}: the patched tensor's hash differs from the manifest's")
            tensors[name] = value
            checked += 1
        save_file(tensors, str(out / fname), metadata=metadata)
    if new_only:
        extra = {n: stored[n] for n in new_only}
        save_file(extra, str(out / "patch-extra.safetensors"), metadata={"format": "pt"})
        index = out / src.index_name
        if index.exists():
            data = json.loads(index.read_text())
            data["weight_map"].update(dict.fromkeys(new_only, "patch-extra.safetensors"))
            index.write_text(json.dumps(data, indent=2))
    return {"path": str(out), "tensors": checked + len(new_only), "shards": len(touched)}


# --------------------------------------------------------------------------- diffusion pipelines

PIPELINE_PATCH_FORMAT = "wspx.pipeline-patch/1"
"""A patch of a Diffusers pipeline: one wspx patch per component folder that changed."""


class _Prefixed(Mapping[str, torch.Tensor]):
    """A component's view of the pipeline's weights, under the component's own names."""

    def __init__(self, weights: Mapping[str, torch.Tensor], prefix: str) -> None:
        self.weights = weights
        self.prefix = prefix

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.weights[self.prefix + name]

    def __iter__(self) -> Iterator[str]:
        n = len(self.prefix)
        return (k[n:] for k in self.weights if k.startswith(self.prefix))

    def __len__(self) -> int:
        return sum(1 for _ in self)


class _ComponentIR:
    """What the exporters read from the IR (``params`` and ``fingerprint``), for one
    component under its own names."""

    def __init__(self, ir: ModelIR, prefix: str) -> None:
        n = len(prefix)
        self.params = {k[n:]: v for k, v in ir.params.items() if k.startswith(prefix)}
        self.fingerprint = ir.fingerprint


def _components(model: torch.nn.Module) -> list[str]:
    return list(getattr(model, "components", {}))


def _copy_pipeline_files(
    source: Path, out: Path, components: list[str], *, link: bool = False
) -> None:
    """Everything in the pipeline folder that is not one of ``components``:
    ``model_index.json``, the scheduler, the tokenizer (``link``: linked, not copied)."""
    out.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.iterdir()):
        if item.name.startswith(".") or item.name in components:
            continue
        _place(item, out / item.name, link=link)


def _place(item: Path, target: Path, *, link: bool) -> None:
    """A file or folder of the base in the output: a link to it, or a copy."""
    if link:
        os.symlink(item.resolve(), target, target_is_directory=item.is_dir())
    elif item.is_dir():
        shutil.copytree(item, target, dirs_exist_ok=True)
    else:
        shutil.copy2(item, target)


def export_pipeline_merged(
    model: torch.nn.Module,
    ir: ModelIR,
    out: Path,
    *,
    source: Path,
    weights: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """The whole pipeline folder with the live weights: each component in its own folder under
    Diffusers' (or transformers') own file names, the rest copied, so
    ``DiffusionPipeline.from_pretrained`` loads it."""
    components = _components(model)
    _copy_pipeline_files(source, out, components)
    warnings: list[str] = []
    files: list[str] = []
    for name in components:
        prefix = name + "."
        info = export_merged(
            getattr(model, name),
            _ComponentIR(ir, prefix),  # type: ignore[arg-type]
            out / name,
            source=source / name if (source / name).is_dir() else None,
            weights=_Prefixed(weights, prefix) if weights is not None else None,
        )
        warnings += [f"{name}: {w}" for w in info.get("warnings", [])]
        files += [f"{name}/{f}" for f in info.get("files", [])]
    return {"path": str(out), "files": files, "components": components, "warnings": warnings}


def export_pipeline_patch(
    model: torch.nn.Module,
    ir: ModelIR,
    out: Path,
    *,
    changed: list[str],
    weights: Mapping[str, torch.Tensor],
    source: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """One patch per component that changed, in ``out/<component>``, against the component's
    folder; ``wspx apply`` writes the pipeline with them."""
    out.mkdir(parents=True, exist_ok=True)
    parts: dict[str, dict[str, Any]] = {}
    for name in _components(model):
        prefix = name + "."
        mine = [n[len(prefix) :] for n in changed if n.startswith(prefix)]
        if not mine:
            continue
        if not (source / name).is_dir():
            raise WspxError(f"the base pipeline has no {name}/ folder to diff against")
        parts[name] = export_patch(
            getattr(model, name),
            _ComponentIR(ir, prefix),  # type: ignore[arg-type]
            out / name,
            changed=mine,
            weights=_Prefixed(weights, prefix),
            source=source / name,
            manifest={**manifest, "component": name},
        )
    full = {**manifest, "format": PIPELINE_PATCH_FORMAT, "components": sorted(parts)}
    (out / MANIFEST).write_text(json.dumps(full, indent=2, sort_keys=True))
    tensors = sum(int(p["tensors"]) for p in parts.values())
    nbytes = sum(int(p["bytes"]) for p in parts.values())
    return {
        "path": str(out),
        "files": [MANIFEST, *(f"{c}/{f}" for c, p in parts.items() for f in p["files"])],
        "tensors": tensors,
        "bytes": nbytes,
        "warnings": [],
        "notes": [
            f"{tensors} tensor(s) in {len(parts)} component(s) ({', '.join(sorted(parts))}), "
            f"{nbytes / 2**20:.1f} MB; `wspx apply` writes the pipeline with it"
        ],
    }


def _apply_pipeline_patch(
    base: Path, patch_dir: Path, out: Path, manifest: dict[str, Any], *, link: bool = False
) -> dict[str, Any]:
    components = list(manifest.get("components", []))
    missing = [c for c in components if not (base / c).is_dir()]
    if missing:
        raise WspxError(f"the base pipeline has no {missing[0]}/: is it the one this was made on?")
    _copy_pipeline_files(base, out, components, link=link)
    tensors = shards = 0
    for name in components:
        info = apply_patch(base / name, patch_dir / name, out / name, link=link)
        tensors += int(info["tensors"])
        shards += int(info["shards"])
    return {"path": str(out), "tensors": tensors, "shards": shards, "components": components}
