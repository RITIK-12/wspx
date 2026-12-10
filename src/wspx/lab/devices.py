"""Where the lab computes: CUDA, then Apple's MPS, then the CPU.

``[lab] device`` (or ``WSPX_DEVICE``) picks one instead: ``cpu``, ``mps``, ``cuda`` or
``cuda:N``. ``auto`` is the order above.
"""

from __future__ import annotations

import gc
import os
import re

import torch

from wspx.errors import WspxError

PATTERN = re.compile(r"^(auto|cpu|mps|cuda(:\d+)?)$")


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def default(override: str | None = None) -> str:
    """The device a lab loads its model onto: ``override``, else ``WSPX_DEVICE``, else the
    first of CUDA, MPS and the CPU this machine has."""
    chosen = override if override and override.strip().lower() != "auto" else None
    choice = (chosen or os.environ.get("WSPX_DEVICE") or "auto").strip().lower()
    if not PATTERN.match(choice):
        raise WspxError(f"device {choice!r}: expected auto, cpu, mps, cuda or cuda:N")
    if choice == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        return "mps" if mps_available() else "cpu"
    if choice.startswith("cuda") and not torch.cuda.is_available():
        raise WspxError(f"device {choice!r}: this machine has no CUDA GPU")
    if choice == "mps" and not mps_available():
        raise WspxError("device 'mps': this machine has no Apple GPU (or torch lacks MPS)")
    return choice


def device_map(override: str | None = None) -> str | None:
    """What transformers' ``device_map`` gets: ``auto`` spreads a model over every CUDA GPU;
    an explicit device puts it there; the CPU needs none."""
    where = default(override)
    if where == "cpu":
        return None
    chosen = override if override and override.strip().lower() != "auto" else None
    chosen = chosen or os.environ.get("WSPX_DEVICE") or "auto"
    if where.startswith("cuda") and chosen.strip().lower() == "auto":
        return "auto"
    return where


def free_memory(where: str) -> int | None:
    """Bytes free now for a model on ``where``: every CUDA GPU's free memory together (a
    model spreads over them), else the machine's available memory (Apple GPUs share it with
    the CPU); ``None`` when it cannot be read."""
    if where.startswith("cuda") and torch.cuda.is_available():
        return sum(int(torch.cuda.mem_get_info(i)[0]) for i in range(torch.cuda.device_count()))
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


def empty_cache() -> None:
    """Give back what torch's allocator keeps cached on the GPU."""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    elif mps_available():
        gc.collect()
        torch.mps.empty_cache()


def supported_dtype(dtype: torch.dtype, device: str | torch.device | None) -> torch.dtype:
    """``dtype``, or float32 where the device cannot compute in it (bfloat16 on an MPS build
    or macOS without it)."""
    if device is None or torch.device(device).type != "mps" or dtype != torch.bfloat16:
        return dtype
    try:
        x = torch.ones(4, 4, dtype=dtype, device="mps")
        float((torch.softmax(x @ x, dim=-1)).sum().item())
    except (RuntimeError, TypeError):
        return torch.float32
    return dtype
