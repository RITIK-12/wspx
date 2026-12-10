"""wspx's vLLM-Omni worker, started by the lab with vLLM-Omni's own Python.

vLLM-Omni pins its own vLLM, torch and Diffusers, so this file imports nothing from wspx. The
lab runs ``<omni python> omni_worker.py <pipeline folder> [--options JSON]`` and talks to it
over pipes: one JSON request per line on stdin, one JSON answer per line on the worker's
own stdout (what the libraries print goes to stderr, the lab's log).

- the first line the worker writes is ``{"ready": true, ...}`` once the pipeline loaded, or
  ``{"ready": false, "error": ...}``;
- ``{"op": "render", ...}`` renders one video (or image) and writes its frames, ``[frames,
  height, width, 3]`` uint8, to the ``out`` path as a ``.npy`` file;
- ``{"op": "quit"}`` stops it.

The lab keeps one worker per weight state: an edit restarts it on a folder with the edited
weights (only the shards an edit touched are rewritten; the rest link to the base).
"""

import argparse
import dataclasses
import inspect
import json
import os
import sys
import traceback
from typing import Any


def _answer(stream: Any, data: dict[str, Any]) -> None:
    stream.write(json.dumps(data) + "\n")
    stream.flush()


def _params_class() -> Any:
    try:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    except ImportError:  # older layouts
        from vllm_omni import OmniDiffusionSamplingParams
    return OmniDiffusionSamplingParams


def _fields(cls: Any) -> set[str]:
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    model_fields = getattr(cls, "model_fields", None)
    if model_fields:
        return set(model_fields)
    return set(inspect.signature(cls).parameters)


def _frames(images: Any) -> Any:
    """What ``generate`` returned for one request, as ``[frames, h, w, 3]`` float in 0-1."""
    import numpy as np

    def one(x: Any) -> Any:
        if hasattr(x, "convert") and hasattr(x, "size"):  # a PIL image
            return np.asarray(x.convert("RGB"), dtype=np.float32) / 255.0
        if hasattr(x, "detach"):  # a tensor
            x = x.detach().cpu()
            x = (x if str(x.dtype) == "torch.uint8" else x.float()).numpy()
        raw = np.asarray(x)
        arr = raw.astype(np.float32)
        if raw.dtype == np.uint8 or (arr.size and float(np.nanmax(arr)) > 1.5):
            arr = arr / 255.0
        return arr

    if isinstance(images, list | tuple):
        if len(images) == 1 and not (hasattr(images[0], "convert") and hasattr(images[0], "size")):
            arr = one(images[0])  # one video in a list
        else:
            arr = np.stack([one(x) for x in images])
    else:
        arr = one(images)
    while arr.ndim > 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim == 4 and arr.shape[-1] != 3 and arr.shape[1] == 3:  # channels first
        arr = np.moveaxis(arr, 1, -1)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"vLLM-Omni returned frames of shape {tuple(arr.shape)}")
    return arr


def _render(omni: Any, req: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image

    cls = _params_class()
    accepted = _fields(cls)
    wanted: dict[str, Any] = {
        "height": req["height"],
        "width": req["width"],
        "num_frames": req["frames"],
        "num_inference_steps": req["steps"],
        "guidance_scale": req["guidance"],
        **(req.get("extra") or {}),
    }
    if "seed" in accepted:
        wanted["seed"] = int(req["seed"])
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        wanted["generator"] = torch.Generator(device=device).manual_seed(int(req["seed"]))
    if req.get("negative"):
        wanted["negative_prompt"] = req["negative"]
    if req["frames"] <= 1:
        wanted.pop("num_frames")
    dropped = sorted(k for k in wanted if k not in accepted)
    params = cls(**{k: v for k, v in wanted.items() if k in accepted})
    prompt: dict[str, Any] = {"prompt": req["prompt"]}
    if req.get("negative") and "negative_prompt" not in accepted:
        prompt["negative_prompt"] = req["negative"]
    media: dict[str, Any] = {}
    if req.get("image"):
        media["image"] = Image.open(req["image"]).convert("RGB")
    if req.get("last_image"):
        media["last_image"] = Image.open(req["last_image"]).convert("RGB")
    if media:
        prompt["multi_modal_data"] = media
    outputs = omni.generate(prompt, params)
    first = outputs[0] if isinstance(outputs, list | tuple) else outputs
    images = getattr(first, "images", None)
    if images is None:
        images = getattr(first, "frames", None)
    if images is None:
        raise ValueError(f"vLLM-Omni returned {type(first).__name__} with no images or frames")
    arr = _frames(images)
    finite = bool(np.isfinite(arr).all())
    frames = (np.clip(np.nan_to_num(arr), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    np.save(req["out"], frames)
    return {"ok": True, "frames": int(frames.shape[0]), "finite": finite, "dropped": dropped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="the pipeline folder to serve")
    parser.add_argument("--options", default="{}", help="JSON: more Omni(...) arguments")
    args = parser.parse_args(argv)
    # the protocol has the real stdout; anything a library prints goes to the log
    proto = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        from vllm_omni import Omni

        omni = Omni(model=args.model, **json.loads(args.options))
    except Exception as exc:
        traceback.print_exc()
        _answer(proto, {"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    _answer(proto, {"ready": True, "model": args.model})
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req.get("op") == "quit":
                break
            if req.get("op") != "render":
                raise ValueError(f"unknown op {req.get('op')!r}")
            _answer(proto, _render(omni, req))
        except Exception as exc:
            traceback.print_exc()
            _answer(proto, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
