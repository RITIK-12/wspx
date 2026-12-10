"""Renders of a diffusion model (``render``).

A render is a preset (``[render.<name>]``: size, frames, steps, guidance, frame rate), a
seed and its inputs (a prompt, and a first and last image where the pipeline takes them),
run on the working tree's weights. What it leaves is the video (or the image), a contact
sheet and keyframes, kept as store objects, and a few numbers that catch a broken render
without watching it: motion between frames, the share of frozen frame pairs, flicker in
brightness, and whether every value was finite.
"""

from __future__ import annotations

import inspect
import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from wspx.errors import WspxError

SHEET_FRAMES = 12
SHEET_COLUMNS = 4
SHEET_EDGE = 256
"""The longer edge of each contact sheet cell, in pixels."""
FROZEN_BELOW = 0.5
"""Mean absolute change (0-255) under which two frames count as the same."""


@dataclass
class Rendered:
    frames: np.ndarray
    """``(frames, height, width, 3)`` uint8."""
    finite: bool
    fps: int
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def video(self) -> bool:
        return int(self.frames.shape[0]) > 1


def call_args(
    pipe: Any,
    *,
    prompt: str,
    preset: Any,
    seed: int,
    image: Any = None,
    last_image: Any = None,
    negative: str = "",
) -> dict[str, Any]:
    """The pipeline call for a render: only the arguments it takes."""
    import torch

    params = inspect.signature(pipe.__call__).parameters
    args: dict[str, Any] = {"prompt": prompt, "output_type": "np"}

    def put(name: str, value: Any) -> None:
        if name in params:
            args[name] = value

    put("height", preset.height)
    put("width", preset.width)
    put("num_frames", preset.frames)
    put("num_inference_steps", preset.steps)
    put("guidance_scale", preset.guidance)
    if negative or preset.negative:
        put("negative_prompt", negative or preset.negative)
    for name, value in (("image", image), ("last_image", last_image)):
        if value is None:
            if name in params and params[name].default is inspect.Parameter.empty:
                raise WspxError(
                    f"{type(pipe).__name__} needs a {'first' if name == 'image' else 'last'} "
                    f"image: pass {name}=<a picture in the project>"
                )
            continue
        if name not in params:
            raise WspxError(f"{type(pipe).__name__} takes no {name.replace('_', ' ')}")
        args[name] = value
    # on the CPU, so a seed draws the same noise on any device
    args["generator"] = torch.Generator(device="cpu").manual_seed(int(seed))
    return args


def run(pipe: Any, args: dict[str, Any], *, fps: int) -> Rendered:
    import torch

    with torch.no_grad():
        out = call(pipe, args)
    frames, finite = frames_of(pipe, out)
    return Rendered(frames, finite, fps, motion_stats(frames))


def call(pipe: Any, args: dict[str, Any]) -> Any:
    """Run the pipeline; what it refuses (a missing image, a size it cannot take) comes back
    as an error that names the pipeline."""
    try:
        return pipe(**args)
    except (ValueError, TypeError) as exc:
        raise WspxError(f"{type(pipe).__name__}: {exc}") from exc


def frames_of(pipe: Any, out: Any) -> tuple[np.ndarray, bool]:
    """A pipeline's output (``output_type="np"``) as ``[frames, h, w, 3]`` uint8, and whether
    every value was finite."""
    raw = getattr(out, "frames", None)
    if raw is None:
        raw = getattr(out, "images", None)
        if raw is None:
            raise WspxError(f"{type(pipe).__name__} returned no frames or images")
        arr = np.asarray(raw[0], dtype=np.float32)[None]
    else:
        arr = np.asarray(raw[0], dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.shape[-1] != 3 and arr.shape[1] == 3:  # channels first
        arr = np.moveaxis(arr, 1, -1)
    finite = bool(np.isfinite(arr).all())
    frames = (np.clip(np.nan_to_num(arr), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return frames, finite


def grid(rows: list[list[np.ndarray]], labels: list[str], edge: int = SHEET_EDGE) -> bytes:
    """Rows of frames as one PNG, each row labelled at its left edge."""
    from PIL import Image, ImageDraw

    h, w = rows[0][0].shape[:2]
    scale = min(1.0, edge / max(h, w))
    cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
    cols = max(len(r) for r in rows)
    sheet = Image.new("RGB", (cols * cw, len(rows) * ch), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for y, (row, label) in enumerate(zip(rows, labels, strict=True)):
        for x, frame in enumerate(row):
            sheet.paste(Image.fromarray(frame).resize((cw, ch)), (x * cw, y * ch))
        draw.text((3, y * ch + 2), label, fill=(255, 255, 0))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


def motion_stats(frames: np.ndarray) -> dict[str, float]:
    """Motion (mean absolute change between frames, 0-255), the share of frozen frame pairs,
    and flicker (the spread of the brightness change between frames)."""
    if frames.shape[0] < 2:
        return {}
    f = frames.astype(np.float32)
    diffs = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2, 3))
    brightness = f.mean(axis=(1, 2, 3))
    return {
        "motion": float(diffs.mean()),
        "frozen": float((diffs < FROZEN_BELOW).mean()),
        "flicker": float(np.diff(brightness).std()),
    }


def _even(frames: np.ndarray) -> np.ndarray:
    """Even height and width (the video's pixel format needs them)."""
    h, w = frames.shape[1] - frames.shape[1] % 2, frames.shape[2] - frames.shape[2] % 2
    return frames[:, :h, :w]


def mp4(frames: np.ndarray, fps: int) -> bytes:
    """The frames as an H.264 mp4 (MPEG-4 Part 2 where the codec library has no H.264)."""
    import av

    frames = _even(frames)
    buf = io.BytesIO()
    last: Exception | None = None
    for codec in ("libx264", "h264", "libopenh264", "mpeg4"):
        buf = io.BytesIO()
        try:
            with av.open(buf, mode="w", format="mp4") as container:
                stream: Any = container.add_stream(codec, rate=int(fps))
                stream.width, stream.height = int(frames.shape[2]), int(frames.shape[1])
                stream.pix_fmt = "yuv420p"
                for frame in frames:
                    for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
        except Exception as exc:  # this build lacks the codec: try the next
            last = exc
            continue
        return buf.getvalue()
    raise WspxError(f"no video codec could write the render ({last})")


def png(frame: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return buf.getvalue()


def picks(n: int, k: int) -> list[int]:
    """``k`` frame indices spread evenly over ``n``, first and last included."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def contact_sheet(frames: np.ndarray) -> tuple[bytes, list[int], tuple[int, int]]:
    """Up to :data:`SHEET_FRAMES` frames in a grid, each labelled with its index: the PNG,
    the frames chosen and the sheet's width and height."""
    from PIL import Image, ImageDraw

    chosen = picks(int(frames.shape[0]), SHEET_FRAMES)
    h, w = int(frames.shape[1]), int(frames.shape[2])
    scale = min(1.0, SHEET_EDGE / max(h, w))
    cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
    cols = min(SHEET_COLUMNS, len(chosen))
    rows = (len(chosen) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, rows * ch), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for i, index in enumerate(chosen):
        cell = Image.fromarray(frames[index]).resize((cw, ch))
        x, y = (i % cols) * cw, (i // cols) * ch
        sheet.paste(cell, (x, y))
        draw.text((x + 3, y + 2), str(index), fill=(255, 255, 0))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue(), chosen, sheet.size


def keyframes(frames: np.ndarray) -> list[int]:
    """The first, middle and last frames."""
    return picks(int(frames.shape[0]), 3)
