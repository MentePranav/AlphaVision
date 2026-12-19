"""Helper utilities for rendering synthetic test images and payloads."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render_test_letter(
    letter: str = "A",
    size: int = 160,
    dark_on_light: bool = True,
    stroke_thickness: int = 8,
    offset: tuple[int, int] = (0, 0),
    font_scale: float = 3.2,
) -> np.ndarray:
    """Render a synthetic letter image for deterministic unit & integration testing."""
    bg = 245 if dark_on_light else 15
    fg = 15 if dark_on_light else 245
    canvas = np.full((size, size), bg, dtype=np.uint8)

    font_path: Path | None = None
    if "WINDIR" in os.environ:
        cand = Path(os.environ["WINDIR"]) / "Fonts" / "segoepr.ttf"
        if cand.exists():
            font_path = cand
    if font_path is not None:
        pil = Image.fromarray(canvas, mode="L")
        draw = ImageDraw.Draw(pil)
        font = ImageFont.truetype(str(font_path), int(size * 0.62))
        draw.text(
            (size // 2 + offset[0], size // 2 + offset[1]),
            letter,
            fill=fg,
            font=font,
            anchor="mm",
            stroke_width=max(0, stroke_thickness // 4),
            stroke_fill=fg,
        )
        return np.asarray(pil, dtype=np.uint8)

    text_size, _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, font_scale, stroke_thickness)
    org = (
        max(2, (size - text_size[0]) // 2 + offset[0]),
        min(size - 4, (size + text_size[1]) // 2 + offset[1]),
    )
    cv2.putText(
        canvas,
        letter,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        fg,
        thickness=stroke_thickness,
        lineType=cv2.LINE_AA,
    )
    return canvas


def array_to_png_bytes(arr: np.ndarray, mode: str | None = None) -> bytes:
    """Encode a NumPy image array to PNG bytes."""
    img = Image.fromarray(arr, mode=mode) if mode else Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def array_to_data_url(arr: np.ndarray) -> str:
    """Encode an image array as an HTML5 canvas PNG data URL."""
    raw = array_to_png_bytes(arr)
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"
