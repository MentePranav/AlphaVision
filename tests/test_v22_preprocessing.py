"""Automated tests for AlphaVision 2.2 grayscale-preserving preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from alphavision.preprocessing._base import InvalidImageError
from alphavision.preprocessing.v22 import (
    load_grayscale_preserving_alpha,
    preprocess_v22_image,
    warp_polygon_crop,
)
from alphavision.v22_config import V22_CNN_STRIDE, V22_IMAGE_HEIGHT, V22_MAX_WIDTH, V22_MIN_WIDTH


def _render_text_array(
    text: str,
    *,
    size: tuple[int, int] = (420, 110),
    fg: int = 25,
    bg: int = 245,
    font_size: int = 44,
    angle_deg: float = 0.0,
) -> np.ndarray:
    img = Image.new("L", size, color=bg)
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, size=font_size)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.text((24, 24), text, fill=fg, font=font)
    if abs(angle_deg) > 0.1:
        img = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, fillcolor=bg)
    return np.asarray(img, dtype=np.uint8)


@pytest.mark.parametrize("ext", [".png", ".jpg", ".jpeg"])
def test_v22_accepts_png_jpg_jpeg_and_outputs_stride_aligned_h64_tensor(
    tmp_path: Path, ext: str
) -> None:
    arr = _render_text_array("Hello, World!")
    rgb = np.stack([arr, arr, arr], axis=-1)
    path = tmp_path / f"sample{ext}"
    Image.fromarray(rgb, mode="RGB").save(path)

    res = preprocess_v22_image(path)
    assert res.is_blank is False
    assert res.tensor_chw is not None
    c, h, w = res.tensor_chw.shape
    assert c == 1
    assert h == V22_IMAGE_HEIGHT
    assert V22_MIN_WIDTH <= w <= V22_MAX_WIDTH
    assert w % V22_CNN_STRIDE == 0
    assert 0.0 <= float(res.tensor_chw.min()) <= float(res.tensor_chw.max()) <= 1.0
    assert res.polarity == "dark_on_light"
    # Verify grayscale anti-aliasing preserved rather than hard binary {0, 1}
    vals = res.tensor_chw[0]
    mid_tones = int(((vals > 0.10) & (vals < 0.85)).sum())
    assert mid_tones > 10


def test_v22_handles_rgba_light_on_dark_and_uneven_lighting() -> None:
    # 1. RGBA dark stroke on transparent background -> white composite, dark-on-light
    rgb_layer = np.zeros((90, 260, 3), dtype=np.uint8)
    alpha_layer = np.zeros((90, 260), dtype=np.uint8)
    cv2.line(rgb_layer, (20, 45), (220, 45), (15, 15, 15), 5)
    cv2.line(alpha_layer, (20, 45), (220, 45), 255, 5)
    rgba = np.dstack([rgb_layer, alpha_layer])
    res_rgba = preprocess_v22_image(rgba)
    assert res_rgba.is_blank is False
    assert res_rgba.tensor_chw is not None

    # 2. Light-on-dark polarity detection
    light_ink = _render_text_array("Room 101", fg=238, bg=22)
    res_lod = preprocess_v22_image(light_ink)
    assert res_lod.is_blank is False
    assert res_lod.polarity == "light_on_dark"
    assert res_lod.tensor_chw is not None
    assert float(res_lod.tensor_chw.mean()) < 0.45

    # 3. Uneven shadow illumination gradient across paper
    base = _render_text_array("Alpha Vision 2.2", size=(520, 120), fg=35, bg=235).astype(np.float32)
    grad = np.linspace(1.0, 0.45, base.shape[1], dtype=np.float32)[None, :]
    shadowed = np.clip(base * grad, 0, 255).astype(np.uint8)
    res_shadow = preprocess_v22_image(shadowed)
    assert res_shadow.is_blank is False
    assert res_shadow.tensor_chw is not None
    # Right side of text must remain clearly preserved after illumination flattening
    mid = res_shadow.tensor_chw[0].shape[1] // 2
    assert float(res_shadow.tensor_chw[0, :, mid:].max()) > 0.45


def test_v22_preserves_faint_t_crossbar_and_detached_punctuation() -> None:
    canvas = np.full((110, 240), 250, dtype=np.uint8)
    # Strong vertical stem of 't'
    cv2.line(canvas, (70, 22), (70, 86), 20, 4)
    # Faint hairline crossbar of 't'
    cv2.line(canvas, (52, 40), (88, 40), 175, 2)
    # Detached exclamation mark '!' and comma ',' on the right
    cv2.line(canvas, (145, 24), (145, 68), 30, 4)
    cv2.circle(canvas, (145, 82), 3, 30, -1)
    cv2.circle(canvas, (185, 80), 3, 35, -1)

    res = preprocess_v22_image(canvas)
    assert res.is_blank is False
    assert res.tensor_chw is not None
    # Bounding box must cover both the left 't' and right punctuation
    assert res.content_bbox is not None
    bx, _, bw, _ = res.content_bbox
    assert bx <= 55
    assert bx + bw >= 180
    # Crossbar zone must contain visible normalized signal
    strip = res.tensor_chw[0]
    assert float(strip.max()) > 0.7


def test_v22_polygon_rectification_and_baseline_deskew() -> None:
    img = np.full((260, 480), 245, dtype=np.uint8)
    center = (240.0, 130.0)
    # Draw slanted line along a -20 degree direction
    theta = np.radians(-20.0)
    dx, dy = np.cos(theta), np.sin(theta)
    nx, ny = -dy, dx
    p1 = (int(240 - 150 * dx), int(130 - 150 * dy))
    p2 = (int(240 + 150 * dx), int(130 + 150 * dy))
    cv2.line(img, p1, p2, 20, 5)
    # Construct rotated rectangle polygon around the slanted stroke
    poly = np.array(
        [
            [240 - 165 * dx - 28 * nx, 130 - 165 * dy - 28 * ny],
            [240 + 165 * dx - 28 * nx, 130 + 165 * dy - 28 * ny],
            [240 + 165 * dx + 28 * nx, 130 + 165 * dy + 28 * ny],
            [240 - 165 * dx + 28 * nx, 130 - 165 * dy + 28 * ny],
        ],
        dtype=np.float32,
    )
    warped = warp_polygon_crop(img, poly)
    assert warped.shape[1] > warped.shape[0] * 3

    res_poly = preprocess_v22_image(img, polygon=poly)
    assert res_poly.is_blank is False
    assert res_poly.tensor_chw is not None

    # Baseline deskew on tilted rendered line
    tilted = _render_text_array("don't stop", size=(460, 180), angle_deg=11.0)
    res_tilted = preprocess_v22_image(tilted, apply_deskew=True)
    assert res_tilted.is_blank is False
    assert abs(res_tilted.deskew_angle_deg) > 2.0


def test_v22_rejects_blank_uniform_and_invalid_inputs() -> None:
    blank = np.full((120, 320), 255, dtype=np.uint8)
    res_blank = preprocess_v22_image(blank)
    assert res_blank.is_blank is True
    assert res_blank.tensor_chw is None

    noisy_blank = np.full((120, 320), 240, dtype=np.uint8)
    rng = np.random.default_rng(7)
    noisy_blank = np.clip(noisy_blank + rng.integers(-2, 3, size=noisy_blank.shape), 0, 255).astype(np.uint8)
    res_noise = preprocess_v22_image(noisy_blank)
    assert res_noise.is_blank is True

    with pytest.raises(InvalidImageError):
        load_grayscale_preserving_alpha(b"not-a-valid-image-bytes", filename="bad.png")
    with pytest.raises(InvalidImageError):
        preprocess_v22_image(io.BytesIO(b"corrupt"))


def test_v22_dim_shadowed_paper_tall_polygon_and_exif_transpose(tmp_path: Path) -> None:
    # 1. Dim shadowed dark-ink paper (median=95 < 110) must NOT invert into light_on_dark
    dim_paper = _render_text_array("Room 101", fg=25, bg=95)
    res_dim = preprocess_v22_image(dim_paper)
    assert res_dim.is_blank is False
    assert res_dim.polarity == "dark_on_light"
    assert res_dim.tensor_chw is not None

    # 2. Tall narrow word/glyph polygon (h > w) must stay upright rather than rotating 90 deg sideways
    page = np.full((220, 200), 248, dtype=np.uint8)
    cv2.line(page, (100, 50), (100, 150), 20, 4)  # vertical 'l' / 'i' stem
    tall_poly = np.array([[85.0, 42.0], [115.0, 42.0], [115.0, 158.0], [85.0, 158.0]], dtype=np.float32)
    warped_tall = warp_polygon_crop(page, tall_poly)
    assert warped_tall.shape[0] > warped_tall.shape[1] * 2

    # 3. EXIF Orientation=6 JPEG must be automatically transposed upright upon load
    arr = _render_text_array("Hello, World!", size=(420, 110))
    rotated_raw = np.rot90(arr, k=1)  # rotated 90 deg CCW -> Orientation=6 restores upright
    jpg_path = tmp_path / "exif6.jpg"
    pil_raw = Image.fromarray(rotated_raw, mode="L")
    exif = pil_raw.getexif()
    exif[274] = 6
    pil_raw.save(jpg_path, exif=exif.tobytes())
    loaded = load_grayscale_preserving_alpha(jpg_path)
    assert loaded.shape == (110, 420)
