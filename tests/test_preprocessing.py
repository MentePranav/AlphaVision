"""Tests for image loading, preprocessing, polarity, aspect ratio, blank & invalid inputs."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from alphavision.preprocessing.pipeline import (
    InvalidImageError,
    load_image,
    preprocess_image,
)
from tests.helpers import array_to_png_bytes, render_test_letter


def test_image_loading_png_jpg_jpeg_and_streams(tmp_path: Path) -> None:
    arr = render_test_letter("B", size=128)
    rgb = np.stack([arr, arr, arr], axis=-1)
    pil_rgb = Image.fromarray(rgb, mode="RGB")

    for ext, fmt in [(".png", "PNG"), (".jpg", "JPEG"), (".jpeg", "JPEG")]:
        file_path = tmp_path / f"sample{ext}"
        pil_rgb.save(file_path, format=fmt)
        loaded_from_path = load_image(file_path)
        assert loaded_from_path.size == (128, 128)

        raw_bytes = file_path.read_bytes()
        loaded_from_bytes = load_image(raw_bytes, filename=f"upload{ext}")
        assert loaded_from_bytes.size == (128, 128)

        loaded_from_stream = load_image(io.BytesIO(raw_bytes), filename=f"stream{ext}")
        assert loaded_from_stream.size == (128, 128)

    # Grayscale and float [0, 1] numpy array
    loaded_gray = load_image(arr)
    assert loaded_gray.size == (128, 128)
    loaded_float = load_image(arr.astype(np.float32) / 255.0)
    assert loaded_float.size == (128, 128)


def test_invalid_image_handling(tmp_path: Path) -> None:
    with pytest.raises(InvalidImageError):
        load_image(b"")

    with pytest.raises(InvalidImageError):
        load_image(b"not-an-image-at-all")

    with pytest.raises(InvalidImageError):
        load_image(array_to_png_bytes(render_test_letter("A")), filename="letter.bmp")

    # Reject BMP bytes even without filename
    bmp_buf = io.BytesIO()
    Image.fromarray(render_test_letter("A")).save(bmp_buf, format="BMP")
    with pytest.raises(InvalidImageError):
        load_image(bmp_buf.getvalue())

    # Reject missing path
    with pytest.raises(InvalidImageError):
        load_image(tmp_path / "does_not_exist.png")

    # Reject tiny < 4x4 image
    with pytest.raises(InvalidImageError):
        preprocess_image(np.zeros((3, 3), dtype=np.uint8))

    # Reject NaN numpy array
    bad_arr = np.full((32, 32), np.nan, dtype=np.float32)
    with pytest.raises(InvalidImageError):
        load_image(bad_arr)

    # Reject wrong array rank
    with pytest.raises(InvalidImageError):
        load_image(np.zeros((10,), dtype=np.uint8))


def test_polarity_and_rgba_transparency_consistency() -> None:
    dark_on_light = render_test_letter("R", size=160, dark_on_light=True)
    light_on_dark = render_test_letter("R", size=160, dark_on_light=False)

    res_dol = preprocess_image(dark_on_light)
    res_lod = preprocess_image(light_on_dark)
    assert not res_dol.is_blank and res_dol.tensor is not None
    assert not res_lod.is_blank and res_lod.tensor is not None
    assert res_dol.diagnostics is not None and res_dol.diagnostics.polarity == "dark_on_light"
    assert res_lod.diagnostics is not None and res_lod.diagnostics.polarity == "light_on_dark"

    # Both canonical outputs must have bright white foreground on dark (0) background
    assert float(res_dol.canonical_image[0, :].mean()) < 10.0
    assert float(res_lod.canonical_image[0, :].mean()) < 10.0
    assert float(res_dol.canonical_image.max()) > 200.0
    assert float(res_lod.canonical_image.max()) > 200.0

    # RGBA PNG with black ink on transparent background AND white ink on transparent background
    for ink_rgb in [(0, 0, 0), (255, 255, 255)]:
        rgba = np.zeros((160, 160, 4), dtype=np.uint8)
        mask = dark_on_light < 128
        rgba[mask, 0] = ink_rgb[0]
        rgba[mask, 1] = ink_rgb[1]
        rgba[mask, 2] = ink_rgb[2]
        rgba[mask, 3] = 255
        res_rgba = preprocess_image(Image.fromarray(rgba, mode="RGBA"))
        assert not res_rgba.is_blank
        assert res_rgba.canonical_image is not None
        assert float(res_rgba.canonical_image.max()) > 200.0


def test_aspect_ratio_preservation_centering_and_thin_stroke_thickening() -> None:
    # Tall narrow 'I' off-center near bottom-right of a 240x240 canvas with 2px stroke
    canvas = np.full((240, 240), 255, dtype=np.uint8)
    cv2.line(canvas, (190, 80), (190, 210), color=0, thickness=2)

    res = preprocess_image(canvas)
    assert not res.is_blank
    assert res.canonical_image is not None
    assert res.tensor is not None and tuple(res.tensor.shape) == (1, 28, 28)
    assert res.diagnostics is not None
    assert res.diagnostics.stroke_thickened is True

    ys, xs = np.where(res.canonical_image > 30)
    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)
    # Narrow vertical stroke must preserve aspect ratio (much taller than wide)
    assert bbox_h >= 20
    assert bbox_w < bbox_h // 2

    # Center-of-mass should be centered near (13.5, 13.5) despite original (190, 145) offset
    img_f = res.canonical_image.astype(np.float64)
    gy, gx = np.mgrid[0:28, 0:28]
    com_x = float((img_f * gx).sum() / img_f.sum())
    com_y = float((img_f * gy).sum() / img_f.sum())
    assert abs(com_x - 13.5) <= 2.5
    assert abs(com_y - 13.5) <= 2.5


def test_blank_image_rejection() -> None:
    blanks = [
        np.full((128, 128), 255, dtype=np.uint8),
        np.zeros((128, 128), dtype=np.uint8),
        np.full((128, 128), 140, dtype=np.uint8),
        Image.new("RGBA", (128, 128), (0, 0, 0, 0)),
    ]
    for blank in blanks:
        res = preprocess_image(blank)
        assert res.is_valid is True
        assert res.is_blank is True
        assert res.tensor is None
        assert res.rejection_reason is not None


def test_multi_character_clutter_flagged() -> None:
    canvas = np.full((128, 240), 255, dtype=np.uint8)
    cv2.putText(canvas, "ABCD", (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 0, thickness=4)
    res = preprocess_image(canvas)
    assert not res.is_blank
    assert res.diagnostics is not None
    assert res.diagnostics.excessive_clutter is True
