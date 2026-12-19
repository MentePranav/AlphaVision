"""Tests for AlphaVision 2.2 hierarchical page-to-line segmentation."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image, ImageDraw, ImageFont

from alphavision.sequence_config import SEQ_DATA_DIR
from alphavision.preprocessing.line_segmentation import segment_page_into_lines
from alphavision.v22_config import V22_CNN_STRIDE, V22_IMAGE_HEIGHT, V22_MAX_WIDTH, V22_MIN_WIDTH


def _get_font(size: int = 38) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def test_segment_multiline_paragraph_in_reading_order() -> None:
    img = Image.new("L", (720, 320), color=248)
    draw = ImageDraw.Draw(img)
    font = _get_font(40)
    draw.text((40, 28), "Hello, World!", fill=25, font=font)
    draw.text((40, 128), "Alpha Vision 2.2", fill=25, font=font)
    draw.text((40, 228), "Room 101", fill=25, font=font)

    res = segment_page_into_lines(np.asarray(img, dtype=np.uint8))
    assert res.is_blank is False
    assert len(res.lines) == 3

    y_tops = [line.bbox_xywh[1] for line in res.lines]
    assert y_tops == sorted(y_tops)
    for line in res.lines:
        t = line.preprocessed.tensor_chw
        assert t is not None
        assert t.shape[0] == 1 and t.shape[1] == V22_IMAGE_HEIGHT
        assert V22_MIN_WIDTH <= t.shape[2] <= V22_MAX_WIDTH
        assert t.shape[2] % V22_CNN_STRIDE == 0


def test_segment_splits_touching_ascender_descender_lines_with_dp_seam() -> None:
    img = Image.new("L", (560, 175), color=250)
    draw = ImageDraw.Draw(img)
    font = _get_font(44)
    # Close vertical spacing so descender 'g/y' approaches 'h/l/t' below
    draw.text((36, 18), "gypsy queen", fill=20, font=font)
    draw.text((36, 62), "hello little", fill=20, font=font)
    arr = np.array(img, dtype=np.uint8, copy=True)
    # Add a thin 1px touching bridge simulating an overlapping descender-ascender stroke
    cv2.line(arr, (165, 58), (167, 74), 45, 2)

    res = segment_page_into_lines(arr)
    assert res.is_blank is False
    assert len(res.lines) == 2
    assert res.lines[0].bbox_xywh[1] < res.lines[1].bbox_xywh[1]


def test_segment_handles_ruled_notebook_lines_without_merging_page() -> None:
    img = Image.new("L", (760, 320), color=242)
    draw = ImageDraw.Draw(img)
    font = _get_font(36)
    # Draw notebook rules
    for ry in (82, 172, 262):
        draw.line((10, ry, 750, ry), fill=145, width=2)
    draw.text((48, 36), "don't stop now", fill=20, font=font)
    draw.text((48, 126), "A-B-C 123", fill=20, font=font)
    draw.text((48, 216), "QXMPZ xQzPm", fill=20, font=font)

    res = segment_page_into_lines(np.asarray(img, dtype=np.uint8))
    assert res.is_blank is False
    assert len(res.lines) == 3


def test_segment_preserves_two_column_reading_order_and_single_line_punctuation() -> None:
    img = Image.new("L", (820, 260), color=250)
    draw = ImageDraw.Draw(img)
    font = _get_font(34)
    # Left column
    draw.text((30, 32), "Col1 L1", fill=20, font=font)
    draw.text((30, 128), "Col1 L2", fill=20, font=font)
    # Right column across wide central gutter
    draw.text((490, 32), "Col2 L1", fill=20, font=font)
    draw.text((490, 128), "Col2 L2", fill=20, font=font)

    res = segment_page_into_lines(np.asarray(img, dtype=np.uint8))
    assert res.is_blank is False
    assert len(res.lines) == 4
    # Left column lines should precede right column lines
    xs = [line.bbox_xywh[0] for line in res.lines]
    assert xs[0] < 300 and xs[1] < 300
    assert xs[2] > 350 and xs[3] > 350

    # Single-line passthrough with trailing spaced punctuation
    single = Image.new("L", (460, 110), color=252)
    sdraw = ImageDraw.Draw(single)
    sdraw.text((28, 30), "don't stop!", fill=20, font=font)
    res_single = segment_page_into_lines(np.asarray(single, dtype=np.uint8))
    assert res_single.is_blank is False
    assert len(res_single.lines) == 1


def test_segment_blank_page_and_real_gnhk_test_page_readonly() -> None:
    blank = np.full((300, 400), 255, dtype=np.uint8)
    res_blank = segment_page_into_lines(blank)
    assert res_blank.is_blank is True
    assert res_blank.lines == ()

    gnhk_test_pq = SEQ_DATA_DIR / "gnhk" / "raw_parquet" / "gnhk_test_0.parquet"
    if not gnhk_test_pq.exists():
        pytest.skip("GNHK test parquet cache not available")

    pf = pq.ParquetFile(gnhk_test_pq)
    first_batch = next(pf.iter_batches(batch_size=1, columns=["image"]))
    first_bytes = first_batch.to_pylist()[0]["image"]["bytes"]
    pil_page = Image.open(io.BytesIO(first_bytes)).convert("RGB")
    res_page = segment_page_into_lines(pil_page)
    assert res_page.is_blank is False
    assert len(res_page.lines) >= 3
    assert res_page.runtime_ms < 5000.0


def _get_cursive_or_default_font(size: int = 52) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/segoesc.ttf", "C:/Windows/Fonts/ARIALI.TTF", "C:/Windows/Fonts/arial.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


@pytest.mark.parametrize("tilt_deg,pitch_px", [(6.5, 54), (-6.5, 56), (4.5, 76), (-4.0, 95)])
def test_segment_slanted_touching_five_lines_without_collapse(tilt_deg: float, pitch_px: int) -> None:
    """Slanted touching 5-line handwriting must split cleanly into 5 ordered lines without collapsing to 1 block."""
    img = Image.new("RGB", (1150, 820), color=(248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = _get_cursive_or_default_font(54)
    lines = [
        "The quick brown fox jumps",
        "over the lazy dog today.",
        "Alpha Vision handwritten",
        "page recognition test 101",
        "Please split all 5 lines!",
    ]
    for i, txt in enumerate(lines):
        draw.text((90, 120 + i * pitch_px), txt, fill=(18, 18, 18), font=font)
    tilted = img.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, fillcolor=(248, 248, 248))

    res = segment_page_into_lines(np.asarray(tilted, dtype=np.uint8))
    assert res.is_blank is False
    assert len(res.lines) == 5
    # Verify no box swallows multiple lines vertically (height bounded relative to block pitch)
    max_line_h = max(r.bbox_xywh[3] for r in res.lines)
    assert max_line_h < int(pitch_px * 3.2)


def test_segment_dark_rim_notebook_rules_and_vertical_margin_page() -> None:
    """Notebook page with dark outer desk border, horizontal rules, and vertical margin rule must isolate 5 text lines."""
    arr = np.full((1800, 1400, 3), 38, dtype=np.uint8)
    cv2.rectangle(arr, (95, 110), (1305, 1690), (228, 224, 216), -1)
    for ry in range(300, 1550, 110):
        cv2.line(arr, (110, ry), (1290, ry), (185, 195, 210), 2)
    cv2.line(arr, (240, 110), (240, 1690), (190, 130, 130), 3)
    page = Image.fromarray(arr)
    draw = ImageDraw.Draw(page)
    font = _get_cursive_or_default_font(52)
    lines = [
        "The quick brown fox jumps",
        "over the lazy dog today.",
        "Alpha Vision handwritten",
        "page recognition test 101",
        "Please split all 5 lines!",
    ]
    for i, txt in enumerate(lines):
        draw.text((260, 295 + i * 110), txt, fill=(32, 38, 60), font=font)

    res = segment_page_into_lines(page)
    assert res.is_blank is False
    assert len(res.lines) == 5
    y_tops = [r.bbox_xywh[1] for r in res.lines]
    assert y_tops == sorted(y_tops)
    assert max(r.bbox_xywh[3] for r in res.lines) < 120


@pytest.mark.parametrize("tilt_deg", [0.0, 6.0, -6.0])
@pytest.mark.parametrize("text", ["fluffy gypsy rhythm", "Quickly Jump Over!", "aBcDe QXMPZ"])
def test_segment_preserves_single_line_tall_letters_cursive_and_slant(tilt_deg: float, text: str) -> None:
    """Single handwritten lines with tall ascenders, deep descenders, connected strokes, and slant must stay 1 line."""
    img = Image.new("RGB", (820, 260), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    font = _get_cursive_or_default_font(56)
    draw.text((60, 88), text, fill=(18, 18, 18), font=font)
    if tilt_deg != 0.0:
        img = img.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, fillcolor=(250, 250, 250))

    res = segment_page_into_lines(img)
    assert res.is_blank is False
    assert len(res.lines) == 1
