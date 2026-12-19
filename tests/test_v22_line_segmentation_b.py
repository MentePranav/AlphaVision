"""Tests for Experimental Approach B segmentation, safeguards, and predictor selector."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image, ImageDraw, ImageFont

from alphavision.inference.v22_predictor import AlphaVisionV22Predictor, V22CalibrationThresholds
from alphavision.models.crnn_v22 import MultiScaleLineCRNN
from alphavision.preprocessing.line_segmentation import segment_page_into_lines
from alphavision.preprocessing.line_segmentation_b import (
    ExperimentalPageSegmentationResult,
    segment_page_into_lines_b,
)
from alphavision.sequence_config import SEQ_DATA_DIR
from alphavision.v22_config import (
    DEFAULT_V22_PAGE_SEGMENTATION_METHOD,
    V22_CHARS,
    V22_CNN_STRIDE,
    V22_IMAGE_HEIGHT,
    V22_MAX_WIDTH,
    V22_MIN_WIDTH,
    V22_NUM_CLASSES,
    V22_PAGE_SEG_APPROACH_B,
    V22_PAGE_SEG_PRODUCTION,
    V22_PAGE_SEGMENTATION_LABELS,
    resolve_v22_segmentation_method,
)


def _get_font(size: int = 44, cursive: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ("C:/Windows/Fonts/segoesc.ttf", "C:/Windows/Fonts/ARIALI.TTF", "C:/Windows/Fonts/arial.ttf")
        if cursive
        else ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf")
    )
    for cand in cands:
        if Path(cand).exists():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def test_approach_b_multiline_reading_order_and_blank_rejection() -> None:
    blank = np.full((300, 400), 255, dtype=np.uint8)
    res_blank = segment_page_into_lines_b(blank)
    assert isinstance(res_blank, ExperimentalPageSegmentationResult)
    assert res_blank.is_blank is True
    assert res_blank.lines == ()
    assert res_blank.was_truncated is False

    img = Image.new("L", (720, 320), color=248)
    draw = ImageDraw.Draw(img)
    font = _get_font(40)
    draw.text((40, 28), "Hello, World!", fill=25, font=font)
    draw.text((40, 128), "Alpha Vision 2.2", fill=25, font=font)
    draw.text((40, 228), "Room 101", fill=25, font=font)

    res = segment_page_into_lines_b(np.asarray(img, dtype=np.uint8))
    assert res.is_blank is False
    assert len(res.lines) == 3
    assert [line.bbox_xywh[1] for line in res.lines] == sorted(line.bbox_xywh[1] for line in res.lines)
    for line in res.lines:
        t = line.preprocessed.tensor_chw
        assert t is not None
        assert t.shape[0] == 1 and t.shape[1] == V22_IMAGE_HEIGHT
        assert V22_MIN_WIDTH <= t.shape[2] <= V22_MAX_WIDTH
        assert t.shape[2] % V22_CNN_STRIDE == 0


def test_approach_b_tracked_midline_dp_splits_touching_cursive_blocks() -> None:
    img = Image.new("L", (640, 250), color=250)
    draw = ImageDraw.Draw(img)
    font = _get_font(44)
    draw.text((45, 22), "gypsy queen line", fill=20, font=font)
    draw.text((45, 76), "hello little frog", fill=20, font=font)
    draw.text((45, 132), "third baseline", fill=20, font=font)
    arr = np.array(img, dtype=np.uint8, copy=True)
    # Add two vertical touching ascender/descender bridges across adjacent baselines
    cv2.line(arr, (168, 60), (171, 86), 30, 3)
    cv2.line(arr, (195, 114), (198, 142), 30, 3)

    res = segment_page_into_lines_b(arr)
    assert res.is_blank is False
    assert len(res.lines) == 3
    assert [r.bbox_xywh[1] for r in res.lines] == sorted(r.bbox_xywh[1] for r in res.lines)


@pytest.mark.parametrize("tilt_deg,pitch_px", [(6.5, 54), (-6.5, 56), (4.5, 76), (-4.0, 95)])
def test_approach_b_slanted_five_lines_without_collapse(tilt_deg: float, pitch_px: int) -> None:
    img = Image.new("RGB", (1150, 820), color=(248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = _get_font(54, cursive=True)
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

    res = segment_page_into_lines_b(np.asarray(tilted, dtype=np.uint8))
    assert res.is_blank is False
    assert len(res.lines) == 5
    assert max(r.bbox_xywh[3] for r in res.lines) < int(pitch_px * 3.2)


def test_approach_b_spiral_coils_curved_rules_dark_rim_and_bleed_cleanup() -> None:
    arr = np.full((1400, 1200, 3), 232, dtype=np.uint8)
    # Periodic left spiral coils touching slightly tilted horizontal notebook rules
    for ry in range(180, 1220, 110):
        cv2.line(arr, (20, ry), (1180, ry + 36), (175, 182, 195), 2)
        cv2.ellipse(arr, (38, ry - 4), (16, 10), 0, 0, 360, (45, 45, 50), 3)
    # Faint reverse-page bleed-through on empty bottom sheet area
    cv2.putText(arr, "reverse bleed shadow", (240, 1020), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (202, 200, 196), 4)

    page = Image.fromarray(arr)
    draw = ImageDraw.Draw(page)
    font = _get_font(48, cursive=True)
    for i, txt in enumerate(["First notebook note", "Second spaced   line", "Third final entry 22"]):
        draw.text((150, 210 + i * 220), txt, fill=(22, 24, 38), font=font)

    res = segment_page_into_lines_b(page)
    assert res.is_blank is False
    assert len(res.lines) == 3
    assert all(r.bbox_xywh[0] > 70 for r in res.lines)


def test_approach_b_preserves_faint_handwriting_single_char_and_two_columns() -> None:
    font = _get_font(52, cursive=True)
    faint = Image.new("RGB", (900, 420), (242, 240, 236))
    df = ImageDraw.Draw(faint)
    df.text((60, 45), "Date: 12/18", fill=(168, 166, 164), font=font)
    df.text((60, 155), "A", fill=(164, 162, 160), font=font)
    df.text((60, 265), "dark primary text", fill=(25, 25, 25), font=font)
    res_faint = segment_page_into_lines_b(faint)
    assert len(res_faint.lines) == 3

    cols_col = Image.new("RGB", (920, 320), (250, 250, 250))
    dc2 = ImageDraw.Draw(cols_col)
    dc2.text((35, 36), "Col1 lineA", fill=(18, 18, 18), font=font)
    dc2.text((35, 165), "Col1 lineB", fill=(18, 18, 18), font=font)
    dc2.text((545, 36), "Col2 lineC", fill=(18, 18, 18), font=font)
    dc2.text((545, 165), "Col2 lineD", fill=(18, 18, 18), font=font)
    res_col_cursive = segment_page_into_lines_b(cols_col)
    assert len(res_col_cursive.lines) == 4
    cxs = [r.bbox_xywh[0] for r in res_col_cursive.lines]
    assert cxs[0] < 250 and cxs[1] < 250 and cxs[2] > 450 and cxs[3] > 450

    cols = Image.new("L", (920, 320), color=250)
    dc = ImageDraw.Draw(cols)
    dc.text((35, 36), "Col1 L1", fill=20, font=_get_font(36))
    dc.text((35, 165), "Col1 L2", fill=20, font=_get_font(36))
    dc.text((545, 36), "Col2 L1", fill=20, font=_get_font(36))
    dc.text((545, 165), "Col2 L2", fill=20, font=_get_font(36))
    res_col = segment_page_into_lines_b(cols)
    assert len(res_col.lines) == 4
    xs = [r.bbox_xywh[0] for r in res_col.lines]
    assert xs[0] < 300 and xs[1] < 300 and xs[2] > 450 and xs[3] > 450


@pytest.mark.parametrize("tilt_deg", [0.0, 6.0, -6.0])
@pytest.mark.parametrize("text", ["fluffy gypsy rhythm", "Quickly Jump Over!", "aBcDe QXMPZ"])
def test_approach_b_preserves_single_line_cursive_variants(tilt_deg: float, text: str) -> None:
    img = Image.new("RGB", (820, 260), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.text((60, 88), text, fill=(18, 18, 18), font=_get_font(56, cursive=True))
    if tilt_deg != 0.0:
        img = img.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, fillcolor=(250, 250, 250))
    res = segment_page_into_lines_b(img)
    assert res.is_blank is False
    assert len(res.lines) == 1


def test_approach_b_explicit_truncation_reporting_and_predictor_switch(tmp_path: Path) -> None:
    assert DEFAULT_V22_PAGE_SEGMENTATION_METHOD == V22_PAGE_SEG_PRODUCTION
    assert resolve_v22_segmentation_method(None) == V22_PAGE_SEG_PRODUCTION
    assert resolve_v22_segmentation_method(V22_PAGE_SEGMENTATION_LABELS[V22_PAGE_SEG_APPROACH_B]) == V22_PAGE_SEG_APPROACH_B
    with pytest.raises(ValueError, match="Unknown AlphaVision 2.2 page segmentation method"):
        resolve_v22_segmentation_method("nonexistent_segmenter")

    img = Image.new("L", (700, 620), color=248)
    draw = ImageDraw.Draw(img)
    font = _get_font(38)
    for i in range(6):
        draw.text((40, 28 + i * 95), f"Line number {i + 1}", fill=20, font=font)
    arr = np.asarray(img, dtype=np.uint8)

    # Production default left untouched
    prod_seg = segment_page_into_lines(arr, max_lines=4)
    assert len(prod_seg.lines) == 4

    # Approach B must report truncation explicitly when lines exceed max_lines
    seg_b = segment_page_into_lines_b(arr, max_lines=4)
    assert seg_b.was_truncated is True
    assert seg_b.total_detected_lines == 6
    assert len(seg_b.lines) == 4
    assert seg_b.truncation_warning is not None
    assert "exceeding the maximum limit of 4" in seg_b.truncation_warning

    # Predictor honors segmentation_method without silent fallback
    model = MultiScaleLineCRNN()
    ckpt = tmp_path / "v22_unit.pt"
    cal = tmp_path / "v22_unit_cal.json"
    torch.save(
        {
            "architecture": "MultiScaleLineCRNN",
            "vocab_chars": V22_CHARS,
            "model_kwargs": {
                "num_classes": V22_NUM_CLASSES,
                "rnn_input_dim": 256,
                "rnn_hidden": 192,
                "attn_heads": 6,
                "dropout": 0.15,
            },
            "model_state_dict": model.state_dict(),
            "norm_mean": 0.12,
            "norm_std": 0.25,
        },
        ckpt,
    )
    cal.write_text(json.dumps(V22CalibrationThresholds(calibrated=False).to_dict()), encoding="utf-8")
    predictor = AlphaVisionV22Predictor.from_artifacts(ckpt, cal)

    with patch("alphavision.inference.v22_predictor.segment_page_into_lines_b") as mock_b:
        default_res = predictor.predict_page_image(arr)
        mock_b.assert_not_called()
        assert default_res.segmentation_method == V22_PAGE_SEG_PRODUCTION

    b_res = predictor.predict_page_image(
        arr, segmentation_method=V22_PAGE_SEG_APPROACH_B, max_lines=4
    )
    assert b_res.segmentation_method == V22_PAGE_SEG_APPROACH_B
    assert b_res.segmentation_truncated is True
    assert b_res.total_detected_lines == 6
    assert b_res.is_uncertain is True
    assert b_res.segmentation_warning is not None

    with pytest.raises(ValueError, match="Unknown AlphaVision 2.2 page segmentation method"):
        predictor.predict_page_image(arr, segmentation_method="bad_method")


def test_approach_b_gnhk_first_page_readonly() -> None:
    gnhk_test_pq = SEQ_DATA_DIR / "gnhk" / "raw_parquet" / "gnhk_test_0.parquet"
    if not gnhk_test_pq.exists():
        pytest.skip("GNHK test parquet cache not available")
    pf = pq.ParquetFile(gnhk_test_pq)
    first_bytes = next(pf.iter_batches(batch_size=1, columns=["image"])).to_pylist()[0]["image"]["bytes"]
    res_page = segment_page_into_lines_b(Image.open(io.BytesIO(first_bytes)).convert("RGB"))
    assert res_page.is_blank is False
    assert len(res_page.lines) >= 3
