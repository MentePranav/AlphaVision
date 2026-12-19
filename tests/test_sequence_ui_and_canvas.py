"""Tests for AlphaVision 2.0 wide sequence canvas, result panels, and UI mode switching."""

from __future__ import annotations

import base64
import io

from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from alphavision.inference.sequence_predictor import (
    AlphaVisionSequencePredictor,
    CRNNCalibrationThresholds,
    CharacterAlternative,
    CharacterPrediction,
    SequencePredictionResult,
)
from alphavision.models.crnn import AlphaVisionCRNN
from alphavision.preprocessing._base import decode_data_url_image
from alphavision.ui.sequence_canvas import SEQ_CANVAS_HEIGHT, SEQ_CANVAS_WIDTH


def _pil_to_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_wide_sequence_canvas_end_to_end_pipeline() -> None:
    canvas_img = Image.new("RGB", (SEQ_CANVAS_WIDTH, SEQ_CANVAS_HEIGHT), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas_img)
    draw.line([(80, 70), (140, 170), (200, 70)], fill=(12, 12, 12), width=10)
    draw.line([(260, 70), (260, 170)], fill=(12, 12, 12), width=10)
    draw.line([(260, 70), (330, 170), (330, 70)], fill=(12, 12, 12), width=10)

    decoded = decode_data_url_image(_pil_to_png_data_url(canvas_img))
    assert decoded.size == (SEQ_CANVAS_WIDTH, SEQ_CANVAS_HEIGHT)

    predictor = AlphaVisionSequencePredictor(
        model=AlphaVisionCRNN(),
        thresholds=CRNNCalibrationThresholds(
            min_sequence_confidence=0.95,
            min_char_confidence=0.95,
            max_active_entropy=0.10,
            max_logit_energy=-10.0,
        ),
    )
    res = predictor.predict(decoded)
    assert res.is_valid is True
    assert res.diagnostics is not None
    assert res.diagnostics.original_size == (SEQ_CANVAS_WIDTH, SEQ_CANVAS_HEIGHT)


def test_streamlit_app_mode_switching_v2_and_v1() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert not at.exception

    mode_radio = at.radio(key="alphavision_app_mode")
    assert "AlphaVision 2.0" in str(mode_radio.value)
    tab_labels_v2 = [t.label for t in at.tabs]
    assert "Draw Word / Sequence" in tab_labels_v2
    assert "Upload Sequence Image" in tab_labels_v2

    # Switch to preserved AlphaVision 1.0 mode
    mode_radio.set_value("AlphaVision 1.0 — Single Letter A-Z (CNN)").run()
    assert not at.exception
    tab_labels_v1 = [t.label for t in at.tabs]
    assert "Draw Letter" in tab_labels_v1
    assert "Upload Image" in tab_labels_v1

    # Switch back cleanly to AlphaVision 2.0 mode
    at.radio(key="alphavision_app_mode").set_value(
        "AlphaVision 2.0 — Words, Phrases & Arbitrary Sequences (CRNN)"
    ).run()
    assert not at.exception


def test_sequence_prediction_panel_renders_without_error() -> None:
    sample_res = SequencePredictionResult(
        status="confident",
        is_valid=True,
        is_uncertain=False,
        uncertainty_reason=None,
        uncertainty_reasons=(),
        predicted_text="QXMPZ",
        raw_decoded_text="QXMPZ",
        sequence_confidence=0.91,
        geometric_mean_confidence=0.91,
        mean_char_confidence=0.92,
        min_char_confidence=0.87,
        joint_char_probability=0.62,
        active_entropy=0.12,
        mean_logit_energy=-5.4,
        blank_frame_ratio=0.68,
        valid_steps=32,
        decode_mode="beam_search",
        characters=tuple(
            CharacterPrediction(
                position=idx,
                char=ch,
                token_index=idx + 1,
                confidence=0.92,
                raw_peak_probability=0.94,
                frame_start=idx * 4 + 2,
                frame_end=idx * 4 + 4,
                peak_frame=idx * 4 + 3,
                x_start_px=(idx * 4 + 2) * 4,
                x_end_px=(idx * 4 + 5) * 4,
                top_alternatives=(CharacterAlternative(ch, 0.94),),
            )
            for idx, ch in enumerate("QXMPZ")
        ),
        diagnostics=None,
    )
    # Render helper smoke check via AppTest-safe invocation inside a tiny synthetic script check
    import streamlit as st
    from alphavision.ui.sequence_view import render_sequence_prediction_panel

    render_sequence_prediction_panel(sample_res, source_label="Smoke Probe")
    assert st is not None
