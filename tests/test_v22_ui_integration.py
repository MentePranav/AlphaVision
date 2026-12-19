"""Comprehensive automated UI integration tests for AlphaVision 2.2 (Line & Experimental Page modes)."""

from __future__ import annotations

import base64
import dataclasses
import io
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from alphavision.config import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CHECKPOINT_PATH,
    PROJECT_ROOT,
)
from alphavision.inference.predictor import AlphaVisionPredictor
from alphavision.inference.v22_predictor import (
    AlphaVisionV22Predictor,
    CharacterSpanV22,
    SequenceV22PredictionResult,
)
from alphavision.sequence_config import (
    DEFAULT_CRNN_CALIBRATION_PATH,
    DEFAULT_CRNN_CHECKPOINT_PATH,
    DEFAULT_CRNN_V21_CALIBRATION_PATH,
    DEFAULT_CRNN_V21_CHECKPOINT_PATH,
    DEFAULT_SEQUENCE_MODEL_VERSION,
    MODEL_V20_LABEL,
    MODEL_V21_LABEL,
    MODEL_V22_LABEL,
    SEQUENCE_MODEL_VERSIONS,
    get_sequence_model_spec,
)
from alphavision.ui.sequence_view import load_sequence_predictor_for_spec
from alphavision.ui.v22_view import (
    V22_TASK_LINE_LABEL,
    V22_TASK_PAGE_LABEL,
    flag_page_line_issues,
    render_page_line_boxes_overlay,
)
from alphavision.v22_config import (
    DEFAULT_CRNN_V22_CALIBRATION_PATH,
    DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    DEFAULT_V22_PAGE_SEGMENTATION_METHOD,
    V22_PAGE_SEG_APPROACH_B,
    V22_PAGE_SEG_PRODUCTION,
    V22_PAGE_SEGMENTATION_LABELS,
)


def _to_png_bytes_and_data_url(img: Image.Image) -> tuple[bytes, str]:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return raw, f"data:image/png;base64,{b64}"


def _make_line_png_and_data_url(text: str = "Hello 2.2") -> tuple[bytes, str]:
    arr = np.full((180, 760), 255, dtype=np.uint8)
    cv2.putText(
        arr,
        text,
        (40, 118),
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        2.1,
        (15,),
        4,
        cv2.LINE_AA,
    )
    img = Image.fromarray(arr, mode="L").convert("RGB")
    return _to_png_bytes_and_data_url(img)


def _make_multiline_page_png_bytes() -> bytes:
    arr = np.full((460, 820), 255, dtype=np.uint8)
    lines = [
        ("Alpha Vision", 105),
        ("Room 101", 235),
        ("QXMPZ aBcDe", 365),
    ]
    for txt, y in lines:
        cv2.putText(
            arr,
            txt,
            (55, y),
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            1.7,
            (15,),
            4,
            cv2.LINE_AA,
        )
    img = Image.fromarray(arr, mode="L").convert("RGB")
    raw, _ = _to_png_bytes_and_data_url(img)
    return raw


def _make_blank_png_bytes() -> bytes:
    img = Image.new("RGB", (520, 220), color=(255, 255, 255))
    raw, _ = _to_png_bytes_and_data_url(img)
    return raw


def _all_model_artifacts_present() -> bool:
    return all(
        p.exists()
        for p in (
            DEFAULT_CHECKPOINT_PATH,
            DEFAULT_CALIBRATION_PATH,
            DEFAULT_CRNN_CHECKPOINT_PATH,
            DEFAULT_CRNN_CALIBRATION_PATH,
            DEFAULT_CRNN_V21_CHECKPOINT_PATH,
            DEFAULT_CRNN_V21_CALIBRATION_PATH,
            DEFAULT_CRNN_V22_CHECKPOINT_PATH,
            DEFAULT_CRNN_V22_CALIBRATION_PATH,
        )
    )


def test_v22_registry_spec_default_and_honest_wording() -> None:
    assert DEFAULT_SEQUENCE_MODEL_VERSION == "v20"
    assert get_sequence_model_spec().label == MODEL_V20_LABEL

    spec_22 = get_sequence_model_spec("v22")
    assert spec_22.label == MODEL_V22_LABEL == "AlphaVision 2.2 \u2014 Experimental"
    assert (
        spec_22.short_description
        == "New multi-scale handwriting recognition model supporting longer handwritten lines, mixed-case text, digits and punctuation."
    )
    assert spec_22.checkpoint_path == DEFAULT_CRNN_V22_CHECKPOINT_PATH
    assert spec_22.calibration_path == DEFAULT_CRNN_V22_CALIBRATION_PATH

    for spec in SEQUENCE_MODEL_VERSIONS.values():
        text_lower = f"{spec.label} {spec.short_description} {spec.measured_characteristics}".lower()
        assert "universally" not in text_lower
        assert "always better" not in text_lower
        assert "100%" not in text_lower


def test_v22_lazy_loading_caching_and_no_fallback_on_missing_or_corrupt(tmp_path: Path) -> None:
    if not (
        DEFAULT_CRNN_V22_CHECKPOINT_PATH.exists()
        and DEFAULT_CRNN_V22_CALIBRATION_PATH.exists()
        and DEFAULT_CRNN_CHECKPOINT_PATH.exists()
        and DEFAULT_CRNN_CALIBRATION_PATH.exists()
    ):
        pytest.skip("v2.0 and v2.2 model artifacts required.")

    st.cache_resource.clear()
    spec_22 = get_sequence_model_spec("v22")
    with patch("alphavision.ui.sequence_view.load_cached_sequence_predictor") as mock_v20_loader:
        pred_a, err_a = load_sequence_predictor_for_spec(spec_22)
        pred_b, err_b = load_sequence_predictor_for_spec(spec_22)
        mock_v20_loader.assert_not_called()

    assert err_a is None and err_b is None
    assert isinstance(pred_a, AlphaVisionV22Predictor)
    assert pred_a is pred_b

    # Missing checkpoint fails cleanly with zero silent fallback
    missing_ckpt_spec = dataclasses.replace(spec_22, checkpoint_path=tmp_path / "missing_v22.pt")
    pred_m, err_m = load_sequence_predictor_for_spec(missing_ckpt_spec)
    assert pred_m is None
    assert err_m is not None
    assert MODEL_V22_LABEL in err_m
    assert "No fallback model was substituted" in err_m

    # Missing calibration fails cleanly rather than loading uncalibrated defaults
    missing_cal_spec = dataclasses.replace(spec_22, calibration_path=tmp_path / "missing_v22_cal.json")
    pred_mc, err_mc = load_sequence_predictor_for_spec(missing_cal_spec)
    assert pred_mc is None
    assert err_mc is not None
    assert MODEL_V22_LABEL in err_mc
    assert "No fallback model was substituted" in err_mc

    # Corrupt checkpoint fails cleanly
    bad_ckpt = tmp_path / "corrupt_v22.pt"
    bad_ckpt.write_bytes(b"BAD_V22_CHECKPOINT")
    pred_bc, err_bc = load_sequence_predictor_for_spec(
        dataclasses.replace(spec_22, checkpoint_path=bad_ckpt)
    )
    assert pred_bc is None
    assert err_bc is not None and MODEL_V22_LABEL in err_bc

    # Corrupt or incomplete calibration JSON fails cleanly
    bad_cal = tmp_path / "corrupt_v22_cal.json"
    bad_cal.write_text('{"unrelated": 1}', encoding="utf-8")
    pred_bcal, err_bcal = load_sequence_predictor_for_spec(
        dataclasses.replace(spec_22, calibration_path=bad_cal)
    )
    assert pred_bcal is None
    assert err_bcal is not None and MODEL_V22_LABEL in err_bcal


def test_page_boundary_overlay_and_uncertainty_flags() -> None:
    line_ok = SequenceV22PredictionResult(
        text="Room 101",
        character_spans=tuple(
            CharacterSpanV22(ch, i + 1, i * 3, i * 3 + 2, 0.85, 0.72, False)
            for i, ch in enumerate("Room 101")
        ),
        sequence_confidence=0.68,
        raw_geometric_prob=0.81,
        mean_entropy=0.22,
        blank_frame_ratio=0.70,
        is_blank=False,
        is_uncertain=False,
        rejection_reason=None,
        polarity="dark_on_light",
        deskew_angle_deg=0.4,
        bbox_xywh=(40, 60, 420, 44),
        latency_ms=42.0,
        calibrated=True,
    )
    line_frag_uncertain = SequenceV22PredictionResult(
        text="i",
        character_spans=(
            CharacterSpanV22("i", 35, 1, 2, 0.35, 0.14, True),
        ),
        sequence_confidence=0.07,
        raw_geometric_prob=0.35,
        mean_entropy=1.05,
        blank_frame_ratio=0.90,
        is_blank=False,
        is_uncertain=True,
        rejection_reason="Calibrated sequence confidence below threshold.",
        polarity="dark_on_light",
        deskew_angle_deg=0.0,
        bbox_xywh=(44, 150, 18, 12),
        latency_ms=25.0,
        calibrated=True,
    )

    flags = flag_page_line_issues([line_ok, line_frag_uncertain])
    assert flags[0] == ()
    assert any("Low sequence confidence" in f for f in flags[1])
    assert any("uncertain char" in f for f in flags[1])
    assert any("over-segmentation" in f or "fragment" in f for f in flags[1])

    page_bytes = _make_multiline_page_png_bytes()
    overlay = render_page_line_boxes_overlay(page_bytes, [line_ok, line_frag_uncertain], flags)
    assert overlay.ndim == 3 and overlay.shape[2] == 3
    raw_rgb = np.asarray(Image.open(io.BytesIO(page_bytes)).convert("RGB"))
    assert not np.array_equal(overlay, raw_rgb)


def test_apptest_switch_all_four_versions_line_page_uncertainty_and_stale_guard(tmp_path: Path) -> None:
    if not _all_model_artifacts_present():
        pytest.skip("Full 1.0, 2.0, 2.1, and 2.2 artifacts required.")

    st.cache_resource.clear()
    line_png, line_data_url = _make_line_png_and_data_url("Alpha 2.2")
    page_png = _make_multiline_page_png_bytes()
    blank_png = _make_blank_png_bytes()
    app_path = str(PROJECT_ROOT / "app.py")

    # 1. Verify v2.2 is NOT loaded lazily while default v2.0 renders
    with patch("alphavision.ui.sequence_view.load_cached_v22_predictor") as mock_v22_lazy:
        at = AppTest.from_file(app_path, default_timeout=40)
        at.session_state["v2_canvas_data_url"] = line_data_url
        at.run()
        assert not at.exception
        mock_v22_lazy.assert_not_called()

    # Default model must stay AlphaVision 2.0 — Original
    version_ctrl = at.segmented_control(key="alphavision_seq_model_version")
    assert version_ctrl.value == MODEL_V20_LABEL
    assert list(version_ctrl.options) == [MODEL_V20_LABEL, MODEL_V21_LABEL, MODEL_V22_LABEL]

    # Version 2.0 canvas ran
    assert at.session_state["v2_canvas_result"] is not None
    assert at.session_state["v2_canvas_result_meta"][0] == "v20"

    # 2. Switch to v2.1 -> computes v2.1 prediction without touching v2.2
    at.segmented_control(key="alphavision_seq_model_version").set_value(MODEL_V21_LABEL).run()
    assert not at.exception
    assert at.session_state["v2_canvas_result"] is not None
    assert at.session_state["v2_canvas_result_meta"][0] == "v21"

    # 3. Switch to AlphaVision 2.2 — Experimental -> canvas drawing preserved, v2.0/v2.1 stale results cleared!
    at.segmented_control(key="alphavision_seq_model_version").set_value(MODEL_V22_LABEL).run()
    assert not at.exception
    assert at.session_state["v2_canvas_data_url"] == line_data_url
    assert at.session_state["v2_canvas_result"] is None
    assert at.session_state["v2_upload_result"] is None

    task_ctrl = at.segmented_control(key="alphavision_v22_task_mode")
    assert task_ctrl.value == V22_TASK_LINE_LABEL

    v22_canvas_res = at.session_state["v22_canvas_line_result"]
    assert isinstance(v22_canvas_res, SequenceV22PredictionResult)
    assert at.session_state["v22_canvas_line_result_meta"][0] == "v22"
    assert not v22_canvas_res.is_blank
    assert any("Model Behavior & Limitations Notice" in str(info.title) for info in at.info)
    assert any(MODEL_V22_LABEL in c.value and "alphavision_crnn_v22.pt" in c.value for c in at.caption)

    # Line upload flow under v2.2 (including blank rejection + valid line upload)
    at.file_uploader(key="alphavision_v2_uploader").upload("blank.png", blank_png).run()
    at.button(key="alphavision_v2_predict_upload").click().run()
    assert not at.exception
    blank_res = at.session_state["v22_upload_line_result"]
    assert blank_res is not None and blank_res.is_blank is True

    # Upload non-blank line -> old blank prediction replaced without stale leakage
    at.file_uploader(key="alphavision_v2_uploader").upload("line_22.png", line_png).run()
    assert at.session_state["v22_upload_line_result"] is None
    at.button(key="alphavision_v2_predict_upload").click().run()
    assert not at.exception
    line_upload_res = at.session_state["v22_upload_line_result"]
    assert isinstance(line_upload_res, SequenceV22PredictionResult)
    assert not line_upload_res.is_blank
    assert len(line_upload_res.character_spans) >= 1

    # Check transparency & separated benchmark dashboard content in v2.2
    all_markdown = "\n".join(m.value for m in at.markdown)
    all_warning = "\n".join(w.value for w in at.warning)
    assert "IAM Line Test (RWTH Writer-Disjoint)" in "\n".join(str(df.value) for df in at.dataframe)
    assert "GNHK Word Test" in "\n".join(str(df.value) for df in at.dataframe)
    assert "GNHK Full-Line Test" in "\n".join(str(df.value) for df in at.dataframe)
    assert "GNHK Full-Page Test" in "\n".join(str(df.value) for df in at.dataframe)
    assert "Synthetic Held-Out Test" in "\n".join(str(df.value) for df in at.dataframe)
    assert "Short-word GNHK regression" in all_warning
    assert "Full-page over-segmentation" in all_warning
    assert "IAM calibration shift" in all_warning
    assert "Higher CPU inference latency" in all_warning
    assert "Known Limitations" in "\n".join(str(w.title) for w in at.warning)
    _ = all_markdown

    # 4. Switch to Multi-Line / Page Recognition (Experimental) and run on 3-line page
    at.segmented_control(key="alphavision_v22_task_mode").set_value(V22_TASK_PAGE_LABEL).run()
    assert not at.exception
    seg_ctrl = at.segmented_control(key="alphavision_v22_page_segmenter")
    assert seg_ctrl.value == V22_PAGE_SEGMENTATION_LABELS[DEFAULT_V22_PAGE_SEGMENTATION_METHOD]
    assert list(seg_ctrl.options) == [
        V22_PAGE_SEGMENTATION_LABELS[V22_PAGE_SEG_PRODUCTION],
        V22_PAGE_SEGMENTATION_LABELS[V22_PAGE_SEG_APPROACH_B],
    ]

    at.file_uploader(key="alphavision_v22_page_uploader").upload("page3.png", page_png).run()
    at.button(key="alphavision_v22_predict_page").click().run()
    assert not at.exception

    page_res = at.session_state["v22_page_result"]
    assert page_res is not None
    assert page_res.segmentation_method == V22_PAGE_SEG_PRODUCTION
    assert page_res.num_lines >= 2
    assert "\n" in page_res.text
    assert any("Combined Page Transcription (Line Breaks Preserved)" in m.value for m in at.markdown)
    assert any(page_res.text == code_block.value for code_block in at.code)
    assert any("L1" in str(df.value) and "L2" in str(df.value) for df in at.dataframe)

    # Switching to Experimental Approach B must automatically clear stale production result
    # and re-segment the identical uploaded page image cleanly without re-uploading.
    at.segmented_control(key="alphavision_v22_page_segmenter").set_value(
        V22_PAGE_SEGMENTATION_LABELS[V22_PAGE_SEG_APPROACH_B]
    ).run()
    assert not at.exception
    page_res_b = at.session_state["v22_page_result"]
    assert page_res_b is not None
    assert page_res_b.segmentation_method == V22_PAGE_SEG_APPROACH_B
    assert at.session_state["v22_page_result_meta"][5] == V22_PAGE_SEG_APPROACH_B
    assert page_res_b.num_lines >= 2

    # Switch back to preserved Production default on identical uploaded page image
    at.segmented_control(key="alphavision_v22_page_segmenter").set_value(
        V22_PAGE_SEGMENTATION_LABELS[V22_PAGE_SEG_PRODUCTION]
    ).run()
    assert not at.exception
    page_res_back = at.session_state["v22_page_result"]
    assert page_res_back is not None
    assert page_res_back.segmentation_method == V22_PAGE_SEG_PRODUCTION

    # Decode mode change invalidates stale page prediction cleanly and recomputes
    at.sidebar.radio(key="alphavision_v2_decode_mode").set_value("greedy").run()
    assert not at.exception
    assert at.session_state["v22_page_result_meta"][3] == "greedy"

    # 5. Missing/corrupt v2.2 checkpoint shows clear error and clears stale results without fallback
    bad_v22_ckpt = tmp_path / "broken_v22.pt"
    bad_v22_ckpt.write_bytes(b"corrupt_v22")
    broken_v22 = dataclasses.replace(SEQUENCE_MODEL_VERSIONS["v22"], checkpoint_path=bad_v22_ckpt)
    with patch.dict("alphavision.sequence_config.SEQUENCE_MODEL_VERSIONS", {"v22": broken_v22}):
        at_err = AppTest.from_file(app_path, default_timeout=40)
        at_err.session_state["v2_canvas_data_url"] = line_data_url
        at_err.run()
        assert at_err.session_state["v2_canvas_result"] is not None
        at_err.segmented_control(key="alphavision_seq_model_version").set_value(MODEL_V22_LABEL).run()
        assert not at_err.exception
        assert at_err.session_state["v2_canvas_result"] is None
        assert at_err.session_state["v22_canvas_line_result"] is None
        assert at_err.session_state["v22_page_result"] is None
        assert len(at_err.error) >= 1
        assert any(MODEL_V22_LABEL in str(e.value) and "No fallback model was substituted" in str(e.value) for e in at_err.error)

    # 6. Switch to preserved AlphaVision 1.0 mode cleanly (all 4 versions accessible)
    at.radio(key="alphavision_app_mode").set_value("AlphaVision 1.0 — Single Letter A-Z (CNN)").run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Draw Letter", "Upload Image", "Model Metrics & Calibration"]
    assert AlphaVisionPredictor.from_artifacts() is not None


def test_v22_line_and_page_panels_display_uncertain_characters_and_line_breaks() -> None:
    page_bytes = _make_multiline_page_png_bytes()
    b64_page = base64.b64encode(page_bytes).decode("ascii")
    script = f"""
import base64
from alphavision.inference.v22_predictor import (
    CharacterSpanV22,
    PageV22PredictionResult,
    SequenceV22PredictionResult,
)
from alphavision.sequence_config import get_sequence_model_spec
from alphavision.ui.v22_view import (
    render_v22_line_prediction_panel,
    render_v22_page_prediction_panel,
)

spec = get_sequence_model_spec("v22")
line_res = SequenceV22PredictionResult(
    text="aB?2",
    character_spans=(
        CharacterSpanV22("a", 27, 0, 2, 0.90, 0.78, False),
        CharacterSpanV22("B", 2, 3, 5, 0.88, 0.74, False),
        CharacterSpanV22("?", 68, 6, 8, 0.31, 0.12, True),
        CharacterSpanV22("2", 55, 9, 11, 0.82, 0.65, False),
    ),
    sequence_confidence=0.39,
    raw_geometric_prob=0.67,
    mean_entropy=0.41,
    blank_frame_ratio=0.72,
    is_blank=False,
    is_uncertain=False,
    rejection_reason=None,
    polarity="dark_on_light",
    deskew_angle_deg=0.5,
    bbox_xywh=(10, 10, 220, 40),
    latency_ms=64.0,
    calibrated=True,
)
render_v22_line_prediction_panel(
    line_res,
    source_label="unit_line.png",
    active_spec=spec,
    selected_decode_mode="beam_search",
    char_gate=0.28,
)

line_1 = SequenceV22PredictionResult(
    text="Alpha 2.2",
    character_spans=(CharacterSpanV22("A", 1, 0, 2, 0.9, 0.8, False),),
    sequence_confidence=0.71,
    raw_geometric_prob=0.82,
    mean_entropy=0.20,
    blank_frame_ratio=0.75,
    is_blank=False,
    is_uncertain=False,
    rejection_reason=None,
    polarity="dark_on_light",
    deskew_angle_deg=0.0,
    bbox_xywh=(40, 60, 480, 46),
    latency_ms=52.0,
    calibrated=True,
)
line_2 = SequenceV22PredictionResult(
    text="Room 101",
    character_spans=(CharacterSpanV22("R", 18, 0, 2, 0.35, 0.15, True),),
    sequence_confidence=0.08,
    raw_geometric_prob=0.35,
    mean_entropy=1.02,
    blank_frame_ratio=0.89,
    is_blank=False,
    is_uncertain=True,
    rejection_reason="Low calibrated sequence confidence.",
    polarity="dark_on_light",
    deskew_angle_deg=0.0,
    bbox_xywh=(45, 190, 20, 12),
    latency_ms=48.0,
    calibrated=True,
)
page_res = PageV22PredictionResult(
    text="Alpha 2.2\\nRoom 101",
    lines=(line_1, line_2),
    overall_confidence=0.41,
    is_blank=False,
    is_uncertain=True,
    rejection_reason="One line flagged uncertain.",
    polarity="dark_on_light",
    num_lines=2,
    total_latency_ms=130.0,
    calibrated=True,
)
page_bytes = base64.b64decode("{b64_page}")
render_v22_page_prediction_panel(
    page_res,
    source_label="unit_page.png",
    active_spec=spec,
    selected_decode_mode="beam_search",
    original_source=page_bytes,
)
"""
    at = AppTest.from_string(script, default_timeout=25)
    at.run()
    assert not at.exception
    warn_titles = [str(w.title) for w in at.warning]
    assert "Uncertain Characters Highlighted" in warn_titles
    assert "Page Uncertainty & Segmentation Warnings" in warn_titles
    assert any(cb.value == "Alpha 2.2\nRoom 101" for cb in at.code)
    df_text = "\n".join(d.value.to_string() for d in at.dataframe)
    assert "Uncertain (< gate)" in df_text
    assert "Accepted" in df_text
    assert "L1" in df_text and "L2" in df_text
    assert "Potential over-segmentation / small fragment" in df_text
    # Original image + bounding box overlay + matplotlib chart rendered cleanly
    assert len(at.get("image")) >= 3


def test_v22_page_collapse_warning_prevents_false_reliable_transcription() -> None:
    """If page segmentation produces one suspiciously tall block over multi-line content, UI must warn clearly."""
    page_bytes = _make_multiline_page_png_bytes()
    b64_page = base64.b64encode(page_bytes).decode("ascii")
    line_png, _ = _make_line_png_and_data_url("Hello 2.2")
    b64_line = base64.b64encode(line_png).decode("ascii")

    script_collapsed = f"""
import base64
from alphavision.inference.v22_predictor import CharacterSpanV22, PageV22PredictionResult, SequenceV22PredictionResult
from alphavision.sequence_config import get_sequence_model_spec
from alphavision.ui.v22_view import render_v22_page_prediction_panel

spec = get_sequence_model_spec("v22")
collapsed = SequenceV22PredictionResult(
    text="e",
    character_spans=(CharacterSpanV22("e", 31, 4, 5, 0.12, 0.01, True),),
    sequence_confidence=0.0002,
    raw_geometric_prob=0.12,
    mean_entropy=1.44,
    blank_frame_ratio=1.0,
    is_blank=False,
    is_uncertain=True,
    rejection_reason="Input frames are dominated by blank/ambiguous signal.",
    polarity="dark_on_light",
    deskew_angle_deg=-6.5,
    bbox_xywh=(30, 40, 740, 360),
    latency_ms=70.0,
    calibrated=True,
)
page_res = PageV22PredictionResult(
    text="e",
    lines=(collapsed,),
    overall_confidence=0.0002,
    is_blank=False,
    is_uncertain=True,
    rejection_reason="Input frames are dominated by blank/ambiguous signal.",
    polarity="dark_on_light",
    num_lines=1,
    total_latency_ms=110.0,
    calibrated=True,
)
render_v22_page_prediction_panel(
    page_res,
    source_label="collapsed_5lines.png",
    active_spec=spec,
    selected_decode_mode="beam_search",
    original_source=base64.b64decode("{b64_page}"),
)
"""
    at = AppTest.from_string(script_collapsed, default_timeout=25).run()
    assert not at.exception
    assert len(at.error) >= 1
    assert any("Page Segmentation Potentially Failed" in str(e.title) for e in at.error)
    assert any("Tentative Unreliable Transcription" in m.value for m in at.markdown)
    # Bounding box segmentation preview + original image still rendered
    assert len(at.get("image")) >= 2

    # Ensure genuine single-line input does NOT falsely trigger multi-line collapse error
    script_single = f"""
import base64
from alphavision.inference.v22_predictor import CharacterSpanV22, PageV22PredictionResult, SequenceV22PredictionResult
from alphavision.sequence_config import get_sequence_model_spec
from alphavision.ui.v22_view import render_v22_page_prediction_panel

spec = get_sequence_model_spec("v22")
ok_line = SequenceV22PredictionResult(
    text="Hello 2.2",
    character_spans=(CharacterSpanV22("H", 8, 0, 2, 0.9, 0.8, False),),
    sequence_confidence=0.72,
    raw_geometric_prob=0.85,
    mean_entropy=0.18,
    blank_frame_ratio=0.70,
    is_blank=False,
    is_uncertain=False,
    rejection_reason=None,
    polarity="dark_on_light",
    deskew_angle_deg=0.0,
    bbox_xywh=(35, 68, 520, 48),
    latency_ms=55.0,
    calibrated=True,
)
page_res = PageV22PredictionResult(
    text="Hello 2.2",
    lines=(ok_line,),
    overall_confidence=0.72,
    is_blank=False,
    is_uncertain=False,
    rejection_reason=None,
    polarity="dark_on_light",
    num_lines=1,
    total_latency_ms=65.0,
    calibrated=True,
)
render_v22_page_prediction_panel(
    page_res,
    source_label="single_line.png",
    active_spec=spec,
    selected_decode_mode="beam_search",
    original_source=base64.b64decode("{b64_line}"),
)
"""
    at_ok = AppTest.from_string(script_single, default_timeout=25).run()
    assert not at_ok.exception
    assert len(at_ok.error) == 0
    assert any("Combined Page Transcription (Line Breaks Preserved)" in m.value for m in at_ok.markdown)


def test_apptest_v22_slanted_five_lines_end_to_end() -> None:
    """Verify end-to-end Streamlit v2.2 page mode no longer collapses slanted 5-line handwriting to 'e'."""
    if not _all_model_artifacts_present():
        pytest.skip("Full artifacts required.")

    # Use crisp slanted 5-line rendering identical in structure to our forensic reproduction
    arr = np.full((720, 1100, 3), 248, dtype=np.uint8)
    img = Image.fromarray(arr)
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(img)
    font = None
    for cand in ("C:/Windows/Fonts/segoesc.ttf", "C:/Windows/Fonts/ARIALI.TTF", "C:/Windows/Fonts/arial.ttf"):
        if Path(cand).exists():
            font = ImageFont.truetype(cand, size=54)
            break
    if font is None:
        font = ImageFont.load_default()
    for i, txt in enumerate(
        [
            "The quick brown fox jumps",
            "over the lazy dog today.",
            "Alpha Vision handwritten",
            "page recognition test 101",
            "Please split all 5 lines!",
        ]
    ):
        draw.text((90, 120 + i * 54), txt, fill=(18, 18, 18), font=font)
    tilted = img.rotate(6.5, resample=Image.Resampling.BICUBIC, fillcolor=(248, 248, 248))
    slanted_bytes, _ = _to_png_bytes_and_data_url(tilted)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45).run()
    at.segmented_control(key="alphavision_seq_model_version").set_value(MODEL_V22_LABEL).run()
    at.segmented_control(key="alphavision_v22_task_mode").set_value(V22_TASK_PAGE_LABEL).run()
    at.file_uploader(key="alphavision_v22_page_uploader").upload("slanted5.png", slanted_bytes).run()
    at.button(key="alphavision_v22_predict_page").click().run()
    assert not at.exception
    res = at.session_state["v22_page_result"]
    assert res is not None
    assert res.num_lines == 5
    assert res.text.strip() != "e"
    assert len(res.text.splitlines()) == 5
    assert len(at.error) == 0


def test_v22_page_panel_displays_explicit_truncation_warning() -> None:
    """Truncated pages must visibly surface the truncation count and warning banner."""
    page_bytes = _make_multiline_page_png_bytes()
    b64_page = base64.b64encode(page_bytes).decode("ascii")
    script = f"""
import base64
from alphavision.inference.v22_predictor import CharacterSpanV22, PageV22PredictionResult, SequenceV22PredictionResult
from alphavision.sequence_config import get_sequence_model_spec
from alphavision.ui.v22_view import render_v22_page_prediction_panel

spec = get_sequence_model_spec("v22")
ln = SequenceV22PredictionResult(
    text="Alpha 2.2",
    character_spans=(CharacterSpanV22("A", 1, 0, 2, 0.9, 0.8, False),),
    sequence_confidence=0.72,
    raw_geometric_prob=0.84,
    mean_entropy=0.20,
    blank_frame_ratio=0.70,
    is_blank=False,
    is_uncertain=False,
    rejection_reason=None,
    polarity="dark_on_light",
    deskew_angle_deg=0.0,
    bbox_xywh=(40, 60, 480, 46),
    latency_ms=42.0,
    calibrated=True,
)
page_res = PageV22PredictionResult(
    text="Alpha 2.2",
    lines=(ln,),
    overall_confidence=0.72,
    is_blank=False,
    is_uncertain=True,
    rejection_reason="Detected 49 handwritten line regions, exceeding the maximum limit of 40.",
    polarity="dark_on_light",
    num_lines=40,
    total_latency_ms=250.0,
    calibrated=True,
    segmentation_method="approach_b",
    segmentation_truncated=True,
    total_detected_lines=49,
    segmentation_warning="Detected 49 handwritten line regions, exceeding the maximum limit of 40.",
)
render_v22_page_prediction_panel(
    page_res,
    source_label="dense_page.png",
    active_spec=spec,
    selected_decode_mode="beam_search",
    original_source=base64.b64decode("{b64_page}"),
)
"""
    at = AppTest.from_string(script, default_timeout=25).run()
    assert not at.exception
    assert any("Page Line-Limit Truncation Warning" in str(w.title) for w in at.warning)
    assert any("40 / 49" in str(m.value) for m in at.metric)
