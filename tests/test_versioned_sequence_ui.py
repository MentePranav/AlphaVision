"""Automated tests for AlphaVision 2.0 / 2.1 version selector, safe caching, error handling, and AppTest UI flows."""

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

from alphavision.config import PROJECT_ROOT
from alphavision.inference.predictor import AlphaVisionPredictor
from alphavision.inference.sequence_predictor import AlphaVisionSequencePredictor
from alphavision.sequence_config import (
    DEFAULT_CRNN_CALIBRATION_PATH,
    DEFAULT_CRNN_CHECKPOINT_PATH,
    DEFAULT_CRNN_V21_CALIBRATION_PATH,
    DEFAULT_CRNN_V21_CHECKPOINT_PATH,
    DEFAULT_SEQUENCE_MODEL_VERSION,
    MODEL_V20_LABEL,
    MODEL_V21_LABEL,
    SEQUENCE_MODEL_VERSIONS,
    SequenceModelVersionSpec,
    get_sequence_model_spec,
)
from alphavision.ui.sequence_view import load_sequence_predictor_for_spec


def _make_canvas_lloo_rnvv_image() -> Image.Image:
    arr = np.full((240, 920), 255, dtype=np.uint8)
    cv2.line(arr, (70, 56), (70, 176), 15, 9)
    cv2.line(arr, (105, 56), (105, 176), 15, 9)
    cv2.ellipse(arr, (158, 146), (22, 28), 0, 0, 360, 15, 9)
    cv2.ellipse(arr, (218, 146), (22, 28), 0, 0, 360, 15, 9)
    cv2.line(arr, (310, 118), (310, 176), 15, 9)
    cv2.ellipse(arr, (334, 134), (24, 18), 0, 180, 330, 15, 8)
    cv2.line(arr, (382, 118), (382, 176), 15, 9)
    cv2.ellipse(arr, (406, 134), (24, 18), 0, 180, 360, 15, 9)
    cv2.line(arr, (430, 134), (430, 176), 15, 9)
    cv2.line(arr, (465, 118), (488, 176), 15, 9)
    cv2.line(arr, (488, 176), (511, 118), 15, 9)
    cv2.line(arr, (535, 118), (558, 176), 15, 9)
    cv2.line(arr, (558, 176), (581, 118), 15, 9)
    return Image.fromarray(arr, mode="L").convert("RGB")


def _make_clean_hello_png_bytes_and_data_url() -> tuple[bytes, str]:
    arr = np.full((240, 840), 255, dtype=np.uint8)
    cv2.line(arr, (90, 60), (90, 180), 15, 10)
    cv2.line(arr, (145, 60), (145, 180), 15, 10)
    cv2.line(arr, (90, 118), (145, 118), 15, 10)
    cv2.line(arr, (195, 60), (195, 180), 15, 10)
    cv2.line(arr, (195, 60), (250, 60), 15, 10)
    cv2.line(arr, (195, 118), (242, 118), 15, 10)
    cv2.line(arr, (195, 180), (252, 180), 15, 10)
    cv2.line(arr, (295, 60), (295, 180), 15, 10)
    cv2.line(arr, (295, 180), (345, 180), 15, 10)
    cv2.line(arr, (385, 60), (385, 180), 15, 10)
    cv2.line(arr, (385, 180), (435, 180), 15, 10)
    cv2.ellipse(arr, (515, 120), (34, 60), 0, 0, 360, 15, 10)
    im = Image.fromarray(arr, mode="L").convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return raw, f"data:image/png;base64,{b64}"


def test_version_registry_defaults_and_neutral_descriptions() -> None:
    assert DEFAULT_SEQUENCE_MODEL_VERSION == "v20"
    spec_def = get_sequence_model_spec()
    assert spec_def.version_key == "v20"
    assert spec_def.label == MODEL_V20_LABEL == "AlphaVision 2.0 \u2014 Original"
    assert "Original sequence recognition model." in spec_def.short_description
    assert "Retained as a baseline and alternative for users." in spec_def.short_description
    assert spec_def.checkpoint_path == DEFAULT_CRNN_CHECKPOINT_PATH
    assert spec_def.calibration_path == DEFAULT_CRNN_CALIBRATION_PATH

    spec_21 = get_sequence_model_spec(MODEL_V21_LABEL)
    assert spec_21.version_key == "v21"
    assert spec_21.label == MODEL_V21_LABEL == "AlphaVision 2.1 \u2014 Improved"
    assert "dual-threshold hysteresis" in spec_21.short_description
    assert "thin-stroke preservation" in spec_21.short_description
    assert spec_21.checkpoint_path == DEFAULT_CRNN_V21_CHECKPOINT_PATH
    assert spec_21.calibration_path == DEFAULT_CRNN_V21_CALIBRATION_PATH

    for spec in SEQUENCE_MODEL_VERSIONS.values():
        combined = f"{spec.short_description} {spec.measured_characteristics}".lower()
        assert "always better" not in combined
        assert "universally" not in combined
        assert "superior in all" not in combined


def test_both_models_load_own_artifacts_cache_safely_and_predict_identical_input() -> None:
    if not (
        DEFAULT_CRNN_CHECKPOINT_PATH.exists()
        and DEFAULT_CRNN_CALIBRATION_PATH.exists()
        and DEFAULT_CRNN_V21_CHECKPOINT_PATH.exists()
        and DEFAULT_CRNN_V21_CALIBRATION_PATH.exists()
    ):
        pytest.skip("Real v2.0 and v2.1 CRNN artifacts not present.")

    st.cache_resource.clear()
    spec_20 = get_sequence_model_spec("v20")
    spec_21 = get_sequence_model_spec("v21")

    pred_20_a, err_20_a = load_sequence_predictor_for_spec(spec_20)
    pred_20_b, err_20_b = load_sequence_predictor_for_spec(spec_20)
    pred_21_a, err_21_a = load_sequence_predictor_for_spec(spec_21)
    pred_21_b, err_21_b = load_sequence_predictor_for_spec(spec_21)

    assert err_20_a is None and err_20_b is None
    assert err_21_a is None and err_21_b is None
    assert pred_20_a is not None and pred_21_a is not None
    # Cached without duplicate loading
    assert pred_20_a is pred_20_b
    assert pred_21_a is pred_21_b
    assert pred_20_a is not pred_21_a

    # Distinct profiles & own calibrations loaded
    assert pred_20_a.profile.name == "v20"
    assert pred_20_a.profile.max_width == 512
    assert pred_21_a.profile.name == "v21"
    assert pred_21_a.profile.max_width == 640
    assert pred_20_a.thresholds.temperature != pred_21_a.thresholds.temperature

    # Identical input produces genuine predictions from each model
    sample_img = _make_canvas_lloo_rnvv_image()
    res_20_beam = pred_20_a.predict(sample_img, decode_mode="beam_search")
    res_20_greedy = pred_20_a.predict(sample_img, decode_mode="greedy")
    res_21_beam = pred_21_a.predict(sample_img, decode_mode="beam_search")

    assert res_20_beam.decode_mode == "beam_search"
    assert res_20_greedy.decode_mode == "greedy"
    assert res_21_beam.raw_decoded_text == "lloo rnvv"
    assert res_20_beam.raw_decoded_text != ""


def test_missing_or_corrupted_checkpoints_and_calibration_fail_without_fallback(tmp_path: Path) -> None:
    base_spec = get_sequence_model_spec("v21")

    # 1. Missing checkpoint -> never falls back to v20
    missing_spec = dataclasses.replace(base_spec, checkpoint_path=tmp_path / "missing_ckpt.pt")
    pred, err = load_sequence_predictor_for_spec(missing_spec)
    assert pred is None
    assert err is not None
    assert MODEL_V21_LABEL in err
    assert "No fallback model was substituted" in err

    # 2. Corrupted checkpoint bytes
    bad_ckpt = tmp_path / "corrupt_v21.pt"
    bad_ckpt.write_bytes(b"NOT_A_PYTORCH_ZIP_CHECKPOINT_12345")
    corrupt_ckpt_spec = dataclasses.replace(
        base_spec,
        checkpoint_path=bad_ckpt,
        calibration_path=DEFAULT_CRNN_V21_CALIBRATION_PATH,
    )
    with pytest.raises(RuntimeError, match="Invalid or corrupted CRNN checkpoint"):
        AlphaVisionSequencePredictor.from_artifacts(bad_ckpt, DEFAULT_CRNN_V21_CALIBRATION_PATH)
    pred_bad, err_bad = load_sequence_predictor_for_spec(corrupt_ckpt_spec)
    assert pred_bad is None
    assert err_bad is not None and MODEL_V21_LABEL in err_bad

    # 3. Corrupted calibration JSON (with real valid checkpoint)
    if DEFAULT_CRNN_V21_CHECKPOINT_PATH.exists():
        bad_cal = tmp_path / "corrupt_cal.json"
        bad_cal.write_text("{corrupt json", encoding="utf-8")
        corrupt_cal_spec = dataclasses.replace(base_spec, calibration_path=bad_cal)
        with pytest.raises(ValueError, match="Invalid or corrupted CRNN calibration"):
            AlphaVisionSequencePredictor.from_artifacts(DEFAULT_CRNN_V21_CHECKPOINT_PATH, bad_cal)
        pred_bad_cal, err_bad_cal = load_sequence_predictor_for_spec(corrupt_cal_spec)
        assert pred_bad_cal is None
        assert err_bad_cal is not None and MODEL_V21_LABEL in err_bad_cal


def test_apptest_model_switching_preserves_drawing_and_prevents_stale_predictions(tmp_path: Path) -> None:
    if not (
        DEFAULT_CRNN_CHECKPOINT_PATH.exists()
        and DEFAULT_CRNN_CALIBRATION_PATH.exists()
        and DEFAULT_CRNN_V21_CHECKPOINT_PATH.exists()
        and DEFAULT_CRNN_V21_CALIBRATION_PATH.exists()
    ):
        pytest.skip("Real v2.0 and v2.1 CRNN artifacts not present.")

    hello_png, hello_data_url = _make_clean_hello_png_bytes_and_data_url()
    app_path = str(PROJECT_ROOT / "app.py")

    at = AppTest.from_file(app_path, default_timeout=30)
    # Seed captured canvas data_url before initial run so both canvas & upload flows can be tested end-to-end
    at.session_state["v2_canvas_data_url"] = hello_data_url
    at.run()
    assert not at.exception

    # Default model selector must be AlphaVision 2.0 — Original
    selector = at.segmented_control(key="alphavision_seq_model_version")
    assert selector.value == MODEL_V20_LABEL == "AlphaVision 2.0 \u2014 Original"
    md_text = " ".join(m.value for m in at.markdown)
    assert "AlphaVision 2.0 \u2014 Original" in md_text
    assert "AlphaVision 2.1 \u2014 Improved" in md_text
    assert "Retained as a baseline and alternative for users." in md_text
    assert "dual-threshold hysteresis" in md_text

    canvas_res_20 = at.session_state["v2_canvas_result"]
    canvas_meta_20 = at.session_state["v2_canvas_result_meta"]
    assert canvas_res_20 is not None
    assert canvas_res_20.raw_decoded_text == "HELLO"
    assert canvas_meta_20[0] == "v20"
    assert any(MODEL_V20_LABEL in c.value and "alphavision_crnn.pt" in c.value for c in at.caption)

    # Upload identical image under v2.0 and trigger prediction
    at.file_uploader(key="alphavision_v2_uploader").upload("hello.png", hello_png).run()
    at.button(key="alphavision_v2_predict_upload").click().run()
    assert not at.exception
    upload_res_20 = at.session_state["v2_upload_result"]
    assert upload_res_20 is not None
    assert upload_res_20.raw_decoded_text == "HELLO"
    assert at.session_state["v2_upload_result_meta"][0] == "v20"

    # Switch to AlphaVision 2.1 — drawing is preserved AND fresh v2.1 predictions are computed!
    at.segmented_control(key="alphavision_seq_model_version").set_value(MODEL_V21_LABEL).run()
    assert not at.exception
    assert at.segmented_control(key="alphavision_seq_model_version").value == MODEL_V21_LABEL
    assert at.session_state["v2_canvas_data_url"] == hello_data_url

    canvas_res_21 = at.session_state["v2_canvas_result"]
    upload_res_21 = at.session_state["v2_upload_result"]
    assert canvas_res_21 is not None and canvas_res_21 is not canvas_res_20
    assert upload_res_21 is not None and upload_res_21 is not upload_res_20
    assert at.session_state["v2_canvas_result_meta"][0] == "v21"
    assert at.session_state["v2_upload_result_meta"][0] == "v21"
    assert canvas_res_21.raw_decoded_text == "HELLO"
    assert upload_res_21.raw_decoded_text == "HELLO"
    assert any(MODEL_V21_LABEL in c.value and "alphavision_crnn_v21.pt" in c.value for c in at.caption)

    # Switch back to AlphaVision 2.0 and verify fresh v2.0 evaluation again
    at.segmented_control(key="alphavision_seq_model_version").set_value(MODEL_V20_LABEL).run()
    assert not at.exception
    assert at.session_state["v2_canvas_result_meta"][0] == "v20"
    assert at.session_state["v2_upload_result_meta"][0] == "v20"
    assert at.session_state["v2_canvas_data_url"] == hello_data_url

    # If v2.1 checkpoint fails (corrupted), switching to v2.1 must clear v2.0 results & show error (no stale leak!)
    bad_ckpt = tmp_path / "bad_v21.pt"
    bad_ckpt.write_bytes(b"corrupted")
    broken_v21 = dataclasses.replace(SEQUENCE_MODEL_VERSIONS["v21"], checkpoint_path=bad_ckpt)
    with patch.dict("alphavision.sequence_config.SEQUENCE_MODEL_VERSIONS", {"v21": broken_v21}):
        at.segmented_control(key="alphavision_seq_model_version").set_value(MODEL_V21_LABEL).run()
        assert not at.exception
        assert at.session_state["v2_canvas_result"] is None
        assert at.session_state["v2_upload_result"] is None
        assert len(at.error) >= 1
        assert any(MODEL_V21_LABEL in str(e.value) for e in at.error)

    # Confirm AlphaVision 1.0 remains fully functional independently
    at.radio(key="alphavision_app_mode").set_value("AlphaVision 1.0 — Single Letter A-Z (CNN)").run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Draw Letter", "Upload Image", "Model Metrics & Calibration"]
    v1_pred = AlphaVisionPredictor.from_artifacts()
    assert v1_pred is not None
