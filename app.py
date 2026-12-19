"""AlphaVision Streamlit web application entry point."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import streamlit as st

from alphavision.config import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_EVALUATION_REPORT_PATH,
)
from alphavision.inference.predictor import AlphaVisionPredictor
from alphavision.preprocessing.pipeline import InvalidImageError
from alphavision.ui.canvas import mount_drawing_canvas
from alphavision.ui.components import (
    render_model_performance_tab,
    render_prediction_panel,
)

st.set_page_config(
    page_title="AlphaVision — Handwritten Alphabet Recognition",
    page_icon="✍️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading AlphaVision CNN and calibration artifacts...")
def load_predictor(
    checkpoint_path: str = str(DEFAULT_CHECKPOINT_PATH),
    calibration_path: str = str(DEFAULT_CALIBRATION_PATH),
) -> AlphaVisionPredictor:
    """Load the trained PyTorch CNN and validation calibration independently."""
    return AlphaVisionPredictor.from_artifacts(
        checkpoint_path=Path(checkpoint_path),
        calibration_path=Path(calibration_path),
    )


def _load_summary_badge() -> str:
    if DEFAULT_EVALUATION_REPORT_PATH.exists():
        report = json.loads(DEFAULT_EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
        m = report.get("emnist_test_metrics", {})
        top1 = m.get("top1_accuracy", 0.0) * 100.0
        sel = m.get("selective_accuracy", 0.0) * 100.0
        cov = m.get("selective_coverage", 0.0) * 100.0
        return (
            f"PyTorch CNN (`AlphaVisionCNN`) | EMNIST Test Top-1: **{top1:.2f}%** | "
            f"Calibrated Selective Acc: **{sel:.2f}%** @ **{cov:.1f}%** coverage"
        )
    return "PyTorch CNN (`AlphaVisionCNN`) trained on EMNIST Letters (A-Z)"


def main() -> None:
    st.title("AlphaVision — Handwritten English Recognition")
    app_mode = st.radio(
        "Recognition Mode",
        (
            "AlphaVision 2.0 — Words, Phrases & Arbitrary Sequences (CRNN)",
            "AlphaVision 1.0 — Single Letter A-Z (CNN)",
        ),
        horizontal=True,
        key="alphavision_app_mode",
        help="Switch between lexicon-free full sequence recognition (2.0) and calibrated single-letter classification (1.0).",
    )
    if app_mode == "AlphaVision 2.0 — Words, Phrases & Arbitrary Sequences (CRNN)":
        from alphavision.ui.sequence_view import render_sequence_mode_view

        render_sequence_mode_view()
        return

    st.markdown(_load_summary_badge())

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(
            f"Model artifacts are missing: {exc}\n\n"
            "Run `python -m alphavision.training.train` followed by "
            "`python -m alphavision.training.calibrate` first."
        )
        return

    tab_draw, tab_upload, tab_metrics = st.tabs(
        ["Draw Letter", "Upload Image", "Model Metrics & Calibration"]
    )

    with tab_draw:
        left_col, right_col = st.columns([1, 1.35], gap="large")
        with left_col:
            st.subheader("Interactive Drawing Canvas")
            event = mount_drawing_canvas(
                key="alphavision_draw_canvas",
                restore_url=st.session_state.get("canvas_restore_url"),
                stroke_count=int(st.session_state.get("canvas_stroke_count", 0)),
                polarity=str(st.session_state.get("canvas_polarity", "dark_on_light")),
            )

            if event.action == "clear":
                st.session_state["canvas_restore_url"] = None
                st.session_state["canvas_stroke_count"] = 0
                st.session_state["canvas_polarity"] = event.polarity
                st.session_state["canvas_result"] = None
            elif event.action == "predict" and event.image_data_url:
                st.session_state["canvas_restore_url"] = event.image_data_url
                st.session_state["canvas_stroke_count"] = event.stroke_count
                st.session_state["canvas_polarity"] = event.polarity
                try:
                    st.session_state["canvas_result"] = predictor.predict_canvas_data_url(
                        event.image_data_url
                    )
                except InvalidImageError as exc:
                    st.error(f"Could not process canvas image: {exc}")

        with right_col:
            st.subheader("Classification & Calibrated Confidence")
            render_prediction_panel(st.session_state.get("canvas_result"))

    with tab_upload:
        up_left, up_right = st.columns([1, 1.35], gap="large")
        with up_left:
            st.subheader("Upload Handwritten Image")
            uploaded = st.file_uploader(
                "Choose a handwritten letter image (PNG, JPG, JPEG)",
                type=["png", "jpg", "jpeg"],
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                try:
                    st.image(raw_bytes, caption=f"Uploaded: {uploaded.name}", width=300)
                except Exception:
                    pass

                try:
                    upload_result = predictor.predict_image(raw_bytes, filename=uploaded.name)
                    st.session_state["upload_result"] = upload_result
                except InvalidImageError as exc:
                    st.session_state["upload_result"] = None
                    st.error(f"Invalid image rejected: {exc}")
            else:
                st.session_state["upload_result"] = None

        with up_right:
            st.subheader("Classification & Calibrated Confidence")
            render_prediction_panel(st.session_state.get("upload_result"))

    with tab_metrics:
        render_model_performance_tab()


if __name__ == "__main__":
    main()
