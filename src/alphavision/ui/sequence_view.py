"""Streamlit UI components and view controller for AlphaVision 2.0 / 2.1 / 2.2 sequence recognition."""

from __future__ import annotations

import hashlib
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from alphavision.inference.sequence_predictor import (
    AlphaVisionSequencePredictor,
    SequencePredictionResult,
)
from alphavision.inference.v22_predictor import (
    AlphaVisionV22Predictor,
    V22CalibrationThresholds,
)
from alphavision.preprocessing._base import InvalidImageError, decode_data_url_image
from alphavision.sequence_config import (
    DEFAULT_CRNN_V21_COMPARISON_PATH,
    DEFAULT_SEQUENCE_MODEL_VERSION,
    MODEL_V20_LABEL,
    MODEL_V21_LABEL,
    MODEL_V22_LABEL,
    SEQUENCE_MODEL_VERSIONS,
    SequenceModelVersionSpec,
    get_sequence_model_spec,
)
from alphavision.ui.sequence_canvas import mount_sequence_drawing_canvas
from alphavision.ui.v22_view import (
    V22_TASK_LINE_LABEL,
    V22_TASK_PAGE_LABEL,
    render_v22_line_prediction_panel,
    render_v22_metrics_dashboard,
    render_v22_page_prediction_panel,
    render_v22_transparency_notice,
)
from alphavision.v22_config import (
    DEFAULT_V22_PAGE_SEGMENTATION_METHOD,
    V22_PAGE_SEG_APPROACH_B,
    V22_PAGE_SEG_PRODUCTION,
    V22_PAGE_SEGMENTATION_LABELS,
    resolve_v22_segmentation_method,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@st.cache_resource(
    max_entries=8,
    show_spinner="Loading CRNN checkpoint and calibration artifacts...",
)
def load_cached_sequence_predictor(
    version_key: str = DEFAULT_SEQUENCE_MODEL_VERSION,
    checkpoint_path: str | None = None,
    calibration_path: str | None = None,
    file_stamp: str = "",
) -> AlphaVisionSequencePredictor:
    """Load and cache one CRNN checkpoint + calibration bundle per v2.0/v2.1 version."""
    _ = file_stamp  # Included in cache key so replaced artifacts on disk reload cleanly.
    spec = get_sequence_model_spec(version_key)
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else spec.checkpoint_path
    cal = Path(calibration_path) if calibration_path is not None else spec.calibration_path
    return AlphaVisionSequencePredictor.from_artifacts(
        checkpoint_path=ckpt,
        calibration_path=cal,
        decode_mode="beam_search",
        require_calibration=True,
    )


@st.cache_resource(
    max_entries=4,
    show_spinner="Loading AlphaVision 2.2 multi-scale checkpoint and calibration...",
)
def load_cached_v22_predictor(
    version_key: str = "v22",
    checkpoint_path: str | None = None,
    calibration_path: str | None = None,
    file_stamp: str = "",
) -> AlphaVisionV22Predictor:
    """Load and cache the AlphaVision 2.2 model lazily when selected."""
    _ = version_key
    _ = file_stamp
    spec = get_sequence_model_spec("v22")
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else spec.checkpoint_path
    cal = Path(calibration_path) if calibration_path is not None else spec.calibration_path
    return AlphaVisionV22Predictor.from_artifacts(
        checkpoint_path=ckpt,
        calibration_path=cal,
        device="cpu",
    )


def _validate_v22_calibration_file(calibration_path: Path) -> None:
    """Ensure AlphaVision 2.2 calibration JSON exists, parses cleanly, and carries required schema keys."""
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "temperature" not in payload or "seq_platt_coef" not in payload:
        raise ValueError("Invalid or incomplete AlphaVision 2.2 calibration file.")
    V22CalibrationThresholds.from_json(calibration_path)


def _artifact_cache_stamp(checkpoint_path: Path, calibration_path: Path) -> str:
    ckpt_st = checkpoint_path.stat()
    cal_st = calibration_path.stat()
    return f"{ckpt_st.st_mtime_ns}:{ckpt_st.st_size}|{cal_st.st_mtime_ns}:{cal_st.st_size}"


def load_sequence_predictor_for_spec(
    spec: SequenceModelVersionSpec,
) -> tuple[AlphaVisionSequencePredictor | AlphaVisionV22Predictor | None, str | None]:
    """Safely load the selected model version without silently falling back to another model."""
    try:
        if not spec.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at `{spec.checkpoint_path}`."
            )
        if not spec.calibration_path.exists():
            raise FileNotFoundError(
                f"Calibration artifact not found at `{spec.calibration_path}`."
            )
        stamp = _artifact_cache_stamp(spec.checkpoint_path, spec.calibration_path)
        if spec.version_key == "v22":
            _validate_v22_calibration_file(spec.calibration_path)
            predictor: AlphaVisionSequencePredictor | AlphaVisionV22Predictor = load_cached_v22_predictor(
                version_key=spec.version_key,
                checkpoint_path=str(spec.checkpoint_path),
                calibration_path=str(spec.calibration_path),
                file_stamp=stamp,
            )
        else:
            predictor = load_cached_sequence_predictor(
                version_key=spec.version_key,
                checkpoint_path=str(spec.checkpoint_path),
                calibration_path=str(spec.calibration_path),
                file_stamp=stamp,
            )
        return predictor, None
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
        pickle.UnpicklingError,
    ) as exc:
        return (
            None,
            f"Unable to load **{spec.label}** (`{spec.checkpoint_path.name}` + "
            f"`{spec.calibration_path.name}`): {exc}\n\n"
            "No fallback model was substituted.",
        )


def _format_char_chip(ch: str) -> str:
    return "[space]" if ch == " " else ch


def _draw_alignment_overlay(strip_u8: np.ndarray, result: SequencePredictionResult) -> np.ndarray:
    """Render faint span markers onto normalized H=48 strip for visual alignment inspection."""
    rgb = cv2.cvtColor(strip_u8, cv2.COLOR_GRAY2RGB)
    scale = 3
    up = cv2.resize(
        rgb,
        (strip_u8.shape[1] * scale, strip_u8.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST,
    )
    h_up = up.shape[0]
    for idx, cp in enumerate(result.characters):
        color = (20, 184, 166) if idx % 2 == 0 else (59, 130, 246)
        x0 = max(0, cp.x_start_px * scale)
        x1 = min(up.shape[1] - 1, cp.x_end_px * scale)
        cv2.rectangle(up, (x0, 2), (max(x0 + 2, x1), h_up - 3), color, 1)
    return up


def render_sequence_prediction_panel(
    result: SequencePredictionResult,
    source_label: str,
    model_label: str | None = None,
    checkpoint_name: str | None = None,
    calibration_name: str | None = None,
) -> None:
    """Render recognized sequence, calibrated confidence estimates, and alignment details."""
    st.subheader(f"Sequence Recognition Result — {source_label}")

    if model_label:
        artifact_bits = []
        if checkpoint_name:
            artifact_bits.append(f"Checkpoint: `{checkpoint_name}`")
        if calibration_name:
            artifact_bits.append(f"Calibration: `{calibration_name}`")
        suffix = f" ({' | '.join(artifact_bits)})" if artifact_bits else ""
        st.caption(f"Model used: **{model_label}**{suffix} — strictly lexicon-free CRNN decoding")

    if result.status in {"blank", "rejected_layout", "rejected_clutter"}:
        st.warning(
            f"{result.uncertainty_reason}",
            title=f"Input Rejected ({result.status.replace('_', ' ')})",
            icon=":material/warning:",
        )
    elif result.is_uncertain:
        st.warning(
            f"{result.uncertainty_reason}\n\n"
            "A tentative lexicon-free decode is shown below for inspection, but it did **not** "
            "pass all calibrated validation thresholds.",
            title="Low Confidence / Uncertainty Warning",
            icon=":material/warning:",
        )
        if result.predicted_text:
            st.info(
                f"Tentative Lexicon-Free Decode: `{result.predicted_text}` | "
                f"Sequence Confidence: **{result.sequence_confidence:.1%}** | "
                f"Min Char Confidence: **{result.min_char_confidence:.1%}**",
                title="Tentative output (rejected as uncertain)",
            )
    else:
        st.success(
            f"Recognized Sequence (Lexicon-Free): `{result.predicted_text}` | "
            f"Sequence Confidence: **{result.sequence_confidence:.1%}**",
            title=f"Prediction ({model_label or 'AlphaVision CRNN'})",
            icon=":material/check_circle:",
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sequence Confidence", f"{result.sequence_confidence:.1%}")
    c2.metric("Min Char Confidence", f"{result.min_char_confidence:.1%}")
    c3.metric("Active Entropy", f"{result.active_entropy:.3f}")
    c4.metric("Logit Energy", f"{result.mean_logit_energy:.2f}")

    st.caption(
        "Confidence estimates reflect validation-calibrated probabilities (temperature-scaled CTC + "
        "empirical character/sequence reliability scaling), not raw softmax guarantees. Decoding is "
        "strictly lexicon-free without dictionary or language-model correction."
    )

    if result.characters:
        col_chart, col_table = st.columns([1.05, 1.25])
        with col_chart:
            st.markdown("**Per-Character Confidence Profile**")
            labels = [f"{cp.position + 1}: {_format_char_chip(cp.char)}" for cp in result.characters]
            scores = [cp.confidence * 100.0 for cp in result.characters]
            fig, ax = plt.subplots(figsize=(5.4, max(2.4, 0.36 * len(labels) + 0.9)))
            y_pos = np.arange(len(labels))
            colors = ["#0f766e" if s >= 60.0 else "#d97706" for s in scores]
            ax.barh(y_pos, scores, color=colors)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.set_xlim(0.0, 105.0)
            ax.set_xlabel("Calibrated Confidence (%)")
            ax.grid(axis="x", alpha=0.25)
            for idx, sc in enumerate(scores):
                ax.text(min(sc + 1.5, 96.0), idx, f"{sc:.1f}%", va="center", fontsize=8)
            fig.tight_layout()
            st.pyplot(
                fig,
                width="stretch",
                alt=f"Per-character calibrated confidence bars for recognized text {result.predicted_text}",
            )
            plt.close(fig)

        with col_table:
            st.markdown("**Character Breakdown & Top Frame Alternatives**")
            rows = []
            for cp in result.characters:
                alt_str = ", ".join(
                    f"{_format_char_chip(a.char)} ({a.probability:.1%})"
                    for a in cp.top_alternatives
                )
                rows.append(
                    {
                        "Pos": cp.position + 1,
                        "Char": _format_char_chip(cp.char),
                        "Cal Conf": f"{cp.confidence:.1%}",
                        "Raw CTC": f"{cp.raw_peak_probability:.1%}",
                        "Frames": f"{cp.frame_start}-{cp.frame_end}",
                        "Top Alternatives": alt_str,
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                alt=f"Character alignment and top frame alternatives for {result.predicted_text}",
            )

    if result.diagnostics is not None:
        with st.expander("Sequence Preprocessing & Alignment Diagnostics", expanded=False):
            diag = result.diagnostics
            d1, d2, d3 = st.columns(3)
            d1.write(f"**Original size:** {diag.original_size[0]} x {diag.original_size[1]} px")
            d1.write(f"**Polarity:** `{diag.polarity}`")
            d2.write(f"**Foreground ratio:** {diag.foreground_ratio:.2%}")
            d2.write(f"**Components:** {diag.component_count}")
            d3.write(f"**Strip dims:** 48 x {diag.padded_width} px (valid {diag.valid_width} px)")
            d3.write(f"**Valid CTC steps:** {result.valid_steps} (mode `{result.decode_mode}`)")
            if diag.normalized_strip is not None and diag.valid_width > 0:
                overlay = _draw_alignment_overlay(diag.normalized_strip, result)
                st.image(
                    overlay,
                    caption="Normalized H=48 sequence strip with aligned character frame spans",
                    alt="Preprocessed 48-pixel sequence strip overlaid with character frame span boxes",
                )


def _load_crnn_summary_badge(spec: SequenceModelVersionSpec) -> str:
    if spec.eval_report_path.exists():
        rep = json.loads(spec.eval_report_path.read_text(encoding="utf-8"))
        if spec.version_key == "v22":
            parts = [f"Active: **{spec.label}**", "Vocab: `74 chars + blank (lexicon-free)`"]
            if "iam_line_test" in rep and "cer" in rep["iam_line_test"]:
                parts.append(f"IAM Line CER: **{100.0 * rep['iam_line_test']['cer']:.2f}%**")
            if "gnhk_word_test" in rep and "cer" in rep["gnhk_word_test"]:
                parts.append(f"GNHK Word CER: **{100.0 * rep['gnhk_word_test']['cer']:.2f}%**")
            if "gnhk_line_test" in rep and "cer" in rep["gnhk_line_test"]:
                parts.append(f"GNHK Line CER: **{100.0 * rep['gnhk_line_test']['cer']:.2f}%**")
            if "synthetic_heldout_test" in rep and "cer" in rep["synthetic_heldout_test"]:
                parts.append(f"Synth Held-Out CER: **{100.0 * rep['synthetic_heldout_test']['cer']:.2f}%**")
            return " | ".join(parts)

        bms = rep.get("benchmarks", {})
        parts = [f"Active: **{spec.label}**", f"Mode: `{rep.get('train_mode', 'unknown')}`"]
        if "gnhk_test_words" in bms and "cer" in bms["gnhk_test_words"]:
            parts.append(f"GNHK Words CER: **{100.0 * bms['gnhk_test_words']['cer']:.2f}%**")
        if "iam_test_words" in bms and "cer" in bms["iam_test_words"]:
            parts.append(f"IAM Words CER: **{100.0 * bms['iam_test_words']['cer']:.2f}%**")
        if "arbitrary_random_emnist_test" in bms:
            parts.append(
                f"Arbitrary Random CER: **{100.0 * bms['arbitrary_random_emnist_test']['cer']:.2f}%**"
            )
        return " | ".join(parts)
    if spec.checkpoint_path.exists():
        return (
            f"Active: **{spec.label}** (`{spec.checkpoint_path.name}` present; run evaluation script "
            "to populate benchmark metrics)"
        )
    return f"Active: **{spec.label}** — checkpoint not found at `{spec.checkpoint_path}`"


def render_model_version_cards(active_spec: SequenceModelVersionSpec) -> None:
    """Display neutral, factual model cards for AlphaVision 2.0, 2.1, and 2.2."""
    v20_spec = SEQUENCE_MODEL_VERSIONS["v20"]
    v21_spec = SEQUENCE_MODEL_VERSIONS["v21"]
    v22_spec = SEQUENCE_MODEL_VERSIONS["v22"]
    col_v20, col_v21, col_v22 = st.columns(3, gap="medium")

    role_tags = {
        "v20": "Baseline",
        "v21": "Improved (54-char)",
        "v22": "Experimental (74-char)",
    }
    for col, spec in ((col_v20, v20_spec), (col_v21, v21_spec), (col_v22, v22_spec)):
        is_active = spec.version_key == active_spec.version_key
        with col:
            with st.container(border=True, height="stretch"):
                if is_active:
                    st.badge(
                        f"Selected — {spec.label}",
                        icon=":material/check_circle:",
                        color="green",
                    )
                else:
                    role_tag = role_tags.get(spec.version_key, "Model")
                    st.badge(f"{spec.label} ({role_tag})", color="gray")
                st.markdown(f"**{spec.label}**")
                st.write(spec.short_description)
                st.caption(spec.measured_characteristics)
                st.caption(
                    f"Checkpoint: `{spec.checkpoint_path.name}` | Calibration: `{spec.calibration_path.name}`"
                )


def _render_locked_comparison_summary() -> None:
    if not DEFAULT_CRNN_V21_COMPARISON_PATH.exists():
        return
    try:
        cmp_data = json.loads(DEFAULT_CRNN_V21_COMPARISON_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return

    rows: list[dict[str, str]] = []
    for section, title in (
        ("real_benchmarks", "Real"),
        ("synthetic_benchmarks", "Synthetic"),
    ):
        for split_name, entry in cmp_data.get(section, {}).items():
            m20 = entry.get("v20", {}).get("metrics", {})
            m21 = entry.get("v21", {}).get("metrics", {})
            if not m20 or not m21:
                continue
            rows.append(
                {
                    "Domain": title,
                    "Paired Test Split": split_name,
                    "n": str(m20.get("total_samples", 0)),
                    "v2.0 CER": f"{100.0 * m20['cer']:.2f}%",
                    "v2.1 CER": f"{100.0 * m21['cer']:.2f}%",
                    "v2.0 Seq Acc": f"{100.0 * m20['seq_accuracy']:.2f}%",
                    "v2.1 Seq Acc": f"{100.0 * m21['seq_accuracy']:.2f}%",
                }
            )
    if rows:
        st.markdown("### Side-by-Side Locked Evaluation Comparison (v2.0 vs v2.1)")
        st.caption(
            "Evaluated identically across paired real splits, unnormalized synthetic splits, "
            "confusable character targets, OOD rejection, and single-image CPU latency."
        )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            alt="Paired benchmark metrics comparing AlphaVision 2.0 and 2.1 on real and synthetic splits",
        )


def render_crnn_metrics_dashboard(active_spec: SequenceModelVersionSpec | None = None) -> None:
    """Display CRNN training history, calibration, benchmarks, and locked v2.0 vs v2.1 summary."""
    spec = active_spec or get_sequence_model_spec(DEFAULT_SEQUENCE_MODEL_VERSION)
    st.subheader(f"{spec.label} — Metrics, Bias Audit & Calibration")

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        if spec.curves_path.exists():
            st.image(
                str(spec.curves_path),
                caption=f"{spec.label}: CRNN CTC Loss & Validation CER Curves",
                alt=f"Training loss and validation CER curves for {spec.label}",
            )
    with col_h2:
        if spec.cal_plot_path.exists():
            st.image(
                str(spec.cal_plot_path),
                caption=f"{spec.label}: Empirical Reliability & ID vs OOD Energy",
                alt=f"Calibration reliability diagrams and OOD logit energy histogram for {spec.label}",
            )

    if spec.calibration_path.exists():
        try:
            cal = json.loads(spec.calibration_path.read_text(encoding="utf-8"))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("CTC Temperature T", f"{cal.get('temperature', 1.0):.3f}")
            char_after = cal.get("char_calibration_holdout", {}).get("after", {})
            seq_after = cal.get("sequence_calibration_holdout", {}).get("after", {})
            m2.metric("Val Char ECE", f"{char_after.get('ece', 0.0):.4f}")
            m3.metric("Val Seq ECE", f"{seq_after.get('ece', 0.0):.4f}")
            m4.metric("Min Seq Conf Gate", f"{cal.get('min_sequence_confidence', 0.0):.1%}")
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            st.warning(f"Could not read calibration summary for {spec.label}: {exc}")

    if spec.eval_report_path.exists():
        try:
            rep: dict[str, Any] = json.loads(spec.eval_report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            st.warning(f"Could not read evaluation report for {spec.label}: {exc}")
            rep = {}
        if rep:
            st.caption(
                f"Training configuration: `{rep.get('train_mode', 'unknown')}` "
                "(IAM data is restricted to non-commercial research; use `--permissive-only` for commercial deployments)."
            )

            bm_rows = []
            for name, b in rep.get("benchmarks", {}).items():
                if not isinstance(b, dict) or "cer" not in b:
                    continue
                bm_rows.append(
                    {
                        "Benchmark Split": name,
                        "Samples": b.get("total_samples", 0),
                        "CER": f"{100.0 * b['cer']:.2f}%",
                        "Exact Seq Acc": f"{100.0 * b['seq_accuracy']:.2f}%",
                        "CI-CER": f"{100.0 * b['case_insensitive_cer']:.2f}%",
                        "Char ECE": f"{b['char_calibration']['ece']:.3f}",
                        "Accepted Coverage": f"{100.0 * b['coverage']:.1f}%",
                        "Accepted Seq Acc": f"{100.0 * b['selective_seq_accuracy']:.2f}%",
                    }
                )
            if bm_rows:
                st.markdown("### Separate Dataset & Arbitrary-Sequence Benchmarks")
                st.dataframe(
                    pd.DataFrame(bm_rows),
                    hide_index=True,
                    width="stretch",
                    alt=f"Benchmark metrics table for {spec.label}",
                )

            audit = rep.get("lexicon_bias_audit", {})
            if audit and not audit.get("skipped"):
                st.markdown("### Lexicon-Bias Audit (English Words vs Letter-Matched Random Permutations)")
                w_m = audit.get("english_words", {})
                p_m = audit.get("letter_matched_random_permutations", {})
                a1, a2, a3 = st.columns(3)
                a1.metric("English Words CER", f"{100.0 * w_m.get('cer', 0.0):.2f}%")
                a2.metric("Random Permutations CER", f"{100.0 * p_m.get('cer', 0.0):.2f}%")
                a3.metric("CER Gap (Perm - Word)", f"{100.0 * audit.get('cer_gap_random_minus_english', 0.0):.2f} pp")
                probes = audit.get("mandatory_arbitrary_probes", [])
                if probes:
                    st.markdown("**Mandatory Arbitrary & Confusable Sequence Probes**")
                    st.dataframe(
                        pd.DataFrame(probes),
                        hide_index=True,
                        width="stretch",
                        alt=f"Mandatory arbitrary sequence probe results for {spec.label}",
                    )

            gen = rep.get("generalization_and_rejection", {})
            rej = gen.get("rejection_checks", {})
            if rej:
                st.markdown("### Blank, Layout, and Independent OOD Rejection Summary")
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Blank Rejected", f"{rej.get('blank_rejected', 0)}/{rej.get('blank_total', 0)}")
                r2.metric("Invalid Input Guard", "Pass" if rej.get("invalid_input_raises_error") else "Fail")
                r3.metric("Multiline Guard", "Pass" if rej.get("multiline_rejected") else "Fail")
                r4.metric(
                    "Test OOD Rejection",
                    f"{rej.get('independent_ood_rejected', 0)}/{rej.get('independent_ood_total', 0)}",
                )
    else:
        st.info(f"No evaluation report found yet at `{spec.eval_report_path}`.")

    _render_locked_comparison_summary()


def _init_sequence_session_state() -> None:
    st.session_state.setdefault("v2_canvas_nonce", 0)
    st.session_state.setdefault("v2_canvas_data_url", None)
    st.session_state.setdefault("v2_canvas_stroke_count", 0)
    st.session_state.setdefault("v2_canvas_polarity", "dark_on_light")
    st.session_state.setdefault("v2_canvas_result", None)
    st.session_state.setdefault("v2_canvas_result_meta", None)

    st.session_state.setdefault("v2_upload_file_sig", None)
    st.session_state.setdefault("v2_upload_evaluated_sig", None)
    st.session_state.setdefault("v2_upload_result", None)
    st.session_state.setdefault("v2_upload_result_meta", None)

    st.session_state.setdefault("v22_canvas_line_result", None)
    st.session_state.setdefault("v22_canvas_line_result_meta", None)
    st.session_state.setdefault("v22_upload_line_result", None)
    st.session_state.setdefault("v22_upload_line_result_meta", None)

    st.session_state.setdefault("v22_page_file_sig", None)
    st.session_state.setdefault("v22_page_evaluated_sig", None)
    st.session_state.setdefault("v22_page_result", None)
    st.session_state.setdefault("v22_page_result_meta", None)


def _clear_v20_v21_predictions() -> None:
    st.session_state.v2_canvas_result = None
    st.session_state.v2_canvas_result_meta = None
    st.session_state.v2_upload_result = None
    st.session_state.v2_upload_result_meta = None


def _clear_v22_predictions() -> None:
    st.session_state.v22_canvas_line_result = None
    st.session_state.v22_canvas_line_result_meta = None
    st.session_state.v22_upload_line_result = None
    st.session_state.v22_upload_line_result_meta = None
    st.session_state.v22_page_result = None
    st.session_state.v22_page_result_meta = None


def _render_v22_sequence_workspace(
    *,
    active_spec: SequenceModelVersionSpec,
    predictor: AlphaVisionV22Predictor | None,
    decode_mode: str,
    active_run_meta: tuple[str, str, str, str],
) -> None:
    """Render separated Line Recognition and Experimental Page Recognition UI for AlphaVision 2.2."""
    _clear_v20_v21_predictions()
    render_v22_transparency_notice()

    task_mode = st.segmented_control(
        "AlphaVision 2.2 Recognition Mode",
        options=[V22_TASK_LINE_LABEL, V22_TASK_PAGE_LABEL],
        selection_mode="single",
        default=V22_TASK_LINE_LABEL,
        required=True,
        persist_state="session",
        key="alphavision_v22_task_mode",
        help=(
            "Separate single-line recognition (canvas or cropped line upload) from "
            "experimental multi-line / whole-page segmentation and transcription."
        ),
    )
    active_task = task_mode or V22_TASK_LINE_LABEL

    use_beam = decode_mode == "beam_search"
    char_gate = predictor.thresholds.min_char_confidence if predictor is not None else 0.28

    if active_task == V22_TASK_LINE_LABEL:
        tab_draw, tab_upload, tab_info = st.tabs(
            [
                "Draw Handwritten Line",
                "Upload Handwritten Line",
                "Model Information, Benchmarks & Limitations",
            ]
        )

        with tab_draw:
            st.write(
                "Draw a single handwritten line supporting uppercase/lowercase letters, digits (`0-9`), "
                "punctuation (`.,'\"?!-:;()`), spaces, and arbitrary random strings (`QXMPZ`, `Alpha Vision 2.2`, "
                "`Room 101`, `don't stop`). Decoding stays strictly lexicon-free."
            )
            canvas_ev = mount_sequence_drawing_canvas(
                key="alphavision_sequence_canvas",
                restore_url=st.session_state.v2_canvas_data_url,
                stroke_count=st.session_state.v2_canvas_stroke_count,
                polarity=st.session_state.v2_canvas_polarity,
            )
            if canvas_ev.action and canvas_ev.nonce != st.session_state.v2_canvas_nonce:
                st.session_state.v2_canvas_nonce = canvas_ev.nonce
                st.session_state.v2_canvas_polarity = canvas_ev.polarity
                st.session_state.v2_canvas_stroke_count = canvas_ev.stroke_count
                if canvas_ev.action == "clear":
                    st.session_state.v2_canvas_data_url = None
                    st.session_state.v22_canvas_line_result = None
                    st.session_state.v22_canvas_line_result_meta = None
                elif canvas_ev.action == "predict" and canvas_ev.data_url:
                    st.session_state.v2_canvas_data_url = canvas_ev.data_url
                    st.session_state.v22_canvas_line_result = None
                    st.session_state.v22_canvas_line_result_meta = None

            current_data_url = st.session_state.v2_canvas_data_url
            expected_canvas_meta = (*active_run_meta, "line_canvas", current_data_url)
            if (
                st.session_state.v22_canvas_line_result_meta != expected_canvas_meta
                or predictor is None
                or not current_data_url
            ):
                st.session_state.v22_canvas_line_result = None
                st.session_state.v22_canvas_line_result_meta = None

            canvas_img: Image.Image | None = None
            if current_data_url and predictor is not None:
                try:
                    canvas_img = decode_data_url_image(current_data_url)
                    if st.session_state.v22_canvas_line_result is None:
                        st.session_state.v22_canvas_line_result = predictor.predict_line_image(
                            canvas_img,
                            use_beam_search=use_beam,
                        )
                        st.session_state.v22_canvas_line_result_meta = expected_canvas_meta
                except InvalidImageError as exc:
                    st.error(f"Invalid canvas payload: {exc}", title="Invalid canvas image")
                    st.session_state.v22_canvas_line_result = None
                    st.session_state.v22_canvas_line_result_meta = None

            if st.session_state.v22_canvas_line_result is not None:
                render_v22_line_prediction_panel(
                    st.session_state.v22_canvas_line_result,
                    source_label="Interactive Line Canvas",
                    active_spec=active_spec,
                    selected_decode_mode=decode_mode,
                    char_gate=char_gate,
                    source_image_or_bytes=canvas_img,
                )

        with tab_upload:
            uploaded = st.file_uploader(
                "Upload a PNG, JPG, or JPEG image containing a single handwritten line or word",
                type=["png", "jpg", "jpeg"],
                key="alphavision_v2_uploader",
            )
            if uploaded is None:
                st.session_state.v2_upload_file_sig = None
                st.session_state.v2_upload_evaluated_sig = None
                st.session_state.v22_upload_line_result = None
                st.session_state.v22_upload_line_result_meta = None
            else:
                raw_bytes = uploaded.getvalue()
                file_sig = f"{uploaded.name}:{len(raw_bytes)}:{hashlib.sha256(raw_bytes).hexdigest()}"
                if st.session_state.v2_upload_file_sig != file_sig:
                    st.session_state.v2_upload_file_sig = file_sig
                    st.session_state.v2_upload_evaluated_sig = None
                    st.session_state.v22_upload_line_result = None
                    st.session_state.v22_upload_line_result_meta = None

                expected_upload_meta = (*active_run_meta, "line_upload", file_sig)
                if st.session_state.v22_upload_line_result_meta != expected_upload_meta or predictor is None:
                    st.session_state.v22_upload_line_result = None
                    st.session_state.v22_upload_line_result_meta = None

                try:
                    with Image.open(uploaded) as preview_img:
                        preview_copy = preview_img.copy()
                    col_img, col_ctrl = st.columns([1.2, 1.0], vertical_alignment="bottom")
                    with col_img:
                        st.image(
                            preview_copy,
                            caption=f"Uploaded line: {uploaded.name}",
                            width="stretch",
                            alt=f"Uploaded handwritten line image {uploaded.name}",
                        )
                    with col_ctrl:
                        run_btn = st.button(
                            "Recognize Handwritten Line",
                            type="primary",
                            key="alphavision_v2_predict_upload",
                            disabled=(predictor is None),
                        )
                    if run_btn and predictor is not None:
                        st.session_state.v2_upload_evaluated_sig = file_sig
                        st.session_state.v22_upload_line_result = None
                        st.session_state.v22_upload_line_result_meta = None

                    if (
                        st.session_state.v2_upload_evaluated_sig == file_sig
                        and st.session_state.v22_upload_line_result is None
                        and predictor is not None
                    ):
                        st.session_state.v22_upload_line_result = predictor.predict_line_image(
                            raw_bytes,
                            filename=uploaded.name,
                            use_beam_search=use_beam,
                        )
                        st.session_state.v22_upload_line_result_meta = expected_upload_meta

                    if st.session_state.v22_upload_line_result is not None:
                        render_v22_line_prediction_panel(
                            st.session_state.v22_upload_line_result,
                            source_label=uploaded.name,
                            active_spec=active_spec,
                            selected_decode_mode=decode_mode,
                            char_gate=char_gate,
                            source_image_or_bytes=raw_bytes,
                        )
                except (InvalidImageError, OSError) as exc:
                    st.session_state.v22_upload_line_result = None
                    st.session_state.v22_upload_line_result_meta = None
                    st.error(f"Could not process uploaded line image: {exc}", title="Invalid uploaded line image")

        with tab_info:
            render_v22_metrics_dashboard(active_spec)
        return

    # B. Multi-Line / Page Recognition (Experimental)
    tab_page, tab_info = st.tabs(
        [
            "Upload Multi-Line Page (Experimental)",
            "Model Information, Benchmarks & Limitations",
        ]
    )
    with tab_page:
        st.caption(
            "Experimental page mode detects horizontal line regions in reading order and runs lexicon-free "
            "AlphaVision 2.2 CRNN recognition independently on each line while preserving line breaks."
        )
        seg_choice = st.segmented_control(
            "Page Segmentation Algorithm",
            options=[
                V22_PAGE_SEGMENTATION_LABELS[V22_PAGE_SEG_PRODUCTION],
                V22_PAGE_SEGMENTATION_LABELS[V22_PAGE_SEG_APPROACH_B],
            ],
            selection_mode="single",
            default=V22_PAGE_SEGMENTATION_LABELS[DEFAULT_V22_PAGE_SEGMENTATION_METHOD],
            required=True,
            persist_state="session",
            key="alphavision_v22_page_segmenter",
            help=(
                "Keep the preserved Production Segmenter (default) or switch to Experimental Approach B "
                "(vertical-stroke strip projections + Hungarian baseline tracking) on identical page images."
            ),
        )
        seg_method = resolve_v22_segmentation_method(seg_choice)
        if seg_method == V22_PAGE_SEG_APPROACH_B:
            st.caption(
                "Active segmenter: **Experimental Approach B** — multi-angle & curved-rule cleanup, spiral-coil "
                "guard, 7-strip vertical-stroke peak linking, tracked-midline DP splitting, and explicit truncation flags."
            )
        else:
            st.caption(
                "Active segmenter: **Production Segmenter (Default)** — preserved RLSA + slant-aware DP baseline splits."
            )

        page_uploaded = st.file_uploader(
            "Upload a PNG, JPG, or JPEG image of a multi-line handwritten page",
            type=["png", "jpg", "jpeg"],
            key="alphavision_v22_page_uploader",
        )
        if page_uploaded is None:
            st.session_state.v22_page_file_sig = None
            st.session_state.v22_page_evaluated_sig = None
            st.session_state.v22_page_result = None
            st.session_state.v22_page_result_meta = None
        else:
            page_bytes = page_uploaded.getvalue()
            page_sig = f"{page_uploaded.name}:{len(page_bytes)}:{hashlib.sha256(page_bytes).hexdigest()}"
            if st.session_state.v22_page_file_sig != page_sig:
                st.session_state.v22_page_file_sig = page_sig
                st.session_state.v22_page_evaluated_sig = None
                st.session_state.v22_page_result = None
                st.session_state.v22_page_result_meta = None

            expected_page_meta = (*active_run_meta, "page_upload", seg_method, page_sig)
            if st.session_state.v22_page_result_meta != expected_page_meta or predictor is None:
                st.session_state.v22_page_result = None
                st.session_state.v22_page_result_meta = None

            try:
                with Image.open(page_uploaded) as raw_page_img:
                    page_preview = raw_page_img.copy()
                col_p_ctrl1, col_p_ctrl2 = st.columns([1.4, 1.0], vertical_alignment="bottom")
                with col_p_ctrl1:
                    st.write(f"Selected page: `{page_uploaded.name}` ({page_preview.size[0]} x {page_preview.size[1]} px)")
                with col_p_ctrl2:
                    run_page_btn = st.button(
                        "Recognize Multi-Line Page (Experimental)",
                        type="primary",
                        key="alphavision_v22_predict_page",
                        disabled=(predictor is None),
                    )

                if run_page_btn and predictor is not None:
                    st.session_state.v22_page_evaluated_sig = page_sig
                    st.session_state.v22_page_result = None
                    st.session_state.v22_page_result_meta = None

                if (
                    st.session_state.v22_page_evaluated_sig == page_sig
                    and st.session_state.v22_page_result is None
                    and predictor is not None
                ):
                    st.session_state.v22_page_result = predictor.predict_page_image(
                        page_bytes,
                        filename=page_uploaded.name,
                        use_beam_search=use_beam,
                        auto_segment=True,
                        segmentation_method=seg_method,
                    )
                    st.session_state.v22_page_result_meta = expected_page_meta

                if st.session_state.v22_page_result is not None:
                    render_v22_page_prediction_panel(
                        st.session_state.v22_page_result,
                        source_label=page_uploaded.name,
                        active_spec=active_spec,
                        selected_decode_mode=decode_mode,
                        original_source=page_bytes,
                    )
                else:
                    st.image(
                        page_bytes,
                        caption=f"Uploaded page preview: {page_uploaded.name}",
                        width="stretch",
                        alt=f"Uploaded handwritten page preview {page_uploaded.name}",
                    )
            except (InvalidImageError, OSError) as exc:
                st.session_state.v22_page_result = None
                st.session_state.v22_page_result_meta = None
                st.error(f"Could not process uploaded page image: {exc}", title="Invalid uploaded page image")

    with tab_info:
        render_v22_metrics_dashboard(active_spec)


def render_sequence_mode_view() -> None:
    """Render the multi-character / word CRNN experience with safe v2.0 / v2.1 / v2.2 version selection."""
    _init_sequence_session_state()

    selected_label = st.segmented_control(
        "Sequence model version",
        options=[MODEL_V20_LABEL, MODEL_V21_LABEL, MODEL_V22_LABEL],
        selection_mode="single",
        default=MODEL_V20_LABEL,
        required=True,
        persist_state="session",
        key="alphavision_seq_model_version",
        help=(
            f"Choose between {MODEL_V20_LABEL}, {MODEL_V21_LABEL}, and {MODEL_V22_LABEL} "
            "and compare outputs on the same handwriting. Your drawing is preserved across switches."
        ),
    )
    active_spec = get_sequence_model_spec(selected_label or MODEL_V20_LABEL)

    render_model_version_cards(active_spec)
    st.markdown(_load_crnn_summary_badge(active_spec))

    decode_mode = st.sidebar.radio(
        "CTC Decoding (Strictly Lexicon-Free)",
        ("beam_search", "greedy"),
        format_func=lambda m: (
            "Prefix Beam Search (No Dictionary / No LM)"
            if m == "beam_search"
            else "Greedy CTC Argmax"
        ),
        key="alphavision_v2_decode_mode",
    )

    predictor, load_error = load_sequence_predictor_for_spec(active_spec)
    status_slot = st.container()
    with status_slot:
        if load_error is not None:
            st.error(load_error, title=f"{active_spec.label} unavailable", icon=":material/error:")

    active_run_meta = (
        active_spec.version_key,
        str(active_spec.checkpoint_path),
        str(active_spec.calibration_path),
        decode_mode,
    )

    if active_spec.version_key == "v22":
        v22_predictor = predictor if isinstance(predictor, AlphaVisionV22Predictor) else None
        if v22_predictor is None:
            _clear_v22_predictions()
        _render_v22_sequence_workspace(
            active_spec=active_spec,
            predictor=v22_predictor,
            decode_mode=decode_mode,
            active_run_meta=active_run_meta,
        )
        return

    _clear_v22_predictions()
    predictor = predictor if isinstance(predictor, AlphaVisionSequencePredictor) else None
    if predictor is None:
        _clear_v20_v21_predictions()

    tab_draw, tab_upload, tab_metrics = st.tabs(
        [
            "Draw Word / Sequence",
            "Upload Sequence Image",
            "Metrics, Calibration & 2.0 vs 2.1 Comparison",
        ]
    )

    with tab_draw:
        st.write(
            "Draw handwritten English words, short multi-word phrases, or arbitrary mixed-case "
            "strings (`QXMPZ`, `aBcDe`, `lloo`, `rnvv`) across the wide canvas below. Switching between "
            "2.0 and 2.1 keeps your drawing intact and re-runs recognition with the selected model."
        )
        canvas_ev = mount_sequence_drawing_canvas(
            key="alphavision_sequence_canvas",
            restore_url=st.session_state.v2_canvas_data_url,
            stroke_count=st.session_state.v2_canvas_stroke_count,
            polarity=st.session_state.v2_canvas_polarity,
        )
        if canvas_ev.action and canvas_ev.nonce != st.session_state.v2_canvas_nonce:
            st.session_state.v2_canvas_nonce = canvas_ev.nonce
            st.session_state.v2_canvas_polarity = canvas_ev.polarity
            st.session_state.v2_canvas_stroke_count = canvas_ev.stroke_count
            if canvas_ev.action == "clear":
                st.session_state.v2_canvas_data_url = None
                st.session_state.v2_canvas_result = None
                st.session_state.v2_canvas_result_meta = None
            elif canvas_ev.action == "predict" and canvas_ev.data_url:
                st.session_state.v2_canvas_data_url = canvas_ev.data_url
                st.session_state.v2_canvas_result = None
                st.session_state.v2_canvas_result_meta = None

        current_data_url = st.session_state.v2_canvas_data_url
        expected_canvas_meta = (*active_run_meta, current_data_url)
        if (
            st.session_state.v2_canvas_result_meta != expected_canvas_meta
            or predictor is None
            or not current_data_url
        ):
            st.session_state.v2_canvas_result = None
            st.session_state.v2_canvas_result_meta = None

        if (
            current_data_url
            and predictor is not None
            and st.session_state.v2_canvas_result is None
        ):
            try:
                img = decode_data_url_image(current_data_url)
                st.session_state.v2_canvas_result = predictor.predict(
                    img, decode_mode=decode_mode
                )
                st.session_state.v2_canvas_result_meta = expected_canvas_meta
            except InvalidImageError as exc:
                st.error(f"Invalid canvas payload: {exc}", title="Invalid canvas image")
                st.session_state.v2_canvas_result = None
                st.session_state.v2_canvas_result_meta = None

        if st.session_state.v2_canvas_result is not None:
            render_sequence_prediction_panel(
                st.session_state.v2_canvas_result,
                source_label="Interactive Sequence Canvas",
                model_label=active_spec.label,
                checkpoint_name=active_spec.checkpoint_path.name,
                calibration_name=active_spec.calibration_path.name,
            )

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a PNG, JPG, or JPEG containing a handwritten word, phrase, or arbitrary sequence",
            type=["png", "jpg", "jpeg"],
            key="alphavision_v2_uploader",
        )
        if uploaded is None:
            st.session_state.v2_upload_file_sig = None
            st.session_state.v2_upload_evaluated_sig = None
            st.session_state.v2_upload_result = None
            st.session_state.v2_upload_result_meta = None
        else:
            raw_bytes = uploaded.getvalue()
            file_sig = f"{uploaded.name}:{len(raw_bytes)}:{hashlib.sha256(raw_bytes).hexdigest()}"
            if st.session_state.v2_upload_file_sig != file_sig:
                st.session_state.v2_upload_file_sig = file_sig
                st.session_state.v2_upload_evaluated_sig = None
                st.session_state.v2_upload_result = None
                st.session_state.v2_upload_result_meta = None

            expected_upload_meta = (*active_run_meta, file_sig)
            if st.session_state.v2_upload_result_meta != expected_upload_meta or predictor is None:
                st.session_state.v2_upload_result = None
                st.session_state.v2_upload_result_meta = None

            try:
                with Image.open(uploaded) as preview_img:
                    preview_copy = preview_img.copy()
                col_img, col_ctrl = st.columns([1.2, 1.0], vertical_alignment="bottom")
                with col_img:
                    st.image(
                        preview_copy,
                        caption=f"Uploaded: {uploaded.name}",
                        width="stretch",
                        alt=f"Uploaded handwritten sequence image {uploaded.name}",
                    )
                with col_ctrl:
                    run_btn = st.button(
                        "Recognize Uploaded Sequence",
                        type="primary",
                        key="alphavision_v2_predict_upload",
                        disabled=(predictor is None),
                    )
                if run_btn and predictor is not None:
                    st.session_state.v2_upload_evaluated_sig = file_sig
                    st.session_state.v2_upload_result = None
                    st.session_state.v2_upload_result_meta = None

                if (
                    st.session_state.v2_upload_evaluated_sig == file_sig
                    and st.session_state.v2_upload_result is None
                    and predictor is not None
                ):
                    st.session_state.v2_upload_result = predictor.predict(
                        raw_bytes,
                        filename=uploaded.name,
                        decode_mode=decode_mode,
                    )
                    st.session_state.v2_upload_result_meta = expected_upload_meta

                if st.session_state.v2_upload_result is not None:
                    render_sequence_prediction_panel(
                        st.session_state.v2_upload_result,
                        source_label=uploaded.name,
                        model_label=active_spec.label,
                        checkpoint_name=active_spec.checkpoint_path.name,
                        calibration_name=active_spec.calibration_path.name,
                    )
            except (InvalidImageError, OSError) as exc:
                st.session_state.v2_upload_result = None
                st.session_state.v2_upload_result_meta = None
                st.error(f"Could not process uploaded image: {exc}", title="Invalid uploaded image")

    with tab_metrics:
        render_crnn_metrics_dashboard(active_spec=active_spec)
