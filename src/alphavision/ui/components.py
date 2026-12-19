"""Reusable Streamlit UI panels for predictions, probabilities, and performance metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from alphavision.config import (
    ARTIFACTS_DIR,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_EVALUATION_REPORT_PATH,
    DEFAULT_TRAINING_HISTORY_PATH,
)
from alphavision.inference.predictor import PredictionResult


def _render_probability_chart(result: PredictionResult) -> None:
    """Render ranked horizontal probability bar chart and full 26-letter distribution table."""
    if not result.ranked_probabilities:
        return

    letters = [item.letter for item in result.ranked_probabilities]
    pcts = [item.percentage for item in result.ranked_probabilities]

    st.markdown("#### Ranked Probability Distribution (All 26 Letters)")

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    y_pos = np.arange(len(letters))
    colors = [
        "#1d4ed8" if (i == 0 and result.is_accepted) else ("#f59e0b" if i == 0 else "#94a3b8")
        for i in range(len(letters))
    ]
    ax.barh(y_pos, pcts, color=colors, height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(letters, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(100.0, max(pcts) * 1.15))
    ax.set_xlabel("Calibrated Score (%)")
    ax.set_title("Temperature-Scaled Predictive Distribution (A-Z)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for idx, pct in enumerate(pcts[:5]):
        ax.text(pct + 1.0, idx, f"{pct:.1f}%", va="center", fontsize=8)

    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    with st.expander("View full 26-class ranked probability table", expanded=False):
        df = pd.DataFrame(
            {
                "Rank": list(range(1, len(result.ranked_probabilities) + 1)),
                "Letter": letters,
                "Calibrated Confidence (%)": [round(p, 2) for p in pcts],
            }
        )
        st.dataframe(df, width="stretch", hide_index=True)


def _render_preprocessing_inspector(result: PredictionResult) -> None:
    """Display step-by-step preprocessing stages so users see what the CNN receives."""
    diag = result.diagnostics
    if diag is None:
        return

    with st.expander("Preprocessing Pipeline Inspector", expanded=True):
        cols = st.columns(3)
        with cols[0]:
            st.image(diag.grayscale_input, caption=f"1. Grayscale ({diag.original_size[0]}x{diag.original_size[1]})", clamp=True)
        with cols[1]:
            st.image(diag.binary_mask, caption=f"2. Foreground Mask ({diag.polarity.replace('_', ' ')})", clamp=True)
        with cols[2]:
            st.image(diag.canonical_28x28, caption="3. Canonical 28x28 Input", clamp=True)

        meta_bits = [
            f"**Polarity:** `{diag.polarity}`",
            f"**Components:** `{diag.component_count}`",
            f"**Foreground Ratio:** `{diag.foreground_ratio * 100:.2f}%`",
            f"**Thin-Stroke Thickened:** `{'Yes' if diag.stroke_thickened else 'No'}`",
        ]
        if diag.bounding_box is not None:
            meta_bits.append(f"**Crop Box:** `{diag.bounding_box}`")
        st.caption(" | ".join(meta_bits))


def render_prediction_panel(result: PredictionResult | None) -> None:
    """Render prediction verdict, uncertainty warnings, calibrated confidence, and diagnostics."""
    if result is None:
        st.info("Draw a letter on the canvas and click **Predict Letter**, or upload an image file.")
        return

    if result.is_blank:
        st.warning(
            "**Blank or Empty Input Detected**\n\n"
            + "\n".join(f"- {reason}" for reason in result.rejection_reasons)
        )
        _render_preprocessing_inspector(result)
        return

    if result.is_accepted and result.predicted_letter is not None:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric(
                label="Predicted Alphabet",
                value=result.predicted_letter,
            )
        with c2:
            st.metric(
                label="Calibrated Confidence",
                value=f"{result.confidence_percentage:.1f}%",
                help=(
                    "Temperature-scaled predictive confidence derived on held-out validation data. "
                    "It is an empirical uncertainty estimate over A-Z, not a guarantee of correctness."
                ),
            )
        st.caption(
            "Note: Displayed confidence comes from validation temperature scaling over 26 letter classes "
            "and is not a guarantee of correctness."
        )
    else:
        st.error(
            "**Uncertain / Out-of-Distribution Input — Prediction Withheld**\n\n"
            "The model could not reliably identify a single handwritten English letter in this input.\n\n"
            + "\n".join(f"- {reason}" for reason in result.rejection_reasons)
        )
        if result.top_candidate_letter is not None:
            st.info(
                f"Closest unaccepted candidate: **{result.top_candidate_letter}** "
                f"({result.confidence_percentage:.1f}% calibrated score — below reliability requirements)."
            )

    mcols = st.columns(4)
    mcols[0].metric("Top-2 Margin", f"{result.top2_margin * 100:.1f}%")
    mcols[1].metric("Norm. Entropy", f"{result.normalized_entropy:.3f}")
    mcols[2].metric("Proto Cosine", f"{result.proto_cosine_similarity:.3f}")
    mcols[3].metric("Logit Energy", f"{result.logit_energy:.2f}")

    _render_probability_chart(result)
    _render_preprocessing_inspector(result)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_model_performance_tab() -> None:
    """Display real measured training, calibration, and test evaluation metrics."""
    history_data = _load_json_if_exists(DEFAULT_TRAINING_HISTORY_PATH)
    cal_data = _load_json_if_exists(DEFAULT_CALIBRATION_PATH)
    eval_data = _load_json_if_exists(DEFAULT_EVALUATION_REPORT_PATH)

    if not eval_data or not cal_data:
        st.warning(
            "Evaluation or calibration artifacts are not yet generated. "
            "Run training, calibration, and evaluation commands from README.md."
        )
        return

    test_m = eval_data["emnist_test_metrics"]
    val_cal = cal_data["validation_calibration"]
    thr = cal_data["thresholds"]

    st.subheader("Independent EMNIST Letters Test Performance")
    cols = st.columns(5)
    cols[0].metric("Test Top-1 Acc", f"{test_m['top1_accuracy'] * 100:.2f}%")
    cols[1].metric("Test Top-3 Acc", f"{test_m['top3_accuracy'] * 100:.2f}%")
    cols[2].metric("Macro F1", f"{test_m['macro_f1']:.4f}")
    cols[3].metric("Selective Acc", f"{test_m['selective_accuracy'] * 100:.2f}%")
    cols[4].metric("Accepted Coverage", f"{test_m['selective_coverage'] * 100:.2f}%")

    st.caption(
        f"Evaluated on {test_m['test_samples']:,} untouched EMNIST Letters test images. "
        f"Temperature scaling (T = {cal_data['temperature']:.4f}) adjusted test ECE from "
        f"{test_m['raw_ece']:.4f} to {test_m['calibrated_ece']:.4f} "
        f"(validation ECE {val_cal['raw_ece']:.4f} -> {val_cal['calibrated_ece']:.4f})."
    )

    st.subheader("Validated Rejection Thresholds (Tuned on Validation Data)")
    st.json(
        {
            "temperature": cal_data["temperature"],
            "thresholds": thr,
            "validation_gate_summary": cal_data["validation_gate_summary"],
        }
    )

    plot_paths = [
        ("Training History Curves", ARTIFACTS_DIR / "training_curves.png"),
        ("Validation Calibration & Rejection Experiments", ARTIFACTS_DIR / "calibration_and_rejection.png"),
        ("EMNIST Test Confusion Matrix", ARTIFACTS_DIR / "confusion_matrix.png"),
    ]
    for title, p in plot_paths:
        if p.exists():
            st.markdown(f"#### {title}")
            st.image(str(p), width="stretch")

    st.subheader("Out-of-Dataset Generalization Stress Tests")
    stress = eval_data.get("generalization_stress_suite", {})
    rows = []
    for name, vals in stress.items():
        if name == "independent_ood_rejection":
            continue
        rows.append(
            {
                "Scenario": name,
                "Samples": vals["samples"],
                "Raw Top-1 Acc (%)": round(vals["raw_top1_accuracy"] * 100, 1),
                "Accepted Coverage (%)": round(vals["accepted_coverage"] * 100, 1),
                "Selective Acc (%)": (
                    round(vals["selective_accuracy"] * 100, 1)
                    if vals["selective_accuracy"] is not None
                    else None
                ),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    ood_stats = stress.get("independent_ood_rejection", {})
    if ood_stats:
        st.markdown("#### Independent OOD & Blank Rejection Rates")
        ood_rows = [
            {
                "OOD Category": kind,
                "Samples": vals["total"],
                "Rejected": vals["rejected"],
                "Rejection Rate (%)": round(vals["rejection_rate"] * 100, 1),
            }
            for kind, vals in ood_stats.items()
        ]
        st.dataframe(pd.DataFrame(ood_rows), width="stretch", hide_index=True)

    if history_data:
        with st.expander("Per-Class EMNIST Test Metrics (A-Z)", expanded=False):
            per_cls = eval_data["per_class_metrics"]
            cls_df = pd.DataFrame(
                [
                    {
                        "Letter": letter,
                        "Precision": vals["precision"],
                        "Recall": vals["recall"],
                        "F1": vals["f1"],
                        "Support": vals["support"],
                    }
                    for letter, vals in per_cls.items()
                ]
            )
            st.dataframe(cls_df, width="stretch", hide_index=True)
