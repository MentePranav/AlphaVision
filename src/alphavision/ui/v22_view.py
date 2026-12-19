"""Dedicated Streamlit UI views and visualizations for AlphaVision 2.2 (Line & Experimental Page modes)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from alphavision.inference.v22_predictor import (
    CharacterSpanV22,
    PageV22PredictionResult,
    SequenceV22PredictionResult,
)
from alphavision.preprocessing._base import InvalidImageError
from alphavision.preprocessing.v22 import preprocess_v22_image
from alphavision.sequence_config import SequenceModelVersionSpec
from alphavision.v22_config import (
    DEFAULT_CRNN_V22_COMPARISON_PATH,
    V22_CNN_STRIDE,
    V22_PAGE_SEG_APPROACH_B,
    V22_PAGE_SEGMENTATION_LABELS,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

V22_TASK_LINE_LABEL: str = "Handwritten Line Recognition"
V22_TASK_PAGE_LABEL: str = "Multi-Line / Page Recognition (Experimental)"


def _format_v22_char(ch: str) -> str:
    return "[space]" if ch == " " else ch


def decode_exif_rgb_image(source: bytes | Image.Image | np.ndarray) -> np.ndarray:
    """Decode uploaded image bytes, array, or PIL image after EXIF orientation into an RGB uint8 array."""
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return np.ascontiguousarray(arr[:, :, :3])
        return np.ascontiguousarray(arr)
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    with Image.open(io.BytesIO(source)) as raw_img:
        transposed = ImageOps.exif_transpose(raw_img)
        return np.asarray(transposed.convert("RGB"), dtype=np.uint8)


def has_multiline_collapse_evidence(
    orig_rgb: np.ndarray,
    line_result: SequenceV22PredictionResult,
) -> tuple[bool, str | None]:
    """Detect whether a single detected page bounding box likely collapsed multiple handwritten lines."""
    if line_result.bbox_xywh is None:
        return False, None
    page_h, page_w = orig_rgb.shape[:2]
    x, y, w, h = line_result.bbox_xywh
    if h < 110 or w < 90:
        return False, None

    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(page_w, int(x + w))
    y1 = min(page_h, int(y + h))
    if x1 <= x0 or y1 <= y0:
        return False, None

    crop = orig_rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    scale = min(1.0, 220.0 / float(max(gray.shape)))
    if scale < 1.0:
        small = cv2.resize(
            gray,
            (max(16, int(round(gray.shape[1] * scale))), max(16, int(round(gray.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    bg = float(np.median(small))
    exc = np.clip(np.abs(small.astype(np.float32) - bg) - 14.0, 0.0, 255.0)
    max_peaks = 1
    sh_s, sw_s = exc.shape
    for ang in (-10.0, -5.0, 0.0, 5.0, 10.0):
        if ang == 0.0:
            rot_exc = exc
        else:
            cx, cy = sw_s * 0.5, sh_s * 0.5
            m = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
            nw = int(np.ceil(sh_s * abs(m[0, 1]) + sw_s * abs(m[0, 0])))
            nh = int(np.ceil(sh_s * abs(m[0, 0]) + sw_s * abs(m[0, 1])))
            m[0, 2] += nw * 0.5 - cx
            m[1, 2] += nh * 0.5 - cy
            rot_exc = cv2.warpAffine(exc, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)

        proj = rot_exc.sum(axis=1)
        if proj.size < 16 or float(proj.max()) <= 0.0:
            continue
        k = max(3, (proj.size // 36) | 1)
        smooth = np.convolve(proj, np.ones(k, dtype=np.float32) / float(k), mode="same")
        floor = max(float(smooth.max()) * 0.22, 1.0)
        peaks: list[int] = []
        min_gap = max(8, k * 2)
        in_band = False
        band_start = 0
        for row_i, val in enumerate(smooth):
            if val >= floor and not in_band:
                in_band = True
                band_start = row_i
            elif (val < floor * 0.52 or row_i == smooth.size - 1) and in_band:
                in_band = False
                band_mid = (band_start + row_i) // 2
                if not peaks or (band_mid - peaks[-1]) >= min_gap:
                    peaks.append(band_mid)
        if len(peaks) > max_peaks:
            max_peaks = len(peaks)

    tall_for_page = page_h >= 220 and float(h) > 0.34 * float(page_h) and float(h) > 0.26 * float(max(w, 1))
    aspect_collapsed = float(h) >= 140.0 and float(h) > 0.38 * float(max(w, 1)) and line_result.is_uncertain
    if max_peaks >= 2 and (float(h) >= 120.0 or tall_for_page):
        return (
            True,
            f"Only 1 region was detected (bbox {w}x{h} px), but ink density shows ~{max_peaks} distinct horizontal text bands. "
            "Segmentation likely failed to separate multiple lines.",
        )
    if tall_for_page or aspect_collapsed:
        return (
            True,
            f"Only 1 suspiciously tall region (bbox {w}x{h} px on a {page_w}x{page_h} px page) was detected; "
            "multiple handwritten lines may have merged into one region.",
        )
    return False, None


def flag_page_line_issues(
    lines: Sequence[SequenceV22PredictionResult],
    *,
    page_size_wh: tuple[int, int] | None = None,
    collapse_reasons: Sequence[str | None] | None = None,
) -> list[tuple[str, ...]]:
    """Return human-readable uncertainty and geometric segmentation warnings per detected page line."""
    boxes = [lr.bbox_xywh for lr in lines if lr.bbox_xywh is not None]
    med_w = float(np.median([b[2] for b in boxes])) if boxes else 0.0
    med_h = float(np.median([b[3] for b in boxes])) if boxes else 0.0

    flags_per_line: list[tuple[str, ...]] = []
    for idx, lr in enumerate(lines):
        flags: list[str] = []
        if lr.is_blank or not lr.text.strip():
            flags.append("Empty or blank line output")
        elif lr.is_uncertain:
            flags.append("Low sequence confidence")

        unc_chars = sum(1 for sp in lr.character_spans if sp.low_confidence)
        if unc_chars > 0:
            flags.append(f"{unc_chars} uncertain char(s)")

        if collapse_reasons is not None and idx < len(collapse_reasons) and collapse_reasons[idx]:
            flags.append("Segmentation potentially failed: single tall region covers multiple lines")

        if lr.bbox_xywh is not None:
            x, y, w, h = lr.bbox_xywh
            if w < 28 or h < 14 or (len(lines) >= 2 and med_w >= 80.0 and w < 0.22 * med_w and len(lr.text.strip()) <= 2):
                flags.append("Potential over-segmentation / small fragment")
            if len(lines) >= 2 and med_h >= 16.0 and h > 2.25 * med_h:
                flags.append("Tall bounding box (possible merged lines)")
            elif len(lines) == 1 and (collapse_reasons is None or not collapse_reasons[idx]):
                tall_single = h >= 140 and h > 0.34 * max(w, 1)
                if page_size_wh is not None and page_size_wh[1] >= 220:
                    tall_single = tall_single or (h >= 120 and h > 0.34 * page_size_wh[1])
                if tall_single:
                    flags.append("Segmentation potentially failed: suspiciously tall single region")
            for j, other in enumerate(lines):
                if j == idx or other.bbox_xywh is None:
                    continue
                ox, oy, ow, oh = other.bbox_xywh
                x_ov = min(x + w, ox + ow) - max(x, ox)
                y_ov = min(y + h, oy + oh) - max(y, oy)
                if x_ov > 0 and y_ov > 0.55 * min(h, oh):
                    flags.append("Overlapping bounding box")
                    break

        flags_per_line.append(tuple(dict.fromkeys(flags)))
    return flags_per_line


def render_page_line_boxes_overlay(
    page_source: bytes | Image.Image | np.ndarray,
    lines: Sequence[SequenceV22PredictionResult],
    line_flags: Sequence[tuple[str, ...]],
) -> np.ndarray:
    """Draw numbered reading-order line boxes on the EXIF-aligned page image."""
    rgb = decode_exif_rgb_image(page_source).copy()
    h_img, w_img = rgb.shape[:2]
    thickness = max(2, int(round(min(h_img, w_img) / 280)))
    font_scale = max(0.5, min(1.2, w_img / 1100.0))

    for idx, lr in enumerate(lines):
        if lr.bbox_xywh is None:
            continue
        x, y, w, h = lr.bbox_xywh
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(w_img - 1, int(x + w))
        y1 = min(h_img - 1, int(y + h))
        flagged = bool(line_flags[idx]) if idx < len(line_flags) else lr.is_uncertain
        color = (217, 119, 6) if flagged else (15, 118, 110)

        cv2.rectangle(rgb, (x0, y0), (x1, y1), color, thickness)
        tag = f"L{idx + 1}{'!' if flagged else ''}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        ty0 = max(0, y0 - th - 8)
        ty1 = max(th + 8, y0)
        tx1 = min(w_img - 1, x0 + tw + 10)
        cv2.rectangle(rgb, (x0, ty0), (tx1, ty1), color, -1)
        cv2.putText(
            rgb,
            tag,
            (x0 + 5, ty1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return rgb


def _draw_v22_strip_alignment_overlay(
    source: Any,
    spans: Sequence[CharacterSpanV22],
) -> tuple[np.ndarray, float, str, int] | None:
    """Render preprocessed H=64 v2.2 strip overlaid with CTC frame spans."""
    try:
        strip = preprocess_v22_image(source)
    except InvalidImageError:
        return None
    if strip.is_blank or strip.tensor_chw is None:
        return None

    # Convert white-on-black [0, 1] strip into legible dark-on-light RGB preview
    dark_on_light = (255.0 * (1.0 - np.clip(strip.tensor_chw[0], 0.0, 1.0))).astype(np.uint8)
    rgb = cv2.cvtColor(dark_on_light, cv2.COLOR_GRAY2RGB)
    scale = 2
    up = cv2.resize(rgb, (rgb.shape[1] * scale, rgb.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    h_up, w_up = up.shape[:2]

    for idx, sp in enumerate(spans):
        color = (217, 119, 6) if sp.low_confidence else ((15, 118, 110) if idx % 2 == 0 else (37, 99, 235))
        x0 = max(0, sp.start_frame * V22_CNN_STRIDE * scale)
        x1 = min(w_up - 1, max(x0 + 4, (sp.end_frame + 1) * V22_CNN_STRIDE * scale))
        cv2.rectangle(up, (x0, 2), (x1, h_up - 3), color, 1)
    return up, strip.deskew_angle_deg, strip.polarity, strip.valid_width


def render_v22_transparency_notice() -> None:
    """Render a concise honesty/limitations notice tailored to AlphaVision 2.2."""
    st.info(
        "Recognition accuracy depends on handwriting style, image quality, line segmentation, "
        "and visual character ambiguity (such as `O`/`0`, `1`/`l`/`I`, or `r`/`h`). "
        "AlphaVision 2.2 uses strictly lexicon-free CTC decoding without dictionary or language-model "
        "rewriting, preserves unusual sequences verbatim, and does not guarantee error-free output.",
        title="Model Behavior & Limitations Notice",
        icon=":material/info:",
    )


def render_v22_line_prediction_panel(
    result: SequenceV22PredictionResult,
    source_label: str,
    *,
    active_spec: SequenceModelVersionSpec,
    selected_decode_mode: str,
    char_gate: float = 0.28,
    source_image_or_bytes: Any = None,
) -> None:
    """Render AlphaVision 2.2 line prediction, calibrated confidence, and character uncertainty."""
    st.subheader(f"Handwritten Line Recognition — {source_label}")
    decode_label = "Prefix Beam Search" if selected_decode_mode == "beam_search" else "Greedy CTC Argmax"
    st.caption(
        f"Model used: **{active_spec.label}** (`{active_spec.checkpoint_path.name}` + "
        f"`{active_spec.calibration_path.name}`) | Decode: `{decode_label}` (strictly lexicon-free, "
        "74-character vocabulary)"
    )

    if result.is_blank:
        st.warning(
            result.rejection_reason or "Input appears blank or contains insufficient ink.",
            title="Blank or Empty Input Rejected",
            icon=":material/warning:",
        )
        return

    if result.is_uncertain:
        st.warning(
            f"{result.rejection_reason or 'Confidence fell below calibrated validation thresholds.'}\n\n"
            "A tentative lexicon-free decode is shown below for inspection, but it did **not** pass "
            "validation uncertainty thresholds.",
            title="Low Confidence / Uncertain Line Prediction",
            icon=":material/warning:",
        )
        if result.text:
            st.info(
                f"Tentative Lexicon-Free Output (Uncertain): Confidence **{result.sequence_confidence:.1%}**",
                title="Tentative Sequence (Uncertain)",
            )
            st.code(result.text, language=None)
    else:
        st.success(
            f"Recognized Text (Lexicon-Free): **{result.text}** | "
            f"Calibrated Sequence Confidence: **{result.sequence_confidence:.1%}**",
            title=f"Accepted Prediction — {active_spec.label}",
            icon=":material/check_circle:",
        )
        st.code(result.text, language=None)

    spans = result.character_spans
    uncertain_pairs = [
        (idx + 1, sp) for idx, sp in enumerate(spans) if sp.low_confidence
    ]
    min_char_conf = min((sp.calibrated_confidence for sp in spans), default=0.0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calibrated Seq Conf", f"{result.sequence_confidence:.1%}")
    m2.metric("Min Char Conf", f"{min_char_conf:.1%}" if spans else "n/a")
    m3.metric("Uncertain Chars", f"{len(uncertain_pairs)} / {len(spans)}")
    m4.metric("CPU Latency", f"{result.latency_ms:.1f} ms")

    st.caption(
        f"Calibrated values use temperature-scaled CTC + validation Platt scaling "
        f"(`calibrated={result.calibrated}`; raw geometric frame prob `{result.raw_geometric_prob:.1%}`, "
        f"mean entropy `{result.mean_entropy:.3f}`). Calibration is an empirical estimate, not an accuracy guarantee."
    )

    if spans:
        if uncertain_pairs:
            flagged_desc = ", ".join(
                f"pos {pos} `{_format_v22_char(sp.char)}` ({sp.calibrated_confidence:.1%})"
                for pos, sp in uncertain_pairs
            )
            st.warning(
                f"{len(uncertain_pairs)} character(s) scored below the `{char_gate:.0%}` character "
                f"confidence gate: {flagged_desc}.",
                title="Uncertain Characters Highlighted",
                icon=":material/flag:",
            )

        st.markdown("**Character Sequence & Per-Character Uncertainty Badges**")
        chips = []
        for idx, sp in enumerate(spans):
            disp = _format_v22_char(sp.char)
            if sp.low_confidence:
                chips.append(f":orange-badge[{idx + 1}: {disp} ({sp.calibrated_confidence:.0%}) ?]")
            else:
                chips.append(f":green-badge[{idx + 1}: {disp} ({sp.calibrated_confidence:.0%})]")
        st.markdown(" ".join(chips))

        col_chart, col_table = st.columns([1.05, 1.25])
        with col_chart:
            st.markdown("**Per-Character Calibrated Confidence**")
            labels = [f"{idx + 1}: {_format_v22_char(sp.char)}" for idx, sp in enumerate(spans)]
            scores = [sp.calibrated_confidence * 100.0 for sp in spans]
            fig, ax = plt.subplots(figsize=(5.6, max(2.4, 0.34 * len(labels) + 0.9)))
            y_pos = np.arange(len(labels))
            colors = ["#d97706" if sp.low_confidence else "#0f766e" for sp in spans]
            ax.barh(y_pos, scores, color=colors)
            ax.axvline(char_gate * 100.0, color="#b45309", linestyle="--", linewidth=1.1, label="Char gate")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.set_xlim(0.0, 105.0)
            ax.set_xlabel("Calibrated Confidence (%)")
            ax.grid(axis="x", alpha=0.25)
            for idx_b, sc in enumerate(scores):
                ax.text(min(sc + 1.5, 96.0), idx_b, f"{sc:.1f}%", va="center", fontsize=8)
            fig.tight_layout()
            st.pyplot(
                fig,
                width="stretch",
                alt=f"Per-character calibrated confidence bar chart for line text {result.text}",
            )
            plt.close(fig)

        with col_table:
            st.markdown("**Character Span Breakdown**")
            rows = [
                {
                    "Pos": idx + 1,
                    "Char": _format_v22_char(sp.char),
                    "Calibrated Conf": f"{sp.calibrated_confidence:.1%}",
                    "Raw CTC Peak": f"{sp.raw_frame_prob:.1%}",
                    "CTC Frames": f"{sp.start_frame}-{sp.end_frame}",
                    "Uncertainty": "Uncertain (< gate)" if sp.low_confidence else "Accepted",
                }
                for idx, sp in enumerate(spans)
            ]
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                alt=f"Character-level calibrated confidence and uncertainty table for {result.text}",
            )

    if source_image_or_bytes is not None:
        with st.expander("Line Preprocessing & Frame Alignment Strip", expanded=False):
            overlay_info = _draw_v22_strip_alignment_overlay(source_image_or_bytes, spans)
            if overlay_info is not None:
                overlay_img, deskew_deg, pol, valid_w = overlay_info
                st.caption(
                    f"Normalized `H=64` strip (`valid_width={valid_w} px`, polarity `{pol}`, "
                    f"estimated deskew `{deskew_deg:.1f}°`). Amber boxes mark low-confidence characters."
                )
                st.image(
                    overlay_img,
                    caption="Normalized H=64 grayscale strip with aligned character frame boxes",
                    width="stretch",
                    alt="Preprocessed 64-pixel height handwritten line strip overlaid with character frame boxes",
                )


def render_v22_page_prediction_panel(
    result: PageV22PredictionResult,
    source_label: str,
    *,
    active_spec: SequenceModelVersionSpec,
    selected_decode_mode: str,
    original_source: bytes | Image.Image,
) -> None:
    """Render AlphaVision 2.2 experimental multi-line/page boundaries, per-line text, and combined lines."""
    st.subheader(f"Multi-Line / Page Recognition (Experimental) — {source_label}")
    seg_label = V22_PAGE_SEGMENTATION_LABELS.get(result.segmentation_method, result.segmentation_method)
    if result.segmentation_method == V22_PAGE_SEG_APPROACH_B:
        st.badge(f"Experimental Segmenter: {seg_label}", icon=":material/science:", color="orange")
    else:
        st.badge(f"Segmenter: {seg_label}", icon=":material/view_agenda:", color="blue")
    decode_label = "Prefix Beam Search" if selected_decode_mode == "beam_search" else "Greedy CTC Argmax"
    st.caption(
        f"Model used: **{active_spec.label}** (`{active_spec.checkpoint_path.name}` + "
        f"`{active_spec.calibration_path.name}`) | Segmentation: **{seg_label}** | "
        f"Decode: `{decode_label}` (strictly lexicon-free)."
    )

    orig_rgb: np.ndarray | None = None
    collapse_failed = False
    collapse_reason: str | None = None
    try:
        orig_rgb = decode_exif_rgb_image(original_source)
        if len(result.lines) == 1 and not result.is_blank:
            collapse_failed, collapse_reason = has_multiline_collapse_evidence(orig_rgb, result.lines[0])
        line_flags = flag_page_line_issues(
            result.lines,
            page_size_wh=(orig_rgb.shape[1], orig_rgb.shape[0]),
            collapse_reasons=[collapse_reason] if len(result.lines) == 1 else None,
        )
        overlay_rgb = (
            orig_rgb
            if result.is_blank or not result.lines
            else render_page_line_boxes_overlay(orig_rgb, result.lines, line_flags)
        )
        col_orig, col_box = st.columns(2, gap="medium")
        with col_orig:
            st.image(
                orig_rgb,
                caption=f"Original page: {source_label}",
                width="stretch",
                alt=f"Original uploaded handwritten page image {source_label}",
            )
        with col_box:
            st.image(
                overlay_rgb,
                caption=(
                    "Detected reading-order line boundaries (teal = passed checks, amber = uncertain "
                    "prediction or potential segmentation issue)"
                ),
                width="stretch",
                alt=(
                    f"Page {source_label} annotated with {result.num_lines} detected line bounding "
                    "boxes and uncertainty color coding"
                ),
            )
    except (InvalidImageError, OSError) as exc:
        line_flags = flag_page_line_issues(result.lines)
        st.error(f"Could not render page boundary overlay: {exc}", title="Page Visualization Error")

    if result.is_blank or not result.lines:
        st.warning(
            result.rejection_reason or "Page appears blank or yielded no readable handwritten lines.",
            title="Blank or Unsegmented Page Rejected",
            icon=":material/warning:",
        )
        return

    flagged_lines = [idx + 1 for idx, fl in enumerate(line_flags) if fl]
    p1, p2, p3, p4 = st.columns(4)
    lines_metric_val = (
        f"{result.num_lines} / {result.total_detected_lines}"
        if result.segmentation_truncated and result.total_detected_lines is not None
        else str(result.num_lines)
    )
    p1.metric("Detected Lines", lines_metric_val)
    p2.metric("Flagged Lines", f"{len(flagged_lines)} / {result.num_lines}")
    p3.metric("Weighted Confidence", f"{result.overall_confidence:.1%}")
    p4.metric("Total CPU Latency", f"{result.total_latency_ms:.0f} ms")

    if result.segmentation_truncated and result.segmentation_warning:
        st.warning(
            result.segmentation_warning,
            title="Page Line-Limit Truncation Warning",
            icon=":material/warning:",
        )
    elif result.segmentation_warning:
        st.warning(
            result.segmentation_warning,
            title="Page Line-Limit Advisory",
            icon=":material/warning:",
        )

    if collapse_failed:
        st.error(
            f"{collapse_reason}\n\n"
            "Because page-to-line segmentation appears to have failed on this input, the decoded string "
            "below is **not** a reliable page transcription. Inspect the bounding-box overlay above or "
            "try **Handwritten Line Recognition** if this image is a single handwritten strip.",
            title="Page Segmentation Potentially Failed — Transcription Unreliable",
            icon=":material/error:",
        )
    elif result.is_uncertain or flagged_lines:
        warn_parts = []
        if result.is_uncertain and result.rejection_reason:
            warn_parts.append(result.rejection_reason)
        if flagged_lines:
            warn_parts.append(
                f"Flagged line(s) for low confidence or potential split/merge segmentation issues: "
                f"{', '.join(f'L{n}' for n in flagged_lines)}."
            )
        st.warning(
            "\n\n".join(warn_parts),
            title="Page Uncertainty & Segmentation Warnings",
            icon=":material/warning:",
        )

    if collapse_failed:
        st.markdown("### Tentative Unreliable Transcription (Segmentation Warning)")
    else:
        st.markdown("### Combined Page Transcription (Line Breaks Preserved)")
    st.code(result.text or "(no non-empty line text decoded)", language=None)
    st.download_button(
        "Download Tentative Transcription (.txt)" if collapse_failed else "Download Page Transcription (.txt)",
        data=result.text or "",
        file_name=f"{Path(source_label).stem}_alphavision_v22.txt",
        mime="text/plain",
        key="alphavision_v22_download_page_txt",
    )

    st.markdown("### Detected Line-by-Line Predictions")
    line_rows = []
    for idx, lr in enumerate(result.lines):
        flags = line_flags[idx] if idx < len(line_flags) else ()
        bbox_str = (
            f"x={lr.bbox_xywh[0]}, y={lr.bbox_xywh[1]}, w={lr.bbox_xywh[2]}, h={lr.bbox_xywh[3]}"
            if lr.bbox_xywh is not None
            else "n/a"
        )
        unc_cnt = sum(1 for sp in lr.character_spans if sp.low_confidence)
        line_rows.append(
            {
                "Line": f"L{idx + 1}",
                "Recognized Text": lr.text if lr.text else "(blank)",
                "Seq Conf": f"{lr.sequence_confidence:.1%}",
                "Uncertain Chars": f"{unc_cnt}/{len(lr.character_spans)}",
                "Bounding Box": bbox_str,
                "Status / Flags": "; ".join(flags) if flags else "Accepted",
            }
        )
    st.dataframe(
        pd.DataFrame(line_rows),
        hide_index=True,
        width="stretch",
        alt=f"Per-line handwritten recognition results, confidence, bounding boxes, and segmentation flags for {source_label}",
    )

    with st.expander("Inspect Individual Detected Lines & Uncertain Characters", expanded=False):
        for idx, lr in enumerate(result.lines):
            flags = line_flags[idx] if idx < len(line_flags) else ()
            with st.container(border=True):
                if flags:
                    st.badge(f"Line {idx + 1} — Flagged: {'; '.join(flags)}", color="orange")
                else:
                    st.badge(f"Line {idx + 1} — Accepted ({lr.sequence_confidence:.1%})", color="green")
                st.write(f"**Text:** `{lr.text or '(empty)'}` | **Confidence:** {lr.sequence_confidence:.1%} | **Latency:** {lr.latency_ms:.1f} ms")
                if lr.character_spans:
                    chips = [
                        (
                            f":orange-badge[{_format_v22_char(sp.char)}?]"
                            if sp.low_confidence
                            else f":green-badge[{_format_v22_char(sp.char)}]"
                        )
                        for sp in lr.character_spans
                    ]
                    st.markdown("Characters: " + " ".join(chips))


def render_v22_metrics_dashboard(active_spec: SequenceModelVersionSpec) -> None:
    """Display AlphaVision 2.2 separated benchmarks, calibration, version comparisons, and limitations."""
    st.subheader(f"{active_spec.label} — Benchmarks, Calibration & Limitations")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        if active_spec.curves_path.exists():
            st.image(
                str(active_spec.curves_path),
                caption="AlphaVision 2.2 Two-Stage Training Loss & Validation CER Curves",
                width="stretch",
                alt="Stage 1 and Stage 2 CTC training loss and validation CER curves for AlphaVision 2.2",
            )
    with col_c2:
        if active_spec.cal_plot_path.exists():
            st.image(
                str(active_spec.cal_plot_path),
                caption="AlphaVision 2.2 Validation Reliability & Calibration Curves",
                width="stretch",
                alt="Calibration reliability diagram comparing raw vs calibrated sequence confidence on validation splits",
            )

    if active_spec.calibration_path.exists():
        try:
            cal = json.loads(active_spec.calibration_path.read_text(encoding="utf-8"))
            val_m = cal.get("validation_metrics", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("CTC Temperature T", f"{float(cal.get('temperature', 1.0)):.2f}")
            c2.metric("Combined Val ECE", f"{float(val_m.get('ece', 0.0)):.4f}")
            c3.metric("Min Seq Conf Gate", f"{float(cal.get('min_sequence_confidence', 0.0)):.1%}")
            c4.metric("Min Char Conf Gate", f"{float(cal.get('min_char_confidence', 0.0)):.1%}")
            st.caption(
                f"Calibration fit on `{cal.get('calibration_source', 'validation')}` "
                f"(`{val_m.get('num_val_sequences', 0)}` held-out validation sequences; "
                f"val OOD rejection at gate `{float(val_m.get('ood_rejection_rate_at_threshold', 0.0)):.1%}`)."
            )
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            st.warning(f"Could not read v2.2 calibration metadata: {exc}", title="Calibration Read Warning")

    if active_spec.eval_report_path.exists():
        try:
            rep = json.loads(active_spec.eval_report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            st.warning(f"Could not parse v2.2 evaluation report: {exc}", title="Evaluation Report Error")
            rep = {}

        if rep:
            st.markdown("### Held-Out Benchmarks (Separated by Dataset & Granularity)")
            st.caption(
                "Each dataset slice and granularity (single lines, cropped words, full pages, synthetic) is "
                "reported separately below without combining incompatible metrics into a single accuracy score."
            )

            rows: list[dict[str, str]] = []
            slice_specs = (
                ("iam_line_test", "IAM Line Test (RWTH Writer-Disjoint)", "Real handwritten lines"),
                ("gnhk_word_test", "GNHK Word Test (Polygon-Rectified)", "Real cropped words"),
                ("gnhk_line_test", "GNHK Full-Line Test", "Real handwritten lines"),
                ("synthetic_heldout_test", "Synthetic Held-Out Test (EMNIST + Fonts)", "Mixed case/digits/punct"),
            )
            for key, label, desc in slice_specs:
                entry = rep.get(key)
                if not isinstance(entry, dict):
                    continue
                lat = entry.get("latency_ms", {})
                cal_sub = entry.get("calibration", {})
                rows.append(
                    {
                        "Evaluation Slice": label,
                        "Type": desc,
                        "Samples": str(entry.get("count", 0)),
                        "CER": f"{100.0 * float(entry.get('cer', 0.0)):.2f}%",
                        "WER": f"{100.0 * float(entry.get('wer', 0.0)):.2f}%",
                        "Exact Seq Acc": f"{100.0 * float(entry.get('exact_accuracy', 0.0)):.2f}%",
                        "ECE": f"{float(cal_sub.get('ece', 0.0)):.4f}" if cal_sub else "n/a",
                        "Mean Latency": f"{float(lat.get('mean', 0.0)):.1f} ms" if lat else "n/a",
                    }
                )

            fp = rep.get("gnhk_full_page_test")
            if isinstance(fp, dict):
                fp_lat = fp.get("latency_ms", {})
                rows.append(
                    {
                        "Evaluation Slice": "GNHK Full-Page Test (Experimental End-to-End)",
                        "Type": "Unsegmented whole pages",
                        "Samples": f"{fp.get('pages_evaluated', 0)} pages",
                        "CER": f"{100.0 * float(fp.get('page_stream_cer', 0.0)):.2f}%",
                        "WER": f"{100.0 * float(fp.get('page_stream_wer', 0.0)):.2f}%",
                        "Exact Seq Acc": "n/a (stream)",
                        "ECE": "n/a",
                        "Mean Latency": f"{float(fp_lat.get('mean', 0.0)):.1f} ms" if fp_lat else "n/a",
                    }
                )

            if rows:
                st.dataframe(
                    pd.DataFrame(rows),
                    hide_index=True,
                    width="stretch",
                    alt="AlphaVision 2.2 benchmark metrics strictly separated across IAM lines, GNHK words, GNHK lines, GNHK full pages, and synthetic held-out splits",
                )

            if isinstance(fp, dict):
                st.caption(
                    f"GNHK Full-Page Segmentation Check: mean ground-truth lines/page `"
                    f"{float(fp.get('mean_gt_lines_per_page', 0.0)):.2f}` vs mean detected strips/page `"
                    f"{float(fp.get('mean_detected_lines_per_page', 0.0)):.2f}` (page stream CER includes "
                    f"segmentation over/under-splits)."
                )

            probes_block = rep.get("required_probe_and_ood", {})
            if isinstance(probes_block, dict):
                q1, q2, q3 = st.columns(3)
                q1.metric("Mandatory Probes CER", f"{100.0 * float(probes_block.get('probe_cer', 0.0)):.2f}%")
                q2.metric("Mandatory Probes Exact", f"{100.0 * float(probes_block.get('probe_exact_accuracy', 0.0)):.2f}%")
                q3.metric(
                    "Independent OOD Rejection",
                    f"{probes_block.get('ood_rejected', 0)}/{probes_block.get('ood_total', 0)} "
                    f"({100.0 * float(probes_block.get('ood_rejection_rate', 0.0)):.1f}%)",
                )
    else:
        st.info(f"No evaluation report found yet at `{active_spec.eval_report_path}`.")

    if DEFAULT_CRNN_V22_COMPARISON_PATH.exists():
        try:
            cmp_data = json.loads(DEFAULT_CRNN_V22_COMPARISON_PATH.read_text(encoding="utf-8"))
            st.markdown("### Controlled Version Comparison on Shared Evaluation Slices")
            cmp_rows = [
                {
                    "Shared Slice": "IAM Lines (300 RWTH lines, 74-char target)",
                    "v2.0 CER": f"{100.0 * cmp_data['v20_on_iam_slice']['full_74class_eval']['cer']:.2f}%",
                    "v2.1 CER": f"{100.0 * cmp_data['v21_on_iam_slice']['full_74class_eval']['cer']:.2f}%",
                    "v2.2 CER": f"{100.0 * cmp_data['v22_on_iam_slice_full_74']['cer']:.2f}%",
                    "Note": "v2.2 reduces full-line CER (note v2.0/v2.1 lack digits/punct).",
                },
                {
                    "Shared Slice": "IAM Lines (62 common 53-class letters-only)",
                    "v2.0 CER": f"{100.0 * cmp_data['v20_on_iam_slice']['common_53class_letters_only']['cer']:.2f}%",
                    "v2.1 CER": f"{100.0 * cmp_data['v21_on_iam_slice']['common_53class_letters_only']['cer']:.2f}%",
                    "v2.2 CER": f"{100.0 * cmp_data['v22_on_iam_slice_common_53']['cer']:.2f}%",
                    "Note": "Letters-only apples-to-apples line slice.",
                },
                {
                    "Shared Slice": "GNHK Words (353 common 53-class letters-only)",
                    "v2.0 CER": f"{100.0 * cmp_data['v20_on_gnhk_word_slice']['common_53class_letters_only']['cer']:.2f}%",
                    "v2.1 CER": f"{100.0 * cmp_data['v21_on_gnhk_word_slice']['common_53class_letters_only']['cer']:.2f}%",
                    "v2.2 CER": f"{100.0 * cmp_data['v22_on_gnhk_word_slice_common_53']['cer']:.2f}%",
                    "Note": "Known short-word regression for v2.2 vs v2.0/v2.1.",
                },
            ]
            st.dataframe(
                pd.DataFrame(cmp_rows),
                hide_index=True,
                width="stretch",
                alt="Controlled CER comparison across AlphaVision 2.0, 2.1, and 2.2 on shared IAM line and GNHK word subsets",
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass

    st.warning(
        "- **Short-word GNHK regression vs v2.0:** On the shared 353-word 53-class GNHK word subset, "
        "v2.2 scores `45.51%` CER (`29.18%` exact) vs v2.0 `34.64%` CER (`41.93%` exact), in part due "
        "to 74-class ambiguity between letters, digits, and punctuation on short camera crops.\n"
        "- **Full-page over-segmentation (Experimental):** Unsegmented GNHK pages average `15.85` detected "
        "lines vs `10.97` ground-truth lines (`79.41%` page-stream CER), splitting noisy page clutter, "
        "ruled markings, or stray strokes into extra fragments.\n"
        "- **IAM calibration shift:** Combined validation calibration yielded `0.053` ECE, whereas held-out "
        "RWTH IAM multi-word lines exhibit `0.153` ECE (over-confident on hard whole lines where exact full-line "
        "match is `1.96%`).\n"
        "- **Higher CPU inference latency:** Mean CPU latency is `~150.4 ms` per IAM line (`p95 ~230.3 ms`) "
        "and `~2,918 ms` per full GNHK page, higher than v2.0 (`83.3 ms`) and v2.1 (`101.0 ms`).\n"
        "- **Data governance:** IAM-line weights are restricted to non-commercial research; GNHK follows CC BY 4.0 attribution.",
        title="Known Limitations — AlphaVision 2.2 (Experimental)",
        icon=":material/warning:",
    )
