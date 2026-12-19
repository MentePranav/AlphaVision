"""Sequence-level preprocessing pipeline for handwritten words and phrases (AlphaVision 2.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch

from alphavision.preprocessing._base import (
    detect_polarity_and_normalize_bg,
    load_image,
    maybe_thicken_thin_strokes,
    to_grayscale_uint8,
)
from alphavision.sequence_config import (
    SEQ_CNN_STRIDE,
    SEQ_IMAGE_HEIGHT,
    SEQ_MAX_WIDTH,
    SEQ_MIN_WIDTH,
    SequencePreprocessProfile,
    V20_PREPROCESS_PROFILE,
    get_preprocess_profile,
)

SEQ_INNER_HEIGHT: int = 40


@dataclass(frozen=True)
class SequencePreprocessDiagnostics:
    """Intermediate images and telemetry from preprocessing a handwritten sequence."""

    original_size: tuple[int, int]  # (width, height)
    polarity: str
    bounding_box: tuple[int, int, int, int] | None
    foreground_ratio: float
    component_count: int
    dynamic_range: float
    stroke_thickened: bool
    is_multiline: bool
    excessive_clutter: bool
    valid_width: int
    padded_width: int
    valid_steps: int
    grayscale_input: np.ndarray  # (H, W) uint8
    binary_mask: np.ndarray  # (H, W) uint8 {0, 255}
    normalized_strip: np.ndarray  # (48, padded_width) uint8 white-on-black


@dataclass(frozen=True)
class SequencePreprocessResult:
    """Structured preprocessing output for handwritten sequence inference."""

    is_valid: bool
    is_blank: bool
    rejection_reason: str | None
    normalized_strip: np.ndarray | None  # (48, padded_width) uint8 white-on-black
    tensor: torch.Tensor | None  # (1, 48, padded_width) float32 normalized
    valid_steps: int
    diagnostics: SequencePreprocessDiagnostics | None


def _detect_multiline(clean_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> bool:
    """Detect whether the cropped foreground contains multiple distinct horizontal text lines."""
    x0, y0, x1, y1 = bbox
    sub = (clean_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    h, w = sub.shape
    if h < 28 or w < 24:
        return False

    row_counts = sub.sum(axis=1)
    active_rows = row_counts > 0
    if not np.any(active_rows):
        return False

    # Group contiguous active row intervals, merging tiny vertical gaps (e.g., i/j dot spacing)
    gap_tolerance = max(3, int(round(0.08 * h)))
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    gap = 0
    for r in range(h):
        if active_rows[r]:
            if not in_band:
                if bands and (r - bands[-1][1] - 1) <= gap_tolerance:
                    start = bands.pop()[0]
                else:
                    start = r
                in_band = True
            gap = 0
        else:
            if in_band:
                gap += 1
                if gap > gap_tolerance:
                    bands.append((start, r - gap))
                    in_band = False
    if in_band:
        bands.append((start, h - 1))

    if len(bands) < 2:
        return False

    # A true second text line must span meaningful width and carry substantial ink mass
    total_ink = float(sub.sum())
    major_lines = 0
    for r0, r1 in bands:
        band_slice = sub[r0 : r1 + 1, :]
        band_h = r1 - r0 + 1
        cols_active = np.where(band_slice.sum(axis=0) > 0)[0]
        if len(cols_active) == 0:
            continue
        span_w = int(cols_active.max() - cols_active.min() + 1)
        band_ink = float(band_slice.sum())
        if band_h >= 8 and span_w >= max(16, int(0.30 * w)) and band_ink >= 0.14 * total_ink:
            major_lines += 1

    return major_lines >= 2


def _suppress_border_rule_lines(fg_clean: np.ndarray) -> np.ndarray:
    """Suppress thin full-width horizontal ruled paper borders without trimming glyph bottoms."""
    h, w = fg_clean.shape
    if h < 20 or w < 32:
        return fg_clean
    out = fg_clean.copy()
    edge = max(3, min(6, h // 10))
    active = out >= 18.0
    v_thick = cv2.boxFilter(
        active.astype(np.float32),
        -1,
        (1, 9),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    for r in list(range(edge)) + list(range(max(edge, h - edge), h)):
        if np.count_nonzero(active[r]) >= 0.82 * w:
            rule_cols = active[r] & (v_thick[r] <= 4.5)
            out[r, rule_cols] = 0
    return out


def _extract_sequence_foreground_mask(
    fg_clean: np.ndarray,
    profile: SequencePreprocessProfile = V20_PREPROCESS_PROFILE,
) -> tuple[np.ndarray, int, tuple[int, int, int, int] | None, bool, bool]:
    """Segment foreground strokes for horizontal sequences while preserving i/j dots and crossbars."""
    work_fg = fg_clean
    h, w = work_fg.shape
    for_thresh = (
        cv2.GaussianBlur(work_fg, (3, 3), sigmaX=0.6)
        if min(h, w) >= 64
        else work_fg
    )
    otsu_thresh, _ = cv2.threshold(
        for_thresh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    effective_thresh = max(float(otsu_thresh), 14.0)
    raw_mask = (work_fg >= effective_thresh).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        raw_mask, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(work_fg), 0, None, False, False

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    # Estimate vertical text band from large strokes so small i/j dots inside the line survive
    major_cutoff = max(4, int(round(0.08 * max_area)))
    major_tops = [
        int(stats[i, cv2.CC_STAT_TOP])
        for i in range(1, num_labels)
        if int(stats[i, cv2.CC_STAT_AREA]) >= major_cutoff
    ]
    major_bottoms = [
        int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, num_labels)
        if int(stats[i, cv2.CC_STAT_AREA]) >= major_cutoff
    ]
    band_top = min(major_tops) if major_tops else 0
    band_bot = max(major_bottoms) if major_bottoms else h
    band_h = max(1, band_bot - band_top)

    min_keep_outside = max(4, min(25, int(round(0.005 * max_area))))
    min_keep_in_band = max(2, min(10, int(round(0.0015 * max_area))))

    clean_mask = np.zeros_like(work_fg)
    kept_components = 0
    for comp_idx in range(1, num_labels):
        area = int(stats[comp_idx, cv2.CC_STAT_AREA])
        cy = float(centroids[comp_idx, 1])
        in_text_band = (band_top - 0.35 * band_h) <= cy <= (band_bot + 0.35 * band_h)
        min_req = min_keep_in_band if in_text_band else min_keep_outside
        if area >= min_req:
            clean_mask[labels == comp_idx] = 255
            kept_components += 1

    if kept_components == 0:
        return np.zeros_like(work_fg), 0, None, False, False

    if profile.dual_threshold:
        soft_thresh = max(12.0, 0.42 * effective_thresh)
        soft_mask = (work_fg >= soft_thresh).astype(np.uint8)
        s_num, s_labels, s_stats, s_centroids = cv2.connectedComponentsWithStats(
            soft_mask, connectivity=8
        )
        # Gate soft components by hysteresis touch OR tight local ink neighborhood (never bridging wide gaps)
        near_ink = cv2.dilate(clean_mask, np.ones((7, 13), dtype=np.uint8)) > 0
        seed_hit_ids = set(np.unique(s_labels[clean_mask > 0]).tolist())
        near_hit_ids = set(np.unique(s_labels[near_ink]).tolist())
        hysteresis_mask = clean_mask.copy()
        hyst_count = 0
        for s_idx in range(1, s_num):
            s_area = int(s_stats[s_idx, cv2.CC_STAT_AREA])
            if s_idx in seed_hit_ids:
                hysteresis_mask[s_labels == s_idx] = 255
                hyst_count += 1
                continue
            if s_idx not in near_hit_ids:
                continue
            cy = float(s_centroids[s_idx, 1])
            in_band = (band_top - 0.35 * band_h) <= cy <= (band_bot + 0.35 * band_h)
            if in_band and s_area >= max(4, min_keep_in_band):
                comp_vals = work_fg[s_labels == s_idx]
                if (
                    float(comp_vals.mean()) >= max(20.0, 0.45 * effective_thresh)
                    and float(comp_vals.max()) >= max(28.0, 0.52 * effective_thresh)
                ):
                    hysteresis_mask[s_labels == s_idx] = 255
                    hyst_count += 1
        if np.any(hysteresis_mask):
            clean_mask = hysteresis_mask
            kept_components = max(kept_components, hyst_count)

    ys, xs = np.where(clean_mask > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bbox = (x0, y0, x1, y1)

    fg_ratio = float(len(xs)) / float(h * w)
    excessive_clutter = kept_components > 120 and fg_ratio > 0.30
    is_multiline = _detect_multiline(clean_mask, bbox)

    return clean_mask, kept_components, bbox, is_multiline, excessive_clutter


def _fit_sequence_strip(
    fg_clean: np.ndarray,
    clean_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    target_height: int = SEQ_IMAGE_HEIGHT,
    min_width: int = SEQ_MIN_WIDTH,
    max_width: int | None = None,
    profile: SequencePreprocessProfile = V20_PREPROCESS_PROFILE,
) -> tuple[np.ndarray, int, int, bool]:
    """Crop sequence, preserve aspect/thin strokes, optionally expand horizontally, and pad."""
    eff_max_width = int(max_width) if max_width is not None else int(profile.max_width)
    x0, y0, x1, y1 = bbox
    crop_fg = fg_clean[y0:y1, x0:x1].astype(np.float32)
    crop_mask = (clean_mask[y0:y1, x0:x1] > 0).astype(np.uint8)

    halo_mask = cv2.dilate(crop_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    crop_fg = crop_fg * halo_mask.astype(np.float32)

    nonzero = crop_fg[crop_fg > 0]
    if nonzero.size == 0:
        blank = np.zeros((target_height, min_width), dtype=np.uint8)
        return blank, min_width, min_width // SEQ_CNN_STRIDE, False

    high_val = max(float(np.percentile(nonzero, 98)), float(nonzero.max()) * 0.85, 1.0)
    crop_fg = np.clip(crop_fg * (255.0 / high_val), 0.0, 255.0)

    crop_h, crop_w = crop_fg.shape
    scale_h = float(SEQ_INNER_HEIGHT) / float(max(1, crop_h))
    # Only boost localized 1-2px hairlines when downsampling larger crops (scale_h < 0.85)
    trigger_scale = profile.thin_stroke_max_scale if profile.name == "v20" else 0.85
    crop_fg, stroke_thickened = maybe_thicken_thin_strokes(
        crop_fg,
        crop_mask,
        scale=scale_h,
        target_stroke_radius=1.15 if profile.name == "v20" else 1.25,
        max_dilation_frac=0.045,
        max_trigger_scale=trigger_scale,
        boost_localized_hairlines=(profile.name != "v20"),
    )
    crop_h, crop_w = crop_fg.shape
    scale_h = float(SEQ_INNER_HEIGHT) / float(max(1, crop_h))

    side_pad = 8
    max_content_w = eff_max_width - 2 * side_pad
    new_h = SEQ_INNER_HEIGHT
    new_w = max(2, int(round(crop_w * scale_h * float(profile.horiz_scale))))

    if new_w > max_content_w:
        shrink = float(max_content_w) / float(new_w)
        new_w = max_content_w
        new_h = max(8, int(round(new_h * shrink)))
        effective_scale = scale_h * shrink
    else:
        effective_scale = scale_h

    interp = cv2.INTER_AREA if (effective_scale < 1.0 and float(profile.horiz_scale) <= 1.05) else cv2.INTER_LINEAR
    if effective_scale < 1.0 and float(profile.horiz_scale) > 1.05:
        # Shrink vertical strongly via INTER_AREA-friendly path or standard linear when aspect differs
        interp = cv2.INTER_AREA if scale_h * float(profile.horiz_scale) < 1.0 else cv2.INTER_LINEAR
    elif effective_scale >= 1.0:
        interp = cv2.INTER_CUBIC
    resized = cv2.resize(crop_fg, (new_w, new_h), interpolation=interp)
    resized = np.clip(resized, 0.0, 255.0)

    if effective_scale > 1.25:
        resized = cv2.GaussianBlur(resized, (3, 3), sigmaX=0.4)

    peak = float(resized.max())
    if peak > 0.0:
        resized = np.clip(resized * (255.0 / peak), 0.0, 255.0)

    valid_width = min(eff_max_width, new_w + 2 * side_pad)
    padded_width = max(
        min_width,
        int(math.ceil(valid_width / float(SEQ_CNN_STRIDE))) * SEQ_CNN_STRIDE,
    )
    padded_width = min(eff_max_width, padded_width)
    valid_width = min(valid_width, padded_width)

    strip = np.zeros((target_height, padded_width), dtype=np.float32)
    start_y = (target_height - new_h) // 2
    start_x = min(side_pad, max(0, (padded_width - new_w) // 2))
    place_w = min(new_w, padded_width - start_x)
    strip[start_y : start_y + new_h, start_x : start_x + place_w] = resized[:, :place_w]

    valid_steps = max(1, int(math.ceil(valid_width / float(SEQ_CNN_STRIDE))))
    return np.clip(np.round(strip), 0, 255).astype(np.uint8), valid_width, valid_steps, stroke_thickened


def normalize_sequence_strip(
    strip_u8: np.ndarray,
    norm_mean: float = 0.5,
    norm_std: float = 0.5,
) -> torch.Tensor:
    """Convert (48, W) uint8 bright-on-dark strip to normalized float32 tensor (1, 48, W)."""
    if norm_std <= 0.0:
        raise ValueError(f"norm_std must be positive, got {norm_std}.")
    arr = strip_u8.astype(np.float32) / 255.0
    normed = (arr - float(norm_mean)) / float(norm_std)
    return torch.from_numpy(np.ascontiguousarray(normed[None, :, :], dtype=np.float32))


def preprocess_sequence_image(
    source: Any,
    norm_mean: float = 0.5,
    norm_std: float = 0.5,
    filename: str | None = None,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> SequencePreprocessResult:
    """Load, validate, normalize, and format an arbitrary handwritten word/phrase image."""
    active_profile = (
        get_preprocess_profile(profile) if isinstance(profile, str) else profile
    )
    pil_img = load_image(source, filename=filename)
    gray = to_grayscale_uint8(pil_img)
    h, w = gray.shape

    fg_clean, polarity = detect_polarity_and_normalize_bg(gray)
    if active_profile.suppress_edge_lines:
        fg_clean = _suppress_border_rule_lines(fg_clean)
    max_fg = float(fg_clean.max())
    active_pixels = int(np.count_nonzero(fg_clean >= 18.0))
    dynamic_range = float(max_fg - float(np.percentile(fg_clean, 0.5)))

    if max_fg < 18.0 or active_pixels < 6:
        diag = SequencePreprocessDiagnostics(
            original_size=(w, h),
            polarity=polarity,
            bounding_box=None,
            foreground_ratio=0.0,
            component_count=0,
            dynamic_range=dynamic_range,
            stroke_thickened=False,
            is_multiline=False,
            excessive_clutter=False,
            valid_width=0,
            padded_width=SEQ_MIN_WIDTH,
            valid_steps=0,
            grayscale_input=gray,
            binary_mask=np.zeros_like(gray),
            normalized_strip=np.zeros((SEQ_IMAGE_HEIGHT, SEQ_MIN_WIDTH), dtype=np.uint8),
        )
        return SequencePreprocessResult(
            is_valid=True,
            is_blank=True,
            rejection_reason="Blank or empty input image: no detectable handwriting stroke found.",
            normalized_strip=None,
            tensor=None,
            valid_steps=0,
            diagnostics=diag,
        )

    clean_mask, comp_count, bbox, is_multiline, excessive_clutter = _extract_sequence_foreground_mask(
        fg_clean, profile=active_profile
    )
    fg_pixels = int(np.count_nonzero(clean_mask))
    fg_ratio = float(fg_pixels) / float(h * w)

    if bbox is None or fg_pixels < 4:
        diag = SequencePreprocessDiagnostics(
            original_size=(w, h),
            polarity=polarity,
            bounding_box=None,
            foreground_ratio=fg_ratio,
            component_count=comp_count,
            dynamic_range=dynamic_range,
            stroke_thickened=False,
            is_multiline=False,
            excessive_clutter=False,
            valid_width=0,
            padded_width=SEQ_MIN_WIDTH,
            valid_steps=0,
            grayscale_input=gray,
            binary_mask=clean_mask,
            normalized_strip=np.zeros((SEQ_IMAGE_HEIGHT, SEQ_MIN_WIDTH), dtype=np.uint8),
        )
        return SequencePreprocessResult(
            is_valid=True,
            is_blank=True,
            rejection_reason="Blank or near-blank input: insufficient stroke signal after denoising.",
            normalized_strip=None,
            tensor=None,
            valid_steps=0,
            diagnostics=diag,
        )

    strip_u8, valid_width, valid_steps, stroke_thickened = _fit_sequence_strip(
        fg_clean, clean_mask, bbox, profile=active_profile
    )
    tensor = normalize_sequence_strip(strip_u8, norm_mean=norm_mean, norm_std=norm_std)

    diag = SequencePreprocessDiagnostics(
        original_size=(w, h),
        polarity=polarity,
        bounding_box=bbox,
        foreground_ratio=fg_ratio,
        component_count=comp_count,
        dynamic_range=dynamic_range,
        stroke_thickened=stroke_thickened,
        is_multiline=is_multiline,
        excessive_clutter=excessive_clutter,
        valid_width=valid_width,
        padded_width=int(strip_u8.shape[1]),
        valid_steps=valid_steps,
        grayscale_input=gray,
        binary_mask=clean_mask,
        normalized_strip=strip_u8,
    )

    return SequencePreprocessResult(
        is_valid=True,
        is_blank=False,
        rejection_reason=None,
        normalized_strip=strip_u8,
        tensor=tensor,
        valid_steps=valid_steps,
        diagnostics=diag,
    )
