"""Canonical image loading and preprocessing pipeline for AlphaVision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch

from alphavision.config import CANVAS_BOX_SIZE, IMAGE_SIZE
from alphavision.data.transforms import EvalLetterTransform
from alphavision.preprocessing._base import (
    ALLOWED_IMAGE_EXTENSIONS,
    MAX_IMAGE_PIXELS,
    MIN_IMAGE_DIM,
    InvalidImageError,
    decode_data_url_image,
    detect_polarity_and_normalize_bg,
    load_image,
    maybe_thicken_thin_strokes,
    to_grayscale_uint8,
)

CANONICAL_BOX_SIZE: int = CANVAS_BOX_SIZE

__all__ = [
    "ALLOWED_IMAGE_EXTENSIONS",
    "CANONICAL_BOX_SIZE",
    "InvalidImageError",
    "MAX_IMAGE_PIXELS",
    "MIN_IMAGE_DIM",
    "PreprocessDiagnostics",
    "PreprocessResult",
    "decode_data_url_image",
    "load_image",
    "preprocess_image",
]


@dataclass(frozen=True)
class PreprocessDiagnostics:
    """Intermediate artifacts and telemetry from preprocessing an input image."""

    original_size: tuple[int, int]  # (width, height)
    polarity: str  # "dark_on_light" | "light_on_dark"
    bounding_box: tuple[int, int, int, int] | None  # (x0, y0, x1, y1)
    foreground_ratio: float
    component_count: int
    dynamic_range: float
    stroke_thickened: bool
    excessive_clutter: bool
    grayscale_input: np.ndarray  # (H, W) uint8
    binary_mask: np.ndarray  # (H, W) uint8 {0, 255}
    canonical_28x28: np.ndarray  # (28, 28) uint8


@dataclass(frozen=True)
class PreprocessResult:
    """Structured preprocessing result supporting blank/invalid rejection and inference."""

    is_valid: bool
    is_blank: bool
    rejection_reason: str | None
    canonical_image: np.ndarray | None  # (28, 28) uint8 white-on-black
    tensor: torch.Tensor | None  # (1, 28, 28) float32 normalized
    diagnostics: PreprocessDiagnostics | None


def _extract_clean_foreground_mask(
    fg_clean: np.ndarray,
) -> tuple[np.ndarray, int, tuple[int, int, int, int] | None, bool]:
    """Segment foreground strokes via Otsu thresholding and remove tiny speckle noise."""
    h, w = fg_clean.shape
    for_thresh = (
        cv2.GaussianBlur(fg_clean, (3, 3), sigmaX=0.6)
        if min(h, w) >= 64
        else fg_clean
    )
    otsu_thresh, _ = cv2.threshold(
        for_thresh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    effective_thresh = max(float(otsu_thresh), 14.0)
    raw_mask = (fg_clean >= effective_thresh).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_mask, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(fg_clean), 0, None, False

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    min_keep_area = max(2, min(40, int(round(0.008 * max_area))))

    clean_mask = np.zeros_like(fg_clean)
    kept_components = 0
    for comp_idx in range(1, num_labels):
        if int(stats[comp_idx, cv2.CC_STAT_AREA]) >= min_keep_area:
            clean_mask[labels == comp_idx] = 255
            kept_components += 1

    if kept_components == 0:
        return np.zeros_like(fg_clean), 0, None, False

    ys, xs = np.where(clean_mask > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    fg_ratio = float(len(xs)) / float(h * w)
    bbox_w = x1 - x0
    bbox_h = max(1, y1 - y0)
    major_thresh = max(4, int(round(0.15 * max_area)))
    major_components = sum(
        1
        for comp_idx in range(1, num_labels)
        if int(stats[comp_idx, cv2.CC_STAT_AREA]) >= major_thresh
    )
    multi_character = major_components >= 3 and (bbox_w / float(bbox_h)) > 1.85
    excessive_clutter = (kept_components > 45 and fg_ratio > 0.25) or multi_character

    return clean_mask, kept_components, (x0, y0, x1, y1), excessive_clutter


def _fit_and_center_28x28(
    fg_clean: np.ndarray,
    clean_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, bool]:
    """Crop foreground, preserve aspect ratio, thicken ultra-thin strokes, and COM-center into 28x28."""
    x0, y0, x1, y1 = bbox
    crop_fg = fg_clean[y0:y1, x0:x1].astype(np.float32)
    crop_mask = (clean_mask[y0:y1, x0:x1] > 0).astype(np.uint8)

    # Zero residual background outside a 1px halo around the cleaned mask
    halo_mask = cv2.dilate(crop_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    crop_fg = crop_fg * halo_mask.astype(np.float32)

    nonzero = crop_fg[crop_fg > 0]
    if nonzero.size == 0:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8), False

    high_val = max(float(np.percentile(nonzero, 98)), float(nonzero.max()) * 0.85, 1.0)
    crop_fg = np.clip(crop_fg * (255.0 / high_val), 0.0, 255.0)

    crop_h, crop_w = crop_fg.shape
    max_dim = max(crop_h, crop_w)
    scale = float(CANONICAL_BOX_SIZE) / float(max_dim)

    crop_fg, stroke_thickened = maybe_thicken_thin_strokes(crop_fg, crop_mask, scale=scale)
    crop_h, crop_w = crop_fg.shape
    max_dim = max(crop_h, crop_w)
    scale = float(CANONICAL_BOX_SIZE) / float(max_dim)

    new_w = max(1, min(CANONICAL_BOX_SIZE, int(round(crop_w * scale))))
    new_h = max(1, min(CANONICAL_BOX_SIZE, int(round(crop_h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop_fg, (new_w, new_h), interpolation=interp)
    resized = np.clip(resized, 0.0, 255.0)

    if scale > 1.25:
        resized = cv2.GaussianBlur(resized, (3, 3), sigmaX=0.45)

    peak = float(resized.max())
    if peak > 0.0:
        resized = np.clip(resized * (255.0 / peak), 0.0, 255.0)

    # Center initial placement, then refine by center-of-mass toward (13.5, 13.5)
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    start_x = (IMAGE_SIZE - new_w) // 2
    start_y = (IMAGE_SIZE - new_h) // 2
    canvas[start_y : start_y + new_h, start_x : start_x + new_w] = resized

    total_mass = float(canvas.sum())
    if total_mass > 0.0:
        grid_y, grid_x = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
        com_x = float((canvas * grid_x).sum() / total_mass)
        com_y = float((canvas * grid_y).sum() / total_mass)
        shift_x = int(round(13.5 - com_x))
        shift_y = int(round(13.5 - com_y))

        # Clamp shift so active patch remains inside the 28x28 frame
        shift_x = max(-start_x, min(IMAGE_SIZE - (start_x + new_w), shift_x))
        shift_y = max(-start_y, min(IMAGE_SIZE - (start_y + new_h), shift_y))

        if shift_x != 0 or shift_y != 0:
            shifted = np.zeros_like(canvas)
            nx = start_x + shift_x
            ny = start_y + shift_y
            shifted[ny : ny + new_h, nx : nx + new_w] = resized
            canvas = shifted

    return np.clip(np.round(canvas), 0, 255).astype(np.uint8), stroke_thickened


def preprocess_image(
    source: Any,
    norm_mean: float = 0.1722,
    norm_std: float = 0.3309,
    filename: str | None = None,
) -> PreprocessResult:
    """Load, validate, normalize, and convert an input image into a (1, 28, 28) model tensor."""
    pil_img = load_image(source, filename=filename)
    gray = to_grayscale_uint8(pil_img)
    h, w = gray.shape

    fg_clean, polarity = detect_polarity_and_normalize_bg(gray)
    dynamic_range = float(np.percentile(fg_clean, 99.5)) - float(np.percentile(fg_clean, 0.5))
    max_fg = float(fg_clean.max())
    std_fg = float(fg_clean.std())

    if max_fg < 18.0 or dynamic_range < 14.0 or std_fg < 1.5:
        diag = PreprocessDiagnostics(
            original_size=(w, h),
            polarity=polarity,
            bounding_box=None,
            foreground_ratio=0.0,
            component_count=0,
            dynamic_range=dynamic_range,
            stroke_thickened=False,
            excessive_clutter=False,
            grayscale_input=gray,
            binary_mask=np.zeros_like(gray),
            canonical_28x28=np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8),
        )
        return PreprocessResult(
            is_valid=True,
            is_blank=True,
            rejection_reason="Blank or empty input image: no detectable handwriting stroke found.",
            canonical_image=None,
            tensor=None,
            diagnostics=diag,
        )

    clean_mask, comp_count, bbox, excessive_clutter = _extract_clean_foreground_mask(fg_clean)
    fg_pixels = int(np.count_nonzero(clean_mask))
    fg_ratio = float(fg_pixels) / float(h * w)

    if bbox is None or fg_pixels < 4:
        diag = PreprocessDiagnostics(
            original_size=(w, h),
            polarity=polarity,
            bounding_box=None,
            foreground_ratio=fg_ratio,
            component_count=comp_count,
            dynamic_range=dynamic_range,
            stroke_thickened=False,
            excessive_clutter=False,
            grayscale_input=gray,
            binary_mask=clean_mask,
            canonical_28x28=np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8),
        )
        return PreprocessResult(
            is_valid=True,
            is_blank=True,
            rejection_reason="Blank or near-blank input: insufficient stroke signal after denoising.",
            canonical_image=None,
            tensor=None,
            diagnostics=diag,
        )

    canonical_28x28, stroke_thickened = _fit_and_center_28x28(fg_clean, clean_mask, bbox)
    transform = EvalLetterTransform(norm_mean=norm_mean, norm_std=norm_std)
    tensor = transform(canonical_28x28)

    diag = PreprocessDiagnostics(
        original_size=(w, h),
        polarity=polarity,
        bounding_box=bbox,
        foreground_ratio=fg_ratio,
        component_count=comp_count,
        dynamic_range=dynamic_range,
        stroke_thickened=stroke_thickened,
        excessive_clutter=excessive_clutter,
        grayscale_input=gray,
        binary_mask=clean_mask,
        canonical_28x28=canonical_28x28,
    )

    return PreprocessResult(
        is_valid=True,
        is_blank=False,
        rejection_reason=None,
        canonical_image=canonical_28x28,
        tensor=tensor,
        diagnostics=diag,
    )
