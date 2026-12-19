"""Grayscale-preserving, polygon-aware preprocessing pipeline for AlphaVision 2.2."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

from alphavision.preprocessing._base import (
    InvalidImageError,
    decode_data_url_image,
    load_image,
    maybe_thicken_thin_strokes,
    to_grayscale_uint8,
)
from alphavision.v22_config import (
    V22_CNN_STRIDE,
    V22_IMAGE_HEIGHT,
    V22_INNER_HEIGHT,
    V22_MAX_WIDTH,
    V22_MIN_WIDTH,
)

V22_HORIZONTAL_EXPANSION: float = 1.18


@dataclass(frozen=True)
class PreprocessedV22Strip:
    """Result of preprocessing a handwritten word, phrase, or line image for v2.2."""

    tensor_chw: np.ndarray | None
    valid_width: int
    is_blank: bool
    blank_reason: str | None
    polarity: str
    aspect_ratio: float
    estimated_stroke_radius: float
    deskew_angle_deg: float
    foreground_density: float
    content_bbox: tuple[int, int, int, int] | None
    clipped_to_max_width: bool = False


def load_grayscale_preserving_alpha(
    source: Any,
    filename: str | None = None,
) -> np.ndarray:
    """Load an image/canvas array to uint8 grayscale, compositing RGBA alpha on white."""
    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise InvalidImageError("Expected finite, non-empty image array.")
        if arr.dtype != np.uint8:
            scale = 255.0 if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0 else 1.0
            arr = np.clip(arr.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)
        if arr.ndim == 2:
            return np.ascontiguousarray(arr)
        if arr.ndim == 3 and arr.shape[2] == 1:
            return np.ascontiguousarray(arr[:, :, 0])
        if arr.ndim == 3 and arr.shape[2] == 3:
            return cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2GRAY)
        if arr.ndim == 3 and arr.shape[2] == 4:
            rgb = arr[:, :, :3].astype(np.float32)
            alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
            composited = rgb * alpha + 255.0 * (1.0 - alpha)
            return cv2.cvtColor(np.clip(composited, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        raise InvalidImageError(f"Unsupported array image shape {arr.shape}.")

    if isinstance(source, str) and source.strip().startswith("data:image/"):
        img = ImageOps.exif_transpose(decode_data_url_image(source))
        if img.mode == "RGBA":
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img).convert("RGB")
        return to_grayscale_uint8(img)

    img = load_image(source, filename=filename)
    # load_image validates extensions/headers cleanly, while re-checking raw EXIF tags avoids stale rotation
    if isinstance(source, (str, Path)):
        with Image.open(source) as raw_img:
            img = ImageOps.exif_transpose(raw_img).copy()
    elif isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as raw_img:
            img = ImageOps.exif_transpose(raw_img).copy()
    else:
        img = ImageOps.exif_transpose(img)

    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    elif img.mode == "LA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
    return to_grayscale_uint8(img)


def _estimate_smooth_background(gray: np.ndarray) -> np.ndarray:
    """Estimate slowly varying local background luminance via morphological closing."""
    h, w = gray.shape[:2]
    max_side = max(h, w)
    scale = min(1.0, 280.0 / float(max(max_side, 1)))
    if scale < 1.0:
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = gray
        sh, sw = h, w

    k_size = max(9, int(round(min(sh, sw) * 0.25)) | 1)
    k_size = min(k_size, 31)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    blur_k = max(5, (k_size // 2) | 1)
    smooth = cv2.GaussianBlur(closed, (blur_k, blur_k), 0)
    if smooth.shape[:2] != (h, w):
        return cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
    return smooth


def normalize_illumination_and_polarity(gray: np.ndarray) -> tuple[np.ndarray, str]:
    """Detect light-on-dark vs dark-on-light polarity and flatten uneven illumination.

    Returns (ink_intensity_0_1, polarity) where 0.0 represents clean background paper and
    1.0 represents solid handwriting ink while preserving soft grayscale anti-aliasing.
    """
    if gray.ndim != 2 or gray.size == 0:
        raise InvalidImageError("Expected non-empty 2D grayscale image.")

    h, w = gray.shape
    global_median = float(np.median(gray))
    strong_dev_count = int((np.abs(gray.astype(np.float32) - global_median) >= 16.0).sum())
    rim_y = max(1, h // 10)
    rim_x = max(1, w // 10)
    rim_pixels = np.concatenate(
        [
            gray[:rim_y, :].ravel(),
            gray[-rim_y:, :].ravel(),
            gray[:, :rim_x].ravel(),
            gray[:, -rim_x:].ravel(),
        ]
    )
    rim_median = float(np.median(rim_pixels))

    # Measure local stroke excursions relative to smooth paper background so shadowed dark-on-light paper
    # is never confused with chalk/white-on-dark boards.
    scale_p = min(1.0, 200.0 / float(max(h, w, 1)))
    if scale_p < 1.0:
        small_g = cv2.resize(gray, (max(12, int(round(w * scale_p))), max(12, int(round(h * scale_p)))), interpolation=cv2.INTER_AREA)
    else:
        small_g = gray
    k_med = max(7, int(round(min(small_g.shape) * 0.22)) | 1)
    k_med = min(k_med, 25)
    local_bg_small = cv2.medianBlur(small_g, k_med)
    local_bg = cv2.resize(local_bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    gray_f32 = gray.astype(np.float32)
    dark_exc = np.clip(local_bg - gray_f32, 0.0, 255.0)
    light_exc = np.clip(gray_f32 - local_bg, 0.0, 255.0)
    dark_score = float(np.percentile(dark_exc, 99.0))
    light_score = float(np.percentile(light_exc, 99.0))

    is_light_on_dark = (light_score > dark_score * 1.25 + 8.0) and (rim_median < 140.0)
    polarity = "light_on_dark" if is_light_on_dark else "dark_on_light"
    canonical = (255 - gray) if is_light_on_dark else gray

    if strong_dev_count < 8:
        return np.zeros((h, w), dtype=np.float32), polarity

    bg_field = _estimate_smooth_background(canonical).astype(np.float32)
    flat_gain = np.where(bg_field > 18.0, 255.0 / np.maximum(bg_field, 18.0), 1.0)
    flat_gain = np.clip(flat_gain, 0.85, 3.2)
    flattened = np.clip(canonical.astype(np.float32) * flat_gain, 0.0, 255.0)

    # Measure background noise via upper-half brightness dispersion
    paper_ref = float(np.percentile(flattened, 94.0))
    paper_mask = flattened >= np.percentile(flattened, 75.0)
    bg_samples = flattened[paper_mask]
    bg_med = float(np.median(bg_samples)) if bg_samples.size > 0 else paper_ref
    mad = float(np.median(np.abs(bg_samples - bg_med))) * 1.4826 if bg_samples.size > 0 else 0.0

    raw_ink = np.clip(paper_ref - flattened, 0.0, 255.0)
    noise_floor = max(8.0, min(26.0, 2.2 * mad + 4.5))
    effective_ink = np.clip(raw_ink - noise_floor, 0.0, 255.0)

    # Robust contrast scaling preserving faint ballpoint ink without blowing up smooth grain
    pos_ink = effective_ink[effective_ink > 0.0]
    if pos_ink.size < 4:
        return np.zeros((h, w), dtype=np.float32), polarity

    ink_peak = float(np.percentile(pos_ink, 98.5))
    scale_denom = max(24.0, ink_peak)
    norm_ink = np.clip(effective_ink / scale_denom, 0.0, 1.0).astype(np.float32)
    return norm_ink, polarity


def _suppress_border_rules(fg_soft: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Suppress image-spanning border frames or ruled paper lines without removing short hyphens."""
    h, w = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    ws = stats[1:, cv2.CC_STAT_WIDTH]
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    cand_indices = np.nonzero((ws >= int(0.82 * w)) | (hs >= int(0.84 * h)))[0] + 1
    if cand_indices.size == 0:
        return mask

    cleaned = mask.copy()
    for lbl in cand_indices:
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        touches_v_edge = y <= 1 or (y + bh) >= (h - 1)
        touches_h_edge = x <= 1 or (x + bw) >= (w - 1)
        sub_lbl = labels[y : y + bh, x : x + bw]
        sub_clean = cleaned[y : y + bh, x : x + bw]
        if bw >= int(0.84 * w) and bh <= max(3, int(0.06 * h)) and touches_v_edge:
            sub_clean[sub_lbl == lbl] = 0
        elif bh >= int(0.84 * h) and bw <= max(3, int(0.06 * w)) and touches_h_edge:
            sub_clean[sub_lbl == lbl] = 0
        elif bw >= int(0.82 * w) and bh <= 3 and (bw / max(bh, 1)) >= 28.0:
            sub_fg = fg_soft[y : y + bh, x : x + bw]
            mean_val = float(sub_fg[sub_lbl == lbl].mean()) if area > 0 else 0.0
            if mean_val < 0.75:
                sub_clean[sub_lbl == lbl] = 0
    return cleaned


def extract_foreground_mask_v22(fg_soft: np.ndarray) -> np.ndarray:
    """Build a stroke- and punctuation-preserving foreground mask using hysteresis."""
    if fg_soft.size == 0 or float(fg_soft.max()) <= 0.0:
        return np.zeros_like(fg_soft, dtype=np.uint8)

    u8 = np.clip(fg_soft * 255.0, 0, 255).astype(np.uint8)
    pos = u8[u8 > 8]
    if pos.size < 4:
        return np.zeros_like(u8)

    otsu_t, _ = cv2.threshold(pos, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high_t = max(0.24, min(0.55, float(otsu_t) / 255.0 * 0.85))
    low_t = max(0.08, high_t * 0.36)

    strong = (fg_soft >= high_t).astype(np.uint8)
    weak = (fg_soft >= low_t).astype(np.uint8)

    # Connect weak stroke continuations (e.g. faint t crossbars / r shoulders) near strong ink
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bridge = strong.copy()
    for _ in range(2):
        bridge = np.maximum(strong, cv2.dilate(bridge, k3) & weak)

    # Explicitly retain high-confidence compact punctuation/dots (e.g. .,;:'"!?)
    punct = (fg_soft >= max(0.20, high_t * 0.82)).astype(np.uint8)
    combined = np.maximum(bridge, punct)

    # Vectorized speckle removal preserving area >= 3 or bright 2px punctuation cores
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(combined)
    keep_lut = np.zeros(num_labels, dtype=np.uint8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep_lut[1:] = (areas[1:] >= 3).astype(np.uint8)
    two_px_labels = np.nonzero(areas[1:] == 2)[0] + 1
    if two_px_labels.size > 0:
        bright_counts = np.bincount(labels[fg_soft >= 0.35].ravel(), minlength=num_labels)
        keep_lut[two_px_labels] = (bright_counts[two_px_labels] > 0).astype(np.uint8)
    keep_lut[0] = 0
    filtered = keep_lut[labels]

    return _suppress_border_rules(fg_soft, filtered)


def _order_polygon_tl_tr_br_bl(points: np.ndarray) -> np.ndarray:
    """Order 4 vertices as [top-left, top-right, bottom-right, bottom-left] without rotating tall glyphs."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cyc = pts[np.argsort(angles)]  # Cyclic perimeter order around quad

    # Identify the two roughly horizontal perimeter edges (|dx| >= 0.75 * |dy|, i.e. tilt <= ~53 deg)
    # This cleanly follows slanted handwriting lines while never rotating tall narrow glyphs ('i', 'I', 'l').
    edges: list[tuple[np.ndarray, np.ndarray]] = [(cyc[i], cyc[(i + 1) % 4]) for i in range(4)]
    horiz_edges = [e for e in edges if abs(float(e[1][0] - e[0][0])) >= 0.75 * abs(float(e[1][1] - e[0][1]))]

    if len(horiz_edges) >= 2:
        # Opposite horizontal-ish edges give top edge and bottom edge
        top_edge = min(horiz_edges, key=lambda e: 0.5 * (float(e[0][1]) + float(e[1][1])))
        tl, tr = (top_edge[0], top_edge[1]) if top_edge[0][0] <= top_edge[1][0] else (top_edge[1], top_edge[0])
        rem_idx = [i for i in range(4) if not (np.allclose(cyc[i], tl) and cyc[i] is tl) and not (np.allclose(cyc[i], tr) and cyc[i] is tr)]
        # Match by index strictly in case duplicate coords ever arise
        used = set()
        for i in range(4):
            if np.array_equal(cyc[i], tl) and len(used) == 0:
                used.add(i)
        for i in range(4):
            if i not in used and np.array_equal(cyc[i], tr):
                used.add(i)
                break
        rem = [cyc[i] for i in range(4) if i not in used]
        if len(rem) == 2:
            bl, br = (rem[0], rem[1]) if rem[0][0] <= rem[1][0] else (rem[1], rem[0])
            return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)

    # Standard fallback for degenerate polygons: top 2 by y sorted by x, bottom 2 by y sorted by x
    by_y = np.argsort(pts[:, 1])
    top2 = pts[by_y[:2]]
    bot2 = pts[by_y[2:]]
    tl, tr = (top2[0], top2[1]) if top2[0][0] <= top2[1][0] else (top2[1], top2[0])
    bl, br = (bot2[0], bot2[1]) if bot2[0][0] <= bot2[1][0] else (bot2[1], bot2[0])
    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)


def warp_polygon_crop(
    image: Image.Image | np.ndarray,
    polygon: Sequence[Sequence[float]],
    pad_ratio: float = 0.08,
) -> np.ndarray:
    """Rectify a 4-point slanted word or line polygon into an upright grayscale uint8 crop."""
    gray = load_grayscale_preserving_alpha(image)
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise InvalidImageError(f"Expected 4-point polygon, got shape {pts.shape}.")

    ordered = _order_polygon_tl_tr_br_bl(pts)
    tl, tr, br, bl = ordered

    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))

    rect_w = max(8.0, w_top, w_bot)
    rect_h = max(8.0, h_left, h_right)
    pad = max(2.0, min(14.0, rect_h * pad_ratio))

    # Expand source polygon outward slightly along its local frame so ascenders/descenders are not clipped
    u_vec = ((tr - tl) / max(w_top, 1e-3) + (br - bl) / max(w_bot, 1e-3)) * 0.5
    v_vec = ((bl - tl) / max(h_left, 1e-3) + (br - tr) / max(h_right, 1e-3)) * 0.5
    src = np.stack(
        [
            tl - pad * u_vec - pad * v_vec,
            tr + pad * u_vec - pad * v_vec,
            br + pad * u_vec + pad * v_vec,
            bl - pad * u_vec + pad * v_vec,
        ],
        axis=0,
    ).astype(np.float32)

    # Slice tight ROI from full page before warpPerspective for major CPU speedup on multi-MP pages
    h_img, w_img = gray.shape[:2]
    rx0 = max(0, int(np.floor(src[:, 0].min())) - 4)
    ry0 = max(0, int(np.floor(src[:, 1].min())) - 4)
    rx1 = min(w_img, int(np.ceil(src[:, 0].max())) + 4)
    ry1 = min(h_img, int(np.ceil(src[:, 1].max())) + 4)
    if rx1 > rx0 and ry1 > ry0:
        roi = gray[ry0:ry1, rx0:rx1]
        src_local = src - np.array([[float(rx0), float(ry0)]], dtype=np.float32)
    else:
        roi = gray
        src_local = src

    out_w = max(12, int(round(rect_w + 2.0 * pad)))
    out_h = max(12, int(round(rect_h + 2.0 * pad)))
    dst = np.array(
        [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_local, dst)
    return cv2.warpPerspective(
        roi,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def estimate_and_deskew_baseline(
    fg_soft: np.ndarray,
    fg_mask: np.ndarray,
    max_abs_angle_deg: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Correct tilted handwritten baselines while leaving single narrow glyphs unrotated."""
    ys, xs = np.nonzero(fg_mask)
    if xs.size < 60:
        return fg_soft, fg_mask, 0.0

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    if bw < max(36, int(2.2 * bh)):
        return fg_soft, fg_mask, 0.0

    # Sample column-wise foreground vertical centroids across horizontal slices
    num_slices = min(24, max(8, bw // 12))
    edges = np.linspace(x0, x1 + 1, num_slices + 1, dtype=np.int32)
    slice_pts: list[tuple[float, float]] = []
    for i in range(num_slices):
        sx0, sx1 = int(edges[i]), int(edges[i + 1])
        sub_y, sub_x = np.nonzero(fg_mask[:, sx0:sx1])
        if sub_y.size >= 4:
            slice_pts.append((float((sx0 + sx1 - 1) * 0.5), float(np.median(sub_y))))

    if len(slice_pts) < 5:
        return fg_soft, fg_mask, 0.0

    pts_arr = np.asarray(slice_pts, dtype=np.float32).reshape(-1, 1, 2)
    vx, vy, _, _ = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01)
    angle_deg = float(np.degrees(np.arctan2(float(vy[0]), float(vx[0]))))
    if abs(angle_deg) < 2.2 or abs(angle_deg) > max_abs_angle_deg:
        return fg_soft, fg_mask, 0.0

    h, w = fg_soft.shape
    cx, cy = w * 0.5, h * 0.5
    rot_m = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(rot_m[0, 0])
    sin_a = abs(rot_m[0, 1])
    new_w = int(np.ceil(h * sin_a + w * cos_a))
    new_h = int(np.ceil(h * cos_a + w * sin_a))
    rot_m[0, 2] += new_w * 0.5 - cx
    rot_m[1, 2] += new_h * 0.5 - cy

    rotated_soft = cv2.warpAffine(
        fg_soft, rot_m, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    rotated_mask = cv2.warpAffine(
        fg_mask, rot_m, (new_w, new_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return np.clip(rotated_soft, 0.0, 1.0).astype(np.float32), rotated_mask, angle_deg


def _estimate_stroke_radius(fg_mask: np.ndarray) -> float:
    if int(fg_mask.sum()) == 0:
        return 0.0
    dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 3)
    fg_vals = dist[fg_mask > 0]
    if fg_vals.size == 0:
        return 0.0
    return float(np.percentile(fg_vals, 70.0))


def normalize_v22_strip(
    fg_soft: np.ndarray,
    fg_mask: np.ndarray,
    *,
    horizontal_expansion: float = V22_HORIZONTAL_EXPANSION,
    target_height: int = V22_IMAGE_HEIGHT,
    inner_height: int = V22_INNER_HEIGHT,
    min_width: int = V22_MIN_WIDTH,
    max_width: int = V22_MAX_WIDTH,
    stride: int = V22_CNN_STRIDE,
    deskew_angle_deg: float = 0.0,
    polarity: str = "dark_on_light",
    apply_deskew: bool = True,
) -> PreprocessedV22Strip:
    """Crop, deskew, protect thin hairlines, and fit into H=64, W in [64, 1280] grayscale float tensor."""
    if apply_deskew:
        fg_soft, fg_mask, detected_angle = estimate_and_deskew_baseline(fg_soft, fg_mask)
        deskew_angle_deg = deskew_angle_deg + detected_angle

    ys, xs = np.nonzero(fg_mask)
    if xs.size < 4 or float(fg_soft[fg_mask > 0].max()) < 0.14:
        return PreprocessedV22Strip(
            tensor_chw=None,
            valid_width=0,
            is_blank=True,
            blank_reason="Input contains no clear handwritten strokes.",
            polarity=polarity,
            aspect_ratio=0.0,
            estimated_stroke_radius=0.0,
            deskew_angle_deg=deskew_angle_deg,
            foreground_density=0.0,
            content_bbox=None,
        )

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    content_w = x1 - x0 + 1
    content_h = y1 - y0 + 1
    stroke_radius = _estimate_stroke_radius(fg_mask[y0 : y1 + 1, x0 : x1 + 1])

    pad_y = max(3, int(round(0.08 * content_h)))
    pad_x = max(4, int(round(0.10 * content_h)))
    cy0 = max(0, y0 - pad_y)
    cy1 = min(fg_soft.shape[0], y1 + 1 + pad_y)
    cx0 = max(0, x0 - pad_x)
    cx1 = min(fg_soft.shape[1], x1 + 1 + pad_x)

    crop_soft = fg_soft[cy0:cy1, cx0:cx1]
    crop_mask = fg_mask[cy0:cy1, cx0:cx1]
    ch, cw = crop_soft.shape

    fg_density = float(crop_mask.sum()) / float(max(ch * cw, 1))
    if cw < 3 or ch < 3 or fg_density < 0.002:
        return PreprocessedV22Strip(
            tensor_chw=None,
            valid_width=0,
            is_blank=True,
            blank_reason="Input lacks sufficient stroke structure after cleanup.",
            polarity=polarity,
            aspect_ratio=float(cw) / float(max(ch, 1)),
            estimated_stroke_radius=stroke_radius,
            deskew_angle_deg=deskew_angle_deg,
            foreground_density=fg_density,
            content_bbox=(x0, y0, content_w, content_h),
        )

    base_scale = float(inner_height) / float(max(ch, 1))
    scaled_w_raw = float(cw) * base_scale * float(horizontal_expansion)

    clipped_to_max = False
    max_content_w = max_width - 12
    if scaled_w_raw > float(max_content_w):
        clipped_to_max = True
        target_w = max_content_w
        fit_scale = float(max_content_w) / float(max(cw, 1))
        target_h = max(36, min(inner_height, int(round(ch * fit_scale * 1.15))))
    else:
        target_w = max(8, int(round(scaled_w_raw)))
        target_h = inner_height

    # Protect thin strokes / faint t crossbars when resizing downward
    scale_eff = float(target_h) / float(max(ch, 1))
    protected_soft, _ = maybe_thicken_thin_strokes(
        crop_soft.astype(np.float32),
        (crop_mask > 0).astype(np.uint8),
        scale=scale_eff,
        target_stroke_radius=1.40,
        max_dilation_frac=0.055,
        max_trigger_scale=0.80,
        boost_localized_hairlines=True,
    )
    interp = cv2.INTER_AREA if scale_eff < 1.0 and (float(target_w) / float(max(cw, 1))) < 1.0 else cv2.INTER_CUBIC
    resized_f32 = np.clip(
        cv2.resize(protected_soft.astype(np.float32), (target_w, target_h), interpolation=interp),
        0.0,
        1.0,
    ).astype(np.float32)

    # Center vertically inside H=64; left margin 6px, right-pad to stride-aligned width in [64, 1280]
    left_margin = min(6, max(2, (max_width - target_w) // 2))
    content_right = left_margin + target_w
    padded_w = max(min_width, content_right + 6)
    padded_w = ((padded_w + stride - 1) // stride) * stride
    padded_w = min(max_width, padded_w)
    if target_w + 2 * left_margin <= padded_w and content_w < 3 * content_h:
        # Center short single characters / short words horizontally for crisp symmetry
        x_off = (padded_w - target_w) // 2
    else:
        x_off = min(left_margin, max(0, padded_w - target_w))

    y_off = max(0, (target_height - target_h) // 2)
    canvas = np.zeros((target_height, padded_w), dtype=np.float32)
    copy_w = min(target_w, padded_w - x_off)
    copy_h = min(target_h, target_height - y_off)
    canvas[y_off : y_off + copy_h, x_off : x_off + copy_w] = resized_f32[:copy_h, :copy_w]

    valid_width = int(min(padded_w, ((x_off + copy_w + 6 + stride - 1) // stride) * stride))
    return PreprocessedV22Strip(
        tensor_chw=canvas[None, :, :],
        valid_width=valid_width,
        is_blank=False,
        blank_reason=None,
        polarity=polarity,
        aspect_ratio=float(content_w) / float(max(content_h, 1)),
        estimated_stroke_radius=stroke_radius,
        deskew_angle_deg=deskew_angle_deg,
        foreground_density=fg_density,
        content_bbox=(x0, y0, content_w, content_h),
        clipped_to_max_width=clipped_to_max,
    )


def preprocess_v22_image(
    source: Any,
    *,
    filename: str | None = None,
    polygon: Sequence[Sequence[float]] | None = None,
    horizontal_expansion: float = V22_HORIZONTAL_EXPANSION,
    apply_deskew: bool = True,
) -> PreprocessedV22Strip:
    """Full AlphaVision 2.2 grayscale-preserving preprocessing from image/canvas/polygon."""
    if polygon is not None:
        gray = warp_polygon_crop(load_grayscale_preserving_alpha(source, filename=filename), polygon)
    else:
        gray = load_grayscale_preserving_alpha(source, filename=filename)

    fg_soft, polarity = normalize_illumination_and_polarity(gray)
    if float(fg_soft.max()) <= 0.0:
        return PreprocessedV22Strip(
            tensor_chw=None,
            valid_width=0,
            is_blank=True,
            blank_reason="Input image has uniform brightness with no handwritten strokes.",
            polarity=polarity,
            aspect_ratio=0.0,
            estimated_stroke_radius=0.0,
            deskew_angle_deg=0.0,
            foreground_density=0.0,
            content_bbox=None,
        )

    fg_mask = extract_foreground_mask_v22(fg_soft)
    return normalize_v22_strip(
        fg_soft,
        fg_mask,
        horizontal_expansion=horizontal_expansion,
        apply_deskew=apply_deskew,
        polarity=polarity,
    )
