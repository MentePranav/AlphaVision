"""Hierarchical page-to-line segmentation for multi-line natural handwriting (AlphaVision 2.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from alphavision.preprocessing.v22 import (
    PreprocessedV22Strip,
    extract_foreground_mask_v22,
    load_grayscale_preserving_alpha,
    normalize_illumination_and_polarity,
    normalize_v22_strip,
)


@dataclass(frozen=True)
class SegmentedLineRegion:
    """Single detected text line region extracted from a multi-line or single-line page."""

    line_index: int
    bbox_xywh: tuple[int, int, int, int]
    reading_order_band: int
    preprocessed: PreprocessedV22Strip


@dataclass(frozen=True)
class PageSegmentationResult:
    """Result of hierarchical page-to-line segmentation."""

    lines: tuple[SegmentedLineRegion, ...]
    image_size_wh: tuple[int, int]
    polarity: str
    is_blank: bool
    blank_reason: str | None
    runtime_ms: float


def _suppress_dark_margins_and_frames(
    gray: np.ndarray,
    fg_soft: np.ndarray,
    fg_mask: np.ndarray,
    polarity: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Strip dark outer desk/scanner borders and solid page-edge frames before page segmentation."""
    h, w = fg_mask.shape
    if min(h, w) < 120 or int(fg_mask.sum()) < 24:
        return fg_soft, fg_mask

    clean_soft = fg_soft.copy()
    clean_mask = fg_mask.copy()

    # 1. Strip outer non-paper dark surfaces (e.g., desk edges or dark margins around light paper)
    # Only applied on dark_on_light pages where a central bright paper sheet clearly exists.
    if polarity == "dark_on_light":
        ch0, ch1 = h // 6, (5 * h) // 6
        cw0, cw1 = w // 6, (5 * w) // 6
        center_patch = gray[ch0:ch1, cw0:cw1]
        if center_patch.size > 0:
            paper_center = float(np.percentile(center_patch, 80.0))
            rim_h = max(4, h // 14)
            rim_w = max(4, w // 14)
            rim_vals = np.concatenate(
                [
                    gray[:rim_h, :].ravel(),
                    gray[-rim_h:, :].ravel(),
                    gray[:, :rim_w].ravel(),
                    gray[:, -rim_w:].ravel(),
                ]
            )
            rim_med = float(np.median(rim_vals))
            if paper_center >= 145.0 and rim_med < paper_center * 0.68:
                scale = min(1.0, 320.0 / float(max(h, w)))
                sw = max(24, int(round(w * scale)))
                sh = max(24, int(round(h * scale)))
                small_g = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
                k_loc = max(11, int(round(min(sw, sh) * 0.08)) | 1)
                local_peak_small = cv2.dilate(small_g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_loc, k_loc)))
                local_peak = cv2.resize(local_peak_small, (w, h), interpolation=cv2.INTER_LINEAR)
                # Real dark ink sits adjacent to light paper; dark desk surfaces stay dark locally too.
                off_paper = local_peak < (paper_center * 0.68)
                clean_mask[off_paper] = 0
                clean_soft[off_paper] = 0.0

    # 2. Strip edge-hugging vertical spine/margin slabs or rectangular inner page frames
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
    if num_labels > 1:
        for lbl in range(1, num_labels):
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            touches_x_edge = (bx <= 3) or (bx + bw >= w - 3)
            touches_y_edge = (by <= 3) or (by + bh >= h - 3)
            bbox_area = max(bw * bh, 1)
            fill_density = float(area) / float(bbox_area)

            # Tall solid border/margin slab along left or right page edge
            is_vert_slab = touches_x_edge and bh >= int(0.38 * h) and bw <= int(0.24 * w) and fill_density >= 0.36
            # Small edge-clipped binding/cutout fragment (spirals or adjacent cut page text hugging x<=1 or x+bw>=w-1)
            is_edge_clip = touches_x_edge and min(h, w) >= 600 and bw <= int(0.055 * w) and bh <= int(0.18 * h) and (
                bx <= 1 or bx + bw >= w - 1
            )
            # Wide solid dark bar along top or bottom page edge
            is_horiz_slab = touches_y_edge and bw >= int(0.38 * w) and bh <= int(0.22 * h) and fill_density >= 0.36
            # Closed hollow rectangular frame enclosing most of the page
            is_box_frame = False
            if bw >= int(0.68 * w) and bh >= int(0.68 * h) and fill_density <= 0.22:
                comp = labels[by : by + bh, bx : bx + bw] == lbl
                top_cov = float(comp[: min(8, bh), :].any(axis=0).mean())
                bot_cov = float(comp[max(0, bh - 8) :, :].any(axis=0).mean())
                left_cov = float(comp[:, : min(8, bw)].any(axis=1).mean())
                right_cov = float(comp[:, max(0, bw - 8) :].any(axis=1).mean())
                if (top_cov >= 0.72 and bot_cov >= 0.72 and left_cov >= 0.72) or (
                    left_cov >= 0.72 and right_cov >= 0.72 and (top_cov >= 0.72 or bot_cov >= 0.72)
                ):
                    is_box_frame = True

            if is_vert_slab or is_edge_clip or is_horiz_slab or is_box_frame:
                sub_lbl = labels[by : by + bh, bx : bx + bw]
                clean_mask[by : by + bh, bx : bx + bw][sub_lbl == lbl] = 0
                clean_soft[by : by + bh, bx : bx + bw][sub_lbl == lbl] = 0.0

    if int(clean_mask.sum()) < 8:
        return fg_soft, fg_mask
    return clean_soft, clean_mask


def _suppress_ruled_lines_for_layout(fg_soft: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Produce a layout-only binary mask stripping horizontal/dotted/vertical rules for page segmentation."""
    h, w = fg_mask.shape
    layout_mask = fg_mask.copy()

    # 1. Strip solid horizontal ruled lines (3px vertical tolerance handles 1-2 deg paper tilt)
    rule_w = max(48, int(round(w * 0.16)))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (rule_w, 3))
    long_rules = cv2.morphologyEx(layout_mask, cv2.MORPH_OPEN, horiz_kernel)
    if int(long_rules.sum()) > 0:
        vert_probe = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))
        without_rules = np.where(long_rules > 0, 0, layout_mask).astype(np.uint8)
        stroke_neighbors = cv2.dilate(without_rules, vert_probe)
        gx = np.abs(cv2.Sobel(fg_soft, cv2.CV_32F, 1, 0, ksize=3))
        # Strip only thin horizontal rule strokes (preserve thick bold calligraphic letters)
        row_rule = cv2.morphologyEx(layout_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (rule_w, 1)))
        keep_from_ink = (stroke_neighbors > 0) | (gx > 0.28)
        strip_mask = ((long_rules > 0) | (row_rule > 0)) & (~keep_from_ink)
        candidate = np.where((layout_mask > 0) & (~strip_mask), 1, 0).astype(np.uint8)
        if int(candidate.sum()) >= max(12, int(0.10 * int(layout_mask.sum()))):
            layout_mask = candidate

    # 2. Strip dotted/dashed horizontal notebook lines (isolated tiny dots aligned along curved/tilted tracks)
    if w >= 220 and h >= 180:
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(layout_mask, connectivity=8)
        if n_cc > 1:
            tiny_dots = np.zeros_like(layout_mask)
            for lbl in range(1, n_cc):
                bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
                area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
                if bh <= 6 and bw <= 12 and area <= 42:
                    x, y = int(cc_stats[lbl, cv2.CC_STAT_LEFT]), int(cc_stats[lbl, cv2.CC_STAT_TOP])
                    tiny_dots[y : y + bh, x : x + bw][cc_lbl[y : y + bh, x : x + bw] == lbl] = 1
            if int(tiny_dots.sum()) >= 16:
                dot_bridge = cv2.morphologyEx(
                    tiny_dots,
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (max(14, int(round(w * 0.016))), 3)),
                )
                dot_tracks = cv2.morphologyEx(
                    dot_bridge,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (max(56, int(round(w * 0.14))), 3)),
                )
                if int(dot_tracks.sum()) > 0:
                    non_dot = np.where(tiny_dots > 0, 0, layout_mask).astype(np.uint8)
                    keep_vert = cv2.dilate(non_dot, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
                    remove_dots = (dot_tracks > 0) & (tiny_dots > 0) & (keep_vert == 0)
                    cand_dot = np.where(remove_dots, 0, layout_mask).astype(np.uint8)
                    if int(cand_dot.sum()) >= max(12, int(0.15 * int(layout_mask.sum()))):
                        layout_mask = cand_dot

    # 3. Strip long thin vertical margin rules / box borders (only on multi-line height pages)
    if h >= 220 and w >= 120:
        v_rule_h = max(72, int(round(h * 0.24)))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_rule_h))
        long_v_rules = cv2.morphologyEx(layout_mask, cv2.MORPH_OPEN, vert_kernel)
        if int(long_v_rules.sum()) > 0:
            horiz_probe = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
            without_v = np.where(long_v_rules > 0, 0, layout_mask).astype(np.uint8)
            horiz_neighbors = cv2.dilate(without_v, horiz_probe)
            gy = np.abs(cv2.Sobel(fg_soft, cv2.CV_32F, 0, 1, ksize=3))
            keep_from_v_ink = (horiz_neighbors > 0) | (gy > 0.28)
            cand_v = np.where((layout_mask > 0) & (~((long_v_rules > 0) & (~keep_from_v_ink))), 1, 0).astype(
                np.uint8
            )
            if int(cand_v.sum()) >= max(12, int(0.15 * int(layout_mask.sum()))):
                layout_mask = cand_v

    return layout_mask


def _estimate_typical_char_height(layout_mask: np.ndarray) -> float:
    """Estimate typical character/line height from connected components on layout_mask."""
    sh, sw = layout_mask.shape
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(layout_mask, connectivity=8)
    min_h_substantial = max(11, int(round(sh * 0.011))) if max(sh, sw) >= 600 else 7
    min_area_substantial = max(20, int(round(sh * 0.022))) if max(sh, sw) >= 600 else 10
    heights: list[int] = []
    for lbl in range(1, num_labels):
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        # Exclude tiny residual dots/rules and oversized multi-line merged blobs when glyph CCs exist
        if area >= min_area_substantial and min_h_substantial <= bh <= max(18, int(sh * 0.32)) and bw <= max(24, int(sw * 0.65)):
            heights.append(bh)
    if len(heights) < 5:
        for lbl in range(1, num_labels):
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= 8 and 6 <= bh <= max(18, sh // 2) and bw <= max(24, int(sw * 0.65)):
                heights.append(bh)
    if not heights:
        ys, _ = np.nonzero(layout_mask)
        span = int(ys.max() - ys.min() + 1) if ys.size > 0 else max(18, sh // 8)
        return float(np.clip(span, 14.0, max(24.0, sh * 0.5)))
    # Upper-median emphasizes real glyphs over small punctuation dots
    p65 = float(np.percentile(np.asarray(heights, dtype=np.float32), 68.0))
    return float(np.clip(p65, 14.0, max(28.0, sh * 0.45)))


def _find_dp_horizontal_seam(cost_map: np.ndarray, y_min: int, y_max: int) -> np.ndarray:
    """Find a low-ink monotonic seam across columns within [y_min, y_max] using vectorized NumPy."""
    band = cost_map[y_min : y_max + 1, :].astype(np.float32)
    bh, bw = band.shape
    if bh <= 1 or bw == 0:
        return np.full(bw, y_min, dtype=np.int32)

    max_dp_w = 240
    small_band = cv2.resize(band, (max_dp_w, bh), interpolation=cv2.INTER_AREA) if bw > max_dp_w else band
    s_bh, s_bw = small_band.shape

    dp = np.zeros((s_bh, s_bw), dtype=np.float32)
    back = np.zeros((s_bh, s_bw), dtype=np.int16)
    center_y = 0.5 * float(s_bh - 1)
    center_bias = np.abs(np.arange(s_bh, dtype=np.float32) - center_y) * 0.03
    dp[:, 0] = small_band[:, 0] + center_bias

    smooth_penalty = np.float32(0.12)
    inf_val = np.float32(1e9)
    ys = np.arange(s_bh, dtype=np.int16)
    for x in range(1, s_bw):
        prev = dp[:, x - 1]
        up = np.empty(s_bh, dtype=np.float32)
        up[0] = inf_val
        up[1:] = prev[:-1] + smooth_penalty

        down = np.empty(s_bh, dtype=np.float32)
        down[:-1] = prev[1:] + smooth_penalty
        down[-1] = inf_val

        stacked = np.stack([up, prev, down], axis=0)
        best_choice = np.argmin(stacked, axis=0)
        best_val = stacked[best_choice, ys]
        dp[:, x] = best_val + small_band[:, x] + center_bias
        back[:, x] = ys + (best_choice.astype(np.int16) - 1)

    seam_small = np.zeros(s_bw, dtype=np.float32)
    cur = int(np.argmin(dp[:, s_bw - 1]))
    seam_small[s_bw - 1] = float(cur)
    for x in range(s_bw - 1, 0, -1):
        cur = int(back[cur, x])
        seam_small[x - 1] = float(cur)

    if s_bw != bw:
        x_src = np.linspace(0.0, float(bw - 1), s_bw)
        x_dst = np.arange(bw, dtype=np.float32)
        seam_full = np.round(np.interp(x_dst, x_src, seam_small)).astype(np.int32)
    else:
        seam_full = np.round(seam_small).astype(np.int32)
    return np.clip(y_min + seam_full, y_min, y_max)


def _find_horizontal_valleys(
    block_soft: np.ndarray,
    char_h: float,
) -> list[int]:
    """Identify prominent inter-line horizontal valleys in block_soft using robust band energy."""
    bh, bw = block_soft.shape
    if bh < 24 or bw < 8:
        return []

    # Sum foreground across columns so short lines below wide lines are not penalized by full bw divisor.
    row_energy = block_soft.sum(axis=1)
    k_smooth = max(3, int(round(char_h * 0.22)) | 1)
    kernel = np.ones(k_smooth, dtype=np.float32) / float(k_smooth)
    smooth = np.convolve(row_energy, kernel, mode="same")

    min_line_sep = max(14, int(round(char_h * 0.74)))
    pos_vals = smooth[smooth > 0]
    if pos_vals.size == 0:
        return []
    peak_floor = max(float(np.percentile(pos_vals, 55.0)) * 0.30, float(smooth.max()) * 0.14, 1e-3)

    candidate_valleys: list[tuple[int, float]] = []
    search_start = max(4, min_line_sep // 2)
    search_end = bh - max(4, min_line_sep // 2)
    for y in range(search_start, search_end):
        above_slice = smooth[max(0, y - min_line_sep) : y]
        below_slice = smooth[y + 1 : min(bh, y + 1 + min_line_sep)]
        if above_slice.size == 0 or below_slice.size == 0:
            continue
        above = float(above_slice.max())
        below = float(below_slice.max())
        if above >= peak_floor and below >= peak_floor:
            if smooth[y] <= smooth[y - 1] and smooth[y] <= smooth[y + 1]:
                if float(smooth[y]) <= 0.60 * min(above, below):
                    # Guard against splitting tall ascender/descender tips off a single handwritten line:
                    # require two genuine separated peaks (either clear separation >=0.85*char_h or substantial minor band)
                    peak_y_above = max(0, y - min_line_sep) + int(np.argmax(above_slice))
                    peak_y_below = (y + 1) + int(np.argmax(below_slice))
                    if (peak_y_below - peak_y_above) >= max(14, int(round(char_h * 0.80))):
                        candidate_valleys.append((y, float(smooth[y])))

    candidate_valleys.sort(key=lambda item: item[1])
    chosen_y: list[int] = []
    for vy, _ in candidate_valleys:
        if all(abs(vy - existing) >= min_line_sep for existing in chosen_y):
            chosen_y.append(vy)
    chosen_y.sort()
    return chosen_y


def _estimate_block_horizontal_angle(block_soft: np.ndarray, char_h: float) -> float:
    """Find small baseline angle in [-14, +14] degrees maximizing horizontal row-energy contrast."""
    bh, bw = block_soft.shape
    if bw < max(48, int(round(char_h * 2.2))) or bh < max(36, int(round(char_h * 1.6))):
        return 0.0

    scale = min(1.0, 280.0 / float(max(bw, bh)))
    sw = max(24, int(round(bw * scale)))
    sh = max(24, int(round(bh * scale)))
    small = cv2.resize(block_soft, (sw, sh), interpolation=cv2.INTER_AREA)
    ch_s = max(4.0, char_h * scale)
    k_s = max(3, int(round(ch_s * 0.22)) | 1)
    kern = np.ones(k_s, dtype=np.float32) / float(k_s)

    def _score(angle_deg: float) -> float:
        if abs(angle_deg) < 0.1:
            proj = small.sum(axis=1)
        else:
            cx, cy = sw * 0.5, sh * 0.5
            rot_m = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
            cos_a, sin_a = abs(rot_m[0, 0]), abs(rot_m[0, 1])
            nw = int(np.ceil(sh * sin_a + sw * cos_a))
            nh = int(np.ceil(sh * cos_a + sw * sin_a))
            rot_m[0, 2] += nw * 0.5 - cx
            rot_m[1, 2] += nh * 0.5 - cy
            warped = cv2.warpAffine(small, rot_m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            proj = warped.sum(axis=1)
        sm = np.convolve(proj, kern, mode="same")
        return float(np.sum(sm * sm))

    base_score = _score(0.0)
    coarse_angles = (-14.0, -11.0, -8.5, -6.5, -4.5, -2.5, 2.5, 4.5, 6.5, 8.5, 11.0, 14.0)
    best_angle = 0.0
    best_score = base_score
    for ang in coarse_angles:
        sc = _score(ang)
        if sc > best_score:
            best_score = sc
            best_angle = ang

    if best_angle == 0.0 or best_score < base_score * 1.08:
        return 0.0

    # Refine locally in 0.8-degree steps around coarse optimum
    center_ang = best_angle
    for delta in (-1.6, -0.8, 0.8, 1.6):
        cand = center_ang + delta
        if abs(cand) <= 15.0:
            sc = _score(cand)
            if sc > best_score:
                best_score = sc
                best_angle = cand
    return best_angle if best_score >= base_score * 1.08 else 0.0


def _split_tall_rlsa_block(
    fg_band: np.ndarray,
    block_soft: np.ndarray,
    char_h: float,
    x_off: int,
    y_off: int,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Split stacked or tilted touching lines using slant-aware projection valleys + DP seam carving."""
    bh, bw = fg_band.shape
    if bh <= max(32, int(round(char_h * 1.85))):
        return [(x_off, y_off, bw, bh, fg_band)]

    chosen_y = _find_horizontal_valleys(block_soft, char_h)
    best_angle = 0.0
    work_band = fg_band
    work_soft = block_soft
    rot_m: np.ndarray | None = None
    rot_w, rot_h = bw, bh

    # Check if tilted multi-line block aligns significantly sharper along a slight baseline slant
    cand_angle = _estimate_block_horizontal_angle(block_soft, char_h)
    if abs(cand_angle) >= 2.0:
        cx, cy = bw * 0.5, bh * 0.5
        rot_m = cv2.getRotationMatrix2D((cx, cy), cand_angle, 1.0)
        cos_a, sin_a = abs(rot_m[0, 0]), abs(rot_m[0, 1])
        rot_w = max(8, int(np.ceil(bh * sin_a + bw * cos_a)))
        rot_h = max(8, int(np.ceil(bh * cos_a + bw * sin_a)))
        rot_m[0, 2] += rot_w * 0.5 - cx
        rot_m[1, 2] += rot_h * 0.5 - cy
        rot_soft = cv2.warpAffine(
            block_soft, rot_m, (rot_w, rot_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        rot_valleys = _find_horizontal_valleys(rot_soft, char_h)
        if len(rot_valleys) > len(chosen_y):
            best_angle = cand_angle
            chosen_y = rot_valleys
            work_soft = rot_soft
            work_band = cv2.warpAffine(
                fg_band, rot_m, (rot_w, rot_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )

    if not chosen_y:
        return [(x_off, y_off, bw, bh, fg_band)]

    pad_band = max(4, int(round(char_h * 0.28)))
    split_seams: list[np.ndarray] = []
    wbh, wbw = work_band.shape
    for vy in chosen_y:
        y_lo = max(1, vy - pad_band)
        y_hi = min(wbh - 2, vy + pad_band)
        seam = _find_dp_horizontal_seam(work_soft, y_lo, y_hi)
        split_seams.append(seam)

    ys_grid = np.arange(wbh, dtype=np.int32)[:, None]
    prev_seam = np.zeros(wbw, dtype=np.int32)
    slices: list[tuple[int, int, int, int, np.ndarray]] = []
    boundaries = split_seams + [np.full(wbw, wbh, dtype=np.int32)]

    inv_rot_m: np.ndarray | None = None
    if best_angle != 0.0 and rot_m is not None:
        inv_rot_m = cv2.invertAffineTransform(rot_m)

    for seam in boundaries:
        region_mask = np.where(
            (ys_grid >= prev_seam[None, :]) & (ys_grid < seam[None, :]), work_band, 0
        ).astype(np.uint8)
        prev_seam = seam

        if inv_rot_m is not None:
            orig_mask = cv2.warpAffine(
                region_mask,
                inv_rot_m,
                (bw, bh),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            orig_mask = np.where((orig_mask > 0) & (fg_band > 0), fg_band, 0).astype(np.uint8)
        else:
            orig_mask = region_mask

        ys_r, xs_r = np.nonzero(orig_mask)
        if xs_r.size >= 8:
            rx0, rx1 = int(xs_r.min()), int(xs_r.max())
            ry0, ry1 = int(ys_r.min()), int(ys_r.max())
            slices.append(
                (
                    x_off + rx0,
                    y_off + ry0,
                    rx1 - rx0 + 1,
                    ry1 - ry0 + 1,
                    orig_mask[ry0 : ry1 + 1, rx0 : rx1 + 1],
                )
            )

    return slices if slices else [(x_off, y_off, bw, bh, fg_band)]


def _merge_fragments_into_lines(
    fragments: list[tuple[int, int, int, int, np.ndarray]],
    page_w: int,
    char_h: float,
    block_ids: Sequence[int] | None = None,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Group horizontally aligned words/punctuation fragments into height-bounded lines."""
    if len(fragments) <= 1:
        return fragments

    def _effective_thickness(bw: int, bh: int, m: np.ndarray) -> float:
        # Measure local vertical stroke span along active columns so tilted single lines
        # (wide w, small local thickness) are not misread as tall multi-line blocks.
        if bw <= max(24, int(char_h * 1.5)):
            return float(bh)
        step = max(4, bw // 12)
        spans: list[int] = []
        for x0 in range(0, bw, step):
            x1 = min(bw, x0 + step)
            ys_c, _ = np.nonzero(m[:, x0:x1])
            if ys_c.size >= 4:
                spans.append(int(ys_c.max() - ys_c.min() + 1))
        return float(np.median(spans)) if spans else float(bh)

    eff_heights = [_effective_thickness(w, h, m) for _, _, w, h, m in fragments]
    major_heights = [
        eh
        for eh, (_, _, w, _, m) in zip(eff_heights, fragments)
        if int(m.sum()) >= 12 and (w >= 8 or eh >= 0.45 * char_h) and eh <= max(48.0, char_h * 2.8)
    ]
    line_h = float(np.median(major_heights)) if major_heights else char_h
    line_h = max(12.0, min(line_h, max(48.0, char_h * 2.2)))
    max_line_thickness = max(line_h * 2.25, char_h * 2.25, 38.0)

    def _shared_col_y_dist(
        lx0: int,
        ly0: int,
        l_members: list[tuple[int, int, int, int, np.ndarray]],
        fx: int,
        fy: int,
        fw: int,
        fh: int,
        fmask: np.ndarray,
    ) -> tuple[bool, float]:
        """Measure vertical separation at horizontally overlapping X columns."""
        ov_x0 = max(lx0, fx)
        ov_x1 = min(max(m[0] + m[2] for m in l_members), fx + fw)
        if ov_x1 <= ov_x0:
            return False, float("inf")
        f_sub = fmask[:, ov_x0 - fx : ov_x1 - fx]
        ys_f, _ = np.nonzero(f_sub)
        if ys_f.size == 0:
            return False, float("inf")
        f_mid = float(fy + np.median(ys_f))

        l_ys: list[float] = []
        for mx, my, mw, _, mm in l_members:
            ix0 = max(ov_x0, mx)
            ix1 = min(ov_x1, mx + mw)
            if ix1 > ix0:
                ym, _ = np.nonzero(mm[:, ix0 - mx : ix1 - mx])
                if ym.size > 0:
                    l_ys.append(float(my + np.median(ym)))
        if not l_ys:
            return False, float("inf")
        l_mid = float(np.median(l_ys))
        return True, abs(f_mid - l_mid)

    indexed = list(enumerate(fragments))
    ordered = sorted(indexed, key=lambda item: (item[1][0], item[1][1]))
    lines: list[dict[str, Any]] = []
    max_word_gap = max(line_h * 4.2, min(float(page_w) * 0.22, line_h * 6.5))

    for orig_idx, (x, y, w, h, mask) in ordered:
        yc = y + 0.5 * h
        x1 = x + w
        y1 = y + h
        eff_h = eff_heights[orig_idx]
        blk_id = block_ids[orig_idx] if block_ids is not None else -1
        is_small_punct = (w * eff_h <= max(64.0, line_h * line_h * 0.35)) and int(mask.sum()) < max(
            40, int(0.4 * line_h * line_h)
        )
        is_tall_outlier = eff_h > max_line_thickness

        best_idx = -1
        best_dist = float("inf")
        if not is_tall_outlier:
            for idx, line in enumerate(lines):
                if line["is_tall_outlier"]:
                    continue
                ly0, ly1 = line["y0"], line["y1"]
                lx0, lx1 = line["x0"], line["x1"]
                h_gap = max(0, x - lx1, lx0 - x1)
                allowed_gap = max_word_gap if not is_small_punct else max(max_word_gap, line_h * 2.2)
                if h_gap > allowed_gap:
                    continue

                has_x_ov, col_y_dist = _shared_col_y_dist(lx0, ly0, line["members"], x, y, w, h, mask)
                # Only block carved-slice merges when they stack overlapping X columns; side-by-side words still merge
                if blk_id >= 0 and blk_id in line["split_block_ids"] and has_x_ov:
                    continue
                if has_x_ov and col_y_dist > 0.65 * line_h and not is_small_punct:
                    continue

                overlap_y = min(y1, ly1) - max(y, ly0)
                vertical_dist = abs(yc - line["yc_anchor"])
                local_anchor_dist = abs(yc - line["right_yc"]) if x >= lx1 else vertical_dist
                band_tol = 0.55 * line_h
                in_band = (
                    (has_x_ov and col_y_dist <= 0.55 * line_h)
                    or (
                        not has_x_ov
                        and (
                            local_anchor_dist <= band_tol
                            or (
                                h_gap > 0
                                and (abs(yc - line["right_yc"]) / float(max(h_gap, 1))) <= 0.28
                                and abs(yc - line["right_yc"]) <= line_h * 0.90
                            )
                        )
                    )
                    or (
                        is_small_punct
                        and (overlap_y >= 0 or (y >= ly0 - 0.2 * line_h and y1 <= ly1 + 0.25 * line_h))
                        and local_anchor_dist <= max(line_h * 0.85, 0.45 * (ly1 - ly0))
                    )
                )
                if in_band:
                    score = float(h_gap) + 1.5 * (col_y_dist if has_x_ov else local_anchor_dist)
                    if score < best_dist:
                        best_dist = score
                        best_idx = idx

        if best_idx >= 0:
            line = lines[best_idx]
            line["members"].append((x, y, w, h, mask))
            if blk_id >= 0:
                line["split_block_ids"].add(blk_id)
            line["x0"] = min(line["x0"], x)
            line["x1"] = max(line["x1"], x1)
            line["y0"] = min(line["y0"], y)
            line["y1"] = max(line["y1"], y1)
            if not is_small_punct:
                weights = line["weight"] + max(1, w)
                line["yc_anchor"] = (line["yc_anchor"] * line["weight"] + yc * max(1, w)) / weights
                line["weight"] = weights
                if x1 >= line["right_x1"]:
                    line["right_x1"] = x1
                    line["right_yc"] = yc
        else:
            lines.append(
                {
                    "x0": x,
                    "y0": y,
                    "x1": x1,
                    "y1": y1,
                    "yc_anchor": yc,
                    "right_x1": x1,
                    "right_yc": yc,
                    "weight": max(1, w) if not is_small_punct else 1,
                    "is_tall_outlier": is_tall_outlier,
                    "split_block_ids": {blk_id} if blk_id >= 0 else set(),
                    "members": [(x, y, w, h, mask)],
                }
            )

    merged: list[tuple[int, int, int, int, np.ndarray]] = []
    for line in lines:
        lx0, ly0, lx1, ly1 = line["x0"], line["y0"], line["x1"], line["y1"]
        lw = max(1, lx1 - lx0)
        lh = max(1, ly1 - ly0)
        canvas_mask = np.zeros((lh, lw), dtype=np.uint8)
        for mx, my, mw, mh, mmask in line["members"]:
            rx = mx - lx0
            ry = my - ly0
            canvas_mask[ry : ry + mh, rx : rx + mw] = np.maximum(
                canvas_mask[ry : ry + mh, rx : rx + mw],
                mmask,
            )
        merged.append((lx0, ly0, lw, lh, canvas_mask))
    return merged


def _sort_lines_reading_order(
    lines: list[tuple[int, int, int, int, np.ndarray]],
    page_w: int,
    char_h: float,
) -> list[tuple[int, int, int, int, np.ndarray, int]]:
    """Order detected lines top-to-bottom, splitting vertically aligned columns when clear gutter exists."""
    if not lines:
        return []
    if len(lines) == 1:
        return [(*lines[0], 0)]

    # Sort primarily into vertical reading bands
    row_tol = max(10.0, 0.55 * char_h)
    by_y = sorted(lines, key=lambda l: (l[1] + 0.5 * l[3], l[0]))
    bands: list[list[tuple[int, int, int, int, np.ndarray]]] = []
    for item in by_y:
        yc = item[1] + 0.5 * item[3]
        if not bands:
            bands.append([item])
        else:
            prev_yc = float(np.mean([it[1] + 0.5 * it[3] for it in bands[-1]]))
            if abs(yc - prev_yc) <= row_tol:
                bands[-1].append(item)
            else:
                bands.append([item])

    # Check if two distinct columns exist consistently (e.g., >= 2 bands each have left + right column blocks)
    multi_block_bands = sum(1 for b in bands if len(b) >= 2)
    if multi_block_bands >= 2:
        mid_x = page_w * 0.5
        left_col = [it for it in by_y if (it[0] + it[2]) <= mid_x + 0.08 * page_w]
        right_col = [it for it in by_y if it[0] >= mid_x - 0.08 * page_w and it not in left_col]
        if len(left_col) >= 2 and len(right_col) >= 2 and len(left_col) + len(right_col) == len(by_y):
            ordered_cols = sorted(left_col, key=lambda l: (l[1] + 0.5 * l[3], l[0])) + sorted(
                right_col, key=lambda l: (l[1] + 0.5 * l[3], l[0])
            )
            return [(*item, idx) for idx, item in enumerate(ordered_cols)]

    result: list[tuple[int, int, int, int, np.ndarray, int]] = []
    for band_idx, band in enumerate(bands):
        band.sort(key=lambda l: l[0])
        for item in band:
            result.append((*item, band_idx))
    return result


def segment_page_into_lines(
    source: Any,
    *,
    filename: str | None = None,
    max_lines: int = 40,
) -> PageSegmentationResult:
    """Detect handwritten lines on a page/canvas in reading order and normalize each into H=64 v2.2 strips."""
    t0 = time.perf_counter()
    gray = load_grayscale_preserving_alpha(source, filename=filename)
    orig_h, orig_w = gray.shape

    fg_soft, polarity = normalize_illumination_and_polarity(gray)
    if float(fg_soft.max()) <= 0.0:
        return PageSegmentationResult(
            lines=(),
            image_size_wh=(orig_w, orig_h),
            polarity=polarity,
            is_blank=True,
            blank_reason="Input image has uniform brightness with no handwritten lines.",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    fg_mask = extract_foreground_mask_v22(fg_soft)
    if int(fg_mask.sum()) < 8:
        return PageSegmentationResult(
            lines=(),
            image_size_wh=(orig_w, orig_h),
            polarity=polarity,
            is_blank=True,
            blank_reason="Input image contains too little ink to segment lines.",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Page-only removal of dark desk borders, scanner frames, and spine margins before proxy downsampling
    fg_soft_layout, fg_mask_layout = _suppress_dark_margins_and_frames(
        gray, fg_soft, fg_mask, polarity
    )

    # Work at proxy resolution <= 1280px max side for fast, scale-invariant RLSA & seam carving
    seg_scale = min(1.0, 1280.0 / float(max(orig_h, orig_w, 1)))
    if seg_scale < 1.0:
        sw = max(32, int(round(orig_w * seg_scale)))
        sh = max(32, int(round(orig_h * seg_scale)))
        seg_soft = cv2.resize(fg_soft_layout, (sw, sh), interpolation=cv2.INTER_AREA)
        seg_mask = (cv2.resize(fg_mask_layout, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    else:
        sw, sh = orig_w, orig_h
        seg_soft = fg_soft_layout
        seg_mask = fg_mask_layout

    layout_mask = _suppress_ruled_lines_for_layout(seg_soft, seg_mask)
    char_h = _estimate_typical_char_height(layout_mask)

    # Mild horizontal RLSA linking characters into line strips without bridging vertical lines
    rlsa_w = max(14, min(max(18, sw // 12), int(round(char_h * 1.05))))
    rlsa_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (rlsa_w, 1))
    bridged = cv2.morphologyEx(layout_mask, cv2.MORPH_CLOSE, rlsa_kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    fragments: list[tuple[int, int, int, int, np.ndarray]] = []
    fragment_block_ids: list[int] = []
    min_fg_pixels = 6 if num_labels <= 3 else max(6, int(round(char_h * 0.45)))

    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_mask = np.where(labels[by : by + bh, bx : bx + bw] == lbl, layout_mask[by : by + bh, bx : bx + bw], 0).astype(
            np.uint8
        )
        fg_count = int(comp_mask.sum())
        if fg_count < min_fg_pixels:
            # Keep punctuation-like tiny marks only if peak ink is high (handled during line merging)
            sub_peak = float(seg_soft[by : by + bh, bx : bx + bw].max()) if (bw > 0 and bh > 0) else 0.0
            if fg_count < 3 or sub_peak < 0.35:
                continue

        block_soft = np.where(comp_mask > 0, seg_soft[by : by + bh, bx : bx + bw], 0.0).astype(np.float32)
        split_parts = _split_tall_rlsa_block(comp_mask, block_soft, char_h, bx, by)
        fragments.extend(split_parts)
        split_id = lbl if len(split_parts) > 1 else -1
        fragment_block_ids.extend([split_id] * len(split_parts))

    if not fragments:
        single = normalize_v22_strip(fg_soft_layout, fg_mask_layout, polarity=polarity)
        if single.is_blank or single.tensor_chw is None or single.content_bbox is None:
            return PageSegmentationResult(
                lines=(),
                image_size_wh=(orig_w, orig_h),
                polarity=polarity,
                is_blank=True,
                blank_reason=single.blank_reason or "No valid handwritten lines detected.",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return PageSegmentationResult(
            lines=(
                SegmentedLineRegion(
                    line_index=0,
                    bbox_xywh=single.content_bbox,
                    reading_order_band=0,
                    preprocessed=single,
                ),
            ),
            image_size_wh=(orig_w, orig_h),
            polarity=polarity,
            is_blank=False,
            blank_reason=None,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    merged_lines = _merge_fragments_into_lines(
        fragments, page_w=sw, char_h=char_h, block_ids=fragment_block_ids
    )
    # Filter unattached tiny speckles & leftover rule dashes on multi-line pages so real text lines are not evicted by max_lines
    if len(merged_lines) > 1:
        line_inks = [int(item[4].sum()) for item in merged_lines]
        med_ink = float(np.median(line_inks))
        min_subst_ink = max(18, int(round(char_h * 1.15)), int(round(med_ink * 0.10)))
        substantial = [
            item
            for item in merged_lines
            if int(item[4].sum()) >= min_subst_ink
            or (
                item[2] >= max(int(round(char_h * 1.6)), 28)
                and item[3] >= max(8, int(round(char_h * 0.32)))
                and int(item[4].sum()) >= max(14, int(round(char_h * 0.85)))
            )
        ]
        if substantial:
            merged_lines = substantial

    ordered_lines = _sort_lines_reading_order(merged_lines, page_w=sw, char_h=char_h)[:max_lines]

    regions: list[SegmentedLineRegion] = []
    inv_scale_x = float(orig_w) / float(sw)
    inv_scale_y = float(orig_h) / float(sh)

    for line_idx, (lx, ly, lw, lh, lmask, band_id) in enumerate(ordered_lines):
        # Map segmented line region & seam mask back to full resolution fg_soft_layout/fg_mask_layout
        ox0 = max(0, int(np.floor(lx * inv_scale_x)) - 2)
        oy0 = max(0, int(np.floor(ly * inv_scale_y)) - 2)
        ox1 = min(orig_w, int(np.ceil((lx + lw) * inv_scale_x)) + 2)
        oy1 = min(orig_h, int(np.ceil((ly + lh) * inv_scale_y)) + 2)

        sub_soft = fg_soft_layout[oy0:oy1, ox0:ox1].copy()
        sub_mask = fg_mask_layout[oy0:oy1, ox0:ox1].copy()
        # Dilate the assigned line mask slightly at full resolution so nearby ascenders/punctuation stay intact
        # while foreign lines carved by DP seam stay masked out!
        sub_h, sub_w = sub_soft.shape
        if sub_h >= 2 and sub_w >= 2:
            full_line_mask = cv2.resize(lmask, (sub_w, sub_h), interpolation=cv2.INTER_NEAREST)
            # Tight 5x3 mask tolerance keeps neighboring horizontal punctuation while blocking vertical bleed
            if len(ordered_lines) > 1:
                dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3))
                owner_zone = cv2.dilate(full_line_mask, dil_k)
                # Preserve pixels strictly inside owner_zone; fall back to sub_mask if owner_zone is empty
                masked_sub_mask = np.where(owner_zone > 0, sub_mask, 0).astype(np.uint8)
                if int(masked_sub_mask.sum()) >= 6:
                    sub_mask = masked_sub_mask
                    sub_soft = np.where(owner_zone > 0, sub_soft, 0.0).astype(np.float32)

        strip = normalize_v22_strip(
            sub_soft,
            sub_mask,
            polarity=polarity,
            apply_deskew=True,
        )
        if not strip.is_blank and strip.tensor_chw is not None:
            regions.append(
                SegmentedLineRegion(
                    line_index=len(regions),
                    bbox_xywh=(ox0, oy0, ox1 - ox0, oy1 - oy0),
                    reading_order_band=band_id,
                    preprocessed=strip,
                )
            )

    if not regions:
        return PageSegmentationResult(
            lines=(),
            image_size_wh=(orig_w, orig_h),
            polarity=polarity,
            is_blank=True,
            blank_reason="No valid handwritten text lines remained after segmentation.",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return PageSegmentationResult(
        lines=tuple(regions),
        image_size_wh=(orig_w, orig_h),
        polarity=polarity,
        is_blank=False,
        blank_reason=None,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )
