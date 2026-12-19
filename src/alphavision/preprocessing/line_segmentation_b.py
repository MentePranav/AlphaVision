"""Experimental Approach B page-to-line segmentation for AlphaVision 2.2.

Implements vertical-stroke energy computation, 7-strip projection peak
detection, Hungarian bipartite baseline tracking with locally smoothed slope
and curvature estimation, multi-angle rule/bleed/spiral suppression, column
gutter protection, and tracked-midline DP seam splitting.

The existing production ``line_segmentation.py`` module remains preserved and
unmodified as the default segmenter until explicit promotion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from alphavision.preprocessing.line_segmentation import (
    PageSegmentationResult,
    SegmentedLineRegion,
    _estimate_typical_char_height,
    _find_dp_horizontal_seam,
    _sort_lines_reading_order,
    _split_tall_rlsa_block,
    _suppress_dark_margins_and_frames,
)
from alphavision.preprocessing.v22 import (
    extract_foreground_mask_v22,
    load_grayscale_preserving_alpha,
    normalize_illumination_and_polarity,
    normalize_v22_strip,
)


@dataclass(frozen=True)
class ExperimentalPageSegmentationResult(PageSegmentationResult):
    """Segmentation result carrying explicit line-limit truncation and method provenance."""

    segmentation_method: str = "approach_b"
    was_truncated: bool = False
    total_detected_lines: int = 0
    max_lines_limit: int = 40
    truncation_warning: str | None = None


def _strip_spiral_coils_and_gutter_creases(
    fg_soft: np.ndarray,
    fg_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove periodic spiral-binding wire rings and narrow edge crease shadows.

    Operates strictly inside thin outer page margin strips so foreground ink
    inside the writing area is left untouched.
    """
    h, w = fg_mask.shape
    if min(h, w) < 400 or int(fg_mask.sum()) < 48:
        return fg_soft, fg_mask

    clean_soft = fg_soft.copy()
    clean_mask = fg_mask.copy()

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
    if num_cc <= 1:
        return fg_soft, fg_mask

    left_edge_max = int(round(w * 0.11))
    right_edge_min = int(round(w * 0.89))
    left_coils: list[tuple[int, float, float, int]] = []
    right_coils: list[tuple[int, float, float, int]] = []

    for lbl in range(1, num_cc):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        x1 = bx + bw
        yc = by + 0.5 * bh

        # Narrow vertical crease/shadow segments hugging outer 6.8% border
        in_extreme_left = bx <= int(round(w * 0.025)) and x1 <= int(round(w * 0.075))
        in_extreme_right = bx >= int(round(w * 0.925)) and x1 >= int(round(w * 0.975))
        if (in_extreme_left or in_extreme_right) and bh >= int(round(h * 0.09)) and bw <= int(round(w * 0.068)):
            if bh >= int(round(1.9 * max(bw, 1))):
                sub = labels[by : by + bh, bx : bx + bw] == lbl
                clean_mask[by : by + bh, bx : bx + bw][sub] = 0
                clean_soft[by : by + bh, bx : bx + bw][sub] = 0.0
                continue

        # Candidate compact spiral-binding loop / punch notch strictly confined inside outer 11% margin
        if bh <= int(round(h * 0.085)) and bw <= int(round(w * 0.098)) and area >= 8:
            cx = bx + 0.5 * bw
            if x1 <= left_edge_max and bx <= int(round(w * 0.068)):
                left_coils.append((lbl, cx, yc, bh))
            elif bx >= right_edge_min and x1 >= int(round(w * 0.932)):
                right_coils.append((lbl, cx, yc, bh))

    def _prune_periodic_coil_group(cands: list[tuple[int, float, float, int]]) -> None:
        if len(cands) < 4:
            return
        xs = np.asarray([c[1] for c in cands], dtype=np.float32)
        if float(np.std(xs)) > w * 0.036:
            return
        cands_sorted = sorted(cands, key=lambda c: c[2])
        ys = np.asarray([c[2] for c in cands_sorted], dtype=np.float32)
        diffs = np.diff(ys)
        pos_diffs = diffs[diffs >= max(14.0, h * 0.014)]
        if pos_diffs.size < 3:
            return
        # Allow missing/bridged middle rings by checking whether >=65% of vertical gaps align with multiples of base step
        base_d = float(np.percentile(pos_diffs, 35.0))
        if base_d > h * 0.22:
            return
        harmonic_hits = 0
        for gap in pos_diffs:
            mult = max(1, int(round(float(gap) / max(base_d, 1.0))))
            if abs(float(gap) - mult * base_d) <= max(6.0, 0.32 * base_d):
                harmonic_hits += 1
        if harmonic_hits >= max(3, int(np.ceil(0.65 * float(pos_diffs.size)))):
            for lbl, _, _, _ in cands_sorted:
                bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                by = int(stats[lbl, cv2.CC_STAT_TOP])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                sub = labels[by : by + bh, bx : bx + bw] == lbl
                clean_mask[by : by + bh, bx : bx + bw][sub] = 0
                clean_soft[by : by + bh, bx : bx + bw][sub] = 0.0

    _prune_periodic_coil_group(left_coils)
    _prune_periodic_coil_group(right_coils)

    if int(clean_mask.sum()) < 12:
        return fg_soft, fg_mask
    return clean_soft, clean_mask


def _rotated_morph_open_binary(
    mask: np.ndarray,
    kernel_wh: tuple[int, int],
    angles_deg: tuple[float, ...],
) -> np.ndarray:
    """Apply morphological open across multiple small rotation angles and combine hits."""
    h, w = mask.shape
    cx, cy = w * 0.5, h * 0.5
    accum = np.zeros_like(mask)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_wh)
    for ang in angles_deg:
        if abs(ang) < 1e-3:
            opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
            accum = np.maximum(accum, opened)
        else:
            rot_m = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
            inv_m = cv2.invertAffineTransform(rot_m)
            rotated = cv2.warpAffine(mask, rot_m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            opened = cv2.morphologyEx(rotated, cv2.MORPH_OPEN, kern)
            restored = cv2.warpAffine(opened, inv_m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            accum = np.maximum(accum, (restored > 0).astype(np.uint8) & mask)
    return accum


def _clean_page_artifacts_b(
    gray: np.ndarray,
    fg_soft: np.ndarray,
    fg_mask: np.ndarray,
    polarity: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Strip dark rims, spiral coils, multi-angle rules, dotted rules, and faint bleed-through.

    Returns ``(fg_soft_clean, fg_mask_clean, seg_soft, layout_mask, seg_scale)``.
    Faint handwriting is preserved when no high-contrast foreground dominates
    or when faint components carry genuine vertical pen strokes.
    """
    fg_s, fg_m = _suppress_dark_margins_and_frames(gray, fg_soft, fg_mask, polarity)

    orig_h, orig_w = gray.shape
    seg_scale = min(1.0, 1280.0 / float(max(orig_h, orig_w, 1)))
    if seg_scale < 1.0:
        sw = max(32, int(round(orig_w * seg_scale)))
        sh = max(32, int(round(orig_h * seg_scale)))
        seg_soft = cv2.resize(fg_s, (sw, sh), interpolation=cv2.INTER_AREA)
        seg_mask = (cv2.resize(fg_m, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    else:
        sw, sh = orig_w, orig_h
        seg_soft = fg_s
        seg_mask = fg_m

    # Rescue crisp faint pen strokes excluded by global Otsu on mixed-contrast pages (at <=1280px scale for CPU speed)
    rescued_seg = _rescue_crisp_faint_strokes(seg_soft, seg_mask)
    if int(rescued_seg.sum()) > int(seg_mask.sum()):
        extra_seg = ((rescued_seg > 0) & (seg_mask == 0)).astype(np.uint8)
        seg_mask = rescued_seg
        if seg_scale < 1.0:
            extra_full = cv2.resize(extra_seg, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            fg_m = np.where((extra_full > 0) & (fg_s >= 0.18), 1, fg_m).astype(np.uint8)
        else:
            fg_m = np.maximum(fg_m, extra_seg)

    layout = seg_mask.copy()
    is_page_like = sw >= 220 and sh >= 180

    # A. Multi-angle horizontal ruled line cleanup (-6, -3, 0, +3, +6 deg) handles bowed notebook folds
    if is_page_like:
        rule_w = max(40, int(round(sw * 0.095)))
        gx = np.abs(cv2.Sobel(seg_soft, cv2.CV_32F, 1, 0, ksize=3))
        angles = (0.0, -3.0, 3.0, -6.0, 6.0)
        rule_accum = _rotated_morph_open_binary(layout, (rule_w, 3), angles)
        rule_thin = cv2.morphologyEx(layout, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (rule_w, 1)))
        rule_accum = np.maximum(rule_accum, rule_thin)
        if int(rule_accum.sum()) > 0:
            without_r = np.where(rule_accum > 0, 0, layout).astype(np.uint8)
            vert_probe = cv2.dilate(without_r, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9)))
            keep_ink = (vert_probe > 0) | (gx > 0.27)
            cand = np.where((layout > 0) & (~((rule_accum > 0) & (~keep_ink))), 1, 0).astype(np.uint8)
            if int(cand.sum()) >= max(12, int(0.06 * int(layout.sum()))):
                layout = cand

        # B. Multi-angle dotted/dashed horizontal notebook rule cleanup
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(layout, connectivity=8)
        if n_cc > 1:
            max_dot_h = max(8, int(round(sh * 0.008)))
            max_dot_w = max(16, int(round(sw * 0.018)))
            tiny_dots = np.zeros_like(layout)
            for lbl in range(1, n_cc):
                bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
                area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
                if bh <= max_dot_h and bw <= max_dot_w and area <= 72:
                    x, y = int(cc_stats[lbl, cv2.CC_STAT_LEFT]), int(cc_stats[lbl, cv2.CC_STAT_TOP])
                    tiny_dots[y : y + bh, x : x + bw][cc_lbl[y : y + bh, x : x + bw] == lbl] = 1
            if int(tiny_dots.sum()) >= 16:
                close_w = max(14, int(round(sw * 0.020)))
                open_w = max(56, int(round(sw * 0.13)))
                dot_tracks = np.zeros_like(layout)
                cx, cy = sw * 0.5, sh * 0.5
                close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 3))
                open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (open_w, 3))
                for ang in (0.0, -2.5, 2.5, -4.5, 4.5):
                    if abs(ang) < 1e-3:
                        db = cv2.morphologyEx(tiny_dots, cv2.MORPH_CLOSE, close_k)
                        dt = cv2.morphologyEx(db, cv2.MORPH_OPEN, open_k)
                        dot_tracks = np.maximum(dot_tracks, dt)
                    else:
                        rm = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
                        inv_m = cv2.invertAffineTransform(rm)
                        td_r = cv2.warpAffine(tiny_dots, rm, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
                        dt = cv2.morphologyEx(cv2.morphologyEx(td_r, cv2.MORPH_CLOSE, close_k), cv2.MORPH_OPEN, open_k)
                        dt_b = cv2.warpAffine(dt, inv_m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
                        dot_tracks = np.maximum(dot_tracks, (dt_b > 0).astype(np.uint8))

                if int(dot_tracks.sum()) > 0:
                    non_dot = np.where(tiny_dots > 0, 0, layout).astype(np.uint8)
                    # Protect i/j dots, exclamation/question stems, and punctuation adjacent to text words
                    keep_vert = cv2.dilate(non_dot, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9)))
                    keep_horiz_punct = cv2.dilate(non_dot, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)))
                    keep_punct = (keep_vert > 0) | (keep_horiz_punct > 0)
                    remove_dots = (dot_tracks > 0) & (tiny_dots > 0) & (~keep_punct)
                    cand_dot = np.where(remove_dots, 0, layout).astype(np.uint8)
                    if int(cand_dot.sum()) >= max(12, int(0.10 * int(layout.sum()))):
                        layout = cand_dot

        # Long vertical margin/column rules (only if taller than 22% of page)
        if sh >= 220 and sw >= 120:
            v_rule_h = max(72, int(round(sh * 0.22)))
            long_v = cv2.morphologyEx(layout, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_rule_h)))
            if int(long_v.sum()) > 0:
                without_v = np.where(long_v > 0, 0, layout).astype(np.uint8)
                horiz_nb = cv2.dilate(without_v, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
                gy = np.abs(cv2.Sobel(seg_soft, cv2.CV_32F, 0, 1, ksize=3))
                keep_v = (horiz_nb > 0) | (gy > 0.28)
                cand_v = np.where((layout > 0) & (~((long_v > 0) & (~keep_v))), 1, 0).astype(np.uint8)
                if int(cand_v.sum()) >= max(12, int(0.10 * int(layout.sum()))):
                    layout = cand_v

    # Strip spiral wire coils / punch notches AFTER rule removal detaches them from horizontal rules
    if is_page_like:
        _, layout = _strip_spiral_coils_and_gutter_creases(seg_soft, layout)

    # Contrast-gated reverse-page bleed-through suppression (only when strong primary ink clearly dominates).
    # Crisp faint-ink components (>=0.28 peak + sharp pen gradient) remain protected from bleed pruning.
    pos_s = seg_soft[layout > 0]
    if is_page_like and pos_s.size >= 48:
        p80 = float(np.percentile(pos_s, 80.0))
        if p80 >= 0.48:
            soft_floor = max(0.20, min(0.30, p80 * 0.33))
            strong_l = np.where((layout > 0) & (seg_soft >= soft_floor), 1, 0).astype(np.uint8)
            if int(strong_l.sum()) >= max(36, int(0.25 * int(layout.sum()))):
                layout = strong_l

    return fg_s, fg_m, seg_soft, layout, seg_scale


def _rescue_crisp_faint_strokes(
    fg_soft: np.ndarray,
    fg_mask: np.ndarray,
) -> np.ndarray:
    """Recover crisp faint pen/pencil lines excluded by high global Otsu when dark ink coexists.

    Requires genuine horizontal gradient energy (|Sobel_x|) so faint horizontal
    notebook rules (high |Sobel_y|, near-zero |Sobel_x|) are never re-admitted.
    """
    h, w = fg_mask.shape
    if min(h, w) < 120 or float(fg_soft.max()) <= 0.0:
        return fg_mask

    miss = (fg_mask == 0) & (fg_soft >= 0.21)
    if int(miss.sum()) < 12:
        return fg_mask

    gx = np.abs(cv2.Sobel(fg_soft, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(fg_soft, cv2.CV_32F, 0, 1, ksize=3))
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(miss.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return fg_mask

    out = fg_mask.copy()
    max_blob = max(400, int(0.015 * h * w))
    for lbl in range(1, n_cc):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 14 or area > max_blob or bh < 7:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        sub = lbls[by : by + bh, bx : bx + bw] == lbl
        peak_s = float(fg_soft[by : by + bh, bx : bx + bw][sub].max())
        sharp_gx = float(np.percentile(gx[by : by + bh, bx : bx + bw][sub], 85.0))
        mean_gx = float(gx[by : by + bh, bx : bx + bw][sub].mean())
        mean_gy = float(gy[by : by + bh, bx : bx + bw][sub].mean())
        if peak_s >= 0.28 and sharp_gx >= 0.10 and mean_gx >= 0.45 * max(mean_gy, 1e-4):
            out[by : by + bh, bx : bx + bw][sub] = 1
    return out


def _is_non_text_rule_strip(
    sub_soft: np.ndarray,
    sub_mask: np.ndarray,
    char_h: float,
    *,
    is_assembled_line: bool = False,
) -> bool:
    """Detect residual blank horizontal/tilted notebook rules lacking letter vertical structure."""
    h, w = sub_mask.shape
    min_w = max(40, int(round(char_h * (3.2 if is_assembled_line else 1.8))))
    if w < min_w:
        return False
    fg = int(sub_mask.sum())
    if fg < 8:
        return True

    gx_map = np.abs(cv2.Sobel(sub_soft, cv2.CV_32F, 1, 0, ksize=3))
    gy_map = np.abs(cv2.Sobel(sub_soft, cv2.CV_32F, 0, 1, ksize=3))
    nz = sub_mask > 0
    gx = float(gx_map[nz].mean())
    gy = float(gy_map[nz].mean())

    step = max(2, min(8, int(round(char_h * 0.18))))
    x_start = int(round(w * 0.06)) if (is_assembled_line and w > char_h * 6.0) else 0
    x_end = int(round(w * 0.94)) if (is_assembled_line and w > char_h * 6.0) else w
    col_spans: list[int] = []
    for x0 in range(x_start, max(x_start + 1, x_end), step):
        ys_c, _ = np.nonzero(sub_mask[:, x0 : min(w, x0 + step)])
        if ys_c.size > 0:
            col_spans.append(int(ys_c.max() - ys_c.min() + 1))
    if not col_spans:
        return True

    arr_spans = np.asarray(col_spans, dtype=np.float32)
    med_col_span = float(np.median(arr_spans))
    p75_col_span = float(np.percentile(arr_spans, 75.0))
    peak_soft = float(sub_soft[nz].max())

    # Tilted/bowed blank rules stay locally razor-thin per narrow column step even when bounding h is tall
    if (
        med_col_span <= max(4.0, char_h * 0.21)
        and p75_col_span <= max(6.5, char_h * 0.29)
        and (gx < 0.48 * max(gy, 1e-4) or (w >= char_h * 4.2 and p75_col_span <= max(5.5, char_h * 0.24)))
    ):
        return True

    # Diffuse unfocused reverse-side paper bleed bar without pen edges
    if not is_assembled_line and peak_soft < 0.24 and gx < 0.10 and w > char_h * 3.0:
        return True
    return False


def _detect_strip_peaks(
    v_energy: np.ndarray,
    sw: int,
    char_h: float,
) -> tuple[list[int], int, list[list[tuple[float, float, float]]]]:
    """Compute vertical-stroke projection peaks across 7 overlapping horizontal strips."""
    num_strips = 7 if sw >= 360 else 3
    strip_w = max(48, int(round(sw * (0.24 if num_strips == 7 else 0.50))))
    starts = [int(v) for v in np.linspace(0, max(0, sw - strip_w), num_strips, dtype=np.int32)]

    k_v = max(5, int(round(char_h * 0.38)) | 1)
    kern_v = np.ones(k_v, dtype=np.float32) / float(k_v)
    min_peak_dist = max(14, int(round(char_h * 0.72)))

    strip_peaks: list[list[tuple[float, float, float]]] = []
    for x0 in starts:
        x1 = min(sw, x0 + strip_w)
        x_mid = 0.5 * float(x0 + x1)
        prof = v_energy[:, x0:x1].sum(axis=1)
        if float(prof.max()) <= 0.0:
            strip_peaks.append([])
            continue
        sm = np.convolve(prof, kern_v, mode="same")
        pos_p = sm[sm > 0]
        p_perc = float(np.percentile(pos_p, 35.0)) * 0.35 if pos_p.size else 0.0
        # Keep genuine faint strips in heavily inked columns via bounded relative peak floor
        p_rel = min(float(sm.max()) * 0.09, max(4.5, float(strip_w) * 0.032))
        p_thresh = max(p_perc, p_rel, 0.22)
        pks, props = find_peaks(sm, height=p_thresh, distance=min_peak_dist, prominence=p_thresh * 0.45)
        strip_peaks.append([(x_mid, float(pk), float(hv)) for pk, hv in zip(pks, props["peak_heights"])])

    return starts, strip_w, strip_peaks


def _link_strip_peaks_hungarian(
    starts: list[int],
    strip_w: int,
    sw: int,
    strip_peaks: list[list[tuple[float, float, float]]],
    char_h: float,
) -> list[dict[str, Any]]:
    """Link adjacent strip peaks via Hungarian bipartite matching with slope & curvature smoothing."""
    tracks: list[dict[str, Any]] = []
    max_step_y = max(16.0, char_h * 0.85)

    for s_idx, pks in enumerate(strip_peaks):
        x_mid = 0.5 * float(starts[s_idx] + min(sw, starts[s_idx] + strip_w))
        if not pks:
            continue
        if not tracks:
            for xm, yp, st_v in pks:
                tracks.append(
                    {
                        "pts": [(xm, yp)],
                        "last_s": s_idx,
                        "slope": 0.0,
                        "curvature": 0.0,
                        "strength": st_v,
                    }
                )
            continue

        cand_tracks = [i for i, tr in enumerate(tracks) if (s_idx - tr["last_s"]) <= 2]
        used_p: set[int] = set()
        if cand_tracks:
            cost = np.full((len(cand_tracks), len(pks)), 1e6, dtype=np.float32)
            for ri, ti in enumerate(cand_tracks):
                tr = tracks[ti]
                lx, ly = tr["pts"][-1]
                dx = max(0.0, x_mid - lx)
                quad_shift = float(np.clip(0.5 * tr["curvature"] * dx * dx, -0.25 * char_h, 0.25 * char_h))
                pred_y = ly + tr["slope"] * dx + quad_shift
                gap_strips = s_idx - tr["last_s"]
                tol = max_step_y * (1.0 if gap_strips == 1 else 1.45)
                for ci, (_, yp, _) in enumerate(pks):
                    dy = abs(yp - pred_y)
                    if dy <= tol:
                        # Small slope-continuity tie-breaker against swap-overs on close curved rows
                        implied_slope = (yp - ly) / max(dx, 1.0)
                        slope_pen = 0.08 * char_h * abs(implied_slope - tr["slope"])
                        cost[ri, ci] = dy + slope_pen

            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, ci in zip(row_ind, col_ind):
                if cost[ri, ci] >= 1e5:
                    continue
                tr = tracks[cand_tracks[ri]]
                xm, yp, st_v = pks[ci]
                lx, ly = tr["pts"][-1]
                if xm > lx:
                    raw_slope = float(np.clip((yp - ly) / float(xm - lx), -0.30, 0.30))
                    prev_slope = tr["slope"]
                    new_slope = 0.55 * prev_slope + 0.45 * raw_slope
                    if len(tr["pts"]) >= 2:
                        raw_curv = (new_slope - prev_slope) / float(xm - lx)
                        tr["curvature"] = float(np.clip(0.5 * tr["curvature"] + 0.5 * raw_curv, -2.5e-3, 2.5e-3))
                    tr["slope"] = new_slope
                tr["pts"].append((xm, yp))
                tr["last_s"] = s_idx
                tr["strength"] += st_v
                used_p.add(ci)

        for ci, (xm, yp, st_v) in enumerate(pks):
            if ci not in used_p:
                tracks.append(
                    {
                        "pts": [(xm, yp)],
                        "last_s": s_idx,
                        "slope": 0.0,
                        "curvature": 0.0,
                        "strength": st_v,
                    }
                )
    return tracks


def _track_y_at(tr: dict[str, Any], x_q: float, char_h: float) -> float:
    """Evaluate smoothly interpolated track height with bounded endpoint extrapolation."""
    pts = tr["pts"]
    if len(pts) == 1:
        return float(pts[0][1])
    xs_p = np.asarray([p[0] for p in pts], dtype=np.float32)
    ys_p = np.asarray([p[1] for p in pts], dtype=np.float32)
    if x_q <= float(xs_p[0]):
        s_left = float(np.clip((ys_p[1] - ys_p[0]) / max(float(xs_p[1] - xs_p[0]), 1.0), -0.25, 0.25))
        ext = float(np.clip(s_left * (x_q - float(xs_p[0])), -0.65 * char_h, 0.65 * char_h))
        return float(ys_p[0]) + ext
    if x_q >= float(xs_p[-1]):
        ext = float(np.clip(tr["slope"] * (x_q - float(xs_p[-1])), -0.65 * char_h, 0.65 * char_h))
        return float(ys_p[-1]) + ext
    return float(np.interp(x_q, xs_p, ys_p))


def _split_block_along_tracked_midlines(
    comp_mask: np.ndarray,
    block_soft: np.ndarray,
    bx: int,
    by: int,
    tracks: list[dict[str, Any]],
    strip_w: int,
    char_h: float,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Split tall components straddling >=2 baseline tracks using tracked-midline DP seams."""
    bh, bw = comp_mask.shape
    if bh < max(18, int(round(char_h * 1.45))) or bw < 4 or not tracks:
        return _split_tall_rlsa_block(comp_mask, block_soft, char_h, bx, by)

    fcx = bx + 0.5 * bw
    active: list[tuple[int, float]] = []
    for ti, tr in enumerate(tracks):
        tx_min = tr["pts"][0][0] - strip_w * 0.90
        tx_max = tr["pts"][-1][0] + strip_w * 0.90
        if not (tx_min <= fcx <= tx_max):
            continue
        ty = _track_y_at(tr, fcx, char_h)
        if (by + 0.08 * char_h) <= ty <= (by + bh - 0.08 * char_h):
            active.append((ti, ty))

    if len(active) < 2:
        return _split_tall_rlsa_block(comp_mask, block_soft, char_h, bx, by)

    active.sort(key=lambda item: item[1])
    # Deduplicate tracks closer than min peak separation
    filtered_tracks: list[tuple[int, float]] = [active[0]]
    min_track_sep = max(12.0, char_h * 0.68)
    for ti, ty in active[1:]:
        if (ty - filtered_tracks[-1][1]) >= min_track_sep:
            filtered_tracks.append((ti, ty))

    if len(filtered_tracks) < 2:
        return _split_tall_rlsa_block(comp_mask, block_soft, char_h, bx, by)

    xs_rel = np.arange(bw, dtype=np.float32)
    xs_page = xs_rel + float(bx)
    base_cost = block_soft.astype(np.float32) + np.where(comp_mask > 0, 0.22, 0.0).astype(np.float32)

    seams: list[np.ndarray] = []
    for idx_t in range(len(filtered_tracks) - 1):
        tr_top = tracks[filtered_tracks[idx_t][0]]
        tr_bot = tracks[filtered_tracks[idx_t + 1][0]]
        y_top_col = np.asarray([_track_y_at(tr_top, float(xq), char_h) - by for xq in xs_page], dtype=np.float32)
        y_bot_col = np.asarray([_track_y_at(tr_bot, float(xq), char_h) - by for xq in xs_page], dtype=np.float32)
        mid_col = 0.5 * (y_top_col + y_bot_col)

        y_min = max(2, int(np.floor(float(np.min(mid_col)) - max(5.0, char_h * 0.28))))
        y_max = min(bh - 3, int(np.ceil(float(np.max(mid_col)) + max(5.0, char_h * 0.28))))
        if y_max <= y_min:
            continue

        # Guide DP seam softly along slanted/curved midline between adjacent tracks
        ys_grid = np.arange(bh, dtype=np.float32)[:, None]
        guide_pen = np.abs(ys_grid - mid_col[None, :]) * np.float32(0.055)
        guided_cost = base_cost + guide_pen
        seam = _find_dp_horizontal_seam(guided_cost, y_min, y_max)
        if not seams or int(np.min(seam - seams[-1])) >= max(6, int(round(char_h * 0.35))):
            seams.append(seam)

    if not seams:
        return _split_tall_rlsa_block(comp_mask, block_soft, char_h, bx, by)

    slices: list[tuple[int, int, int, int, np.ndarray]] = []
    col_range = np.arange(bw, dtype=np.int32)
    bounds: list[np.ndarray] = [np.zeros(bw, dtype=np.int32), *seams, np.full(bw, bh, dtype=np.int32)]
    ys_idx = np.arange(bh, dtype=np.int32)[:, None]
    for si in range(len(bounds) - 1):
        top_c = bounds[si][None, :]
        bot_c = bounds[si + 1][None, :]
        band_mask = np.where((ys_idx >= top_c) & (ys_idx < bot_c), comp_mask, 0).astype(np.uint8)
        if int(band_mask.sum()) < 4:
            continue
        ys_nz, xs_nz = np.nonzero(band_mask)
        rx0, ry0 = int(xs_nz.min()), int(ys_nz.min())
        rx1, ry1 = int(xs_nz.max()) + 1, int(ys_nz.max()) + 1
        slices.append((bx + rx0, by + ry0, rx1 - rx0, ry1 - ry0, band_mask[ry0:ry1, rx0:rx1]))
    _ = col_range
    return slices if slices else _split_tall_rlsa_block(comp_mask, block_soft, char_h, bx, by)


def _group_unassigned_fragments(
    unassigned: list[tuple[int, int, int, int, np.ndarray]],
    sw: int,
    char_h: float,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Group isolated word/date/character fragments not matched to multi-strip tracks."""
    if not unassigned:
        return []

    ordered = sorted(unassigned, key=lambda it: (it[0], it[1]))
    groups: list[dict[str, Any]] = []
    max_gap = max(char_h * 4.2, min(float(sw) * 0.18, char_h * 6.0))
    band_tol = max(12.0, char_h * 0.62)

    for fx, fy, fw, fh, fm in ordered:
        fcy = fy + 0.5 * fh
        best_i = -1
        best_sc = float("inf")
        for idx, grp in enumerate(groups):
            h_gap = max(0, fx - grp["x1"], grp["x0"] - (fx + fw))
            if h_gap > max_gap:
                continue
            dy = abs(fcy - grp["right_yc"])
            if dy <= band_tol:
                sc = float(h_gap) + 1.8 * dy
                if sc < best_sc:
                    best_sc = sc
                    best_i = idx
        if best_i >= 0:
            grp = groups[best_i]
            grp["members"].append((fx, fy, fw, fh, fm))
            grp["x0"] = min(grp["x0"], fx)
            grp["x1"] = max(grp["x1"], fx + fw)
            grp["y0"] = min(grp["y0"], fy)
            grp["y1"] = max(grp["y1"], fy + fh)
            if (fx + fw) >= grp["right_x1"]:
                grp["right_x1"] = fx + fw
                grp["right_yc"] = fcy
        else:
            groups.append(
                {
                    "x0": fx,
                    "y0": fy,
                    "x1": fx + fw,
                    "y1": fy + fh,
                    "right_x1": fx + fw,
                    "right_yc": fcy,
                    "members": [(fx, fy, fw, fh, fm)],
                }
            )

    out: list[tuple[int, int, int, int, np.ndarray]] = []
    for grp in groups:
        lx0, ly0, lx1, ly1 = grp["x0"], grp["y0"], grp["x1"], grp["y1"]
        lw, lh = max(1, lx1 - lx0), max(1, ly1 - ly0)
        cm = np.zeros((lh, lw), dtype=np.uint8)
        for mx, my, mw, mh, mm in grp["members"]:
            cm[my - ly0 : my - ly0 + mh, mx - lx0 : mx - lx0 + mw] = np.maximum(
                cm[my - ly0 : my - ly0 + mh, mx - lx0 : mx - lx0 + mw], mm
            )
        out.append((lx0, ly0, lw, lh, cm))
    return out


def segment_page_into_lines_b(
    source: Any,
    *,
    filename: str | None = None,
    max_lines: int = 40,
) -> ExperimentalPageSegmentationResult:
    """Segment a handwritten page using Experimental Approach B (vertical-stroke strip tracking)."""
    t0 = time.perf_counter()
    gray = load_grayscale_preserving_alpha(source, filename=filename)
    orig_h, orig_w = gray.shape

    fg_soft, polarity = normalize_illumination_and_polarity(gray)
    if float(fg_soft.max()) <= 0.0:
        return ExperimentalPageSegmentationResult(
            lines=(),
            image_size_wh=(orig_w, orig_h),
            polarity=polarity,
            is_blank=True,
            blank_reason="Blank page image.",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    fg_mask = extract_foreground_mask_v22(fg_soft)
    if int(fg_mask.sum()) < 8:
        return ExperimentalPageSegmentationResult(
            lines=(),
            image_size_wh=(orig_w, orig_h),
            polarity=polarity,
            is_blank=True,
            blank_reason="Foreground ink below segmentation threshold.",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    fg_s, fg_m, seg_soft, layout_mask, _ = _clean_page_artifacts_b(gray, fg_soft, fg_mask, polarity)
    sh, sw = layout_mask.shape
    char_h = _estimate_typical_char_height(layout_mask)

    # Single-line compact strip guard: do not fragment crisp isolated single lines or single characters
    ys_all, _ = np.nonzero(layout_mask)
    if ys_all.size > 0:
        span_y = int(ys_all.max() - ys_all.min() + 1)
        if sh <= max(140, int(round(char_h * 2.1))) and span_y <= max(36, int(round(char_h * 1.65))):
            single = normalize_v22_strip(fg_s, fg_m, polarity=polarity)
            if not single.is_blank and single.tensor_chw is not None and single.content_bbox is not None:
                return ExperimentalPageSegmentationResult(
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
                    total_detected_lines=1,
                    max_lines_limit=max_lines,
                )

    # D. Directional vertical-stroke energy suppresses residual horizontal rules while boosting glyph stems
    gx = np.abs(cv2.Sobel(seg_soft, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(seg_soft, cv2.CV_32F, 0, 1, ksize=3))
    v_energy = np.where(layout_mask > 0, np.clip(gx - 0.30 * gy + 0.38 * seg_soft, 0.0, 2.0), 0.0).astype(np.float32)

    # E & F & G. Overlapping strip projection peaks + Hungarian baseline tracking with slope/curvature smoothing
    starts, strip_w, strip_peaks = _detect_strip_peaks(v_energy, sw=sw, char_h=char_h)
    tracks = _link_strip_peaks_hungarian(starts=starts, strip_w=strip_w, sw=sw, strip_peaks=strip_peaks, char_h=char_h)

    # Gentle intra-word close bridge keeps spaced glyphs connected while preserving inter-column gutters
    w_bridge = max(8, min(max(12, sw // 18), int(round(char_h * 0.72))))
    bridged = cv2.morphologyEx(layout_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (w_bridge, 1)))
    num_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

    # J. Split vertically touching/crossing multi-baseline CCs using tracked-midline DP seams
    word_frags: list[tuple[int, int, int, int, np.ndarray]] = []
    min_cc_ink = 4 if num_cc <= 4 else max(5, int(round(char_h * 0.30)))
    for lbl in range(1, num_cc):
        bx = int(stats_val := cc_stats[lbl, cv2.CC_STAT_LEFT])
        _ = stats_val
        by = int(cc_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
        cm = np.where(cc_lbl[by : by + bh, bx : bx + bw] == lbl, layout_mask[by : by + bh, bx : bx + bw], 0).astype(
            np.uint8
        )
        fg_c = int(cm.sum())
        if fg_c < min_cc_ink:
            sub_peak = float(seg_soft[by : by + bh, bx : bx + bw].max()) if (bw > 0 and bh > 0) else 0.0
            if fg_c < 3 or sub_peak < 0.30:
                continue
        bs = np.where(cm > 0, seg_soft[by : by + bh, bx : bx + bw], 0.0).astype(np.float32)
        word_frags.extend(_split_block_along_tracked_midlines(cm, bs, bx, by, tracks, strip_w, char_h))

    # H. Word-to-line grouping onto curved/slanted tracks
    track_members: dict[int, list[tuple[int, int, int, int, np.ndarray]]] = {i: [] for i in range(len(tracks))}
    unassigned: list[tuple[int, int, int, int, np.ndarray]] = []
    max_assign_dist = max(18.0, char_h * 0.92)

    for fx, fy, fw, fh, fm in word_frags:
        sub_s = np.where(fm > 0, seg_soft[fy : fy + fh, fx : fx + fw], 0.0).astype(np.float32)
        if _is_non_text_rule_strip(sub_s, fm, char_h, is_assembled_line=False):
            continue

        fcx = fx + 0.5 * fw
        fcy = fy + 0.5 * fh
        is_small = int(fm.sum()) < max(24, int(round(char_h * 0.45 * char_h))) and fh < char_h * 0.75
        best_t = -1
        best_d = float("inf")
        for ti, tr in enumerate(tracks):
            tx_min = tr["pts"][0][0] - strip_w * 0.85
            tx_max = tr["pts"][-1][0] + strip_w * 0.85
            if not (tx_min <= fcx <= tx_max):
                continue
            ty = _track_y_at(tr, fcx, char_h)
            d = abs(fcy - ty)
            tol = max_assign_dist * (1.15 if is_small else 1.0)
            if d <= tol and d < best_d:
                best_d = d
                best_t = ti

        if best_t >= 0:
            track_members[best_t].append((fx, fy, fw, fh, fm))
        else:
            unassigned.append((fx, fy, fw, fh, fm))

    # I. Detect page-wide vertical column gutters across multiple tracks before assembling line boxes
    row_gap_intervals: list[tuple[int, int]] = []
    min_corridor_w = max(float(char_h) * 1.9, float(sw) * 0.085)
    for members in track_members.values():
        if len(members) < 2:
            continue
        m_sorted = sorted(members, key=lambda m: m[0])
        run_x1 = m_sorted[0][0] + m_sorted[0][2]
        for m in m_sorted[1:]:
            if m[0] - run_x1 >= min_corridor_w:
                row_gap_intervals.append((run_x1, m[0]))
            run_x1 = max(run_x1, m[0] + m[2])

    column_gutters: list[tuple[int, int]] = []
    if len(row_gap_intervals) >= 2:
        # Pairwise intersection of wide row gaps reveals true shared column gutters across >=2 lines
        for idx1, (a0, a1) in enumerate(row_gap_intervals):
            overlap_count = 1
            c0, c1 = a0, a1
            for idx2, (b0, b1) in enumerate(row_gap_intervals):
                if idx1 == idx2:
                    continue
                i0, i1 = max(c0, b0), min(c1, b1)
                if (i1 - i0) >= min_corridor_w:
                    overlap_count += 1
                    c0, c1 = i0, i1
            if overlap_count >= 2:
                # Verify central corridor holds minimal vertical ink before splitting tracks
                corridor_mask = layout_mask[:, max(0, c0 + 2) : min(sw, c1 - 2)]
                occ = float(corridor_mask.mean()) if corridor_mask.size > 0 else 1.0
                if occ <= 0.015:
                    column_gutters.append((c0, c1))

    # Assemble track lines with explicit column-gutter & corridor protection
    raw_lines: list[tuple[int, int, int, int, np.ndarray]] = []
    gutter_gap = max(float(sw) * 0.21, char_h * 6.0)
    for members in track_members.values():
        if not members:
            continue
        members.sort(key=lambda m: m[0])
        sub_groups: list[list[tuple[int, int, int, int, np.ndarray]]] = [[members[0]]]
        for m in members[1:]:
            prev_x1 = max(it[0] + it[2] for it in sub_groups[-1])
            gap_now = m[0] - prev_x1
            crosses_corridor = any(
                (prev_x1 <= g1 and m[0] >= g0 and min(m[0], g1) - max(prev_x1, g0) >= min_corridor_w * 0.75)
                for g0, g1 in column_gutters
            )
            if gap_now > gutter_gap or crosses_corridor:
                sub_groups.append([m])
            else:
                sub_groups[-1].append(m)
        for grp in sub_groups:
            lx0 = min(it[0] for it in grp)
            ly0 = min(it[1] for it in grp)
            lx1 = max(it[0] + it[2] for it in grp)
            ly1 = max(it[1] + it[3] for it in grp)
            lw, lh = max(1, lx1 - lx0), max(1, ly1 - ly0)
            cm = np.zeros((lh, lw), dtype=np.uint8)
            for mx, my, mw, mh, mm in grp:
                cm[my - ly0 : my - ly0 + mh, mx - lx0 : mx - lx0 + mw] = np.maximum(
                    cm[my - ly0 : my - ly0 + mh, mx - lx0 : mx - lx0 + mw], mm
                )
            raw_lines.append((lx0, ly0, lw, lh, cm))

    # Preserve short dates, single characters, and faint lines not captured by multi-strip peaks
    for ux, uy, uw, uh, um in _group_unassigned_fragments(unassigned, sw=sw, char_h=char_h):
        ink_u = int(um.sum())
        has_glyph_height = uh >= max(8, int(round(char_h * 0.42)))
        if ink_u >= max(12, int(round(char_h * 0.50))) and has_glyph_height:
            sub_u_soft = np.where(um > 0, seg_soft[uy : uy + uh, ux : ux + uw], 0.0).astype(np.float32)
            ugx = float(np.abs(cv2.Sobel(sub_u_soft, cv2.CV_32F, 1, 0, ksize=3))[um > 0].mean())
            ugy = float(np.abs(cv2.Sobel(sub_u_soft, cv2.CV_32F, 0, 1, ksize=3))[um > 0].mean())
            # Reject flat horizontal underline/rule fragments detached from tracks when page already has strong tracks
            if len(tracks) >= 3 and uw > char_h * 2.5 and ugx < 0.42 * max(ugy, 1e-4):
                continue
            raw_lines.append((ux, uy, uw, uh, um))

    if not raw_lines:
        single = normalize_v22_strip(fg_s, fg_m, polarity=polarity)
        if single.is_blank or single.tensor_chw is None or single.content_bbox is None:
            return ExperimentalPageSegmentationResult(
                lines=(),
                image_size_wh=(orig_w, orig_h),
                polarity=polarity,
                is_blank=True,
                blank_reason=single.blank_reason or "No valid handwritten lines detected.",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return ExperimentalPageSegmentationResult(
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
            total_detected_lines=1,
            max_lines_limit=max_lines,
        )

    # Prune tiny unattached noise specks & isolated residual rule/spine fragments outside text bands
    if len(raw_lines) > 1:
        line_inks = [int(it[4].sum()) for it in raw_lines]
        # Use 75th percentile so sparse pages with several edge specks do not collapse the ink baseline
        ref_ink = float(np.percentile(np.asarray(line_inks, dtype=np.float32), 75.0))
        min_keep_ink = max(24, int(round(char_h * 1.45)), int(round(ref_ink * 0.085)))
        filtered: list[tuple[int, int, int, int, np.ndarray]] = []
        for lx, ly, lw, lh, lm in raw_lines:
            sub_s = np.where(lm > 0, seg_soft[ly : ly + lh, lx : lx + lw], 0.0).astype(np.float32)
            if _is_non_text_rule_strip(sub_s, lm, char_h, is_assembled_line=True):
                continue
            ink_val = int(lm.sum())
            # Reject narrow spine/notch fragments clinging tightly to outer page rims
            in_outer_margin_tick = (
                ((lx + lw) <= int(sw * 0.095) or lx >= int(sw * 0.895))
                and lw <= int(sw * 0.11)
            )
            near_extreme_rim = (lx <= int(sw * 0.04)) or ((lx + lw) >= int(sw * 0.96)) or in_outer_margin_tick
            is_single_glyph = (
                not near_extreme_rim
                and lh >= max(12, int(round(char_h * 0.48)))
                and lw <= max(36, int(round(char_h * 2.2)))
                and ink_val >= max(14, int(round(char_h * 0.55)))
                and float(sub_s.max()) >= 0.27
            )
            if (ink_val >= min_keep_ink and not in_outer_margin_tick) or is_single_glyph:
                filtered.append((lx, ly, lw, lh, lm))
        if filtered:
            raw_lines = filtered

    ordered_all = _sort_lines_reading_order(raw_lines, page_w=sw, char_h=char_h)
    total_candidates = len(ordered_all)
    was_truncated = total_candidates > max_lines
    ordered_lines = ordered_all[:max_lines] if was_truncated else ordered_all
    trunc_warning = (
        f"Detected {total_candidates} handwritten line regions, exceeding the maximum limit of "
        f"{max_lines}; {total_candidates - max_lines} trailing line(s) were truncated."
        if was_truncated
        else None
    )

    regions: list[SegmentedLineRegion] = []
    inv_scale_x = float(orig_w) / float(sw)
    inv_scale_y = float(orig_h) / float(sh)

    for lx, ly, lw, lh, lm, band_id in ordered_lines:
        ox0 = max(0, int(np.floor(lx * inv_scale_x)) - 2)
        oy0 = max(0, int(np.floor(ly * inv_scale_y)) - 2)
        ox1 = min(orig_w, int(np.ceil((lx + lw) * inv_scale_x)) + 2)
        oy1 = min(orig_h, int(np.ceil((ly + lh) * inv_scale_y)) + 2)

        sub_soft = fg_s[oy0:oy1, ox0:ox1].copy()
        sub_mask = fg_m[oy0:oy1, ox0:ox1].copy()
        sub_h, sub_w = sub_soft.shape
        if len(ordered_lines) > 1 and sub_h >= 2 and sub_w >= 2:
            full_lm = cv2.resize(lm, (sub_w, sub_h), interpolation=cv2.INTER_NEAREST)
            owner_zone = cv2.dilate(full_lm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)))
            mm = np.where(owner_zone > 0, sub_mask, 0).astype(np.uint8)
            if int(mm.sum()) >= 4:
                sub_mask = mm
                sub_soft = np.where(owner_zone > 0, sub_soft, 0.0).astype(np.float32)

        strip = normalize_v22_strip(sub_soft, sub_mask, polarity=polarity, apply_deskew=True)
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
        return ExperimentalPageSegmentationResult(
            lines=(),
            image_size_wh=(orig_w, orig_h),
            polarity=polarity,
            is_blank=True,
            blank_reason="No valid handwritten text lines remained after Approach B segmentation.",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            was_truncated=was_truncated,
            total_detected_lines=total_candidates,
            max_lines_limit=max_lines,
            truncation_warning=trunc_warning,
        )

    return ExperimentalPageSegmentationResult(
        lines=tuple(regions),
        image_size_wh=(orig_w, orig_h),
        polarity=polarity,
        is_blank=False,
        blank_reason=None,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        was_truncated=was_truncated,
        total_detected_lines=total_candidates,
        max_lines_limit=max_lines,
        truncation_warning=trunc_warning,
    )
