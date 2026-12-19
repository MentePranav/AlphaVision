"""Targeted unit tests for AlphaVision 2.1 sequence preprocessing upgrades."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from alphavision.preprocessing.sequence import preprocess_sequence_image
from alphavision.sequence_config import V20_PREPROCESS_PROFILE, V21_PREPROCESS_PROFILE


def test_v21_horizontal_expansion_and_v20_preservation() -> None:
    arr = np.full((120, 320), 255, dtype=np.uint8)
    cv2.putText(arr, "HELLO", (28, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 12, 4, cv2.LINE_AA)
    img = Image.fromarray(arr, mode="L").convert("RGB")

    res_v20 = preprocess_sequence_image(img, profile=V20_PREPROCESS_PROFILE)
    res_v21 = preprocess_sequence_image(img, profile=V21_PREPROCESS_PROFILE)

    assert res_v20.is_valid and not res_v20.is_blank and res_v20.diagnostics is not None
    assert res_v21.is_valid and not res_v21.is_blank and res_v21.diagnostics is not None

    # Default call matches v20 byte-for-byte
    res_def = preprocess_sequence_image(img)
    assert np.array_equal(res_def.normalized_strip, res_v20.normalized_strip)

    # v21 expands content width by ~1.25x while keeping H=48 and max_width <= 640
    assert res_v21.normalized_strip.shape[0] == 48
    assert res_v21.normalized_strip.shape[1] <= 640
    assert res_v21.diagnostics.valid_width > res_v20.diagnostics.valid_width
    ratio = (res_v21.diagnostics.valid_width - 16) / max(1, res_v20.diagnostics.valid_width - 16)
    assert 1.15 <= ratio <= 1.35


def test_v21_preserves_faint_t_crossbar_without_noise_or_merging() -> None:
    # Thick vertical stems + very faint 1px detached crossbar + light paper grain + separated 'l l'
    rng = np.random.default_rng(123)
    arr = np.clip(250 - rng.integers(0, 6, size=(240, 840)), 0, 255).astype(np.uint8)

    # First glyph: 'a' at x=120
    cv2.ellipse(arr, (120, 148), (18, 25), 0, 0, 360, 15, 10)
    cv2.line(arr, (138, 125), (138, 175), 15, 10)
    # Second glyph: 't' at x=210 with thick stem (10px, dark=15) and very thin faint crossbar (1px, gray=125)
    cv2.line(arr, (210, 68), (210, 175), 15, 10)
    cv2.line(arr, (210, 175), (228, 173), 15, 8)
    cv2.line(arr, (186, 100), (236, 98), 125, 1)
    # Separated letters 'l' 'l' with clear gap (no merging!)
    cv2.line(arr, (320, 70), (320, 175), 15, 10)
    cv2.line(arr, (365, 70), (365, 175), 15, 10)

    img = Image.fromarray(arr, mode="L").convert("RGB")
    res_v20 = preprocess_sequence_image(img, profile="v20")
    res_v21 = preprocess_sequence_image(img, profile="v21")

    assert res_v21.diagnostics is not None and res_v20.diagnostics is not None
    cross_roi_v21 = res_v21.diagnostics.binary_mask[94:104, 186:236]
    # Dual-threshold preserves horizontal crossbar ink inside binary_mask
    assert np.count_nonzero(cross_roi_v21) >= 25
    # Verify background outside stroke neighborhood does not flood with grain noise
    bg_noise_roi = res_v21.diagnostics.binary_mask[0:40, 500:800]
    assert np.count_nonzero(bg_noise_roi) == 0
    # Verify 'l' and 'l' remain distinct separated foreground strokes (never bridged)
    gap_between_ls = res_v21.diagnostics.binary_mask[70:175, 336:350]
    assert np.count_nonzero(gap_between_ls) == 0


def test_v21_suppresses_border_rule_line_and_supports_640_width() -> None:
    arr = np.full((120, 900), 250, dtype=np.uint8)
    # Bottom ruled notebook line touching lower crop edge
    cv2.line(arr, (0, 117), (899, 117), 40, 2)
    cv2.putText(arr, "Ose office random test", (24, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 12, 3, cv2.LINE_AA)
    img = Image.fromarray(arr, mode="L").convert("RGB")

    res_v21 = preprocess_sequence_image(img, profile="v21")
    assert res_v21.is_valid and not res_v21.is_blank
    assert res_v21.normalized_strip is not None
    assert 48 == res_v21.normalized_strip.shape[0]
    assert res_v21.normalized_strip.shape[1] <= 640
    # Ensure bottom ruled line did not drag bottom border ink across the entire width
    assert np.count_nonzero(res_v21.diagnostics.binary_mask[116:119, 600:880]) == 0
