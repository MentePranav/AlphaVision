"""Tests for AlphaVision 2.0 CTC vocabulary and sequence preprocessing."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from alphavision.preprocessing.pipeline import InvalidImageError
from alphavision.preprocessing.sequence import preprocess_sequence_image
from alphavision.sequence_config import (
    CTC_BLANK_INDEX,
    CTC_VOCAB,
    SEQ_CNN_STRIDE,
    SEQ_IMAGE_HEIGHT,
    SEQ_MAX_WIDTH,
    SEQ_MIN_WIDTH,
    SEQ_NUM_CLASSES,
    decode_ctc_indices,
    encode_sequence_text,
    is_valid_sequence_text,
)


def test_ctc_vocabulary_encoding_and_decoding() -> None:
    assert SEQ_NUM_CLASSES == 54
    assert CTC_VOCAB[CTC_BLANK_INDEX] == "<blank>"
    assert is_valid_sequence_text("QXMPZ")
    assert is_valid_sequence_text("aBcDe xQzPm")
    assert not is_valid_sequence_text("")
    assert not is_valid_sequence_text("   ")
    assert not is_valid_sequence_text("abc123")

    # Repeated letters must be preserved when separated by <blank>
    encoded = encode_sequence_text("lloo")
    assert len(encoded) == 4
    l_id, o_id = encoded[0], encoded[2]
    raw_frames = [0, l_id, l_id, 0, l_id, 0, o_id, 0, o_id, o_id, 0]
    assert decode_ctc_indices(raw_frames) == "lloo"

    # Mixed case + spaces round-trip cleanly without dictionary constraint
    phrase = "aBcDe xQzPm"
    enc_phrase = encode_sequence_text(phrase)
    # Interleave blanks between identical adjacent chars if any
    assert decode_ctc_indices(enc_phrase) == phrase

    with pytest.raises(ValueError):
        encode_sequence_text("abc!")


def test_sequence_preprocessing_handles_multi_char_and_spaces() -> None:
    canvas = np.full((240, 840), 255, dtype=np.uint8)
    cv2.putText(canvas, "aBcDe xQzPm", (40, 145), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 0, thickness=4)

    res = preprocess_sequence_image(canvas)
    assert res.is_valid is True
    assert res.is_blank is False
    assert res.tensor is not None
    assert res.normalized_strip is not None
    assert res.tensor.shape[0] == 1
    assert res.tensor.shape[1] == SEQ_IMAGE_HEIGHT
    w = int(res.tensor.shape[2])
    assert SEQ_MIN_WIDTH <= w <= SEQ_MAX_WIDTH
    assert w % SEQ_CNN_STRIDE == 0
    assert res.valid_steps > 0
    assert res.diagnostics is not None
    assert res.diagnostics.polarity == "dark_on_light"
    assert res.diagnostics.is_multiline is False
    assert res.diagnostics.excessive_clutter is False


def test_sequence_preprocessing_preserves_i_dots_and_thin_strokes() -> None:
    # Draw wide connected cursive-like bar + small 'i' dot inside band
    canvas = np.full((240, 720), 255, dtype=np.uint8)
    cv2.line(canvas, (80, 140), (500, 140), color=0, thickness=2)
    cv2.line(canvas, (530, 95), (530, 165), color=0, thickness=2)
    cv2.circle(canvas, (530, 75), radius=3, color=0, thickness=-1)

    res = preprocess_sequence_image(canvas)
    assert not res.is_blank
    assert res.diagnostics is not None
    assert res.diagnostics.component_count == 3
    assert res.diagnostics.is_multiline is False

    # High-res 1px thin stroke sequence triggers adaptive thickening when scaled to H=48
    tall_thin = np.full((320, 840), 255, dtype=np.uint8)
    cv2.line(tall_thin, (100, 60), (100, 260), color=0, thickness=1)
    cv2.line(tall_thin, (140, 60), (220, 260), color=0, thickness=1)
    res_thin = preprocess_sequence_image(tall_thin)
    assert not res_thin.is_blank
    assert res_thin.diagnostics is not None
    assert res_thin.diagnostics.stroke_thickened is True
    assert float(res_thin.normalized_strip.max()) > 200.0


def test_sequence_preprocessing_polarity_rgba_and_multiline() -> None:
    # Light-on-dark sequence
    lod = np.full((160, 480), 20, dtype=np.uint8)
    cv2.putText(lod, "QXMPZ", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 235, thickness=5)
    res_lod = preprocess_sequence_image(lod)
    assert not res_lod.is_blank
    assert res_lod.diagnostics is not None
    assert res_lod.diagnostics.polarity == "light_on_dark"
    assert float(res_lod.normalized_strip.max()) > 200.0

    # Transparent RGBA PNG with white ink
    rgba = np.zeros((160, 480, 4), dtype=np.uint8)
    mask = lod > 128
    rgba[mask, :3] = 255
    rgba[mask, 3] = 255
    res_rgba = preprocess_sequence_image(Image.fromarray(rgba, mode="RGBA"))
    assert not res_rgba.is_blank
    assert float(res_rgba.normalized_strip.max()) > 200.0

    # Multi-line text should be flagged cleanly
    multiline = np.full((220, 420), 255, dtype=np.uint8)
    cv2.putText(multiline, "LINEONE", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, thickness=4)
    cv2.putText(multiline, "LINETWO", (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, thickness=4)
    res_ml = preprocess_sequence_image(multiline)
    assert not res_ml.is_blank
    assert res_ml.diagnostics is not None
    assert res_ml.diagnostics.is_multiline is True


def test_sequence_preprocessing_blank_and_invalid() -> None:
    for blank in (
        np.full((240, 840), 255, dtype=np.uint8),
        np.zeros((240, 840), dtype=np.uint8),
        Image.new("RGBA", (240, 840), (0, 0, 0, 0)),
    ):
        res = preprocess_sequence_image(blank)
        assert res.is_blank is True
        assert res.tensor is None

    with pytest.raises(InvalidImageError):
        preprocess_sequence_image(b"invalid-bytes")
