"""Tests for lexicon-free CTC decoding, alignment spans, calibration, and uncertainty gates."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from alphavision.inference.sequence_predictor import (
    AlphaVisionSequencePredictor,
    CRNNCalibrationThresholds,
    decode_ctc_greedy_with_spans,
    decode_ctc_prefix_beam_search,
    forced_align_ctc_spans,
)
from alphavision.models.crnn import AlphaVisionCRNN
from alphavision.preprocessing._base import InvalidImageError
from alphavision.sequence_config import (
    CHAR_TO_CTC_INDEX,
    CTC_BLANK_INDEX,
    CTC_INDEX_TO_CHAR,
    SEQ_CNN_STRIDE,
    SEQ_NUM_CLASSES,
)


def _make_logits_for_frame_pattern(
    frame_tokens: list[tuple[int, float]],
    noise_logit: float = -8.0,
) -> torch.Tensor:
    """Create deterministic (T, 1, 54) logits emitting specific token indices."""
    t_steps = len(frame_tokens)
    logits = torch.full((t_steps, 1, SEQ_NUM_CLASSES), noise_logit, dtype=torch.float32)
    for t, (tok, score) in enumerate(frame_tokens):
        logits[t, 0, tok] = score
    return logits


class _FixedLogitCRNN(nn.Module):
    """Lightweight stub implementing AlphaVisionCRNN's inference interface for unit tests."""

    def __init__(self, fixed_logits: torch.Tensor) -> None:
        super().__init__()
        self.fixed_logits = fixed_logits

    def output_steps(self, width: int) -> int:
        return max(1, int(width) // SEQ_CNN_STRIDE)

    def forward_with_features(
        self,
        x: torch.Tensor,
        valid_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_steps = min(int(self.fixed_logits.shape[0]), self.output_steps(int(x.shape[-1])))
        logits = self.fixed_logits[:t_steps]
        return logits, torch.zeros((t_steps, x.shape[0], 256), dtype=torch.float32)


def test_lexicon_free_ctc_decoding_arbitrary_strings_and_repeats() -> None:
    targets = ["QXMPZ", "aBcDe", "lloo", "rnvv", "xQzPm", "hi world"]
    for text in targets:
        pattern: list[tuple[int, float]] = [(CTC_BLANK_INDEX, 6.0)]
        for ch in text:
            idx = CHAR_TO_CTC_INDEX[ch]
            pattern.append((idx, 7.0))
            pattern.append((idx, 6.5))
            pattern.append((CTC_BLANK_INDEX, 6.0))

        logits = _make_logits_for_frame_pattern(pattern)
        probs = torch.softmax(logits[:, 0, :], dim=-1).numpy()
        log_probs = torch.log_softmax(logits[:, 0, :], dim=-1).numpy()

        g_ids, g_spans = decode_ctc_greedy_with_spans(probs)
        b_ids, _ = decode_ctc_prefix_beam_search(log_probs, beam_width=6)

        assert "".join(CTC_INDEX_TO_CHAR[i] for i in g_ids) == text
        assert "".join(CTC_INDEX_TO_CHAR[i] for i in b_ids) == text
        assert len(g_spans) == len(text)
        aligned = forced_align_ctc_spans(log_probs, b_ids)
        assert [tok for tok, _, _ in aligned] == b_ids
        for (_, t0, t1), expected_tok in zip(aligned, b_ids):
            assert t1 >= t0
            assert np.argmax(probs[t0 : t1 + 1], axis=1).tolist()[0] == expected_tok


def test_prefix_beam_search_and_temperature_calibration() -> None:
    # Build frame log-probs where "ll" wins via summed blank paths vs single argmax frame
    t_steps = 5
    probs = np.full((t_steps, SEQ_NUM_CLASSES), 1e-4, dtype=np.float64)
    l_idx = CHAR_TO_CTC_INDEX["l"]

    # Greedy picks [l, l, l, l, _] -> "l", whereas summing blank-separated paths gives P("ll") > P("l")
    probs[0, l_idx] = 0.85
    probs[1, CTC_BLANK_INDEX] = 0.45
    probs[1, l_idx] = 0.48
    probs[2, CTC_BLANK_INDEX] = 0.45
    probs[2, l_idx] = 0.48
    probs[3, l_idx] = 0.88
    probs[3, CTC_BLANK_INDEX] = 0.05
    probs[4, CTC_BLANK_INDEX] = 0.92
    probs = probs / probs.sum(axis=1, keepdims=True)

    g_ids, _ = decode_ctc_greedy_with_spans(probs)
    b_ids, _ = decode_ctc_prefix_beam_search(np.log(probs), beam_width=6)
    assert "".join(CTC_INDEX_TO_CHAR[i] for i in g_ids) == "l"
    assert "".join(CTC_INDEX_TO_CHAR[i] for i in b_ids) == "ll"

    # Verify temperature scaling reduces confidence monotonically as T increases
    pattern = [
        (CTC_BLANK_INDEX, 5.0),
        (CHAR_TO_CTC_INDEX["Q"], 5.0),
        (CTC_BLANK_INDEX, 5.0),
        (CHAR_TO_CTC_INDEX["X"], 4.0),
        (CTC_BLANK_INDEX, 5.0),
    ]
    # Add realistic competitor on 'X' frame
    fixed_logits = _make_logits_for_frame_pattern(pattern, noise_logit=-4.0)
    fixed_logits[3, 0, CHAR_TO_CTC_INDEX["K"]] = 2.5

    stub = _FixedLogitCRNN(fixed_logits)
    tensor = torch.zeros((1, 48, len(pattern) * SEQ_CNN_STRIDE), dtype=torch.float32)

    pred_sharp = AlphaVisionSequencePredictor(
        model=stub,  # type: ignore[arg-type]
        thresholds=CRNNCalibrationThresholds(temperature=0.8),
        decode_mode="beam_search",
    ).predict_tensor(tensor, valid_steps=len(pattern))
    pred_soft = AlphaVisionSequencePredictor(
        model=stub,  # type: ignore[arg-type]
        thresholds=CRNNCalibrationThresholds(temperature=2.5),
        decode_mode="beam_search",
    ).predict_tensor(tensor, valid_steps=len(pattern))

    assert pred_sharp.predicted_text == "QX"
    assert pred_soft.predicted_text == "QX"
    assert pred_sharp.sequence_confidence > pred_soft.sequence_confidence
    assert len(pred_sharp.characters) == 2
    assert pred_sharp.characters[1].top_alternatives[0].char == "X"
    assert any(alt.char == "K" for alt in pred_sharp.characters[1].top_alternatives)


def test_sequence_predictor_missing_artifacts_and_rejections(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        AlphaVisionSequencePredictor.from_artifacts(
            checkpoint_path=tmp_path / "missing.pt",
            calibration_path=tmp_path / "missing.json",
        )

    model = AlphaVisionCRNN()
    predictor = AlphaVisionSequencePredictor(
        model=model,
        thresholds=CRNNCalibrationThresholds(
            temperature=1.0,
            min_sequence_confidence=0.95,
            min_char_confidence=0.95,
            max_active_entropy=0.10,
            max_logit_energy=-10.0,
        ),
    )

    # 1. Invalid image
    with pytest.raises(InvalidImageError):
        predictor.predict(b"not an image")

    # 2. Blank canvas
    blank = Image.new("RGB", (512, 160), color=(255, 255, 255))
    blank_res = predictor.predict(blank)
    assert blank_res.status == "blank"
    assert blank_res.is_uncertain is True
    assert blank_res.predicted_text == ""

    # 3. Multiline canvas rejection
    multi = Image.new("RGB", (480, 240), color=(255, 255, 255))
    draw = ImageDraw.Draw(multi)
    draw.text((40, 20), "hello", fill=(0, 0, 0))
    draw.text((40, 150), "world", fill=(0, 0, 0))
    multi_res = predictor.predict(multi)
    assert multi_res.status == "rejected_layout"
    assert multi_res.is_uncertain is True

    # 4. Model-level uncertainty gates on synthetic OOD logits
    low_logits = torch.full((24, 1, SEQ_NUM_CLASSES), 0.1, dtype=torch.float32)
    low_logits[4, 0, CHAR_TO_CTC_INDEX["A"]] = 1.2
    ood_predictor = AlphaVisionSequencePredictor(
        model=_FixedLogitCRNN(low_logits),  # type: ignore[arg-type]
        thresholds=CRNNCalibrationThresholds(
            min_sequence_confidence=0.70,
            min_char_confidence=0.60,
            max_active_entropy=0.45,
            max_logit_energy=-6.0,
        ),
        decode_mode="greedy",
    )
    valid_strip = torch.zeros((1, 48, 24 * SEQ_CNN_STRIDE), dtype=torch.float32)
    ood_res = ood_predictor.predict_tensor(valid_strip, valid_steps=24)
    assert ood_res.status == "uncertain"
    assert ood_res.is_uncertain is True
    assert ood_res.uncertainty_reasons
