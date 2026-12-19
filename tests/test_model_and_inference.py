"""Tests for CNN architecture, model loading, calibrated prediction, and uncertainty rejection."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from alphavision.config import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CHECKPOINT_PATH,
    LETTERS,
    NUM_CLASSES,
)
from alphavision.inference.predictor import AlphaVisionPredictor
from alphavision.models.cnn import AlphaVisionCNN
from alphavision.preprocessing.pipeline import InvalidImageError
from tests.helpers import array_to_png_bytes, render_test_letter


def test_cnn_forward_shapes() -> None:
    model = AlphaVisionCNN(num_classes=NUM_CLASSES, base_channels=24)
    x = torch.randn(4, 1, 28, 28)
    logits, feats = model.forward_with_features(x)
    assert tuple(logits.shape) == (4, NUM_CLASSES)
    assert tuple(feats.shape) == (4, model.embedding_dim)
    assert tuple(model(x).shape) == (4, NUM_CLASSES)


def test_missing_artifacts_raise_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        AlphaVisionPredictor.from_artifacts(
            checkpoint_path=tmp_path / "missing.pt",
            calibration_path=tmp_path / "missing.json",
        )


def test_model_loading_and_prediction_output(trained_artifacts_available: bool) -> None:
    if not trained_artifacts_available:
        pytest.skip("Trained artifacts not yet generated.")

    predictor = AlphaVisionPredictor.from_artifacts(
        checkpoint_path=DEFAULT_CHECKPOINT_PATH,
        calibration_path=DEFAULT_CALIBRATION_PATH,
    )
    assert predictor.calibration.temperature > 0.0

    # Test dark-on-light PNG and light-on-dark JPEG-compatible image on clear letters
    matches = 0
    for letter, dark_on_light in [("A", True), ("B", True), ("M", False), ("Z", True)]:
        img = render_test_letter(letter, size=180, dark_on_light=dark_on_light)
        res = predictor.predict_image(array_to_png_bytes(img), filename=f"{letter}.png")
        assert not res.is_blank
        assert len(res.ranked_probabilities) == NUM_CLASSES
        prob_sum = sum(item.probability for item in res.ranked_probabilities)
        assert math.isclose(prob_sum, 1.0, rel_tol=1e-4, abs_tol=1e-4)
        # Verify descending ranking
        probs = [item.probability for item in res.ranked_probabilities]
        assert probs == sorted(probs, reverse=True)
        assert set(item.letter for item in res.ranked_probabilities) == set(LETTERS)
        if res.top_candidate_letter == letter:
            matches += 1

    assert matches >= 3


def test_predictor_rejects_blank_invalid_and_ood_inputs(
    trained_artifacts_available: bool,
) -> None:
    if not trained_artifacts_available:
        pytest.skip("Trained artifacts not yet generated.")

    predictor = AlphaVisionPredictor.from_artifacts()

    # Blank rejection
    blank_res = predictor.predict_image(np.full((160, 160), 255, dtype=np.uint8))
    assert blank_res.is_blank is True
    assert blank_res.is_accepted is False
    assert blank_res.predicted_letter is None
    assert len(blank_res.rejection_reasons) > 0

    # Invalid image raises InvalidImageError
    with pytest.raises(InvalidImageError):
        predictor.predict_image(b"corrupted-garbage-bytes")

    # Checkerboard OOD
    board = np.full((128, 128), 255, dtype=np.uint8)
    for r in range(0, 128, 16):
        for c in range(0, 128, 16):
            if ((r // 16) + (c // 16)) % 2 == 0:
                board[r : r + 16, c : c + 16] = 0
    board_res = predictor.predict_image(board)
    assert board_res.is_accepted is False
    assert board_res.predicted_letter is None
    assert len(board_res.rejection_reasons) > 0

    # Random static noise OOD
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    noise_res = predictor.predict_image(noise)
    assert noise_res.is_accepted is False
    assert noise_res.predicted_letter is None

    # Dense multi-stroke tangle / scribble OOD
    scribble = np.full((160, 160), 255, dtype=np.uint8)
    for _ in range(8):
        pts = rng.integers(15, 145, size=(7, 2))
        cv2.polylines(scribble, [pts], False, 0, thickness=4)
    scrib_res = predictor.predict_image(scribble)
    assert scrib_res.is_accepted is False
    assert scrib_res.predicted_letter is None
