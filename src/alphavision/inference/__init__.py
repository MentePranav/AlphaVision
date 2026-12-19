"""Standalone inference predictor for AlphaVision."""

from __future__ import annotations

from alphavision.inference.predictor import (
    AlphaVisionPredictor,
    CalibrationThresholds,
    ClassProbability,
    PredictionResult,
)
from alphavision.inference.sequence_predictor import (
    AlphaVisionSequencePredictor,
    CRNNCalibrationThresholds,
    CharacterAlternative,
    CharacterPrediction,
    SequencePredictionResult,
    decode_ctc_greedy_with_spans,
    decode_ctc_prefix_beam_search,
    forced_align_ctc_spans,
)

__all__ = [
    "AlphaVisionPredictor",
    "CalibrationThresholds",
    "ClassProbability",
    "PredictionResult",
    "AlphaVisionSequencePredictor",
    "CRNNCalibrationThresholds",
    "CharacterAlternative",
    "CharacterPrediction",
    "SequencePredictionResult",
    "decode_ctc_greedy_with_spans",
    "decode_ctc_prefix_beam_search",
    "forced_align_ctc_spans",
]
