"""Standalone inference engine with calibrated probabilities and validated rejection gates."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from alphavision.config import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CHECKPOINT_PATH,
    LETTERS,
    NUM_CLASSES,
)
from alphavision.models.cnn import AlphaVisionCNN
from alphavision.preprocessing.pipeline import (
    PreprocessDiagnostics,
    decode_data_url_image,
    preprocess_image,
)


@dataclass(frozen=True)
class CalibrationThresholds:
    """Calibrated temperature and empirical validation thresholds."""

    temperature: float
    confidence_min: float
    margin_min: float
    entropy_max: float
    proto_cosine_min: float
    logit_energy_min: float

    @classmethod
    def from_json(cls, path: Path) -> CalibrationThresholds:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        thr = data["thresholds"]
        return cls(
            temperature=float(data["temperature"]),
            confidence_min=float(thr["confidence_min"]),
            margin_min=float(thr["margin_min"]),
            entropy_max=float(thr["entropy_max"]),
            proto_cosine_min=float(thr["proto_cosine_min"]),
            logit_energy_min=float(thr["logit_energy_min"]),
        )


@dataclass(frozen=True)
class ClassProbability:
    """Single class entry in ranked probability distribution."""

    letter: str
    probability: float
    percentage: float


@dataclass(frozen=True)
class PredictionResult:
    """Complete prediction output including calibrated confidence and uncertainty signals."""

    is_accepted: bool
    is_blank: bool
    predicted_letter: str | None
    top_candidate_letter: str | None
    calibrated_confidence: float  # in [0, 1]
    confidence_percentage: float  # in [0, 100]
    top2_margin: float
    normalized_entropy: float
    logit_energy: float
    proto_cosine_similarity: float
    rejection_reasons: tuple[str, ...]
    ranked_probabilities: tuple[ClassProbability, ...]
    diagnostics: PreprocessDiagnostics | None


class AlphaVisionPredictor:
    """Independent inference engine loading trained CNN weights and validation calibration."""

    def __init__(
        self,
        model: AlphaVisionCNN,
        norm_mean: float,
        norm_std: float,
        class_prototypes: np.ndarray,
        calibration: CalibrationThresholds,
        letters: tuple[str, ...] = LETTERS,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device, memory_format=torch.channels_last)
        self.model.eval()
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)
        self.class_prototypes = np.asarray(class_prototypes, dtype=np.float32)
        self.calibration = calibration
        self.letters = tuple(letters)

    @classmethod
    def from_artifacts(
        cls,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        calibration_path: Path = DEFAULT_CALIBRATION_PATH,
        device: torch.device | None = None,
    ) -> AlphaVisionPredictor:
        """Load trained CNN weights and validation calibration artifacts independently."""
        ckpt_file = Path(checkpoint_path)
        cal_file = Path(calibration_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Model checkpoint not found at {ckpt_file}.")
        if not cal_file.exists():
            raise FileNotFoundError(f"Calibration artifact not found at {cal_file}.")

        target_device = device or torch.device("cpu")
        ckpt = torch.load(ckpt_file, map_location=target_device, weights_only=False)

        model = AlphaVisionCNN(**ckpt["model_config"])
        model.load_state_dict(ckpt["model_state_dict"])

        calibration = CalibrationThresholds.from_json(cal_file)
        return cls(
            model=model,
            norm_mean=float(ckpt["normalization"]["mean"]),
            norm_std=float(ckpt["normalization"]["std"]),
            class_prototypes=np.asarray(ckpt["class_prototypes"], dtype=np.float32),
            calibration=calibration,
            letters=tuple(ckpt.get("letters", LETTERS)),
            device=target_device,
        )

    @torch.no_grad()
    def score_tensor_batch(self, batch_tensor: torch.Tensor) -> dict[str, np.ndarray]:
        """Score a pre-normalized (N, 1, 28, 28) tensor batch and return calibrated metrics."""
        if batch_tensor.ndim != 4 or batch_tensor.shape[1:] != (1, 28, 28):
            raise ValueError(
                f"Expected batch tensor shape (N, 1, 28, 28), got {tuple(batch_tensor.shape)}."
            )
        x = batch_tensor.to(self.device, memory_format=torch.channels_last)
        logits_t, feats_t = self.model.forward_with_features(x)
        logits = logits_t.detach().cpu().numpy()
        feats = feats_t.detach().cpu().numpy()

        scaled = logits / float(self.calibration.temperature)
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

        sorted_probs = np.sort(probs, axis=1)
        max_prob = sorted_probs[:, -1]
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]

        clipped = np.clip(probs, 1e-12, 1.0)
        norm_entropy = -np.sum(clipped * np.log(clipped), axis=1) / math.log(NUM_CLASSES)

        max_logit = np.max(logits, axis=1, keepdims=True)
        logit_energy = np.squeeze(max_logit, axis=1) + np.log(
            np.sum(np.exp(logits - max_logit), axis=1)
        )

        feat_norms = np.linalg.norm(feats, axis=1, keepdims=True)
        norm_feats = feats / np.maximum(feat_norms, 1e-12)
        max_proto_cosine = np.max(norm_feats @ self.class_prototypes.T, axis=1)

        return {
            "probs": probs,
            "preds": np.argmax(probs, axis=1),
            "max_prob": max_prob,
            "margin": margin,
            "norm_entropy": norm_entropy,
            "logit_energy": logit_energy,
            "max_proto_cosine": max_proto_cosine,
        }

    def evaluate_uncertainty(
        self,
        max_prob: float,
        margin: float,
        norm_entropy: float,
        logit_energy: float,
        proto_cosine: float,
        top1_letter: str,
        top2_letter: str,
        excessive_clutter: bool = False,
    ) -> tuple[str, ...]:
        """Evaluate all empirically calibrated rejection conditions."""
        reasons: list[str] = []
        cal = self.calibration

        if excessive_clutter:
            reasons.append(
                "Input contains cluttered background or multiple disconnected objects rather than a single letter."
            )
        if proto_cosine < cal.proto_cosine_min or logit_energy < cal.logit_energy_min:
            reasons.append(
                "Input lies outside the model's learned single-letter distribution (OOD features detected)."
            )
        if margin < cal.margin_min:
            reasons.append(
                f"Ambiguous stroke structure: top candidates '{top1_letter}' and '{top2_letter}' are too close in score."
            )
        if max_prob < cal.confidence_min or norm_entropy > cal.entropy_max:
            reasons.append(
                f"Insufficient calibrated confidence ({max_prob * 100:.1f}% vs. {cal.confidence_min * 100:.1f}% threshold)."
            )
        return tuple(reasons)

    def predict_image(self, source: Any, filename: str | None = None) -> PredictionResult:
        """Preprocess and classify an arbitrary image input (path, bytes, PIL, NumPy)."""
        prep = preprocess_image(
            source,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            filename=filename,
        )
        if prep.is_blank or prep.tensor is None:
            return PredictionResult(
                is_accepted=False,
                is_blank=True,
                predicted_letter=None,
                top_candidate_letter=None,
                calibrated_confidence=0.0,
                confidence_percentage=0.0,
                top2_margin=0.0,
                normalized_entropy=1.0,
                logit_energy=0.0,
                proto_cosine_similarity=0.0,
                rejection_reasons=(
                    prep.rejection_reason
                    or "Blank input image: please draw or upload a visible letter.",
                ),
                ranked_probabilities=tuple(),
                diagnostics=prep.diagnostics,
            )

        batch = prep.tensor.unsqueeze(0)
        scores = self.score_tensor_batch(batch)
        probs = scores["probs"][0]
        order = np.argsort(-probs)
        top1_idx = int(order[0])
        top2_idx = int(order[1])
        top1_letter = self.letters[top1_idx]
        top2_letter = self.letters[top2_idx]

        max_prob = float(scores["max_prob"][0])
        margin = float(scores["margin"][0])
        norm_entropy = float(scores["norm_entropy"][0])
        logit_energy = float(scores["logit_energy"][0])
        proto_cosine = float(scores["max_proto_cosine"][0])

        excessive_clutter = bool(prep.diagnostics and prep.diagnostics.excessive_clutter)
        reasons = self.evaluate_uncertainty(
            max_prob=max_prob,
            margin=margin,
            norm_entropy=norm_entropy,
            logit_energy=logit_energy,
            proto_cosine=proto_cosine,
            top1_letter=top1_letter,
            top2_letter=top2_letter,
            excessive_clutter=excessive_clutter,
        )

        ranked = tuple(
            ClassProbability(
                letter=self.letters[int(idx)],
                probability=float(probs[int(idx)]),
                percentage=float(probs[int(idx)] * 100.0),
            )
            for idx in order
        )

        is_accepted = len(reasons) == 0
        return PredictionResult(
            is_accepted=is_accepted,
            is_blank=False,
            predicted_letter=top1_letter if is_accepted else None,
            top_candidate_letter=top1_letter,
            calibrated_confidence=max_prob,
            confidence_percentage=max_prob * 100.0,
            top2_margin=margin,
            normalized_entropy=norm_entropy,
            logit_energy=logit_energy,
            proto_cosine_similarity=proto_cosine,
            rejection_reasons=reasons,
            ranked_probabilities=ranked,
            diagnostics=prep.diagnostics,
        )

    def predict_canvas_data_url(self, data_url: str) -> PredictionResult:
        """Decode an HTML5 canvas base64 PNG data URL and run full prediction."""
        pil_img = decode_data_url_image(data_url)
        return self.predict_image(pil_img)
