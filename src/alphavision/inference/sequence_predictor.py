"""Standalone calibrated lexicon-free sequence inference for AlphaVision 2.0 CRNN."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from alphavision.models.crnn import AlphaVisionCRNN
from alphavision.preprocessing._base import InvalidImageError
from alphavision.preprocessing.sequence import (
    SequencePreprocessDiagnostics,
    SequencePreprocessResult,
    preprocess_sequence_image,
)
from alphavision.sequence_config import (
    CHAR_TO_CTC_INDEX,
    CTC_BLANK_INDEX,
    CTC_INDEX_TO_CHAR,
    CTC_VOCAB,
    DEFAULT_CRNN_CALIBRATION_PATH,
    DEFAULT_CRNN_CHECKPOINT_PATH,
    SEQ_CNN_STRIDE,
    SEQ_NUM_CLASSES,
    SequencePreprocessProfile,
    V20_PREPROCESS_PROFILE,
    get_preprocess_profile,
)

SPACE_INDEX = CHAR_TO_CTC_INDEX[" "]
SUPPORTED_DECODE_MODES = ("beam_search", "greedy")


def _logsumexp2(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float, eps: float = 1e-6) -> float:
    clipped = min(max(float(p), eps), 1.0 - eps)
    return math.log(clipped / (1.0 - clipped))


@dataclass(frozen=True)
class CRNNCalibrationThresholds:
    """Validation-calibrated temperature scaling and multi-signal rejection thresholds."""

    temperature: float = 1.0
    char_cal_coef: float = 1.0
    char_cal_intercept: float = 0.0
    seq_cal_coef: float = 1.0
    seq_cal_intercept: float = 0.0
    min_sequence_confidence: float = 0.40
    min_char_confidence: float = 0.28
    max_active_entropy: float = 0.55
    max_logit_energy: float = -2.0

    @classmethod
    def from_json(cls, path: Path) -> CRNNCalibrationThresholds:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted CRNN calibration file at {path}: {exc}") from exc
        if not isinstance(payload, dict) or not any(
            k in payload for k in ("temperature", "min_sequence_confidence", "min_char_confidence")
        ):
            raise ValueError(f"Invalid or corrupted CRNN calibration payload at {path}.")
        try:
            return cls(
                temperature=float(payload.get("temperature", 1.0)),
                char_cal_coef=float(payload.get("char_cal_coef", 1.0)),
                char_cal_intercept=float(payload.get("char_cal_intercept", 0.0)),
                seq_cal_coef=float(payload.get("seq_cal_coef", 1.0)),
                seq_cal_intercept=float(payload.get("seq_cal_intercept", 0.0)),
                min_sequence_confidence=float(payload.get("min_sequence_confidence", 0.40)),
                min_char_confidence=float(payload.get("min_char_confidence", 0.28)),
                max_active_entropy=float(payload.get("max_active_entropy", 0.55)),
                max_logit_energy=float(payload.get("max_logit_energy", -2.0)),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric field in CRNN calibration file at {path}: {exc}") from exc

    def to_dict(self) -> dict[str, float]:
        return {
            "temperature": float(self.temperature),
            "char_cal_coef": float(self.char_cal_coef),
            "char_cal_intercept": float(self.char_cal_intercept),
            "seq_cal_coef": float(self.seq_cal_coef),
            "seq_cal_intercept": float(self.seq_cal_intercept),
            "min_sequence_confidence": float(self.min_sequence_confidence),
            "min_char_confidence": float(self.min_char_confidence),
            "max_active_entropy": float(self.max_active_entropy),
            "max_logit_energy": float(self.max_logit_energy),
        }


@dataclass(frozen=True)
class CharacterAlternative:
    """Runner-up or top token score at a decoded character's peak CTC frame."""

    char: str
    probability: float


@dataclass(frozen=True)
class CharacterPrediction:
    """Single decoded character (or space) with alignment span and calibrated confidence."""

    position: int
    char: str
    token_index: int
    confidence: float
    raw_peak_probability: float
    frame_start: int
    frame_end: int
    peak_frame: int
    x_start_px: int
    x_end_px: int
    top_alternatives: tuple[CharacterAlternative, ...]


@dataclass(frozen=True)
class SequencePredictionResult:
    """Full AlphaVision 2.0 inference output including uncertainty and frame signals."""

    status: str  # "confident" | "uncertain" | "blank" | "rejected_layout" | "rejected_clutter"
    is_valid: bool
    is_uncertain: bool
    uncertainty_reason: str | None
    uncertainty_reasons: tuple[str, ...]
    predicted_text: str
    raw_decoded_text: str
    sequence_confidence: float
    geometric_mean_confidence: float
    mean_char_confidence: float
    min_char_confidence: float
    joint_char_probability: float
    active_entropy: float
    mean_logit_energy: float
    blank_frame_ratio: float
    valid_steps: int
    decode_mode: str
    characters: tuple[CharacterPrediction, ...]
    diagnostics: SequencePreprocessDiagnostics | None


def decode_ctc_greedy_with_spans(
    frame_probs: np.ndarray,
) -> tuple[list[int], list[tuple[int, int, int]]]:
    """Strictly lexicon-free greedy CTC decode returning token IDs and (id, t_start, t_end) spans."""
    if frame_probs.ndim != 2 or frame_probs.shape[0] == 0:
        return [], []

    argmax_ids = np.argmax(frame_probs, axis=1).tolist()
    spans: list[tuple[int, int, int]] = []
    prev_idx = -1
    cur_id = CTC_BLANK_INDEX
    cur_start = 0

    for t, idx in enumerate(argmax_ids):
        if idx == prev_idx:
            continue
        if cur_id != CTC_BLANK_INDEX:
            spans.append((cur_id, cur_start, t - 1))
        prev_idx = idx
        cur_id = int(idx)
        cur_start = t

    if cur_id != CTC_BLANK_INDEX:
        spans.append((cur_id, cur_start, len(argmax_ids) - 1))

    spans = _trim_outer_space_spans(spans)
    return [tok for tok, _, _ in spans], spans


def decode_ctc_prefix_beam_search(
    frame_log_probs: np.ndarray,
    beam_width: int = 8,
    min_token_log_prob: float = -14.0,
) -> tuple[list[int], float]:
    """Strictly lexicon-free CTC prefix beam search without any dictionary or language model."""
    if frame_log_probs.ndim != 2 or frame_log_probs.shape[0] == 0:
        return [], -math.inf

    t_steps, num_classes = frame_log_probs.shape
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(t_steps):
        row = frame_log_probs[t]
        next_beams: dict[tuple[int, ...], list[float]] = {}

        # Always consider blank (0) and the top non-trivial classes at frame t for speed without altering beam output.
        top_non_blank = np.argsort(row[1:])[-min(12, num_classes - 1) :] + 1
        candidate_tokens = {CTC_BLANK_INDEX}
        for tok in top_non_blank.tolist():
            if float(row[tok]) >= min_token_log_prob or len(candidate_tokens) < 6:
                candidate_tokens.add(int(tok))

        def _get_entry(pref: tuple[int, ...]) -> list[float]:
            entry = next_beams.get(pref)
            if entry is None:
                entry = [-math.inf, -math.inf]
                next_beams[pref] = entry
            return entry

        for prefix, (p_b, p_nb) in beams.items():
            p_tot = _logsumexp2(p_b, p_nb)

            # Blank extension keeps prefix unchanged
            lp_blank = float(row[CTC_BLANK_INDEX])
            entry = _get_entry(prefix)
            entry[0] = _logsumexp2(entry[0], p_tot + lp_blank)

            last_tok = prefix[-1] if prefix else None
            for c in candidate_tokens:
                if c == CTC_BLANK_INDEX:
                    continue
                lp_c = float(row[c])
                if c == last_tok:
                    # Same non-blank collapses into existing suffix unless separated by blank
                    same_entry = _get_entry(prefix)
                    same_entry[1] = _logsumexp2(same_entry[1], p_nb + lp_c)
                    ext_prefix = prefix + (c,)
                    ext_entry = _get_entry(ext_prefix)
                    ext_entry[1] = _logsumexp2(ext_entry[1], p_b + lp_c)
                else:
                    ext_prefix = prefix + (c,)
                    ext_entry = _get_entry(ext_prefix)
                    ext_entry[1] = _logsumexp2(ext_entry[1], p_tot + lp_c)

        scored = sorted(
            next_beams.items(),
            key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
            reverse=True,
        )[: max(1, int(beam_width))]
        beams = {pref: (vals[0], vals[1]) for pref, vals in scored}

    best_prefix, (best_b, best_nb) = max(
        beams.items(),
        key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
    )
    trimmed = _trim_outer_space_tokens(list(best_prefix))
    return trimmed, _logsumexp2(best_b, best_nb)


def forced_align_ctc_spans(
    frame_log_probs: np.ndarray,
    token_ids: list[int],
) -> list[tuple[int, int, int]]:
    """Viterbi forced alignment of a CTC token sequence onto time steps -> (id, t_start, t_end)."""
    if not token_ids or frame_log_probs.shape[0] == 0:
        return []

    t_steps = int(frame_log_probs.shape[0])
    # Check minimum steps required by CTC blank insertions between identical consecutive chars
    min_needed = len(token_ids) + sum(
        1 for a, b in zip(token_ids, token_ids[1:]) if a == b
    )
    if t_steps < min_needed:
        span_len = max(1, t_steps // len(token_ids))
        fallback: list[tuple[int, int, int]] = []
        for idx, tok in enumerate(token_ids):
            t0 = min(t_steps - 1, idx * span_len)
            t1 = min(t_steps - 1, (idx + 1) * span_len - 1) if idx < len(token_ids) - 1 else t_steps - 1
            fallback.append((tok, t0, max(t0, t1)))
        return fallback

    expanded: list[int] = [CTC_BLANK_INDEX]
    for tok in token_ids:
        expanded.append(int(tok))
        expanded.append(CTC_BLANK_INDEX)
    num_states = len(expanded)

    dp = np.full((t_steps, num_states), -math.inf, dtype=np.float64)
    bp = np.zeros((t_steps, num_states), dtype=np.int32)

    dp[0, 0] = float(frame_log_probs[0, CTC_BLANK_INDEX])
    if num_states > 1:
        dp[0, 1] = float(frame_log_probs[0, expanded[1]])

    for t in range(1, t_steps):
        row = frame_log_probs[t]
        for s in range(num_states):
            best_score = dp[t - 1, s]
            best_prev = s
            if s >= 1 and dp[t - 1, s - 1] > best_score:
                best_score = dp[t - 1, s - 1]
                best_prev = s - 1
            if (
                s >= 2
                and expanded[s] != CTC_BLANK_INDEX
                and expanded[s] != expanded[s - 2]
                and dp[t - 1, s - 2] > best_score
            ):
                best_score = dp[t - 1, s - 2]
                best_prev = s - 2
            if best_score > -math.inf:
                dp[t, s] = best_score + float(row[expanded[s]])
                bp[t, s] = best_prev

    end_state = num_states - 1
    if num_states >= 2 and dp[t_steps - 1, num_states - 2] > dp[t_steps - 1, num_states - 1]:
        end_state = num_states - 2

    state_path = [0] * t_steps
    cur = end_state
    for t in range(t_steps - 1, -1, -1):
        state_path[t] = cur
        cur = int(bp[t, cur])

    # Extract spans for each character state (odd indices 2*k + 1)
    spans: list[tuple[int, int, int]] = []
    for k, tok in enumerate(token_ids):
        target_state = 2 * k + 1
        frames = [t for t, s in enumerate(state_path) if s == target_state]
        if frames:
            spans.append((tok, frames[0], frames[-1]))
        else:
            approx_t = min(t_steps - 1, int(round((k + 0.5) * t_steps / len(token_ids))))
            spans.append((tok, approx_t, approx_t))
    return spans


def _trim_outer_space_tokens(tokens: list[int]) -> list[int]:
    start = 0
    end = len(tokens)
    while start < end and tokens[start] == SPACE_INDEX:
        start += 1
    while end > start and tokens[end - 1] == SPACE_INDEX:
        end -= 1
    return tokens[start:end]


def _trim_outer_space_spans(
    spans: list[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    start = 0
    end = len(spans)
    while start < end and spans[start][0] == SPACE_INDEX:
        start += 1
    while end > start and spans[end - 1][0] == SPACE_INDEX:
        end -= 1
    return spans[start:end]


def compute_frame_uncertainty_signals(
    raw_logits: np.ndarray,
    calibrated_probs: np.ndarray,
) -> tuple[float, float, float]:
    """Compute (active_entropy, mean_logit_energy, blank_frame_ratio) over valid time steps."""
    if raw_logits.shape[0] == 0 or calibrated_probs.shape[0] == 0:
        return 1.0, 0.0, 1.0

    t_steps, num_classes = calibrated_probs.shape
    log_c = math.log(float(num_classes))

    blank_probs = calibrated_probs[:, CTC_BLANK_INDEX]
    blank_frame_ratio = float(np.mean(blank_probs))

    # Active frames capture where strokes emit non-blank signal; fall back to all valid frames
    active_mask = (1.0 - blank_probs) >= 0.20
    if not np.any(active_mask):
        active_mask = np.ones((t_steps,), dtype=bool)

    active_probs = np.clip(calibrated_probs[active_mask], 1e-12, 1.0)
    entropies = -np.sum(active_probs * np.log(active_probs), axis=1) / log_c
    active_entropy = float(np.mean(entropies))

    # Negative logsumexp energy on raw logits (lower = stronger ID activation; higher = OOD)
    active_raw = raw_logits[active_mask]
    max_l = np.max(active_raw, axis=1, keepdims=True)
    logsumexp = max_l[:, 0] + np.log(np.sum(np.exp(active_raw - max_l), axis=1))
    mean_logit_energy = float(np.mean(-logsumexp))

    return active_entropy, mean_logit_energy, blank_frame_ratio


class AlphaVisionSequencePredictor:
    """Calibrated, strictly lexicon-free sequence predictor backed by AlphaVisionCRNN."""

    def __init__(
        self,
        model: AlphaVisionCRNN,
        thresholds: CRNNCalibrationThresholds,
        norm_mean: float = 0.5,
        norm_std: float = 0.5,
        device: torch.device | str | None = None,
        decode_mode: str = "beam_search",
        beam_width: int = 8,
        profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
    ) -> None:
        if decode_mode not in SUPPORTED_DECODE_MODES:
            raise ValueError(
                f"decode_mode must be one of {SUPPORTED_DECODE_MODES}, got {decode_mode!r}."
            )
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.thresholds = thresholds
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)
        self.decode_mode = decode_mode
        self.beam_width = int(beam_width)
        self.profile = (
            get_preprocess_profile(profile) if isinstance(profile, str) else profile
        )

    @classmethod
    def from_artifacts(
        cls,
        checkpoint_path: Path = DEFAULT_CRNN_CHECKPOINT_PATH,
        calibration_path: Path = DEFAULT_CRNN_CALIBRATION_PATH,
        device: torch.device | str | None = None,
        decode_mode: str = "beam_search",
        beam_width: int = 8,
        require_calibration: bool = True,
    ) -> AlphaVisionSequencePredictor:
        checkpoint_path = Path(checkpoint_path)
        calibration_path = Path(calibration_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained AlphaVision 2.0 CRNN checkpoint not found at {checkpoint_path}. "
                "Run `python -m alphavision.training.train_crnn` first."
            )
        if require_calibration and not calibration_path.exists():
            raise FileNotFoundError(
                f"CRNN calibration artifact not found at {calibration_path}. "
                "Run `python -m alphavision.training.calibrate_crnn` first."
            )

        try:
            payload: dict[str, Any] = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            if not isinstance(payload, dict) or "model_state_dict" not in payload:
                raise RuntimeError("Missing 'model_state_dict' in checkpoint payload.")
            cfg = payload.get("model_config", {})
            if not isinstance(cfg, dict):
                raise RuntimeError("Invalid 'model_config' metadata in checkpoint payload.")
            model = AlphaVisionCRNN(
                num_classes=int(cfg.get("num_classes", SEQ_NUM_CLASSES)),
                hidden_size=int(cfg.get("hidden_size", 128)),
                num_lstm_layers=int(cfg.get("num_lstm_layers", 2)),
                dropout=float(cfg.get("dropout", 0.25)),
            )
            model.load_state_dict(payload["model_state_dict"])
        except Exception as exc:
            raise RuntimeError(
                f"Invalid or corrupted CRNN checkpoint at {checkpoint_path}: {exc}"
            ) from exc

        thresholds = (
            CRNNCalibrationThresholds.from_json(calibration_path)
            if calibration_path.exists()
            else CRNNCalibrationThresholds()
        )
        profile = SequencePreprocessProfile.from_dict(payload.get("preprocess_profile"))
        return cls(
            model=model,
            thresholds=thresholds,
            norm_mean=float(payload.get("norm_mean", 0.5)),
            norm_std=float(payload.get("norm_std", 0.5)),
            device=device,
            decode_mode=decode_mode,
            beam_width=beam_width,
            profile=profile,
        )

    def _calibrate_char_confidence(self, raw_peak_prob: float) -> float:
        a = self.thresholds.char_cal_coef
        b = self.thresholds.char_cal_intercept
        if abs(a - 1.0) < 1e-6 and abs(b) < 1e-6:
            return float(raw_peak_prob)
        return float(_sigmoid(a * _logit(raw_peak_prob) + b))

    def _calibrate_sequence_confidence(self, raw_geo_mean: float) -> float:
        a = self.thresholds.seq_cal_coef
        b = self.thresholds.seq_cal_intercept
        if abs(a - 1.0) < 1e-6 and abs(b) < 1e-6:
            return float(raw_geo_mean)
        return float(_sigmoid(a * _logit(raw_geo_mean) + b))

    def predict_tensor(
        self,
        tensor: torch.Tensor,
        valid_steps: int | None = None,
        valid_width: int | None = None,
        diagnostics: SequencePreprocessDiagnostics | None = None,
        decode_mode: str | None = None,
    ) -> SequencePredictionResult:
        """Run lexicon-free CRNN inference directly on a normalized `(1, 48, W)` tensor."""
        mode = decode_mode or self.decode_mode
        if mode not in SUPPORTED_DECODE_MODES:
            raise ValueError(f"Unsupported decode_mode: {mode!r}")

        if tensor.ndim == 3:
            batch_tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 4 and tensor.shape[0] == 1:
            batch_tensor = tensor
        else:
            raise ValueError(f"Expected tensor shape (1, 48, W), got {tuple(tensor.shape)}.")

        total_steps = self.model.output_steps(int(batch_tensor.shape[-1]))
        v_steps = total_steps if valid_steps is None else max(1, min(int(valid_steps), total_steps))
        v_width = int(batch_tensor.shape[-1]) if valid_width is None else max(1, int(valid_width))

        batch_tensor = batch_tensor.to(self.device)
        steps_tensor = torch.tensor([v_steps], dtype=torch.long)

        with torch.inference_mode():
            logits, _ = self.model.forward_with_features(batch_tensor, valid_steps=steps_tensor)

        raw_valid = logits[:v_steps, 0, :].detach().cpu().numpy().astype(np.float64)
        temp = max(0.05, float(self.thresholds.temperature))
        scaled = raw_valid / temp
        max_s = np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled - max_s)
        cal_probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        cal_log_probs = (scaled - max_s) - np.log(np.sum(exp_s, axis=1, keepdims=True))

        active_entropy, mean_energy, blank_ratio = compute_frame_uncertainty_signals(
            raw_valid, cal_probs
        )

        greedy_ids, greedy_spans = decode_ctc_greedy_with_spans(cal_probs)
        if mode == "greedy":
            token_ids = greedy_ids
            spans = greedy_spans
        else:
            token_ids, _ = decode_ctc_prefix_beam_search(
                cal_log_probs, beam_width=self.beam_width
            )
            if token_ids == greedy_ids and len(greedy_spans) == len(token_ids):
                spans = greedy_spans
            else:
                spans = forced_align_ctc_spans(cal_log_probs, token_ids)

        raw_decoded_text = "".join(CTC_INDEX_TO_CHAR[t] for t in token_ids)
        if not token_ids:
            reason = (
                "No recognizable English characters detected above the CTC blank threshold."
            )
            return SequencePredictionResult(
                status="uncertain",
                is_valid=True,
                is_uncertain=True,
                uncertainty_reason=reason,
                uncertainty_reasons=(reason,),
                predicted_text="",
                raw_decoded_text="",
                sequence_confidence=0.0,
                geometric_mean_confidence=0.0,
                mean_char_confidence=0.0,
                min_char_confidence=0.0,
                joint_char_probability=0.0,
                active_entropy=active_entropy,
                mean_logit_energy=mean_energy,
                blank_frame_ratio=blank_ratio,
                valid_steps=v_steps,
                decode_mode=mode,
                characters=(),
                diagnostics=diagnostics,
            )

        char_preds: list[CharacterPrediction] = []
        cal_confs: list[float] = []
        for pos, (tok, t0, t1) in enumerate(spans):
            span_slice = cal_probs[t0 : t1 + 1]
            peak_offset = int(np.argmax(span_slice[:, tok]))
            t_peak = t0 + peak_offset
            raw_peak_p = float(span_slice[peak_offset, tok])
            cal_char_p = self._calibrate_char_confidence(raw_peak_p)
            cal_confs.append(cal_char_p)

            # Top-3 non-blank classes at the peak frame of this character span
            non_blank_row = cal_probs[t_peak, 1:]
            top3_rel = np.argsort(non_blank_row)[-3:][::-1]
            alternatives = tuple(
                CharacterAlternative(
                    char=CTC_VOCAB[int(rel_idx) + 1],
                    probability=float(non_blank_row[int(rel_idx)]),
                )
                for rel_idx in top3_rel
            )

            x0_px = int(t0 * SEQ_CNN_STRIDE)
            x1_px = int(min(v_width, (t1 + 1) * SEQ_CNN_STRIDE))
            char_preds.append(
                CharacterPrediction(
                    position=pos,
                    char=CTC_INDEX_TO_CHAR[tok],
                    token_index=int(tok),
                    confidence=cal_char_p,
                    raw_peak_probability=raw_peak_p,
                    frame_start=int(t0),
                    frame_end=int(t1),
                    peak_frame=int(t_peak),
                    x_start_px=x0_px,
                    x_end_px=max(x0_px + 1, x1_px),
                    top_alternatives=alternatives,
                )
            )

        log_sum = sum(math.log(max(c, 1e-6)) for c in cal_confs)
        geo_mean = float(math.exp(log_sum / len(cal_confs)))
        mean_char = float(sum(cal_confs) / len(cal_confs))
        min_char = float(min(cal_confs))
        joint_prob = float(math.exp(log_sum))
        seq_conf = self._calibrate_sequence_confidence(geo_mean)

        reasons: list[str] = []
        if seq_conf < self.thresholds.min_sequence_confidence:
            reasons.append(
                f"Overall sequence confidence ({seq_conf:.1%}) is below the calibrated threshold "
                f"({self.thresholds.min_sequence_confidence:.1%})."
            )
        if min_char < self.thresholds.min_char_confidence:
            weak_chars = [
                f"'{cp.char}'@{cp.position + 1} ({cp.confidence:.1%})"
                for cp in char_preds
                if cp.confidence < self.thresholds.min_char_confidence
            ]
            reasons.append(
                f"Weak character recognition at {', '.join(weak_chars)} "
                f"(below {self.thresholds.min_char_confidence:.1%})."
            )
        if active_entropy > self.thresholds.max_active_entropy:
            reasons.append(
                f"High active-frame ambiguity (entropy {active_entropy:.3f} > "
                f"{self.thresholds.max_active_entropy:.3f})."
            )
        if mean_energy > self.thresholds.max_logit_energy:
            reasons.append(
                f"Input appears outside supported handwritten English distribution "
                f"(energy {mean_energy:.2f} > {self.thresholds.max_logit_energy:.2f})."
            )

        is_uncertain = bool(reasons)
        return SequencePredictionResult(
            status="uncertain" if is_uncertain else "confident",
            is_valid=True,
            is_uncertain=is_uncertain,
            uncertainty_reason=" ".join(reasons) if reasons else None,
            uncertainty_reasons=tuple(reasons),
            predicted_text=raw_decoded_text,
            raw_decoded_text=raw_decoded_text,
            sequence_confidence=seq_conf,
            geometric_mean_confidence=geo_mean,
            mean_char_confidence=mean_char,
            min_char_confidence=min_char,
            joint_char_probability=joint_prob,
            active_entropy=active_entropy,
            mean_logit_energy=mean_energy,
            blank_frame_ratio=blank_ratio,
            valid_steps=v_steps,
            decode_mode=mode,
            characters=tuple(char_preds),
            diagnostics=diagnostics,
        )

    def predict(
        self,
        source: Any,
        filename: str | None = None,
        decode_mode: str | None = None,
    ) -> SequencePredictionResult:
        """Preprocess an image/upload/dataURL and run calibrated lexicon-free CRNN recognition."""
        prep: SequencePreprocessResult = preprocess_sequence_image(
            source,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            filename=filename,
            profile=self.profile,
        )
        if not prep.is_valid:
            raise InvalidImageError(prep.rejection_reason or "Invalid sequence input.")

        diag = prep.diagnostics
        if prep.is_blank or prep.tensor is None or diag is None:
            reason = prep.rejection_reason or "Input image or canvas is blank."
            return SequencePredictionResult(
                status="blank",
                is_valid=True,
                is_uncertain=True,
                uncertainty_reason=reason,
                uncertainty_reasons=(reason,),
                predicted_text="",
                raw_decoded_text="",
                sequence_confidence=0.0,
                geometric_mean_confidence=0.0,
                mean_char_confidence=0.0,
                min_char_confidence=0.0,
                joint_char_probability=0.0,
                active_entropy=1.0,
                mean_logit_energy=0.0,
                blank_frame_ratio=1.0,
                valid_steps=0,
                decode_mode=decode_mode or self.decode_mode,
                characters=(),
                diagnostics=diag,
            )

        if diag.is_multiline:
            reason = (
                "Multiple stacked text lines detected. AlphaVision 2.0 expects a single horizontal "
                "handwritten line (word or short phrase)."
            )
            return SequencePredictionResult(
                status="rejected_layout",
                is_valid=True,
                is_uncertain=True,
                uncertainty_reason=reason,
                uncertainty_reasons=(reason,),
                predicted_text="",
                raw_decoded_text="",
                sequence_confidence=0.0,
                geometric_mean_confidence=0.0,
                mean_char_confidence=0.0,
                min_char_confidence=0.0,
                joint_char_probability=0.0,
                active_entropy=1.0,
                mean_logit_energy=0.0,
                blank_frame_ratio=1.0,
                valid_steps=0,
                decode_mode=decode_mode or self.decode_mode,
                characters=(),
                diagnostics=diag,
            )

        if diag.excessive_clutter:
            reason = (
                "Input image contains excessive background clutter or fragmented noise rather than "
                "a clean handwritten text line."
            )
            return SequencePredictionResult(
                status="rejected_clutter",
                is_valid=True,
                is_uncertain=True,
                uncertainty_reason=reason,
                uncertainty_reasons=(reason,),
                predicted_text="",
                raw_decoded_text="",
                sequence_confidence=0.0,
                geometric_mean_confidence=0.0,
                mean_char_confidence=0.0,
                min_char_confidence=0.0,
                joint_char_probability=0.0,
                active_entropy=1.0,
                mean_logit_energy=0.0,
                blank_frame_ratio=1.0,
                valid_steps=0,
                decode_mode=decode_mode or self.decode_mode,
                characters=(),
                diagnostics=diag,
            )

        return self.predict_tensor(
            prep.tensor,
            valid_steps=prep.valid_steps,
            valid_width=diag.valid_width,
            diagnostics=diag,
            decode_mode=decode_mode,
        )
