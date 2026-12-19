"""Lexicon-free CTC inference, fast blank-pruned beam search, calibration, and page prediction for AlphaVision 2.2."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from alphavision.models.crnn_v22 import MultiScaleLineCRNN
from alphavision.preprocessing.line_segmentation import segment_page_into_lines
from alphavision.preprocessing.line_segmentation_b import segment_page_into_lines_b
from alphavision.preprocessing.v22 import PreprocessedV22Strip, preprocess_v22_image
from alphavision.v22_config import (
    DEFAULT_CRNN_V22_CALIBRATION_PATH,
    DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    DEFAULT_V22_PAGE_SEGMENTATION_METHOD,
    V22_BLANK_INDEX,
    V22_CHARS,
    V22_INDEX_TO_CHAR,
    V22_NUM_CLASSES,
    V22_PAGE_SEG_APPROACH_B,
    V22_PAGE_SEG_PRODUCTION,
    V22_SPACE_INDEX,
    resolve_v22_segmentation_method,
)


def _logsumexp2(a: float, b: float) -> float:
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


@dataclass(frozen=True)
class CharacterSpanV22:
    """Single decoded character in a v2.2 sequence with frame span and calibrated confidence."""

    char: str
    class_index: int
    start_frame: int
    end_frame: int
    raw_frame_prob: float
    calibrated_confidence: float
    low_confidence: bool


@dataclass(frozen=True)
class V22CalibrationThresholds:
    """Validation-calibrated temperature, Platt parameters, and uncertainty/rejection thresholds."""

    version: str = "2.2"
    temperature: float = 1.0
    char_platt_coef: float = 4.0
    char_platt_intercept: float = -1.6
    seq_platt_coef: float = 4.2
    seq_platt_intercept: float = -1.7
    min_sequence_confidence: float = 0.42
    min_char_confidence: float = 0.36
    max_mean_entropy: float = 1.35
    max_blank_frame_ratio: float = 0.96
    min_foreground_density: float = 0.004
    beam_width: int = 8
    blank_prune_threshold: float = 0.992
    calibrated: bool = False
    calibration_source: str = "uncalibrated_prior"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "V22CalibrationThresholds":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in payload.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class SequenceV22PredictionResult:
    """Prediction result for a single line/word strip under strictly lexicon-free decoding."""

    text: str
    character_spans: tuple[CharacterSpanV22, ...]
    sequence_confidence: float
    raw_geometric_prob: float
    mean_entropy: float
    blank_frame_ratio: float
    is_blank: bool
    is_uncertain: bool
    rejection_reason: str | None
    polarity: str
    deskew_angle_deg: float
    bbox_xywh: tuple[int, int, int, int] | None
    latency_ms: float
    calibrated: bool
    decode_mode: str = "lexicon_free_ctc"
    model_version: str = "AlphaVision 2.2"


@dataclass(frozen=True)
class PageV22PredictionResult:
    """Multi-line/page hierarchical prediction result combining segmented lines."""

    text: str
    lines: tuple[SequenceV22PredictionResult, ...]
    overall_confidence: float
    is_blank: bool
    is_uncertain: bool
    rejection_reason: str | None
    polarity: str
    num_lines: int
    total_latency_ms: float
    calibrated: bool
    decode_mode: str = "lexicon_free_hierarchical_ctc"
    model_version: str = "AlphaVision 2.2"
    segmentation_method: str = V22_PAGE_SEG_PRODUCTION
    segmentation_truncated: bool = False
    total_detected_lines: int | None = None
    segmentation_warning: str | None = None


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-x))


def calibrate_char_score(raw_prob: float, thresholds: V22CalibrationThresholds) -> float:
    p = float(np.clip(raw_prob, 1e-5, 1.0 - 1e-5))
    logit_p = math.log(p / (1.0 - p)) * 0.35 + p
    return float(np.clip(_sigmoid(thresholds.char_platt_coef * logit_p + thresholds.char_platt_intercept), 0.0, 1.0))


def calibrate_sequence_score(
    char_confs: Sequence[float],
    mean_entropy: float,
    thresholds: V22CalibrationThresholds,
) -> float:
    if not char_confs:
        return 0.0
    mean_c = float(np.mean(char_confs))
    min_c = float(np.min(char_confs))
    ent_term = max(0.0, 1.0 - mean_entropy / max(thresholds.max_mean_entropy, 0.25))
    feature = 0.65 * mean_c + 0.20 * min_c + 0.15 * ent_term
    return float(
        np.clip(
            _sigmoid(thresholds.seq_platt_coef * feature + thresholds.seq_platt_intercept),
            0.0,
            1.0,
        )
    )


def decode_v22_ctc_greedy(log_probs_tc: np.ndarray) -> tuple[list[int], list[tuple[int, int, int, float]]]:
    """Decode [T, C] log-probabilities greedily, returning collapsed indices and spans."""
    best_indices = np.argmax(log_probs_tc, axis=1).tolist()
    probs = np.exp(log_probs_tc)

    spans: list[tuple[int, int, int, float]] = []
    collapsed: list[int] = []
    prev = -1
    cur_idx = -1
    cur_start = 0
    cur_probs: list[float] = []

    for t, idx in enumerate(best_indices):
        if idx == V22_BLANK_INDEX:
            if cur_idx > V22_BLANK_INDEX:
                spans.append((cur_idx, cur_start, t - 1, float(np.max(cur_probs))))
                collapsed.append(cur_idx)
                cur_idx = -1
                cur_probs = []
            prev = V22_BLANK_INDEX
            continue

        if idx == prev and cur_idx == idx:
            cur_probs.append(float(probs[t, idx]))
        else:
            if cur_idx > V22_BLANK_INDEX:
                spans.append((cur_idx, cur_start, t - 1, float(np.max(cur_probs))))
                collapsed.append(cur_idx)
            cur_idx = idx
            cur_start = t
            cur_probs = [float(probs[t, idx])]
        prev = idx

    if cur_idx > V22_BLANK_INDEX:
        spans.append((cur_idx, cur_start, len(best_indices) - 1, float(np.max(cur_probs))))
        collapsed.append(cur_idx)

    # Strip leading or trailing space frames
    while collapsed and collapsed[0] == V22_SPACE_INDEX:
        collapsed.pop(0)
        spans.pop(0)
    while collapsed and collapsed[-1] == V22_SPACE_INDEX:
        collapsed.pop()
        spans.pop()
    return collapsed, spans


def decode_v22_ctc_prefix_beam_search(
    log_probs_tc: np.ndarray,
    *,
    beam_width: int = 8,
    blank_prune_threshold: float = 0.992,
    top_k_per_frame: int = 6,
) -> list[int]:
    """Lexicon-free CTC prefix beam search with high-blank frame pruning for CPU speed."""
    t_steps, num_classes = log_probs_tc.shape
    neg_inf = -float("inf")
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
    blank_log_thresh = math.log(max(min(blank_prune_threshold, 0.9999), 0.5))

    for t in range(t_steps):
        frame = log_probs_tc[t]
        blank_lp = float(frame[V22_BLANK_INDEX])

        # Fast skip when CTC frame is almost purely blank
        if blank_lp >= blank_log_thresh:
            next_beam: dict[tuple[int, ...], tuple[float, float]] = {}
            for prefix, (p_b, p_nb) in beam.items():
                total_p = _logsumexp2(p_b, p_nb)
                next_beam[prefix] = (total_p + blank_lp, neg_inf)
            beam = next_beam
            continue

        # Examine only top-k highest scoring non-blank classes + blank per frame
        non_blank = frame[1:]
        k = min(top_k_per_frame, non_blank.shape[0])
        top_rel = np.argpartition(non_blank, -k)[-k:]
        cand_classes = [int(i) + 1 for i in top_rel if float(non_blank[i]) > -9.5]

        next_beam = {}
        for prefix, (p_b, p_nb) in beam.items():
            total_p = _logsumexp2(p_b, p_nb)
            # 1. Extend with blank
            nb_b, nb_nb = next_beam.get(prefix, (neg_inf, neg_inf))
            next_beam[prefix] = (_logsumexp2(nb_b, total_p + blank_lp), nb_nb)

            # 2. Extend with non-blank candidates
            last_c = prefix[-1] if prefix else -1
            for c in cand_classes:
                lp = float(frame[c])
                if c == last_c:
                    # Repeat without intervening blank stays on same prefix
                    same_b, same_nb = next_beam.get(prefix, (neg_inf, neg_inf))
                    next_beam[prefix] = (same_b, _logsumexp2(same_nb, p_nb + lp))
                    # Separate character after blank extends prefix
                    if p_b > neg_inf:
                        ext = prefix + (c,)
                        ex_b, ex_nb = next_beam.get(ext, (neg_inf, neg_inf))
                        next_beam[ext] = (ex_b, _logsumexp2(ex_nb, p_b + lp))
                else:
                    ext = prefix + (c,)
                    ex_b, ex_nb = next_beam.get(ext, (neg_inf, neg_inf))
                    next_beam[ext] = (ex_b, _logsumexp2(ex_nb, total_p + lp))

        # Prune to beam_width top hypotheses
        sorted_items = sorted(
            next_beam.items(),
            key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
            reverse=True,
        )
        beam = dict(sorted_items[:beam_width])

    if not beam:
        return []
    best_prefix = max(beam.items(), key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]))[0]
    collapsed = list(best_prefix)
    while collapsed and collapsed[0] == V22_SPACE_INDEX:
        collapsed.pop(0)
    while collapsed and collapsed[-1] == V22_SPACE_INDEX:
        collapsed.pop()
    return collapsed


def forced_align_v22_ctc_spans(
    log_probs_tc: np.ndarray,
    indices: Sequence[int],
) -> list[tuple[int, int, int, float]]:
    """Viterbi CTC forced alignment extracting per-character frame intervals & peak probs."""
    if not indices:
        return []
    t_steps = log_probs_tc.shape[0]
    # Extended CTC state sequence: [b, c0, b, c1, b, ..., b]
    ext_states: list[int] = [V22_BLANK_INDEX]
    for idx in indices:
        ext_states.append(int(idx))
        ext_states.append(V22_BLANK_INDEX)
    s_len = len(ext_states)
    if t_steps < len(indices):
        probs = np.exp(log_probs_tc)
        return [
            (int(idx), min(i, t_steps - 1), min(i, t_steps - 1), float(probs[min(i, t_steps - 1), idx]))
            for i, idx in enumerate(indices)
        ]

    neg_inf = -1e18
    dp = np.full((t_steps, s_len), neg_inf, dtype=np.float64)
    back = np.zeros((t_steps, s_len), dtype=np.int32)

    dp[0, 0] = float(log_probs_tc[0, ext_states[0]])
    if s_len > 1:
        dp[0, 1] = float(log_probs_tc[0, ext_states[1]])

    for t in range(1, t_steps):
        frame = log_probs_tc[t]
        for s in range(s_len):
            emit = float(frame[ext_states[s]])
            best_prev = s
            best_score = dp[t - 1, s]
            if s >= 1 and dp[t - 1, s - 1] > best_score:
                best_score = dp[t - 1, s - 1]
                best_prev = s - 1
            if s >= 2 and ext_states[s] != V22_BLANK_INDEX and ext_states[s] != ext_states[s - 2]:
                if dp[t - 1, s - 2] > best_score:
                    best_score = dp[t - 1, s - 2]
                    best_prev = s - 2
            if best_score > neg_inf * 0.5:
                dp[t, s] = best_score + emit
                back[t, s] = best_prev

    cur_s = s_len - 1 if (s_len == 1 or dp[t_steps - 1, s_len - 1] >= dp[t_steps - 1, s_len - 2]) else s_len - 2
    path = [0] * t_steps
    path[t_steps - 1] = cur_s
    for t in range(t_steps - 1, 0, -1):
        cur_s = int(back[t, cur_s])
        path[t - 1] = cur_s

    probs = np.exp(log_probs_tc)
    spans: list[tuple[int, int, int, float]] = []
    for char_pos, idx in enumerate(indices):
        target_state = 2 * char_pos + 1
        frames = [t for t, s in enumerate(path) if s == target_state]
        if frames:
            peak_p = max(float(probs[t, idx]) for t in frames)
            spans.append((int(idx), frames[0], frames[-1], peak_p))
        else:
            approx_t = min(t_steps - 1, int(round((char_pos + 0.5) * t_steps / max(len(indices), 1))))
            spans.append((int(idx), approx_t, approx_t, float(probs[approx_t, idx])))
    return spans


def indices_to_v22_text(indices: Sequence[int]) -> str:
    return "".join(V22_INDEX_TO_CHAR[i] for i in indices if i in V22_INDEX_TO_CHAR)


class AlphaVisionV22Predictor:
    """Standalone inference engine for AlphaVision 2.2 MultiScaleLineCRNN."""

    def __init__(
        self,
        model: MultiScaleLineCRNN,
        *,
        norm_mean: float = 0.0,
        norm_std: float = 1.0,
        thresholds: V22CalibrationThresholds | None = None,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.norm_mean = float(norm_mean)
        self.norm_std = max(float(norm_std), 1e-4)
        self.thresholds = thresholds or V22CalibrationThresholds()
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None

    @classmethod
    def from_artifacts(
        cls,
        checkpoint_path: str | Path = DEFAULT_CRNN_V22_CHECKPOINT_PATH,
        calibration_path: str | Path = DEFAULT_CRNN_V22_CALIBRATION_PATH,
        device: str = "cpu",
    ) -> "AlphaVisionV22Predictor":
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"AlphaVision 2.2 checkpoint not found: {ckpt_file}")

        payload = torch.load(ckpt_file, map_location=device, weights_only=False)
        arch = payload.get("architecture")
        if arch != "MultiScaleLineCRNN":
            raise ValueError(f"Incompatible v2.2 checkpoint architecture: {arch!r}")
        vocab_chars = payload.get("vocab_chars")
        if vocab_chars is not None and vocab_chars != V22_CHARS:
            raise ValueError("Checkpoint vocabulary does not match AlphaVision 2.2 74-character specification.")

        cfg = payload.get("model_kwargs", {})
        model = MultiScaleLineCRNN(
            num_classes=int(cfg.get("num_classes", V22_NUM_CLASSES)),
            rnn_input_dim=int(cfg.get("rnn_input_dim", 256)),
            rnn_hidden=int(cfg.get("rnn_hidden", 192)),
            attn_heads=int(cfg.get("attn_heads", 6)),
            dropout=float(cfg.get("dropout", 0.15)),
        )
        model.load_state_dict(payload["model_state_dict"])

        thresholds = V22CalibrationThresholds()
        cal_file = Path(calibration_path)
        if cal_file.exists():
            thresholds = V22CalibrationThresholds.from_json(cal_file)

        return cls(
            model,
            norm_mean=float(payload.get("norm_mean", 0.0)),
            norm_std=float(payload.get("norm_std", 1.0)),
            thresholds=thresholds,
            checkpoint_path=ckpt_file,
            device=device,
        )

    @torch.no_grad()
    def infer_logits(
        self,
        batch_bchw: torch.Tensor,
        valid_widths: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Normalize [B, 1, 64, W] strip batch and return [T, B, C] raw float32 logits."""
        x = (batch_bchw.to(self.device).float() - self.norm_mean) / self.norm_std
        vw = valid_widths.to(self.device) if valid_widths is not None else None
        logits_tbc = self.model(x, valid_widths=vw)
        return logits_tbc.cpu().numpy().astype(np.float32)

    def _predict_preprocessed_strip(
        self,
        strip: PreprocessedV22Strip,
        *,
        bbox_xywh: tuple[int, int, int, int] | None = None,
        use_beam_search: bool = True,
        prep_ms: float = 0.0,
    ) -> SequenceV22PredictionResult:
        t0 = time.perf_counter()
        if strip.is_blank or strip.tensor_chw is None:
            return SequenceV22PredictionResult(
                text="",
                character_spans=(),
                sequence_confidence=0.0,
                raw_geometric_prob=0.0,
                mean_entropy=0.0,
                blank_frame_ratio=1.0,
                is_blank=True,
                is_uncertain=True,
                rejection_reason=strip.blank_reason or "Blank input.",
                polarity=strip.polarity,
                deskew_angle_deg=strip.deskew_angle_deg,
                bbox_xywh=bbox_xywh or strip.content_bbox,
                latency_ms=prep_ms + (time.perf_counter() - t0) * 1000.0,
                calibrated=self.thresholds.calibrated,
            )

        tensor_bchw = torch.from_numpy(strip.tensor_chw).unsqueeze(0)
        vw = torch.tensor([strip.valid_width], dtype=torch.long)
        logits_tbc = self.infer_logits(tensor_bchw, valid_widths=vw)
        t_valid = max(1, min(logits_tbc.shape[0], (strip.valid_width + self.model.cnn_stride - 1) // self.model.cnn_stride))
        scaled_logits = logits_tbc[:t_valid, 0, :] / max(self.thresholds.temperature, 0.25)
        log_probs_tc = F.log_softmax(torch.from_numpy(scaled_logits), dim=-1).numpy()
        probs_tc = np.exp(log_probs_tc)

        entropy_per_t = -np.sum(probs_tc * log_probs_tc, axis=-1)
        mean_entropy = float(np.mean(entropy_per_t))
        argmax_frames = np.argmax(log_probs_tc, axis=-1)
        blank_ratio = float(np.mean(argmax_frames == V22_BLANK_INDEX))

        if use_beam_search:
            indices = decode_v22_ctc_prefix_beam_search(
                log_probs_tc,
                beam_width=self.thresholds.beam_width,
                blank_prune_threshold=self.thresholds.blank_prune_threshold,
            )
            spans_raw = forced_align_v22_ctc_spans(log_probs_tc, indices)
        else:
            indices, spans_raw = decode_v22_ctc_greedy(log_probs_tc)

        text = indices_to_v22_text(indices)
        char_spans: list[CharacterSpanV22] = []
        raw_probs: list[float] = []
        char_confs: list[float] = []
        for cls_idx, sf, ef, peak_p in spans_raw:
            ch = V22_INDEX_TO_CHAR[cls_idx]
            cal_c = calibrate_char_score(peak_p, self.thresholds)
            raw_probs.append(peak_p)
            char_confs.append(cal_c)
            char_spans.append(
                CharacterSpanV22(
                    char=ch,
                    class_index=cls_idx,
                    start_frame=sf,
                    end_frame=ef,
                    raw_frame_prob=peak_p,
                    calibrated_confidence=cal_c,
                    low_confidence=cal_c < self.thresholds.min_char_confidence,
                )
            )

        raw_geom = float(np.exp(np.mean(np.log(np.clip(raw_probs, 1e-6, 1.0))))) if raw_probs else 0.0
        seq_conf = calibrate_sequence_score(char_confs, mean_entropy, self.thresholds)

        rejection_reason: str | None = None
        is_uncertain = False
        if not text:
            is_uncertain = True
            rejection_reason = "No recognizable characters decoded above CTC blank threshold."
        elif strip.foreground_density < self.thresholds.min_foreground_density:
            is_uncertain = True
            rejection_reason = "Foreground ink density is too sparse for reliable recognition."
        elif blank_ratio > self.thresholds.max_blank_frame_ratio and seq_conf < self.thresholds.min_sequence_confidence:
            is_uncertain = True
            rejection_reason = "Input frames are dominated by blank/ambiguous signal."
        elif mean_entropy > self.thresholds.max_mean_entropy and seq_conf < self.thresholds.min_sequence_confidence:
            is_uncertain = True
            rejection_reason = "High frame entropy suggests ambiguous or out-of-distribution input."
        elif seq_conf < self.thresholds.min_sequence_confidence:
            is_uncertain = True
            rejection_reason = (
                f"Calibrated sequence confidence ({seq_conf * 100:.1f}%) is below threshold "
                f"({self.thresholds.min_sequence_confidence * 100:.1f}%)."
            )

        elapsed_ms = prep_ms + (time.perf_counter() - t0) * 1000.0
        return SequenceV22PredictionResult(
            text=text,
            character_spans=tuple(char_spans),
            sequence_confidence=seq_conf,
            raw_geometric_prob=raw_geom,
            mean_entropy=mean_entropy,
            blank_frame_ratio=blank_ratio,
            is_blank=False,
            is_uncertain=is_uncertain,
            rejection_reason=rejection_reason,
            polarity=strip.polarity,
            deskew_angle_deg=strip.deskew_angle_deg,
            bbox_xywh=bbox_xywh or strip.content_bbox,
            latency_ms=elapsed_ms,
            calibrated=self.thresholds.calibrated,
        )

    def predict_line_image(
        self,
        source: Any,
        *,
        filename: str | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        use_beam_search: bool = True,
    ) -> SequenceV22PredictionResult:
        """Recognize a single cropped line, word, or arbitrary sequence strip."""
        t0 = time.perf_counter()
        strip = preprocess_v22_image(source, filename=filename, polygon=polygon)
        prep_ms = (time.perf_counter() - t0) * 1000.0
        return self._predict_preprocessed_strip(strip, use_beam_search=use_beam_search, prep_ms=prep_ms)

    def predict_page_image(
        self,
        source: Any,
        *,
        filename: str | None = None,
        use_beam_search: bool = True,
        auto_segment: bool = True,
        segmentation_method: str = DEFAULT_V22_PAGE_SEGMENTATION_METHOD,
        max_lines: int = 40,
    ) -> PageV22PredictionResult:
        """Segment a multi-line page into reading-order strips and transcribe all lines lexicon-free."""
        resolved_seg = resolve_v22_segmentation_method(segmentation_method)
        t0 = time.perf_counter()
        if not auto_segment:
            single = self.predict_line_image(source, filename=filename, use_beam_search=use_beam_search)
            return PageV22PredictionResult(
                text=single.text,
                lines=() if single.is_blank else (single,),
                overall_confidence=single.sequence_confidence,
                is_blank=single.is_blank,
                is_uncertain=single.is_uncertain,
                rejection_reason=single.rejection_reason,
                polarity=single.polarity,
                num_lines=0 if single.is_blank else 1,
                total_latency_ms=single.latency_ms,
                calibrated=single.calibrated,
                segmentation_method=resolved_seg,
                segmentation_truncated=False,
                total_detected_lines=0 if single.is_blank else 1,
                segmentation_warning=None,
            )

        if resolved_seg == V22_PAGE_SEG_APPROACH_B:
            seg = segment_page_into_lines_b(source, filename=filename, max_lines=max_lines)
        else:
            seg = segment_page_into_lines(source, filename=filename, max_lines=max_lines)

        was_truncated = bool(getattr(seg, "was_truncated", False))
        total_detected = getattr(seg, "total_detected_lines", None)
        seg_warning = getattr(seg, "truncation_warning", None)
        if (not was_truncated) and len(seg.lines) >= max_lines:
            seg_warning = (
                f"Detected lines reached the configured limit (max_lines={max_lines}); "
                "additional trailing lines on this page may have been omitted."
            )

        if seg.is_blank or not seg.lines:
            return PageV22PredictionResult(
                text="",
                lines=(),
                overall_confidence=0.0,
                is_blank=True,
                is_uncertain=True,
                rejection_reason=seg.blank_reason or "Blank input.",
                polarity=seg.polarity,
                num_lines=0,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                calibrated=self.thresholds.calibrated,
                segmentation_method=resolved_seg,
                segmentation_truncated=was_truncated,
                total_detected_lines=total_detected if total_detected is not None else 0,
                segmentation_warning=seg_warning,
            )

        line_results: list[SequenceV22PredictionResult] = []
        for reg in seg.lines:
            res = self._predict_preprocessed_strip(
                reg.preprocessed,
                bbox_xywh=reg.bbox_xywh,
                use_beam_search=use_beam_search,
                prep_ms=0.0,
            )
            line_results.append(res)

        non_empty_texts = [lr.text for lr in line_results if lr.text]
        full_text = "\n".join(non_empty_texts)
        weights = [max(1, len(lr.text)) for lr in line_results]
        overall_conf = float(
            np.average([lr.sequence_confidence for lr in line_results], weights=weights)
        )
        uncertain_lines = sum(1 for lr in line_results if lr.is_uncertain)
        page_uncertain = (
            (not full_text)
            or (overall_conf < self.thresholds.min_sequence_confidence)
            or (uncertain_lines == len(line_results))
            or was_truncated
        )
        rejection_reason = None
        if page_uncertain:
            reasons = [lr.rejection_reason for lr in line_results if lr.rejection_reason]
            if seg_warning and was_truncated:
                rejection_reason = seg_warning
            elif reasons:
                rejection_reason = reasons[0]
            else:
                rejection_reason = "Low multi-line transcription confidence."

        return PageV22PredictionResult(
            text=full_text,
            lines=tuple(line_results),
            overall_confidence=overall_conf,
            is_blank=False,
            is_uncertain=page_uncertain,
            rejection_reason=rejection_reason,
            polarity=seg.polarity,
            num_lines=len(line_results),
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            calibrated=self.thresholds.calibrated,
            segmentation_method=resolved_seg,
            segmentation_truncated=was_truncated,
            total_detected_lines=total_detected if total_detected is not None else len(line_results),
            segmentation_warning=seg_warning,
        )
