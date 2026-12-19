"""Validation-only confidence calibration and OOD rejection threshold estimation for AlphaVision 2.2."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from alphavision.data.v22_dataset import (
    V22_CACHE_DIR,
    V22SampleRecord,
    V22SequenceDataset,
    V22WidthBucketBatchSampler,
    prepare_gnhk_v22_cache,
    prepare_iam_line_cache,
    prepare_synthetic_v22_cache,
    v22_collate_fn,
)
from alphavision.evaluation.sequence_metrics import (
    align_predicted_characters,
    compute_binary_calibration_metrics,
)
from alphavision.inference.v22_predictor import (
    AlphaVisionV22Predictor,
    V22CalibrationThresholds,
    calibrate_char_score,
    calibrate_sequence_score,
    decode_v22_ctc_prefix_beam_search,
    forced_align_v22_ctc_spans,
    indices_to_v22_text,
)
from alphavision.preprocessing.v22 import preprocess_v22_image
from alphavision.v22_config import (
    DEFAULT_CRNN_V22_CALIBRATION_PATH,
    DEFAULT_CRNN_V22_CAL_PLOT_PATH,
    DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    DEFAULT_SEED,
    V22_BLANK_INDEX,
    V22_INDEX_TO_CHAR,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _fit_platt_1d(
    features: np.ndarray,
    labels: np.ndarray,
    l2_reg: float = 1e-5,
    init_w: float = 6.0,
    init_b: float = -3.0,
) -> tuple[float, float]:
    """Fit 1D logistic regression (coef, intercept) via lightly stabilized L-BFGS."""
    if features.size < 8 or len(np.unique(labels)) < 2:
        return float(init_w), float(init_b)

    x_t = torch.tensor(features, dtype=torch.float64)
    y_t = torch.tensor(labels, dtype=torch.float64)
    w = torch.tensor([init_w], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([init_b], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.8, max_iter=200, tolerance_grad=1e-8)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = w * x_t + b
        loss = F.binary_cross_entropy_with_logits(logits, y_t) + l2_reg * (w * w + 0.05 * b * b).sum()
        loss.backward()
        return loss

    opt.step(closure)
    coef = float(np.clip(w.item(), 0.25, 24.0))
    intercept = float(np.clip(b.item(), -22.0, 8.0))
    return coef, intercept


def _build_validation_ood_samples(seed: int = DEFAULT_SEED, n_per_kind: int = 24) -> list[np.ndarray]:
    """Generate purely out-of-distribution/garbage validation images (no character ink)."""
    rng = np.random.default_rng(seed + 777)
    samples: list[np.ndarray] = []

    for _ in range(n_per_kind):
        # 1. Pure textured background noise
        arr = np.clip(rng.normal(220, 22, size=(96, 320)), 0, 255).astype(np.uint8)
        samples.append(arr)

        # 2. Random dense ink scribbles / zigzags overlapping heavily
        scrib = np.full((110, 340), 248, dtype=np.uint8)
        for _ in range(18):
            p1 = (int(rng.integers(10, 330)), int(rng.integers(10, 100)))
            p2 = (int(rng.integers(10, 330)), int(rng.integers(10, 100)))
            cv2.line(scrib, p1, p2, int(rng.integers(10, 50)), int(rng.integers(2, 6)))
        samples.append(scrib)

        # 3. Solid thick rectangular / circular ink blob clutter
        blob = np.full((100, 280), 245, dtype=np.uint8)
        for _ in range(4):
            cx, cy = int(rng.integers(40, 240)), int(rng.integers(25, 75))
            cv2.circle(blob, (cx, cy), int(rng.integers(16, 32)), 20, -1)
        samples.append(blob)

    return samples


def _plot_reliability_diagram(
    seq_probs: np.ndarray,
    seq_labels: np.ndarray,
    output_path: Path,
) -> None:
    bins = np.linspace(0.0, 1.0, 11)
    bin_accs: list[float] = []
    bin_confs: list[float] = []
    bin_centers: list[float] = []
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (seq_probs >= lo) & (seq_probs <= hi if i == 9 else seq_probs < hi)
        if np.any(mask):
            bin_confs.append(float(seq_probs[mask].mean()))
            bin_accs.append(float(seq_labels[mask].mean()))
            bin_centers.append(0.5 * (lo + hi))

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    if bin_confs:
        ax.plot(bin_confs, bin_accs, marker="o", linewidth=2, label="AlphaVision 2.2 Val")
    ax.set_xlabel("Calibrated Sequence Confidence")
    ax.set_ylabel("Empirical Exact-Match Accuracy")
    ax.set_title("AlphaVision 2.2 Reliability Diagram (Validation Only)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def run_v22_calibration(
    *,
    checkpoint_path: Path = DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    calibration_output_path: Path = DEFAULT_CRNN_V22_CALIBRATION_PATH,
    plot_output_path: Path = DEFAULT_CRNN_V22_CAL_PLOT_PATH,
    cache_root: Path = V22_CACHE_DIR,
    permissive_only: bool = False,
    max_iam_val: int = 800,
    max_gnhk_val_pages: int = 60,
    num_synth_val: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit temperature scaling, Platt char/sequence calibration, and OOD thresholds on validation sets only."""
    predictor = AlphaVisionV22Predictor.from_artifacts(
        checkpoint_path=checkpoint_path,
        calibration_path=calibration_output_path,  # OK if missing; falls back cleanly
    )

    val_records: list[V22SampleRecord] = []
    if not permissive_only:
        val_records.extend(prepare_iam_line_cache("val", cache_root=cache_root, max_samples=max_iam_val))
    val_records.extend(
        prepare_gnhk_v22_cache(
            "val",
            cache_root=cache_root,
            include_words=True,
            include_lines=True,
            max_pages=max_gnhk_val_pages,
        )
    )
    val_records.extend(
        prepare_synthetic_v22_cache(
            "val",
            num_samples=num_synth_val,
            seed=seed + 29,
            cache_root=cache_root,
        )
    )
    if not val_records:
        raise RuntimeError("No validation records available for v2.2 calibration.")

    ds = V22SequenceDataset(
        val_records,
        cache_root=cache_root,
        norm_mean=predictor.norm_mean,
        norm_std=predictor.norm_std,
        augment=False,
    )
    sampler = V22WidthBucketBatchSampler(val_records, shuffle=False, seed=seed)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=v22_collate_fn)

    collected_logits: list[np.ndarray] = []
    collected_texts: list[str] = []
    for batch in loader:
        logits_tbc = predictor.infer_logits(batch["images"], valid_widths=batch["valid_widths"])
        in_lens = predictor.model.output_lengths(batch["valid_widths"]).tolist()
        for bi, ref_text in enumerate(batch["texts"]):
            tv = min(logits_tbc.shape[0], int(in_lens[bi]))
            collected_logits.append(logits_tbc[:tv, bi, :])
            collected_texts.append(ref_text)

    # 1. Decode & align validation sequences ONCE at T=1.0, then sweep temperature quickly
    from alphavision.evaluation.sequence_metrics import levenshtein_distance

    decoded_cache: list[tuple[np.ndarray, list[tuple[int, int, int, float]], list[int], int, float]] = []
    for logits_tc, ref_text in zip(collected_logits, collected_texts):
        lp1 = F.log_softmax(torch.from_numpy(logits_tc), dim=-1).numpy()
        dec_idx = decode_v22_ctc_prefix_beam_search(lp1, beam_width=6, blank_prune_threshold=0.992)
        pred_text = indices_to_v22_text(dec_idx)
        spans = forced_align_v22_ctc_spans(lp1, dec_idx)
        correct_flags = align_predicted_characters(pred_text, ref_text)
        cer = float(levenshtein_distance(pred_text, ref_text)) / float(max(len(ref_text), 1))
        decoded_cache.append((logits_tc, spans, correct_flags, 1 if pred_text == ref_text else 0, cer))

    best_temp = 1.0
    best_nll = float("inf")
    best_c_feats: list[float] = []
    best_c_labels: list[int] = []
    seq_labels: list[int] = [item[3] for item in decoded_cache]
    seq_cers: list[float] = [item[4] for item in decoded_cache]

    for cand_t in (0.75, 0.90, 1.00, 1.15, 1.30, 1.50, 1.80, 2.10):
        c_raw_feats: list[float] = []
        c_labels: list[int] = []
        nll_sum = 0.0
        n_chars = 0

        for logits_tc, spans, correct_flags, _, _ in decoded_cache:
            probs = torch.softmax(torch.from_numpy(logits_tc / cand_t), dim=-1).numpy()
            for span_idx, is_correct in enumerate(correct_flags):
                if span_idx < len(spans):
                    cls_idx, sf, ef, _ = spans[span_idx]
                    peak_p = float(np.max(probs[sf : ef + 1, cls_idx]))
                    p_clip = float(np.clip(peak_p, 1e-4, 1.0 - 1e-4))
                    logit_feat = math.log(p_clip / (1.0 - p_clip)) * 0.35 + p_clip
                    c_raw_feats.append(logit_feat)
                    c_labels.append(int(is_correct))
                    nll_sum += -math.log(p_clip if is_correct else (1.0 - p_clip))
                    n_chars += 1

        avg_nll = nll_sum / float(max(n_chars, 1))
        if avg_nll < best_nll:
            best_nll = avg_nll
            best_temp = cand_t
            best_c_feats = c_raw_feats
            best_c_labels = c_labels

    c_coef, c_intercept = _fit_platt_1d(
        np.asarray(best_c_feats, dtype=np.float64),
        np.asarray(best_c_labels, dtype=np.float64),
        l2_reg=1e-5,
        init_w=2.0,
        init_b=-1.0,
    )

    # 2. Compute sequence-level combined feature using cached alignments at best_temp
    seq_feats: list[float] = []
    id_confs: list[float] = []
    id_entropies: list[float] = []
    id_blanks: list[float] = []

    temp_thresholds = V22CalibrationThresholds(
        temperature=best_temp,
        char_platt_coef=c_coef,
        char_platt_intercept=c_intercept,
    )
    for logits_tc, spans, _, _, _ in decoded_cache:
        lp = F.log_softmax(torch.from_numpy(logits_tc / best_temp), dim=-1).numpy()
        probs = np.exp(lp)
        ent = float(np.mean(-np.sum(probs * lp, axis=-1)))
        blank_r = float(np.mean(np.argmax(lp, axis=-1) == V22_BLANK_INDEX))
        char_cal = [
            calibrate_char_score(float(np.max(probs[sf : ef + 1, cls_idx])), temp_thresholds)
            for cls_idx, sf, ef, _ in spans
        ]
        if char_cal:
            ent_term = max(0.0, 1.0 - ent / 1.35)
            s_feat = 0.65 * float(np.mean(char_cal)) + 0.20 * float(np.min(char_cal)) + 0.15 * ent_term
        else:
            s_feat = 0.0
        seq_feats.append(s_feat)
        id_entropies.append(ent)
        id_blanks.append(blank_r)

    s_coef, s_intercept = _fit_platt_1d(
        np.asarray(seq_feats, dtype=np.float64),
        np.asarray(seq_labels, dtype=np.float64),
        l2_reg=1e-5,
        init_w=10.0,
        init_b=-8.0,
    )

    fitted = V22CalibrationThresholds(
        temperature=best_temp,
        char_platt_coef=c_coef,
        char_platt_intercept=c_intercept,
        seq_platt_coef=s_coef,
        seq_platt_intercept=s_intercept,
        calibrated=True,
        calibration_source="rwth_iam_val+gnhk_val+synth_val",
    )

    for logits_tc, spans, _, _, _ in decoded_cache:
        lp = F.log_softmax(torch.from_numpy(logits_tc / best_temp), dim=-1).numpy()
        probs = np.exp(lp)
        ent = float(np.mean(-np.sum(probs * lp, axis=-1)))
        char_cal = [
            calibrate_char_score(float(np.max(probs[sf : ef + 1, cls_idx])), fitted)
            for cls_idx, sf, ef, _ in spans
        ]
        id_confs.append(calibrate_sequence_score(char_cal, ent, fitted))

    id_confs_arr = np.asarray(id_confs, dtype=np.float64)
    seq_labels_arr = np.asarray(seq_labels, dtype=np.int32)
    seq_cers_arr = np.asarray(seq_cers, dtype=np.float64)
    cal_metrics = compute_binary_calibration_metrics(id_confs_arr, seq_labels_arr)

    # 3. Validation OOD samples -> empirically select rejection thresholds
    ood_imgs = _build_validation_ood_samples(seed=seed)
    ood_confs: list[float] = []
    ood_entropies: list[float] = []
    ood_blank_flags = 0
    for arr in ood_imgs:
        prep = preprocess_v22_image(arr)
        if prep.is_blank or prep.tensor_chw is None or prep.foreground_density < 0.004:
            ood_blank_flags += 1
            ood_confs.append(0.0)
            ood_entropies.append(2.0)
            continue
        x = torch.from_numpy(prep.tensor_chw).unsqueeze(0)
        vw = torch.tensor([prep.valid_width], dtype=torch.long)
        logits_tbc = predictor.infer_logits(x, valid_widths=vw)
        tv = max(1, min(logits_tbc.shape[0], (prep.valid_width + 3) // 4))
        lp = F.log_softmax(torch.from_numpy(logits_tbc[:tv, 0, :] / best_temp), dim=-1).numpy()
        probs = np.exp(lp)
        ent = float(np.mean(-np.sum(probs * lp, axis=-1)))
        dec_idx = decode_v22_ctc_prefix_beam_search(lp, beam_width=6, blank_prune_threshold=0.992)
        spans = forced_align_v22_ctc_spans(lp, dec_idx)
        char_cal = [calibrate_char_score(sp[3], fitted) for sp in spans]
        ood_confs.append(calibrate_sequence_score(char_cal, ent, fitted))
        ood_entropies.append(ent)

    # Select min_sequence_confidence maximizing Youden J between clean/usable sequences and OOD/severe failures
    neg_pool = np.concatenate([id_confs_arr[seq_cers_arr > 0.50], np.asarray(ood_confs, dtype=np.float64)])
    pos_pool = id_confs_arr[(seq_labels_arr == 1) | (seq_cers_arr <= 0.25)]
    best_thresh = 0.25
    best_j = -1.0
    if pos_pool.size > 0 and neg_pool.size > 0:
        for cand_th in np.linspace(0.08, 0.70, 32):
            tpr = float(np.mean(pos_pool >= cand_th))
            fpr = float(np.mean(neg_pool >= cand_th))
            j_score = tpr - fpr
            if j_score > best_j:
                best_j = j_score
                best_thresh = float(cand_th)

    id_max_ent = float(np.percentile(id_entropies, 95.0)) if id_entropies else 1.35
    id_max_blank = min(0.985, float(np.percentile(id_blanks, 98.0)) + 0.02) if id_blanks else 0.96

    final_thresholds = V22CalibrationThresholds(
        version="2.2",
        temperature=best_temp,
        char_platt_coef=c_coef,
        char_platt_intercept=c_intercept,
        seq_platt_coef=s_coef,
        seq_platt_intercept=s_intercept,
        min_sequence_confidence=round(best_thresh, 4),
        min_char_confidence=round(max(0.28, best_thresh - 0.08), 4),
        max_mean_entropy=round(max(0.85, id_max_ent), 4),
        max_blank_frame_ratio=round(id_max_blank, 4),
        min_foreground_density=0.004,
        beam_width=8,
        blank_prune_threshold=0.992,
        calibrated=True,
        calibration_source="permissive_val_only" if permissive_only else "rwth_iam_val+gnhk_val+synth_val",
    )

    payload = final_thresholds.to_dict()
    payload["validation_metrics"] = {
        "num_val_sequences": int(len(collected_texts)),
        "exact_match_rate_on_val": float(np.mean(seq_labels_arr)),
        "ood_samples": int(len(ood_imgs)),
        "ood_rejection_rate_at_threshold": float(
            np.mean([(c < final_thresholds.min_sequence_confidence) for c in ood_confs])
        ),
        **cal_metrics,
    }
    calibration_output_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_reliability_diagram(id_confs_arr, seq_labels_arr, plot_output_path)
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Calibrate AlphaVision 2.2 confidence on validation splits only")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CRNN_V22_CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CRNN_V22_CALIBRATION_PATH)
    parser.add_argument("--permissive-only", action="store_true")
    args = parser.parse_args(argv)

    summary = run_v22_calibration(
        checkpoint_path=args.checkpoint,
        calibration_output_path=args.output,
        permissive_only=bool(args.permissive_only),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
