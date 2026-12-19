"""Validation-driven calibration and uncertainty threshold search for AlphaVision 2.0 CRNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize, minimize_scalar

from alphavision.config import ARTIFACTS_DIR, DATA_DIR
from alphavision.data.sequence_dataset import FixedSequenceDataset
from alphavision.evaluation.sequence_metrics import (
    align_predicted_characters,
    compute_binary_calibration_metrics,
)
from alphavision.inference.sequence_predictor import (
    AlphaVisionSequencePredictor,
    CRNNCalibrationThresholds,
    compute_frame_uncertainty_signals,
    decode_ctc_greedy_with_spans,
    decode_ctc_prefix_beam_search,
    forced_align_ctc_spans,
)
from alphavision.models.crnn import AlphaVisionCRNN
from alphavision.sequence_config import (
    CTC_BLANK_INDEX,
    CTC_INDEX_TO_CHAR,
    DEFAULT_CRNN_CALIBRATION_PATH,
    DEFAULT_CRNN_CHECKPOINT_PATH,
    DEFAULT_CRNN_V21_CALIBRATION_PATH,
    DEFAULT_CRNN_V21_CHECKPOINT_PATH,
    SEQ_DATA_DIR,
    SEQ_NUM_CLASSES,
    SEQ_V21_DATA_DIR,
    SequencePreprocessProfile,
    encode_sequence_text,
)
from alphavision.training.train_crnn import (
    build_crnn_validation_datasets,
    iter_bucketed_sequence_batches,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_CRNN_CAL_PLOT_PATH: Path = ARTIFACTS_DIR / "crnn_calibration_reliability.png"
DEFAULT_CRNN_V21_CAL_PLOT_PATH: Path = ARTIFACTS_DIR / "crnn_calibration_reliability_v21.png"


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _logit_arr(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def fit_monotone_platt_scaling(
    raw_probs: np.ndarray,
    labels: np.ndarray,
    min_slope: float = 0.25,
    l2_anchor: float = 1e-3,
) -> tuple[float, float]:
    """Fit monotone Platt scaling sigmoid(a * logit(p) + b) gently anchored to identity (1, 0)."""
    if len(raw_probs) < 12 or np.unique(labels).size < 2:
        return 1.0, 0.0

    logits = _logit_arr(raw_probs.astype(np.float64))
    y = labels.astype(np.float64)

    def _loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        pred = np.clip(_sigmoid_arr(a * logits + b), 1e-6, 1.0 - 1e-6)
        nll = -np.mean(y * np.log(pred) + (1.0 - y) * np.log(1.0 - pred))
        reg = l2_anchor * ((a - 1.0) ** 2 + b**2)
        return float(nll + reg)

    res = minimize(
        _loss,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        bounds=[(min_slope, 4.0), (-4.0, 4.0)],
        method="L-BFGS-B",
    )
    if not res.success:
        return 1.0, 0.0
    return float(res.x[0]), float(res.x[1])


def generate_validation_sequence_ood_samples(
    seed: int = 4200,
    count_per_category: int = 24,
) -> list[tuple[Image.Image, str]]:
    """Create diverse non-alphabet / corrupted / scribble images for threshold validation."""
    rng = np.random.default_rng(seed)
    samples: list[tuple[Image.Image, str]] = []

    font_path = None
    for cand in ("arial.ttf", "consola.ttf"):
        p = Path(r"C:\Windows\Fonts") / cand
        if p.exists():
            font_path = p
            break

    for idx in range(count_per_category):
        # 1. Non-letter symbols & digits (e.g., 12345, !@#?+, 90/21)
        w, h = int(rng.integers(180, 340)), int(rng.integers(80, 140))
        img = Image.new("RGB", (w, h), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        pool = list("0123456789!@#$%&*+-=?/")
        txt = "".join(rng.choice(pool, size=int(rng.integers(3, 8))))
        if font_path is not None:
            font = ImageFont.truetype(str(font_path), size=int(rng.integers(34, 52)))
            draw.text((16, max(8, (h - 52) // 2)), txt, fill=(10, 10, 10), font=font)
        else:
            draw.text((20, h // 3), txt, fill=(10, 10, 10))
        samples.append((img, "ood_digits_symbols"))

        # 2. Random smooth scribbles & overlapping loops
        canvas = np.full((h, w), 255, dtype=np.uint8)
        n_pts = int(rng.integers(9, 18))
        xs = rng.integers(14, max(20, w - 14), size=n_pts)
        ys = rng.integers(12, max(18, h - 12), size=n_pts)
        for j in range(n_pts - 1):
            cv2.line(
                canvas,
                (int(xs[j]), int(ys[j])),
                (int(xs[j + 1]), int(ys[j + 1])),
                color=int(rng.integers(0, 40)),
                thickness=int(rng.integers(2, 6)),
            )
        samples.append((Image.fromarray(canvas, mode="L").convert("RGB"), "ood_scribbles"))

        # 3. Checkerboard & periodic grating patterns
        grid = np.full((h, w), 255, dtype=np.uint8)
        step = int(rng.integers(8, 22))
        for r in range(0, h, step):
            for c in range(0, w, step):
                if ((r // step) + (c // step)) % 2 == (idx % 2):
                    grid[r : r + step, c : c + step] = 20
        samples.append((Image.fromarray(grid, mode="L").convert("RGB"), "ood_checkerboard"))

        # 4. Random noise textures
        noise = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        samples.append((Image.fromarray(noise, mode="L").convert("RGB"), "ood_noise"))

        # 5. Geometric boxes / triangles / crosshairs
        geom = np.full((h, w), 255, dtype=np.uint8)
        for _ in range(int(rng.integers(2, 5))):
            x0, y0 = int(rng.integers(10, w // 2)), int(rng.integers(10, h // 2))
            x1, y1 = int(rng.integers(w // 2, w - 10)), int(rng.integers(h // 2, h - 10))
            cv2.rectangle(geom, (x0, y0), (x1, y1), color=10, thickness=int(rng.integers(2, 5)))
            cv2.line(geom, (x0, y0), (x1, y1), color=10, thickness=2)
        samples.append((Image.fromarray(geom, mode="L").convert("RGB"), "ood_geometry"))

    return samples


@torch.no_grad()
def _collect_validation_logits(
    model: AlphaVisionCRNN,
    val_datasets: dict[str, FixedSequenceDataset],
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    model.eval()
    cached: list[dict[str, Any]] = []
    for split_name, ds in val_datasets.items():
        for imgs, _concat_tgts, in_lens, _tgt_lens, texts in iter_bucketed_sequence_batches(
            ds, batch_size=batch_size, shuffle=False, bucket_multiplier=16
        ):
            logits, _ = model.forward_with_features(imgs, valid_steps=in_lens)
            max_steps = int(logits.size(0))
            eff_lens = in_lens.clamp(min=1, max=max_steps)
            logits_cpu = logits.detach().cpu()
            for i, txt in enumerate(texts):
                v_steps = int(eff_lens[i].item())
                cached.append(
                    {
                        "split": split_name,
                        "text": txt,
                        "target_ids": encode_sequence_text(txt),
                        "raw_logits": logits_cpu[:v_steps, i, :].clone(),
                    }
                )
    return cached


def _optimize_ctc_temperature(fit_items: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Find scalar T minimizing validation CTC NLL on padded mini-batches."""
    criterion = nn.CTCLoss(blank=CTC_BLANK_INDEX, reduction="sum", zero_infinity=True)
    # Pre-group in chunks of 64 for fast temperature search
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(fit_items), 64):
        chunk = fit_items[start : start + 64]
        max_t = max(int(it["raw_logits"].shape[0]) for it in chunk)
        padded = torch.zeros((max_t, len(chunk), SEQ_NUM_CLASSES), dtype=torch.float32)
        in_lens = torch.empty((len(chunk),), dtype=torch.long)
        tgt_lens = torch.empty((len(chunk),), dtype=torch.long)
        tgts = []
        for idx, it in enumerate(chunk):
            t_len = int(it["raw_logits"].shape[0])
            padded[:t_len, idx, :] = it["raw_logits"]
            in_lens[idx] = t_len
            tgt_tensor = torch.tensor(it["target_ids"], dtype=torch.long)
            tgt_lens[idx] = int(tgt_tensor.numel())
            tgts.append(tgt_tensor)
        batches.append((padded, torch.cat(tgts, dim=0), in_lens, tgt_lens))

    total_chars = max(1, sum(len(it["target_ids"]) for it in fit_items))

    def _eval_ctc_nll(temp: float) -> float:
        total = 0.0
        t_val = max(0.25, float(temp))
        for padded, concat_tgts, in_lens, tgt_lens in batches:
            log_probs = F.log_softmax(padded / t_val, dim=-1)
            loss = criterion(log_probs, concat_tgts, in_lens, tgt_lens)
            if torch.isfinite(loss):
                total += float(loss.item())
        return total / float(total_chars)

    nll_before = _eval_ctc_nll(1.0)
    opt = minimize_scalar(_eval_ctc_nll, bounds=(0.5, 3.0), method="bounded", options={"maxiter": 25})
    best_temp = float(opt.x) if opt.success else 1.0
    nll_after = _eval_ctc_nll(best_temp)
    if nll_after >= nll_before:
        return 1.0, nll_before, nll_before
    return best_temp, nll_before, nll_after


def _extract_char_and_seq_stats(
    items: list[dict[str, Any]],
    temperature: float,
    decode_mode: str = "beam_search",
    char_coef: float = 1.0,
    char_intercept: float = 0.0,
    seq_coef: float = 1.0,
    seq_intercept: float = 0.0,
) -> dict[str, Any]:
    char_raw_probs: list[float] = []
    char_cal_probs: list[float] = []
    char_correct: list[int] = []

    seq_geo_probs: list[float] = []
    seq_cal_probs: list[float] = []
    seq_correct: list[int] = []

    sample_signals: list[dict[str, Any]] = []

    temp = max(0.05, float(temperature))
    for it in items:
        raw_np = it["raw_logits"].numpy().astype(np.float64)
        scaled = raw_np / temp
        max_s = np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled - max_s)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        log_probs = (scaled - max_s) - np.log(np.sum(exp_s, axis=1, keepdims=True))

        active_entropy, mean_energy, _ = compute_frame_uncertainty_signals(raw_np, probs)
        g_ids, g_spans = decode_ctc_greedy_with_spans(probs)
        if decode_mode == "greedy":
            token_ids, spans = g_ids, g_spans
        else:
            token_ids, _ = decode_ctc_prefix_beam_search(log_probs, beam_width=6)
            spans = (
                g_spans
                if token_ids == g_ids and len(g_spans) == len(token_ids)
                else forced_align_ctc_spans(log_probs, token_ids)
            )

        pred_text = "".join(CTC_INDEX_TO_CHAR[t] for t in token_ids)
        target_text = it["text"]
        is_exact = int(pred_text == target_text)

        if not spans:
            sample_signals.append(
                {
                    "split": it["split"],
                    "exact_match": 0,
                    "empty": True,
                    "seq_conf": 0.0,
                    "min_char_conf": 0.0,
                    "active_entropy": active_entropy,
                    "mean_logit_energy": mean_energy,
                }
            )
            seq_geo_probs.append(1e-4)
            seq_cal_probs.append(1e-4)
            seq_correct.append(0)
            continue

        aligned = align_predicted_characters(pred_text, target_text)
        span_raw = []
        span_cal = []
        for pos, (tok, t0, t1) in enumerate(spans):
            raw_p = float(np.max(probs[t0 : t1 + 1, tok]))
            cal_p = (
                raw_p
                if abs(char_coef - 1.0) < 1e-6 and abs(char_intercept) < 1e-6
                else float(_sigmoid_arr(np.array([char_coef * _logit_arr(np.array([raw_p]))[0] + char_intercept]))[0])
            )
            span_raw.append(raw_p)
            span_cal.append(cal_p)
            char_raw_probs.append(raw_p)
            char_cal_probs.append(cal_p)
            char_correct.append(aligned[pos])

        geo_mean = float(np.exp(np.mean(np.log(np.clip(span_cal, 1e-6, 1.0)))))
        seq_cal = (
            geo_mean
            if abs(seq_coef - 1.0) < 1e-6 and abs(seq_intercept) < 1e-6
            else float(_sigmoid_arr(np.array([seq_coef * _logit_arr(np.array([geo_mean]))[0] + seq_intercept]))[0])
        )
        seq_geo_probs.append(geo_mean)
        seq_cal_probs.append(seq_cal)
        seq_correct.append(is_exact)

        sample_signals.append(
            {
                "split": it["split"],
                "exact_match": is_exact,
                "empty": False,
                "seq_conf": seq_cal,
                "min_char_conf": float(min(span_cal)),
                "active_entropy": active_entropy,
                "mean_logit_energy": mean_energy,
            }
        )

    return {
        "char_raw_probs": np.asarray(char_raw_probs, dtype=np.float64),
        "char_cal_probs": np.asarray(char_cal_probs, dtype=np.float64),
        "char_correct": np.asarray(char_correct, dtype=np.int64),
        "seq_geo_probs": np.asarray(seq_geo_probs, dtype=np.float64),
        "seq_cal_probs": np.asarray(seq_cal_probs, dtype=np.float64),
        "seq_correct": np.asarray(seq_correct, dtype=np.int64),
        "sample_signals": sample_signals,
    }


def _select_empirical_thresholds(
    id_signals: list[dict[str, Any]],
    ood_signals: list[dict[str, Any]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate validation ID vs Validation OOD trade-offs across candidate percentile rules."""
    correct_id = [s for s in id_signals if s["exact_match"] == 1 and not s["empty"]]
    all_id = [s for s in id_signals if not s["empty"]]
    if not correct_id:
        correct_id = all_id
    if not correct_id:
        defaults = {
            "min_sequence_confidence": 0.40,
            "min_char_confidence": 0.25,
            "max_active_entropy": 0.55,
            "max_logit_energy": -2.0,
        }
        return defaults, []

    seq_vals = np.array([s["seq_conf"] for s in correct_id], dtype=np.float64)
    min_ch_vals = np.array([s["min_char_conf"] for s in correct_id], dtype=np.float64)
    ent_vals = np.array([s["active_entropy"] for s in correct_id], dtype=np.float64)
    eng_vals = np.array([s["mean_logit_energy"] for s in correct_id], dtype=np.float64)

    candidates: list[dict[str, Any]] = []
    # Sweep joint operating points anchored on validation correct-ID empirical quantiles
    for q_pct in (1.0, 2.5, 5.0, 8.0, 12.0):
        min_seq = float(np.percentile(seq_vals, q_pct))
        min_ch = float(np.percentile(min_ch_vals, q_pct))
        max_ent = float(np.percentile(ent_vals, 100.0 - q_pct))
        max_eng = float(np.percentile(eng_vals, 100.0 - q_pct))

        def _is_accepted(s: dict[str, Any]) -> bool:
            if s.get("empty", False):
                return False
            return (
                s["seq_conf"] >= min_seq
                and s["min_char_conf"] >= min_ch
                and s["active_entropy"] <= max_ent
                and s["mean_logit_energy"] <= max_eng
            )

        clean_acc = [s for s in correct_id if _is_accepted(s)]
        all_acc = [s for s in id_signals if _is_accepted(s)]
        ood_rej = [s for s in ood_signals if not _is_accepted(s)]

        clean_retention = float(len(clean_acc)) / float(max(1, len(correct_id)))
        id_coverage = float(len(all_acc)) / float(max(1, len(id_signals)))
        selective_seq_acc = (
            float(sum(s["exact_match"] for s in all_acc)) / float(len(all_acc))
            if all_acc
            else 0.0
        )
        ood_rejection_rate = (
            float(len(ood_rej)) / float(len(ood_signals)) if ood_signals else 1.0
        )

        # Prefer high OOD rejection + strong selective accuracy while retaining >=88% clean ID
        feasible = clean_retention >= 0.88
        score = ood_rejection_rate + 0.45 * selective_seq_acc - (0.0 if feasible else 1.5)
        candidates.append(
            {
                "quantile_pct": q_pct,
                "min_sequence_confidence": round(min_seq, 4),
                "min_char_confidence": round(min_ch, 4),
                "max_active_entropy": round(max_ent, 4),
                "max_logit_energy": round(max_eng, 4),
                "clean_id_retention": round(clean_retention, 4),
                "id_coverage": round(id_coverage, 4),
                "selective_id_seq_accuracy": round(selective_seq_acc, 4),
                "ood_rejection_rate": round(ood_rejection_rate, 4),
                "feasible": feasible,
                "selection_score": round(score, 4),
            }
        )

    best = max(candidates, key=lambda row: row["selection_score"])
    chosen = {
        "min_sequence_confidence": float(best["min_sequence_confidence"]),
        "min_char_confidence": float(best["min_char_confidence"]),
        "max_active_entropy": float(best["max_active_entropy"]),
        "max_logit_energy": float(best["max_logit_energy"]),
    }
    return chosen, candidates


def _plot_crnn_calibration(
    char_before: dict[str, Any],
    char_after: dict[str, Any],
    seq_before: dict[str, Any],
    seq_after: dict[str, Any],
    id_signals: list[dict[str, Any]],
    ood_signals: list[dict[str, Any]],
    chosen_thresholds: dict[str, float],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    def _plot_rel(ax, before_m: dict[str, Any], after_m: dict[str, Any], title: str) -> None:
        ax.plot([0, 1], [0, 1], "--", color="#666666", label="Ideal")
        for m, label, col, marker in (
            (before_m, f"Uncalibrated (ECE={before_m['ece']:.3f})", "#c2410c", "o"),
            (after_m, f"Calibrated (ECE={after_m['ece']:.3f})", "#0f766e", "s"),
        ):
            bins = m.get("bins", [])
            if bins:
                xs = [b["avg_confidence"] for b in bins]
                ys = [b["empirical_accuracy"] for b in bins]
                ax.plot(xs, ys, marker=marker, color=col, linewidth=1.8, label=label)
        ax.set_title(title)
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    _plot_rel(axes[0], char_before, char_after, "Character Confidence Reliability")
    _plot_rel(axes[1], seq_before, seq_after, "Sequence Confidence Reliability")

    ax_ood = axes[2]
    id_eng = [s["mean_logit_energy"] for s in id_signals if not s.get("empty", False)]
    ood_eng = [s["mean_logit_energy"] for s in ood_signals if s.get("reaches_model", False)]
    if id_eng:
        ax_ood.hist(id_eng, bins=24, alpha=0.6, density=True, label="Validation ID", color="#0f766e")
    if ood_eng:
        ax_ood.hist(ood_eng, bins=20, alpha=0.6, density=True, label="Validation OOD", color="#b91c1c")
    ax_ood.axvline(
        chosen_thresholds["max_logit_energy"],
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({chosen_thresholds['max_logit_energy']:.2f})",
    )
    ax_ood.set_title("ID vs OOD Logit Energy Distribution")
    ax_ood.set_xlabel("Mean Logit Energy (-logsumexp)")
    ax_ood.set_ylabel("Density")
    ax_ood.grid(alpha=0.3)
    ax_ood.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def calibrate_crnn_model(
    checkpoint_path: Path = DEFAULT_CRNN_CHECKPOINT_PATH,
    calibration_path: Path = DEFAULT_CRNN_CALIBRATION_PATH,
    plot_path: Path = DEFAULT_CRNN_CAL_PLOT_PATH,
    val_datasets: dict[str, FixedSequenceDataset] | None = None,
    val_samples_per_split: int = 1200,
    decode_mode: str = "beam_search",
    seed: int = 42,
    data_dir: Path = DATA_DIR,
    seq_dir: Path = SEQ_DATA_DIR,
) -> dict[str, Any]:
    """Calibrate frame temperature, char/seq confidence scaling, and rejection thresholds."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("model_config", {})
    model = AlphaVisionCRNN(
        num_classes=int(cfg.get("num_classes", SEQ_NUM_CLASSES)),
        hidden_size=int(cfg.get("hidden_size", 128)),
        num_lstm_layers=int(cfg.get("num_lstm_layers", 2)),
        dropout=float(cfg.get("dropout", 0.25)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    norm_mean = float(ckpt.get("norm_mean", 0.5))
    norm_std = float(ckpt.get("norm_std", 0.5))
    include_iam = bool(ckpt.get("include_iam", True))
    profile = SequencePreprocessProfile.from_dict(ckpt.get("preprocess_profile"))
    eff_seq_dir = (
        SEQ_V21_DATA_DIR
        if (seq_dir == SEQ_DATA_DIR and profile.name == "v21")
        else seq_dir
    )

    if val_datasets is None:
        val_datasets = build_crnn_validation_datasets(
            norm_mean=norm_mean,
            norm_std=norm_std,
            include_iam=include_iam,
            val_samples_per_split=val_samples_per_split,
            seed=seed,
            data_dir=data_dir,
            seq_dir=eff_seq_dir,
            download=False,
            profile=profile,
        )

    cached_items = _collect_validation_logits(model, val_datasets, batch_size=32)
    rng = np.random.default_rng(seed + 11)
    perm = rng.permutation(len(cached_items))
    mid = max(1, len(perm) // 2)
    fit_items = [cached_items[int(i)] for i in perm[:mid]]
    select_items = [cached_items[int(i)] for i in perm[mid:]] or fit_items

    # 1. Fit CTC frame temperature strictly on fit_items
    best_temp, nll_before, nll_after = _optimize_ctc_temperature(fit_items)

    # 2. Fit monotone Platt calibration refinement on fit_items (characters + sequence exact match)
    fit_raw_stats = _extract_char_and_seq_stats(fit_items, temperature=best_temp, decode_mode=decode_mode)
    cand_char_a, cand_char_b = fit_monotone_platt_scaling(
        fit_raw_stats["char_raw_probs"], fit_raw_stats["char_correct"]
    )
    cand_seq_a, cand_seq_b = fit_monotone_platt_scaling(
        fit_raw_stats["seq_geo_probs"], fit_raw_stats["seq_correct"]
    )

    # Verify strictly on holdout select_items whether Platt refinement improves NLL & ECE
    sel_uncal = _extract_char_and_seq_stats(select_items, temperature=1.0, decode_mode=decode_mode)
    sel_temp_only = _extract_char_and_seq_stats(select_items, temperature=best_temp, decode_mode=decode_mode)
    sel_full_cal = _extract_char_and_seq_stats(
        select_items,
        temperature=best_temp,
        decode_mode=decode_mode,
        char_coef=cand_char_a,
        char_intercept=cand_char_b,
        seq_coef=cand_seq_a,
        seq_intercept=cand_seq_b,
    )

    char_m_uncal = compute_binary_calibration_metrics(sel_uncal["char_raw_probs"], sel_uncal["char_correct"])
    char_m_temp = compute_binary_calibration_metrics(sel_temp_only["char_raw_probs"], sel_temp_only["char_correct"])
    char_m_platt = compute_binary_calibration_metrics(sel_full_cal["char_cal_probs"], sel_full_cal["char_correct"])

    if char_m_platt["nll"] < char_m_temp["nll"]:
        char_coef, char_intercept = cand_char_a, cand_char_b
        char_after_metrics = char_m_platt
    else:
        char_coef, char_intercept = 1.0, 0.0
        char_after_metrics = char_m_temp

    seq_m_uncal = compute_binary_calibration_metrics(sel_uncal["seq_geo_probs"], sel_uncal["seq_correct"])
    seq_m_temp = compute_binary_calibration_metrics(sel_temp_only["seq_geo_probs"], sel_temp_only["seq_correct"])
    seq_m_platt = compute_binary_calibration_metrics(sel_full_cal["seq_cal_probs"], sel_full_cal["seq_correct"])

    if seq_m_platt["nll"] < seq_m_temp["nll"]:
        seq_coef, seq_intercept = cand_seq_a, cand_seq_b
        seq_after_metrics = seq_m_platt
    else:
        seq_coef, seq_intercept = 1.0, 0.0
        seq_after_metrics = seq_m_temp

    sel_final = _extract_char_and_seq_stats(
        select_items,
        temperature=best_temp,
        decode_mode=decode_mode,
        char_coef=char_coef,
        char_intercept=char_intercept,
        seq_coef=seq_coef,
        seq_intercept=seq_intercept,
    )

    # 3. Collect Validation OOD signals through the full pipeline (preprocess + CRNN)
    temp_thresholds = CRNNCalibrationThresholds(
        temperature=best_temp,
        char_cal_coef=char_coef,
        char_cal_intercept=char_intercept,
        seq_cal_coef=seq_coef,
        seq_cal_intercept=seq_intercept,
        min_sequence_confidence=0.0,
        min_char_confidence=0.0,
        max_active_entropy=10.0,
        max_logit_energy=1e6,
    )
    probe_predictor = AlphaVisionSequencePredictor(
        model=model,
        thresholds=temp_thresholds,
        norm_mean=norm_mean,
        norm_std=norm_std,
        decode_mode=decode_mode,
        profile=profile,
    )

    ood_items = generate_validation_sequence_ood_samples(seed=seed + 4200, count_per_category=24)
    ood_signals: list[dict[str, Any]] = []
    for ood_img, category in ood_items:
        res = probe_predictor.predict(ood_img)
        pre_rejected = res.status in {"blank", "rejected_layout", "rejected_clutter"} or not res.characters
        ood_signals.append(
            {
                "category": category,
                "reaches_model": not pre_rejected,
                "empty": pre_rejected,
                "seq_conf": res.sequence_confidence,
                "min_char_conf": res.min_char_confidence,
                "active_entropy": res.active_entropy,
                "mean_logit_energy": res.mean_logit_energy,
            }
        )

    chosen_thresholds, threshold_ablation = _select_empirical_thresholds(
        id_signals=sel_final["sample_signals"],
        ood_signals=ood_signals,
    )

    _plot_crnn_calibration(
        char_before=char_m_uncal,
        char_after=char_after_metrics,
        seq_before=seq_m_uncal,
        seq_after=seq_after_metrics,
        id_signals=sel_final["sample_signals"],
        ood_signals=ood_signals,
        chosen_thresholds=chosen_thresholds,
        output_path=plot_path,
    )

    payload = {
        "temperature": round(best_temp, 6),
        "char_cal_coef": round(char_coef, 6),
        "char_cal_intercept": round(char_intercept, 6),
        "seq_cal_coef": round(seq_coef, 6),
        "seq_cal_intercept": round(seq_intercept, 6),
        "min_sequence_confidence": chosen_thresholds["min_sequence_confidence"],
        "min_char_confidence": chosen_thresholds["min_char_confidence"],
        "max_active_entropy": chosen_thresholds["max_active_entropy"],
        "max_logit_energy": chosen_thresholds["max_logit_energy"],
        "decode_mode": decode_mode,
        "ctc_nll_fit_before": round(nll_before, 4),
        "ctc_nll_fit_after": round(nll_after, 4),
        "char_calibration_holdout": {
            "before": char_m_uncal,
            "after": char_after_metrics,
        },
        "sequence_calibration_holdout": {
            "before": seq_m_uncal,
            "after": seq_after_metrics,
        },
        "validation_ood_summary": {
            "total_ood_samples": len(ood_signals),
            "pre_rejected_by_layout_or_blank": sum(1 for s in ood_signals if s["empty"]),
            "reached_crnn_count": sum(1 for s in ood_signals if s["reaches_model"]),
        },
        "threshold_experiments": threshold_ablation,
    }
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Saved CRNN calibration to {calibration_path} | T={best_temp:.3f} | "
        f"Char ECE {char_m_uncal['ece']:.4f}->{char_after_metrics['ece']:.4f} | "
        f"Seq ECE {seq_m_uncal['ece']:.4f}->{seq_after_metrics['ece']:.4f} | "
        f"thresholds={chosen_thresholds}",
        flush=True,
    )
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate AlphaVision CRNN on validation data.")
    parser.add_argument("--profile", choices=("v20", "v21"), default="v20")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--calibration-path", type=Path, default=None)
    parser.add_argument("--plot-path", type=Path, default=None)
    parser.add_argument("--val-samples", type=int, default=1200)
    parser.add_argument("--decode-mode", choices=("beam_search", "greedy"), default="beam_search")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    is_v21 = args.profile == "v21"
    checkpoint_path = args.checkpoint_path or (
        DEFAULT_CRNN_V21_CHECKPOINT_PATH if is_v21 else DEFAULT_CRNN_CHECKPOINT_PATH
    )
    calibration_path = args.calibration_path or (
        DEFAULT_CRNN_V21_CALIBRATION_PATH if is_v21 else DEFAULT_CRNN_CALIBRATION_PATH
    )
    plot_path = args.plot_path or (
        DEFAULT_CRNN_V21_CAL_PLOT_PATH if is_v21 else DEFAULT_CRNN_CAL_PLOT_PATH
    )
    calibrate_crnn_model(
        checkpoint_path=checkpoint_path,
        calibration_path=calibration_path,
        plot_path=plot_path,
        val_samples_per_split=args.val_samples,
        decode_mode=args.decode_mode,
        seed=args.seed,
        seq_dir=SEQ_V21_DATA_DIR if is_v21 else SEQ_DATA_DIR,
    )


if __name__ == "__main__":
    main()
