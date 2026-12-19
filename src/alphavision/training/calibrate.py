"""Validation-driven temperature scaling calibration and empirical rejection threshold tuning."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from alphavision.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_SEED,
    NUM_CLASSES,
    VAL_FRACTION,
)
from alphavision.data.dataset import EMNISTArrayDataset, load_emnist_splits
from alphavision.data.transforms import EvalLetterTransform
from alphavision.models.cnn import AlphaVisionCNN
from alphavision.preprocessing.pipeline import preprocess_image


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Compute Expected Calibration Error (ECE) over confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def multiclass_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared error against one-hot labels)."""
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def negative_log_likelihood(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Compute mean NLL for temperature-scaled logits."""
    scaled = torch.from_numpy(logits / float(temperature)).to(torch.float64)
    target = torch.from_numpy(labels).to(torch.long)
    return float(F.cross_entropy(scaled, target).item())


def softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax."""
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def generate_validation_ood_images(
    count_per_type: int = 200,
    seed: int = 1001,
) -> list[tuple[str, np.ndarray]]:
    """Synthesize diverse non-letter out-of-distribution probes for validation tuning."""
    rng = np.random.default_rng(seed)
    probes: list[tuple[str, np.ndarray]] = []
    size = 128

    # 1. Dense random scribbles
    for _ in range(count_per_type):
        canvas = np.full((size, size), 255, dtype=np.uint8)
        n_strokes = int(rng.integers(4, 10))
        for _s in range(n_strokes):
            pts = rng.integers(14, size - 14, size=(int(rng.integers(4, 9)), 2))
            cv2.polylines(
                canvas, [pts], isClosed=False, color=0, thickness=int(rng.integers(2, 6))
            )
        probes.append(("scribble", canvas))

    # 2. Geometric shapes / checkerboards / grids
    for i in range(count_per_type):
        canvas = np.full((size, size), 255, dtype=np.uint8)
        mode = i % 4
        if mode == 0:
            # Filled solid square/rect
            x0, y0 = rng.integers(20, 45, size=2)
            x1, y1 = rng.integers(80, 110, size=2)
            cv2.rectangle(canvas, (int(x0), int(y0)), (int(x1), int(y1)), 0, -1)
        elif mode == 1:
            # Checkerboard
            cell = int(rng.choice([16, 20, 24]))
            for r in range(0, size, cell):
                for c in range(0, size, cell):
                    if ((r // cell) + (c // cell)) % 2 == 0:
                        canvas[r : r + cell, c : c + cell] = 0
        elif mode == 2:
            # Concentric bullseye rings
            center = (size // 2, size // 2)
            for rad in range(12, 56, 14):
                cv2.circle(canvas, center, rad, 0, thickness=3)
        else:
            # Grid lines
            for pos in range(20, size - 10, int(rng.integers(16, 28))):
                cv2.line(canvas, (10, pos), (size - 10, pos), 0, 2)
                cv2.line(canvas, (pos, 10), (pos, size - 10), 0, 2)
        probes.append(("geometric", canvas))

    # 3. Random noise textures
    for i in range(count_per_type):
        if i % 2 == 0:
            noise = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
        else:
            noise = np.clip(rng.normal(128, 60, size=(size, size)), 0, 255).astype(np.uint8)
        probes.append(("noise", noise))

    # 4. Multi-character horizontal strings (violates single-letter assumption)
    for _ in range(count_per_type):
        canvas = np.full((size, 240), 255, dtype=np.uint8)
        word = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), size=int(rng.integers(3, 5))))
        cv2.putText(
            canvas,
            word,
            (12, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            float(rng.uniform(1.5, 2.1)),
            0,
            thickness=int(rng.integers(3, 6)),
            lineType=cv2.LINE_AA,
        )
        probes.append(("multi_char", canvas))

    # 5. Multiple disconnected fragments / dashed scatter
    for _ in range(count_per_type):
        canvas = np.full((size, size), 255, dtype=np.uint8)
        for _d in range(int(rng.integers(10, 25))):
            cx, cy = rng.integers(12, size - 12, size=2)
            r = int(rng.integers(2, 6))
            cv2.circle(canvas, (int(cx), int(cy)), r, 0, -1)
        probes.append(("scatter", canvas))

    return probes


@torch.no_grad()
def _collect_logits_and_features(
    model: AlphaVisionCNN,
    tensors: torch.Tensor,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list = []
    feats_list = []
    for start in range(0, len(tensors), batch_size):
        batch = tensors[start : start + batch_size].to(memory_format=torch.channels_last)
        logits, feats = model.forward_with_features(batch)
        logits_list.append(logits.detach().cpu().numpy())
        feats_list.append(feats.detach().cpu().numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(feats_list, axis=0)


def _compute_metrics_from_outputs(
    logits: np.ndarray,
    features: np.ndarray,
    prototypes: np.ndarray,
    temperature: float,
) -> dict[str, np.ndarray]:
    probs = softmax_probs(logits, temperature=temperature)
    sorted_probs = np.sort(probs, axis=1)
    max_prob = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    clipped = np.clip(probs, 1e-12, 1.0)
    norm_entropy = -np.sum(clipped * np.log(clipped), axis=1) / math.log(NUM_CLASSES)

    max_logit = np.max(logits, axis=1, keepdims=True)
    logit_energy = np.squeeze(max_logit, axis=1) + np.log(
        np.sum(np.exp(logits - max_logit), axis=1)
    )

    feat_norms = np.linalg.norm(features, axis=1, keepdims=True)
    norm_feats = features / np.maximum(feat_norms, 1e-12)
    proto_sims = norm_feats @ prototypes.T
    max_proto_cosine = np.max(proto_sims, axis=1)

    return {
        "probs": probs,
        "preds": np.argmax(probs, axis=1),
        "max_prob": max_prob,
        "margin": margin,
        "norm_entropy": norm_entropy,
        "logit_energy": logit_energy,
        "max_proto_cosine": max_proto_cosine,
    }


def _save_calibration_plots(
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    val_labels: np.ndarray,
    risk_coverage_sweep: list[dict[str, float]],
    id_proto: np.ndarray,
    ood_proto: np.ndarray,
    chosen_conf: float,
    chosen_proto: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # 1. Reliability diagram
    bins = np.linspace(0.0, 1.0, 11)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for label_name, p_arr, style in [
        ("Uncalibrated (T=1.0)", raw_probs, "--o"),
        ("Calibrated (Temp-Scaled)", cal_probs, "-s"),
    ]:
        confs = p_arr.max(axis=1)
        accs = (p_arr.argmax(axis=1) == val_labels).astype(np.float64)
        bin_accs = []
        for i in range(10):
            mask = (confs >= bins[i]) & (confs <= bins[i + 1] if i == 9 else confs < bins[i + 1])
            bin_accs.append(float(np.mean(accs[mask])) if np.any(mask) else np.nan)
        axes[0].plot(centers, bin_accs, style, label=label_name)
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.6, label="Perfect calibration")
    axes[0].set_title("Validation Reliability Diagram")
    axes[0].set_xlabel("Predicted Confidence")
    axes[0].set_ylabel("Empirical Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # 2. Risk-Coverage sweep
    covs = [r["coverage"] * 100.0 for r in risk_coverage_sweep]
    sel_accs = [r["selective_accuracy"] * 100.0 for r in risk_coverage_sweep]
    axes[1].plot(covs, sel_accs, "-o", color="#1f77b4")
    axes[1].set_title("Validation Accuracy vs. Coverage")
    axes[1].set_xlabel("Accepted ID Coverage (%)")
    axes[1].set_ylabel("Selective Accuracy (%)")
    axes[1].axvline(
        next(
            (r["coverage"] * 100.0 for r in risk_coverage_sweep if abs(r["threshold"] - chosen_conf) < 1e-6),
            covs[len(covs) // 2],
        ),
        color="#d62728",
        linestyle="--",
        label=f"Chosen conf >= {chosen_conf:.2f}",
    )
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # 3. ID vs OOD Prototype Cosine Similarity
    axes[2].hist(id_proto, bins=40, density=True, alpha=0.6, label="Validation ID (EMNIST)")
    if len(ood_proto) > 0:
        axes[2].hist(ood_proto, bins=40, density=True, alpha=0.6, label="Validation OOD Probes")
    axes[2].axvline(chosen_proto, color="#d62728", linestyle="--", label=f"Threshold {chosen_proto:.3f}")
    axes[2].set_title("ID vs. OOD Feature Cosine Similarity")
    axes[2].set_xlabel("Max Cosine Similarity to Class Prototype")
    axes[2].set_ylabel("Density")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def calibrate_and_find_thresholds(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    data_dir: Path = DATA_DIR,
    val_fraction: float = VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit temperature scaling and determine empirical rejection thresholds using validation data."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_config"]
    norm_mean = float(ckpt["normalization"]["mean"])
    norm_std = float(ckpt["normalization"]["std"])
    prototypes = np.asarray(ckpt["class_prototypes"], dtype=np.float32)

    model = AlphaVisionCNN(**model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(memory_format=torch.channels_last)
    model.eval()

    splits = load_emnist_splits(
        data_dir=data_dir, val_fraction=val_fraction, seed=seed, download=False
    )
    val_ds = EMNISTArrayDataset(
        splits.val_images,
        splits.val_labels,
        transform=EvalLetterTransform(norm_mean=norm_mean, norm_std=norm_std),
    )
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    val_logits_list, val_feats_list = [], []
    with torch.no_grad():
        for x, _ in val_loader:
            x = x.to(memory_format=torch.channels_last)
            logits, feats = model.forward_with_features(x)
            val_logits_list.append(logits.cpu().numpy())
            val_feats_list.append(feats.cpu().numpy())
    val_logits = np.concatenate(val_logits_list, axis=0)
    val_feats = np.concatenate(val_feats_list, axis=0)
    val_labels = splits.val_labels

    # 1. Fit Temperature Scaling on validation logits
    raw_probs = softmax_probs(val_logits, temperature=1.0)
    raw_nll = negative_log_likelihood(val_logits, val_labels, temperature=1.0)
    raw_ece = expected_calibration_error(raw_probs, val_labels)
    raw_brier = multiclass_brier_score(raw_probs, val_labels)

    opt_res = minimize_scalar(
        lambda t: negative_log_likelihood(val_logits, val_labels, temperature=t),
        bounds=(0.2, 5.0),
        method="bounded",
    )
    temperature = float(opt_res.x)
    cal_metrics_id = _compute_metrics_from_outputs(
        val_logits, val_feats, prototypes, temperature=temperature
    )
    cal_probs = cal_metrics_id["probs"]
    cal_nll = negative_log_likelihood(val_logits, val_labels, temperature=temperature)
    cal_ece = expected_calibration_error(cal_probs, val_labels)
    cal_brier = multiclass_brier_score(cal_probs, val_labels)

    val_correct = cal_metrics_id["preds"] == val_labels
    val_acc = float(np.mean(val_correct))

    # 2. Validation Risk-Coverage sweep to determine confidence threshold
    candidate_confs = [round(0.35 + 0.05 * i, 2) for i in range(12)]  # 0.35 .. 0.90
    risk_coverage_sweep: list[dict[str, float]] = []
    for tau in candidate_confs:
        accepted = cal_metrics_id["max_prob"] >= tau
        cov = float(np.mean(accepted))
        sel_acc = float(np.mean(val_correct[accepted])) if np.any(accepted) else 1.0
        err_mask = ~val_correct
        err_caught = float(np.mean(~accepted[err_mask])) if np.any(err_mask) else 1.0
        risk_coverage_sweep.append(
            {
                "threshold": tau,
                "coverage": round(cov, 4),
                "selective_accuracy": round(sel_acc, 4),
                "error_catch_rate": round(err_caught, 4),
            }
        )

    # Choose lowest confidence threshold achieving >=97.5% selective accuracy (or >=97%)
    # while keeping >=85% coverage; fallback to highest (selective_acc * coverage)
    target_candidates = [
        r for r in risk_coverage_sweep if r["selective_accuracy"] >= 0.975 and r["coverage"] >= 0.85
    ]
    if not target_candidates:
        target_candidates = [
            r for r in risk_coverage_sweep if r["selective_accuracy"] >= 0.965 and r["coverage"] >= 0.80
        ]
    if target_candidates:
        chosen_conf_row = max(target_candidates, key=lambda r: r["coverage"])
    else:
        chosen_conf_row = max(
            risk_coverage_sweep, key=lambda r: r["selective_accuracy"] * r["coverage"]
        )
    conf_threshold = float(chosen_conf_row["threshold"])

    # Margin & Entropy thresholds from validation ID correct vs misclassified distributions
    # Pick margin threshold from sweep that catches ambiguous errors with <=2% extra false rejects on high-conf correct
    correct_margins = cal_metrics_id["margin"][val_correct]
    correct_entropies = cal_metrics_id["norm_entropy"][val_correct]
    margin_sweep = []
    for m_tau in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]:
        rej_correct = float(np.mean(correct_margins < m_tau))
        rej_errors = float(np.mean(cal_metrics_id["margin"][~val_correct] < m_tau))
        margin_sweep.append(
            {
                "threshold": m_tau,
                "correct_id_reject_rate": round(rej_correct, 4),
                "error_catch_rate": round(rej_errors, 4),
            }
        )
    valid_margins = [r for r in margin_sweep if r["correct_id_reject_rate"] <= 0.03]
    margin_threshold = float(
        max(valid_margins, key=lambda r: r["error_catch_rate"])["threshold"]
        if valid_margins
        else 0.10
    )

    entropy_sweep = []
    for e_tau in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        rej_correct = float(np.mean(correct_entropies > e_tau))
        rej_errors = float(np.mean(cal_metrics_id["norm_entropy"][~val_correct] > e_tau))
        entropy_sweep.append(
            {
                "threshold": e_tau,
                "correct_id_reject_rate": round(rej_correct, 4),
                "error_catch_rate": round(rej_errors, 4),
            }
        )
    valid_entropies = [r for r in entropy_sweep if r["correct_id_reject_rate"] <= 0.035]
    entropy_threshold = float(
        max(valid_entropies, key=lambda r: r["error_catch_rate"])["threshold"]
        if valid_entropies
        else 0.45
    )

    # 3. Validation OOD probe evaluation & threshold selection
    ood_raw = generate_validation_ood_images(count_per_type=200, seed=1001)
    ood_tensors = []
    ood_types_nonblank = []
    ood_pre_rejected = 0
    for kind, img in ood_raw:
        prep = preprocess_image(img, norm_mean=norm_mean, norm_std=norm_std)
        if prep.is_blank or (prep.diagnostics and prep.diagnostics.excessive_clutter) or prep.tensor is None:
            ood_pre_rejected += 1
        else:
            ood_tensors.append(prep.tensor)
            ood_types_nonblank.append(kind)

    ood_tensor_batch = torch.stack(ood_tensors, dim=0)
    ood_logits, ood_feats = _collect_logits_and_features(model, ood_tensor_batch)
    ood_metrics = _compute_metrics_from_outputs(
        ood_logits, ood_feats, prototypes, temperature=temperature
    )

    # AUROC on ID vs non-blank OOD
    y_ood = np.concatenate(
        [np.ones(len(val_logits), dtype=np.int32), np.zeros(len(ood_logits), dtype=np.int32)]
    )
    auroc_proto = float(
        roc_auc_score(
            y_ood,
            np.concatenate([cal_metrics_id["max_proto_cosine"], ood_metrics["max_proto_cosine"]]),
        )
    )
    auroc_energy = float(
        roc_auc_score(
            y_ood,
            np.concatenate([cal_metrics_id["logit_energy"], ood_metrics["logit_energy"]]),
        )
    )

    # Sweep prototype cosine threshold constrained to <= 3% false rejection on valid ID
    proto_candidates = np.quantile(cal_metrics_id["max_proto_cosine"][val_correct], [0.005, 0.01, 0.015, 0.02, 0.025, 0.03])
    proto_sweep = []
    for pt in proto_candidates:
        pt_f = float(pt)
        id_fpr = float(np.mean(cal_metrics_id["max_proto_cosine"][val_correct] < pt_f))
        ood_tpr = float(np.mean(ood_metrics["max_proto_cosine"] < pt_f))
        proto_sweep.append(
            {
                "threshold": round(pt_f, 4),
                "correct_id_false_reject": round(id_fpr, 4),
                "nonblank_ood_reject_rate": round(ood_tpr, 4),
            }
        )
    proto_candidates_valid = [r for r in proto_sweep if r["correct_id_false_reject"] <= 0.031]
    proto_row = max(
        proto_candidates_valid or proto_sweep,
        key=lambda r: r["nonblank_ood_reject_rate"],
    )
    proto_threshold = float(proto_row["threshold"])

    energy_candidates = np.quantile(cal_metrics_id["logit_energy"][val_correct], [0.005, 0.01, 0.015, 0.02, 0.025, 0.03])
    energy_sweep = []
    for et in energy_candidates:
        et_f = float(et)
        id_fpr = float(np.mean(cal_metrics_id["logit_energy"][val_correct] < et_f))
        ood_tpr = float(np.mean(ood_metrics["logit_energy"] < et_f))
        energy_sweep.append(
            {
                "threshold": round(et_f, 4),
                "correct_id_false_reject": round(id_fpr, 4),
                "nonblank_ood_reject_rate": round(ood_tpr, 4),
            }
        )
    energy_candidates_valid = [r for r in energy_sweep if r["correct_id_false_reject"] <= 0.031]
    energy_row = max(
        energy_candidates_valid or energy_sweep,
        key=lambda r: r["nonblank_ood_reject_rate"],
    )
    energy_threshold = float(energy_row["threshold"])

    # Combined validation performance of the full rejection gate
    def _gate_accept(m: dict[str, np.ndarray]) -> np.ndarray:
        return (
            (m["max_prob"] >= conf_threshold)
            & (m["margin"] >= margin_threshold)
            & (m["norm_entropy"] <= entropy_threshold)
            & (m["max_proto_cosine"] >= proto_threshold)
            & (m["logit_energy"] >= energy_threshold)
        )

    id_accepted = _gate_accept(cal_metrics_id)
    id_coverage = float(np.mean(id_accepted))
    id_selective_acc = float(np.mean(val_correct[id_accepted]))

    ood_accepted = _gate_accept(ood_metrics)
    total_ood = len(ood_raw)
    ood_rejected_total = ood_pre_rejected + int(np.sum(~ood_accepted))
    ood_rejection_rate = float(ood_rejected_total / max(1, total_ood))

    calibration_report = {
        "temperature": round(temperature, 6),
        "validation_calibration": {
            "val_samples": int(len(val_labels)),
            "val_accuracy": round(val_acc, 5),
            "raw_nll": round(raw_nll, 5),
            "calibrated_nll": round(cal_nll, 5),
            "raw_ece": round(raw_ece, 5),
            "calibrated_ece": round(cal_ece, 5),
            "raw_brier": round(raw_brier, 5),
            "calibrated_brier": round(cal_brier, 5),
        },
        "thresholds": {
            "confidence_min": round(conf_threshold, 4),
            "margin_min": round(margin_threshold, 4),
            "entropy_max": round(entropy_threshold, 4),
            "proto_cosine_min": round(proto_threshold, 4),
            "logit_energy_min": round(energy_threshold, 4),
        },
        "validation_gate_summary": {
            "id_coverage": round(id_coverage, 4),
            "id_selective_accuracy": round(id_selective_acc, 4),
            "ood_total_probes": int(total_ood),
            "ood_pre_rejected": int(ood_pre_rejected),
            "ood_model_rejected": int(np.sum(~ood_accepted)),
            "ood_overall_rejection_rate": round(ood_rejection_rate, 4),
            "ood_auroc_proto_cosine": round(auroc_proto, 4),
            "ood_auroc_logit_energy": round(auroc_energy, 4),
        },
        "experiments": {
            "risk_coverage_sweep": risk_coverage_sweep,
            "margin_sweep": margin_sweep,
            "entropy_sweep": entropy_sweep,
            "proto_cosine_sweep": proto_sweep,
            "logit_energy_sweep": energy_sweep,
        },
    }

    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_path.write_text(json.dumps(calibration_report, indent=2), encoding="utf-8")

    _save_calibration_plots(
        raw_probs=raw_probs,
        cal_probs=cal_probs,
        val_labels=val_labels,
        risk_coverage_sweep=risk_coverage_sweep,
        id_proto=cal_metrics_id["max_proto_cosine"],
        ood_proto=ood_metrics["max_proto_cosine"],
        chosen_conf=conf_threshold,
        chosen_proto=proto_threshold,
        out_path=ARTIFACTS_DIR / "calibration_and_rejection.png",
    )

    print(
        f"Calibration done: T={temperature:.4f} | "
        f"ECE {raw_ece:.4f} -> {cal_ece:.4f} | NLL {raw_nll:.4f} -> {cal_nll:.4f} | "
        f"ID cov={id_coverage*100:.2f}% sel_acc={id_selective_acc*100:.2f}% | "
        f"Val OOD rejection={ood_rejection_rate*100:.2f}%",
        flush=True,
    )
    return calibration_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate AlphaVision confidence & rejection.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CALIBRATION_PATH)
    args = parser.parse_args()
    calibrate_and_find_thresholds(
        checkpoint_path=args.checkpoint,
        calibration_path=args.output,
    )
