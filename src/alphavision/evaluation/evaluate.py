"""Independent test-set evaluation, calibration checks, and generalization stress tests."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from alphavision.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_EVALUATION_REPORT_PATH,
    DEFAULT_SEED,
    LETTERS,
    VAL_FRACTION,
)
from alphavision.data.dataset import EMNISTArrayDataset, load_emnist_splits
from alphavision.data.transforms import EvalLetterTransform
from alphavision.inference.predictor import AlphaVisionPredictor
from alphavision.training.calibrate import (
    expected_calibration_error,
    generate_validation_ood_images,
    multiclass_brier_score,
    negative_log_likelihood,
    softmax_probs,
)


def _discover_handwriting_fonts() -> list[Path]:
    """Discover available handwriting/print TTF fonts for independent stress testing."""
    search_dirs: list[Path] = []
    if "WINDIR" in os.environ:
        search_dirs.append(Path(os.environ["WINDIR"]) / "Fonts")
    search_dirs.extend([Path("/usr/share/fonts"), Path("/Library/Fonts"), Path("/System/Library/Fonts")])

    candidates = [
        "Inkfree.ttf",
        "segoepr.ttf",
        "segoesc.ttf",
        "BRADHITC.TTF",
        "mvboli.ttf",
        "comic.ttf",
        "arial.ttf",
        "DejaVuSans.ttf",
    ]
    found: list[Path] = []
    for font_dir in search_dirs:
        if not font_dir.exists():
            continue
        for name in candidates:
            p = font_dir / name
            if p.exists():
                found.append(p)
    return found


def _render_letter_sample(
    letter: str,
    canvas_size: int,
    font_size: int,
    font_path: Path | None,
    rng: np.random.Generator,
    stroke_thickness: int = 0,
    angle_deg: float = 0.0,
    offset: tuple[int, int] = (0, 0),
    light_on_dark: bool = False,
    noisy_paper: bool = False,
    transparent_rgba: bool = False,
) -> Image.Image | np.ndarray:
    """Render a synthetic unseen handwritten-style letter image under controlled conditions."""
    bg = 25 if light_on_dark else 245
    fg = 240 if light_on_dark else 20

    if transparent_rgba:
        pil = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(pil)
        rgba_fg = (240, 240, 240, 255) if light_on_dark else (15, 15, 15, 255)
        if font_path is not None:
            font = ImageFont.truetype(str(font_path), font_size)
            draw.text(
                (canvas_size // 2 + offset[0], canvas_size // 2 + offset[1]),
                letter,
                fill=rgba_fg,
                font=font,
                anchor="mm",
                stroke_width=stroke_thickness,
                stroke_fill=rgba_fg,
            )
            return pil.rotate(angle_deg, resample=Image.Resampling.BILINEAR)

    arr = np.full((canvas_size, canvas_size), bg, dtype=np.uint8)
    if font_path is not None:
        pil = Image.fromarray(arr, mode="L")
        draw = ImageDraw.Draw(pil)
        font = ImageFont.truetype(str(font_path), font_size)
        draw.text(
            (canvas_size // 2 + offset[0], canvas_size // 2 + offset[1]),
            letter,
            fill=fg,
            font=font,
            anchor="mm",
            stroke_width=stroke_thickness,
            stroke_fill=fg,
        )
        arr = np.asarray(pil, dtype=np.uint8)
    else:
        scale = max(0.7, font_size / 32.0)
        thick = max(1, stroke_thickness + 2)
        text_size, _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, scale, thick)
        org = (
            max(2, (canvas_size - text_size[0]) // 2 + offset[0]),
            min(canvas_size - 4, (canvas_size + text_size[1]) // 2 + offset[1]),
        )
        cv2.putText(
            arr,
            letter,
            org,
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            scale,
            fg,
            thickness=thick,
            lineType=cv2.LINE_AA,
        )

    if abs(angle_deg) > 0.1:
        mat = cv2.getRotationMatrix2D((canvas_size / 2.0, canvas_size / 2.0), angle_deg, 1.0)
        arr = cv2.warpAffine(
            arr,
            mat,
            (canvas_size, canvas_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=bg,
        )

    if noisy_paper:
        # Add directional lighting shadow gradient and Gaussian camera sensor grain
        yy, xx = np.mgrid[0:canvas_size, 0:canvas_size].astype(np.float32)
        gradient = -38.0 * (xx / canvas_size) - 22.0 * (yy / canvas_size) + 25.0
        grain = rng.normal(0.0, 8.5, size=(canvas_size, canvas_size)).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + gradient + grain, 0, 255).astype(np.uint8)

    return arr


def _run_generalization_stress_suite(
    predictor: AlphaVisionPredictor,
    seed: int = 2025,
) -> dict[str, Any]:
    """Evaluate end-to-end preprocessing + model across unseen styles, sizes, thicknesses, backgrounds."""
    rng = np.random.default_rng(seed)
    fonts = _discover_handwriting_fonts()

    scenarios = [
        ("thin_strokes", dict(canvas_size=160, font_size=92, stroke_thickness=0, light_on_dark=False, noisy_paper=False, transparent_rgba=False, angle_range=5.0, offcenter=6)),
        ("thick_strokes", dict(canvas_size=160, font_size=92, stroke_thickness=6, light_on_dark=False, noisy_paper=False, transparent_rgba=False, angle_range=5.0, offcenter=6)),
        ("small_offcenter", dict(canvas_size=240, font_size=44, stroke_thickness=1, light_on_dark=False, noisy_paper=False, transparent_rgba=False, angle_range=6.0, offcenter=45)),
        ("tilted_handwriting", dict(canvas_size=160, font_size=90, stroke_thickness=1, light_on_dark=False, noisy_paper=False, transparent_rgba=False, angle_range=11.0, offcenter=8)),
        ("light_on_dark", dict(canvas_size=160, font_size=90, stroke_thickness=2, light_on_dark=True, noisy_paper=False, transparent_rgba=False, angle_range=6.0, offcenter=8)),
        ("noisy_shadow_paper", dict(canvas_size=180, font_size=95, stroke_thickness=2, light_on_dark=False, noisy_paper=True, transparent_rgba=False, angle_range=6.0, offcenter=8)),
        ("rgba_transparent_png", dict(canvas_size=160, font_size=90, stroke_thickness=2, light_on_dark=False, noisy_paper=False, transparent_rgba=True, angle_range=5.0, offcenter=6)),
    ]

    results: dict[str, Any] = {}
    for scenario_name, params in scenarios:
        total = 0
        top1_correct = 0
        accepted_count = 0
        accepted_correct = 0

        # Test all 26 letters across multiple fonts/variations (52 samples per scenario)
        for rep in range(2):
            for letter in LETTERS:
                font_path = fonts[(total + rep) % len(fonts)] if fonts else None
                angle = float(rng.uniform(-params["angle_range"], params["angle_range"]))
                off_x = int(rng.integers(-params["offcenter"], params["offcenter"] + 1))
                off_y = int(rng.integers(-params["offcenter"], params["offcenter"] + 1))
                sample = _render_letter_sample(
                    letter=letter,
                    canvas_size=params["canvas_size"],
                    font_size=params["font_size"],
                    font_path=font_path,
                    rng=rng,
                    stroke_thickness=params["stroke_thickness"],
                    angle_deg=angle,
                    offset=(off_x, off_y),
                    light_on_dark=params["light_on_dark"],
                    noisy_paper=params["noisy_paper"],
                    transparent_rgba=params["transparent_rgba"],
                )
                # Round-trip through PNG or JPEG bytes to test file decoding paths too
                if isinstance(sample, np.ndarray):
                    pil_obj = Image.fromarray(sample, mode="L")
                else:
                    pil_obj = sample
                buf = io.BytesIO()
                ext = ".png" if (params["transparent_rgba"] or total % 2 == 0) else ".jpg"
                if ext == ".jpg":
                    pil_obj.convert("RGB").save(buf, format="JPEG", quality=90)
                else:
                    pil_obj.save(buf, format="PNG")
                buf.seek(0)

                pred = predictor.predict_image(buf.getvalue(), filename=f"sample{ext}")
                total += 1
                if pred.top_candidate_letter == letter:
                    top1_correct += 1
                if pred.is_accepted:
                    accepted_count += 1
                    if pred.predicted_letter == letter:
                        accepted_correct += 1

        results[scenario_name] = {
            "samples": total,
            "raw_top1_accuracy": round(top1_correct / max(1, total), 4),
            "accepted_coverage": round(accepted_count / max(1, total), 4),
            "selective_accuracy": (
                round(accepted_correct / accepted_count, 4) if accepted_count > 0 else None
            ),
        }

    # Independent unseen OOD + Blank rejection test (seed=2025, separate from val seed=1001)
    ood_probes = generate_validation_ood_images(count_per_type=60, seed=seed)
    # Add explicit blank images (solid white, solid black, transparent, faint noise)
    blank_samples = [
        ("blank", np.full((128, 128), 255, dtype=np.uint8)),
        ("blank", np.zeros((128, 128), dtype=np.uint8)),
        ("blank", np.full((128, 128), 200, dtype=np.uint8)),
    ] * 20
    all_ood = ood_probes + blank_samples
    ood_by_type: dict[str, dict[str, int]] = {}
    for kind, img in all_ood:
        stats = ood_by_type.setdefault(kind, {"total": 0, "rejected": 0})
        stats["total"] += 1
        pred = predictor.predict_image(img)
        if not pred.is_accepted:
            stats["rejected"] += 1

    results["independent_ood_rejection"] = {
        kind: {
            "total": s["total"],
            "rejected": s["rejected"],
            "rejection_rate": round(s["rejected"] / max(1, s["total"]), 4),
        }
        for kind, s in ood_by_type.items()
    }
    return results


def _save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")
    ticks = np.arange(len(LETTERS))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(LETTERS)
    ax.set_yticklabels(LETTERS)
    ax.set_xlabel("Predicted Letter")
    ax.set_ylabel("True Letter")
    ax.set_title("EMNIST Letters Independent Test Confusion Matrix (20,800 samples)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    report_path: Path = DEFAULT_EVALUATION_REPORT_PATH,
    data_dir: Path = DATA_DIR,
    val_fraction: float = VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full independent evaluation on EMNIST test split and out-of-dataset stress tests."""
    predictor = AlphaVisionPredictor.from_artifacts(
        checkpoint_path=checkpoint_path, calibration_path=calibration_path
    )
    splits = load_emnist_splits(
        data_dir=data_dir, val_fraction=val_fraction, seed=seed, download=False
    )

    test_ds = EMNISTArrayDataset(
        splits.test_images,
        splits.test_labels,
        transform=EvalLetterTransform(
            norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
        ),
    )
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    all_logits = []
    all_probs = []
    all_preds = []
    all_margins = []
    all_entropies = []
    all_energies = []
    all_protos = []

    with torch.no_grad():
        for x, _ in test_loader:
            x_cl = x.to(predictor.device, memory_format=torch.channels_last)
            raw_logits, _ = predictor.model.forward_with_features(x_cl)
            all_logits.append(raw_logits.cpu().numpy())

            scores = predictor.score_tensor_batch(x)
            all_probs.append(scores["probs"])
            all_preds.append(scores["preds"])
            all_margins.append(scores["margin"])
            all_entropies.append(scores["norm_entropy"])
            all_energies.append(scores["logit_energy"])
            all_protos.append(scores["max_proto_cosine"])

    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    preds_np = np.concatenate(all_preds, axis=0)
    margins_np = np.concatenate(all_margins, axis=0)
    entropies_np = np.concatenate(all_entropies, axis=0)
    energies_np = np.concatenate(all_energies, axis=0)
    protos_np = np.concatenate(all_protos, axis=0)
    y_true = splits.test_labels

    # Top-1 and Top-3 accuracy
    top1_acc = float(np.mean(preds_np == y_true))
    top3_idx = np.argsort(-probs_np, axis=1)[:, :3]
    top3_acc = float(np.mean([y_true[i] in top3_idx[i] for i in range(len(y_true))]))
    macro_f1 = float(f1_score(y_true, preds_np, average="macro"))

    # Calibration metrics on untouched test set (before vs after validation temperature)
    uncal_probs = softmax_probs(logits_np, temperature=1.0)
    test_raw_ece = expected_calibration_error(uncal_probs, y_true)
    test_cal_ece = expected_calibration_error(probs_np, y_true)
    test_raw_nll = negative_log_likelihood(logits_np, y_true, temperature=1.0)
    test_cal_nll = negative_log_likelihood(
        logits_np, y_true, temperature=predictor.calibration.temperature
    )
    test_raw_brier = multiclass_brier_score(uncal_probs, y_true)
    test_cal_brier = multiclass_brier_score(probs_np, y_true)

    # Selective accuracy & coverage under frozen validation thresholds
    thr = predictor.calibration
    max_probs = probs_np.max(axis=1)
    accepted_mask = (
        (max_probs >= thr.confidence_min)
        & (margins_np >= thr.margin_min)
        & (entropies_np <= thr.entropy_max)
        & (protos_np >= thr.proto_cosine_min)
        & (energies_np >= thr.logit_energy_min)
    )
    test_coverage = float(np.mean(accepted_mask))
    test_selective_acc = float(np.mean(preds_np[accepted_mask] == y_true[accepted_mask]))

    cm = confusion_matrix(y_true, preds_np, labels=list(range(len(LETTERS))))
    cls_rep = classification_report(
        y_true, preds_np, target_names=list(LETTERS), output_dict=True, zero_division=0
    )
    per_class = {
        letter: {
            "precision": round(float(cls_rep[letter]["precision"]), 4),
            "recall": round(float(cls_rep[letter]["recall"]), 4),
            "f1": round(float(cls_rep[letter]["f1-score"]), 4),
            "support": int(cls_rep[letter]["support"]),
        }
        for letter in LETTERS
    }

    _save_confusion_matrix_plot(cm, ARTIFACTS_DIR / "confusion_matrix.png")

    stress_suite = _run_generalization_stress_suite(predictor, seed=2025)

    report = {
        "emnist_test_metrics": {
            "test_samples": int(len(y_true)),
            "top1_accuracy": round(top1_acc, 5),
            "top3_accuracy": round(top3_acc, 5),
            "macro_f1": round(macro_f1, 5),
            "selective_coverage": round(test_coverage, 5),
            "selective_accuracy": round(test_selective_acc, 5),
            "raw_ece": round(test_raw_ece, 5),
            "calibrated_ece": round(test_cal_ece, 5),
            "raw_nll": round(test_raw_nll, 5),
            "calibrated_nll": round(test_cal_nll, 5),
            "raw_brier": round(test_raw_brier, 5),
            "calibrated_brier": round(test_cal_brier, 5),
        },
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
        "generalization_stress_suite": stress_suite,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"EMNIST Test ({len(y_true):,}): Top-1={top1_acc*100:.2f}%, Top-3={top3_acc*100:.2f}%, "
        f"Macro-F1={macro_f1:.4f}, Selective Acc={test_selective_acc*100:.2f}% "
        f"@ Coverage={test_coverage*100:.2f}% | ECE {test_raw_ece:.4f} -> {test_cal_ece:.4f}",
        flush=True,
    )
    for sc_name, sc_vals in stress_suite.items():
        if sc_name != "independent_ood_rejection":
            print(
                f"  Stress [{sc_name}]: raw_top1={sc_vals['raw_top1_accuracy']*100:.1f}%, "
                f"cov={sc_vals['accepted_coverage']*100:.1f}%, "
                f"sel_acc={(sc_vals['selective_accuracy'] or 0)*100:.1f}%",
                flush=True,
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AlphaVision on EMNIST test & stress suite.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_EVALUATION_REPORT_PATH)
    args = parser.parse_args()
    evaluate_model(
        checkpoint_path=args.checkpoint,
        calibration_path=args.calibration,
        report_path=args.output,
    )
