"""Independent evaluation benchmark, lexicon-bias audit, and stress suite for AlphaVision 2.0 CRNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from alphavision.config import DATA_DIR
from alphavision.data.sequence_dataset import (
    FixedSequenceDataset,
    SequenceSampleRecord,
    prepare_gnhk_crops,
    prepare_iam_line_test_crops,
    prepare_iam_word_crops,
)
from alphavision.data.synthetic_sequences import (
    ENGLISH_SEED_WORDS,
    CursiveFontSequenceRenderer,
    EMNISTByClassSequenceComposer,
    sample_unbiased_text,
)
from alphavision.evaluation.sequence_metrics import (
    align_predicted_characters,
    compute_binary_calibration_metrics,
    compute_sequence_metrics,
    levenshtein_distance,
)
from alphavision.inference.sequence_predictor import AlphaVisionSequencePredictor
from alphavision.preprocessing._base import InvalidImageError
from alphavision.preprocessing.sequence import normalize_sequence_strip
from alphavision.sequence_config import (
    DEFAULT_CRNN_CALIBRATION_PATH,
    DEFAULT_CRNN_CHECKPOINT_PATH,
    DEFAULT_CRNN_EVAL_PATH,
    DEFAULT_CRNN_V21_CALIBRATION_PATH,
    DEFAULT_CRNN_V21_CHECKPOINT_PATH,
    DEFAULT_CRNN_V21_EVAL_PATH,
    SEQ_CNN_STRIDE,
    SEQ_DATA_DIR,
    SEQ_V21_DATA_DIR,
    SequencePreprocessProfile,
)

MANDATORY_ARBITRARY_PROBES: tuple[str, ...] = (
    "QXMPZ",
    "aBcDe",
    "lloo",
    "rnvv",
    "xQzPm",
    "hello world",
    "Alpha Vision",
)


def _evaluate_dataset_benchmark(
    predictor: AlphaVisionSequencePredictor,
    dataset: FixedSequenceDataset,
    decode_mode: str = "beam_search",
    max_failure_examples: int = 5,
) -> dict[str, Any]:
    """Evaluate predictions, calibration, selective coverage, and failures on one split."""
    preds: list[str] = []
    targets: list[str] = []
    accepted_flags: list[bool] = []
    char_confs: list[float] = []
    char_labels: list[int] = []
    seq_confs: list[float] = []
    seq_labels: list[int] = []
    failures: list[dict[str, Any]] = []

    for idx in range(len(dataset)):
        tensor, _tgt_tensor, target_text = dataset[idx]
        valid_steps = max(1, int(tensor.shape[-1]) // SEQ_CNN_STRIDE)
        res = predictor.predict_tensor(
            tensor,
            valid_steps=valid_steps,
            valid_width=int(tensor.shape[-1]),
            decode_mode=decode_mode,
        )
        pred_text = res.raw_decoded_text
        preds.append(pred_text)
        targets.append(target_text)
        accepted_flags.append(not res.is_uncertain)

        is_exact = int(pred_text == target_text)
        seq_confs.append(float(res.sequence_confidence))
        seq_labels.append(is_exact)

        if res.characters:
            aligned = align_predicted_characters(pred_text, target_text)
            for cp, ok in zip(res.characters, aligned):
                char_confs.append(float(cp.confidence))
                char_labels.append(int(ok))

        if not is_exact and len(failures) < max_failure_examples:
            failures.append(
                {
                    "target": target_text,
                    "predicted": pred_text,
                    "edit_distance": levenshtein_distance(pred_text, target_text),
                    "sequence_confidence": round(float(res.sequence_confidence), 4),
                    "is_uncertain": bool(res.is_uncertain),
                }
            )

    metrics = compute_sequence_metrics(preds, targets)
    accepted_pairs = [
        (p, t) for p, t, keep in zip(preds, targets, accepted_flags) if keep
    ]
    coverage = float(len(accepted_pairs)) / float(max(1, len(targets)))
    selective_metrics = (
        compute_sequence_metrics([p for p, _ in accepted_pairs], [t for _, t in accepted_pairs])
        if accepted_pairs
        else {"cer": 0.0, "seq_accuracy": 0.0, "total_samples": 0}
    )

    char_cal = compute_binary_calibration_metrics(char_confs, char_labels)
    seq_cal = compute_binary_calibration_metrics(seq_confs, seq_labels)

    return {
        **metrics,
        "decode_mode": decode_mode,
        "coverage": round(coverage, 4),
        "accepted_samples": int(len(accepted_pairs)),
        "rejected_as_uncertain": int(len(targets) - len(accepted_pairs)),
        "selective_cer": selective_metrics["cer"],
        "selective_seq_accuracy": selective_metrics["seq_accuracy"],
        "char_calibration": {
            "count": char_cal["count"],
            "ece": round(float(char_cal["ece"]), 4),
            "mce": round(float(char_cal["mce"]), 4),
            "brier": round(float(char_cal["brier"]), 4),
            "empirical_accuracy": round(float(char_cal["empirical_accuracy"]), 4),
            "mean_confidence": round(float(char_cal["mean_confidence"]), 4),
        },
        "sequence_calibration": {
            "count": seq_cal["count"],
            "ece": round(float(seq_cal["ece"]), 4),
            "mce": round(float(seq_cal["mce"]), 4),
            "brier": round(float(seq_cal["brier"]), 4),
            "empirical_accuracy": round(float(seq_cal["empirical_accuracy"]), 4),
            "mean_confidence": round(float(seq_cal["mean_confidence"]), 4),
        },
        "failure_examples": failures,
    }


def _permute_preserving_spaces(text: str, rng: np.random.Generator) -> str:
    """Scramble letters within each word token while preserving exact character multiset and length."""
    words = text.split(" ")
    out_words: list[str] = []
    for w in words:
        chars = list(w)
        if len(chars) >= 2:
            for _ in range(8):
                perm = rng.permutation(len(chars))
                cand = "".join(chars[int(i)] for i in perm)
                if cand != w:
                    out_words.append(cand)
                    break
            else:
                out_words.append("".join(chars[::-1]))
        else:
            out_words.append(w)
    return " ".join(out_words)


def run_lexicon_bias_audit(
    predictor: AlphaVisionSequencePredictor,
    emnist_test: EMNISTByClassSequenceComposer | None,
    font_test: CursiveFontSequenceRenderer | None,
    count_pairs: int = 120,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare CER/SER on English words vs length-matched random character permutations."""
    rng = np.random.default_rng(seed)
    renderers: list[Callable[[str, np.random.Generator], tuple[np.ndarray, int]]] = []
    if emnist_test is not None:
        renderers.append(emnist_test.render_sequence)
    if font_test is not None and font_test.fonts:
        renderers.append(font_test.render_sequence)
    if not renderers:
        return {"skipped": True}

    word_items: list[tuple[np.ndarray, str]] = []
    perm_items: list[tuple[np.ndarray, str]] = []
    for idx in range(count_pairs):
        w = sample_unbiased_text(rng, mode="words")
        if len(w.replace(" ", "")) < 3:
            w = str(rng.choice([sw for sw in ENGLISH_SEED_WORDS if len(sw) >= 4]))
        perm_w = _permute_preserving_spaces(w, rng)
        renderer = renderers[idx % len(renderers)]
        s_word, _ = renderer(w, rng)
        s_perm, _ = renderer(perm_w, rng)
        word_items.append((s_word, w))
        perm_items.append((s_perm, perm_w))

    word_ds = FixedSequenceDataset(
        word_items, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
    )
    perm_ds = FixedSequenceDataset(
        perm_items, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
    )
    word_metrics = _evaluate_dataset_benchmark(predictor, word_ds, decode_mode=predictor.decode_mode)
    perm_metrics = _evaluate_dataset_benchmark(predictor, perm_ds, decode_mode=predictor.decode_mode)

    probe_results: list[dict[str, Any]] = []
    probe_rng = np.random.default_rng(seed + 55)
    for p_idx, target_probe in enumerate(MANDATORY_ARBITRARY_PROBES):
        renderer = renderers[p_idx % len(renderers)]
        strip_u8, valid_w = renderer(target_probe, probe_rng)
        tensor = normalize_sequence_strip(
            strip_u8, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
        )
        res = predictor.predict_tensor(
            tensor,
            valid_steps=max(1, int(tensor.shape[-1]) // SEQ_CNN_STRIDE),
            valid_width=valid_w,
        )
        probe_results.append(
            {
                "target": target_probe,
                "predicted": res.raw_decoded_text,
                "exact_match": res.raw_decoded_text == target_probe,
                "edit_distance": levenshtein_distance(res.raw_decoded_text, target_probe),
                "sequence_confidence": round(float(res.sequence_confidence), 4),
                "min_char_confidence": round(float(res.min_char_confidence), 4),
                "is_uncertain": bool(res.is_uncertain),
            }
        )

    return {
        "english_words": word_metrics,
        "letter_matched_random_permutations": perm_metrics,
        "cer_gap_random_minus_english": round(
            float(perm_metrics["cer"]) - float(word_metrics["cer"]), 4
        ),
        "ser_gap_random_minus_english": round(
            float(perm_metrics["ser"]) - float(word_metrics["ser"]), 4
        ),
        "mandatory_arbitrary_probes": probe_results,
    }


def _strip_to_canvas_image(
    strip_u8: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> Image.Image:
    """Wrap a normalized bright-on-dark strip into a full canvas simulating real inputs."""
    ys, xs = np.where(strip_u8 > 20)
    if len(xs) == 0:
        return Image.new("RGB", (240, 120), color=(255, 255, 255))
    fg = strip_u8[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].copy()

    if mode == "thick_stroke":
        fg = cv2.dilate(fg, np.ones((3, 3), dtype=np.uint8), iterations=1)
    elif mode == "thin_stroke":
        fg = cv2.erode(fg, np.ones((2, 2), dtype=np.uint8), iterations=1)
        fg = np.clip(fg.astype(np.float32) * 0.9, 0, 255).astype(np.uint8)
    elif mode == "slanted_rotated":
        h, w = fg.shape
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(rng.choice([-4.0, 4.0])), 1.0)
        fg = cv2.warpAffine(fg, mat, (w, h), borderValue=0)

    target_scale = 2.0
    if mode == "small_res":
        target_scale = 0.85
    elif mode == "wide_hi_res":
        target_scale = 3.0

    new_w = max(12, int(round(fg.shape[1] * target_scale)))
    new_h = max(12, int(round(fg.shape[0] * target_scale)))
    scaled_fg = cv2.resize(fg, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x, pad_y = int(round(24 * target_scale)), int(round(20 * target_scale))
    cw, ch = new_w + 2 * pad_x, new_h + 2 * pad_y
    if mode == "light_on_dark":
        canvas = np.full((ch, cw), 18, dtype=np.float32)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = np.maximum(
            canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w], scaled_fg.astype(np.float32)
        )
    else:
        canvas = np.full((ch, cw), 245, dtype=np.float32)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = np.clip(
            245.0 - scaled_fg.astype(np.float32) * 0.92, 0.0, 255.0
        )

    return Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="L").convert(
        "RGB"
    )


def run_generalization_and_rejection_suite(
    predictor: AlphaVisionSequencePredictor,
    emnist_test: EMNISTByClassSequenceComposer | None,
    font_test: CursiveFontSequenceRenderer | None,
    samples_per_condition: int = 35,
    seed: int = 9991,
) -> dict[str, Any]:
    """Run end-to-end preprocessing + CRNN stress suite and independent OOD/blank checks."""
    rng = np.random.default_rng(seed)
    renderers = [r for r in (emnist_test, font_test) if r is not None and (not hasattr(r, "fonts") or r.fonts)]

    stress_results: dict[str, Any] = {}
    if renderers:
        base_samples: list[tuple[np.ndarray, str]] = []
        for idx in range(samples_per_condition):
            text = sample_unbiased_text(rng, mode="mixed")
            strip_u8, _ = renderers[idx % len(renderers)].render_sequence(text, rng)
            base_samples.append((strip_u8, text))

        conditions = (
            "dark_on_light",
            "light_on_dark",
            "thick_stroke",
            "thin_stroke",
            "slanted_rotated",
            "small_res",
            "wide_hi_res",
        )
        for cond in conditions:
            preds: list[str] = []
            targets: list[str] = []
            uncertain_cnt = 0
            for strip_u8, txt in base_samples:
                img = _strip_to_canvas_image(strip_u8, mode=cond, rng=rng)
                res = predictor.predict(img)
                preds.append(res.raw_decoded_text)
                targets.append(txt)
                if res.is_uncertain:
                    uncertain_cnt += 1
            m = compute_sequence_metrics(preds, targets)
            m["uncertain_or_rejected_count"] = int(uncertain_cnt)
            stress_results[cond] = m

    # Independent rejection & OOD tests (disjoint seed from calibration OOD)
    blank_cases = [
        Image.new("RGB", (600, 180), color=(255, 255, 255)),
        Image.new("RGB", (600, 180), color=(0, 0, 0)),
        Image.new("RGB", (400, 140), color=(240, 240, 240)),
    ]
    blank_rejected = sum(
        1 for im in blank_cases if predictor.predict(im).status == "blank"
    )

    invalid_raised = False
    try:
        predictor.predict(b"corrupt_non_image_bytes")
    except InvalidImageError:
        invalid_raised = True

    multiline_img = Image.new("RGB", (480, 240), color=(255, 255, 255))
    md = ImageDraw.Draw(multiline_img)
    md.text((40, 20), "top line", fill=(10, 10, 10))
    md.text((40, 150), "bottom line", fill=(10, 10, 10))
    multiline_rejected = predictor.predict(multiline_img).status == "rejected_layout"

    # Independent OOD images (not seen during calibration threshold search)
    ood_images: list[Image.Image] = []
    font_path = None
    for cand in ("consola.ttf", "arial.ttf"):
        p = Path(r"C:\Windows\Fonts") / cand
        if p.exists():
            font_path = p
            break

    for k in range(15):
        w, h = 280, 110
        # 1. Digits/symbols
        im_dig = Image.new("RGB", (w, h), color=(255, 255, 255))
        draw = ImageDraw.Draw(im_dig)
        toks = "".join(rng.choice(list("0123456789%$#@&*"), size=6))
        if font_path is not None:
            f = ImageFont.truetype(str(font_path), size=42)
            draw.text((16, 28), toks, fill=(0, 0, 0), font=f)
        else:
            draw.text((20, 40), toks, fill=(0, 0, 0))
        ood_images.append(im_dig)

        # 2. Sinusoidal scribble wave
        wave = np.full((h, w), 255, dtype=np.uint8)
        for x in range(12, w - 12, 3):
            y0 = int(h // 2 + 28 * np.sin(0.08 * x + k))
            y1 = int(h // 2 + 28 * np.cos(0.05 * x - k))
            cv2.circle(wave, (x, np.clip(y0, 4, h - 5)), 2, 10, -1)
            cv2.circle(wave, (x, np.clip(y1, 4, h - 5)), 1, 30, -1)
        ood_images.append(Image.fromarray(wave, mode="L").convert("RGB"))

        # 3. Speckle noise
        noise = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        ood_images.append(Image.fromarray(noise, mode="L").convert("RGB"))

    ood_rejected = sum(1 for im in ood_images if predictor.predict(im).is_uncertain)

    return {
        "stress_conditions": stress_results,
        "rejection_checks": {
            "blank_rejected": blank_rejected,
            "blank_total": len(blank_cases),
            "invalid_input_raises_error": invalid_raised,
            "multiline_rejected": multiline_rejected,
            "independent_ood_rejected": ood_rejected,
            "independent_ood_total": len(ood_images),
            "independent_ood_rejection_rate": round(
                float(ood_rejected) / float(max(1, len(ood_images))), 4
            ),
        },
    }


def run_crnn_evaluation(
    checkpoint_path: Path = DEFAULT_CRNN_CHECKPOINT_PATH,
    calibration_path: Path = DEFAULT_CRNN_CALIBRATION_PATH,
    output_path: Path = DEFAULT_CRNN_EVAL_PATH,
    data_dir: Path = DATA_DIR,
    seq_dir: Path = SEQ_DATA_DIR,
    max_test_per_split: int = 800,
    download_iam_lines: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run separate evaluation across real datasets, synthetic/arbitrary tests, and OOD checks."""
    predictor = AlphaVisionSequencePredictor.from_artifacts(
        checkpoint_path=checkpoint_path,
        calibration_path=calibration_path,
        decode_mode="beam_search",
    )
    ckpt_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    include_iam = bool(ckpt_meta.get("include_iam", True))
    train_mode = str(ckpt_meta.get("train_mode", "unknown"))
    profile = SequencePreprocessProfile.from_dict(ckpt_meta.get("preprocess_profile"))
    eff_seq_dir = (
        SEQ_V21_DATA_DIR
        if (seq_dir == SEQ_DATA_DIR and profile.name == "v21")
        else seq_dir
    )

    benchmarks: dict[str, Any] = {}

    # 1. Real permissive GNHK Test Words vs GNHK Test Multi-Word Phrases
    gnhk_manifest = eff_seq_dir / "gnhk" / "manifest.json"
    if gnhk_manifest.exists():
        gnhk_records = prepare_gnhk_crops(seq_dir=eff_seq_dir, download=False, profile=profile)["test"]
        word_recs = [r for r in gnhk_records if r.source == "gnhk_word"][:max_test_per_split]
        phrase_recs = [r for r in gnhk_records if r.source == "gnhk_phrase"][:max_test_per_split]
        if word_recs:
            ds_w = FixedSequenceDataset.from_records(
                word_recs, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
            )
            benchmarks["gnhk_test_words"] = _evaluate_dataset_benchmark(
                predictor, ds_w, decode_mode="beam_search"
            )
            benchmarks["gnhk_test_words_greedy_comparison"] = _evaluate_dataset_benchmark(
                predictor, ds_w, decode_mode="greedy"
            )
        if phrase_recs:
            ds_p = FixedSequenceDataset.from_records(
                phrase_recs, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
            )
            benchmarks["gnhk_test_phrases"] = _evaluate_dataset_benchmark(
                predictor, ds_p, decode_mode="beam_search"
            )

    # 2. Real IAM Test benchmarks (reported cleanly under non-commercial section when enabled)
    iam_manifest = eff_seq_dir / "iam_words" / "manifest.json"
    if iam_manifest.exists():
        iam_recs = prepare_iam_word_crops(seq_dir=eff_seq_dir, download=False, profile=profile)["test"][
            :max_test_per_split
        ]
        if iam_recs:
            ds_iam = FixedSequenceDataset.from_records(
                iam_recs, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
            )
            benchmarks["iam_test_words"] = _evaluate_dataset_benchmark(
                predictor, ds_iam, decode_mode="beam_search"
            )

    if include_iam:
        try:
            iam_line_recs = prepare_iam_line_test_crops(
                seq_dir=eff_seq_dir,
                max_chars=32,
                max_samples=350,
                download=download_iam_lines,
                profile=profile,
            )
            if iam_line_recs:
                ds_rwth = FixedSequenceDataset.from_records(
                    iam_line_recs, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
                )
                benchmarks["iam_rwth_writer_disjoint_lines"] = _evaluate_dataset_benchmark(
                    predictor, ds_rwth, decode_mode="beam_search"
                )
        except Exception as exc:
            benchmarks["iam_rwth_writer_disjoint_lines"] = {"error": str(exc)}

    # 3. Unbiased Synthetic & Arbitrary Random Strings (strictly held-out EMNIST test + test fonts)
    emnist_test: EMNISTByClassSequenceComposer | None = None
    try:
        emnist_test = EMNISTByClassSequenceComposer(
            data_dir=data_dir, split="test", download=False, profile=profile
        )
    except Exception:
        emnist_test = None
    font_test = CursiveFontSequenceRenderer(split="test", profile=profile)

    rng = np.random.default_rng(seed)
    if emnist_test is not None:
        rng_e = np.random.default_rng(seed + 101)
        arb_items = []
        for _ in range(min(500, max_test_per_split)):
            txt = sample_unbiased_text(rng_e, mode="random")
            strip_u8, _ = emnist_test.render_sequence(txt, rng_e)
            arb_items.append((strip_u8, txt))
        ds_arb_emnist = FixedSequenceDataset(
            arb_items, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
        )
        benchmarks["arbitrary_random_emnist_test"] = _evaluate_dataset_benchmark(
            predictor, ds_arb_emnist, decode_mode="beam_search"
        )

    if font_test.fonts:
        rng_f = np.random.default_rng(seed + 202)
        font_items: list[tuple[np.ndarray, str]] = []
        for _ in range(min(400, max_test_per_split)):
            txt = sample_unbiased_text(rng_f, mode="random")
            strip_u8, _ = font_test.render_sequence(txt, rng_f)
            font_items.append((strip_u8, txt))
        ds_arb_font = FixedSequenceDataset(
            font_items, norm_mean=predictor.norm_mean, norm_std=predictor.norm_std
        )
        benchmarks["arbitrary_random_unseen_fonts_test"] = _evaluate_dataset_benchmark(
            predictor, ds_arb_font, decode_mode="beam_search"
        )

    # 4. Lexicon-bias audit & Generalization stress suite
    lexicon_audit = run_lexicon_bias_audit(
        predictor=predictor,
        emnist_test=emnist_test,
        font_test=font_test,
        count_pairs=120,
        seed=seed + 303,
    )
    stress_and_rejection = run_generalization_and_rejection_suite(
        predictor=predictor,
        emnist_test=emnist_test,
        font_test=font_test,
        samples_per_condition=35,
        seed=seed + 404,
    )

    report = {
        "train_mode": train_mode,
        "include_iam": include_iam,
        "preprocess_profile": profile.to_dict(),
        "checkpoint_path": str(checkpoint_path),
        "calibration_path": str(calibration_path),
        "calibration_thresholds": predictor.thresholds.to_dict(),
        "benchmarks": benchmarks,
        "lexicon_bias_audit": lexicon_audit,
        "generalization_and_rejection": stress_and_rejection,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved AlphaVision ({profile.name}) evaluation report to {output_path}", flush=True)
    for name, b in benchmarks.items():
        if "cer" in b:
            print(
                f"  [{name}] n={b['total_samples']} | CER={100.0 * b['cer']:.2f}% | "
                f"SER={100.0 * b['ser']:.2f}% | CI-CER={100.0 * b['case_insensitive_cer']:.2f}% | "
                f"CharECE={b['char_calibration']['ece']:.3f} | Coverage={100.0 * b['coverage']:.1f}%",
                flush=True,
            )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained AlphaVision CRNN.")
    parser.add_argument("--profile", choices=("v20", "v21"), default="v20")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--calibration-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--max-test-per-split", type=int, default=800)
    parser.add_argument("--no-download-iam-lines", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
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
    output_path = args.output_path or (
        DEFAULT_CRNN_V21_EVAL_PATH if is_v21 else DEFAULT_CRNN_EVAL_PATH
    )
    run_crnn_evaluation(
        checkpoint_path=checkpoint_path,
        calibration_path=calibration_path,
        output_path=output_path,
        seq_dir=SEQ_V21_DATA_DIR if is_v21 else SEQ_DATA_DIR,
        max_test_per_split=args.max_test_per_split,
        download_iam_lines=not bool(args.no_download_iam_lines),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
