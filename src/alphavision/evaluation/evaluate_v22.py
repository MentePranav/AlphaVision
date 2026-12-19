"""Locked evaluation suite and v2.0 / v2.1 / v2.2 comparison for AlphaVision 2.2."""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from alphavision.data.v22_dataset import (
    GNHK_TEST_PARQUET,
    V22_CACHE_DIR,
    V22SampleRecord,
    V22SequenceDataset,
    V22WidthBucketBatchSampler,
    _extract_poly_points,
    prepare_gnhk_v22_cache,
    prepare_iam_line_cache,
    prepare_synthetic_v22_cache,
    v22_collate_fn,
)
from alphavision.data.v22_synthetic import V22SyntheticSequenceGenerator
from alphavision.evaluation.sequence_metrics import (
    compute_binary_calibration_metrics,
    compute_sequence_metrics,
    summarize_targeted_confusions,
)
from alphavision.inference.sequence_predictor import AlphaVisionSequencePredictor
from alphavision.inference.v22_predictor import (
    AlphaVisionV22Predictor,
    calibrate_char_score,
    calibrate_sequence_score,
    decode_v22_ctc_prefix_beam_search,
    forced_align_v22_ctc_spans,
    indices_to_v22_text,
)
from alphavision.sequence_config import SEQUENCE_MODEL_VERSIONS
from alphavision.v22_config import (
    DEFAULT_CRNN_V22_CALIBRATION_PATH,
    DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    DEFAULT_CRNN_V22_COMPARISON_PATH,
    DEFAULT_CRNN_V22_EVAL_PATH,
    DEFAULT_SEED,
    is_valid_v22_text,
)


def compute_wer(predictions: Sequence[str], references: Sequence[str]) -> float:
    total_ref_words = 0
    total_edits = 0
    for pred, ref in zip(predictions, references):
        pw = pred.split()
        rw = ref.split()
        total_ref_words += len(rw)
        n, m = len(pw), len(rw)
        if n == 0:
            total_edits += m
            continue
        if m == 0:
            total_edits += n
            continue
        prev = list(range(m + 1))
        for word_p in pw:
            cur = [prev[0] + 1]
            for j, word_r in enumerate(rw, start=1):
                cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (0 if word_p == word_r else 1)))
            prev = cur
        total_edits += prev[-1]
    return float(total_edits) / float(max(total_ref_words, 1))


def _evaluate_records_v22(
    predictor: AlphaVisionV22Predictor,
    records: Sequence[V22SampleRecord],
    *,
    cache_root: Path = V22_CACHE_DIR,
    use_beam_search: bool = True,
) -> dict[str, Any]:
    if not records:
        return {"count": 0}

    preds: list[str] = []
    refs: list[str] = []
    confs: list[float] = []
    correct_flags: list[int] = []
    uncertain_count = 0

    # Use width-bucketed batched logits for fast, exact multi-thousand-sample evaluation
    ds = V22SequenceDataset(
        records,
        cache_root=cache_root,
        norm_mean=predictor.norm_mean,
        norm_std=predictor.norm_std,
        augment=False,
    )
    sampler = V22WidthBucketBatchSampler(records, shuffle=False, seed=DEFAULT_SEED)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=v22_collate_fn)

    temp = max(predictor.thresholds.temperature, 0.25)
    for batch in loader:
        logits_tbc = predictor.infer_logits(batch["images"], valid_widths=batch["valid_widths"])
        in_lens = predictor.model.output_lengths(batch["valid_widths"]).tolist()
        for bi, ref_text in enumerate(batch["texts"]):
            tv = max(1, min(logits_tbc.shape[0], int(in_lens[bi])))
            lp = F.log_softmax(torch.from_numpy(logits_tbc[:tv, bi, :] / temp), dim=-1).numpy()
            probs = np.exp(lp)
            ent = float(np.mean(-np.sum(probs * lp, axis=-1)))
            if use_beam_search:
                idx_seq = decode_v22_ctc_prefix_beam_search(
                    lp,
                    beam_width=predictor.thresholds.beam_width,
                    blank_prune_threshold=predictor.thresholds.blank_prune_threshold,
                )
            else:
                from alphavision.inference.v22_predictor import decode_v22_ctc_greedy
                idx_seq, _ = decode_v22_ctc_greedy(lp)
            pred_text = indices_to_v22_text(idx_seq)
            spans = forced_align_v22_ctc_spans(lp, idx_seq)
            char_cal = [calibrate_char_score(sp[3], predictor.thresholds) for sp in spans]
            seq_conf = calibrate_sequence_score(char_cal, ent, predictor.thresholds)

            preds.append(pred_text)
            refs.append(ref_text)
            confs.append(seq_conf)
            correct_flags.append(1 if pred_text == ref_text else 0)
            if (not pred_text) or (seq_conf < predictor.thresholds.min_sequence_confidence):
                uncertain_count += 1

    # Measure single-sample end-to-end preprocessing + inference CPU latency on up to 64 items
    latencies: list[float] = []
    lat_step = max(1, len(records) // 64)
    for rec in records[::lat_step][:64]:
        arr_u8 = cv2.imread(str(cache_root / rec.image_rel_path), cv2.IMREAD_GRAYSCALE)
        if arr_u8 is None:
            continue
        res = predictor.predict_line_image(255 - arr_u8, use_beam_search=use_beam_search)
        latencies.append(float(res.latency_ms))

    if not refs:
        return {"count": 0}

    seq_m = compute_sequence_metrics(preds, refs)
    wer = compute_wer(preds, refs)
    cal_m = compute_binary_calibration_metrics(confs, correct_flags)
    confusions = summarize_targeted_confusions(preds, refs)
    return {
        "count": len(refs),
        "cer": float(seq_m["cer"]),
        "wer": float(wer),
        "exact_accuracy": float(seq_m["seq_accuracy"]),
        "case_insensitive_cer": float(seq_m["case_insensitive_cer"]),
        "uncertain_rate": float(uncertain_count) / float(max(len(refs), 1)),
        "calibration": cal_m,
        "confusions": confusions,
        "latency_ms": {
            "mean": float(np.mean(latencies)) if latencies else 0.0,
            "p50": float(np.percentile(latencies, 50)) if latencies else 0.0,
            "p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
        },
        "sample_examples": [
            {"target": r, "predicted": p, "confidence": round(c, 4)}
            for r, p, c in list(zip(refs, preds, confs))[:8]
        ],
    }


def evaluate_gnhk_full_pages_v22(
    predictor: AlphaVisionV22Predictor,
    *,
    max_pages: int | None = None,
    use_beam_search: bool = True,
) -> dict[str, Any]:
    """Evaluate end-to-end hierarchical page segmentation + recognition on locked GNHK test pages."""
    if not GNHK_TEST_PARQUET.exists():
        return {"count": 0, "error": "GNHK test parquet not found"}

    pf = pq.ParquetFile(GNHK_TEST_PARQUET)
    stream_preds: list[str] = []
    stream_refs: list[str] = []
    detected_line_counts: list[int] = []
    gt_line_counts: list[int] = []
    page_latencies: list[float] = []
    examples: list[dict[str, Any]] = []

    pages_done = 0
    for batch in pf.iter_batches(batch_size=8, columns=["image", "filename", "annotations"]):
        for row in batch.to_pylist():
            if max_pages is not None and pages_done >= max_pages:
                break
            pages_done += 1
            pil_page = ImageOps.exif_transpose(Image.open(io.BytesIO(row["image"]["bytes"]))).convert("RGB")
            anns = json.loads(row["annotations"])
            by_line: dict[int, list[tuple[str, float, float]]] = {}
            for ann in anns:
                tok = str(ann.get("text", "")).strip()
                lidx = int(ann.get("line_idx", -1))
                poly = ann.get("polygon")
                if not tok or lidx < 0 or not poly:
                    continue
                pts = _extract_poly_points(poly)
                by_line.setdefault(lidx, []).append((tok, float(pts[:, 0].mean()), float(pts[:, 1].mean())))

            clean_lines: list[tuple[float, str]] = []
            for lidx, items in by_line.items():
                items_sorted = sorted(items, key=lambda t: t[1])
                if any("%" in tok for tok, _, _ in items_sorted):
                    continue
                joined = " ".join(tok for tok, _, _ in items_sorted)
                if is_valid_v22_text(joined):
                    avg_y = float(np.mean([it[2] for it in items_sorted]))
                    clean_lines.append((avg_y, joined))

            if not clean_lines:
                continue
            clean_lines.sort(key=lambda pair: pair[0])
            ref_stream = " ".join(line for _, line in clean_lines)
            gt_line_counts.append(len(clean_lines))

            page_res = predictor.predict_page_image(pil_page, use_beam_search=use_beam_search, auto_segment=True)
            pred_stream = " ".join(page_res.text.splitlines())
            stream_preds.append(pred_stream)
            stream_refs.append(ref_stream)
            detected_line_counts.append(page_res.num_lines)
            page_latencies.append(page_res.total_latency_ms)

            if len(examples) < 5:
                examples.append(
                    {
                        "filename": str(row["filename"]),
                        "gt_lines": len(clean_lines),
                        "detected_lines": page_res.num_lines,
                        "reference_preview": ref_stream[:120],
                        "predicted_preview": pred_stream[:120],
                        "overall_confidence": round(page_res.overall_confidence, 4),
                    }
                )
        if max_pages is not None and pages_done >= max_pages:
            break

    seq_m = compute_sequence_metrics(stream_preds, stream_refs)
    return {
        "pages_evaluated": len(stream_refs),
        "page_stream_cer": float(seq_m["cer"]),
        "page_stream_wer": compute_wer(stream_preds, stream_refs),
        "mean_gt_lines_per_page": float(np.mean(gt_line_counts)) if gt_line_counts else 0.0,
        "mean_detected_lines_per_page": float(np.mean(detected_line_counts)) if detected_line_counts else 0.0,
        "latency_ms": {
            "mean": float(np.mean(page_latencies)) if page_latencies else 0.0,
            "p95": float(np.percentile(page_latencies, 95)) if page_latencies else 0.0,
        },
        "examples": examples,
    }


def evaluate_required_probe_and_rejection(
    predictor: AlphaVisionV22Predictor,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Verify lexicon-free arbitrary strings, digits, punctuation, cursive fonts, and OOD rejection."""
    probe_strings = [
        "QXMPZ",
        "aBcDe",
        "lloo rnvv",
        "xQzPm",
        "Hello, World!",
        "Alpha Vision 2.2",
        "Room 101",
        "don't stop",
        "A-B-C",
    ]
    gen_heldout = V22SyntheticSequenceGenerator(split="test", seed=seed + 505)
    probe_results: list[dict[str, Any]] = []
    probe_preds: list[str] = []
    probe_refs: list[str] = []

    for text in probe_strings:
        sample_font = gen_heldout.render_font_sequence(text)
        sample_emn = gen_heldout.render_emnist_sequence(text)
        for style, smp in (("heldout_font", sample_font), ("emnist_test", sample_emn)):
            if smp is None:
                continue
            paper = 255 - smp.strip_u8
            pred = predictor.predict_line_image(paper, use_beam_search=True)
            probe_preds.append(pred.text)
            probe_refs.append(text)
            probe_results.append(
                {
                    "style": style,
                    "target": text,
                    "predicted": pred.text,
                    "exact_match": pred.text == text,
                    "confidence": round(pred.sequence_confidence, 4),
                    "is_uncertain": pred.is_uncertain,
                }
            )

    # Rejection / OOD suite
    rng = np.random.default_rng(seed + 888)
    ood_cases: list[tuple[str, np.ndarray]] = [
        ("blank_white", np.full((96, 300), 255, dtype=np.uint8)),
        ("blank_dark", np.full((96, 300), 10, dtype=np.uint8)),
    ]
    for k in range(12):
        ood_cases.append(("uniform_noise", np.clip(rng.normal(225, 22, size=(96, 320)), 0, 255).astype(np.uint8)))
        scrib = np.full((110, 320), 245, dtype=np.uint8)
        for _ in range(16):
            cv2.line(
                scrib,
                (int(rng.integers(10, 310)), int(rng.integers(10, 100))),
                (int(rng.integers(10, 310)), int(rng.integers(10, 100))),
                20,
                3,
            )
        ood_cases.append((f"scribble_{k}", scrib))

    rejected = 0
    for _, arr in ood_cases:
        res = predictor.predict_line_image(arr, use_beam_search=True)
        if res.is_blank or res.is_uncertain:
            rejected += 1

    seq_m = compute_sequence_metrics(probe_preds, probe_refs)
    return {
        "probe_cer": float(seq_m["cer"]),
        "probe_exact_accuracy": float(seq_m["seq_accuracy"]),
        "probe_items": probe_results,
        "ood_total": len(ood_cases),
        "ood_rejected": rejected,
        "ood_rejection_rate": float(rejected) / float(max(len(ood_cases), 1)),
    }


def _evaluate_prior_crnn_on_subset(
    version_key: str,
    records: Sequence[V22SampleRecord],
    *,
    cache_root: Path = V22_CACHE_DIR,
) -> dict[str, Any]:
    spec = SEQUENCE_MODEL_VERSIONS[version_key]
    if not Path(spec.checkpoint_path).exists():
        return {"available": False, "reason": f"Missing checkpoint {spec.checkpoint_path}"}

    pred_model = AlphaVisionSequencePredictor.from_artifacts(
        checkpoint_path=spec.checkpoint_path,
        calibration_path=spec.calibration_path,
        require_calibration=False,
    )
    all_preds: list[str] = []
    all_refs: list[str] = []
    common_preds: list[str] = []
    common_refs: list[str] = []
    lats: list[float] = []

    v20_supported = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ")
    for rec in records:
        arr_u8 = cv2.imread(str(cache_root / rec.image_rel_path), cv2.IMREAD_GRAYSCALE)
        if arr_u8 is None:
            continue
        paper = Image.fromarray(255 - arr_u8, mode="L")
        t0 = time.perf_counter()
        res = pred_model.predict(paper)
        lats.append((time.perf_counter() - t0) * 1000.0)
        pred_str = str(res.raw_decoded_text if getattr(res, "raw_decoded_text", None) is not None else res.predicted_text)
        all_preds.append(pred_str)
        all_refs.append(rec.text)
        if all(ch in v20_supported for ch in rec.text):
            common_preds.append(pred_str)
            common_refs.append(rec.text)

    full_m = compute_sequence_metrics(all_preds, all_refs)
    common_m = compute_sequence_metrics(common_preds, common_refs) if common_refs else None
    return {
        "available": True,
        "checkpoint": str(spec.checkpoint_path),
        "full_74class_eval": {
            "count": len(all_refs),
            "cer": float(full_m["cer"]),
            "wer": compute_wer(all_preds, all_refs),
            "exact_accuracy": float(full_m["seq_accuracy"]),
        },
        "common_53class_letters_only": (
            {
                "count": len(common_refs),
                "cer": float(common_m["cer"]),
                "wer": compute_wer(common_preds, common_refs),
                "exact_accuracy": float(common_m["seq_accuracy"]),
            }
            if common_m is not None
            else None
        ),
        "latency_ms_mean": float(np.mean(lats)) if lats else 0.0,
    }


def run_v22_locked_evaluation(
    *,
    checkpoint_path: Path = DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    calibration_path: Path = DEFAULT_CRNN_V22_CALIBRATION_PATH,
    eval_output_path: Path = DEFAULT_CRNN_V22_EVAL_PATH,
    comparison_output_path: Path = DEFAULT_CRNN_V22_COMPARISON_PATH,
    cache_root: Path = V22_CACHE_DIR,
    permissive_only: bool = False,
    max_iam_test: int | None = None,
    max_gnhk_test_pages: int | None = None,
    num_synth_test: int = 800,
    compare_prior: bool = True,
) -> dict[str, Any]:
    """Run comprehensive locked writer-disjoint & page-disjoint evaluation and v2.0/v2.1 comparison."""
    predictor = AlphaVisionV22Predictor.from_artifacts(
        checkpoint_path=checkpoint_path,
        calibration_path=calibration_path,
    )

    iam_test: list[V22SampleRecord] = []
    if not permissive_only:
        iam_test = prepare_iam_line_cache("test", cache_root=cache_root, max_samples=max_iam_test)

    gnhk_all_test = prepare_gnhk_v22_cache(
        "test",
        cache_root=cache_root,
        include_words=True,
        include_lines=True,
        max_pages=max_gnhk_test_pages,
    )
    gnhk_word_test = [r for r in gnhk_all_test if r.dataset == "gnhk_word"]
    gnhk_line_test = [r for r in gnhk_all_test if r.dataset == "gnhk_line"]
    syn_test = prepare_synthetic_v22_cache(
        "test",
        num_samples=num_synth_test,
        seed=DEFAULT_SEED + 901,
        cache_root=cache_root,
    )

    iam_res = _evaluate_records_v22(predictor, iam_test, cache_root=cache_root) if iam_test else {"count": 0}
    gnhk_word_res = _evaluate_records_v22(predictor, gnhk_word_test, cache_root=cache_root)
    gnhk_line_res = _evaluate_records_v22(predictor, gnhk_line_test, cache_root=cache_root)
    gnhk_page_res = evaluate_gnhk_full_pages_v22(predictor, max_pages=max_gnhk_test_pages)
    syn_res = _evaluate_records_v22(predictor, syn_test, cache_root=cache_root)
    probe_and_ood = evaluate_required_probe_and_rejection(predictor)

    v20_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ")
    iam_cmp_slice = iam_test[:300]
    gnhk_cmp_slice = gnhk_word_test[:400]
    iam_cmp_common = [r for r in iam_cmp_slice if all(ch in v20_chars for ch in r.text)]
    gnhk_cmp_common = [r for r in gnhk_cmp_slice if all(ch in v20_chars for ch in r.text)]
    iam_cmp_v22_full = _evaluate_records_v22(predictor, iam_cmp_slice, cache_root=cache_root) if iam_cmp_slice else {"count": 0}
    iam_cmp_v22_common = _evaluate_records_v22(predictor, iam_cmp_common, cache_root=cache_root) if iam_cmp_common else {"count": 0}
    gnhk_cmp_v22_common = _evaluate_records_v22(predictor, gnhk_cmp_common, cache_root=cache_root) if gnhk_cmp_common else {"count": 0}

    rss_mb = None
    try:
        import psutil
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        rss_mb = None

    report: dict[str, Any] = {
        "model_version": "AlphaVision 2.2",
        "checkpoint": str(checkpoint_path),
        "calibration": str(calibration_path),
        "calibrated": predictor.thresholds.calibrated,
        "decode_mode": "lexicon_free_ctc",
        "process_rss_mb": rss_mb,
        "iam_line_test": iam_res,
        "gnhk_word_test": gnhk_word_res,
        "gnhk_line_test": gnhk_line_res,
        "gnhk_full_page_test": gnhk_page_res,
        "synthetic_heldout_test": syn_res,
        "required_probe_and_ood": probe_and_ood,
    }
    eval_output_path.parent.mkdir(parents=True, exist_ok=True)
    eval_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    comparison: dict[str, Any] = {
        "v22_on_iam_slice_full_74": {
            "count": iam_cmp_v22_full.get("count", 0),
            "cer": iam_cmp_v22_full.get("cer"),
            "wer": iam_cmp_v22_full.get("wer"),
            "exact_accuracy": iam_cmp_v22_full.get("exact_accuracy"),
            "latency_ms_mean": iam_cmp_v22_full.get("latency_ms", {}).get("mean"),
        },
        "v22_on_iam_slice_common_53": {
            "count": iam_cmp_v22_common.get("count", 0),
            "cer": iam_cmp_v22_common.get("cer"),
            "wer": iam_cmp_v22_common.get("wer"),
            "exact_accuracy": iam_cmp_v22_common.get("exact_accuracy"),
        },
        "v22_on_gnhk_word_slice_common_53": {
            "count": gnhk_cmp_v22_common.get("count", 0),
            "cer": gnhk_cmp_v22_common.get("cer"),
            "wer": gnhk_cmp_v22_common.get("wer"),
            "exact_accuracy": gnhk_cmp_v22_common.get("exact_accuracy"),
        },
    }
    if compare_prior:
        for vk in ("v20", "v21"):
            comparison[f"{vk}_on_iam_slice"] = _evaluate_prior_crnn_on_subset(vk, iam_cmp_slice, cache_root=cache_root)
            comparison[f"{vk}_on_gnhk_word_slice"] = _evaluate_prior_crnn_on_subset(
                vk, gnhk_cmp_slice, cache_root=cache_root
            )

    comparison_output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_output_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return {"report": report, "comparison": comparison}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate AlphaVision 2.2 on locked writer-disjoint test sets")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CRNN_V22_CHECKPOINT_PATH)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CRNN_V22_CALIBRATION_PATH)
    parser.add_argument("--permissive-only", action="store_true")
    parser.add_argument("--no-compare", action="store_true")
    args = parser.parse_args(argv)

    out = run_v22_locked_evaluation(
        checkpoint_path=args.checkpoint,
        calibration_path=args.calibration,
        permissive_only=bool(args.permissive_only),
        compare_prior=not args.no_compare,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
