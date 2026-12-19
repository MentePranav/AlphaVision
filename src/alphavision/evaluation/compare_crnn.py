"""Side-by-side locked evaluation comparison between AlphaVision 2.0 and candidate 2.1 CRNN."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from alphavision.config import DATA_DIR
from alphavision.data.sequence_dataset import (
    SequenceSampleRecord,
    prepare_gnhk_crops,
    prepare_iam_line_test_crops,
    prepare_iam_word_crops,
)
from alphavision.data.synthetic_sequences import (
    CursiveFontSequenceRenderer,
    EMNISTByClassSequenceComposer,
    sample_unbiased_text,
)
from alphavision.evaluation.evaluate_crnn import (
    _evaluate_dataset_benchmark,
    run_generalization_and_rejection_suite,
)
from alphavision.evaluation.sequence_metrics import (
    align_predicted_characters,
    compute_binary_calibration_metrics,
    compute_sequence_metrics,
    levenshtein_distance,
    summarize_targeted_confusions,
)
from alphavision.inference.sequence_predictor import AlphaVisionSequencePredictor
from alphavision.sequence_config import (
    DEFAULT_CRNN_CALIBRATION_PATH,
    DEFAULT_CRNN_CHECKPOINT_PATH,
    DEFAULT_CRNN_V21_CALIBRATION_PATH,
    DEFAULT_CRNN_V21_CHECKPOINT_PATH,
    DEFAULT_CRNN_V21_COMPARISON_PATH,
    SEQ_CNN_STRIDE,
    SEQ_DATA_DIR,
    SEQ_V21_DATA_DIR,
)

REQUIRED_PROBE_STRINGS: tuple[str, ...] = (
    "QXMPZ",
    "aBcDe",
    "lloo",
    "rnvv",
    "xQzPm",
    "HELLO",
    "Alpha Vision",
)


def _get_process_rss_mb() -> float:
    """Measure current process physical working set (RSS) in MiB on Windows cleanly."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.WorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def _pair_real_records(
    recs_a: Sequence[SequenceSampleRecord],
    recs_b: Sequence[SequenceSampleRecord],
    limit: int | None = None,
) -> tuple[list[SequenceSampleRecord], list[SequenceSampleRecord]]:
    """Pair real test samples 1:1 on exact sample_key/text so 2.0 and 2.1 evaluate identical sources."""
    if recs_a and recs_b and recs_a[0].sample_key and recs_b[0].sample_key:
        map_b = {r.sample_key: r for r in recs_b}
        out_a: list[SequenceSampleRecord] = []
        out_b: list[SequenceSampleRecord] = []
        for r in recs_a:
            if r.sample_key in map_b:
                out_a.append(r)
                out_b.append(map_b[r.sample_key])
                if limit is not None and len(out_a) >= limit:
                    break
        return out_a, out_b

    # Fall back to exact greedy subsequence matching by (source, text) if v20 lacks sample_key
    buckets_b: dict[tuple[str, str], list[SequenceSampleRecord]] = {}
    for r in recs_b:
        buckets_b.setdefault((r.source, r.text), []).append(r)
    ptrs: dict[tuple[str, str], int] = {}
    out_a = []
    out_b = []
    for r in recs_a:
        key = (r.source, r.text)
        arr = buckets_b.get(key)
        idx = ptrs.get(key, 0)
        if arr and idx < len(arr):
            out_a.append(r)
            out_b.append(arr[idx])
            ptrs[key] = idx + 1
            if limit is not None and len(out_a) >= limit:
                break
    return out_a, out_b


def _eval_strip_records(
    predictor: AlphaVisionSequencePredictor,
    records: Sequence[SequenceSampleRecord],
) -> dict[str, Any]:
    """Evaluate a predictor on pre-cropped strip records returning metrics + confusions."""
    preds: list[str] = []
    targets: list[str] = []
    accepted: list[tuple[str, str]] = []
    char_confs: list[float] = []
    char_labels: list[int] = []
    seq_confs: list[float] = []
    seq_labels: list[int] = []

    for r in records:
        with Image.open(r.image_path) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
        mean, std = predictor.norm_mean, predictor.norm_std
        t_arr = (arr.astype(np.float32) / 255.0 - float(mean)) / float(std)
        tensor = torch.from_numpy(np.ascontiguousarray(t_arr[None, :, :], dtype=np.float32))
        v_steps = max(1, int(tensor.shape[-1]) // SEQ_CNN_STRIDE)
        res = predictor.predict_tensor(tensor, valid_steps=v_steps, valid_width=int(tensor.shape[-1]))
        pred_txt = res.raw_decoded_text
        preds.append(pred_txt)
        targets.append(r.text)
        if not res.is_uncertain:
            accepted.append((pred_txt, r.text))
        seq_confs.append(float(res.sequence_confidence))
        seq_labels.append(int(pred_txt == r.text))
        if res.characters:
            aligned = align_predicted_characters(pred_txt, r.text)
            for cp, ok in zip(res.characters, aligned):
                char_confs.append(float(cp.confidence))
                char_labels.append(int(ok))

    metrics = compute_sequence_metrics(preds, targets)
    confusions = summarize_targeted_confusions(preds, targets)
    char_cal = compute_binary_calibration_metrics(char_confs, char_labels)
    seq_cal = compute_binary_calibration_metrics(seq_confs, seq_labels)
    sel_acc = (
        compute_sequence_metrics([p for p, _ in accepted], [t for _, t in accepted])["seq_accuracy"]
        if accepted
        else 0.0
    )
    return {
        "metrics": {
            "total_samples": metrics["total_samples"],
            "cer": round(float(metrics["cer"]), 4),
            "ser": round(float(metrics["ser"]), 4),
            "seq_accuracy": round(float(metrics["seq_accuracy"]), 4),
            "case_insensitive_cer": round(float(metrics["case_insensitive_cer"]), 4),
            "coverage": round(len(accepted) / max(1, len(targets)), 4),
            "selective_seq_accuracy": round(float(sel_acc), 4),
            "char_ece": round(float(char_cal["ece"]), 4),
            "seq_ece": round(float(seq_cal["ece"]), 4),
        },
        "confusions": confusions,
        "predictions": preds,
        "targets": targets,
    }


def _eval_raw_images(
    predictor: AlphaVisionSequencePredictor,
    items: Sequence[tuple[Image.Image, str]],
) -> dict[str, Any]:
    """Evaluate a predictor end-to-end on identical raw RGB images (preprocessing + CRNN)."""
    preds: list[str] = []
    targets: list[str] = []
    accepted: list[tuple[str, str]] = []
    char_confs: list[float] = []
    char_labels: list[int] = []
    seq_confs: list[float] = []
    seq_labels: list[int] = []

    for img, target in items:
        res = predictor.predict(img)
        pred_txt = res.raw_decoded_text
        preds.append(pred_txt)
        targets.append(target)
        if not res.is_uncertain:
            accepted.append((pred_txt, target))
        seq_confs.append(float(res.sequence_confidence))
        seq_labels.append(int(pred_txt == target))
        if res.characters:
            aligned = align_predicted_characters(pred_txt, target)
            for cp, ok in zip(res.characters, aligned):
                char_confs.append(float(cp.confidence))
                char_labels.append(int(ok))

    metrics = compute_sequence_metrics(preds, targets)
    confusions = summarize_targeted_confusions(preds, targets)
    char_cal = compute_binary_calibration_metrics(char_confs, char_labels)
    seq_cal = compute_binary_calibration_metrics(seq_confs, seq_labels)
    sel_acc = (
        compute_sequence_metrics([p for p, _ in accepted], [t for _, t in accepted])["seq_accuracy"]
        if accepted
        else 0.0
    )
    return {
        "metrics": {
            "total_samples": metrics["total_samples"],
            "cer": round(float(metrics["cer"]), 4),
            "ser": round(float(metrics["ser"]), 4),
            "seq_accuracy": round(float(metrics["seq_accuracy"]), 4),
            "case_insensitive_cer": round(float(metrics["case_insensitive_cer"]), 4),
            "coverage": round(len(accepted) / max(1, len(targets)), 4),
            "selective_seq_accuracy": round(float(sel_acc), 4),
            "char_ece": round(float(char_cal["ece"]), 4),
            "seq_ece": round(float(seq_cal["ece"]), 4),
        },
        "confusions": confusions,
        "predictions": preds,
        "targets": targets,
    }


def _strip_to_clean_rgb(strip_u8: np.ndarray, dark_on_light: bool = True) -> Image.Image:
    """Wrap a bright-on-dark EMNIST test strip onto a standard unnormalized RGB canvas."""
    ys, xs = np.where(strip_u8 > 14)
    if len(xs) == 0:
        return Image.new("RGB", (180, 90), color=(255, 255, 255))
    fg = strip_u8[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    scale = 2.0
    scaled = cv2.resize(
        fg,
        (max(12, int(round(fg.shape[1] * scale))), max(12, int(round(fg.shape[0] * scale)))),
        interpolation=cv2.INTER_LINEAR,
    )
    pad_x, pad_y = 32, 24
    h, w = scaled.shape[0] + 2 * pad_y, scaled.shape[1] + 2 * pad_x
    if dark_on_light:
        canvas = np.full((h, w), 250, dtype=np.float32)
        canvas[pad_y : pad_y + scaled.shape[0], pad_x : pad_x + scaled.shape[1]] = np.clip(
            250.0 - scaled.astype(np.float32), 0.0, 255.0
        )
    else:
        canvas = np.full((h, w), 14, dtype=np.float32)
        canvas[pad_y : pad_y + scaled.shape[0], pad_x : pad_x + scaled.shape[1]] = np.maximum(
            canvas[pad_y : pad_y + scaled.shape[0], pad_x : pad_x + scaled.shape[1]],
            scaled.astype(np.float32),
        )
    return Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="L").convert(
        "RGB"
    )


def _measure_cpu_latency_and_memory(
    predictor: AlphaVisionSequencePredictor,
    sample_images: Sequence[Image.Image],
    checkpoint_path: Path,
) -> dict[str, float]:
    """Benchmark actual single-sample CPU end-to-end latency and memory overhead."""
    if not sample_images:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "rss_mb": 0.0}

    # Warmup
    for im in sample_images[:5]:
        predictor.predict(im)

    tracemalloc.start()
    latencies_ms: list[float] = []
    rss_before = _get_process_rss_mb()
    for im in sample_images:
        t0 = time.perf_counter()
        predictor.predict(im)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _get_process_rss_mb()

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "n_timed": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "checkpoint_mb": round(float(checkpoint_path.stat().st_size) / (1024.0 * 1024.0), 2),
        "rss_mb": max(rss_before, rss_after),
        "peak_traced_py_mb": round(float(peak_traced_bytes) / (1024.0 * 1024.0), 2),
    }


def _build_synthetic_canvas_probes(
    emnist_test: EMNISTByClassSequenceComposer | None,
    font_test: CursiveFontSequenceRenderer | None,
    max_synthetic_samples: int | None = None,
) -> dict[str, list[tuple[Image.Image, str]]]:
    """Create identical raw RGB test sets for EMNIST, Unseen Fonts, and required arbitrary strings."""
    rng = np.random.default_rng(2028)
    n_emnist = min(360, max_synthetic_samples) if max_synthetic_samples is not None else 360
    n_font = min(300, max_synthetic_samples) if max_synthetic_samples is not None else 300

    emnist_raw: list[tuple[Image.Image, str]] = []
    if emnist_test is not None:
        for idx in range(n_emnist):
            txt = sample_unbiased_text(rng, mode="random")
            strip_u8, _ = emnist_test.render_sequence(txt, rng)
            emnist_raw.append((_strip_to_clean_rgb(strip_u8, dark_on_light=(idx % 5 != 0)), txt))

    font_raw: list[tuple[Image.Image, str]] = []
    if font_test is not None and font_test.fonts:
        for idx in range(n_font):
            txt = sample_unbiased_text(rng, mode="random")
            font_raw.append((font_test.render_raw_canvas(txt, rng, dark_on_light=(idx % 5 != 0)), txt))

    probe_items: list[tuple[Image.Image, str]] = []
    probe_meta: list[str] = []
    fonts_for_probes = font_test.fonts[:1] if (max_synthetic_samples is not None and font_test and font_test.fonts) else (font_test.fonts if font_test else [])
    for txt in REQUIRED_PROBE_STRINGS:
        if emnist_test is not None:
            n_em_p = 1 if max_synthetic_samples is not None else 4
            for j in range(n_em_p):
                s_u8, _ = emnist_test.render_sequence(txt, rng)
                probe_items.append((_strip_to_clean_rgb(s_u8, dark_on_light=True), txt))
                probe_meta.append(f"{txt} [EMNIST test #{j + 1}]")
        if font_test is not None and fonts_for_probes:
            for fpath in fonts_for_probes:
                font = ImageFont.truetype(str(fpath), size=48)
                im = Image.new("RGB", (max(200, len(txt) * 44 + 80), 140), color=(255, 255, 255))
                ImageDraw.Draw(im).text((32, 70), txt, fill=(10, 10, 10), font=font, anchor="lm")
                probe_items.append((im, txt))
                probe_meta.append(f"{txt} [{fpath.name}]")

    # Add controlled canvas O/D, r/h, and faint-t geometric generalization stress cases
    canvas_checks: list[tuple[Image.Image, str]] = []
    canvas_labels: list[str] = []

    # 1) Faint thin crossbar t ("at")
    arr_t = np.full((240, 840), 255, dtype=np.uint8)
    cv2.ellipse(arr_t, (230, 148), (18, 25), 0, 0, 360, 15, 10)
    cv2.line(arr_t, (248, 125), (248, 175), 15, 10)
    cv2.line(arr_t, (300, 68), (300, 175), 15, 10)
    cv2.line(arr_t, (300, 175), (318, 173), 15, 8)
    cv2.line(arr_t, (276, 100), (326, 98), 120, 1)
    canvas_checks.append((Image.fromarray(arr_t, mode="L").convert("RGB"), "at"))
    canvas_labels.append("faint_crossbar_at")

    # 2) Clean hand-drawn HELLO & slightly flat-left-O HELLO
    def _draw_hello(flat_left_o: bool) -> Image.Image:
        arr = np.full((240, 840), 255, dtype=np.uint8)
        # H
        cv2.line(arr, (90, 60), (90, 180), 15, 10)
        cv2.line(arr, (145, 60), (145, 180), 15, 10)
        cv2.line(arr, (90, 118), (145, 118), 15, 10)
        # E
        cv2.line(arr, (195, 60), (195, 180), 15, 10)
        cv2.line(arr, (195, 60), (250, 60), 15, 10)
        cv2.line(arr, (195, 118), (242, 118), 15, 10)
        cv2.line(arr, (195, 180), (252, 180), 15, 10)
        # L1
        cv2.line(arr, (295, 60), (295, 180), 15, 10)
        cv2.line(arr, (295, 180), (345, 180), 15, 10)
        # L2
        cv2.line(arr, (385, 60), (385, 180), 15, 10)
        cv2.line(arr, (385, 180), (435, 180), 15, 10)
        # O (either standard ellipse or slightly flat-left oval — still curved at corners, no vertical stem past top/bottom)
        if not flat_left_o:
            cv2.ellipse(arr, (515, 120), (34, 60), 0, 0, 360, 15, 10)
        else:
            pts = np.array(
                [
                    [492, 66], [516, 60], [540, 74], [550, 120],
                    [540, 166], [516, 180], [492, 174], [484, 145],
                    [484, 95],
                ],
                dtype=np.int32,
            )
            cv2.polylines(arr, [pts], isClosed=True, color=15, thickness=10, lineType=cv2.LINE_AA)
        return Image.fromarray(arr, mode="L").convert("RGB")

    canvas_checks.append((_draw_hello(False), "HELLO"))
    canvas_labels.append("canvas_clean_HELLO")
    canvas_checks.append((_draw_hello(True), "HELLO"))
    canvas_labels.append("canvas_flat_left_O_HELLO")

    # 3) Narrow r shoulder check ("lloo rnvv")
    arr_r = np.full((240, 920), 255, dtype=np.uint8)
    # l, l
    cv2.line(arr_r, (70, 56), (70, 176), 15, 9)
    cv2.line(arr_r, (105, 56), (105, 176), 15, 9)
    # o, o
    cv2.ellipse(arr_r, (158, 146), (22, 28), 0, 0, 360, 15, 9)
    cv2.ellipse(arr_r, (218, 146), (22, 28), 0, 0, 360, 15, 9)
    # r (x-height stem + arched shoulder)
    cv2.line(arr_r, (310, 118), (310, 176), 15, 9)
    cv2.ellipse(arr_r, (334, 134), (24, 18), 0, 180, 330, 15, 8)
    # n
    cv2.line(arr_r, (382, 118), (382, 176), 15, 9)
    cv2.ellipse(arr_r, (406, 134), (24, 18), 0, 180, 360, 15, 9)
    cv2.line(arr_r, (430, 134), (430, 176), 15, 9)
    # v, v
    cv2.line(arr_r, (465, 118), (488, 176), 15, 9)
    cv2.line(arr_r, (488, 176), (511, 118), 15, 9)
    cv2.line(arr_r, (535, 118), (558, 176), 15, 9)
    cv2.line(arr_r, (558, 176), (581, 118), 15, 9)
    canvas_checks.append((Image.fromarray(arr_r, mode="L").convert("RGB"), "lloo rnvv"))
    canvas_labels.append("canvas_lloo_rnvv")

    return {
        "emnist_random_raw": emnist_raw,
        "unseen_fonts_raw": font_raw,
        "required_probes_raw": probe_items,
        "required_probes_labels": probe_meta,  # type: ignore[dict-item]
        "canvas_stress_raw": canvas_checks,
        "canvas_stress_labels": canvas_labels,  # type: ignore[dict-item]
    }


def compare_v20_vs_v21(
    v20_ckpt: Path = DEFAULT_CRNN_CHECKPOINT_PATH,
    v20_cal: Path = DEFAULT_CRNN_CALIBRATION_PATH,
    v21_ckpt: Path = DEFAULT_CRNN_V21_CHECKPOINT_PATH,
    v21_cal: Path = DEFAULT_CRNN_V21_CALIBRATION_PATH,
    output_path: Path = DEFAULT_CRNN_V21_COMPARISON_PATH,
    max_real_per_split: int = 1200,
    num_threads: int = 4,
    v20_seq_dir: Path = SEQ_DATA_DIR,
    v21_seq_dir: Path = SEQ_V21_DATA_DIR,
    emnist_dir: Path = DATA_DIR,
    max_synthetic_samples: int | None = None,
    samples_per_ood_condition: int = 25,
    decode_mode: str = "beam_search",
) -> dict[str, Any]:
    """Run fair side-by-side comparison of AlphaVision 2.0 and candidate 2.1 on identical test data."""
    torch.set_num_threads(max(1, int(num_threads)))

    pred_v20 = AlphaVisionSequencePredictor.from_artifacts(v20_ckpt, v20_cal, decode_mode=decode_mode)
    pred_v21 = AlphaVisionSequencePredictor.from_artifacts(v21_ckpt, v21_cal, decode_mode=decode_mode)

    # 1. Paired real test splits (exact identical underlying samples!)
    try:
        iam_v20 = prepare_iam_word_crops(seq_dir=v20_seq_dir, download=False).get("test", [])
        iam_v21 = prepare_iam_word_crops(seq_dir=v21_seq_dir, download=False, profile="v21").get("test", [])
        iam_a, iam_b = _pair_real_records(iam_v20, iam_v21, limit=max_real_per_split)
    except FileNotFoundError:
        iam_a, iam_b = [], []

    try:
        gnhk_v20 = prepare_gnhk_crops(seq_dir=v20_seq_dir, download=False).get("test", [])
        gnhk_v21 = prepare_gnhk_crops(seq_dir=v21_seq_dir, download=False, profile="v21").get("test", [])
        gw_a, gw_b = _pair_real_records(
            [r for r in gnhk_v20 if r.source == "gnhk_word"],
            [r for r in gnhk_v21 if r.source == "gnhk_word"],
            limit=max_real_per_split,
        )
        gp_a, gp_b = _pair_real_records(
            [r for r in gnhk_v20 if r.source == "gnhk_phrase"],
            [r for r in gnhk_v21 if r.source == "gnhk_phrase"],
            limit=max_real_per_split,
        )
    except FileNotFoundError:
        gw_a, gw_b, gp_a, gp_b = [], [], [], []

    try:
        rwth_v20 = prepare_iam_line_test_crops(seq_dir=v20_seq_dir, max_chars=32, max_samples=400, download=False)
        rwth_v21 = prepare_iam_line_test_crops(seq_dir=v21_seq_dir, max_chars=32, max_samples=400, download=False, profile="v21")
        rw_a, rw_b = _pair_real_records(rwth_v20, rwth_v21, limit=400)
    except FileNotFoundError:
        rw_a, rw_b = [], []

    print(
        f"Paired locked real splits: IAM={len(iam_a)}, GNHK_words={len(gw_a)}, "
        f"GNHK_phrases={len(gp_a)}, RWTH_lines={len(rw_a)}",
        flush=True,
    )

    real_splits = {
        "iam_test_words": (iam_a, iam_b),
        "gnhk_test_words": (gw_a, gw_b),
        "gnhk_test_phrases": (gp_a, gp_b),
        "iam_rwth_lines": (rw_a, rw_b),
    }

    comparison: dict[str, Any] = {
        "v20_checkpoint": str(v20_ckpt),
        "v21_checkpoint": str(v21_ckpt),
        "real_benchmarks": {},
        "real_aggregate_metrics": {},
        "real_aggregate_confusions": {},
        "synthetic_benchmarks": {},
        "synthetic_aggregate_metrics": {},
        "synthetic_aggregate_confusions": {},
        "required_probes": {},
        "canvas_checks": {},
        "ood_and_rejection": {},
        "latency_and_memory": {},
    }

    for model_tag, predictor, idx_side in (("v20", pred_v20, 0), ("v21", pred_v21, 1)):
        agg_preds: list[str] = []
        agg_tgts: list[str] = []
        for split_name, pair in real_splits.items():
            recs = pair[idx_side]
            res = _eval_strip_records(predictor, recs)
            comparison["real_benchmarks"].setdefault(split_name, {})[model_tag] = {
                "metrics": res["metrics"],
                "confusions": res["confusions"],
            }
            agg_preds.extend(res["predictions"])
            agg_tgts.extend(res["targets"])
        agg_m = compute_sequence_metrics(agg_preds, agg_tgts)
        comparison["real_aggregate_metrics"][model_tag] = {
            "total_samples": agg_m["total_samples"],
            "cer": round(float(agg_m["cer"]), 4),
            "seq_accuracy": round(float(agg_m["seq_accuracy"]), 4),
            "case_insensitive_cer": round(float(agg_m["case_insensitive_cer"]), 4),
        }
        comparison["real_aggregate_confusions"][model_tag] = summarize_targeted_confusions(
            agg_preds, agg_tgts
        )

    # 2. Identical raw synthetic & random-string benchmarks
    try:
        emnist_test = EMNISTByClassSequenceComposer(data_dir=emnist_dir, split="test", download=False)
    except Exception:
        emnist_test = None
    font_test = CursiveFontSequenceRenderer(split="test")
    raw_sets = _build_synthetic_canvas_probes(
        emnist_test,
        font_test,
        max_synthetic_samples=max_synthetic_samples,
    )

    for model_tag, predictor in (("v20", pred_v20), ("v21", pred_v21)):
        synth_preds: list[str] = []
        synth_tgts: list[str] = []
        for split_name in ("emnist_random_raw", "unseen_fonts_raw"):
            res = _eval_raw_images(predictor, raw_sets[split_name])
            comparison["synthetic_benchmarks"].setdefault(split_name, {})[model_tag] = {
                "metrics": res["metrics"],
                "confusions": res["confusions"],
            }
            synth_preds.extend(res["predictions"])
            synth_tgts.extend(res["targets"])
        syn_m = compute_sequence_metrics(synth_preds, synth_tgts)
        comparison["synthetic_aggregate_metrics"][model_tag] = {
            "total_samples": syn_m["total_samples"],
            "cer": round(float(syn_m["cer"]), 4),
            "seq_accuracy": round(float(syn_m["seq_accuracy"]), 4),
            "case_insensitive_cer": round(float(syn_m["case_insensitive_cer"]), 4),
        }
        comparison["synthetic_aggregate_confusions"][model_tag] = summarize_targeted_confusions(
            synth_preds, synth_tgts
        )

        # Required explicit probes (QXMPZ, aBcDe, lloo, rnvv, xQzPm, HELLO, Alpha Vision)
        probe_res = []
        probe_exact = 0
        probe_edits = 0
        probe_chars = 0
        for (im, tgt), desc in zip(raw_sets["required_probes_raw"], raw_sets["required_probes_labels"]):
            r = predictor.predict(im)
            probe_exact += int(r.raw_decoded_text == tgt)
            probe_edits += levenshtein_distance(r.raw_decoded_text, tgt)
            probe_chars += len(tgt)
            probe_res.append(
                {
                    "probe": desc,
                    "target": tgt,
                    "pred": r.raw_decoded_text,
                    "exact": r.raw_decoded_text == tgt,
                    "conf": round(float(r.sequence_confidence), 4),
                    "uncertain": bool(r.is_uncertain),
                }
            )
        comparison["required_probes"][model_tag] = {
            "total": len(probe_res),
            "exact_matches": probe_exact,
            "seq_accuracy": round(probe_exact / max(1, len(probe_res)), 4),
            "cer": round(probe_edits / max(1, probe_chars), 4),
            "details": probe_res,
        }

        # Faint crossbar & canvas checks
        cc_out = []
        cc_labels = raw_sets.get("canvas_stress_labels", [f"case_{i}" for i in range(len(raw_sets["canvas_stress_raw"]))])
        for (im, tgt), label in zip(raw_sets["canvas_stress_raw"], cc_labels):
            r = predictor.predict(im)
            cc_out.append(
                {
                    "case": label,
                    "target": tgt,
                    "pred": r.raw_decoded_text,
                    "conf": round(float(r.sequence_confidence), 4),
                    "uncertain": bool(r.is_uncertain),
                }
            )
        comparison["canvas_checks"][model_tag] = cc_out

        # Independent OOD / blank / multiline / invalid checks
        comparison["ood_and_rejection"][model_tag] = run_generalization_and_rejection_suite(
            predictor=predictor,
            emnist_test=emnist_test,
            font_test=font_test,
            samples_per_condition=samples_per_ood_condition,
            seed=9991,
        )["rejection_checks"]

    # 3. CPU Latency & Memory on 80 shared raw test images (realistic end-to-end)
    timing_imgs = [im for im, _ in (raw_sets["emnist_random_raw"][:40] + raw_sets["unseen_fonts_raw"][:40])]
    comparison["latency_and_memory"]["v20"] = _measure_cpu_latency_and_memory(
        pred_v20, timing_imgs, v20_ckpt
    )
    comparison["latency_and_memory"]["v21"] = _measure_cpu_latency_and_memory(
        pred_v21, timing_imgs, v21_ckpt
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"Saved v2.0 vs v2.1 comparison report to {output_path}", flush=True)
    return comparison


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare AlphaVision 2.0 vs 2.1 on identical data.")
    parser.add_argument("--v20-checkpoint", type=Path, default=DEFAULT_CRNN_CHECKPOINT_PATH)
    parser.add_argument("--v20-calibration", type=Path, default=DEFAULT_CRNN_CALIBRATION_PATH)
    parser.add_argument("--v21-checkpoint", type=Path, default=DEFAULT_CRNN_V21_CHECKPOINT_PATH)
    parser.add_argument("--v21-calibration", type=Path, default=DEFAULT_CRNN_V21_CALIBRATION_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_CRNN_V21_COMPARISON_PATH)
    parser.add_argument("--max-real-per-split", type=int, default=1200)
    parser.add_argument("--num-threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    compare_v20_vs_v21(
        v20_ckpt=args.v20_checkpoint,
        v20_cal=args.v20_calibration,
        v21_ckpt=args.v21_checkpoint,
        v21_cal=args.v21_calibration,
        output_path=args.output_path,
        max_real_per_split=args.max_real_per_split,
        num_threads=args.num_threads,
    )


if __name__ == "__main__":
    main()
