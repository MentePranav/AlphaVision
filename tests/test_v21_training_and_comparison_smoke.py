"""Smoke tests for AlphaVision 2.1 stroke-safe augmentation, confusion metrics, training, calibration, and comparison."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from alphavision.data.sequence_dataset import FixedSequenceDataset, HybridSequenceDataset, augment_sequence_strip
from alphavision.data.synthetic_sequences import (
    CursiveFontSequenceRenderer,
    estimate_stroke_radius,
    sample_unbiased_text,
)
from alphavision.evaluation.compare_crnn import compare_v20_vs_v21
from alphavision.evaluation.sequence_metrics import (
    align_character_confusion_pairs,
    summarize_targeted_confusions,
)
from alphavision.inference.sequence_predictor import (
    AlphaVisionSequencePredictor,
    CRNNCalibrationThresholds,
)
from alphavision.sequence_config import CRNNTrainingConfig, V20_PREPROCESS_PROFILE, V21_PREPROCESS_PROFILE
from alphavision.training.calibrate_crnn import calibrate_crnn_model, generate_validation_sequence_ood_samples
from alphavision.training.train_crnn import compute_train_sequence_norm_stats, run_crnn_training


def test_estimate_stroke_radius_and_thick_only_augmentation() -> None:
    # 1px thin stroke should have radius ~ 1.0 and must NOT be wiped by repeated v21 augmentations
    thin = np.zeros((48, 96), dtype=np.uint8)
    cv2.line(thin, (16, 24), (80, 24), 230, 1)
    assert estimate_stroke_radius(thin) < 2.2

    rng = np.random.default_rng(7)
    for _ in range(15):
        out = augment_sequence_strip(thin, rng, profile="v21")
        assert np.count_nonzero(out > 20) > 10

    # Thick 9px stroke should report radius >= 2.2
    thick = np.zeros((48, 96), dtype=np.uint8)
    cv2.line(thick, (16, 24), (80, 24), 240, 9)
    assert estimate_stroke_radius(thick) >= 2.2


def test_v21_confusion_alignment_and_summary() -> None:
    pairs = align_character_confusion_pairs("HELLD", "HELLO")
    assert pairs[-1] == ("D", "O")

    summary = summarize_targeted_confusions(
        predictions=["HELLD", "hvv", "al", "a"],
        targets=["HELLO", "rvv", "at", "at"],
    )
    assert summary["O"]["total"] == 1
    assert summary["O"]["correct"] == 0
    assert summary["O_as_D"] == 1
    assert summary["D"]["total"] == 0
    assert summary["r"]["total"] == 1
    assert summary["r_as_h"] == 1
    assert summary["t"]["total"] == 2
    assert summary["t_as_l"] == 1
    assert summary["t"]["deletions"] == 1


def test_v21_sample_unbiased_text_has_valid_alphabet_only() -> None:
    rng = np.random.default_rng(11)
    for _ in range(100):
        txt = sample_unbiased_text(rng, mode="mixed", profile="v21")
        assert len(txt) >= 1
        assert all(("A" <= c <= "Z") or ("a" <= c <= "z") or c == " " for c in txt)


def test_v21_training_profile_persistence_and_compare_smoke(tmp_path: Path) -> None:
    artifacts: dict[str, tuple[Path, Path]] = {}
    for prof_name, prof_obj in (("v20", V20_PREPROCESS_PROFILE), ("v21", V21_PREPROCESS_PROFILE)):
        font_renderer = CursiveFontSequenceRenderer(split="train", profile=prof_obj)
        rng = np.random.default_rng(101)
        val_items = []
        for txt in ("HELLO", "at", "rnvv", "QXMPZ", "aBcDe", "lloo"):
            strip_u8, _ = font_renderer.render_sequence(txt, rng)
            val_items.append((strip_u8, txt))

        ds = HybridSequenceDataset(
            real_records=[],
            emnist_composer=None,
            font_renderer=font_renderer,
            epoch_size=16,
            is_train=True,
            real_fraction=0.0,
            font_fraction=1.0,
            seed=101,
            profile=prof_obj,
        )
        mean, std = compute_train_sequence_norm_stats(ds, sample_count=8)
        ds.norm_mean = mean
        ds.norm_std = std
        val_ds_p = FixedSequenceDataset(val_items, norm_mean=mean, norm_std=std)

        ckpt = tmp_path / f"crnn_{prof_name}.pt"
        hist = tmp_path / f"hist_{prof_name}.json"
        curves = tmp_path / f"curves_{prof_name}.png"
        cal = tmp_path / f"cal_{prof_name}.json"
        cal_plot = tmp_path / f"cal_{prof_name}.png"

        cfg = CRNNTrainingConfig(
            profile=prof_name,
            epochs=1,
            batch_size=8,
            max_lr=1e-3,
            seed=101,
            num_threads=2,
            hidden_size=32,
            num_lstm_layers=1,
            dropout=0.1,
            include_iam=False,
            train_samples_per_epoch=16,
            val_samples_per_split=6,
        )
        run_crnn_training(
            config=cfg,
            train_dataset=ds,
            val_datasets={"gnhk_val": val_ds_p, "arbitrary_val": val_ds_p},
            checkpoint_path=ckpt,
            history_path=hist,
            curves_path=curves,
        )
        calibrate_crnn_model(
            checkpoint_path=ckpt,
            val_datasets={"gnhk_val": val_ds_p, "arbitrary_val": val_ds_p},
            calibration_path=cal,
            plot_path=cal_plot,
            decode_mode="greedy",
            seed=105,
        )
        pred = AlphaVisionSequencePredictor.from_artifacts(ckpt, cal)
        assert pred.profile.name == prof_name
        assert pred.profile.max_width == prof_obj.max_width
        artifacts[prof_name] = (ckpt, cal)

    empty_v20_seq = tmp_path / "seq_v20"
    empty_v21_seq = tmp_path / "seq_v21"
    empty_v20_seq.mkdir()
    empty_v21_seq.mkdir()
    out_json = tmp_path / "cmp.json"

    report = compare_v20_vs_v21(
        v20_ckpt=artifacts["v20"][0],
        v20_cal=artifacts["v20"][1],
        v21_ckpt=artifacts["v21"][0],
        v21_cal=artifacts["v21"][1],
        output_path=out_json,
        max_real_per_split=4,
        num_threads=2,
        v20_seq_dir=empty_v20_seq,
        v21_seq_dir=empty_v21_seq,
        emnist_dir=tmp_path / "no_emnist",
        max_synthetic_samples=4,
        samples_per_ood_condition=2,
        decode_mode="greedy",
    )
    assert out_json.exists()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    for key in (
        "real_benchmarks",
        "real_aggregate_confusions",
        "synthetic_benchmarks",
        "synthetic_aggregate_confusions",
        "required_probes",
        "canvas_checks",
        "ood_and_rejection",
        "latency_and_memory",
    ):
        assert key in parsed
        assert key in report
    assert len(parsed["canvas_checks"]["v21"]) == 4
    assert parsed["latency_and_memory"]["v21"]["n_timed"] > 0
    assert parsed["latency_and_memory"]["v21"]["rss_mb"] > 0.0
