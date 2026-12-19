"""Smoke tests for CRNN validation calibration and evaluation pipeline."""

from __future__ import annotations

import numpy as np

from alphavision.data.sequence_dataset import FixedSequenceDataset, HybridSequenceDataset
from alphavision.data.synthetic_sequences import CursiveFontSequenceRenderer
from alphavision.evaluation.evaluate_crnn import run_crnn_evaluation
from alphavision.evaluation.sequence_metrics import (
    align_predicted_characters,
    compute_binary_calibration_metrics,
)
from alphavision.sequence_config import CRNNTrainingConfig
from alphavision.training.calibrate_crnn import (
    calibrate_crnn_model,
    generate_validation_sequence_ood_samples,
)
from alphavision.training.train_crnn import run_crnn_training


def test_align_predicted_characters_and_calibration_metrics() -> None:
    # Exact match
    assert align_predicted_characters("QXMPZ", "QXMPZ") == [1, 1, 1, 1, 1]
    # Substitution at index 2 and trailing insertion
    aligned = align_predicted_characters("abXdX", "abcd")
    assert len(aligned) == 5
    assert aligned[0] == 1 and aligned[1] == 1 and aligned[2] == 0

    cal = compute_binary_calibration_metrics(
        confidences=[0.95, 0.90, 0.20, 0.15],
        correct_labels=[1, 1, 0, 0],
        n_bins=5,
    )
    assert cal["count"] == 4
    assert 0.0 <= float(cal["ece"]) < 0.25
    assert 0.0 <= float(cal["brier"]) < 0.05


def test_calibrate_and_evaluate_crnn_end_to_end_smoke(tmp_path) -> None:
    font_renderer = CursiveFontSequenceRenderer(split="train")
    train_ds = HybridSequenceDataset(
        real_records=[],
        emnist_composer=None,
        font_renderer=font_renderer,
        epoch_size=24,
        is_train=True,
        real_fraction=0.0,
        font_fraction=1.0,
        seed=55,
    )
    rng = np.random.default_rng(56)
    val_items = []
    for txt in ("AB", "xQ", "hi", "go", "cat", "dog", "lloo", "rnvv"):
        strip_u8, _ = font_renderer.render_sequence(txt, rng)
        val_items.append((strip_u8, txt))
    val_ds = FixedSequenceDataset(val_items, norm_mean=0.5, norm_std=0.5)

    ckpt_path = tmp_path / "crnn.pt"
    hist_path = tmp_path / "hist.json"
    curves_path = tmp_path / "curves.png"
    cal_path = tmp_path / "cal.json"
    cal_plot_path = tmp_path / "cal_plot.png"
    eval_path = tmp_path / "eval.json"

    cfg = CRNNTrainingConfig(
        epochs=2,
        batch_size=8,
        max_lr=1e-3,
        seed=55,
        num_threads=4,
        hidden_size=32,
        num_lstm_layers=1,
        dropout=0.1,
        include_iam=False,
        train_samples_per_epoch=24,
        val_samples_per_split=8,
    )
    run_crnn_training(
        config=cfg,
        train_dataset=train_ds,
        val_datasets={"gnhk_val": val_ds, "arbitrary_val": val_ds},
        checkpoint_path=ckpt_path,
        history_path=hist_path,
        curves_path=curves_path,
    )

    ood = generate_validation_sequence_ood_samples(seed=57, count_per_category=2)
    assert len(ood) == 10

    cal_payload = calibrate_crnn_model(
        checkpoint_path=ckpt_path,
        calibration_path=cal_path,
        plot_path=cal_plot_path,
        val_datasets={"gnhk_val": val_ds, "arbitrary_val": val_ds},
        seed=55,
    )
    assert cal_path.exists()
    assert cal_plot_path.exists()
    assert 0.25 <= float(cal_payload["temperature"]) <= 4.0
    assert cal_payload["threshold_experiments"]

    report = run_crnn_evaluation(
        checkpoint_path=ckpt_path,
        calibration_path=cal_path,
        output_path=eval_path,
        seq_dir=tmp_path / "empty_seq_dir",
        max_test_per_split=16,
        download_iam_lines=False,
        seed=58,
    )
    assert eval_path.exists()
    assert "lexicon_bias_audit" in report
    assert "generalization_and_rejection" in report
    rej = report["generalization_and_rejection"]["rejection_checks"]
    assert rej["blank_rejected"] == rej["blank_total"]
    assert rej["invalid_input_raises_error"] is True
    assert rej["multiline_rejected"] is True
