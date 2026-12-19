"""Smoke tests for CRNN training pipeline, checkpoint loading, and permissive-only config."""

from __future__ import annotations

import numpy as np

from alphavision.data.sequence_dataset import FixedSequenceDataset, HybridSequenceDataset
from alphavision.data.synthetic_sequences import CursiveFontSequenceRenderer
from alphavision.evaluation.sequence_metrics import compute_sequence_metrics, levenshtein_distance
from alphavision.inference.sequence_predictor import (
    AlphaVisionSequencePredictor,
    CRNNCalibrationThresholds,
)
from alphavision.sequence_config import CRNNTrainingConfig
from alphavision.training.train_crnn import (
    compute_train_sequence_norm_stats,
    run_crnn_training,
)


def test_sequence_metrics_edit_distance_and_case_sensitivity() -> None:
    assert levenshtein_distance("QXMPZ", "QXMPZ") == 0
    assert levenshtein_distance("aBcDe", "abcde") == 2
    assert levenshtein_distance("lloo", "loo") == 1

    m = compute_sequence_metrics(
        predictions=["QXMPZ", "aBcde", "hi world"],
        targets=["QXMPZ", "aBcDe", "hi world"],
    )
    assert m["total_samples"] == 3
    assert m["exact_matches"] == 2
    assert m["total_char_edits"] == 1
    assert abs(float(m["case_insensitive_cer"])) < 1e-9
    assert float(m["cer"]) > 0.0


def test_crnn_training_smoke_and_checkpoint_roundtrip(tmp_path) -> None:
    font_renderer = CursiveFontSequenceRenderer(split="train")
    train_ds = HybridSequenceDataset(
        real_records=[],
        emnist_composer=None,
        font_renderer=font_renderer,
        epoch_size=24,
        is_train=True,
        real_fraction=0.0,
        font_fraction=1.0,
        seed=123,
    )
    mean, std = compute_train_sequence_norm_stats(train_ds, sample_count=12)
    assert 0.0 <= mean <= 1.0
    assert std > 0.01
    train_ds.norm_mean = mean
    train_ds.norm_std = std

    rng = np.random.default_rng(99)
    val_items = []
    for txt in ("AB", "xQ", "hi", "go"):
        strip_u8, _ = font_renderer.render_sequence(txt, rng)
        val_items.append((strip_u8, txt))
    val_ds = FixedSequenceDataset(val_items, norm_mean=mean, norm_std=std)

    ckpt_path = tmp_path / "crnn_smoke.pt"
    hist_path = tmp_path / "crnn_hist.json"
    curves_path = tmp_path / "crnn_curves.png"

    cfg = CRNNTrainingConfig(
        epochs=2,
        batch_size=8,
        max_lr=1e-3,
        seed=123,
        num_threads=4,
        hidden_size=32,
        num_lstm_layers=1,
        dropout=0.1,
        include_iam=False,
        train_samples_per_epoch=24,
        val_samples_per_split=4,
    )
    history = run_crnn_training(
        config=cfg,
        train_dataset=train_ds,
        val_datasets={"gnhk_val": val_ds, "arbitrary_val": val_ds},
        checkpoint_path=ckpt_path,
        history_path=hist_path,
        curves_path=curves_path,
    )

    assert ckpt_path.exists()
    assert hist_path.exists()
    assert curves_path.exists()
    assert history["train_mode"] == "permissive_only"
    assert len(history["epochs"]) == 2

    cal_path = tmp_path / "crnn_cal.json"
    cal_path.write_text('{"temperature": 1.0}', encoding="utf-8")

    predictor = AlphaVisionSequencePredictor.from_artifacts(
        checkpoint_path=ckpt_path,
        calibration_path=cal_path,
    )
    res = predictor.predict_tensor(val_ds[0][0], valid_steps=val_ds[0][0].shape[-1] // 4)
    assert res.is_valid is True
    assert isinstance(res.predicted_text, str)
