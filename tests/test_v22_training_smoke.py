"""End-to-end bounded smoke tests for AlphaVision 2.2 dataset building, training, calibration, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from alphavision.data.v22_dataset import (
    V22WidthBucketBatchSampler,
    prepare_gnhk_v22_cache,
    prepare_iam_line_cache,
    prepare_synthetic_v22_cache,
    verify_iam_line_disjoint_hashes,
    v22_collate_fn,
    V22SequenceDataset,
)
from alphavision.evaluation.evaluate_v22 import run_v22_locked_evaluation
from alphavision.inference.v22_predictor import AlphaVisionV22Predictor
from alphavision.training.calibrate_v22 import run_v22_calibration
from alphavision.training.train_v22 import build_v22_training_corpora, run_v22_training_stage
from alphavision.v22_config import CRNNV22TrainingConfig


def test_v22_bounded_dataset_prep_bucketed_loader_and_disjoint_splits(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    counts = verify_iam_line_disjoint_hashes()
    assert counts.get("train", 0) == 6482
    assert counts.get("val", 0) == 976
    assert counts.get("test", 0) == 2915

    iam_sub = prepare_iam_line_cache("train", cache_root=cache_root, max_samples=6)
    gnhk_sub = prepare_gnhk_v22_cache("val", cache_root=cache_root, max_pages=1)
    syn_sub = prepare_synthetic_v22_cache("train", num_samples=16, seed=101, cache_root=cache_root)
    assert len(iam_sub) >= 4
    assert len(gnhk_sub) >= 3
    assert len(syn_sub) >= 12

    combined = iam_sub + gnhk_sub + syn_sub
    ds = V22SequenceDataset(combined, cache_root=cache_root, augment=True)
    sampler = V22WidthBucketBatchSampler(combined, shuffle=True, seed=101, batch_scale=0.5)
    assert len(sampler) >= 1
    first_batch = v22_collate_fn([ds[i] for i in next(iter(sampler))])
    assert first_batch["images"].ndim == 4
    assert first_batch["images"].shape[2] == 64
    assert first_batch["images"].shape[3] % 4 == 0


def test_v22_resumable_stage1_stage2_calibrate_evaluate_smoke(tmp_path: Path) -> None:
    cache_root = tmp_path / "v22_cache"
    ckpt1 = tmp_path / "s1.pt"
    ckpt2 = tmp_path / "s2.pt"
    hist_path = tmp_path / "history.json"
    curves_path = tmp_path / "curves.png"
    cal_path = tmp_path / "cal.json"
    cal_plot_path = tmp_path / "cal_plot.png"
    eval_path = tmp_path / "eval.json"
    cmp_path = tmp_path / "cmp.json"

    cfg = CRNNV22TrainingConfig(
        seed=77,
        stage1_epochs=2,
        stage2_epochs=1,
        include_iam=True,
        num_threads=4,
    )
    corpora = build_v22_training_corpora(
        cfg,
        cache_root=cache_root,
        max_iam_train=8,
        max_iam_val=6,
        max_gnhk_train_pages=1,
        max_gnhk_val_pages=1,
        num_synth_train=18,
        num_synth_val=10,
    )

    # 1. Stage 1 epoch 1, then resume to epoch 2
    s1_ep1 = run_v22_training_stage(
        stage=1,
        cfg=cfg,
        corpora=corpora,
        cache_root=cache_root,
        stage1_checkpoint_path=ckpt1,
        stage2_checkpoint_path=ckpt2,
        history_path=hist_path,
        curves_path=curves_path,
        resume=False,
        max_epochs_override=1,
        batch_scale=0.25,
    )
    assert ckpt1.exists()
    assert s1_ep1["epochs_completed"] == 1

    s1_ep2 = run_v22_training_stage(
        stage=1,
        cfg=cfg,
        corpora=corpora,
        cache_root=cache_root,
        stage1_checkpoint_path=ckpt1,
        stage2_checkpoint_path=ckpt2,
        history_path=hist_path,
        curves_path=curves_path,
        resume=True,
        max_epochs_override=2,
        batch_scale=0.25,
    )
    assert s1_ep2["epochs_completed"] == 2
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    assert len(hist) == 2

    # 2. Stage 2 warm-starts from Stage 1 checkpoint
    s2 = run_v22_training_stage(
        stage=2,
        cfg=cfg,
        corpora=corpora,
        cache_root=cache_root,
        stage1_checkpoint_path=ckpt1,
        stage2_checkpoint_path=ckpt2,
        history_path=hist_path,
        curves_path=curves_path,
        resume=False,
        max_epochs_override=1,
        batch_scale=0.25,
    )
    assert ckpt2.exists()
    assert curves_path.exists()
    assert s2["stage"] == 2

    # 3. Validation calibration (does not overwrite global artifacts)
    cal_payload = run_v22_calibration(
        checkpoint_path=ckpt2,
        calibration_output_path=cal_path,
        plot_output_path=cal_plot_path,
        cache_root=cache_root,
        max_iam_val=6,
        max_gnhk_val_pages=1,
        num_synth_val=10,
        seed=77,
    )
    assert cal_path.exists()
    assert cal_plot_path.exists()
    assert cal_payload["calibrated"] is True

    # 4. Bounded locked evaluation + v2.0/v2.1 comparison check
    eval_out = run_v22_locked_evaluation(
        checkpoint_path=ckpt2,
        calibration_path=cal_path,
        eval_output_path=eval_path,
        comparison_output_path=cmp_path,
        cache_root=cache_root,
        max_iam_test=6,
        max_gnhk_test_pages=1,
        num_synth_test=10,
        compare_prior=True,
    )
    assert eval_path.exists()
    assert cmp_path.exists()
    report = eval_out["report"]
    assert report["iam_line_test"]["count"] >= 4
    assert report["gnhk_full_page_test"]["pages_evaluated"] == 1
    assert report["required_probe_and_ood"]["ood_total"] > 0

    # Verify AlphaVisionV22Predictor loads isolated tmp artifacts cleanly
    pred = AlphaVisionV22Predictor.from_artifacts(ckpt2, cal_path)
    assert pred.thresholds.calibrated is True


def test_v22_permissive_only_excludes_iam_strictly(tmp_path: Path) -> None:
    cfg = CRNNV22TrainingConfig(seed=91, include_iam=False)
    corpora = build_v22_training_corpora(
        cfg,
        cache_root=tmp_path / "perm_cache",
        max_gnhk_train_pages=1,
        max_gnhk_val_pages=1,
        num_synth_train=8,
        num_synth_val=6,
    )
    assert all(r.commercial_permitted for r in corpora["train_real"])
    assert all(r.dataset != "iam_line" for r in corpora["train_real"])
    assert all(r.dataset != "iam_line" for r in corpora["val_real"])
