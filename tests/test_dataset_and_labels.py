"""Tests for EMNIST dataset loading, orientation fix, label mapping, and leak-free splitting."""

from __future__ import annotations

import numpy as np
import pytest

from alphavision.config import DATA_DIR, LETTERS, NUM_CLASSES
from alphavision.data.dataset import (
    fix_emnist_orientation,
    index_to_letter,
    letter_to_index,
    load_emnist_splits,
    raw_target_to_index,
)


def test_label_mapping_roundtrip_and_bounds() -> None:
    assert len(LETTERS) == NUM_CLASSES == 26
    for idx, letter in enumerate(LETTERS):
        raw_target = idx + 1
        mapped_idx = raw_target_to_index(raw_target)
        assert mapped_idx == idx
        assert index_to_letter(mapped_idx) == letter
        assert letter_to_index(letter) == idx
        assert letter_to_index(letter.lower()) == idx

    for bad_target in (0, -1, 27, 100):
        with pytest.raises(ValueError):
            raw_target_to_index(bad_target)

    for bad_index in (-1, 26, 99):
        with pytest.raises(ValueError):
            index_to_letter(bad_index)

    for bad_letter in ("", "1", "AB", "?"):
        with pytest.raises(ValueError):
            letter_to_index(bad_letter)


def test_emnist_orientation_fix_2d_and_3d() -> None:
    # Asymmetric L-shape in row-major: vertical bar on col 2, bottom foot on row 5
    upright = np.zeros((8, 8), dtype=np.uint8)
    upright[1:6, 2] = 255
    upright[5, 2:6] = 255

    emnist_raw = upright.T
    fixed_2d = fix_emnist_orientation(emnist_raw)
    assert np.array_equal(fixed_2d, upright)

    batch_raw = np.stack([emnist_raw, emnist_raw], axis=0)
    fixed_3d = fix_emnist_orientation(batch_raw)
    assert fixed_3d.shape == (2, 8, 8)
    assert np.array_equal(fixed_3d[0], upright)
    assert np.array_equal(fixed_3d[1], upright)


def test_emnist_splits_no_leakage_and_upright_real_samples() -> None:
    raw_train_file = DATA_DIR / "EMNIST" / "raw" / "emnist-letters-train-images-idx3-ubyte"
    if not raw_train_file.exists():
        pytest.skip("EMNIST raw files not present locally.")

    splits = load_emnist_splits(data_dir=DATA_DIR, val_fraction=0.10, seed=42, download=False)
    assert splits.train_images.shape == (112320, 28, 28)
    assert splits.val_images.shape == (12480, 28, 28)
    assert splits.test_images.shape == (20800, 28, 28)

    # Check stratified label balance (4,320 per class in train, 480 per class in val)
    _, train_counts = np.unique(splits.train_labels, return_counts=True)
    _, val_counts = np.unique(splits.val_labels, return_counts=True)
    assert np.all(train_counts == 4320)
    assert np.all(val_counts == 480)

    # Verify normalization stats are computed strictly on train split
    train_float = splits.train_images.astype(np.float64) / 255.0
    assert abs(splits.norm_mean - float(train_float.mean())) < 1e-6
    assert abs(splits.norm_std - float(train_float.std())) < 1e-6

    # Verify EMNIST 'T' class mean is upright (top crossbar brighter than bottom half)
    t_idx = letter_to_index("T")
    t_mean = splits.train_images[splits.train_labels == t_idx][:400].mean(axis=0)
    assert t_mean[:12, :].sum() > t_mean[16:, :].sum() * 1.4
    # Verify EMNIST 'L' class mean has left vertical stem > right side & bottom foot > top
    l_idx = letter_to_index("L")
    l_mean = splits.train_images[splits.train_labels == l_idx][:400].mean(axis=0)
    assert l_mean[:, :14].sum() > l_mean[:, 14:].sum()
    assert l_mean[14:, :].sum() > l_mean[:14, :].sum()
