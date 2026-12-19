"""EMNIST Letters loading, orientation correction, label mapping, and leak-free splits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import requests
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset
from torchvision.datasets import EMNIST

from alphavision.config import (
    DATA_DIR,
    DEFAULT_SEED,
    INDEX_TO_LETTER,
    LETTER_TO_INDEX,
    NUM_CLASSES,
    VAL_FRACTION,
)

EMNIST_GZIP_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
EMNIST_GZIP_MD5 = "58c8d27c78d21e728a6bc7b3cc06412e"


@dataclass(frozen=True)
class EMNISTDataSplits:
    """Disjoint stratified train, validation, and test arrays with train-only normalization stats."""

    train_images: np.ndarray
    train_labels: np.ndarray
    val_images: np.ndarray
    val_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    norm_mean: float
    norm_std: float


def raw_target_to_index(raw_target: int) -> int:
    """Convert 1-indexed EMNIST Letters target (1..26) to 0-indexed class id (0..25)."""
    target_int = int(raw_target)
    if not 1 <= target_int <= NUM_CLASSES:
        raise ValueError(
            f"EMNIST Letters target must be in [1, {NUM_CLASSES}], got {raw_target!r}."
        )
    return target_int - 1


def index_to_letter(class_index: int) -> str:
    """Convert 0-indexed class id (0..25) to uppercase letter A-Z."""
    idx = int(class_index)
    if idx not in INDEX_TO_LETTER:
        raise ValueError(f"Class index must be in [0, {NUM_CLASSES - 1}], got {class_index!r}.")
    return INDEX_TO_LETTER[idx]


def letter_to_index(letter: str) -> int:
    """Convert English letter (case-insensitive) to 0-indexed class id (0..25)."""
    normalized = str(letter).strip().upper()
    if normalized not in LETTER_TO_INDEX:
        raise ValueError(f"Expected single English letter A-Z, got {letter!r}.")
    return LETTER_TO_INDEX[normalized]


def fix_emnist_orientation(images: np.ndarray) -> np.ndarray:
    """Correct EMNIST's column-major orientation via spatial transpose.

    EMNIST images are stored transposed relative to standard row-major orientation.
    Supports both single 2D images (H, W) and batches (N, H, W).
    """
    arr = np.asarray(images)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr.T)
    if arr.ndim == 3:
        return np.ascontiguousarray(np.swapaxes(arr, 1, 2))
    raise ValueError(f"Expected 2D or 3D array for EMNIST orientation fix, got shape {arr.shape}.")


def _md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_emnist_downloaded(data_dir: Path = DATA_DIR) -> None:
    """Ensure EMNIST Letters raw files are present, using resilient resumable HTTP if needed."""
    raw_dir = Path(data_dir) / "EMNIST" / "raw"
    required = [
        raw_dir / "emnist-letters-train-images-idx3-ubyte",
        raw_dir / "emnist-letters-train-labels-idx1-ubyte",
        raw_dir / "emnist-letters-test-images-idx3-ubyte",
        raw_dir / "emnist-letters-test-labels-idx1-ubyte",
    ]
    if all(path.exists() and path.stat().st_size > 0 for path in required):
        return

    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "gzip.zip"

    if not (archive_path.exists() and _md5_file(archive_path) == EMNIST_GZIP_MD5):
        existing_size = archive_path.stat().st_size if archive_path.exists() else 0
        headers = {"User-Agent": "AlphaVision/1.0"}
        mode = "wb"
        if existing_size > 0:
            headers["Range"] = f"bytes={existing_size}-"
            mode = "ab"

        with requests.get(
            EMNIST_GZIP_URL, headers=headers, stream=True, timeout=(20, 60)
        ) as resp:
            if resp.status_code == 200 and existing_size > 0:
                mode = "wb"
            elif resp.status_code not in (200, 206):
                resp.raise_for_status()

            with archive_path.open(mode) as out_file:
                for chunk in resp.iter_content(chunk_size=1024 * 64):
                    if chunk:
                        out_file.write(chunk)

        if _md5_file(archive_path) != EMNIST_GZIP_MD5:
            raise RuntimeError(
                f"Downloaded EMNIST archive failed MD5 verification at {archive_path}."
            )


def load_emnist_splits(
    data_dir: Path = DATA_DIR,
    val_fraction: float = VAL_FRACTION,
    seed: int = DEFAULT_SEED,
    download: bool = True,
) -> EMNISTDataSplits:
    """Load EMNIST Letters and construct leak-free stratified train/val/test splits."""
    if not 0.0 < val_fraction < 0.5:
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}.")

    data_path = Path(data_dir)
    if download:
        ensure_emnist_downloaded(data_path)

    raw_train = EMNIST(root=str(data_path), split="letters", train=True, download=download)
    raw_test = EMNIST(root=str(data_path), split="letters", train=False, download=download)

    pool_images = fix_emnist_orientation(raw_train.data.numpy()).astype(np.uint8)
    pool_raw_targets = raw_train.targets.numpy()
    pool_labels = np.array(
        [raw_target_to_index(t) for t in pool_raw_targets], dtype=np.int64
    )

    test_images = fix_emnist_orientation(raw_test.data.numpy()).astype(np.uint8)
    test_raw_targets = raw_test.targets.numpy()
    test_labels = np.array(
        [raw_target_to_index(t) for t in test_raw_targets], dtype=np.int64
    )

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_fraction, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(pool_images, pool_labels))

    train_images = pool_images[train_idx]
    train_labels = pool_labels[train_idx]
    val_images = pool_images[val_idx]
    val_labels = pool_labels[val_idx]

    # Strict ML practice: compute normalization statistics solely from train split.
    train_float = train_images.astype(np.float64) / 255.0
    norm_mean = float(train_float.mean())
    norm_std = float(train_float.std())

    return EMNISTDataSplits(
        train_images=train_images,
        train_labels=train_labels,
        val_images=val_images,
        val_labels=val_labels,
        test_images=test_images,
        test_labels=test_labels,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )


class EMNISTArrayDataset(Dataset):
    """PyTorch Dataset backed by pre-oriented uint8 (N, 28, 28) images and 0..25 labels."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Callable[[np.ndarray], torch.Tensor] | None = None,
    ) -> None:
        if len(images) != len(labels):
            raise ValueError(
                f"Mismatched dataset lengths: {len(images)} images vs {len(labels)} labels."
            )
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        image = self.images[idx]
        label = int(self.labels[idx])
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)
        return tensor, label
