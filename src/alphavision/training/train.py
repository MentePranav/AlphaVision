"""Reproducible PyTorch CNN training script and library module for AlphaVision."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from alphavision.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_TRAINING_HISTORY_PATH,
    LETTERS,
    NUM_CLASSES,
    TrainingConfig,
    ensure_project_dirs,
)
from alphavision.data.dataset import EMNISTArrayDataset, load_emnist_splits
from alphavision.data.transforms import EvalLetterTransform, TrainLetterAugmentation
from alphavision.models.cnn import AlphaVisionCNN


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, memory_format=torch.channels_last)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)
        total_loss += float(loss.item()) * y.size(0)
        total_correct += int((preds == y).sum().item())
        total_samples += int(y.size(0))

    return total_loss / max(1, total_samples), total_correct / max(1, total_samples)


@torch.no_grad()
def compute_class_prototypes(
    model: AlphaVisionCNN,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    norm_mean: float,
    norm_std: float,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute L2-normalized mean penultimate feature prototypes from training examples only."""
    target_device = device or torch.device("cpu")
    model.eval()
    eval_ds = EMNISTArrayDataset(
        train_images,
        train_labels,
        transform=EvalLetterTransform(norm_mean=norm_mean, norm_std=norm_std),
    )
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    sums = torch.zeros(NUM_CLASSES, model.embedding_dim, dtype=torch.float64)
    counts = torch.zeros(NUM_CLASSES, dtype=torch.long)

    for x, y in eval_loader:
        x = x.to(target_device, memory_format=torch.channels_last)
        _, feats = model.forward_with_features(x)
        feats_norm = F.normalize(feats.detach().cpu(), p=2, dim=1).to(torch.float64)
        for cls_idx in range(NUM_CLASSES):
            mask = y == cls_idx
            if torch.any(mask):
                sums[cls_idx] += feats_norm[mask].sum(dim=0)
                counts[cls_idx] += int(mask.sum().item())

    protos = sums / counts.clamp(min=1).unsqueeze(1)
    protos = F.normalize(protos, p=2, dim=1)
    return protos.to(torch.float32).numpy()


def _save_training_plot(history: list[dict[str, float]], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] * 100.0 for row in history]
    val_acc = [row["val_acc"] * 100.0 for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train Accuracy")
    axes[1].plot(epochs, val_acc, marker="s", label="Val Accuracy")
    axes[1].set_title("Classification Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_model(
    cfg: TrainingConfig = TrainingConfig(),
    data_dir: Path = DATA_DIR,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    history_path: Path = DEFAULT_TRAINING_HISTORY_PATH,
    download: bool = True,
) -> dict[str, Any]:
    """Train AlphaVisionCNN on EMNIST Letters train split and select best checkpoint on val."""
    ensure_project_dirs()
    _set_seed(cfg.seed)
    torch.set_num_threads(cfg.num_threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_emnist_splits(
        data_dir=data_dir,
        val_fraction=cfg.val_fraction,
        seed=cfg.seed,
        download=download,
    )

    train_dataset = EMNISTArrayDataset(
        splits.train_images,
        splits.train_labels,
        transform=TrainLetterAugmentation(
            norm_mean=splits.norm_mean, norm_std=splits.norm_std, seed=cfg.seed
        ),
    )
    val_dataset = EMNISTArrayDataset(
        splits.val_images,
        splits.val_labels,
        transform=EvalLetterTransform(
            norm_mean=splits.norm_mean, norm_std=splits.norm_std
        ),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model = AlphaVisionCNN(
        num_classes=NUM_CLASSES,
        base_channels=cfg.base_channels,
        dropout=cfg.dropout,
    ).to(device)
    model_exec = model.to(memory_format=torch.channels_last)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model_exec.parameters(), lr=cfg.max_lr / 10.0, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.max_lr,
        epochs=cfg.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.25,
    )

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    print(
        f"Training AlphaVisionCNN ({sum(p.numel() for p in model_exec.parameters()):,} params) "
        f"on {device} | train={len(train_dataset):,}, val={len(val_dataset):,}, "
        f"epochs={cfg.epochs}, batch_size={cfg.batch_size}",
        flush=True,
    )

    total_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        ep_start = time.perf_counter()
        model_exec.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for x, y in train_loader:
            x = x.to(device, memory_format=torch.channels_last)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model_exec(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()

            preds = logits.argmax(dim=1)
            running_loss += float(loss.item()) * y.size(0)
            running_correct += int((preds == y).sum().item())
            running_samples += int(y.size(0))

        train_loss = running_loss / max(1, running_samples)
        train_acc = running_correct / max(1, running_samples)
        val_loss, val_acc = _evaluate_loader(model_exec, val_loader, criterion, device)
        ep_sec = time.perf_counter() - ep_start

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(row)

        improved = val_acc > best_val_acc or (
            abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().contiguous().clone()
                for k, v in model_exec.state_dict().items()
            }

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_sec:5.1f}s) | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            f"{' *best*' if improved else ''}",
            flush=True,
        )

    assert best_state_dict is not None
    model_exec.load_state_dict(best_state_dict)
    model_exec.to(device, memory_format=torch.channels_last)

    class_prototypes = compute_class_prototypes(
        model_exec,
        splits.train_images,
        splits.train_labels,
        norm_mean=splits.norm_mean,
        norm_std=splits.norm_std,
        batch_size=cfg.batch_size,
        device=device,
    )

    total_minutes = (time.perf_counter() - total_start) / 60.0
    checkpoint_payload = {
        "model_state_dict": best_state_dict,
        "model_config": {
            "num_classes": NUM_CLASSES,
            "base_channels": cfg.base_channels,
            "dropout": cfg.dropout,
            "embedding_dim": model.embedding_dim,
        },
        "normalization": {
            "mean": splits.norm_mean,
            "std": splits.norm_std,
        },
        "letters": list(LETTERS),
        "class_prototypes": class_prototypes,
        "training_summary": {
            "best_epoch": best_epoch,
            "best_val_acc": round(best_val_acc, 5),
            "best_val_loss": round(best_val_loss, 5),
            "train_samples": int(len(train_dataset)),
            "val_samples": int(len(val_dataset)),
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "max_lr": cfg.max_lr,
            "seed": cfg.seed,
            "total_minutes": round(total_minutes, 2),
        },
    }

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload, checkpoint_path)

    history_payload = {
        "summary": checkpoint_payload["training_summary"],
        "normalization": checkpoint_payload["normalization"],
        "history": history,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    _save_training_plot(history, ARTIFACTS_DIR / "training_curves.png")
    print(
        f"Training finished in {total_minutes:.2f} min. Best val_acc={best_val_acc*100:.2f}% "
        f"at epoch {best_epoch}. Saved checkpoint -> {checkpoint_path}",
        flush=True,
    )
    return history_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AlphaVision CNN on EMNIST Letters.")
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument("--max-lr", type=float, default=TrainingConfig.max_lr)
    parser.add_argument("--base-channels", type=int, default=TrainingConfig.base_channels)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_lr=args.max_lr,
        base_channels=args.base_channels,
        seed=args.seed,
    )
    train_model(cfg=config, download=not args.no_download)
