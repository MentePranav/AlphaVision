"""CRNN (CNN + BiLSTM + CTC) training pipeline for AlphaVision 2.0.

Supports full IAM + GNHK + EMNIST + Synthetic training as well as a strictly
permissive-only mode (--permissive-only) that excludes non-commercial IAM data.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from alphavision.config import ARTIFACTS_DIR, DATA_DIR
from alphavision.data.sequence_dataset import (
    FixedSequenceDataset,
    HybridSequenceDataset,
    SequenceSampleRecord,
    prepare_gnhk_crops,
    prepare_iam_word_crops,
    sequence_collate_fn,
)
from alphavision.data.synthetic_sequences import (
    CursiveFontSequenceRenderer,
    EMNISTByClassSequenceComposer,
    sample_unbiased_text,
)
from alphavision.evaluation.sequence_metrics import compute_sequence_metrics
from alphavision.inference.sequence_predictor import decode_ctc_greedy_with_spans
from alphavision.models.crnn import AlphaVisionCRNN
from alphavision.sequence_config import (
    CTC_BLANK_INDEX,
    CTC_INDEX_TO_CHAR,
    CTC_VOCAB,
    CRNNTrainingConfig,
    DEFAULT_CRNN_CHECKPOINT_PATH,
    DEFAULT_CRNN_HISTORY_PATH,
    DEFAULT_CRNN_V21_CHECKPOINT_PATH,
    DEFAULT_CRNN_V21_HISTORY_PATH,
    SEQ_CNN_STRIDE,
    SEQ_DATA_DIR,
    SEQ_IMAGE_HEIGHT,
    SEQ_NUM_CLASSES,
    SEQ_V21_DATA_DIR,
    SequencePreprocessProfile,
    V20_PREPROCESS_PROFILE,
    ensure_sequence_dirs,
    get_preprocess_profile,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_CRNN_CURVES_PATH: Path = ARTIFACTS_DIR / "crnn_training_curves.png"
DEFAULT_CRNN_V21_CURVES_PATH: Path = ARTIFACTS_DIR / "crnn_training_curves_v21.png"


def set_crnn_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_train_sequence_norm_stats(
    train_dataset: HybridSequenceDataset,
    sample_count: int = 1200,
) -> tuple[float, float]:
    """Estimate channel normalization (mean, std) strictly on training-split strips in [0, 1]."""
    orig_mean = train_dataset.norm_mean
    orig_std = train_dataset.norm_std
    train_dataset.norm_mean = 0.0
    train_dataset.norm_std = 1.0

    n = min(sample_count, len(train_dataset))
    sum_val = 0.0
    sum_sq = 0.0
    total_px = 0
    try:
        for i in range(n):
            tensor, _, _ = train_dataset[i]
            arr = tensor.numpy().astype(np.float64)
            sum_val += float(arr.sum())
            sum_sq += float(np.square(arr).sum())
            total_px += int(arr.size)
    finally:
        train_dataset.norm_mean = orig_mean
        train_dataset.norm_std = orig_std

    if total_px == 0:
        return 0.5, 0.5
    mean = sum_val / float(total_px)
    var = max(1e-6, (sum_sq / float(total_px)) - (mean * mean))
    std = max(1e-3, float(np.sqrt(var)))
    return float(mean), float(std)


def iter_bucketed_sequence_batches(
    dataset: Dataset,
    batch_size: int,
    rng: np.random.Generator | None = None,
    shuffle: bool = True,
    bucket_multiplier: int = 12,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]]:
    """Yield width-grouped batches via sequence_collate_fn to cut CTC padding overhead."""
    n = len(dataset)
    if n == 0:
        return

    indices = np.arange(n)
    if shuffle:
        if rng is None:
            rng = np.random.default_rng(42)
        rng.shuffle(indices)

    chunk_size = max(batch_size, batch_size * max(1, bucket_multiplier))
    for start in range(0, n, chunk_size):
        chunk_idx = indices[start : start + chunk_size]
        items = [dataset[int(idx)] for idx in chunk_idx]
        # Grouping similar widths reduces redundant LSTM steps per batch
        items.sort(key=lambda item: int(item[0].shape[-1]))
        batches = [
            items[b_start : b_start + batch_size]
            for b_start in range(0, len(items), batch_size)
        ]
        if shuffle and len(batches) > 1:
            assert rng is not None
            order = rng.permutation(len(batches))
            batches = [batches[int(i)] for i in order]

        for batch_items in batches:
            yield sequence_collate_fn(batch_items)


def build_arbitrary_validation_items(
    emnist_val: EMNISTByClassSequenceComposer,
    font_train: CursiveFontSequenceRenderer | None,
    count: int = 1200,
    seed: int = 42,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> list[tuple[np.ndarray, str]]:
    """Build deterministic unseen validation sequences (75% arbitrary random, 25% words/phrases)."""
    active_profile = (
        get_preprocess_profile(profile) if isinstance(profile, str) else profile
    )
    rng = np.random.default_rng(seed)
    items: list[tuple[np.ndarray, str]] = []
    for _ in range(count):
        mode = "random" if rng.random() < 0.75 else "words"
        text = sample_unbiased_text(rng, mode=mode, profile=active_profile)
        if font_train is not None and font_train.fonts and rng.random() < 0.35:
            strip_u8, _ = font_train.render_sequence(text, rng)
        else:
            strip_u8, _ = emnist_val.render_sequence(text, rng)
        items.append((strip_u8, text))
    return items


def build_crnn_validation_datasets(
    norm_mean: float,
    norm_std: float,
    include_iam: bool = True,
    val_samples_per_split: int = 1500,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
    seq_dir: Path = SEQ_DATA_DIR,
    download: bool = False,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> dict[str, FixedSequenceDataset]:
    """Load strictly train/test-disjoint validation datasets for CER/SER and calibration."""
    active_profile = (
        get_preprocess_profile(profile) if isinstance(profile, str) else profile
    )
    eff_seq_dir = (
        SEQ_V21_DATA_DIR
        if (seq_dir == SEQ_DATA_DIR and active_profile.name == "v21")
        else seq_dir
    )
    val_sets: dict[str, FixedSequenceDataset] = {}
    gnhk = prepare_gnhk_crops(
        seq_dir=eff_seq_dir, seed=seed, download=download, profile=active_profile
    )
    val_sets["gnhk_val"] = FixedSequenceDataset.from_records(
        gnhk["val"],
        limit=val_samples_per_split,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    if include_iam:
        iam = prepare_iam_word_crops(
            seq_dir=eff_seq_dir, seed=seed, download=download, profile=active_profile
        )
        val_sets["iam_val"] = FixedSequenceDataset.from_records(
            iam["val"],
            limit=val_samples_per_split,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )

    emnist_val = EMNISTByClassSequenceComposer(
        data_dir=data_dir, split="val", download=False, profile=active_profile
    )
    font_train = CursiveFontSequenceRenderer(split="train", profile=active_profile)
    arb_items = build_arbitrary_validation_items(
        emnist_val=emnist_val,
        font_train=font_train,
        count=min(1200, val_samples_per_split),
        seed=seed + 77,
        profile=active_profile,
    )
    val_sets["arbitrary_val"] = FixedSequenceDataset(
        arb_items,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    return val_sets


@torch.no_grad()
def evaluate_crnn_split_greedy(
    model: AlphaVisionCRNN,
    dataset: FixedSequenceDataset,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate CTC loss and lexicon-free greedy CER/SER over a FixedSequenceDataset."""
    dev = device or torch.device("cpu")
    model.eval()
    criterion = nn.CTCLoss(blank=CTC_BLANK_INDEX, reduction="mean", zero_infinity=True)

    total_loss = 0.0
    total_items = 0
    predictions: list[str] = []
    targets: list[str] = []

    for imgs, concat_tgts, in_lens, tgt_lens, batch_texts in iter_bucketed_sequence_batches(
        dataset, batch_size=batch_size, shuffle=False, bucket_multiplier=16
    ):
        imgs = imgs.to(dev)
        concat_tgts = concat_tgts.to(dev)
        logits, _ = model.forward_with_features(imgs, valid_steps=in_lens)
        max_steps = int(logits.size(0))
        eff_in_lens = in_lens.clamp(min=1, max=max_steps)

        log_probs = F.log_softmax(logits, dim=2)
        loss = criterion(log_probs, concat_tgts, eff_in_lens, tgt_lens)
        probs_np = torch.softmax(logits, dim=2).detach().cpu().numpy()

        bsz = len(batch_texts)
        if torch.isfinite(loss):
            total_loss += float(loss.item()) * bsz
            total_items += bsz

        for i in range(bsz):
            v_steps = int(eff_in_lens[i].item())
            tok_ids, _ = decode_ctc_greedy_with_spans(probs_np[:v_steps, i, :])
            predictions.append("".join(CTC_INDEX_TO_CHAR[t] for t in tok_ids))
            targets.append(batch_texts[i])

    metrics = compute_sequence_metrics(predictions, targets)
    metrics["loss"] = total_loss / float(max(1, total_items))
    return metrics


def _plot_crnn_training_curves(
    history: list[dict[str, Any]],
    output_path: Path,
) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_mean_loss"] for row in history]

    fig, (ax_loss, ax_cer) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_loss.plot(epochs, train_loss, label="Train CTC Loss", marker="o", linewidth=1.8)
    ax_loss.plot(epochs, val_loss, label="Mean Val CTC Loss", marker="s", linewidth=1.8)
    ax_loss.set_title("AlphaVision 2.0 CRNN CTC Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("CTC Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    gnhk_cer = [100.0 * row["val"]["gnhk_val"]["cer"] for row in history]
    arb_cer = [100.0 * row["val"]["arbitrary_val"]["cer"] for row in history]
    sel_cer = [100.0 * row["selection_cer"] for row in history]

    ax_cer.plot(epochs, gnhk_cer, label="GNHK Val CER (%)", marker="o", linewidth=1.8)
    if "iam_val" in history[0]["val"]:
        iam_cer = [100.0 * row["val"]["iam_val"]["cer"] for row in history]
        ax_cer.plot(epochs, iam_cer, label="IAM Val CER (%)", marker="^", linewidth=1.8)
    ax_cer.plot(epochs, arb_cer, label="Arbitrary Seq Val CER (%)", marker="d", linewidth=1.8)
    ax_cer.plot(
        epochs,
        sel_cer,
        label="Combined Selection CER (%)",
        linestyle="--",
        color="#222222",
        linewidth=1.5,
    )
    ax_cer.set_title("Validation Character Error Rate (Lower = Better)")
    ax_cer.set_xlabel("Epoch")
    ax_cer.set_ylabel("CER (%)")
    ax_cer.grid(alpha=0.3)
    ax_cer.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_crnn_training(
    config: CRNNTrainingConfig,
    train_dataset: Dataset | None = None,
    val_datasets: dict[str, FixedSequenceDataset] | None = None,
    checkpoint_path: Path = DEFAULT_CRNN_CHECKPOINT_PATH,
    history_path: Path = DEFAULT_CRNN_HISTORY_PATH,
    curves_path: Path = DEFAULT_CRNN_CURVES_PATH,
    data_dir: Path = DATA_DIR,
    seq_dir: Path = SEQ_DATA_DIR,
    download_datasets: bool = False,
) -> dict[str, Any]:
    """Train AlphaVisionCRNN with OneCycleLR + CTCLoss and checkpoint on balanced val CER."""
    ensure_sequence_dirs()
    set_crnn_seed(config.seed)
    torch.set_num_threads(max(1, int(config.num_threads)))
    device = torch.device("cpu")
    active_profile = get_preprocess_profile(config.profile)
    eff_seq_dir = (
        SEQ_V21_DATA_DIR
        if (seq_dir == SEQ_DATA_DIR and active_profile.name == "v21")
        else seq_dir
    )

    if train_dataset is None:
        gnhk = prepare_gnhk_crops(
            seq_dir=eff_seq_dir,
            seed=config.seed,
            download=download_datasets,
            profile=active_profile,
        )
        real_train: list[SequenceSampleRecord] = list(gnhk["train"])
        if config.include_iam:
            iam = prepare_iam_word_crops(
                seq_dir=eff_seq_dir,
                seed=config.seed,
                download=download_datasets,
                profile=active_profile,
            )
            real_train.extend(iam["train"])

        emnist_train = EMNISTByClassSequenceComposer(
            data_dir=data_dir,
            split="train",
            download=False,
            profile=active_profile,
        )
        font_train = CursiveFontSequenceRenderer(split="train", profile=active_profile)
        train_dataset = HybridSequenceDataset(
            real_records=real_train,
            emnist_composer=emnist_train,
            font_renderer=font_train,
            epoch_size=config.train_samples_per_epoch,
            is_train=True,
            norm_mean=0.5,
            norm_std=0.5,
            real_fraction=0.45 if real_train else 0.0,
            font_fraction=0.30,
            seed=config.seed,
            profile=active_profile,
        )
        norm_mean, norm_std = compute_train_sequence_norm_stats(train_dataset)
        train_dataset.norm_mean = norm_mean
        train_dataset.norm_std = norm_std
    else:
        norm_mean = float(getattr(train_dataset, "norm_mean", 0.5))
        norm_std = float(getattr(train_dataset, "norm_std", 0.5))

    if val_datasets is None:
        val_datasets = build_crnn_validation_datasets(
            norm_mean=norm_mean,
            norm_std=norm_std,
            include_iam=config.include_iam,
            val_samples_per_split=config.val_samples_per_split,
            seed=config.seed,
            data_dir=data_dir,
            seq_dir=eff_seq_dir,
            download=download_datasets,
            profile=active_profile,
        )

    model = AlphaVisionCRNN(
        num_classes=SEQ_NUM_CLASSES,
        hidden_size=config.hidden_size,
        num_lstm_layers=config.num_lstm_layers,
        dropout=config.dropout,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mode_label = "IAM + Permissive (Non-Commercial Research)" if config.include_iam else "Permissive-Only (GNHK + EMNIST + Synthetic)"
    print(
        f"Starting AlphaVision CRNN ({active_profile.name}) training [{mode_label}] | "
        f"params={param_count:,} | epochs={config.epochs} | samples/epoch={len(train_dataset)} | "
        f"norm=({norm_mean:.4f}, {norm_std:.4f})",
        flush=True,
    )

    criterion = nn.CTCLoss(blank=CTC_BLANK_INDEX, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.max_lr,
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = max(1, (len(train_dataset) + config.batch_size - 1) // config.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.max_lr,
        epochs=max(1, config.epochs),
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
        anneal_strategy="cos",
    )

    best_score = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    train_start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen_samples = 0
        epoch_rng = np.random.default_rng(config.seed + epoch * 1009)

        for batch_idx, (imgs, concat_tgts, in_lens, tgt_lens, _) in enumerate(
            iter_bucketed_sequence_batches(
                train_dataset,
                batch_size=config.batch_size,
                rng=epoch_rng,
                shuffle=True,
                bucket_multiplier=12,
            ),
            start=1,
        ):
            imgs = imgs.to(device)
            concat_tgts = concat_tgts.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model.forward_with_features(imgs, valid_steps=in_lens)
            eff_in_lens = in_lens.clamp(min=1, max=int(logits.size(0)))
            log_probs = F.log_softmax(logits, dim=2)
            loss = criterion(log_probs, concat_tgts, eff_in_lens, tgt_lens)

            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
            optimizer.step()
            scheduler.step()

            bsz = int(imgs.size(0))
            running_loss += float(loss.item()) * bsz
            seen_samples += bsz

            if batch_idx % 150 == 0 or batch_idx == steps_per_epoch:
                print(
                    f"  Epoch {epoch}/{config.epochs} | step {batch_idx}/{steps_per_epoch} | "
                    f"loss={running_loss / max(1, seen_samples):.4f} | "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )

        train_loss = running_loss / float(max(1, seen_samples))

        val_results: dict[str, Any] = {}
        for split_name, val_ds in val_datasets.items():
            val_results[split_name] = evaluate_crnn_split_greedy(
                model, val_ds, batch_size=config.batch_size, device=device
            )

        real_cers = [
            float(val_results[k]["cer"])
            for k in ("gnhk_val", "iam_val")
            if k in val_results
        ]
        real_cer = float(np.mean(real_cers)) if real_cers else float(
            next(iter(val_results.values()))["cer"]
        )
        arb_cer = float(
            val_results.get("arbitrary_val", next(iter(val_results.values())))["cer"]
        )
        # Balance real natural handwriting with unbiased arbitrary string generalization
        selection_cer = 0.50 * real_cer + 0.50 * arb_cer
        val_mean_loss = float(
            np.mean([float(m["loss"]) for m in val_results.values()])
        )
        elapsed_ep = time.perf_counter() - ep_start

        if selection_cer < best_score:
            best_score = selection_cer
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            best_val_metrics = copy.deepcopy(val_results)

        ep_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mean_loss": val_mean_loss,
            "selection_cer": selection_cer,
            "val": val_results,
            "elapsed_seconds": round(elapsed_ep, 2),
        }
        history.append(ep_summary)

        val_summary_str = " | ".join(
            f"{name}: CER={100.0 * m['cer']:.2f}% SER={100.0 * m['ser']:.2f}%"
            for name, m in val_results.items()
        )
        print(
            f"Epoch {epoch}/{config.epochs} ({elapsed_ep:.1f}s) | train_loss={train_loss:.4f} | "
            f"{val_summary_str} | sel_CER={100.0 * selection_cer:.2f}% "
            f"[best={100.0 * best_score:.2f}% @ep{best_epoch}]",
            flush=True,
        )

    if best_state_dict is None:
        best_state_dict = copy.deepcopy(model.state_dict())

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "model_state_dict": best_state_dict,
        "model_config": {
            "num_classes": SEQ_NUM_CLASSES,
            "hidden_size": config.hidden_size,
            "num_lstm_layers": config.num_lstm_layers,
            "dropout": config.dropout,
        },
        "vocab": CTC_VOCAB,
        "norm_mean": float(norm_mean),
        "norm_std": float(norm_std),
        "image_height": SEQ_IMAGE_HEIGHT,
        "cnn_stride": SEQ_CNN_STRIDE,
        "train_mode": "iam_plus_permissive" if config.include_iam else "permissive_only",
        "include_iam": bool(config.include_iam),
        "preprocess_profile": active_profile.to_dict(),
        "best_epoch": int(best_epoch),
        "best_selection_cer": float(best_score),
        "best_val_metrics": best_val_metrics,
        "config": asdict(config),
    }
    torch.save(checkpoint_payload, checkpoint_path)

    total_time = time.perf_counter() - train_start
    history_payload = {
        "config": asdict(config),
        "train_mode": checkpoint_payload["train_mode"],
        "preprocess_profile": active_profile.to_dict(),
        "norm_mean": float(norm_mean),
        "norm_std": float(norm_std),
        "best_epoch": int(best_epoch),
        "best_selection_cer": float(best_score),
        "best_val_metrics": best_val_metrics,
        "total_training_seconds": round(total_time, 2),
        "epochs": history,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    _plot_crnn_training_curves(history, curves_path)

    print(
        f"Saved CRNN checkpoint to {checkpoint_path} (best epoch {best_epoch}, "
        f"selection CER {100.0 * best_score:.2f}%) in {total_time / 60.0:.1f} min.",
        flush=True,
    )
    return history_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AlphaVision 2.0 CRNN sequence model.")
    defaults = CRNNTrainingConfig()
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--samples-per-epoch", type=int, default=defaults.train_samples_per_epoch)
    parser.add_argument("--val-samples", type=int, default=defaults.val_samples_per_split)
    parser.add_argument("--max-lr", type=float, default=defaults.max_lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--num-threads", type=int, default=defaults.num_threads)
    parser.add_argument(
        "--permissive-only",
        action="store_true",
        help="Exclude non-commercial IAM data; train strictly on GNHK (CC BY 4.0) + EMNIST + synthetic fonts.",
    )
    parser.add_argument(
        "--profile",
        choices=("v20", "v21"),
        default="v20",
        help="Preprocessing/augmentation profile ('v20' baseline vs 'v21' candidate).",
    )
    parser.add_argument("--download-datasets", action="store_true")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--history-path", type=Path, default=None)
    parser.add_argument("--curves-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    is_v21 = args.profile == "v21"
    checkpoint_path = args.checkpoint_path or (
        DEFAULT_CRNN_V21_CHECKPOINT_PATH if is_v21 else DEFAULT_CRNN_CHECKPOINT_PATH
    )
    history_path = args.history_path or (
        DEFAULT_CRNN_V21_HISTORY_PATH if is_v21 else DEFAULT_CRNN_HISTORY_PATH
    )
    curves_path = args.curves_path or (
        DEFAULT_CRNN_V21_CURVES_PATH if is_v21 else DEFAULT_CRNN_CURVES_PATH
    )
    cfg = CRNNTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_lr=args.max_lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        num_threads=args.num_threads,
        include_iam=not bool(args.permissive_only),
        train_samples_per_epoch=args.samples_per_epoch,
        val_samples_per_split=args.val_samples,
        profile=args.profile,
    )
    run_crnn_training(
        config=cfg,
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        curves_path=curves_path,
        seq_dir=SEQ_V21_DATA_DIR if is_v21 else SEQ_DATA_DIR,
        download_datasets=bool(args.download_datasets),
    )


if __name__ == "__main__":
    main()
