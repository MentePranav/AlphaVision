"""Resumable Stage 1 / Stage 2 CPU width-bucketed trainer for AlphaVision 2.2 MultiScaleLineCRNN."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from alphavision.data.v22_dataset import (
    V22_CACHE_DIR,
    V22SampleRecord,
    V22SequenceDataset,
    V22WidthBucketBatchSampler,
    compute_v22_norm_stats,
    prepare_gnhk_v22_cache,
    prepare_iam_line_cache,
    prepare_synthetic_v22_cache,
    v22_collate_fn,
)
from alphavision.evaluation.sequence_metrics import compute_sequence_metrics
from alphavision.inference.v22_predictor import decode_v22_ctc_greedy, indices_to_v22_text
from alphavision.models.crnn_v22 import (
    MultiScaleLineCRNN,
    count_v22_parameters,
    initialize_ctc_blank_bias,
)
from alphavision.v22_config import (
    CRNNV22TrainingConfig,
    DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    DEFAULT_CRNN_V22_CURVES_PATH,
    DEFAULT_CRNN_V22_HISTORY_PATH,
    DEFAULT_CRNN_V22_STAGE1_CHECKPOINT_PATH,
    DEFAULT_SEED,
    V22_BLANK_INDEX,
    V22_CHARS,
    V22_MAX_WIDTH,
    V22_NUM_CLASSES,
    ensure_v22_dirs,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _set_reproducible_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


def _evaluate_validation_loader(
    model: MultiScaleLineCRNN,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.CTCLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    predictions: list[str] = []
    references: list[str] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            vw = batch["valid_widths"].to(device)
            targets = batch["targets"].to(device)
            t_lens = batch["target_lengths"].to(device)
            logits_tbc = model(images, valid_widths=vw)
            log_probs = F.log_softmax(logits_tbc, dim=-1)
            in_lens = torch.clamp(model.output_lengths(vw), min=1, max=logits_tbc.shape[0])
            loss = criterion(log_probs, targets, in_lens, t_lens)
            if torch.isfinite(loss):
                total_loss += float(loss.item())
                total_batches += 1

            lp_np = log_probs.cpu().numpy()
            in_lens_np = in_lens.cpu().tolist()
            for bi, ref_text in enumerate(batch["texts"]):
                t_valid = int(in_lens_np[bi])
                pred_idx, _ = decode_v22_ctc_greedy(lp_np[:t_valid, bi, :])
                predictions.append(indices_to_v22_text(pred_idx))
                references.append(ref_text)

    metrics = compute_sequence_metrics(predictions, references)
    total_ref_words = 0
    total_word_edits = 0
    for pred, ref in zip(predictions, references):
        pw = pred.split()
        rw = ref.split()
        total_ref_words += len(rw)
        total_word_edits += _word_edit_distance(pw, rw)

    return {
        "loss": total_loss / float(max(total_batches, 1)),
        "cer": float(metrics["cer"]),
        "wer": float(total_word_edits) / float(max(total_ref_words, 1)),
        "exact_accuracy": float(metrics["seq_accuracy"]),
        "num_samples": float(len(references)),
    }


def _word_edit_distance(pred_words: Sequence[str], ref_words: Sequence[str]) -> int:
    n, m = len(pred_words), len(ref_words)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i, pw in enumerate(pred_words, start=1):
        cur = [i]
        for j, rw in enumerate(ref_words, start=1):
            cost = 0 if pw == rw else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def build_v22_training_corpora(
    cfg: CRNNV22TrainingConfig,
    *,
    cache_root: Path = V22_CACHE_DIR,
    max_iam_train: int | None = None,
    max_iam_val: int | None = None,
    max_gnhk_train_pages: int | None = None,
    max_gnhk_val_pages: int | None = None,
    num_synth_train: int = 12000,
    num_synth_val: int = 1200,
) -> dict[str, list[V22SampleRecord]]:
    """Build strictly disjoint train and val corpora honoring --permissive-only."""
    train_real: list[V22SampleRecord] = []
    val_real: list[V22SampleRecord] = []

    if cfg.include_iam:
        iam_tr = prepare_iam_line_cache("train", cache_root=cache_root, max_samples=max_iam_train)
        iam_va = prepare_iam_line_cache("val", cache_root=cache_root, max_samples=max_iam_val)
        train_real.extend(iam_tr)
        val_real.extend(iam_va)

    gnhk_tr = prepare_gnhk_v22_cache(
        "train",
        cache_root=cache_root,
        include_words=True,
        include_lines=True,
        max_pages=max_gnhk_train_pages,
    )
    gnhk_va = prepare_gnhk_v22_cache(
        "val",
        cache_root=cache_root,
        include_words=True,
        include_lines=True,
        max_pages=max_gnhk_val_pages,
    )
    train_real.extend(gnhk_tr)
    val_real.extend(gnhk_va)

    syn_tr = prepare_synthetic_v22_cache(
        "train",
        num_samples=num_synth_train,
        seed=cfg.seed + 11,
        cache_root=cache_root,
    )
    syn_va = prepare_synthetic_v22_cache(
        "val",
        num_samples=num_synth_val,
        seed=cfg.seed + 29,
        cache_root=cache_root,
    )

    return {
        "train_real": train_real,
        "train_synth": syn_tr,
        "val_real": val_real,
        "val_synth": syn_va,
    }


def _sample_records_capped(
    pool: Sequence[V22SampleRecord],
    cap: int,
    rng: np.random.Generator,
    epoch_index: int = 0,
) -> list[V22SampleRecord]:
    """Deterministically cycle across all samples cleanly across epochs without skipping tails."""
    n = len(pool)
    if cap <= 0 or n <= cap:
        return list(pool)
    # Shuffle pool with base seed, then take cyclic contiguous shard shifted by epoch_index
    perm = rng.permutation(n)
    start = (max(0, epoch_index - 1) * cap) % n
    if start + cap <= n:
        idxs = perm[start : start + cap]
    else:
        idxs = np.concatenate([perm[start:], perm[: (start + cap) - n]])
    return [pool[int(i)] for i in idxs]


def _select_stage_records(
    corpora: dict[str, list[V22SampleRecord]],
    *,
    stage: int,
    max_width_cap: int,
    epoch_budget: int,
    val_cap: int,
    rng: np.random.Generator,
    epoch_index: int = 1,
) -> tuple[list[V22SampleRecord], list[V22SampleRecord]]:
    """Combine balanced real handwriting priority mix with supplementary synthetic curriculum."""
    real_tr = [r for r in corpora["train_real"] if r.padded_width <= max_width_cap]
    syn_tr = [r for r in corpora["train_synth"] if r.padded_width <= max_width_cap]
    iam_tr = [r for r in real_tr if r.dataset == "iam_line"]
    gnhk_lines = [r for r in real_tr if r.dataset == "gnhk_line"]
    gnhk_words = [r for r in real_tr if r.dataset == "gnhk_word"]

    if len(real_tr) + len(syn_tr) <= epoch_budget:
        train_list = real_tr + syn_tr
    elif stage == 1:
        # Stage 1: balanced real IAM/GNHK lines+words (~72%) + diverse synthetic (~28%)
        syn_cap = min(len(syn_tr), int(round(epoch_budget * 0.28)))
        real_budget = epoch_budget - syn_cap
        iam_cap = min(len(iam_tr), int(round(real_budget * 0.45))) if iam_tr else 0
        rem = real_budget - iam_cap
        g_line_cap = min(len(gnhk_lines), int(round(rem * 0.48)))
        g_word_cap = min(len(gnhk_words), max(0, real_budget - iam_cap - g_line_cap))
        train_list = (
            _sample_records_capped(iam_tr, iam_cap, rng, epoch_index=epoch_index)
            + _sample_records_capped(gnhk_lines, g_line_cap, rng, epoch_index=epoch_index)
            + _sample_records_capped(gnhk_words, g_word_cap, rng, epoch_index=epoch_index)
            + _sample_records_capped(syn_tr, syn_cap, rng, epoch_index=epoch_index)
        )
    else:
        # Stage 2: emphasize multi-word lines (~60% real lines) + balanced real words (~22%) & synth (~18%)
        syn_cap = min(len(syn_tr), int(round(epoch_budget * 0.18)))
        real_budget = epoch_budget - syn_cap
        iam_cap = min(len(iam_tr), int(round(real_budget * 0.42))) if iam_tr else 0
        rem = real_budget - iam_cap
        g_line_cap = min(len(gnhk_lines), int(round(rem * 0.52)))
        g_word_cap = min(len(gnhk_words), max(0, real_budget - iam_cap - g_line_cap))
        train_list = (
            _sample_records_capped(iam_tr, iam_cap, rng, epoch_index=epoch_index)
            + _sample_records_capped(gnhk_lines, g_line_cap, rng, epoch_index=epoch_index)
            + _sample_records_capped(gnhk_words, g_word_cap, rng, epoch_index=epoch_index)
            + _sample_records_capped(syn_tr, syn_cap, rng, epoch_index=epoch_index)
        )

    # Fixed deterministic stratified validation subset per epoch for crisp speed & consistent selection
    val_rng = np.random.default_rng(22099)
    val_all = [r for r in corpora["val_real"] if r.padded_width <= max_width_cap] or list(corpora["val_real"])
    if len(val_all) <= val_cap:
        val_real = val_all
    else:
        v_iam = [r for r in val_all if r.dataset == "iam_line"]
        v_gl = [r for r in val_all if r.dataset == "gnhk_line"]
        v_gw = [r for r in val_all if r.dataset == "gnhk_word"]
        vi_cap = min(len(v_iam), val_cap // 3) if v_iam else 0
        vgl_cap = min(len(v_gl), val_cap // 3)
        vgw_cap = min(len(v_gw), max(0, val_cap - vi_cap - vgl_cap))
        val_real = (
            _sample_records_capped(v_iam, vi_cap, val_rng)
            + _sample_records_capped(v_gl, vgl_cap, val_rng)
            + _sample_records_capped(v_gw, vgw_cap, val_rng)
        )
    return train_list, val_real


def plot_v22_training_curves(
    history: Sequence[dict[str, Any]],
    output_path: Path = DEFAULT_CRNN_V22_CURVES_PATH,
) -> None:
    if not history:
        return
    epochs = list(range(1, len(history) + 1))
    train_loss = [float(h["train_loss"]) for h in history]
    val_loss = [float(h["val_real_loss"]) for h in history]
    val_cer = [float(h["val_real_cer"]) * 100.0 for h in history]
    val_exact = [float(h["val_real_exact"]) * 100.0 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, label="Train CTC Loss", marker="o", markersize=3)
    axes[0].plot(epochs, val_loss, label="Val Real CTC Loss", marker="s", markersize=3)
    axes[0].set_title("AlphaVision 2.2 CTC Loss")
    axes[0].set_xlabel("Total Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_cer, label="Val Real CER (%)", color="tab:red", marker="o", markersize=3)
    axes[1].plot(epochs, val_exact, label="Val Real Exact (%)", color="tab:green", marker="s", markersize=3)
    axes[1].set_title("AlphaVision 2.2 Validation Recognition")
    axes[1].set_xlabel("Total Epoch")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def run_v22_training_stage(
    *,
    stage: int,
    cfg: CRNNV22TrainingConfig | None = None,
    corpora: dict[str, list[V22SampleRecord]] | None = None,
    cache_root: Path = V22_CACHE_DIR,
    stage1_checkpoint_path: Path = DEFAULT_CRNN_V22_STAGE1_CHECKPOINT_PATH,
    stage2_checkpoint_path: Path = DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    history_path: Path = DEFAULT_CRNN_V22_HISTORY_PATH,
    curves_path: Path = DEFAULT_CRNN_V22_CURVES_PATH,
    resume: bool = True,
    max_epochs_override: int | None = None,
    batch_scale: float = 1.0,
    init_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Train Stage 1 (medium strips <= 640) or Stage 2 (full lines <= 1280) with resumable state."""
    if stage not in (1, 2):
        raise ValueError(f"Stage must be 1 or 2, got {stage}")

    ensure_v22_dirs()
    cfg = cfg or CRNNV22TrainingConfig()
    _set_reproducible_seed(cfg.seed)
    torch.set_num_threads(min(4, max(1, cfg.num_threads)))
    device = torch.device("cpu")

    if corpora is None:
        corpora = build_v22_training_corpora(cfg, cache_root=cache_root)

    max_w_cap = int(cfg.max_width_stage1 if stage == 1 else cfg.max_width_stage2)
    epochs = int(max_epochs_override or (cfg.stage1_epochs if stage == 1 else cfg.stage2_epochs))
    lr = float(cfg.stage1_max_lr if stage == 1 else cfg.stage2_max_lr)
    permissive_only = not cfg.include_iam

    epoch_budget = int(cfg.stage1_samples_per_epoch if stage == 1 else cfg.stage2_samples_per_epoch)
    val_cap = int(cfg.val_samples_per_split)

    rng_init = np.random.default_rng(cfg.seed + stage * 100)
    train_records, val_real_records = _select_stage_records(
        corpora,
        stage=stage,
        max_width_cap=max_w_cap,
        epoch_budget=epoch_budget,
        val_cap=val_cap,
        rng=rng_init,
    )
    if not train_records:
        raise RuntimeError(f"No training records available for v2.2 stage {stage}")
    if not val_real_records:
        raise RuntimeError(f"No validation records available for v2.2 stage {stage}")

    target_ckpt = stage1_checkpoint_path if stage == 1 else stage2_checkpoint_path
    resume_ckpt = target_ckpt.with_name(target_ckpt.stem + "_resume.pt")

    model = MultiScaleLineCRNN(
        num_classes=V22_NUM_CLASSES,
        rnn_input_dim=256,
        rnn_hidden=cfg.hidden_size,
        attn_heads=cfg.attn_heads,
        dropout=cfg.dropout,
    ).to(device)

    start_epoch = 1
    best_val_cer = float("inf")
    history: list[dict[str, Any]] = []
    if history_path.exists():
        try:
            loaded_hist = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded_hist, list):
                history = loaded_hist
        except json.JSONDecodeError:
            history = []

    if stage == 1 and not (resume and resume_ckpt.exists()):
        initialize_ctc_blank_bias(model, blank_bias=0.0)
        norm_mean, norm_std = compute_v22_norm_stats(train_records, cache_root=cache_root)
    elif stage == 2 and not (resume and resume_ckpt.exists()):
        warm_path = init_checkpoint_path or stage1_checkpoint_path
        if not warm_path.exists():
            raise FileNotFoundError(
                f"Stage 2 requires warm-start checkpoint at {warm_path}."
            )
        s1 = torch.load(warm_path, map_location=device, weights_only=False)
        model.load_state_dict(s1["model_state_dict"])
        norm_mean = float(s1["norm_mean"])
        norm_std = float(s1["norm_std"])
    else:
        norm_mean, norm_std = compute_v22_norm_stats(train_records, cache_root=cache_root)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=max(lr * 0.05, 1e-5)
    )

    if resume and resume_ckpt.exists():
        resumed = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scheduler.load_state_dict(resumed["scheduler_state_dict"])
        norm_mean = float(resumed["norm_mean"])
        norm_std = float(resumed["norm_std"])
        best_val_cer = float(resumed.get("best_val_cer", float("inf")))
        start_epoch = int(resumed.get("next_epoch", 1))
        if isinstance(resumed.get("stage_history"), list) and stage == 1:
            history = list(resumed["stage_history"])

    val_real_ds = V22SequenceDataset(
        val_real_records,
        cache_root=cache_root,
        norm_mean=norm_mean,
        norm_std=norm_std,
        augment=False,
        seed=cfg.seed,
    )
    val_syn_records_all = [r for r in corpora.get("val_synth", []) if r.padded_width <= max_w_cap]
    val_syn_records = _sample_records_capped(val_syn_records_all, min(300, val_cap), np.random.default_rng(cfg.seed + 55))
    val_syn_ds = (
        V22SequenceDataset(
            val_syn_records,
            cache_root=cache_root,
            norm_mean=norm_mean,
            norm_std=norm_std,
            augment=False,
        )
        if val_syn_records
        else None
    )

    val_real_sampler = V22WidthBucketBatchSampler(
        val_real_records, shuffle=False, seed=cfg.seed, max_width_cap=max_w_cap, batch_scale=batch_scale
    )
    val_real_loader = DataLoader(val_real_ds, batch_sampler=val_real_sampler, collate_fn=v22_collate_fn)
    val_syn_loader = (
        DataLoader(
            val_syn_ds,
            batch_sampler=V22WidthBucketBatchSampler(
                val_syn_records, shuffle=False, seed=cfg.seed, max_width_cap=max_w_cap, batch_scale=batch_scale
            ),
            collate_fn=v22_collate_fn,
        )
        if val_syn_ds is not None
        else None
    )

    criterion = nn.CTCLoss(blank=V22_BLANK_INDEX, zero_infinity=True)
    model_kwargs = {
        "num_classes": V22_NUM_CLASSES,
        "rnn_input_dim": 256,
        "rnn_hidden": cfg.hidden_size,
        "attn_heads": cfg.attn_heads,
        "dropout": cfg.dropout,
    }

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        ep_records, _ = _select_stage_records(
            corpora,
            stage=stage,
            max_width_cap=max_w_cap,
            epoch_budget=epoch_budget,
            val_cap=val_cap,
            rng=np.random.default_rng(cfg.seed + stage * 100),
            epoch_index=epoch,
        )
        ep_train_ds = V22SequenceDataset(
            ep_records,
            cache_root=cache_root,
            norm_mean=norm_mean,
            norm_std=norm_std,
            augment=True,
            seed=cfg.seed + stage * 1000 + epoch,
        )
        ep_sampler = V22WidthBucketBatchSampler(
            ep_records, shuffle=True, seed=cfg.seed + stage * 100 + epoch, max_width_cap=max_w_cap, batch_scale=batch_scale
        )
        train_loader = DataLoader(ep_train_ds, batch_sampler=ep_sampler, collate_fn=v22_collate_fn)

        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            images = batch["images"].to(device)
            vw = batch["valid_widths"].to(device)
            targets = batch["targets"].to(device)
            t_lens = batch["target_lengths"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits_tbc = model(images, valid_widths=vw)
            log_probs = F.log_softmax(logits_tbc, dim=-1)
            in_lens = torch.clamp(model.output_lengths(vw), min=1, max=logits_tbc.shape[0])
            loss = criterion(log_probs, targets, in_lens, t_lens)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.grad_clip))
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / float(max(n_batches, 1))
        val_real_stats = _evaluate_validation_loader(model, val_real_loader, criterion, device)
        val_syn_stats = (
            _evaluate_validation_loader(model, val_syn_loader, criterion, device)
            if val_syn_loader is not None
            else {"loss": 0.0, "cer": 0.0, "wer": 0.0, "exact_accuracy": 0.0}
        )
        epoch_sec = time.perf_counter() - t0

        row = {
            "stage": stage,
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_real_loss": val_real_stats["loss"],
            "val_real_cer": val_real_stats["cer"],
            "val_real_wer": val_real_stats["wer"],
            "val_real_exact": val_real_stats["exact_accuracy"],
            "val_synth_cer": val_syn_stats["cer"],
            "val_synth_exact": val_syn_stats["exact_accuracy"],
            "epoch_seconds": epoch_sec,
            "permissive_only": permissive_only,
        }
        history.append(row)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        plot_v22_training_curves(history, curves_path)
        print(
            f"[v2.2 Stage {stage} | Ep {epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_real_stats['loss']:.4f} "
            f"val_cer={val_real_stats['cer']*100:.2f}% val_wer={val_real_stats['wer']*100:.2f}% "
            f"val_exact={val_real_stats['exact_accuracy']*100:.2f}% ({epoch_sec:.1f}s)",
            flush=True,
        )

        improved = val_real_stats["cer"] < best_val_cer
        if improved:
            best_val_cer = val_real_stats["cer"]
            _atomic_torch_save(
                {
                    "architecture": "MultiScaleLineCRNN",
                    "version": "2.2",
                    "stage": stage,
                    "vocab_chars": V22_CHARS,
                    "model_kwargs": model_kwargs,
                    "model_state_dict": model.state_dict(),
                    "norm_mean": float(norm_mean),
                    "norm_std": float(norm_std),
                    "best_val_cer": float(best_val_cer),
                    "val_real_stats": val_real_stats,
                    "permissive_only": permissive_only,
                    "param_count": count_v22_parameters(model),
                    "config": asdict(cfg),
                },
                target_ckpt,
            )

        _atomic_torch_save(
            {
                "architecture": "MultiScaleLineCRNN",
                "stage": stage,
                "next_epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "norm_mean": float(norm_mean),
                "norm_std": float(norm_std),
                "best_val_cer": float(best_val_cer),
                "stage_history": history,
            },
            resume_ckpt,
        )

    return {
        "stage": stage,
        "checkpoint_path": str(target_ckpt),
        "best_val_real_cer": float(best_val_cer),
        "epochs_completed": epochs,
        "param_count": count_v22_parameters(model),
        "train_samples": len(train_records),
        "val_real_samples": len(val_real_records),
        "permissive_only": permissive_only,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train AlphaVision 2.2 MultiScaleLineCRNN (Stage 1 or Stage 2)")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    parser.add_argument("--permissive-only", action="store_true", help="Exclude IAM and train on CC-BY/NIST/Synthetic only")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override")
    parser.add_argument("--no-resume", action="store_true", help="Start stage fresh ignoring resume checkpoint")
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Optional warm-start checkpoint for Stage 2")
    args = parser.parse_args(argv)

    cfg = CRNNV22TrainingConfig(include_iam=not bool(args.permissive_only))
    summary = run_v22_training_stage(
        stage=args.stage,
        cfg=cfg,
        resume=not args.no_resume,
        max_epochs_override=args.epochs,
        init_checkpoint_path=args.init_checkpoint,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
