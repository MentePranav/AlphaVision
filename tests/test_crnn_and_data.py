"""Tests for AlphaVisionCRNN architecture, synthetic composers, and sequence collation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from alphavision.config import DATA_DIR
from alphavision.data.sequence_dataset import (
    FixedSequenceDataset,
    HybridSequenceDataset,
    sequence_collate_fn,
)
from alphavision.data.synthetic_sequences import (
    CursiveFontSequenceRenderer,
    EMNISTByClassSequenceComposer,
    sample_unbiased_text,
)
from alphavision.models.crnn import AlphaVisionCRNN
from alphavision.sequence_config import (
    CTC_BLANK_INDEX,
    SEQ_CNN_STRIDE,
    SEQ_IMAGE_HEIGHT,
    SEQ_NUM_CLASSES,
    decode_ctc_indices,
)


def test_crnn_variable_width_and_ctc_loss_backward() -> None:
    model = AlphaVisionCRNN(num_classes=SEQ_NUM_CLASSES, hidden_size=64, num_lstm_layers=2)
    for width in (64, 160, 320):
        x = torch.randn(3, 1, SEQ_IMAGE_HEIGHT, width)
        valid_steps = torch.tensor(
            [width // SEQ_CNN_STRIDE, max(4, (width // SEQ_CNN_STRIDE) - 5), width // SEQ_CNN_STRIDE],
            dtype=torch.long,
        )
        logits, feats = model.forward_with_features(x, valid_steps=valid_steps)
        expected_t = width // SEQ_CNN_STRIDE
        assert tuple(logits.shape) == (expected_t, 3, SEQ_NUM_CLASSES)
        assert tuple(feats.shape) == (expected_t, 3, 128)

    # Verify CTCLoss computes finite loss and gradients
    ctc = nn.CTCLoss(blank=CTC_BLANK_INDEX, zero_infinity=True)
    x = torch.randn(2, 1, SEQ_IMAGE_HEIGHT, 128)
    in_lens = torch.tensor([32, 24], dtype=torch.long)
    logits = model(x, valid_steps=in_lens)
    targets = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    tgt_lens = torch.tensor([3, 3], dtype=torch.long)
    loss = ctc(logits.log_softmax(dim=2), targets, in_lens, tgt_lens)
    assert torch.isfinite(loss)
    loss.backward()


def test_synthetic_generators_and_collate_fn() -> None:
    rng = np.random.default_rng(77)
    samples = [sample_unbiased_text(rng, mode="random") for _ in range(30)]
    assert any(" " in s for s in samples)
    assert all(len(s.strip()) > 0 for s in samples)

    font_renderer = CursiveFontSequenceRenderer(split="train")
    items = []
    for text in ("QXMPZ", "aBcDe", "lloo", "rnvv", "xQzPm", "Hi World"):
        strip, valid_w = font_renderer.render_sequence(text, rng)
        assert strip.shape[0] == SEQ_IMAGE_HEIGHT
        assert strip.shape[1] >= valid_w
        assert float(strip.max()) > 180.0
        items.append((strip, text))

    ds = FixedSequenceDataset(items, norm_mean=0.5, norm_std=0.5)
    batch = [ds[i] for i in range(len(ds))]
    imgs, concat_targets, in_lens, tgt_lens, texts = sequence_collate_fn(batch)
    assert imgs.ndim == 4 and imgs.shape[0] == len(items) and imgs.shape[2] == SEQ_IMAGE_HEIGHT
    assert int(imgs.shape[3]) % SEQ_CNN_STRIDE == 0
    assert int(tgt_lens.sum().item()) == int(concat_targets.numel())
    assert texts == ["QXMPZ", "aBcDe", "lloo", "rnvv", "xQzPm", "Hi World"]


def test_emnist_byclass_composer_and_hybrid_dataset() -> None:
    byclass_file = DATA_DIR / "EMNIST" / "raw" / "emnist-byclass-train-images-idx3-ubyte"
    if not byclass_file.exists():
        return

    composer = EMNISTByClassSequenceComposer(data_dir=DATA_DIR, split="train", download=False)
    rng = np.random.default_rng(99)
    strip, _ = composer.render_sequence("aBcDe xQzPm", rng)
    assert strip.shape[0] == SEQ_IMAGE_HEIGHT
    assert strip.shape[1] % SEQ_CNN_STRIDE == 0
    assert float(strip.max()) > 180.0

    font_renderer = CursiveFontSequenceRenderer(split="train")
    hybrid = HybridSequenceDataset(
        real_records=[],
        emnist_composer=composer,
        font_renderer=font_renderer,
        epoch_size=8,
        is_train=True,
        seed=42,
    )
    assert len(hybrid) == 8
    t_img, t_tgt, txt = hybrid[0]
    assert t_img.shape[0] == 1 and t_img.shape[1] == SEQ_IMAGE_HEIGHT
    assert len(decode_ctc_indices(t_tgt.tolist())) >= 1 or len(txt) >= 1
