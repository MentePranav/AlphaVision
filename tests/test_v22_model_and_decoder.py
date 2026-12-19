"""Tests for AlphaVision 2.2 MultiScaleLineCRNN, lexicon-free CTC decoder, and predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

from alphavision.inference.v22_predictor import (
    AlphaVisionV22Predictor,
    V22CalibrationThresholds,
    decode_v22_ctc_greedy,
    decode_v22_ctc_prefix_beam_search,
    forced_align_v22_ctc_spans,
    indices_to_v22_text,
)
from alphavision.models.crnn_v22 import MultiScaleLineCRNN, count_v22_parameters
from alphavision.v22_config import (
    V22_BLANK_INDEX,
    V22_CHAR_TO_INDEX,
    V22_CHARS,
    V22_NUM_CLASSES,
    encode_v22_text,
)

REQUIRED_TEST_STRINGS = [
    "QXMPZ",
    "aBcDe",
    "lloo rnvv",
    "xQzPm",
    "Hello, World!",
    "Alpha Vision 2.2",
    "Room 101",
    "don't stop",
    "A-B-C",
]


def test_multiscale_line_crnn_variable_width_and_ctc_grad() -> None:
    model = MultiScaleLineCRNN()
    model.eval()
    n_params = count_v22_parameters(model)
    assert 2_000_000 <= n_params <= 3_500_000

    for w in (64, 320, 640, 1280):
        x = torch.randn(1, 1, 64, w)
        logits = model(x)
        assert logits.shape == (w // 4, 1, V22_NUM_CLASSES)

    # Test valid_widths masking prevents right-padding leakage into BiLSTM/Attention
    x_short = torch.randn(1, 1, 64, 160)
    x_padded = torch.zeros(1, 1, 64, 512)
    x_padded[:, :, :, :160] = x_short
    with torch.no_grad():
        logits_short = model(x_short, valid_widths=torch.tensor([160]))
        logits_padded = model(x_padded, valid_widths=torch.tensor([160]))
    assert torch.allclose(logits_short[:30], logits_padded[:30], atol=5e-4)
    assert torch.allclose(logits_short, logits_padded[:40], atol=5e-3)

    # Verify CTCLoss gradient flow
    model.train()
    xb = torch.randn(2, 1, 64, 256)
    vw = torch.tensor([240, 192], dtype=torch.long)
    logits_tbc = model(xb, valid_widths=vw)
    log_probs = torch.log_softmax(logits_tbc, dim=-1)
    t1 = encode_v22_text("Room 101")
    t2 = encode_v22_text("don't")
    targets = torch.tensor(t1 + t2, dtype=torch.long)
    target_lens = torch.tensor([len(t1), len(t2)], dtype=torch.long)
    in_lens = model.output_lengths(vw)
    loss = nn.CTCLoss(blank=V22_BLANK_INDEX, zero_infinity=True)(log_probs, targets, in_lens, target_lens)
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("target_text", REQUIRED_TEST_STRINGS)
def test_lexicon_free_ctc_decoding_and_forced_alignment(target_text: str) -> None:
    encoded = encode_v22_text(target_text)
    # Build synthetic CTC logits with blank separation for repeated letters and trailing blanks
    frames: list[int] = [V22_BLANK_INDEX, V22_BLANK_INDEX]
    for idx in encoded:
        frames.append(idx)
        frames.append(idx)
        frames.append(V22_BLANK_INDEX)
    frames.extend([V22_BLANK_INDEX] * 12)

    t_steps = len(frames)
    logits = np.full((t_steps, V22_NUM_CLASSES), -9.0, dtype=np.float32)
    for t, cls_idx in enumerate(frames):
        logits[t, cls_idx] = 6.0
    log_probs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))

    greedy_idx, greedy_spans = decode_v22_ctc_greedy(log_probs)
    beam_idx = decode_v22_ctc_prefix_beam_search(log_probs, beam_width=6, blank_prune_threshold=0.992)
    assert indices_to_v22_text(greedy_idx) == target_text
    assert indices_to_v22_text(beam_idx) == target_text
    assert len(greedy_spans) == len(target_text)

    aligned = forced_align_v22_ctc_spans(log_probs, beam_idx)
    assert len(aligned) == len(target_text)
    for pos, (cls_idx, sf, ef, peak_p) in enumerate(aligned):
        assert cls_idx == V22_CHAR_TO_INDEX[target_text[pos]]
        assert 0 <= sf <= ef < t_steps
        assert peak_p > 0.9


def test_predictor_checkpoint_save_load_validation_and_page_inference(tmp_path: Path) -> None:
    model = MultiScaleLineCRNN()
    ckpt_path = tmp_path / "v22_test.pt"
    cal_path = tmp_path / "v22_cal.json"

    torch.save(
        {
            "architecture": "MultiScaleLineCRNN",
            "vocab_chars": V22_CHARS,
            "model_kwargs": {"num_classes": V22_NUM_CLASSES, "rnn_input_dim": 256, "rnn_hidden": 192, "attn_heads": 6, "dropout": 0.15},
            "model_state_dict": model.state_dict(),
            "norm_mean": 0.12,
            "norm_std": 0.25,
        },
        ckpt_path,
    )
    cal = V22CalibrationThresholds(calibrated=False, calibration_source="unit_test")
    cal_path.write_text(__import__("json").dumps(cal.to_dict()), encoding="utf-8")

    predictor = AlphaVisionV22Predictor.from_artifacts(ckpt_path, cal_path)
    blank = np.full((80, 220), 255, dtype=np.uint8)
    blank_res = predictor.predict_page_image(blank)
    assert blank_res.is_blank is True
    assert blank_res.is_uncertain is True

    # Two-line synthetic page runs cleanly through full hierarchical predictor
    img = Image.new("L", (460, 210), color=248)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((25, 30), "Hello, World!", fill=20, font=font)
    draw.text((25, 120), "Room 101", fill=20, font=font)
    page_res = predictor.predict_page_image(np.asarray(img, dtype=np.uint8))
    assert page_res.is_blank is False
    assert page_res.num_lines >= 1
    assert page_res.decode_mode == "lexicon_free_hierarchical_ctc"

    # Reject wrong architecture checkpoint safely
    bad_ckpt = tmp_path / "wrong_arch.pt"
    torch.save({"architecture": "AlphaVisionCRNN", "model_state_dict": {}}, bad_ckpt)
    with pytest.raises(ValueError, match="Incompatible v2.2 checkpoint"):
        AlphaVisionV22Predictor.from_artifacts(bad_ckpt, cal_path)
