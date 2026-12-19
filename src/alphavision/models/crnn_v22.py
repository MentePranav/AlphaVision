"""Multi-scale H=64 CNN + 2-layer BiLSTM + Depthwise CPE + Self-Attention CTC architecture (v2.2)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from alphavision.v22_config import V22_CNN_STRIDE, V22_NUM_CLASSES


class MultiScaleDilatedBlock(nn.Module):
    """Residual CNN block fusing standard 3x3 and horizontally dilated 3x3 branches."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.05) -> None:
        super().__init__()
        half_ch = max(8, out_ch // 2)
        rem_ch = out_ch - half_ch

        self.proj_in = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity(),
            nn.BatchNorm2d(out_ch) if in_ch != out_ch else nn.Identity(),
        )

        # Standard local 3x3 branch + horizontal dilated 3x3 (dilation=1x2) branch
        self.branch_local = nn.Conv2d(in_ch, half_ch, kernel_size=3, padding=1, bias=False)
        self.branch_wide = nn.Conv2d(in_ch, rem_ch, kernel_size=3, padding=(1, 2), dilation=(1, 2), bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.proj_in(x)
        merged = torch.cat([self.branch_local(x), self.branch_wide(x)], dim=1)
        out = self.act(self.bn1(merged))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ConditionalPositionalEncoding1D(nn.Module):
    """Translation-equivariant depthwise 1D convolution positional encoding."""

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=True,
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x_btc: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Zero padded positions before depthwise conv so padding never leaks inward
        if valid_mask is not None:
            x_clean = x_btc * valid_mask.unsqueeze(-1).to(x_btc.dtype)
        else:
            x_clean = x_btc
        cpe = self.dw_conv(x_clean.transpose(1, 2)).transpose(1, 2)
        return self.norm(x_btc + cpe)


class MultiScaleLineCRNN(nn.Module):
    """AlphaVision 2.2 lexicon-free H=64 multi-scale line CRNN with CTC output."""

    cnn_stride: int = V22_CNN_STRIDE

    def __init__(
        self,
        num_classes: int = V22_NUM_CLASSES,
        in_channels: int = 1,
        rnn_input_dim: int = 256,
        rnn_hidden: int = 192,
        attn_heads: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.rnn_input_dim = int(rnn_input_dim)
        self.rnn_hidden = int(rnn_hidden)
        self.model_dim = int(rnn_hidden) * 2  # 384

        # Stem-pooled multi-scale backbone: [B, 1, 64, W] -> [B, 160, 2, W//4]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> [B, 32, 32, W//2]
        )
        self.stage1 = nn.Sequential(
            MultiScaleDilatedBlock(32, 48, dropout=0.03),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> [B, 48, 16, W//4]
        )
        self.stage2 = nn.Sequential(
            MultiScaleDilatedBlock(48, 80, dropout=0.05),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> [B, 80, 8, W//4]
        )
        self.stage3 = nn.Sequential(
            MultiScaleDilatedBlock(80, 128, dropout=0.07),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> [B, 128, 4, W//4]
        )
        self.stage4 = MultiScaleDilatedBlock(128, 160, dropout=0.08)
        # Preserve upper/lower vertical bands (H=2) for ascenders, descenders, and punctuation height
        self.band_pool = nn.AdaptiveAvgPool2d((2, None))
        self.band_proj = nn.Sequential(
            nn.Linear(160 * 2, self.rnn_input_dim),
            nn.LayerNorm(self.rnn_input_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Two-layer BiLSTM
        self.rnn = nn.LSTM(
            input_size=self.rnn_input_dim,
            hidden_size=self.rnn_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )

        # Conditional positional encoding + 1 residual self-attention layer
        self.cpe = ConditionalPositionalEncoding1D(self.model_dim, kernel_size=5)
        self.attn_norm = nn.LayerNorm(self.model_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=self.model_dim,
            num_heads=attn_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.model_dim, self.num_classes)

    def output_lengths(self, valid_widths: torch.Tensor) -> torch.Tensor:
        """Compute valid CTC frame lengths from pixel widths."""
        return torch.clamp((valid_widths.long() + self.cnn_stride - 1) // self.cnn_stride, min=1)

    def forward(
        self,
        x: torch.Tensor,
        valid_widths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw CTC logits of shape [T, B, C] matching torch.nn.CTCLoss."""
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)
        feat = self.band_pool(feat)  # [B, 192, 2, T]

        b, c, h_bands, t = feat.shape
        seq = feat.permute(0, 3, 1, 2).reshape(b, t, c * h_bands)
        seq = self.band_proj(seq)  # [B, T, 256]

        valid_mask: torch.Tensor | None = None
        if valid_widths is not None:
            out_lens = torch.clamp(self.output_lengths(valid_widths), min=1, max=t)
            packed = nn.utils.rnn.pack_padded_sequence(
                seq, out_lens.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.rnn(packed)
            rnn_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=t)
            step_idx = torch.arange(t, device=x.device).unsqueeze(0)
            valid_mask = step_idx < out_lens.unsqueeze(1)
        else:
            rnn_out, _ = self.rnn(seq)

        pos_out = self.cpe(rnn_out, valid_mask=valid_mask)
        normed = self.attn_norm(pos_out)
        key_padding_mask = (~valid_mask) if valid_mask is not None else None
        attn_out, _ = self.self_attn(
            normed,
            normed,
            normed,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        fused = pos_out + self.attn_drop(attn_out)
        logits_btc = self.head(fused)  # [B, T, C]
        return logits_btc.transpose(0, 1).contiguous()  # [T, B, C]


def count_v22_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_ctc_blank_bias(model: MultiScaleLineCRNN, blank_bias: float = 0.0) -> None:
    """Optional subtle initialization helper ensuring balanced initial logits."""
    if abs(blank_bias) > 1e-6:
        with torch.no_grad():
            model.head.bias[0] = float(blank_bias)
    else:
        bound = 1.0 / math.sqrt(model.model_dim)
        nn.init.uniform_(model.head.bias, -bound * 0.25, bound * 0.25)
