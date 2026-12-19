"""CRNN (CNN + BiLSTM + CTC) architecture for variable-width handwritten text recognition."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from alphavision.models.cnn import ResidualBlock
from alphavision.sequence_config import SEQ_CNN_STRIDE, SEQ_NUM_CLASSES


class AlphaVisionCRNN(nn.Module):
    """Convolutional Recurrent Neural Network trained with CTC loss for [A-Za-z ] sequences."""

    def __init__(
        self,
        num_classes: int = SEQ_NUM_CLASSES,
        hidden_size: int = 128,
        num_lstm_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_lstm_layers = num_lstm_layers
        self.dropout_rate = dropout

        # Input: (B, 1, 48, W) -> height collapsed to 1, horizontal stride = 4 (T = W // 4)
        self.cnn = nn.Sequential(
            # 48 x W -> 24 x W/2
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 24 x W/2 -> 12 x W/4
            ResidualBlock(32, 64, stride=1, dropout_2d=0.0),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 12 x W/4 -> 6 x W/4
            ResidualBlock(64, 128, stride=1, dropout_2d=0.05),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # 6 x W/4 -> 3 x W/4
            ResidualBlock(128, 128, stride=1, dropout_2d=0.10),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # 3 x W/4 -> 1 x W/4
            nn.Conv2d(128, 256, kernel_size=(3, 1), stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            batch_first=False,
        )
        self.feature_dim = hidden_size * 2
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

    def output_steps(self, width: int) -> int:
        """Compute time steps T emitted for an input tensor width."""
        return max(1, int(width) // SEQ_CNN_STRIDE)

    def forward_with_features(
        self,
        x: torch.Tensor,
        valid_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute frame logits (T, B, num_classes) and BiLSTM features (T, B, 2*hidden_size)."""
        if x.ndim != 4 or x.shape[1] != 1 or x.shape[2] != 48:
            raise ValueError(
                f"AlphaVisionCRNN expects input shape (B, 1, 48, W), got {tuple(x.shape)}."
            )

        feat_map = self.cnn(x)  # (B, 256, 1, T)
        seq = feat_map.squeeze(2).permute(2, 0, 1).contiguous()  # (T, B, 256)
        t_max = int(seq.size(0))

        if valid_steps is not None:
            lengths = valid_steps.detach().cpu().to(torch.long).clamp(min=1, max=t_max)
            packed = pack_padded_sequence(seq, lengths, enforce_sorted=False)
            rnn_packed, _ = self.rnn(packed)
            rnn_out, _ = pad_packed_sequence(rnn_packed, total_length=t_max)
        else:
            rnn_out, _ = self.rnn(seq)

        logits = self.head(rnn_out)  # (T, B, num_classes)
        return logits, rnn_out

    def forward(
        self,
        x: torch.Tensor,
        valid_steps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute CTC frame logits of shape (T, B, num_classes)."""
        logits, _ = self.forward_with_features(x, valid_steps=valid_steps)
        return logits
