"""PyTorch Convolutional Neural Network architecture for handwritten letter classification."""

from __future__ import annotations

import torch
import torch.nn as nn

from alphavision.config import NUM_CLASSES


class ResidualBlock(nn.Module):
    """Two-layer 3x3 residual block preserving spatial resolution with optional 2D dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout_2d: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout_2d) if dropout_2d > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.drop(self.act(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class AlphaVisionCNN(nn.Module):
    """Residual CNN with 2x2 spatial quadrant pooling for 28x28 English letter classification."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        base_channels: int = 24,
        dropout: float = 0.25,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.dropout_rate = dropout
        self.embedding_dim = embedding_dim

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # 28x28 -> 14x14
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # 14x14 -> 7x7
        self.stage1 = ResidualBlock(c1, c2, stride=1, dropout_2d=0.05)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # 7x7 -> 7x7
        self.stage2 = ResidualBlock(c2, c3, stride=1, dropout_2d=0.10)

        # Preserve quadrant structure (top-left, top-right, bottom-left, bottom-right)
        self.quadrant_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.embed = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, num_classes),
        )

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw class logits and penultimate 128-d feature embeddings."""
        h = self.stem(x)
        h = self.pool1(self.stage1(h))
        h = self.stage2(h)
        embedding = self.embed(self.quadrant_pool(h))
        logits = self.head(embedding)
        return logits, embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits of shape (N, num_classes)."""
        logits, _ = self.forward_with_features(x)
        return logits
