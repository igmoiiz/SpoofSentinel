"""M1 — Light CNN with Max-Feature-Map activations (Lavrentyeva et al. 2019; ARCHITECTURE.md §3).

Layout follows the ASVspoof LCNN baseline, with global average pooling instead of a fixed-size
flatten so any input length works.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MFM(nn.Module):
    """Max-Feature-Map: split channels in half and keep the element-wise max."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


def conv_mfm(c_in: int, c_out: int, k: int) -> nn.Sequential:
    """Conv producing 2*c_out channels, then MFM down to c_out."""
    return nn.Sequential(nn.Conv2d(c_in, 2 * c_out, k, padding=k // 2), MFM())


class LCNN(nn.Module):
    def __init__(self, dropout: float, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv_mfm(1, 32, 5), nn.MaxPool2d(2),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 48, 3), nn.MaxPool2d(2), nn.BatchNorm2d(48),
            conv_mfm(48, 48, 1), nn.BatchNorm2d(48),
            conv_mfm(48, 64, 3), nn.MaxPool2d(2),
            conv_mfm(64, 64, 1), nn.BatchNorm2d(64),
            conv_mfm(64, 32, 3), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 3), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(32, 160), MFM(), nn.BatchNorm1d(80), nn.Dropout(dropout), nn.Linear(80, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, 1, F, T] → [B, n_classes]
        return self.head(self.pool(self.features(x)).flatten(1))
