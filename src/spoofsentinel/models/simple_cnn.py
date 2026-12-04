"""M0 — SimpleCNN baseline (ARCHITECTURE.md §3)."""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """[Conv → (BN) → ReLU → MaxPool] × len(channels) → GAP → Dropout → Linear."""

    def __init__(self, channels, kernel_size: int, batchnorm: bool, dropout: float, n_classes: int):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers += [nn.Conv2d(c_in, c, kernel_size, padding=kernel_size // 2, bias=not batchnorm)]
            if batchnorm:
                layers.append(nn.BatchNorm2d(c))
            layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, 1, F, T] → [B, n_classes]
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))
