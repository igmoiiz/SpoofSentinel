"""Trainable head over cached WavLM features (E20, ARCHITECTURE.md M4)."""

from __future__ import annotations

import torch
import torch.nn as nn


class SSLHead(nn.Module):
    """[B, layers, dim] → learned softmax weights over layers → LayerNorm → MLP → logits [B, 2]."""

    def __init__(self, layers: int, dim: int, hidden: int, dropout: float, n_classes: int):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(layers))  # uniform weights at the start
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (self.layer_weights()[None, :, None] * x).sum(1)
        return self.mlp(x)
