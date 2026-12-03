"""model.name → constructor. Every model is built from config only (ARCHITECTURE.md §2).

The front-end is part of the model, so a checkpoint carries its own feature extraction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from spoofsentinel.features.frontends import Frontend
from spoofsentinel.models.simple_cnn import SimpleCNN


class SpoofModel(nn.Module):
    def __init__(self, frontend: nn.Module, net: nn.Module):
        super().__init__()
        self.frontend, self.net = frontend, net

    def forward(self, wav: torch.Tensor) -> torch.Tensor:  # [B, T] → logits [B, 2]
        return self.net(self.frontend(wav))

    @torch.no_grad()
    def p_spoof(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(wav), dim=-1)[:, 1]


def _simple_cnn(m) -> nn.Module:
    return SimpleCNN(m.channels, m.kernel_size, m.batchnorm, m.dropout, m.n_classes)


# lcnn, resnet18, rawnet_lite, ssl_head are added in Phase 2 (ROADMAP Dec 8–9).
_NETS = {"simple_cnn": _simple_cnn}


def build_model(cfg) -> SpoofModel:
    name = cfg.model.name
    if name not in _NETS:
        raise KeyError(f"unknown model {name!r}; available: {sorted(_NETS)}")
    return SpoofModel(Frontend(cfg), _NETS[name](cfg.model))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
