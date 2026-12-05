"""model.name → constructor. Every model is built from config only (ARCHITECTURE.md §2).

The front-end is part of the model, so a checkpoint carries its own feature extraction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from spoofsentinel.features.frontends import Frontend
from spoofsentinel.models.lcnn import LCNN
from spoofsentinel.models.rawnet_lite import RawNetLite
from spoofsentinel.models.resnet import resnet18_1ch
from spoofsentinel.models.simple_cnn import SimpleCNN
from spoofsentinel.models.ssl_head import SSLHead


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


# Each entry builds the network that sits after the front-end.
_NETS = {
    "simple_cnn": lambda cfg: _simple_cnn(cfg.model),
    "lcnn": lambda cfg: LCNN(cfg.model.dropout, cfg.model.n_classes),
    "resnet18": lambda cfg: resnet18_1ch(cfg.model.n_classes, cfg.model.keep_maxpool),
    "rawnet_lite": lambda cfg: RawNetLite(cfg.model, cfg.data.sample_rate, cfg.model.n_classes),
    "ssl_head": lambda cfg: SSLHead(cfg.ssl.layers, cfg.ssl.pooled_dim, cfg.ssl.head_hidden,
                                    cfg.model.dropout, cfg.model.n_classes),
}
# rawnet_lite takes the waveform; ssl_head takes cached SSL features. Every other model needs a 2D front-end.
_FIXED_FRONTEND = {"rawnet_lite": "raw", "ssl_head": "none"}


def build_model(cfg) -> SpoofModel:
    name = cfg.model.name
    if name not in _NETS:
        raise KeyError(f"unknown model {name!r}; available: {sorted(_NETS)}")
    fe = cfg.frontend.name
    if _FIXED_FRONTEND.get(name, "2d") != (fe if fe in ("raw", "none") else "2d"):
        raise ValueError(f"model {name!r} cannot use frontend {cfg.frontend.name!r}")
    return SpoofModel(Frontend(cfg), _NETS[name](cfg))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
