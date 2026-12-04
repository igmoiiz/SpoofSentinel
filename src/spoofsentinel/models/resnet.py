"""M2 — ResNet-18 trained from scratch on a 1-channel spectrogram (ARCHITECTURE.md §3)."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import resnet18


def resnet18_1ch(n_classes: int, keep_maxpool: bool) -> nn.Module:
    m = resnet18(weights=None, num_classes=n_classes)  # random init: no pretrained weights
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if not keep_maxpool:
        m.maxpool = nn.Identity()
    return m
