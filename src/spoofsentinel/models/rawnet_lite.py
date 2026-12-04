"""M3 — RawNetLite: a compact RawNet2-style raw-waveform model (Tak et al. 2021; D-27).

sinc band-pass filterbank → |x| → maxpool → BN → LeakyReLU
→ residual 1-D blocks, each followed by filter-wise feature map scaling (FMS)
→ GRU over time → linear.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mel(hz):
    return 2595 * math.log10(1 + hz / 700)


def _hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


class SincConv(nn.Module):
    """Band-pass filters h(t) = 2 f2 sinc(2π f2 t) − 2 f1 sinc(2π f1 t), Hamming-windowed.

    Cut-offs start mel-spaced over (0, sr/2) and are learnable when `learnable` is true.
    """

    def __init__(self, n_filters: int, kernel: int, sample_rate: int, learnable: bool):
        super().__init__()
        kernel |= 1  # odd length → symmetric filter
        edges = torch.tensor([_hz(m) for m in torch.linspace(_mel(30), _mel(sample_rate / 2 - 100),
                                                               n_filters + 1).tolist()])
        low, band = edges[:-1] / sample_rate, (edges[1:] - edges[:-1]) / sample_rate  # cycles/sample
        self.low = nn.Parameter(low, requires_grad=learnable)
        self.band = nn.Parameter(band, requires_grad=learnable)
        half = (kernel - 1) // 2
        self.register_buffer("t", torch.arange(-half, half + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hamming_window(kernel, periodic=False), persistent=False)

    def filters(self) -> torch.Tensor:
        f1 = self.low.abs()[:, None]
        f2 = (f1 + self.band.abs()[:, None]).clamp(max=0.5)

        def lowpass(f):  # 2f sinc(2π f t), with the t = 0 limit 2f
            return 2 * f * torch.special.sinc(2 * f * self.t)  # torch sinc(x) = sin(πx)/(πx)

        h = (lowpass(f2) - lowpass(f1)) * self.window
        return h / (h.abs().amax(dim=1, keepdim=True) + 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T] → [B, n_filters, T]
        return F.conv1d(x[:, None], self.filters()[:, None], padding=self.t.numel() // 2)


class ResBlock(nn.Module):
    """BN → LeakyReLU → conv3 → BN → LeakyReLU → conv3 (+ skip) → maxpool(3) → FMS."""

    def __init__(self, c_in: int, c_out: int, first: bool):
        super().__init__()
        self.pre = nn.Identity() if first else nn.Sequential(nn.BatchNorm1d(c_in), nn.LeakyReLU(0.3))
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, 3, padding=1), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.3),
            nn.Conv1d(c_out, c_out, 3, padding=1),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.pool = nn.MaxPool1d(3)
        self.fms = nn.Linear(c_out, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.body(self.pre(x)) + self.skip(x))
        s = torch.sigmoid(self.fms(x.mean(-1)))[:, :, None]  # one gate per filter
        return x * s + s


class RawNetLite(nn.Module):
    def __init__(self, m, sample_rate: int, n_classes: int):
        super().__init__()
        self.sinc = SincConv(m.sinc_filters, m.sinc_kernel, sample_rate, m.sinc_learnable)
        self.front = nn.Sequential(nn.MaxPool1d(3), nn.BatchNorm1d(m.sinc_filters), nn.LeakyReLU(0.3))
        blocks, c = [], m.sinc_filters
        for i, c_out in enumerate(m.block_channels):
            blocks.append(ResBlock(c, c_out, first=i == 0))
            c = c_out
        self.blocks = nn.Sequential(*blocks)
        self.pre_gru = nn.Sequential(nn.BatchNorm1d(c), nn.LeakyReLU(0.3))
        self.gru = nn.GRU(c, m.gru_hidden, batch_first=True)
        self.dropout = nn.Dropout(m.dropout)
        self.fc = nn.Linear(m.gru_hidden, n_classes)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:  # [B, T] → [B, n_classes]
        x = self.front(self.sinc(wav).abs())
        x = self.pre_gru(self.blocks(x)).transpose(1, 2)  # [B, frames, C]
        _, h = self.gru(x)
        return self.fc(self.dropout(h[-1]))
