"""GPU feature front-ends, run inside the model forward (D-05). DATA.md §6.

Input  wav [B, T] float32.
Output [B, 1, F, frames] for 2-D models, or [B, T] for `raw`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio.functional as AF


class InstanceCMVN(nn.Module):
    """Per-utterance mean/variance normalisation over time, per frequency bin."""

    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, 1, F, T]
        mu = x.mean(dim=-1, keepdim=True)
        sd = x.std(dim=-1, keepdim=True)
        return (x - mu) / (sd + self.eps)


class _STFTBase(nn.Module):
    def __init__(self, fc):
        super().__init__()
        self.n_fft, self.win, self.hop = fc.n_fft, fc.win_length, fc.hop_length
        self.eps = fc.log_eps
        self.register_buffer("window", torch.hann_window(fc.win_length), persistent=False)

    def power(self, wav: torch.Tensor) -> torch.Tensor:  # [B, n_fft//2+1, frames]
        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            center=True,
            return_complex=True,
        )
        return spec.abs() ** 2


class LogSpec(_STFTBase):
    def forward(self, wav):
        return torch.log(self.power(wav) + self.eps).unsqueeze(1)


class LogMel(_STFTBase):
    def __init__(self, fc, sample_rate: int):
        super().__init__(fc)
        fb = AF.melscale_fbanks(
            fc.n_fft // 2 + 1, 0.0, sample_rate / 2, fc.n_mels, sample_rate, norm="slaney"
        )
        self.register_buffer("fb", fb, persistent=False)  # [freq, n_mels]

    def forward(self, wav):
        mel = torch.matmul(self.power(wav).transpose(1, 2), self.fb).transpose(1, 2)
        return torch.log(mel + self.eps).unsqueeze(1)


class LFCC(_STFTBase):
    """Linear-filterbank cepstra + Δ + ΔΔ → [B, 1, 3*n_lfcc, frames]."""

    def __init__(self, fc, sample_rate: int):
        super().__init__(fc)
        fb = AF.linear_fbanks(fc.n_fft // 2 + 1, 0.0, sample_rate / 2, fc.lfcc_filters, sample_rate)
        self.register_buffer("fb", fb, persistent=False)  # [freq, n_filters]
        dct = AF.create_dct(fc.n_lfcc, fc.lfcc_filters, norm="ortho")
        self.register_buffer("dct", dct, persistent=False)  # [n_filters, n_lfcc]

    def forward(self, wav):
        lin = torch.matmul(self.power(wav).transpose(1, 2), self.fb)  # [B, frames, filters]
        c = torch.matmul(torch.log(lin + self.eps), self.dct).transpose(1, 2)  # [B, n_lfcc, frames]
        d1 = AF.compute_deltas(c)
        d2 = AF.compute_deltas(d1)
        return torch.cat([c, d1, d2], dim=1).unsqueeze(1)


class Raw(nn.Module):
    def forward(self, wav):
        return wav


class SpecAugment(nn.Module):
    """Frequency/time masking on [B, 1, F, T]; active only in train mode, with probability p."""

    def __init__(self, sc):
        super().__init__()
        self.p = sc.p
        self.fm, self.fw = sc.freq_masks, sc.freq_width
        self.tm, self.tw = sc.time_masks, sc.time_width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0:
            return x
        x = x.clone()
        b, _, f, t = x.shape
        for i in range(b):
            if torch.rand(()) >= self.p:
                continue
            for _ in range(self.fm):
                w = int(torch.randint(0, self.fw + 1, ()))
                s = int(torch.randint(0, max(1, f - w), ()))
                x[i, :, s : s + w, :] = 0
            for _ in range(self.tm):
                w = int(torch.randint(0, self.tw + 1, ()))
                s = int(torch.randint(0, max(1, t - w), ()))
                x[i, :, :, s : s + w] = 0
        return x


class Frontend(nn.Module):
    """feature → [instance CMVN] → [SpecAugment]; raw passes the waveform through."""

    def __init__(self, cfg):
        super().__init__()
        fc, sr = cfg.frontend, cfg.data.sample_rate
        name = fc.name
        self.is_2d = name not in ("raw", "none")
        if name == "logspec":
            self.feat = LogSpec(fc)
        elif name == "mel":
            self.feat = LogMel(fc, sr)
        elif name == "lfcc":
            self.feat = LFCC(fc, sr)
        elif name in ("raw", "none"):  # none: the input is already a feature (E20 cached SSL features)
            self.feat = Raw()
        else:
            raise ValueError(f"unknown/unsupported front-end {name!r} (cqt dropped, D-13)")
        self.cmvn = InstanceCMVN(fc.cmvn_eps) if (self.is_2d and fc.instance_cmvn) else None
        self.specaug = SpecAugment(cfg.augment.specaugment) if self.is_2d else None
        self.specaug_on = bool(cfg.augment.enabled) and self.is_2d

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.feat(wav)
        if self.cmvn is not None:
            x = self.cmvn(x)
        if self.specaug_on:
            x = self.specaug(x)
        return x


def feature_shape(cfg, n_samples: int) -> tuple[int, ...]:
    """Output shape (without batch) for a given input length — used by tests and model sizing."""
    fe = Frontend(cfg).eval()
    with torch.no_grad():
        return tuple(fe(torch.zeros(1, n_samples)).shape[1:])
