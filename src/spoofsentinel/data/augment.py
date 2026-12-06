"""Waveform augmentations (train split only, CPU, numpy). DATA.md §8.

SpecAugment is spectrogram-level and lives in features/frontends.py.
RawBoost-lite is a simplified re-implementation of the idea in Tak et al. 2022
(band filtering + impulsive noise + stationary coloured noise), not a copy.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter


def _power(x: np.ndarray) -> float:
    return float(np.mean(x**2) + 1e-12)


def gain(x: np.ndarray, rng: np.random.Generator, db: float) -> np.ndarray:
    return (x * 10 ** (rng.uniform(-db, db) / 20)).astype(np.float32)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise by shaping white noise in the frequency domain."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    out = np.fft.irfft(spec / np.sqrt(f), n)
    return out / (np.std(out) + 1e-12)


def add_noise(x: np.ndarray, rng: np.random.Generator, snr_db: float, kind: str) -> np.ndarray:
    if kind == "white":
        n = rng.standard_normal(len(x))
    elif kind == "pink":
        n = pink_noise(len(x), rng)
    else:
        raise ValueError(f"unknown noise kind {kind!r}")
    scale = np.sqrt(_power(x) / (_power(n) * 10 ** (snr_db / 10)))
    return (x + scale * n).astype(np.float32)


def _random_fir(rng: np.random.Generator, n_bands: int, taps: int) -> np.ndarray:
    """Cascade of random band-stop filters (normalised frequencies in (0, 1))."""
    h = np.array([1.0])
    for _ in range(n_bands):
        lo = rng.uniform(0.02, 0.9)
        hi = min(0.98, lo + rng.uniform(0.02, 0.1))
        h = np.convolve(h, firwin(taps, [lo, hi], pass_zero="bandstop"))
    return h


def rawboost_lite(x: np.ndarray, rng: np.random.Generator, cfg) -> np.ndarray:
    lo, hi = cfg["fir_bands"]
    t_lo, t_hi = cfg["fir_taps"]
    taps = int(rng.integers(t_lo, t_hi + 1)) | 1  # odd length
    y = lfilter(_random_fir(rng, int(rng.integers(lo, hi + 1)), taps), [1.0], x)
    # impulsive noise on a small fraction of samples
    k = max(1, int(len(y) * cfg["impulse_ratio"]))
    idx = rng.choice(len(y), size=k, replace=False)
    g = 10 ** (rng.uniform(*cfg["impulse_gain_db"]) / 20)
    y[idx] += g * np.max(np.abs(y) + 1e-12) * rng.uniform(-1, 1, size=k)
    # stationary coloured noise: white noise through another random FIR
    noise = lfilter(_random_fir(rng, 1, taps), [1.0], rng.standard_normal(len(y)))
    snr = rng.uniform(*cfg["colored_snr"])
    y = y + np.sqrt(_power(y) / (_power(noise) * 10 ** (snr / 10))) * noise
    return y.astype(np.float32)


class WaveformAugment:
    """Applies each enabled augmentation with its probability p.

    A class rather than a closure so DataLoader workers can pickle it (Windows spawns workers).
    """

    def __init__(self, aug_cfg):
        self.gain, self.noise, self.rawboost = aug_cfg["gain"], aug_cfg["noise"], aug_cfg["rawboost"]

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        g, nz, rb = self.gain, self.noise, self.rawboost
        if rb["p"] > 0 and rng.random() < rb["p"]:
            x = rawboost_lite(x, rng, rb)
        if nz["p"] > 0 and rng.random() < nz["p"]:
            x = add_noise(x, rng, rng.uniform(nz["snr_min"], nz["snr_max"]), rng.choice(nz["kinds"]))
        if g["p"] > 0 and rng.random() < g["p"]:
            x = gain(x, rng, g["db"])
        return np.clip(x, -1.0, 1.0).astype(np.float32)


def build_waveform_augment(aug_cfg) -> WaveformAugment | None:
    """The waveform augmentation for the train split, or None when augmentation is off."""
    if not aug_cfg.get("enabled", False):
        return None
    if aug_cfg.get("codec", {}).get("p", 0) > 0:
        raise NotImplementedError("codec augmentation was dropped (D-13)")
    return WaveformAugment(aug_cfg)
