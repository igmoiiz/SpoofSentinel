"""torch Datasets: waveforms (cache or raw → optional trim → crop/pad → augmentation), or cached SSL features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from spoofsentinel.data.audio import crop_or_pad, int16_to_float, load_audio, trim_silence
from spoofsentinel.data.augment import build_waveform_augment
from spoofsentinel.data.wave_cache import WaveCache


class SpoofDataset(Dataset):
    """Returns (wav [max_len] float32, label int64, utt_id str).

    role="train": random crop + augmentation + trim_silence.train
    role="test":  deterministic crop, no augmentation, trim_silence.test
    """

    def __init__(self, df: pd.DataFrame, cfg, split: str, role: str):
        if role not in ("train", "test"):
            raise ValueError(role)
        self.df = df.reset_index(drop=True)
        self.cfg, self.role = cfg, role
        d, pp = cfg.data, cfg.preprocess
        self.sr, self.length, self.pad_mode = d.sample_rate, d.max_len, d.pad_mode
        self.crop = d.train_crop if role == "train" else d.eval_crop
        self.trim = bool(pp.trim_silence[role])
        self.augment = build_waveform_augment(cfg.augment) if role == "train" else None
        if d.source == "wave_cache":
            self.cache = WaveCache(d.wave_cache, split, self.df, self.sr)
        elif d.source == "raw_audio":
            self.cache = None
        else:
            raise ValueError(f"SpoofDataset cannot read data.source={d.source!r}")
        # train: fresh randomness per worker (seeded via worker_init_fn); test: fixed
        self._rng_seed = None if role == "train" else cfg.seed

    def __len__(self) -> int:
        return len(self.df)

    def load(self, i: int) -> np.ndarray:
        """Steps 1–2 output (float32 mono 16 kHz), from cache or raw decode."""
        row = self.df.iloc[i]
        if self.cache is not None:
            return int16_to_float(self.cache.get(row.utt_id))
        return load_audio(row.path, self.sr)

    def __getitem__(self, i: int):
        # train: draw from the worker's global numpy stream (seeded by seed.worker_init_fn from
        # the torch seed) so runs are reproducible; test: per-item fixed seed.
        seed = np.random.randint(2**31) if self._rng_seed is None else self._rng_seed + i
        rng = np.random.default_rng(seed)
        x = self.load(i)
        pp = self.cfg.preprocess
        if self.trim:
            x = trim_silence(x, pp.top_db, pp.trim_frame, pp.trim_hop)
        if pp.peak_normalize:
            x = x / (np.max(np.abs(x)) + 1e-9)
        x = crop_or_pad(x, self.length, self.crop, self.pad_mode, rng)
        if self.augment is not None:
            x = self.augment(x, rng)
        row = self.df.iloc[i]
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), int(row.label), row.utt_id


class SSLFeatureDataset(Dataset):
    """Returns (features [layers, dim] float32, label int64, utt_id str) from spoofsentinel.ssl_extract's cache.

    Rows are looked up by utt_id, so any subset or order of the split's manifest works.
    """

    def __init__(self, df: pd.DataFrame, cache_dir: str | Path, split: str):
        self.df = df.reset_index(drop=True)
        cache_dir = Path(cache_dir)
        self.feats = np.load(cache_dir / f"{split}.npy", mmap_mode="r")
        ids = pd.read_csv(cache_dir / f"{split}.ids.csv", dtype={"utt_id": str})["utt_id"]  # ITW ids look numeric
        rows = self.df["utt_id"].map(pd.Series(np.arange(len(ids)), index=ids))
        if rows.isna().any():
            raise KeyError(f"{int(rows.isna().sum())} utterances missing from the {split} SSL cache")
        self.rows = rows.astype(int).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        x = torch.from_numpy(np.asarray(self.feats[self.rows[i]], dtype=np.float32))
        row = self.df.iloc[i]
        return x, int(row.label), row.utt_id
