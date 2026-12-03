"""Waveform preprocessing shared by training, evaluation, EDA and the API (DATA.md §6).

Steps 1–2 (decode → mono → resample) live in `load_audio`/`decode_bytes`; the
waveform cache stores exactly their output. Steps 3–4 (trim, crop/pad) are
applied on the fly.
"""

from __future__ import annotations

import io
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def resample(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return x
    g = gcd(sr, target_sr)
    return resample_poly(x, target_sr // g, sr // g).astype(np.float32)


def load_audio(path: str, target_sr: int) -> np.ndarray:
    """Decode a file to float32 mono in [-1, 1] at target_sr."""
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    return resample(to_mono(x), sr, target_sr).astype(np.float32, copy=False)


def decode_bytes(data: bytes, target_sr: int) -> np.ndarray:
    """Same as load_audio, from in-memory bytes (API uploads are never written to disk)."""
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return resample(to_mono(x), sr, target_sr).astype(np.float32, copy=False)


def float_to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def int16_to_float(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 32768.0


def frame_db(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """Per-frame RMS energy in dB (frames start every `hop` samples)."""
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms)


def silence_bounds(x: np.ndarray, top_db: float, frame: int, hop: int) -> tuple[int, int]:
    """Sample range [start, end) of non-silent audio: frames within top_db of the loudest frame."""
    db = frame_db(x, frame, hop)
    voiced = np.flatnonzero(db > db.max() - top_db)
    if len(voiced) == 0:
        return 0, len(x)
    start = int(voiced[0] * hop)
    end = int(min(len(x), voiced[-1] * hop + frame))
    return start, end


def trim_silence(x: np.ndarray, top_db: float, frame: int, hop: int) -> np.ndarray:
    s, e = silence_bounds(x, top_db, frame, hop)
    return x[s:e]


def crop_or_pad(
    x: np.ndarray, length: int, crop: str, pad_mode: str, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Fixed length: random/start crop if longer, repeat/zero pad if shorter."""
    n = len(x)
    if n == 0:
        return np.zeros(length, dtype=np.float32)
    if n > length:
        if crop == "random":
            rng = rng or np.random.default_rng()
            off = int(rng.integers(0, n - length + 1))
        elif crop == "start":
            off = 0
        else:
            raise ValueError(f"unknown crop {crop!r}")
        return x[off : off + length]
    if n < length:
        if pad_mode == "repeat":
            return np.tile(x, int(np.ceil(length / n)))[:length]
        if pad_mode == "zero":
            return np.pad(x, (0, length - n))
        raise ValueError(f"unknown pad_mode {pad_mode!r}")
    return x


def sliding_windows(x: np.ndarray, length: int, hop: int, pad_mode: str) -> np.ndarray:
    """[n_windows, length] windows with the given hop; the last window is padded (API inference)."""
    if len(x) <= length:
        return crop_or_pad(x, length, "start", pad_mode)[None, :]
    starts = list(range(0, len(x) - length + 1, hop))
    if starts[-1] + length < len(x):
        starts.append(starts[-1] + hop)
    return np.stack([crop_or_pad(x[s : s + length], length, "start", pad_mode) for s in starts])
