import numpy as np
import pytest

from spoofsentinel.data.audio import (
    crop_or_pad,
    float_to_int16,
    int16_to_float,
    resample,
    silence_bounds,
    sliding_windows,
    trim_silence,
)
from spoofsentinel.data.augment import add_noise, build_waveform_augment, rawboost_lite


def test_crop_or_pad_shapes_and_modes():
    x = np.arange(10, dtype=np.float32)
    assert np.array_equal(crop_or_pad(x, 4, "start", "repeat"), [0, 1, 2, 3])
    assert np.array_equal(crop_or_pad(x[:3], 7, "start", "repeat"), [0, 1, 2, 0, 1, 2, 0])
    assert np.array_equal(crop_or_pad(x[:3], 5, "start", "zero"), [0, 1, 2, 0, 0])
    r = crop_or_pad(x, 4, "random", "repeat", np.random.default_rng(0))
    assert len(r) == 4 and np.all(np.diff(r) == 1)
    assert crop_or_pad(np.zeros(0, np.float32), 5, "start", "repeat").shape == (5,)


def test_trim_silence_removes_leading_and_trailing_zeros():
    sr = 16000
    tone = 0.5 * np.sin(2 * np.pi * 300 * np.arange(sr) / sr).astype(np.float32)
    x = np.concatenate([np.zeros(sr // 2), tone, np.zeros(sr // 4)]).astype(np.float32)
    s, e = silence_bounds(x, 40, 400, 160)
    assert abs(s - sr // 2) <= 400 and abs(e - (sr // 2 + sr)) <= 400
    assert abs(len(trim_silence(x, 40, 400, 160)) - sr) <= 800


def test_int16_roundtrip():
    x = np.linspace(-1, 1, 1001).astype(np.float32)
    assert np.max(np.abs(int16_to_float(float_to_int16(x)) - x)) <= 1 / 32768 + 1e-7


def test_resample_length():
    x = np.zeros(22050, dtype=np.float32)
    assert len(resample(x, 22050, 16000)) == 16000


def test_sliding_windows_cover_signal():
    w = sliding_windows(np.arange(10, dtype=np.float32), 4, 2, "repeat")
    assert w.shape == (4, 4)  # starts 0,2,4,6 → last covers sample 9
    assert w[-1, -1] == 9
    assert sliding_windows(np.arange(3, dtype=np.float32), 4, 2, "repeat").shape == (1, 4)


def test_noise_snr():
    rng = np.random.default_rng(0)
    x = np.sin(np.linspace(0, 200, 32000)).astype(np.float32)
    y = add_noise(x, rng, 20, "white")
    snr = 10 * np.log10(np.mean(x**2) / np.mean((y - x) ** 2))
    assert snr == pytest.approx(20, abs=0.5)


def test_augment_deterministic_given_rng_and_bounded():
    aug = {"enabled": True, "gain": {"p": 1, "db": 6},
           "noise": {"p": 1, "snr_min": 10, "snr_max": 40, "kinds": ["white", "pink"]},
           "rawboost": {"p": 1, "fir_bands": [1, 3], "fir_taps": [11, 51], "impulse_ratio": 0.001,
                        "impulse_gain_db": [-20, -5], "colored_snr": [10, 40]},
           "codec": {"p": 0}}
    f = build_waveform_augment(aug)
    x = (0.5 * np.sin(np.linspace(0, 500, 16000))).astype(np.float32)
    a, b = f(x, np.random.default_rng(1)), f(x, np.random.default_rng(1))
    assert np.array_equal(a, b) and a.shape == x.shape and np.abs(a).max() <= 1.0
    assert build_waveform_augment({"enabled": False}) is None
    y = rawboost_lite(x.copy(), np.random.default_rng(2), aug["rawboost"])
    assert y.shape == x.shape and np.isfinite(y).all()


def test_waveform_augment_pickles():
    import pickle

    aug = {"enabled": True, "gain": {"p": 1.0, "db": 6}, "rawboost": {"p": 0.0},
           "noise": {"p": 1.0, "snr_min": 10, "snr_max": 20, "kinds": ["white"]}}
    f = pickle.loads(pickle.dumps(build_waveform_augment(aug)))  # DataLoader workers on Windows
    assert f(np.zeros(1600, np.float32) + 0.1, np.random.default_rng(0)).shape == (1600,)
