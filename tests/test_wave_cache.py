import sys
from pathlib import Path

import numpy as np
import pytest

from spoofsentinel.config import load_config
from spoofsentinel.data import manifests as M
from spoofsentinel.data.audio import int16_to_float, load_audio
from spoofsentinel.data.wave_cache import WaveCache, write_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_waveforms import decode_int16  # noqa: E402


def test_cache_matches_raw_decode(fake_project, tmp_path):
    cfg = load_config(fake_project / "configs" / "base.yaml")
    df = M.build_itw(cfg)  # includes a 22.05 kHz file → exercises the resample path
    write_cache(tmp_path, "itw", df, (decode_int16(p, 16000) for p in df.path), 16000)
    wc = WaveCache(tmp_path, "itw", df, 16000)
    for r in df.itertuples():
        ref = load_audio(r.path, 16000)
        got = int16_to_float(wc.get(r.utt_id))
        assert got.shape == ref.shape
        assert np.max(np.abs(got - ref)) <= 1 / 32768 + 1e-6


def test_flac_pcm16_is_lossless(fake_project, tmp_path):
    cfg = load_config(fake_project / "configs" / "base.yaml")
    df = M.build_asv19_split(cfg, "train")
    import soundfile as sf

    for p in df.path:
        assert np.array_equal(decode_int16(p, 16000), sf.read(p, dtype="int16")[0])


def test_cache_accepts_subset_rejects_unknown_utts(fake_project, tmp_path):
    cfg = load_config(fake_project / "configs" / "base.yaml")
    df = M.build_itw(cfg)
    write_cache(tmp_path, "itw", df, (np.zeros(5, np.int16) for _ in range(len(df))), 16000)
    WaveCache(tmp_path, "itw", df.iloc[:1], 16000)  # subset (train_subset_frac) is fine
    other = df.assign(utt_id=df.utt_id + "_x")
    with pytest.raises(ValueError, match="not in the cache"):
        WaveCache(tmp_path, "itw", other, 16000)
