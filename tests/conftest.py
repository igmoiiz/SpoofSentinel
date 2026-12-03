"""Shared fixtures: a tiny fake ASVspoof/ITW dataset on disk, built from synthetic audio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def _tone(seconds: float, sr: int, freq: float, lead: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * freq * t) + 0.01 * rng.standard_normal(len(t))
    sil = np.zeros(int(lead * sr))
    return np.concatenate([sil, x, sil]).astype(np.float32)


@pytest.fixture()
def fake_project(tmp_path: Path) -> Path:
    """tmp project: configs/base.yaml (real one, paths rewritten) + dataset/ with tiny audio."""
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    (tmp_path / "configs" / "experiments").mkdir(parents=True)
    la = tmp_path / "dataset" / "LA"
    protos = la / "ASVspoof2019_LA_cm_protocols"
    protos.mkdir(parents=True)
    spec = {
        "train": [("LA_0001", "-", "bonafide"), ("LA_0002", "A01", "spoof"),
                  ("LA_0001", "A02", "spoof"), ("LA_0003", "-", "bonafide")],
        "dev": [("LA_0010", "-", "bonafide"), ("LA_0011", "A01", "spoof")],
        "eval": [("LA_0020", "-", "bonafide"), ("LA_0021", "A07", "spoof"),
                 ("LA_0001", "A02", "spoof")],
    }
    n = 0
    for split, rows in spec.items():
        adir = la / cfg["paths"]["asv19_audio_dirs"][split]
        adir.mkdir(parents=True)
        lines = []
        for spk, att, key in rows:
            utt = f"LA_{split[0].upper()}_{n:07d}"
            sf.write(adir / f"{utt}.flac", _tone(1.0 + 0.5 * n, SR, 200 + 50 * n, 0.2, n), SR,
                     subtype="PCM_16")
            lines.append(f"{spk} {utt} - {att} {key}")
            n += 1
        (protos / cfg["paths"]["asv19_protocol_files"][split]).write_text("\n".join(lines) + "\n")
    itw = tmp_path / "dataset" / "release_in_the_wild"
    itw.mkdir(parents=True)
    sf.write(itw / "0.wav", _tone(2.0, 22050, 300), 22050)  # non-16 kHz on purpose
    sf.write(itw / "1.wav", _tone(5.0, SR, 400), SR)
    (itw / "meta.csv").write_text("file,speaker,label\n0.wav,Alice,bona-fide\n1.wav,Bob,spoof\n")
    (tmp_path / "configs" / "base.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path
