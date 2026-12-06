"""E20 pieces: pooling, the SSL head, the feature cache and a full train run on it (fake encoder)."""

from types import SimpleNamespace

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from spoofsentinel.config import load_config  # noqa: E402
from spoofsentinel.data import manifests as M  # noqa: E402
from spoofsentinel.data.dataset import SSLFeatureDataset  # noqa: E402
from spoofsentinel.models.registry import build_model  # noqa: E402
from spoofsentinel.ssl_extract import extract_split, pool, ssl_cache_dir  # noqa: E402
from spoofsentinel.train import train  # noqa: E402

TINY = {
    "exp_id": "T20",
    "data": {"source": "ssl_cache", "num_workers": 0, "pin_memory": False},
    "frontend": {"name": "none"},
    "model": {"name": "ssl_head"},
    "ssl": {"layers": 3, "pooled_dim": 8, "head_hidden": 4, "audio_source": "raw_audio"},
    "train": {"batch_size": 2, "max_epochs": 2},
    "eval": {"batch_size": 2},
}


class FakeEncoder(torch.nn.Module):
    """Stands in for WavLM: 3 'layers' of 4-dim frames cut from the waveform."""

    def forward(self, wav, output_hidden_states=True):
        frames = wav[:, : wav.shape[1] // 4 * 4].reshape(len(wav), -1, 4)
        return SimpleNamespace(hidden_states=tuple(frames * (i + 1) for i in range(3)))


def test_pool_is_per_layer_mean_and_std():
    h = (torch.tensor([[[1.0, 2.0], [3.0, 6.0]]]),) * 2  # 2 layers, [B=1, T=2, H=2]
    out = pool(h)
    assert out.shape == (1, 2, 4)
    assert torch.allclose(out[0, 0], torch.tensor([2.0, 4.0, 1.0, 2.0]))


def test_ssl_head_forward_and_frontend_rules(tmp_path):
    cfg = load_config("configs/base.yaml")
    cfg["model"]["name"], cfg["frontend"]["name"] = "ssl_head", "none"
    m = build_model(cfg).eval()
    assert m(torch.randn(2, cfg.ssl.layers, cfg.ssl.pooled_dim)).shape == (2, 2)
    assert torch.allclose(m.net.layer_weights().sum(), torch.tensor(1.0))
    cfg["frontend"]["name"] = "logspec"
    with pytest.raises(ValueError):
        build_model(cfg)
    cfg["model"]["name"], cfg["frontend"]["name"] = "resnet18", "none"
    with pytest.raises(ValueError):
        build_model(cfg)


def test_extract_cache_and_train(fake_project):
    base = load_config(fake_project / "configs" / "base.yaml")
    out = {s: M.add_audio_info(M.build_asv19_split(base, s), 1) for s in ("train", "dev")}
    M.write_manifests(M.mark_seen(out), base.paths.manifests, fake_project)
    exp = fake_project / "configs" / "experiments" / "T20.yaml"
    exp.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    cfg = load_config(exp)

    for split in ("train", "dev"):
        npy = extract_split(cfg, split, FakeEncoder(), False, torch.device("cpu"))
        assert extract_split(cfg, split, None, False, None) == npy  # cached: skipped
    assert not list(ssl_cache_dir(cfg).glob("*.tmp"))

    df = out["train"].iloc[::-1]  # any order: rows are looked up by utt_id
    ds = SSLFeatureDataset(df, ssl_cache_dir(cfg), "train")
    x, label, utt = ds[0]
    assert x.shape == (3, 8) and x.dtype == torch.float32
    assert (utt, label) == (df.iloc[0].utt_id, int(df.iloc[0].label))

    run = train(cfg)
    assert (run / "best.pt").is_file() and (run / "log.csv").is_file()


def test_feature_dataset_keeps_numeric_looking_ids(tmp_path):
    import numpy as np
    import pandas as pd

    np.save(tmp_path / "itw.npy", np.arange(6, dtype=np.float16).reshape(3, 1, 2))
    pd.DataFrame({"utt_id": ["0", "1", "2"]}).to_csv(tmp_path / "itw.ids.csv", index=False)
    df = pd.DataFrame({"utt_id": ["2", "0"], "label": [1, 0]})  # as load_manifest returns: str ids
    x, label, utt = SSLFeatureDataset(df, tmp_path, "itw")[0]
    assert utt == "2" and label == 1 and x.flatten().tolist() == [4.0, 5.0]
