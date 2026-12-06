"""API tests on a tiny randomly initialised model (ARCHITECTURE.md §6: shapes and status codes only)."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from api.inference import Detector  # noqa: E402
from api.main import app  # noqa: E402
from spoofsentinel.config import Cfg, load_config, save_config  # noqa: E402
from spoofsentinel.models.registry import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def wav_bytes(seconds: float, sr: int = SR, fmt: str = "WAV") -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path):
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg.model.channels = [4, 8]
    save_config(cfg, tmp_path / "config.resolved.yaml")
    torch.save({"model": build_model(cfg).state_dict()}, tmp_path / "best.pt")
    (tmp_path / "dev_threshold.json").write_text(json.dumps({"threshold": 0.5}))
    settings = Cfg(window_hop=32000, max_upload_mb=1, max_seconds=12, batch_size=4)
    app.state.detector = Detector(tmp_path, settings, device="cpu")
    with TestClient(app) as c:
        yield c
    del app.state.detector


def post(client, data: bytes, name="a.wav", **params):
    return client.post("/predict", files={"file": (name, data)}, params=params)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model"] == "simple_cnn" and info["threshold"] == 0.5


def test_predict_shape_and_range(client):
    r = post(client, wav_bytes(3.0))
    assert r.status_code == 200
    d = r.json()
    assert 0.0 <= d["p_spoof"] <= 1.0
    assert d["label"] in {"spoof", "bonafide"}
    assert d["n_windows"] == 1 and len(d["window_scores"]) == 1
    assert d["duration_s"] == pytest.approx(3.0)


def test_multi_window_and_resampling(client):
    d = post(client, wav_bytes(10.0, sr=22050, fmt="FLAC"), "a.flac").json()
    assert d["duration_s"] == pytest.approx(10.0, abs=1e-3)
    assert d["n_windows"] == 4  # starts 0, 2, 4, 6 s; 6 + 4 = 10 s covers the end


def test_threshold_override(client):
    assert post(client, wav_bytes(2.0), threshold=0.0).json()["label"] == "spoof"
    assert post(client, wav_bytes(2.0), threshold=1.5).status_code == 422


def test_undecodable_is_415(client):
    assert post(client, b"definitely not audio", "a.wav").status_code == 415


def test_oversize_is_413(client):
    assert post(client, b"\0" * (2**20 + 1)).status_code == 413


def test_too_long_is_422(client):
    assert post(client, wav_bytes(13.0)).status_code == 422


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "SpoofSentinel" in r.text


def test_export_model(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_model import export

    run = tmp_path / "runs" / "E99_simple_cnn_logspec_x"
    run.mkdir(parents=True)
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg.exp_id = "E99"
    save_config(cfg, run / "config.resolved.yaml")
    torch.save({"model": build_model(cfg).state_dict()}, run / "best.pt")
    (run / "dev_threshold.json").write_text(json.dumps({"threshold": 0.3}))
    (run / "metrics.json").write_text(json.dumps(
        {"dev_threshold": 0.3, "splits": {"dev": {"eer": 0.01}, "eval": {"eer": 0.1, "balanced_accuracy": 0.8}}}))
    (run / "params.json").write_text(json.dumps({"n_params": 123}))
    (run / "git_hash.txt").write_text("abc123\n")

    out = export(run, tmp_path / "model")
    card = json.loads((out / "model_card.json").read_text())
    assert card["exp_id"] == "E99" and card["eer"] == {"dev": 0.01, "eval": 0.1}
    det = Detector(out, Cfg(window_hop=32000, max_upload_mb=1, max_seconds=12, batch_size=4), "cpu")
    assert det.info()["eer"]["eval"] == 0.1
    assert det.info()["balanced_accuracy"] == {"eval": 0.8}


def test_page_icons_are_served(client):
    assert client.get("/favicon.ico").status_code == 200
    r = client.get("/static/favicon-64.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
