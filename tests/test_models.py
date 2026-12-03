from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from spoofsentinel.config import load_config  # noqa: E402
from spoofsentinel.models.registry import build_model, count_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bn", [True, False])
def test_simple_cnn_forward_and_size(bn):
    cfg = load_config(ROOT / "configs" / "experiments" / "E01.yaml")
    cfg["model"]["batchnorm"] = bn
    m = build_model(cfg).eval()
    out = m(torch.randn(2, cfg.data.max_len))
    assert out.shape == (2, 2)
    assert count_params(m) < 500_000  # ARCHITECTURE.md target for M0
    p = m.p_spoof(torch.randn(3, cfg.data.max_len))
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()


def test_unknown_model_raises():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["model"]["name"] = "nope"
    with pytest.raises(KeyError):
        build_model(cfg)
