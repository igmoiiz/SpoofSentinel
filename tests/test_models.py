from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from spoofsentinel.config import load_config  # noqa: E402
from spoofsentinel.models.rawnet_lite import SincConv  # noqa: E402
from spoofsentinel.models.registry import build_model, count_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# (model, front-end, parameter ceiling from ARCHITECTURE.md §3; rawnet's excludes the GRU)
CASES = [("simple_cnn", "logspec", 500_000), ("lcnn", "lfcc", 1_000_000),
         ("resnet18", "mel", 12_000_000), ("rawnet_lite", "raw", 1_500_000)]


def cfg_for(model, frontend):
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["model"]["name"], cfg["frontend"]["name"] = model, frontend
    return cfg


@pytest.mark.parametrize("model,frontend,ceiling", CASES)
def test_forward_shape_and_size(model, frontend, ceiling):
    m = build_model(cfg_for(model, frontend)).eval()
    n = 16000  # 1 s is enough to check shapes quickly
    assert m(torch.randn(2, n)).shape == (2, 2)
    p = m.p_spoof(torch.randn(3, n))
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()
    gru = sum(q.numel() for k, q in m.named_parameters() if "gru" in k)
    assert count_params(m) - gru < ceiling


@pytest.mark.parametrize("bn", [True, False])
def test_simple_cnn_batchnorm_flag(bn):
    cfg = cfg_for("simple_cnn", "logspec")
    cfg["model"]["batchnorm"] = bn
    has_bn = any(isinstance(x, torch.nn.BatchNorm2d) for x in build_model(cfg).modules())
    assert has_bn == bn


def test_raw_model_needs_raw_frontend():
    with pytest.raises(ValueError):
        build_model(cfg_for("rawnet_lite", "logspec"))
    with pytest.raises(ValueError):
        build_model(cfg_for("lcnn", "raw"))


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        build_model(cfg_for("nope", "logspec"))


def test_sinc_filters_are_band_pass():
    sinc = SincConv(n_filters=8, kernel=255, sample_rate=16000, learnable=True)
    h = sinc.filters().detach()
    assert h.shape == (8, 255)
    assert torch.allclose(h, h.flip(1), atol=1e-6)  # symmetric → linear phase
    dc = h.sum(1).abs() / h.abs().sum(1)
    # band-pass: almost no DC gain. The lowest band (30 Hz up) is narrower than a 255-tap
    # window can resolve, so it leaks some DC; every other filter must not.
    assert (dc[1:] < 0.01).all()
