from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from spoofsentinel.config import Cfg, load_config  # noqa: E402
from spoofsentinel.features.frontends import Frontend, SpecAugment, feature_shape  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cfg_with(name, **aug):
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["frontend"]["name"] = name
    for k, v in aug.items():
        cfg["augment"][k] = v
    return cfg


@pytest.mark.parametrize("name,shape", [("logspec", (1, 257, 401)), ("mel", (1, 80, 401)),
                                        ("lfcc", (1, 60, 401)), ("raw", (64000,))])
def test_shapes(name, shape):
    assert feature_shape(cfg_with(name), 64000) == shape


def test_cmvn_normalises_each_bin():
    fe = Frontend(cfg_with("logspec")).eval()
    x = fe(torch.randn(2, 16000))
    assert torch.allclose(x.mean(-1), torch.zeros_like(x.mean(-1)), atol=1e-4)


def test_specaugment_only_in_train_mode():
    sa = SpecAugment(Cfg(p=1.0, freq_masks=2, freq_width=20, time_masks=2, time_width=40))
    x = torch.ones(4, 1, 80, 100)
    assert torch.equal(sa.eval()(x), x)
    torch.manual_seed(0)
    assert (sa.train()(x) == 0).any()


def test_frontend_deterministic_in_eval():
    fe = Frontend(cfg_with("lfcc")).eval()
    w = torch.randn(1, 64000)
    assert torch.equal(fe(w), fe(w))
