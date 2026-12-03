import pytest

torch = pytest.importorskip("torch")

from spoofsentinel.config import load_config  # noqa: E402
from spoofsentinel.data import manifests as M  # noqa: E402
from spoofsentinel.data.dataset import SpoofDataset  # noqa: E402
from spoofsentinel.data.sampler import balanced_sampler, class_weights  # noqa: E402


def make(project, role, **pre):
    cfg = load_config(project / "configs" / "base.yaml")
    cfg["data"]["source"] = "raw_audio"
    cfg["preprocess"]["trim_silence"].update(pre)
    df = M.build_asv19_split(cfg, "train")
    return cfg, SpoofDataset(df, cfg, "train", role)


def test_shape_label_and_eval_determinism(fake_project):
    cfg, ds = make(fake_project, "test")
    x, y, utt = ds[1]
    assert x.shape == (cfg.data.max_len,) and x.dtype == torch.float32 and y == 1
    assert torch.equal(ds[1][0], ds[1][0])


def test_trim_changes_test_input(fake_project):
    _, plain = make(fake_project, "test")
    _, trimmed = make(fake_project, "test", test=True)
    assert not torch.equal(plain[0][0], trimmed[0][0])


def test_class_weights_and_sampler():
    w = class_weights([0, 1, 1, 1])
    assert w[0] > w[1] and torch.isclose(w.mean(), torch.tensor(1.0))
    s = balanced_sampler([0, 1, 1, 1, 1, 1, 1, 1], seed=0)
    assert len(list(iter(s))) == 8
