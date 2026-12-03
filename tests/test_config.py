from pathlib import Path

import pytest

from spoofsentinel.config import deep_merge, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_deep_merge_override_wins_and_keeps_siblings():
    base = {"a": {"x": 1, "y": 2}, "l": [1, 2]}
    out = deep_merge(base, {"a": {"y": 3}, "l": [9]})
    assert out == {"a": {"x": 1, "y": 3}, "l": [9]}
    assert base["a"]["y"] == 2  # not mutated


def test_experiment_merges_over_base():
    cfg = load_config(ROOT / "configs" / "experiments" / "E01.yaml")
    assert cfg.exp_id == "E01"
    assert cfg.frontend.name == "logspec"
    assert cfg.frontend.n_fft == 512  # inherited from base
    assert Path(cfg.paths.manifests).is_absolute()
    assert cfg.paths.asv19_audio_ext == ".flac"  # extensions are not turned into paths


def test_e09_configs():
    a = load_config(ROOT / "configs" / "experiments" / "E09a.yaml")
    assert a.preprocess.trim_silence.train and a.preprocess.trim_silence.test
    b = load_config(ROOT / "configs" / "experiments" / "E01.yaml",
                    overrides=[ROOT / "configs" / "experiments" / "E09b.yaml"])
    assert not b.preprocess.trim_silence.train and b.preprocess.trim_silence.test
    assert b.model.name == "simple_cnn"


def test_all_experiment_configs_load():
    for p in sorted((ROOT / "configs" / "experiments").glob("*.yaml")):
        load_config(p)


def test_attribute_error_on_missing_key():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    with pytest.raises(AttributeError):
        _ = cfg.does_not_exist
