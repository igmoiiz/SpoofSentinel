from pathlib import Path

import pandas as pd
import pytest

from spoofsentinel.config import load_config
from spoofsentinel.data import manifests as M


def build_all(project):
    cfg = load_config(project / "configs" / "base.yaml")
    out = {s: M.build_asv19_split(cfg, s) for s in M.ASV19_SPLITS}
    out["itw"] = M.build_itw(cfg)
    out = {s: M.add_audio_info(df, 2) for s, df in out.items()}
    return cfg, M.mark_seen(out)


def test_protocol_parsing(fake_project):
    cfg, out = build_all(fake_project)
    tr = out["train"]
    assert list(tr["label"]) == [0, 1, 1, 0]
    assert list(tr["attack"]) == ["bonafide", "A01", "A02", "bonafide"]
    assert (tr["duration_s"] > 0).all()


def test_seen_attack_is_computed_from_train(fake_project):
    _, out = build_all(fake_project)
    ev = out["eval"].set_index("attack")["seen_attack"]
    assert ev["A02"] and not ev["A07"] and ev["bonafide"]
    assert list(out["itw"]["seen_attack"]) == [True, False]


def test_itw_labels_and_sr(fake_project):
    cfg, out = build_all(fake_project)
    itw = out["itw"]
    assert list(itw["label"]) == [0, 1]
    rep = M.validate(out, cfg.data.sample_rate)
    assert rep["splits"]["itw"]["n_not_target_sr"] == 1
    assert rep["speaker_overlap"]["train-eval"] == 1  # reported, not fixed


def test_validate_fails_on_missing_file(fake_project):
    cfg, out = build_all(fake_project)
    out["dev"].loc[0, "path"] = str(fake_project / "nope.flac")
    with pytest.raises(FileNotFoundError):
        M.validate(out, cfg.data.sample_rate)


def test_bad_protocol_line(tmp_path):
    p = tmp_path / "p.txt"
    p.write_text("LA_0001 LA_T_1 - A01\n")
    with pytest.raises(ValueError, match="5 columns"):
        M.parse_asv19_protocol(p)
    p.write_text("LA_0001 LA_T_1 - A01 bonafide\n")
    with pytest.raises(ValueError, match="inconsistent"):
        M.parse_asv19_protocol(p)


@pytest.mark.parametrize("raw,exp", [("bona-fide", "bonafide"), ("Spoof", "spoof"),
                                     ("bona_fide", "bonafide")])
def test_normalise_itw_label(raw, exp):
    assert M.normalise_itw_label(raw) == exp


def test_stratified_subset_keeps_every_attack():
    df = pd.DataFrame({"attack": ["a"] * 100 + ["b"] * 10 + ["c"] * 1, "x": range(111)})
    sub = M.stratified_subset(df, 0.5, seed=0)
    assert set(sub["attack"]) == {"a", "b", "c"}
    assert len(sub[sub.attack == "a"]) == 50
    assert sub.equals(M.stratified_subset(df, 0.5, seed=0))  # deterministic


def test_write_and_load_roundtrip(fake_project, tmp_path):
    _, out = build_all(fake_project)
    M.write_manifests(out, tmp_path / "m", fake_project)
    raw = pd.read_csv(tmp_path / "m" / "train.csv")
    assert not any(Path(p).is_absolute() for p in raw["path"])  # portable on disk
    back = M.load_manifest(tmp_path / "m", "train", fake_project)
    assert list(back.columns) == M.COLUMNS
    assert back["utt_id"].tolist() == out["train"]["utt_id"].tolist()
    assert back["path"].tolist() == out["train"]["path"].tolist()
