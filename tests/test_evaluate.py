import json

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from spoofsentinel.config import load_config  # noqa: E402
from spoofsentinel.data import manifests as M  # noqa: E402
from spoofsentinel.evaluate import evaluate  # noqa: E402
from spoofsentinel.train import train  # noqa: E402
from tests.test_train import TINY  # noqa: E402


@pytest.fixture
def trained_run(fake_project):
    cfg = load_config(fake_project / "configs" / "base.yaml")
    out = {s: M.add_audio_info(M.build_asv19_split(cfg, s), 1) for s in M.ASV19_SPLITS}
    out["itw"] = M.add_audio_info(M.build_itw(cfg), 1)
    M.write_manifests(M.mark_seen(out), cfg.paths.manifests, fake_project)
    exp = fake_project / "configs" / "experiments" / "T01.yaml"
    exp.write_text(yaml.safe_dump({**TINY, "train": {"batch_size": 2, "max_epochs": 1}}), encoding="utf-8")
    return train(load_config(exp))


def test_evaluate_writes_scores_and_metrics(trained_run):
    m = evaluate(trained_run, ["eval", "itw"])  # dev is added automatically
    assert set(m["splits"]) == {"dev", "eval", "itw"}
    for s in ("dev", "eval", "itw"):
        assert (trained_run / f"scores_{s}.csv").is_file()
    assert m["gap_eval"] == pytest.approx(m["splits"]["eval"]["eer"] - m["splits"]["dev"]["eer"])
    # the threshold applied to every split is the dev EER threshold
    assert all(m["splits"][s]["threshold"] == m["dev_threshold"] for s in m["splits"])
    assert m["dev_threshold"] == m["splits"]["dev"]["eer_threshold"]
    assert set(m["splits"]["eval"]["per_attack_eer"]) == {"A02", "A07"}
    assert json.loads((trained_run / "metrics.json").read_text())["exp_id"] == "T01"


def test_override_writes_to_its_own_folder(trained_run, tmp_path):
    ov = tmp_path / "E09b.yaml"
    ov.write_text(yaml.safe_dump({"exp_id": "E09b", "preprocess": {"trim_silence": {"test": True}}}))
    evaluate(trained_run, ["dev"], [ov])
    assert (trained_run / "eval_E09b" / "metrics.json").is_file()
    assert not (trained_run / "metrics.json").exists()  # the run's own results are untouched
