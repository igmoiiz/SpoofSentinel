import json

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from spoofsentinel.config import Cfg, load_config  # noqa: E402
from spoofsentinel.data import manifests as M  # noqa: E402
from spoofsentinel.train import build_scheduler, train  # noqa: E402

TINY = {
    "exp_id": "T01",
    "data": {"source": "raw_audio", "num_workers": 0, "pin_memory": False},
    "model": {"channels": [4, 8]},
    "train": {"batch_size": 2, "max_epochs": 2},
    "eval": {"batch_size": 2},
}


def tiny_project(project):
    cfg = load_config(project / "configs" / "base.yaml")
    out = {s: M.add_audio_info(M.build_asv19_split(cfg, s), 1) for s in ("train", "dev")}
    M.write_manifests(M.mark_seen(out), cfg.paths.manifests, project)
    exp = project / "configs" / "experiments" / "T01.yaml"
    exp.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    return load_config(exp)


def test_train_writes_a_complete_run(fake_project):
    run = train(tiny_project(fake_project))
    for name in ("best.pt", "last.pt", "config.resolved.yaml", "git_hash.txt", "pip_freeze.txt",
                 "dev_threshold.json", "params.json", "log.csv"):
        assert (run / name).is_file(), name
    assert run.name.startswith("T01_simple_cnn_logspec_")
    log_rows = (run / "log.csv").read_text().strip().splitlines()
    assert len(log_rows) == 1 + 2  # header + max_epochs
    thr = json.loads((run / "dev_threshold.json").read_text())
    assert 0.0 <= thr["dev_eer"] <= 1.0
    assert "model" in torch.load(run / "best.pt", map_location="cpu")


def test_warmup_then_cosine_reaches_zero():
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    sched = build_scheduler(opt, Cfg(name="cosine", warmup_epochs=1), steps_per_epoch=10, epochs=3)
    lrs = []
    for _ in range(30):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)  # linear warmup
    assert lrs[10] == pytest.approx(1.0) and lrs[-1] < 0.01  # cosine down to ~0


def test_resume_continues_an_interrupted_run(fake_project):
    run = train(tiny_project(fake_project))
    ck = torch.load(run / "last.pt", map_location="cpu")
    assert ck["done"] and ck["epoch"] == 2

    # Simulate a power cut after epoch 2 of a 3-epoch run.
    ck.pop("done")
    torch.save(ck, run / "last.pt")
    resolved = run / "config.resolved.yaml"
    cfg = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    cfg["train"]["max_epochs"] = 3
    resolved.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert train(load_config(resolved), run) == run
    epochs = [r.split(",")[0] for r in (run / "log.csv").read_text().strip().splitlines()[1:]]
    assert epochs == ["1", "2", "3"]
    assert (run / "resumed.txt").is_file()
    assert torch.load(run / "last.pt", map_location="cpu")["done"]
    assert train(load_config(resolved), run) == run  # already finished: no-op
    assert len((run / "log.csv").read_text().strip().splitlines()) == 4


def test_save_atomic_replaces_and_leaves_no_temp(tmp_path):
    from spoofsentinel.train import save_atomic

    path = tmp_path / "last.pt"
    save_atomic({"epoch": 1}, path)
    save_atomic({"epoch": 2}, path)
    assert torch.load(path)["epoch"] == 2
    assert [p.name for p in tmp_path.iterdir()] == ["last.pt"]
