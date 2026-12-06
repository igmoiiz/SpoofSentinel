"""make_results_table.py and plots.py on a tiny fake runs/ folder."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_results_table import collect, exp_order, to_markdown  # noqa: E402

from spoofsentinel import plots  # noqa: E402


def fake_run(runs: Path, exp_id: str, stamp: str, eers=(0.01, 0.1, 0.3), eval_only=None) -> Path:
    run = runs / f"{exp_id}_simple_cnn_logspec_{stamp}"
    run.mkdir(parents=True)
    cfg = {"exp_id": exp_id, "seed": 42, "model": {"name": "simple_cnn", "dropout": 0.3},
           "frontend": {"name": "logspec"}, "data": {"train_subset_frac": 1.0},
           "train": {"early_stop_patience": 2}}
    (run / "config.resolved.yaml").write_text(yaml.safe_dump(cfg))
    (run / "params.json").write_text(json.dumps({"n_params": 1000}))
    pd.DataFrame({"epoch": [1, 2, 3, 4], "train_loss": [0.5, 0.2, 0.1, 0.05],
                  "dev_loss": [0.4, 0.2, 0.25, 0.3], "dev_eer": [0.05, 0.01, 0.02, 0.03],
                  "train_s": 60.0, "dev_s": 30.0}).to_csv(run / "log.csv", index=False)

    rng = np.random.default_rng(0)
    splits = {}
    for split, eer in zip(("dev", "eval", "itw"), eers):
        labels = np.r_[np.zeros(50), np.ones(50)].astype(int)
        pd.DataFrame({"utt_id": range(100), "label": labels, "attack": ["-"] * 50 + ["A07"] * 50,
                      "score": np.clip(labels * 0.6 + rng.random(100) * 0.5, 0, 1)}
                     ).to_csv(run / f"scores_{split}.csv", index=False)
        splits[split] = {"eer": eer, "accuracy": 0.9, "balanced_accuracy": 0.9, "f1": 0.9,
                         "confusion": [[45, 5], [5, 45]]}
    splits["eval"]["per_attack_eer"] = {"A07": 0.05, "A08": 0.2}
    metrics = {"exp_id": exp_id, "dev_threshold": 0.5, "gap_eval": eers[1] - eers[0],
               "gap_itw": eers[2] - eers[0], "splits": splits}
    (run / "metrics.json").write_text(json.dumps(metrics))
    if eval_only:
        (run / f"eval_{eval_only}").mkdir()
        (run / f"eval_{eval_only}" / "metrics.json").write_text(json.dumps({**metrics, "exp_id": eval_only}))
    return run


@pytest.fixture()
def runs(tmp_path):
    runs = tmp_path / "runs"
    fake_run(runs, "E10_lr1e-4", "20261205-0100")
    fake_run(runs, "E02", "20261204-0100")
    fake_run(runs, "E01", "20261204-0000", eval_only="E09b")
    fake_run(runs / "_aborted", "E03", "20261204-0200")  # skipped: not a direct child
    fake_run(runs, "smoke", "20261204-0300")  # skipped
    return runs


def test_exp_order():
    ids = ["E10_lr1e-4", "E09b", "E02", "E09a", "E13", "E01"]
    assert sorted(ids, key=exp_order) == ["E01", "E02", "E09a", "E09b", "E10_lr1e-4", "E13"]


def test_collect_and_markdown(runs):
    summary, per_attack = collect(runs)
    assert summary.exp_id.tolist() == ["E01", "E02", "E09b", "E10_lr1e-4"]
    assert summary.set_index("exp_id").loc["E09b", "eval_only"]
    row = summary.set_index("exp_id").loc["E01"]
    assert row.best_epoch == 2 and row.dev_loss == 0.2 and row.epochs == 4 and row.train_min == 6.0
    assert per_attack.set_index("exp_id").loc["E01", "A08"] == 0.2
    md = to_markdown(summary)
    assert "| E01 | simple_cnn | logspec |" in md and "eval-only" in md and "30.00" in md


def test_plots_write_every_figure(runs, tmp_path):
    summary, per_attack = collect(runs)
    out = tmp_path / "figures"
    out.mkdir()
    plots.eer_bars(summary, ["E01", "E02", "E99"], "t", out, "bars.png", 50)
    plots.gap_scatter(summary[~summary.eval_only], out, 50)
    plots.per_attack_heatmap(per_attack, out, 50)
    plots.loss_curves(summary, runs, ["E01"], 2, out, 50)
    plots.run_figures(runs / "E01_simple_cnn_logspec_20261204-0000", out, 50)
    names = {p.name for p in out.iterdir()}
    assert {"bars.png", "gap_scatter.png", "per_attack_heatmap.png", "loss_curves.png",
            "det_E01_simple_cnn_logspec.png", "score_hist_E01_simple_cnn_logspec.png",
            "confusion_E01_simple_cnn_logspec.png"} <= names


def test_pick_failures_ranks_the_most_confident_mistakes():
    df = pd.DataFrame({"utt_id": list("abcdefg"), "label": [0, 0, 0, 1, 1, 1, 1],
                       "score": [0.9, 0.99, 0.1, 0.2, 0.01, 0.95, 0.3]})
    picks = plots.pick_failures(df, threshold=0.5, n=2)
    assert picks.utt_id.tolist() == ["b", "a", "e", "d"]  # bona fide by score desc, then spoof asc
