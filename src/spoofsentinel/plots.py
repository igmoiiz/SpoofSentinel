"""Report figures → reports/figures/ (ARCHITECTURE.md §5, EXPERIMENTS.md "Analyses").

    python scripts/make_results_table.py          # first: builds reports/results/*.csv
    python -m spoofsentinel.plots                 # summary figures for all runs
    python -m spoofsentinel.plots --run runs/<id> # + DET, score histograms, confusion matrices for one run
    python -m spoofsentinel.plots --run runs/<id> --failures   # + most confident wrong ITW predictions

Summary figures read only reports/results/summary.csv and per_attack.csv, plus each run's log.csv
for loss curves; per-run figures read the run's scores_<split>.csv. Which experiments go into which
figure is set in base.yaml `plots:`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from spoofsentinel.config import Cfg, load_config, read_resolved  # noqa: E402
from spoofsentinel.data.audio import crop_or_pad, load_audio  # noqa: E402
from spoofsentinel.data.manifests import load_manifest  # noqa: E402
from spoofsentinel.features.frontends import Frontend  # noqa: E402
from spoofsentinel.metrics import confusion, det_curve  # noqa: E402

log = logging.getLogger("plots")
SPLITS = ["dev", "eval", "itw"]
SPLIT_NAMES = {"dev": "Dev (seen)", "eval": "Eval (unseen)", "itw": "In-the-Wild"}
COLORS = {"dev": "#0072B2", "eval": "#E69F00", "itw": "#009E73"}  # Okabe-Ito, colour-blind safe


def _save(fig, out: Path, name: str, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=dpi)
    plt.close(fig)
    log.info("wrote %s", out / name)


def latest_per_exp(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per experiment (its latest run), indexed by exp_id."""
    return summary.sort_values("run").drop_duplicates("exp_id", keep="last").set_index("exp_id")


# ---------------------------------------------------------------- summary figures


def eer_bars(summary: pd.DataFrame, exp_ids: list[str], title: str, out: Path, name: str, dpi: int):
    rows = latest_per_exp(summary).reindex([e for e in exp_ids if e in set(summary.exp_id)])
    if rows.empty:
        return
    x, w = np.arange(len(rows)), 0.27
    fig, ax = plt.subplots(figsize=(max(5.0, 1.3 * len(rows) + 2), 3.8))
    for i, s in enumerate(SPLITS):
        vals = 100 * rows[f"{s}_eer"]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=SPLIT_NAMES[s], color=COLORS[s])
        ax.bar_label(bars, labels=[f"{v:.2f}" if v < 1 else f"{v:.1f}" for v in vals], fontsize=7, padding=1)
    labels = [f"{e}\n{r.model}·{r.frontend}" for e, r in rows.iterrows()]
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("EER (%)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out, name, dpi)


def gap_scatter(summary: pd.DataFrame, out: Path, dpi: int):
    """Dev EER (x) vs eval / ITW EER (y), one point per run; the diagonal is 'no gap'."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for s, marker in (("eval", "o"), ("itw", "s")):
        ax.scatter(100 * summary.dev_eer, 100 * summary[f"{s}_eer"], marker=marker, s=36,
                   color=COLORS[s], label=SPLIT_NAMES[s], alpha=0.85, edgecolor="white", lw=0.5)
    lims = [0.005, 100]
    ax.plot(lims, lims, color="0.5", ls="--", lw=1, label="no gap (y = x)")
    for _, r in summary.iterrows():
        ax.annotate(r.exp_id, (100 * r.dev_eer, 100 * r.itw_eer), fontsize=6, alpha=0.7,
                    xytext=(3, 2), textcoords="offset points")
    ax.set(xscale="log", yscale="log", xlim=lims, ylim=(1, 100))
    ax.set_xlabel("Dev EER (%), log scale")
    ax.set_ylabel("Test EER (%), log scale")
    ax.set_title("Generalisation gap: every run sits far above y = x")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out, "gap_scatter.png", dpi)


def per_attack_heatmap(per_attack: pd.DataFrame, out: Path, dpi: int):
    rows = per_attack.sort_values("run").drop_duplicates("exp_id", keep="last")
    attacks = [c for c in per_attack.columns if c.startswith("A")]
    data = 100 * rows[attacks].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(0.62 * len(attacks) + 2.5, 0.36 * len(rows) + 1.5))
    im = ax.imshow(data, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(attacks)), attacks, fontsize=8)
    ax.set_yticks(range(len(rows)), rows.exp_id, fontsize=8)
    for i, j in np.ndindex(data.shape):
        ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=6,
                color="white" if data[i, j] < 0.6 * np.nanmax(data) else "black")
    fig.colorbar(im, ax=ax, label="EER (%)")
    ax.set_title("Per-attack EER on eval (each attack's spoofs vs all bona fide)")
    _save(fig, out, "per_attack_heatmap.png", dpi)


def loss_curves(summary: pd.DataFrame, runs_dir: Path, exp_ids: list[str], patience: int,
                out: Path, dpi: int):
    """Train vs dev loss; marks the best epoch and where early stopping (base patience) would fire."""
    rows = latest_per_exp(summary)
    exp_ids = [e for e in exp_ids if e in rows.index]
    if not exp_ids:
        return
    fig, axes = plt.subplots(1, len(exp_ids), figsize=(5 * len(exp_ids), 3.6), squeeze=False)
    for ax, e in zip(axes[0], exp_ids):
        run = runs_dir / rows.loc[e, "run"]
        lg = pd.read_csv(run / "log.csv")
        ax.plot(lg.epoch, lg.train_loss, label="train loss", color=COLORS["dev"])
        ax.plot(lg.epoch, lg.dev_loss, label="dev loss", color=COLORS["eval"])
        best = int(lg.loc[lg.dev_eer.idxmin(), "epoch"])
        ax.axvline(best, color="0.3", ls="--", lw=1, label=f"best dev EER (epoch {best})")
        if best + patience <= lg.epoch.max():
            ax.axvline(best + patience, color="0.6", ls=":", lw=1,
                       label=f"early stop would fire (epoch {best + patience})")
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy (log)")
        ax.set_title(f"{e}: {rows.loc[e, 'model']}, dropout "
                     f"{read_resolved(run / 'config.resolved.yaml').model.dropout}")
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out, "loss_curves.png", dpi)


# ---------------------------------------------------------------- per-run figures


def run_figures(run: Path, out: Path, dpi: int):
    """DET curves, score histograms and confusion matrices (dev threshold) for one run."""
    scores = {s: pd.read_csv(run / f"scores_{s}.csv") for s in SPLITS if (run / f"scores_{s}.csv").is_file()}
    thr = json.loads((run / "metrics.json").read_text())["dev_threshold"]
    tag = run.name.split("_20")[0]

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for s, df in scores.items():
        _, fnr, fpr = det_curve(df.score, df.label)
        ax.plot(100 * fpr, 100 * fnr, color=COLORS[s], label=SPLIT_NAMES[s])
    ax.plot([0.01, 100], [0.01, 100], color="0.6", ls="--", lw=1, label="EER line")
    ax.set(xscale="log", yscale="log", xlim=(0.01, 100), ylim=(0.01, 100),
           xlabel="False alarm rate: bona fide flagged as spoof (%)",
           ylabel="Miss rate: spoof passed as bona fide (%)", title=f"DET curves: {tag}")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, out, f"det_{tag}.png", dpi)

    fig, axes = plt.subplots(1, len(scores), figsize=(4 * len(scores), 3.2), squeeze=False)
    for ax, (s, df) in zip(axes[0], scores.items()):
        bins = np.linspace(0, 1, 41)
        for lab, name, c in ((0, "bona fide", COLORS["itw"]), (1, "spoof", "#D55E00")):
            ax.hist(df.score[df.label == lab], bins=bins, color=c, alpha=0.6, density=True, label=name)
        ax.axvline(thr, color="0.2", ls="--", lw=1, label="dev threshold")
        ax.set(yscale="log", xlabel="P(spoof)", title=SPLIT_NAMES[s])
        ax.legend(frameon=False, fontsize=7)
    _save(fig, out, f"score_hist_{tag}.png", dpi)

    test = [s for s in scores if s != "dev"]
    fig, axes = plt.subplots(1, len(test), figsize=(3.6 * len(test), 3.4), squeeze=False)
    for ax, s in zip(axes[0], test):
        cm = confusion(scores[s].score, scores[s].label, thr)
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, f"{cm[i, j]:,}\n{100 * cm[i, j] / cm[i].sum():.1f}%", ha="center",
                    va="center", fontsize=8, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set_xticks([0, 1], ["bona fide", "spoof"])
        ax.set_yticks([0, 1], ["bona fide", "spoof"])
        ax.set(xlabel="predicted", ylabel="true", title=f"{SPLIT_NAMES[s]} @ dev threshold")
    _save(fig, out, f"confusion_{tag}.png", dpi)


def pick_failures(scores: pd.DataFrame, threshold: float, n: int) -> pd.DataFrame:
    """The n most confident wrong predictions per class: bona fide scored highest, spoof lowest."""
    wrong = scores[(scores.score >= threshold) != (scores.label == 1)]
    bona = wrong[wrong.label == 0].sort_values(["score", "utt_id"], ascending=[False, True]).head(n)
    spoof = wrong[wrong.label == 1].sort_values(["score", "utt_id"]).head(n)
    return pd.concat([bona, spoof]).reset_index(drop=True)


def failure_examples(run: Path, cfg, out: Path, n: int, dpi: int, split: str = "itw"):
    """Log spectrograms (the 4 s the model saw, no CMVN) of the most confident wrong predictions."""
    rc = read_resolved(run / "config.resolved.yaml")
    thr = json.loads((run / "metrics.json").read_text())["dev_threshold"]
    man = load_manifest(cfg.paths.manifests, split, cfg._meta.project_root)
    scores = pd.read_csv(run / f"scores_{split}.csv", dtype={"utt_id": str})
    picks = pick_failures(scores, thr, n).merge(man[["utt_id", "path", "speaker"]], on="utt_id")
    tag = run.name.split("_20")[0]
    picks.drop(columns="path").to_csv(out / f"failures_{split}_{tag}.csv", index=False)

    fcfg = Cfg({**rc, "frontend": Cfg({**rc.frontend, "name": "logspec", "instance_cmvn": False}),
                "augment": Cfg({**rc.augment, "enabled": False})})
    fe, d = Frontend(fcfg).eval(), rc.data
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for row, (lab, name) in enumerate(((0, "bona fide flagged as spoof"), (1, "spoof passed as bona fide"))):
        for col, r in enumerate(picks[picks.label == lab].itertuples()):
            x = crop_or_pad(load_audio(r.path, d.sample_rate), d.max_len, d.eval_crop, d.pad_mode)
            with torch.no_grad():
                spec = fe(torch.from_numpy(x)[None])[0, 0].numpy()
            ax = axes[row, col]
            ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
            ax.set_title(f"{r.speaker} ({r.utt_id})\nP(spoof) = {r.score:.4f}", fontsize=8)
        axes[row, 0].text(-0.08, 0.5, name, transform=axes[row, 0].transAxes, rotation=90,
                          ha="right", va="center", fontsize=9)
    fig.suptitle(f"Most confident wrong {SPLIT_NAMES[split]} predictions: {tag} (first 4 s, log spectrogram)")
    _save(fig, out, f"failures_{split}_{tag}.png", dpi)


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/base.yaml")
    ap.add_argument("--run", type=Path, help="also draw per-run figures for this run")
    ap.add_argument("--failures", action="store_true", help="with --run: most confident wrong ITW predictions")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.cfg)
    results = Path(cfg.paths.reports) / "results"
    out = Path(cfg.paths.reports) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    dpi = cfg.plots.dpi

    summary = pd.read_csv(results / "summary.csv")
    for name, exp_ids in cfg.plots.groups.items():
        eer_bars(summary, exp_ids, f"EER: {name}", out, f"eer_{name}.png", dpi)
    gap_scatter(summary[~summary.eval_only], out, dpi)
    per_attack_heatmap(pd.read_csv(results / "per_attack.csv"), out, dpi)
    loss_curves(summary, Path(cfg.paths.runs), cfg.plots.curves, cfg.train.early_stop_patience, out, dpi)
    if args.run:
        run_figures(args.run, out, dpi)
    if args.run and args.failures:
        failure_examples(args.run, cfg, out, cfg.plots.failures_per_class, dpi)


if __name__ == "__main__":
    main()
