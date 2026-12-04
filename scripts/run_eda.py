"""EDA from the manifests → reports/eda/ (DATA.md §4). Nothing is hardcoded.

Tables (pandas/numpy only): counts, imbalance, durations, sample rates, speakers,
silence analysis, seen/unseen attacks. Figures that need spectrograms (example
visuals, mean log-spectrogram maps, augmentation demo) use the training front-ends
and need torch; skip them with --no-spectra.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from spoofsentinel.config import load_config  # noqa: E402
from spoofsentinel.data.audio import crop_or_pad, load_audio, silence_bounds  # noqa: E402
from spoofsentinel.data.manifests import load_manifest  # noqa: E402

log = logging.getLogger("run_eda")
SPLITS = ["train", "dev", "eval", "itw"]


def save(fig, out: Path, name: str, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=dpi)
    plt.close(fig)
    log.info("wrote %s", out / name)


def counts(dfs, out, dpi):
    rows = [
        {"split": s, "label": lab, "n": int(n)}
        for s, df in dfs.items()
        for lab, n in df["label"].map({0: "bonafide", 1: "spoof"}).value_counts().items()
    ]
    c = pd.DataFrame(rows).pivot(index="split", columns="label", values="n").fillna(0).astype(int)
    c = c.reindex([s for s in SPLITS if s in c.index])
    c["total"] = c.sum(axis=1)
    c["spoof_to_bonafide"] = (c["spoof"] / c["bonafide"]).round(3)
    c.to_csv(out / "counts.csv")
    pd.concat(
        [df.groupby("attack").size().rename(s) for s, df in dfs.items()], axis=1
    ).fillna(0).astype(int).to_csv(out / "counts_by_attack.csv")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    c[["bonafide", "spoof"]].plot.bar(ax=ax, rot=0)
    ax.set_ylabel("utterances")
    ax.set_title("Utterances per split and class")
    save(fig, out, "counts.png", dpi)

    att = pd.concat([df[df.label == 1].groupby("attack").size().rename(s) for s, df in dfs.items()
                     if s != "itw"], axis=1).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    att.plot.bar(ax=ax, rot=0, width=0.8)
    ax.set_ylim(top=att.values.max() * 1.2)  # headroom so the legend clears the bars
    ax.legend(ncol=len(att.columns), loc="upper left")
    ax.set_ylabel("utterances")
    ax.set_title("Spoof utterances per attack (ASVspoof 2019 LA)")
    save(fig, out, "counts_by_attack.png", dpi)


def durations(dfs, out, dpi):
    all_df = pd.concat(dfs.values())
    all_df["class"] = all_df["label"].map({0: "bonafide", 1: "spoof"})
    summ = all_df.groupby(["split", "class"])["duration_s"].describe(
        percentiles=[0.05, 0.5, 0.95])
    summ.round(3).to_csv(out / "durations_summary.csv")

    fig, axes = plt.subplots(1, len(dfs), figsize=(4 * len(dfs), 3.2), sharey=False)
    for ax, (s, df) in zip(np.atleast_1d(axes), dfs.items()):
        hi = np.percentile(df["duration_s"], 99)
        bins = np.linspace(0, hi, 50)
        for lab, name in [(0, "bonafide"), (1, "spoof")]:
            ax.hist(df.loc[df.label == lab, "duration_s"].clip(upper=hi), bins=bins, alpha=0.6,
                    density=True, label=name)
        ax.set_title(s)
        ax.set_xlabel("duration (s)")
    np.atleast_1d(axes)[0].legend()
    save(fig, out, "durations_hist.png", dpi)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    groups = [(f"{s}\n{n}", df.loc[df.label == lab, "duration_s"].values)
              for s, df in dfs.items() for lab, n in [(0, "bona"), (1, "spoof")]]
    ax.boxplot([g[1] for g in groups], showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1), [g[0] for g in groups])
    ax.set_ylabel("duration (s)")
    save(fig, out, "durations_box.png", dpi)


def simple_tables(dfs, out):
    pd.concat([df["sample_rate"].value_counts().rename(s) for s, df in dfs.items()], axis=1
              ).fillna(0).astype(int).to_csv(out / "sample_rates.csv")
    rows = []
    for s, df in dfs.items():
        per = df.groupby("speaker").size()
        rows.append({"split": s, "speakers": per.size, "utts_per_speaker_min": per.min(),
                     "utts_per_speaker_median": float(per.median()),
                     "utts_per_speaker_max": per.max()})
    pd.DataFrame(rows).to_csv(out / "speakers.csv", index=False)
    asv = {s: set(df["attack"]) - {"bonafide"} for s, df in dfs.items() if s != "itw"}
    all_att = sorted(set().union(*asv.values()))
    pd.DataFrame({s: [a in v for a in all_att] for s, v in asv.items()}, index=all_att).assign(
        seen_in_train=lambda d: d["train"]).to_csv(out / "seen_unseen_attacks.csv",
                                                   index_label="attack")


def silence(dfs, cfg, out, dpi):
    """Leading/trailing silence per class (energy VAD with the training trim settings)."""
    pp, d, e = cfg.preprocess, cfg.data, cfg.eda
    rows = []
    for s, df in dfs.items():
        per_class = e.silence_sample_per_split // 2
        sample = pd.concat([g.sample(n=min(len(g), per_class), random_state=cfg.seed)
                            for _, g in df.groupby("label")])
        for r in tqdm(sample.itertuples(), total=len(sample), desc=f"silence {s}"):
            x = load_audio(r.path, d.sample_rate)
            st, en = silence_bounds(x, pp.top_db, pp.trim_frame, pp.trim_hop)
            crop = min(len(x), d.max_len)  # deterministic start crop used for dev/eval/itw
            rows.append({"split": s, "utt_id": r.utt_id, "label": r.label, "attack": r.attack,
                         "lead_s": st / d.sample_rate, "trail_s": (len(x) - en) / d.sample_rate,
                         "lead_share_of_eval_crop": min(st, crop) / crop if crop else 0.0})
    sil = pd.DataFrame(rows)
    sil.to_csv(out / "silence_per_utt.csv", index=False)
    sil.assign(cls=sil.label.map({0: "bonafide", 1: "spoof"})).groupby(["split", "cls"])[
        ["lead_s", "trail_s", "lead_share_of_eval_crop"]].describe().round(4).to_csv(
        out / "silence_summary.csv")

    fig, axes = plt.subplots(2, len(dfs), figsize=(4 * len(dfs), 5.5))
    axes = np.atleast_2d(axes)
    for j, s in enumerate(dfs):
        g = sil[sil.split == s]
        for i, col in enumerate(["lead_s", "trail_s"]):
            hi = max(1e-3, np.percentile(g[col], 99))
            bins = np.linspace(0, hi, 40)
            for lab, name in [(0, "bonafide"), (1, "spoof")]:
                axes[i, j].hist(g.loc[g.label == lab, col].clip(upper=hi), bins=bins, alpha=0.6,
                                density=True, label=name)
            axes[i, j].set_title(f"{s}: {col.replace('_s', '')}ing silence (s)")
    axes[0, 0].legend()
    save(fig, out, "silence.png", dpi)


def make_frontend(cfg, name):
    """Eval-mode front-end without CMVN, so figures show raw log-energies."""
    from spoofsentinel.config import Cfg
    from spoofsentinel.features.frontends import Frontend

    c = Cfg(cfg.copy())
    c["frontend"] = Cfg({**cfg.frontend, "name": name, "instance_cmvn": False})
    c["augment"] = Cfg({**cfg.augment, "enabled": False})
    return Frontend(c).eval()


def spectra(dfs, cfg, out, dpi):
    """Example visuals per front-end and the mean log-spectrogram difference map."""
    import torch

    fes = {n: make_frontend(cfg, n) for n in ("logspec", "mel", "lfcc")}
    d, e = cfg.data, cfg.eda

    def feats(path):
        x = crop_or_pad(load_audio(path, d.sample_rate), d.max_len, "start", d.pad_mode)
        with torch.no_grad():
            w = torch.from_numpy(x)[None]
            return x, {n: f(w)[0, 0].numpy() for n, f in fes.items()}

    # examples: one bonafide + a few attacks per ASVspoof split
    for s in ("train", "eval"):
        df = dfs[s]
        attacks = sorted(set(df.attack) - {"bonafide"})[: e.example_attacks_per_split]
        picks = [df[df.attack == a].sample(1, random_state=cfg.seed).iloc[0]
                 for a in ["bonafide", *attacks]]
        fig, axes = plt.subplots(len(picks), 4, figsize=(16, 2.2 * len(picks)))
        for i, r in enumerate(picks):
            x, f = feats(r.path)
            axes[i, 0].plot(np.arange(len(x)) / d.sample_rate, x, lw=0.3)
            axes[i, 0].set_ylabel(r.attack)
            for j, n in enumerate(("logspec", "mel", "lfcc"), 1):
                m = f[n]
                if n == "lfcc":  # c0 dwarfs the rest; standardise each coefficient for display only
                    m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-8)
                axes[i, j].imshow(m, origin="lower", aspect="auto", cmap="magma")
                if i == 0:
                    axes[i, j].set_title(n if n != "lfcc" else "lfcc (per-coeff. z-score)")
        axes[0, 0].set_title("waveform")
        axes[-1, 1].set_xlabel("frame (10 ms)")
        save(fig, out, f"examples_{s}.png", dpi)

    # mean log-spectrogram per class (train) and the difference map
    df = dfs["train"]
    means = {}
    for lab in (0, 1):
        g = df[df.label == lab].sample(n=min(e.spec_sample_per_class, (df.label == lab).sum()),
                                       random_state=cfg.seed)
        acc = None
        for p in tqdm(g.path, desc=f"mean spec label={lab}"):
            m = feats(p)[1]["logspec"]
            acc = m if acc is None else acc + m
        means[lab] = acc / len(g)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    for ax, (t, m) in zip(axes, [("bonafide", means[0]), ("spoof", means[1]),
                                 ("bonafide − spoof", means[0] - means[1])]):
        im = ax.imshow(m, origin="lower", aspect="auto", cmap="RdBu_r" if "−" in t else "magma")
        ax.set_title(f"mean log-spectrogram: {t}")
        fig.colorbar(im, ax=ax)
    save(fig, out, "mean_logspec.png", dpi)


def augmentation_demo(dfs, cfg, out, dpi):
    """One bonafide train utterance under each training augmentation (waveform + log-mel)."""
    import torch

    from spoofsentinel.config import Cfg
    from spoofsentinel.data.augment import add_noise, gain, rawboost_lite
    from spoofsentinel.features.frontends import SpecAugment

    d, a = cfg.data, cfg.augment
    df = dfs["train"]
    r = df[df.label == 0].sample(1, random_state=cfg.seed).iloc[0]
    x = crop_or_pad(load_audio(r.path, d.sample_rate), d.max_len, "start", d.pad_mode)
    rng = np.random.default_rng(cfg.seed)
    lo = a.noise.snr_min  # strongest setting in the training range, so the effect is visible
    variants = {
        "original": x,
        f"gain (±{a.gain.db} dB)": gain(x, rng, a.gain.db),
        f"white noise, SNR {lo} dB": add_noise(x, rng, lo, "white"),
        f"pink noise, SNR {lo} dB": add_noise(x, rng, lo, "pink"),
        "RawBoost-lite": rawboost_lite(x.copy(), rng, a.rawboost),
    }
    mel = make_frontend(cfg, "mel")
    with torch.no_grad():
        feats = {k: mel(torch.from_numpy(v)[None]) for k, v in variants.items()}
        torch.manual_seed(cfg.seed)
        sa = SpecAugment(Cfg({**a.specaugment, "p": 1.0})).train()
        floor = feats["original"].min()  # mask with the spectrogram floor so masks show as dark bands
        masked = sa(feats["original"] - floor) + floor
    variants["SpecAugment (log-mel masks)"] = x
    feats["SpecAugment (log-mel masks)"] = masked

    t = np.arange(len(x)) / d.sample_rate
    fig, axes = plt.subplots(len(variants), 2, figsize=(12, 1.9 * len(variants)),
                             gridspec_kw={"width_ratios": [1, 1.4]})
    for i, (name, w) in enumerate(variants.items()):
        axes[i, 0].plot(t, w, lw=0.3)
        axes[i, 0].set_ylim(-1, 1)
        axes[i, 0].set_ylabel(name, rotation=0, ha="right", va="center")
        axes[i, 1].imshow(feats[name][0, 0].numpy(), origin="lower", aspect="auto", cmap="magma")
    axes[0, 0].set_title("waveform")
    axes[0, 1].set_title("log-mel spectrogram")
    axes[-1, 0].set_xlabel("time (s)")
    save(fig, out, "augmentation.png", dpi)


def md_table(df: pd.DataFrame) -> str:
    """Minimal GitHub-markdown table (avoids a tabulate dependency)."""
    df = df.reset_index()
    rows = [df.columns.astype(str).tolist(), ["---"] * df.shape[1]]
    rows += df.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def summary(out: Path) -> None:
    """One page of the numbers the proposal cites, rebuilt from the CSVs in reports/eda/."""
    c = pd.read_csv(out / "counts.csv", index_col="split")
    d = pd.read_csv(out / "durations_summary.csv", index_col=["split", "class"])
    sp = pd.read_csv(out / "speakers.csv", index_col="split")
    sil = pd.read_csv(out / "silence_per_utt.csv")
    sil["class"] = sil["label"].map({0: "bonafide", 1: "spoof"})
    s = sil.pivot_table(index="split", columns="class", values="lead_s", aggfunc="median")
    s = s.reindex([x for x in SPLITS if x in s.index]).round(2)
    att = pd.read_csv(out / "seen_unseen_attacks.csv", index_col="attack")
    seen = ", ".join(att.index[att["train"]])
    unseen = ", ".join(att.index[att["eval"] & ~att["train"]])
    sections = [
        "# EDA summary (generated by scripts/run_eda.py; do not edit by hand)",
        "## Utterances per split\n\n" + md_table(c),
        "## Duration (s)\n\n" + md_table(d[["mean", "min", "50%", "95%", "max"]].round(2)),
        "## Speakers\n\n" + md_table(sp),
        "## Median leading silence (s)\n\n" + md_table(s),
        f"## Attacks\n\n- In train/dev (seen): {seen}\n- Only in eval (unseen by ID): {unseen}",
    ]
    (out / "SUMMARY.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    log.info("wrote %s", out / "SUMMARY.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--no-spectra", action="store_true", help="skip torch-based figures")
    ap.add_argument("--no-silence", action="store_true", help="skip the (slow) silence analysis")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.cfg)
    out = Path(cfg.paths.reports) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": cfg.eda.figure_dpi, "axes.grid": True, "grid.alpha": 0.3})
    dfs = {s: load_manifest(cfg.paths.manifests, s, cfg._meta.project_root) for s in args.splits}
    dpi = cfg.eda.figure_dpi

    counts(dfs, out, dpi)
    durations(dfs, out, dpi)
    simple_tables(dfs, out)
    if not args.no_silence:
        silence(dfs, cfg, out, dpi)
    if (out / "silence_per_utt.csv").exists():
        summary(out)
    if not args.no_spectra and {"train", "eval"} <= dfs.keys():
        spectra(dfs, cfg, out, dpi)
        augmentation_demo(dfs, cfg, out, dpi)


if __name__ == "__main__":
    main()
