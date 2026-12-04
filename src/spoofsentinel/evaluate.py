"""Score a trained run on dev / eval / itw and compute every metric (ARCHITECTURE.md §5).

    python -m spoofsentinel.evaluate --run runs/<run_id> --splits dev eval itw
    python -m spoofsentinel.evaluate --run runs/<E01 run> --override configs/experiments/E09b.yaml

The decision threshold is the EER threshold on dev, frozen and applied to every other split
(CLAUDE.md rule 6). With --override, results go to runs/<run_id>/eval_<exp_id>/ so the
run's own results are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import torch

from spoofsentinel.config import load_config
from spoofsentinel.data.manifests import load_manifest
from spoofsentinel.metrics import classification_metrics, compute_eer, per_attack_eer
from spoofsentinel.models.registry import build_model
from spoofsentinel.train import make_loader, score

log = logging.getLogger("evaluate")


def load_run(run: Path, overrides=()):
    """Config of a finished run (plus any eval-time overrides) and its best checkpoint."""
    cfg = load_config(run / "config.resolved.yaml", overrides)
    model = build_model(cfg)
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return cfg, model.eval()


def split_metrics(df: pd.DataFrame, threshold: float, split: str) -> dict:
    eer, eer_thr = compute_eer(df["score"], df["label"])
    out = {"n": len(df), "eer": eer, "eer_threshold": eer_thr,
           **classification_metrics(df["score"], df["label"], threshold)}
    if split == "eval":
        out["per_attack_eer"] = per_attack_eer(df["score"], df["label"], df["attack"])
    return out


def evaluate(run: Path, splits, overrides=()) -> dict:
    cfg, model = load_run(run, overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    out_dir = run if not overrides else run / f"eval_{cfg.exp_id}"
    out_dir.mkdir(exist_ok=True)

    splits = ["dev", *[s for s in splits if s != "dev"]]  # dev first: it fixes the threshold
    root = cfg._meta.project_root
    results, threshold = {}, None
    for split in splits:
        df = load_manifest(cfg.paths.manifests, split, root)
        res = score(model, make_loader(df, cfg, split, "test"), device)
        df = df[["utt_id", "label", "attack"]].assign(score=res["score"])
        assert df["utt_id"].tolist() == list(res["utt_id"]), "loader order changed"
        df.to_csv(out_dir / f"scores_{split}.csv", index=False)
        if threshold is None:
            threshold = compute_eer(df["score"], df["label"])[1]  # dev EER threshold, now frozen
        results[split] = split_metrics(df, threshold, split)
        log.info("%s: EER %.2f%%  acc %.2f%% at the dev threshold",
                 split, 100 * results[split]["eer"], 100 * results[split]["accuracy"])

    dev_eer = results["dev"]["eer"]
    gaps = {f"gap_{s}": results[s]["eer"] - dev_eer for s in results if s != "dev"}
    metrics = {"run": run.name, "exp_id": cfg.exp_id, "dev_threshold": threshold,
               "overrides": [str(o) for o in overrides], **gaps, "splits": results}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("wrote %s", out_dir / "metrics.json")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=["dev", "eval", "itw"])
    ap.add_argument("--override", nargs="*", default=[], help="eval-time yaml overrides (e.g. E09b)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    evaluate(args.run, args.splits, args.override)


if __name__ == "__main__":
    main()
