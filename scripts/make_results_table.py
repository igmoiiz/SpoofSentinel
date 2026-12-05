"""Aggregate every finished run into reports/results/ (ARCHITECTURE.md §5).

    python scripts/make_results_table.py [--runs runs] [--out reports/results]

Reads runs/*/metrics.json and eval-only re-scorings in runs/*/eval_*/metrics.json (E09b).
Skips folders starting with "_" (runs/_aborted) and smoke runs. Writes:
  summary.csv     one row per run, full precision (EERs as fractions)
  summary.md      the same, EERs in %, for the report
  per_attack.csv  eval per-attack EER, one row per run
Every number comes from a file in runs/ (CLAUDE.md rule 9).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import pandas as pd
import yaml

log = logging.getLogger("make_results_table")
ROOT = Path(__file__).resolve().parents[1]


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def exp_order(exp_id: str) -> tuple:
    """E01 < E02 < ... < E09a < E09b < E10_lr1e-4 ...: number first, then the rest."""
    m = re.match(r"E(\d+)(.*)", exp_id)
    return (int(m.group(1)), m.group(2)) if m else (10**6, exp_id)


def run_row(run: Path, metrics_file: Path) -> dict:
    m = _json(metrics_file)
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text(encoding="utf-8"))
    s = m["splits"]
    row = {
        "exp_id": m["exp_id"],
        "run": run.name,
        "eval_only": metrics_file.parent != run,
        "model": cfg["model"]["name"],
        "frontend": cfg["frontend"]["name"],
        "train_frac": cfg["data"]["train_subset_frac"],
        "seed": cfg["seed"],
        "n_params": _json(run / "params.json")["n_params"],
        **{f"{k}_eer": s[k]["eer"] for k in ("dev", "eval", "itw") if k in s},
        "gap_eval": m.get("gap_eval"),
        "gap_itw": m.get("gap_itw"),
        **{f"{k}_{x}": s[k][x] for k in ("eval", "itw") if k in s
           for x in ("accuracy", "balanced_accuracy", "f1")},
        "dev_threshold": m["dev_threshold"],
        "resumed": (run / "resumed.txt").is_file(),
    }
    log_csv = pd.read_csv(run / "log.csv")
    best = log_csv.loc[log_csv["dev_eer"].idxmin()]
    row.update({
        "epochs": len(log_csv),
        "best_epoch": int(best["epoch"]),
        "dev_loss": float(best["dev_loss"]),
        "train_min": round(float((log_csv["train_s"] + log_csv["dev_s"]).sum()) / 60, 1),
    })
    return row


def collect(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, attacks = [], []
    for metrics_file in sorted(runs_dir.glob("*/metrics.json")) + sorted(runs_dir.glob("*/eval_*/metrics.json")):
        run = metrics_file.parent if metrics_file.parent.parent == runs_dir else metrics_file.parent.parent
        if run.name.startswith("_") or run.name.startswith("smoke"):
            continue
        row = run_row(run, metrics_file)
        rows.append(row)
        per_attack = _json(metrics_file)["splits"].get("eval", {}).get("per_attack_eer", {})
        attacks.append({"exp_id": row["exp_id"], "run": row["run"], **per_attack})
    if not rows:
        raise FileNotFoundError(f"no finished runs under {runs_dir}")
    key = lambda col: col.map(exp_order) if col.name == "exp_id" else col  # noqa: E731
    summary = pd.DataFrame(rows).sort_values(["exp_id", "run"], key=key, kind="stable")
    per_attack = pd.DataFrame(attacks).sort_values(["exp_id", "run"], key=key, kind="stable")
    return summary.reset_index(drop=True), per_attack.reset_index(drop=True)


def to_markdown(summary: pd.DataFrame) -> str:
    cols = {"exp_id": "Exp", "model": "Model", "frontend": "Front-end", "train_frac": "Train frac",
            "dev_eer": "Dev EER %", "eval_eer": "Eval EER %", "itw_eer": "ITW EER %",
            "gap_eval": "Gap eval pp", "gap_itw": "Gap ITW pp", "dev_loss": "Dev loss",
            "best_epoch": "Best ep", "train_min": "Min"}
    t = summary[list(cols)].copy()
    for c in ("dev_eer", "eval_eer", "itw_eer", "gap_eval", "gap_itw"):
        t[c] = (100 * t[c]).map("{:.2f}".format)
    t["dev_loss"] = t["dev_loss"].map("{:.4f}".format)
    t = t.astype(str)
    t.loc[summary["eval_only"], ["dev_loss", "best_epoch", "train_min"]] = "eval-only"
    t = t.rename(columns=cols)
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(r) + " |" for r in t.to_numpy()]
    note = ("EER at the run's own EER threshold; gaps = split EER − dev EER. Eval-only rows re-score a "
            "trained checkpoint with an override (no training of their own).")
    return "# Results summary\n\n" + "\n".join(lines) + "\n\n" + note + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "results")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary, per_attack = collect(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    per_attack.to_csv(args.out / "per_attack.csv", index=False)
    (args.out / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    log.info("wrote %d runs to %s", len(summary), args.out)


if __name__ == "__main__":
    main()
