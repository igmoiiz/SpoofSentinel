"""Copy a finished run into api/model/ so the API can serve it (ARCHITECTURE.md §6).

    python scripts/export_model.py --run runs/<run_id>

Copies best.pt, config.resolved.yaml, dev_threshold.json and metrics.json, and writes
model_card.json (run id, git hash, EERs, threshold) for GET /model-info.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

from spoofsentinel.config import load_config, read_resolved

log = logging.getLogger("export_model")
FILES = ("best.pt", "config.resolved.yaml", "dev_threshold.json", "metrics.json")
ROOT = Path(__file__).resolve().parents[1]


def model_card(run: Path) -> dict:
    cfg = read_resolved(run / "config.resolved.yaml")
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    params = json.loads((run / "params.json").read_text(encoding="utf-8"))
    return {
        "run": run.name,
        "exp_id": cfg.exp_id,
        "model": cfg.model.name,
        "frontend": cfg.frontend.name,
        "n_params": params["n_params"],
        "git_hash": (run / "git_hash.txt").read_text(encoding="utf-8").strip(),
        "threshold": metrics["dev_threshold"],
        "eer": {split: m["eer"] for split, m in metrics["splits"].items()},
        # accuracy at the served (dev) threshold, averaged over the two classes
        "balanced_accuracy": {split: m["balanced_accuracy"] for split, m in metrics["splits"].items()
                              if "balanced_accuracy" in m},
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }


def export(run: Path, out: Path) -> Path:
    missing = [f for f in FILES if not (run / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{run} is missing {missing}; train and evaluate it first")
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy2(run / f, out / f)
    card = model_card(run)
    (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    log.info("exported %s (%s) -> %s", run.name, card["exp_id"], out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--cfg", default=ROOT / "configs" / "base.yaml", help="for paths.api_model")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    export(args.run, Path(load_config(args.cfg).paths.api_model))


if __name__ == "__main__":
    main()
