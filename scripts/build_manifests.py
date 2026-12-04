"""Build unified manifests for train/dev/eval (ASVspoof 2019 LA) and itw. DATA.md §3.

Writes data/processed/manifests/<split>.csv and reports/eda/manifest_validation.json.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from spoofsentinel.config import load_config
from spoofsentinel.data import manifests as M

log = logging.getLogger("build_manifests")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--skip-itw", action="store_true", help="build ASVspoof splits only")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.cfg)

    out = {s: M.build_asv19_split(cfg, s) for s in M.ASV19_SPLITS}
    if not args.skip_itw:
        out["itw"] = M.build_itw(cfg)
    for split, df in out.items():
        log.info("%s: reading audio headers for %d files", split, len(df))
        out[split] = M.add_audio_info(df, cfg.data.info_workers)
    out = M.mark_seen(out)
    report = M.validate(out, cfg.data.sample_rate)
    M.write_manifests(out, cfg.paths.manifests, cfg._meta.project_root)

    eda = Path(cfg.paths.reports) / "eda"
    eda.mkdir(parents=True, exist_ok=True)
    (eda / "manifest_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("validation report: %s", json.dumps(report["speaker_overlap"]))


if __name__ == "__main__":
    main()
