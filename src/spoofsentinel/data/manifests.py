"""Protocol / metadata parsing → unified per-split CSV manifests (DATA.md §3).

Nothing here hardcodes dataset statistics: attack sets, counts and durations
are all derived from the protocol files and audio headers.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from spoofsentinel import LABELS

log = logging.getLogger(__name__)

COLUMNS = [
    "utt_id",
    "path",
    "label",
    "attack",
    "speaker",
    "split",
    "duration_s",
    "sample_rate",
    "num_frames",
    "seen_attack",
]
ASV19_SPLITS = ("train", "dev", "eval")
ITW_SPOOF_ATTACK = "itw_spoof"


def parse_asv19_protocol(path: str | Path) -> pd.DataFrame:
    """Parse an ASVspoof 2019 LA CM protocol: SPEAKER UTT - ATTACK KEY (5 columns, no header)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{path}:{n}: expected 5 columns, got {len(parts)}: {line!r}")
            speaker, utt, _, attack, key = parts
            if key not in LABELS:
                raise ValueError(f"{path}:{n}: unknown key {key!r}")
            if (key == "bonafide") != (attack == "-"):
                raise ValueError(f"{path}:{n}: key {key!r} inconsistent with attack {attack!r}")
            rows.append(
                {
                    "utt_id": utt,
                    "speaker": speaker,
                    "attack": "bonafide" if attack == "-" else attack,
                    "label": LABELS[key],
                }
            )
    if not rows:
        raise ValueError(f"{path}: empty protocol")
    return pd.DataFrame(rows)


def normalise_itw_label(raw: str) -> str:
    """'bona-fide' / 'Bonafide' / 'bona_fide' → 'bonafide'; 'spoof' → 'spoof'."""
    s = str(raw).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if s in LABELS:
        return s
    raise ValueError(f"unknown In-the-Wild label {raw!r}")


def parse_itw_meta(meta_path: str | Path, columns: dict) -> pd.DataFrame:
    df = pd.read_csv(meta_path)
    missing = [c for c in columns.values() if c not in df.columns]
    if missing:
        raise ValueError(f"{meta_path}: missing columns {missing}; found {list(df.columns)}")
    keys = df[columns["label"]].map(normalise_itw_label)
    files = df[columns["file"]].astype(str)
    return pd.DataFrame(
        {
            "utt_id": files.map(lambda f: Path(f).stem),
            "file": files,
            "speaker": df[columns["speaker"]].astype(str),
            "attack": np.where(keys == "bonafide", "bonafide", ITW_SPOOF_ATTACK),
            "label": keys.map(LABELS).astype(int),
        }
    )


def _audio_info(path: str) -> tuple[float, int, int]:
    info = sf.info(path)
    return info.frames / info.samplerate, info.samplerate, info.frames


def add_audio_info(df: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Header-only read of duration / sample rate / frames (no full decode)."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        infos = list(ex.map(_audio_info, df["path"].tolist()))
    df = df.copy()
    df["duration_s"] = [i[0] for i in infos]
    df["sample_rate"] = [i[1] for i in infos]
    df["num_frames"] = [i[2] for i in infos]
    return df


def build_asv19_split(cfg, split: str) -> pd.DataFrame:
    p = cfg.paths
    proto = Path(p.asv19_protocols) / p.asv19_protocol_files[split]
    df = parse_asv19_protocol(proto)
    audio_dir = Path(p.asv19_root) / p.asv19_audio_dirs[split]
    df["path"] = [str(audio_dir / f"{u}{p.asv19_audio_ext}") for u in df["utt_id"]]
    df["split"] = split
    return df


def build_itw(cfg) -> pd.DataFrame:
    p = cfg.paths
    df = parse_itw_meta(p.itw_meta, p.itw_columns)
    df["path"] = [str(Path(p.itw_root) / f) for f in df.pop("file")]
    df["split"] = "itw"
    return df


def mark_seen(manifests: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """seen_attack = attack class appears in train (bonafide counts as seen)."""
    train_attacks = set(manifests["train"]["attack"])
    for df in manifests.values():
        df["seen_attack"] = df["attack"].isin(train_attacks)
    return manifests


def validate(manifests: dict[str, pd.DataFrame], target_sr: int) -> dict:
    """Fail loudly on broken paths/duplicates; report (do not fix) speaker overlap and SRs."""
    report: dict = {"splits": {}}
    for split, df in manifests.items():
        missing = [p for p in df["path"] if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} missing files, e.g. {missing[:3]}")
        dups = df["utt_id"][df["utt_id"].duplicated()].tolist()
        if dups:
            raise ValueError(f"{split}: {len(dups)} duplicate utt_id, e.g. {dups[:3]}")
        report["splits"][split] = {
            "n": int(len(df)),
            "n_bonafide": int((df["label"] == 0).sum()),
            "n_spoof": int((df["label"] == 1).sum()),
            "sample_rates": {str(k): int(v) for k, v in df["sample_rate"].value_counts().items()},
            "n_not_target_sr": int((df["sample_rate"] != target_sr).sum()),
            "n_zero_length": int((df["num_frames"] == 0).sum()),
        }
    spk = {s: set(df["speaker"]) for s, df in manifests.items()}
    report["speaker_overlap"] = {
        f"{a}-{b}": len(spk[a] & spk[b])
        for a, b in [("train", "dev"), ("train", "eval"), ("dev", "eval")]
        if a in spk and b in spk
    }
    return report


def stratified_subset(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Fixed-seed subset stratified by attack (keeps every attack class)."""
    if frac >= 1.0:
        return df
    if frac <= 0:
        raise ValueError("frac must be > 0")
    parts = [
        g.sample(n=max(1, int(round(len(g) * frac))), random_state=seed)
        for _, g in df.groupby("attack", sort=True)
    ]
    return pd.concat(parts).sort_index()


def write_manifests(manifests: dict[str, pd.DataFrame], out_dir: str | Path, root: str | Path) -> None:
    """Write one CSV per split; audio paths are stored relative to the project root."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, df in manifests.items():
        df = df[COLUMNS].copy()
        df["path"] = [Path(p).relative_to(root).as_posix() for p in df["path"]]
        df.to_csv(out / f"{split}.csv", index=False)
        log.info("wrote %s (%d rows)", out / f"{split}.csv", len(df))


def load_manifest(manifest_dir: str | Path, split: str, root: str | Path) -> pd.DataFrame:
    """Read a split's CSV and turn its relative audio paths back into absolute ones."""
    df = pd.read_csv(Path(manifest_dir) / f"{split}.csv", dtype={"utt_id": str, "speaker": str})
    df["path"] = [str(Path(root) / p) for p in df["path"]]
    return df
