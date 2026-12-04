"""int16 memmap waveform cache (DATA.md §6.1, D-14).

Per split:
  <split>.int16.bin   all utterances concatenated (16 kHz mono int16)
  <split>.index.csv   utt_id, offset, length  (manifest order)
  <split>.meta.json   manifest hash, sample rate, total samples
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def manifest_hash(df: pd.DataFrame) -> str:
    """Hash of the identity columns, so a rebuilt-but-identical manifest still matches."""
    key = "\n".join(df["utt_id"].astype(str) + "\t" + df["path"].astype(str))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def cache_paths(cache_dir: str | Path, split: str) -> dict[str, Path]:
    d = Path(cache_dir)
    return {
        "bin": d / f"{split}.int16.bin",
        "index": d / f"{split}.index.csv",
        "meta": d / f"{split}.meta.json",
    }


def write_cache(
    cache_dir: str | Path, split: str, df: pd.DataFrame, waves, sample_rate: int
) -> dict:
    """Write an iterable of int16 arrays (same order as df) to the cache."""
    paths = cache_paths(cache_dir, split)
    paths["bin"].parent.mkdir(parents=True, exist_ok=True)
    tmp = paths["bin"].with_suffix(".tmp")
    offsets, lengths, off = [], [], 0
    with open(tmp, "wb") as f:
        for w in waves:
            w = np.ascontiguousarray(w, dtype=np.int16)
            f.write(w.tobytes())
            offsets.append(off)
            lengths.append(len(w))
            off += len(w)
    if len(offsets) != len(df):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{split}: got {len(offsets)} waves for {len(df)} manifest rows")
    tmp.replace(paths["bin"])
    pd.DataFrame({"utt_id": df["utt_id"].values, "offset": offsets, "length": lengths}).to_csv(
        paths["index"], index=False
    )
    meta = {
        "split": split,
        "manifest_hash": manifest_hash(df),
        "sample_rate": sample_rate,
        "n_utts": len(df),
        "total_samples": off,
        "size_bytes": off * 2,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class WaveCache:
    """Read-only access to one split's cache; refuses one that lacks any of the requested utterances."""

    def __init__(self, cache_dir: str | Path, split: str, df: pd.DataFrame, sample_rate: int):
        paths = cache_paths(cache_dir, split)
        if not paths["meta"].is_file():
            raise FileNotFoundError(
                f"no waveform cache for '{split}' in {cache_dir}; run scripts/cache_waveforms.py"
            )
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        if meta["sample_rate"] != sample_rate:
            raise ValueError(f"{split}: cache sr {meta['sample_rate']} != {sample_rate}")
        index = pd.read_csv(paths["index"], dtype={"utt_id": str})
        self._pos = dict(zip(index["utt_id"], zip(index["offset"], index["length"])))
        # A subset of the split (train_subset_frac) is fine; an utterance the cache lacks is not.
        missing = [u for u in df["utt_id"] if u not in self._pos]
        if missing:
            raise ValueError(f"{split}: {len(missing)} utterances not in the cache "
                             f"(e.g. {missing[:3]}); rebuild it with scripts/cache_waveforms.py")
        self._bin_path = paths["bin"]
        self._data: np.memmap | None = None  # opened lazily (per DataLoader worker)

    def get(self, utt_id: str) -> np.ndarray:
        if self._data is None:
            self._data = np.memmap(self._bin_path, dtype=np.int16, mode="r")
        off, n = self._pos[utt_id]
        return np.asarray(self._data[off : off + n])

    def __getstate__(self):  # memmaps are not pickled to workers; reopen there
        state = self.__dict__.copy()
        state["_data"] = None
        return state
