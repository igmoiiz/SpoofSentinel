"""Decode each split once into the int16 waveform cache (DATA.md §6.1, D-14).

Lossless for 16-bit sources already at the target rate (read directly as int16);
otherwise decode → mono → resample in float, then quantise to int16.
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import partial
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from tqdm import tqdm

from spoofsentinel.config import load_config
from spoofsentinel.data.audio import float_to_int16, resample, to_mono
from spoofsentinel.data.manifests import load_manifest
from spoofsentinel.data.wave_cache import write_cache

log = logging.getLogger("cache_waveforms")


def decode_int16(path: str, target_sr: int) -> np.ndarray:
    info = sf.info(path)
    if info.samplerate == target_sr and info.channels == 1 and info.subtype == "PCM_16":
        return sf.read(path, dtype="int16")[0]
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    return float_to_int16(resample(to_mono(x), sr, target_sr))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "eval", "itw"])
    ap.add_argument("--workers", type=int, default=None, help="default: data.num_workers")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.cfg)
    sr = cfg.data.sample_rate
    workers = args.workers or cfg.data.num_workers

    for split in args.splits:
        df = load_manifest(cfg.paths.manifests, split, cfg._meta.project_root)
        fn = partial(decode_int16, target_sr=sr)
        with Pool(workers) as pool:
            waves = pool.imap(fn, df["path"].tolist(), chunksize=32)  # ordered
            meta = write_cache(cfg.data.wave_cache, split, df, tqdm(waves, total=len(df), desc=split), sr)
        log.info("%s: %s", split, json.dumps(meta))


if __name__ == "__main__":
    main()
