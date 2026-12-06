"""Offline WavLM features for E20 (ARCHITECTURE.md M4), cached once so the head trains in minutes.

    python -m spoofsentinel.ssl_extract --cfg configs/experiments/E20.yaml [--splits train dev eval itw]

Per split, in cache/ssl/<model>/:
  <split>.npy      [N, layers, 2 * hidden] float16: mean and std over time of every hidden layer
  <split>.ids.csv  utt_id per row (manifest order)
Every utterance gets the deterministic test-time crop (the same 4 s the other models see) and no
augmentation. The encoder is frozen, in eval mode, fp32. A split is written to .tmp files and
renamed only when complete, so a power cut never leaves a half-written cache; finished splits
are skipped on the next run.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from spoofsentinel.config import load_config
from spoofsentinel.data.manifests import load_manifest

log = logging.getLogger("ssl_extract")


def ssl_cache_dir(cfg) -> Path:
    return Path(cfg.paths.cache) / "ssl" / cfg.ssl.model_id.replace("/", "__")


def pool(hidden_states) -> torch.Tensor:
    """Tuple of L tensors [B, T, H] → [B, L, 2H]: per-layer mean and std over time."""
    h = torch.stack(hidden_states, dim=1)  # [B, L, T, H]
    return torch.cat([h.mean(2), h.std(2, unbiased=False)], dim=-1)


def load_encoder(model_id: str, device):
    from transformers import AutoFeatureExtractor, AutoModel  # only needed here (E20)

    normalize = bool(getattr(AutoFeatureExtractor.from_pretrained(model_id), "do_normalize", False))
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, normalize


@torch.no_grad()
def extract_split(cfg, split: str, encoder, normalize: bool, device) -> Path:
    from spoofsentinel.train import make_loader  # late import: train imports the data modules

    out = ssl_cache_dir(cfg)
    npy, ids_csv = out / f"{split}.npy", out / f"{split}.ids.csv"
    if npy.is_file() and ids_csv.is_file():
        log.info("%s: already cached, skipping", split)
        return npy
    out.mkdir(parents=True, exist_ok=True)

    df = load_manifest(cfg.paths.manifests, split, cfg._meta.project_root)
    wave_cfg = copy.deepcopy(cfg)  # same config, but the loader reads audio, not features
    wave_cfg.data.source = cfg.ssl.audio_source
    loader = make_loader(df, wave_cfg, split, "test")
    shape = (len(df), cfg.ssl.layers, cfg.ssl.pooled_dim)
    tmp = out / f"{split}.npy.tmp"
    feats = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
    ids, i = [], 0
    for wav, _, utt in tqdm(loader, desc=f"wavlm {split}"):
        wav = wav.to(device)
        if normalize:  # what the model's own feature extractor does
            wav = (wav - wav.mean(1, keepdim=True)) / torch.sqrt(wav.var(1, keepdim=True) + 1e-7)
        hs = encoder(wav, output_hidden_states=True).hidden_states
        feats[i : i + len(wav)] = pool(hs).cpu().numpy().astype(np.float16)
        ids.extend(utt)
        i += len(wav)
    assert i == len(df) and ids == df["utt_id"].tolist(), "loader order changed"
    feats.flush()
    del feats
    pd.DataFrame({"utt_id": ids}).to_csv(out / f"{split}.ids.csv.tmp", index=False)
    os.replace(tmp, npy)
    os.replace(out / f"{split}.ids.csv.tmp", ids_csv)
    log.info("%s: %d utts → %s (%.2f GB)", split, len(df), npy, npy.stat().st_size / 2**30)
    return npy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "eval", "itw"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # Hugging Face Hub request lines
    cfg = load_config(args.cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, normalize = load_encoder(cfg.ssl.model_id, device)
    log.info("%s on %s, input normalisation %s", cfg.ssl.model_id, device, normalize)
    for split in args.splits:
        extract_split(cfg, split, encoder, normalize, device)


if __name__ == "__main__":
    main()
