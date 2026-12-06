"""Training loop: train on `train`, select on `dev` EER, save everything needed to reproduce.

    python -m spoofsentinel.train --cfg configs/experiments/E01.yaml [--override configs/smoke.yaml]
    python -m spoofsentinel.train --resume runs/<run_id>     # continue after a crash or power cut

Outputs go to runs/<exp_id>_<model>_<frontend>_<YYYYmmdd-HHMM>/ (ARCHITECTURE.md §4).
Only dev is used here; eval and In-the-Wild are never touched (CLAUDE.md rule 5).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from spoofsentinel.config import load_config, save_config
from spoofsentinel.data.dataset import SpoofDataset, SSLFeatureDataset
from spoofsentinel.data.manifests import load_manifest, stratified_subset
from spoofsentinel.data.sampler import balanced_sampler, class_weights
from spoofsentinel.metrics import compute_eer
from spoofsentinel.models.registry import build_model, count_params
from spoofsentinel.seed import set_seed, worker_init_fn

log = logging.getLogger("train")
ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- run folder


def make_run_dir(cfg) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run = Path(cfg.paths.runs) / f"{cfg.exp_id}_{cfg.model.name}_{cfg.frontend.name}_{stamp}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def save_provenance(run: Path, cfg) -> None:
    """Resolved config, git commit (+ -dirty) and pip freeze next to the checkpoints."""
    save_config(cfg, run / "config.resolved.yaml")
    dirty = "-dirty" if _git("status", "--porcelain") else ""
    (run / "git_hash.txt").write_text(_git("rev-parse", "HEAD") + dirty + "\n", encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (run / "pip_freeze.txt").write_text(freeze.stdout, encoding="utf-8")


def save_atomic(obj, path: Path) -> None:
    """torch.save to a temp file, fsync, then rename: a power cut leaves the old file intact (D-33)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- data


def make_loader(df, cfg, split: str, role: str, sampler=None) -> DataLoader:
    d = cfg.data
    train = role == "train"
    if d.source == "ssl_cache":  # E20: features cached by spoofsentinel.ssl_extract
        from spoofsentinel.ssl_extract import ssl_cache_dir

        dataset = SSLFeatureDataset(df, ssl_cache_dir(cfg), split)
    else:
        dataset = SpoofDataset(df, cfg, split, role)
    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size if train else cfg.eval.batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=d.num_workers,
        pin_memory=d.pin_memory,
        persistent_workers=d.num_workers > 0,
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(cfg.seed),
        drop_last=train,
    )


# ---------------------------------------------------------------- optimisation


def build_optimizer(model: nn.Module, o) -> torch.optim.Optimizer:
    params = model.parameters()
    if o.name == "adam":  # decoupled decay (AdamW) whenever weight_decay > 0, per ARCHITECTURE.md §4
        cls = torch.optim.AdamW if o.weight_decay > 0 else torch.optim.Adam
        return cls(params, lr=o.lr, betas=tuple(o.betas), weight_decay=o.weight_decay)
    if o.name == "adamw":
        return torch.optim.AdamW(params, lr=o.lr, betas=tuple(o.betas), weight_decay=o.weight_decay)
    if o.name == "sgd":
        return torch.optim.SGD(params, lr=o.lr, momentum=o.momentum, weight_decay=o.weight_decay)
    raise KeyError(f"unknown optimizer {o.name!r}")


def build_scheduler(opt, s, steps_per_epoch: int, epochs: int):
    """Per-step LR multiplier: linear warmup, then cosine decay to 0 (or constant)."""
    warm = s.warmup_epochs * steps_per_epoch
    total = max(1, epochs * steps_per_epoch)

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        if s.name == "constant":
            return 1.0
        if s.name == "cosine":
            return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        raise KeyError(f"unknown scheduler {s.name!r}")

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


# ---------------------------------------------------------------- loops


def train_epoch(model, loader, loss_fn, opt, sched, device, grad_clip) -> tuple[float, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y, _ in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def score(model, loader, device) -> dict:
    """Scores (P(spoof)) and unweighted CE loss over a whole split. Shared with evaluate.py."""
    model.eval()
    ids, labels, scores, loss_sum = [], [], [], 0.0
    for x, y, utt in tqdm(loader, desc="score", leave=False):
        logits = model(x.to(device, non_blocking=True))
        y_dev = y.to(device)
        loss_sum += nn.functional.cross_entropy(logits, y_dev, reduction="sum").item()
        scores.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
        ids.extend(utt)
    labels_np, scores_np = np.concatenate(labels), np.concatenate(scores)
    return {"utt_id": ids, "label": labels_np, "score": scores_np, "loss": loss_sum / len(labels_np)}


# ---------------------------------------------------------------- main


def train(cfg, run: Path | None = None) -> Path:
    """Train a new run, or continue `run` from its last.pt (same config, same run folder).

    A resumed run restores model, optimizer, scheduler and early-stopping state, but not the
    RNG or data-loader position, so it is not bit-identical to an uninterrupted run (D-31).
    """
    set_seed(cfg.seed, cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resume = run is not None
    if not resume:
        run = make_run_dir(cfg)
        save_provenance(run, cfg)
    log.info("run dir: %s (device %s%s)", run, device, ", resuming" if resume else "")

    root = cfg._meta.project_root
    tr = load_manifest(cfg.paths.manifests, "train", root)
    tr = stratified_subset(tr, cfg.data.train_subset_frac, cfg.seed).reset_index(drop=True)
    dv = load_manifest(cfg.paths.manifests, "dev", root)
    sampler = balanced_sampler(tr.label, cfg.seed) if cfg.sampler == "balanced" else None
    train_dl = make_loader(tr, cfg, "train", "train", sampler)
    dev_dl = make_loader(dv, cfg, "dev", "test")
    log.info("train %d utts (frac %.3f), dev %d utts", len(tr), cfg.data.train_subset_frac, len(dv))

    model = build_model(cfg).to(device)
    n_params = count_params(model)
    (run / "params.json").write_text(json.dumps(
        {"n_params": n_params, "size_mb": round(n_params * 4 / 2**20, 3)}, indent=2))
    weight = class_weights(tr.label).to(device) if cfg.loss.class_weights == "auto" else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = build_optimizer(model, cfg.optim)
    t = cfg.train
    sched = build_scheduler(opt, cfg.sched, len(train_dl), t.max_epochs)

    start, best_eer, best_epoch, bad, rows = 1, float("inf"), -1, 0, []
    if resume:
        ck = torch.load(run / "last.pt", map_location=device, weights_only=True)
        if ck.get("done"):
            log.info("training already finished at epoch %d", ck["epoch"])
            return run
        if "opt" not in ck:
            raise ValueError(f"{run / 'last.pt'} predates resume support; start a new run")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best_eer, best_epoch, bad = ck["epoch"] + 1, ck["best_eer"], ck["best_epoch"], ck["bad"]
        with open(run / "log.csv", newline="", encoding="utf-8") as f:
            rows = [r for r in list(csv.reader(f))[1:] if int(r[0]) < start]
        with open(run / "resumed.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} epoch {start} git {_git('rev-parse', 'HEAD')}\n")

    state = {}
    with open(run / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "dev_loss", "dev_eer", "dev_acc", "lr", "train_s", "dev_s"])
        w.writerows(rows)
        for epoch in range(start, t.max_epochs + 1):
            t0 = time.time()
            lr = opt.param_groups[0]["lr"]
            tr_loss, tr_acc = train_epoch(model, train_dl, loss_fn, opt, sched, device, t.grad_clip)
            t1 = time.time()
            dev = score(model, dev_dl, device)
            eer, thr = compute_eer(dev["score"], dev["label"])
            dev_acc = float(((dev["score"] >= thr) == dev["label"]).mean())
            train_s, dev_s = t1 - t0, time.time() - t1
            w.writerow([epoch, f"{tr_loss:.5f}", f"{tr_acc:.5f}", f"{dev['loss']:.5f}",
                        f"{eer:.5f}", f"{dev_acc:.5f}", f"{lr:.3e}", f"{train_s:.1f}", f"{dev_s:.1f}"])
            f.flush()
            log.info("epoch %d  train_loss %.4f  dev_loss %.4f  dev_EER %.2f%%  train %.0fs  dev %.0fs",
                     epoch, tr_loss, dev["loss"], 100 * eer, train_s, dev_s)

            weights = {"model": model.state_dict(), "epoch": epoch, "dev_eer": eer}
            if eer < best_eer:
                best_eer, best_epoch, bad = eer, epoch, 0
                save_atomic(weights, run / "best.pt")
                (run / "dev_threshold.json").write_text(json.dumps(
                    {"threshold": thr, "dev_eer": eer, "epoch": epoch}, indent=2))
            else:
                bad += 1
            state = {**weights, "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "best_eer": best_eer, "best_epoch": best_epoch, "bad": bad}
            save_atomic(state, run / "last.pt")
            if t.early_stop_patience and bad >= t.early_stop_patience:
                log.info("early stop: no dev EER improvement for %d epochs", bad)
                break
    save_atomic({**state, "done": True}, run / "last.pt")
    log.info("best dev EER %.2f%% at epoch %d", 100 * best_eer, best_epoch)
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cfg")
    src.add_argument("--resume", type=Path, help="run folder to continue from its last.pt")
    ap.add_argument("--override", nargs="*", default=[], help="extra yaml files merged on top (new runs only)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.resume:
        train(load_config(args.resume / "config.resolved.yaml"), args.resume)
    else:
        train(load_config(args.cfg, args.override))


if __name__ == "__main__":
    main()
