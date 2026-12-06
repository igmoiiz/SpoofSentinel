"""Load the exported model once and score audio bytes with sliding windows (ARCHITECTURE.md §6).

Same preprocessing as evaluation: decode → mono → 16 kHz → int16 precision → 4 s windows with a 2 s hop,
repeat-padding the last one. The clip score is the mean window P(spoof); score ≥ threshold
means spoof. The default threshold is the dev EER threshold of the exported run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from spoofsentinel.config import Cfg, read_resolved
from spoofsentinel.data.audio import decode_bytes, float_to_int16, int16_to_float, sliding_windows
from spoofsentinel.models.registry import build_model


class UndecodableAudio(ValueError):
    """The bytes are not audio that soundfile can read (HTTP 415)."""


class AudioTooLong(ValueError):
    """The audio is longer than api.max_seconds (HTTP 422)."""


class Detector:
    def __init__(self, model_dir: Path, settings: Cfg, device: str | None = None):
        self.cfg = read_resolved(model_dir / "config.resolved.yaml")
        self.settings = settings
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(self.cfg)
        state = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.threshold = json.loads((model_dir / "dev_threshold.json").read_text())["threshold"]
        card = model_dir / "model_card.json"
        self.card = json.loads(card.read_text()) if card.is_file() else {}

    def info(self) -> dict:
        return {
            "exp_id": self.cfg.exp_id,
            "model": self.cfg.model.name,
            "frontend": self.cfg.frontend.name,
            "threshold": self.threshold,
            "eer": self.card.get("eer", {}),
            "balanced_accuracy": self.card.get("balanced_accuracy", {}),
            "run": self.card.get("run"),
            "git_hash": self.card.get("git_hash"),
            "device": str(self.device),
        }

    @torch.no_grad()
    def predict(self, data: bytes, threshold: float | None = None) -> dict:
        t0 = time.perf_counter()
        d = self.cfg.data
        try:
            x = decode_bytes(data, d.sample_rate)
        except (sf.LibsndfileError, RuntimeError, TypeError) as e:
            raise UndecodableAudio(str(e)) from e
        if x.size == 0:
            raise UndecodableAudio("no audio samples")
        x = int16_to_float(float_to_int16(x))  # same 16-bit precision as the waveform cache (D-32)
        duration = len(x) / d.sample_rate
        if duration > self.settings.max_seconds:
            raise AudioTooLong(f"{duration:.1f} s > {self.settings.max_seconds} s")

        windows = torch.from_numpy(sliding_windows(x, d.max_len, self.settings.window_hop, d.pad_mode))
        scores = torch.cat([self.model.p_spoof(b.to(self.device))
                            for b in windows.split(self.settings.batch_size)]).cpu().numpy()
        p = float(np.mean(scores))
        thr = self.threshold if threshold is None else threshold
        return {
            "p_spoof": p,
            "label": "spoof" if p >= thr else "bonafide",
            "threshold": thr,
            "duration_s": round(duration, 3),
            "n_windows": len(scores),
            "window_scores": [round(float(s), 6) for s in scores],
            "latency_ms": round(1000 * (time.perf_counter() - t0), 1),
        }
