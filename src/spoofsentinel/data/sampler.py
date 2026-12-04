"""Class-balanced sampling and inverse-frequency class weights (DATA.md §7)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def class_weights(labels, n_classes: int = 2) -> torch.Tensor:
    """Inverse-frequency ("balanced") weights N / (K * n_c) from the train labels.

    Each class then contributes equally to the loss, and the per-sample weights sum to N,
    so the loss scale matches unweighted cross-entropy.
    """
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=n_classes).astype(float)
    if (counts == 0).any():
        raise ValueError(f"empty class in labels: counts={counts.tolist()}")
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


def balanced_sampler(labels, seed: int) -> WeightedRandomSampler:
    """~50/50 batches; one epoch = len(labels) draws with replacement."""
    labels = np.asarray(labels, dtype=int)
    per_class = 1.0 / np.bincount(labels)
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.as_tensor(per_class[labels], dtype=torch.double), len(labels), generator=g
    )
