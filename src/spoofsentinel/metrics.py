"""EER and threshold-based classification metrics (numpy only).

Convention: label 1 = spoof (positive), score = P(spoof); predict spoof iff score >= threshold.
"""

from __future__ import annotations

import numpy as np


def det_curve(scores, labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(thresholds, fnr, fpr) over every distinct score plus +inf.

    fnr = spoof predicted bonafide (score < thr) / n_spoof
    fpr = bonafide predicted spoof (score >= thr) / n_bonafide
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and labels must be 1-D and the same length")
    n_spoof = int(y.sum())
    n_bona = len(y) - n_spoof
    if n_spoof == 0 or n_bona == 0:
        raise ValueError("EER needs both classes")
    order = np.argsort(s, kind="mergesort")
    s, y = s[order], y[order]
    uniq, first = np.unique(s, return_index=True)
    cum_spoof = np.concatenate([[0], np.cumsum(y)])
    cum_bona = np.concatenate([[0], np.cumsum(1 - y)])
    thr = np.append(uniq, np.inf)
    below_spoof = np.append(cum_spoof[first], n_spoof)
    below_bona = np.append(cum_bona[first], n_bona)
    return thr, below_spoof / n_spoof, 1.0 - below_bona / n_bona


def compute_eer(scores, labels) -> tuple[float, float]:
    """Return (eer, threshold). EER is linearly interpolated at the FNR/FPR crossing;
    threshold is the candidate on the side of the crossing with the smaller |FNR - FPR|."""
    thr, fnr, fpr = det_curve(scores, labels)
    k = int(np.argmax(fnr >= fpr))  # first index where fnr catches up (fnr rises, fpr falls)
    if k == 0:
        return float((fnr[0] + fpr[0]) / 2), float(thr[0])
    d0 = fpr[k - 1] - fnr[k - 1]  # > 0
    d1 = fnr[k] - fpr[k]  # >= 0
    a = d0 / (d0 + d1)
    eer = fnr[k - 1] + a * (fnr[k] - fnr[k - 1])
    threshold = thr[k] if d1 <= d0 else thr[k - 1]
    return float(eer), float(threshold)


def confusion(scores, labels, threshold: float) -> np.ndarray:
    """[[TN, FP], [FN, TP]] with spoof as the positive class."""
    y = np.asarray(labels, dtype=np.int64)
    p = (np.asarray(scores, dtype=np.float64) >= threshold).astype(np.int64)
    return np.array(
        [[np.sum((y == 0) & (p == 0)), np.sum((y == 0) & (p == 1))],
         [np.sum((y == 1) & (p == 0)), np.sum((y == 1) & (p == 1))]]
    )


def classification_metrics(scores, labels, threshold: float) -> dict:
    (tn, fp), (fn, tp) = confusion(scores, labels, threshold)
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / n),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "balanced_accuracy": float((rec + spec) / 2),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def per_attack_eer(scores, labels, attacks) -> dict[str, float]:
    """Each attack's spoofs vs all bonafide."""
    s = np.asarray(scores)
    y = np.asarray(labels)
    a = np.asarray(attacks)
    bona = y == 0
    out = {}
    for att in sorted(set(a[y == 1])):
        m = bona | (a == att)
        out[str(att)] = compute_eer(s[m], y[m])[0]
    return out
