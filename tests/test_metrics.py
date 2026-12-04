import numpy as np
import pytest

from spoofsentinel.metrics import classification_metrics, compute_eer, per_attack_eer


def test_eer_perfect_separation():
    eer, thr = compute_eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert eer == 0.0
    assert 0.2 < thr <= 0.8


def test_eer_known_value():
    # bonafide 0,1,2,3; spoof 2.5,4,5,6 → at thr=3: FPR=1/4 (bona 3), FNR=1/4 (spoof 2.5)
    eer, thr = compute_eer([0, 1, 2, 3, 2.5, 4, 5, 6], [0, 0, 0, 0, 1, 1, 1, 1])
    assert eer == pytest.approx(0.25)
    assert thr == 3


def test_eer_inverted_scores_is_one():
    eer, _ = compute_eer([0.9, 0.8, 0.1, 0.2], [0, 0, 1, 1])
    assert eer == pytest.approx(1.0)


def test_eer_random_scores_near_half_and_matches_bruteforce():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    s = rng.normal(size=4000) + 0.8 * y
    eer, thr = compute_eer(s, y)
    # brute force: min over thresholds of max(FNR, FPR) brackets the EER from above
    ts = np.unique(s)
    fnr = np.array([np.mean(s[y == 1] < t) for t in ts])
    fpr = np.array([np.mean(s[y == 0] >= t) for t in ts])
    i = np.argmin(np.abs(fnr - fpr))
    assert abs(eer - (fnr[i] + fpr[i]) / 2) < 2e-3
    assert 0.25 < eer < 0.4


def test_eer_needs_both_classes():
    with pytest.raises(ValueError):
        compute_eer([0.1, 0.2], [1, 1])


def test_classification_metrics():
    m = classification_metrics([0.1, 0.6, 0.4, 0.9], [0, 0, 1, 1], threshold=0.5)
    assert m["confusion"] == [[1, 1], [1, 1]]
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["f1"] == 0.5 and m["balanced_accuracy"] == 0.5


def test_per_attack_eer():
    s = [0.1, 0.2, 0.9, 0.15]
    y = [0, 0, 1, 1]
    a = ["bonafide", "bonafide", "A01", "A02"]
    out = per_attack_eer(s, y, a)
    assert out["A01"] == 0.0 and out["A02"] == pytest.approx(0.5)
