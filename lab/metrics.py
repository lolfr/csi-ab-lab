#!/usr/bin/env python3
"""metrics.py — Étage D : séparabilité figée AVANT de lancer (comme loss%/CV au transport).

d-prime : effet en largeurs de bruit.  AUC (ROC) : P(score_marche > score_vide), par les
rangs (Mann-Whitney, rangs moyens pour ex æquo — numpy only, pas de scipy).

Selftest : `python3 metrics.py --selftest`.
"""
from __future__ import annotations

import sys

import numpy as np


def d_prime(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    denom = np.sqrt((pos.var() + neg.var()) / 2.0)
    if denom == 0:
        return float("inf") if pos.mean() != neg.mean() else 0.0
    return float((pos.mean() - neg.mean()) / denom)


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Rangs 1..n avec moyenne pour les ex æquo (équivalent scipy rankdata 'average')."""
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a), float)
    sa = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0     # moyenne des rangs i+1..j+1
        i = j + 1
    return ranks


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC = P(score_pos > score_neg) via Mann-Whitney U."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return float("nan")
    ranks = _rankdata(np.concatenate([pos, neg]))
    u = ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0
    return float(u / (n_p * n_n))


def _selftest() -> int:
    rng = np.random.default_rng(0)
    neg = rng.normal(0, 1, 500)
    print("=== GATE D (metrics) ===")
    ok = True
    # séparation croissante -> d' et AUC croissants et cohérents
    for shift in (0.0, 1.0, 3.0):
        pos = rng.normal(shift, 1, 500)
        d = d_prime(pos, neg)
        a = auc(pos, neg)
        print(f"  shift={shift}:  d'={d:5.2f}  AUC={a:.3f}")
        if shift == 0.0:
            ok &= abs(a - 0.5) < 0.05 and abs(d) < 0.2
        if shift == 3.0:
            ok &= a > 0.95 and d > 2.5
    # AUC vs forme analytique pour gaussiennes : AUC = Φ(d'/√2) approx — cohérence de tendance
    # ex æquo : rangs moyens
    ties = _rankdata(np.array([5, 5, 5, 1]))
    ok &= np.allclose(ties, [3, 3, 3, 1])
    print(f"  ex-æquo rangs moyens OK={np.allclose(ties,[3,3,3,1])}")
    print("✅ Gate D OK" if ok else "❌ Gate D FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_selftest() if "--selftest" in sys.argv else 0)
