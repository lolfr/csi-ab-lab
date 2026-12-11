#!/usr/bin/env python3
"""features.py — Étage C : variantes raw / L0 / L1. L2 (ACP) et L3 (passe-bande) STUBÉS.

- raw : variance d'amplitude brute par fenêtre (= la référence, le 1,6× rendu propre).
- L0  : variance du résidu après baseline glissante (= cœur du détecteur embarqué des nœuds CSI).
- L1  : normalisation par paquet (mode commun) AVANT baseline, puis L0 (le levier).

Feature(fenêtre) = AGG_k( Var[signal_k] dans la fenêtre )  (AGG figé = "sum" au Gate 1).
Fenêtres recouvrantes. Fenêtre écartée si > WIN_GAP_MAX_FRAC de points dans un trou.

Selftest : `python3 features.py --selftest` (synthétique : feature(marche) > feature(vide)).
"""
from __future__ import annotations

import sys

import numpy as np

BASE_WIN_S = 3.0
FEAT_WIN_S = 2.0
FEAT_HOP_S = 0.5
WIN_GAP_MAX_FRAC = 0.20
AGG = "sum"


def _rolling_baseline(G: np.ndarray, win: int) -> np.ndarray:
    """Moyenne glissante centrée par colonne, bords répliqués (numpy only)."""
    if win <= 1:
        return G.copy()
    pad = win // 2
    Gp = np.pad(G, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(win) / win
    base = np.empty_like(G)
    n = G.shape[0]
    for j in range(G.shape[1]):
        base[:, j] = np.convolve(Gp[:, j], kernel, mode="valid")[:n]
    return base


def _windows(n: int, fs: int):
    w = int(round(FEAT_WIN_S * fs))
    hop = int(round(FEAT_HOP_S * fs))
    return [(s, s + w) for s in range(0, max(0, n - w + 1), hop)], w


def feature_series(G: np.ndarray, fs: int, variant: str, in_gap=None,
                   base_win_s: float = BASE_WIN_S):
    """Retourne (feats, n_kept, n_excl). variant ∈ {raw, L0, L1}."""
    if variant in ("L2", "L3"):
        raise NotImplementedError(f"{variant} parqué — hors scope Gate 1 (cf doc §7)")
    X = G.astype(np.float64)
    if variant == "L1":
        rowmean = X.mean(axis=1, keepdims=True)        # gain commun par paquet
        X = X / np.where(rowmean == 0, 1.0, rowmean)
    if variant in ("L0", "L1"):
        R = X - _rolling_baseline(X, int(round(base_win_s * fs)))
    elif variant == "raw":
        R = X                                          # variance d'amplitude brute
    else:
        raise ValueError(f"variante inconnue: {variant}")

    wins, _ = _windows(len(X), fs)
    feats, n_excl = [], 0
    for s, e in wins:
        if in_gap is not None and in_gap[s:e].mean() > WIN_GAP_MAX_FRAC:
            n_excl += 1
            continue
        var_per_sub = R[s:e].var(axis=0)
        feats.append(var_per_sub.sum() if AGG == "sum" else var_per_sub.mean())
    return np.asarray(feats), len(feats), n_excl


def feature_series_t(G, fs, variant, t_grid, in_gap=None, base_win_s=BASE_WIN_S):
    """Comme feature_series mais SANS exclusion : retourne (centers_s, feats, gap_fracs)
    pour chaque fenêtre. L'appelant segmente par temps + filtre par gap_frac.
    Sert aux sessions séquencées (vide→marche d'affilée) : baseline calculée en CONTINU
    sur toute la session, segmentation par bande de garde autour de la transition."""
    if variant in ("L2", "L3"):
        raise NotImplementedError(f"{variant} parqué — hors scope Gate 1 (cf doc §7)")
    X = G.astype(np.float64)
    if variant == "L1":
        rowmean = X.mean(axis=1, keepdims=True)
        X = X / np.where(rowmean == 0, 1.0, rowmean)
    if variant in ("L0", "L1"):
        R = X - _rolling_baseline(X, int(round(base_win_s * fs)))
    elif variant == "raw":
        R = X
    else:
        raise ValueError(f"variante inconnue: {variant}")
    wins, _ = _windows(len(X), fs)
    centers, feats, gfr = [], [], []
    for s, e in wins:
        centers.append(float(t_grid[s:e].mean()))
        gfr.append(float(in_gap[s:e].mean()) if in_gap is not None else 0.0)
        var_per_sub = R[s:e].var(axis=0)
        feats.append(var_per_sub.sum() if AGG == "sum" else var_per_sub.mean())
    return np.asarray(centers), np.asarray(feats), np.asarray(gfr)


def _selftest() -> int:
    import math
    fs = 20
    # synthétiques resamplés : vide (plat + bruit) et marche (oscillation cohérente)
    rng_state = [12345]

    def nz(scale):
        rng_state[0] = (rng_state[0] * 1103515245 + 12345) & 0x7FFFFFFF
        return (rng_state[0] / 0x7FFFFFFF - 0.5) * 2 * scale

    n, nsub = 30 * fs, 10
    vide = np.array([[20 + k + nz(0.8) for k in range(nsub)] for _ in range(n)])
    marche = np.array([[20 + k + 5 * math.sin(2 * math.pi * 1.5 * (i / fs) + k) + nz(0.8)
                        for k in range(nsub)] for i in range(n)])
    ok = True
    print("=== GATE C (features) ===")
    for variant in ("raw", "L0", "L1"):
        fv, kv, _ = feature_series(vide, fs, variant)
        fm, km, _ = feature_series(marche, fs, variant)
        finite = np.isfinite(fv).all() and np.isfinite(fm).all()
        sep = fm.mean() > fv.mean()
        ok &= finite and sep
        print(f"  {variant:4s}: feat(vide)={fv.mean():.2f}  feat(marche)={fm.mean():.2f}  "
              f"marche>vide={sep}  finite={finite}")
    # stubs L2/L3 doivent lever
    for st in ("L2", "L3"):
        try:
            feature_series(vide, fs, st)
            ok = False
            print(f"  {st}: ❌ n'a pas levé NotImplementedError")
        except NotImplementedError:
            print(f"  {st}: ✅ stub (NotImplementedError)")
    print("✅ Gate C OK" if ok else "❌ Gate C FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_selftest() if "--selftest" in sys.argv else 0)
