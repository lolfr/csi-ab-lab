#!/usr/bin/env python3
"""resample.py — Étage B : grille uniforme @ FS_HZ, interp par sous-porteuse, masque qualité.

Clock = local_ts (génération ESP). Sélection des sous-porteuses actives (top-variance,
même logique que viewer.py : on jette les bins morts mean<2 = null/pilot/guard).
Masque qualité : marque les points de grille tombant dans un trou réel > GAP_MAX_MS
(les gels ~300 ms intrinsèques AP↔ESP, caractérisés sur le transport → interpoler à
travers fabrique du contenu lisse → variance sous-estimée).

Selftest : `python3 resample.py --selftest` (synthétique plat→gigote à trou connu).
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

import load as _load

FS_HZ = 20
GAP_MAX_MS = 100
DEAD_MEAN = 2.0          # bin mort (null/pilot/guard) si amplitude moyenne < ce seuil
RESAMPLE_VERSION = "B1"
CACHE_DIR = _load.CACHE_DIR


def active_subcarriers(A: np.ndarray, dead_mean: float = DEAD_MEAN) -> np.ndarray:
    """Indices des sous-porteuses utiles (amplitude moyenne > seuil) — ~52 sur 64.
    Même logique que viewer.py (jette les bins morts), pas de masque d'indices hardcodé."""
    return np.where(A.mean(axis=0) > dead_mean)[0]


def resample(load_result: dict, fs_hz: int = FS_HZ, gap_max_ms: float = GAP_MAX_MS,
             use_cache: bool = True) -> dict:
    path = load_result["path"]
    ckey = f"{os.path.basename(path)}_fs{fs_hz}_gap{int(gap_max_ms)}_{RESAMPLE_VERSION}"
    cpath = os.path.join(CACHE_DIR, ckey + ".rs.pkl")
    if use_cache and os.path.exists(cpath):
        with open(cpath, "rb") as f:
            return pickle.load(f)

    A = load_result["A"]
    lts = load_result["local_ts"]
    t = (lts - lts[0]) / 1e6                      # secondes depuis 0
    active = active_subcarriers(A)
    t_grid = np.arange(t[0], t[-1], 1.0 / fs_hz)

    G = np.empty((len(t_grid), len(active)), dtype=np.float64)
    for j, k in enumerate(active):
        G[:, j] = np.interp(t_grid, t, A[:, k])

    # masque qualité : pour chaque point de grille, taille de l'intervalle réel qui le contient
    idx = np.clip(np.searchsorted(t, t_grid, side="right"), 1, len(t) - 1)
    gap_ms = (t[idx] - t[idx - 1]) * 1000.0
    in_gap = gap_ms > gap_max_ms

    out = {"t_grid": t_grid, "G": G, "active": active, "in_gap": in_gap,
           "fs": fs_hz, "path": path,
           "frac_in_gap": float(in_gap.mean()) if len(in_gap) else 0.0}
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cpath, "wb") as f:
        pickle.dump(out, f)
    return out


def _selftest() -> int:
    import math
    # synthétique : 60s @ ~50Hz irrégulier, plat puis gigote, avec UN trou connu de 400ms
    N_SUB = 8
    t_real, A_rows = [], []
    tt = 0.0
    GAP_AT, GAP_LEN = 25.0, 0.40       # trou de 400ms à t=25s
    for _ in range(4000):
        dt = 0.02 + (0.01 if (int(tt * 7) % 3 == 0) else 0.0)
        tt += dt
        if GAP_AT <= tt < GAP_AT + GAP_LEN:
            continue                    # le trou : aucune frame générée
        if tt > 55:
            break
        walking = tt > 30
        row = []
        for k in range(N_SUB):
            base = 20 + k
            if walking:
                base += 6 * math.sin(2 * math.pi * 1.5 * tt + k)
            row.append(base)
        t_real.append(tt)
        A_rows.append(row)
    A = np.array(A_rows)
    lts = (np.array(t_real) * 1e6).astype(np.int64)
    lr = {"A": A, "local_ts": lts, "path": "/tmp/_synth_rs", "n_sub": N_SUB}
    r = resample(lr, use_cache=False)

    grid_uniform = np.allclose(np.diff(r["t_grid"]), 1.0 / FS_HZ, atol=1e-9)
    n_marked = int(r["in_gap"].sum())
    # les points marqués doivent tomber autour du trou connu (25.0–25.4s)
    marked_t = r["t_grid"][r["in_gap"]]
    marked_in_window = bool(np.all((marked_t >= GAP_AT - 0.1) & (marked_t <= GAP_AT + GAP_LEN + 0.1))) if n_marked else False
    n_active = len(r["active"])
    print("=== GATE B (resample) ===")
    print(f"grille uniforme @{FS_HZ}Hz={grid_uniform}  sous-porteuses actives={n_active}/{N_SUB}  "
          f"points marqués trou={n_marked} (tous dans la fenêtre {GAP_AT}-{GAP_AT+GAP_LEN}s={marked_in_window})")
    ok = grid_uniform and n_active == N_SUB and n_marked > 0 and marked_in_window
    print("✅ Gate B OK" if ok else "❌ Gate B FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    for p in sys.argv[1:]:
        r = resample(_load.load_bin(p))
        print(f"{p}: grille={len(r['t_grid'])} pts @ {r['fs']}Hz  actives={len(r['active'])}  "
              f"frac_in_gap={r['frac_in_gap']:.1%}")
