#!/usr/bin/env python3
"""gate1_seq.py — Gate 1 sur une session SÉQUENCÉE (vide→marche d'affilée, time-matched).

Une seule capture continue : vide pendant [0, ENTRY], marche après. Élimine la dérive
inter-classes (les deux classes voient le MÊME instant du monde). Baseline calculée en
continu ; segmentation par bande de garde GUARD autour de la transition.

Usage : python3 gate1_seq.py <session.bin> <entry_s> [guard_s]
"""
from __future__ import annotations

import sys

import numpy as np

import load
import resample
import features
import metrics


def main(path: str, entry_s: float, guard_s: float = 10.0) -> int:
    r = resample.resample(load.load_bin(path))
    t_end = float(r["t_grid"][-1])
    vide_lo, vide_hi = 5.0, entry_s - guard_s
    marche_lo, marche_hi = entry_s + guard_s, t_end - 5.0

    print("=" * 64)
    print("🔒 GATE 1 (séquencé, time-matched) — vide/marche, amplitude seule")
    print("=" * 64)
    print(f"session : {path.split('/')[-1]}  ({t_end:.0f}s, entrée≈{entry_s:.0f}s, garde±{guard_s:.0f}s)")
    print(f"  vide   = [{vide_lo:.0f}, {vide_hi:.0f}]s   marche = [{marche_lo:.0f}, {marche_hi:.0f}]s")
    print(f"FS={r['fs']}Hz base={features.BASE_WIN_S}s feat={features.FEAT_WIN_S}s "
          f"hop={features.FEAT_HOP_S}s agg={features.AGG} actives={len(r['active'])} "
          f"trous_interp={r['frac_in_gap']:.1%}")

    rows = []
    nv = nm = None
    for variant in ("raw", "L0", "L1"):
        c, f, gf = features.feature_series_t(r["G"], r["fs"], variant, r["t_grid"], r["in_gap"])
        keep = gf <= features.WIN_GAP_MAX_FRAC
        vmask = keep & (c >= vide_lo) & (c <= vide_hi)
        mmask = keep & (c >= marche_lo) & (c <= marche_hi)
        fv, fm = f[vmask], f[mmask]
        rows.append((variant, metrics.d_prime(fm, fv), metrics.auc(fm, fv)))
        nv, nm = int(vmask.sum()), int(mmask.sum())

    print(f"fenêtres : vide={nv}  marche={nm}  (hors bande de garde + trous écartés)")
    print()
    print("variante │ d-prime │   AUC   │ lecture")
    print("─────────┼─────────┼─────────┼────────────────────────────")
    notes = {"raw": "référence", "L0": "baseline (cœur du détecteur embarqué)", "L1": "+ norm. paquet"}
    for v, d, a in rows:
        print(f"{v:8s} │ {d:7.2f} │ {a:7.3f} │ {notes[v]}")
    print()
    print("Repères : d'≈2 correct ≈3 net │ AUC 0.85-0.95 utilisable >0.95 franc")
    print("─" * 64)
    print("🔒 STOP — Gate 1 atteint (time-matched). Δ(raw→L0)=baseline, Δ(L0→L1)=norm paquet.")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if len(args) < 2:
        print("usage: gate1_seq.py <session.bin> <entry_s> [guard_s]")
        sys.exit(2)
    p = args[0]
    entry = float(args[1])
    guard = float(args[2]) if len(args) > 2 else 10.0
    sys.exit(main(p, entry, guard))
