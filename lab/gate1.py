#!/usr/bin/env python3
"""gate1.py — 🔒 LE POINT D'ARRÊT.

Charge vide + marche -> resample + masque qualité -> calcule raw / L0 / L1 ->
score d'/AUC -> imprime le tableau -> S'ARRÊTE. Pas de L2/L3, pas de 3e classe.
La branche suivante est une DÉCISION HUMAINE prise en lisant les chiffres (cf doc §9).

Usage : python3 gate1.py <vide.bin> <marche.bin>
        (défaut = sessions salon_vide / salon_marche dans $CSI_SESSIONS_DIR)
"""
from __future__ import annotations

import sys

import load
import resample
import features
import metrics

import os
_SESSIONS = os.environ.get("CSI_SESSIONS_DIR",
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sessions"))
DEFAULT_VIDE = os.path.join(_SESSIONS, "salon_vide.bin")
DEFAULT_MARCHE = os.path.join(_SESSIONS, "salon_marche.bin")


def main(vide_path: str, marche_path: str) -> int:
    lv = load.load_bin(vide_path)
    lm = load.load_bin(marche_path)
    rv = resample.resample(lv)
    rm = resample.resample(lm)

    dur_v = (lv["local_ts"][-1] - lv["local_ts"][0]) / 1e6
    dur_m = (lm["local_ts"][-1] - lm["local_ts"][0]) / 1e6

    print("=" * 64)
    print("🔒 GATE 1 — détecteur vide/marche (amplitude seule)")
    print("=" * 64)
    print(f"session vide   : {vide_path.split('/')[-1]:28s} {lv['n_frames']} frames, {dur_v:.0f}s")
    print(f"session marche : {marche_path.split('/')[-1]:28s} {lm['n_frames']} frames, {dur_m:.0f}s")
    print(f"FS={rv['fs']}Hz  base={features.BASE_WIN_S}s  feat={features.FEAT_WIN_S}s  "
          f"hop={features.FEAT_HOP_S}s  agg={features.AGG}  "
          f"sous-porteuses actives={len(rv['active'])} (vide)/{len(rm['active'])} (marche)")
    print(f"trous interpolés : vide {rv['frac_in_gap']:.1%}  marche {rm['frac_in_gap']:.1%} "
          f"(GAP_MAX={resample.GAP_MAX_MS}ms, win écartée si >{int(features.WIN_GAP_MAX_FRAC*100)}%)")
    print()

    rows = []
    win_counts = None
    for variant in ("raw", "L0", "L1"):
        fv, kv, xv = features.feature_series(rv["G"], rv["fs"], variant, in_gap=rv["in_gap"])
        fm, km, xm = features.feature_series(rm["G"], rm["fs"], variant, in_gap=rm["in_gap"])
        d = metrics.d_prime(fm, fv)
        a = metrics.auc(fm, fv)
        rows.append((variant, d, a))
        win_counts = (kv, xv, km, xm)  # identique entre variantes (même masque)

    kv, xv, km, xm = win_counts
    print(f"fenêtres retenues : vide={kv} (écartées trou={xv})  marche={km} (écartées trou={xm})")
    print()
    print("variante │ d-prime │   AUC   │ lecture")
    print("─────────┼─────────┼─────────┼" + "─" * 28)
    notes = {"raw": "référence (≈ le 1,6×)", "L0": "baseline seule (cœur du détecteur embarqué)",
             "L1": "+ normalisation paquet"}
    for variant, d, a in rows:
        print(f"{variant:8s} │ {d:7.2f} │ {a:7.3f} │ {notes[variant]}")
    print()
    print("Repères : d'≈1 chevauche · ≈2 correct · ≈3 net │ AUC 0.5 hasard · "
          "0.7-0.8 faible réel · 0.85-0.95 utilisable · >0.95 franc")
    print("─" * 64)
    print("🔒 STOP — Gate 1 atteint. Branche = décision humaine (lire les Δd'/ΔAUC, cf doc §9).")
    print("   raw→L0 = ce qu'apporte la baseline ; L0→L1 = ce qu'apporte la normalisation paquet.")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    v = args[0] if len(args) > 0 else DEFAULT_VIDE
    m = args[1] if len(args) > 1 else DEFAULT_MARCHE
    sys.exit(main(v, m))
