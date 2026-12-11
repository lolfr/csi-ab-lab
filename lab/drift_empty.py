#!/usr/bin/env python3
"""drift_empty.py — Carte de dérive du PLANCHER VIDE (campagne stabilité, variante vide-pur).

Laurent a capturé le salon VIDE à plusieurs moments (matin/midi/soir) sur plusieurs jours,
sans phase de marche. C'est la sonde de dérive la plus pure du doc (§3 / Artefact 2) :
« le plancher vide à travers les sessions est ta mesure de dérive sans confondeur de
comportement ». Ce script consomme directement ces captures `salon_vide_*` (que campaign.py
ne sait pas lire : mauvais noms + il attend une transition marche).

Réutilise le pipeline ACQUIS (load→resample→features), AUCUN nouveau signal, AUCUN z-score
par session (doc §4 : c'est la dérive ABSOLUE qu'on mesure). Fenêtres NON recouvrantes
(N honnête, doc §8/§9).

Produit :
  1. Carte de dérive : par session ordonnée dans le temps, médiane + IQR du plancher vide,
     pour raw / L0 / L1. (= prolongement du 92→126 du Gate 1, sans confondeur de marche.)
  2. Synthèse de dérive : amplitude (max/min, +%) et CV des médianes par variante.
  3. Test caché L1 (doc §7) : L1 aplatit-il le plancher entre sessions (CV_L1 << CV_raw =
     dérive mode-commun/AGC → L1 paie) ou L1≈raw (dérive fréquence-sélective → baseline adapt.) ?
  4. Impact opérationnel : seuil θ FIGÉ appris sur le détecteur Gate-1 (salon_seq, vide→marche),
     appliqué tel quel à chaque plancher vide → spécificité = % de vide bien appelé vide.
     1−spéc = taux de faux « marche » dû à la seule dérive (la pièce vide qui « bouge »).

Usage : python3 drift_empty.py        (scanne $CSI_SESSIONS_DIR/salon_vide*.json, défaut ../sessions)
        python3 drift_empty.py --json results_drift.json   (+ dump JSON)
"""
from __future__ import annotations

import glob
import json
import os
import sys
from datetime import datetime

import numpy as np

import features
# Doc §9 : seul paramètre changé = fenêtres NON recouvrantes (N honnête).
features.FEAT_HOP_S = features.FEAT_WIN_S

import load
import resample
import stability

SESSIONS_DIR = os.environ.get("CSI_SESSIONS_DIR",
                              os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sessions"))
VARIANTS = ("raw", "L0", "L1")
EDGE_S = 5.0          # marge bord (warmup baseline glissante) écartée des deux côtés
MIN_DUR_S = 30.0      # session plus courte = faux départ (ex: midi_1, 11 s) → écartée
SEQ_FILE = "salon_seq.bin"   # session Gate-1 vide→marche pour le seuil figé
SEQ_ENTRY_S = 65.0           # transition protocole (vide[5,55]→marche[75,135])
SEQ_GUARD_S = 10.0


def _slot(dt: datetime) -> str:
    h = dt.hour
    if h < 12:
        return "matin"
    if h < 18:
        return "midi"
    return "soir"


def empty_floor(r: dict, variant: str) -> np.ndarray:
    """Nuage de feature-fenêtres du plancher vide sur toute la session (bords écartés,
    fenêtres dans un trou écartées). Aucun recalcul de signal, aucun z-score."""
    t_end = float(r["t_grid"][-1])
    c, f, gf = features.feature_series_t(r["G"], r["fs"], variant, r["t_grid"], r["in_gap"])
    keep = (gf <= features.WIN_GAP_MAX_FRAC) & (c >= EDGE_S) & (c <= t_end - EDGE_S)
    return f[keep]


def learn_seq_thresholds() -> dict | None:
    """Seuil de Young^WYouden θ par variante depuis la session Gate-1 vide→marche.
    Retourne {variant: {theta, auc, n_vide, n_marche}} ou None si la session manque."""
    p = os.path.join(SESSIONS_DIR, SEQ_FILE)
    if not os.path.exists(p):
        return None
    r = resample.resample(load.load_bin(p))
    t_end = float(r["t_grid"][-1])
    vlo, vhi = EDGE_S, SEQ_ENTRY_S - SEQ_GUARD_S
    mlo, mhi = SEQ_ENTRY_S + SEQ_GUARD_S, t_end - EDGE_S
    out = {}
    for v in VARIANTS:
        c, f, gf = features.feature_series_t(r["G"], r["fs"], v, r["t_grid"], r["in_gap"])
        keep = gf <= features.WIN_GAP_MAX_FRAC
        fv = f[keep & (c >= vlo) & (c <= vhi)]
        fm = f[keep & (c >= mlo) & (c <= mhi)]
        th, j, sens, spec = stability.youden_threshold(fm, fv)
        out[v] = {"theta": th, "auc": stability.clean_auc(fm, fv),
                  "n_vide": int(len(fv)), "n_marche": int(len(fm))}
    return out


def run(dump_json: str | None = None) -> int:
    metas = []
    for jp in sorted(glob.glob(os.path.join(SESSIONS_DIR, "salon_vide*.json"))):
        with open(jp) as fh:
            sc = json.load(fh)
        binp = os.path.join(SESSIONS_DIR, sc.get("bin", ""))
        if not os.path.exists(binp):
            continue
        metas.append({"name": sc["session"], "bin": binp,
                      "started_at": float(sc.get("started_at", 0.0)),
                      "duration_s": float(sc.get("duration_s", 0.0))})
    metas.sort(key=lambda m: m["started_at"])

    used, skipped = [], []
    for m in metas:
        (skipped if m["duration_s"] < MIN_DUR_S else used).append(m)

    print("=" * 78)
    print("CARTE DE DÉRIVE DU PLANCHER VIDE — salon vide à plusieurs moments (sonde pure)")
    print("=" * 78)
    print(f"dossier : {SESSIONS_DIR}")
    print(f"sessions retenues : {len(used)}   (durée ≥ {MIN_DUR_S:.0f}s)   "
          f"fenêtres NON recouvrantes (fen={features.FEAT_WIN_S}s, hop={features.FEAT_HOP_S}s)")
    for m in skipped:
        dt = datetime.fromtimestamp(m["started_at"])
        print(f"  ⚠️ écartée (faux départ {m['duration_s']:.0f}s) : {m['name']} "
              f"[{dt:%d/%m %H:%M}]")
    if len(used) < 2:
        print("\n⏸  < 2 sessions exploitables — rien à comparer.")
        return 0

    # Charge + features pour chaque session retenue
    rows = []   # par session : meta + {variant: floor array}
    for m in used:
        r = resample.resample(load.load_bin(m["bin"]))
        dt = datetime.fromtimestamp(m["started_at"])
        rows.append({"meta": m, "dt": dt, "slot": _slot(dt),
                     "n_active": int(len(r["active"])),
                     "floors": {v: empty_floor(r, v) for v in VARIANTS}})

    # ── Artefact : carte de dérive (médiane [IQR]) par variante ───────────────────
    medians = {v: [] for v in VARIANTS}
    for v in VARIANTS:
        print("\n" + "-" * 78)
        print(f"PLANCHER VIDE — variante {v}   (médiane [Q1–Q3] du nuage de variance, unités absolues)")
        print("-" * 78)
        print("  session                 jour/heure  créneau  n_win nact │   médiane [   Q1 –   Q3 ]")
        print("  " + "─" * 74)
        for row in rows:
            f = row["floors"][v]
            med, q1, q3 = np.median(f), np.percentile(f, 25), np.percentile(f, 75)
            medians[v].append(med)
            print(f"  {row['meta']['name']:22s} {row['dt']:%d/%m %H:%M}  {row['slot']:6s} "
                  f"{len(f):5d} {row['n_active']:4d} │ {med:9.1f} [{q1:8.1f}–{q3:8.1f}]")

    # ── Synthèse de dérive + test L1 ──────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("SYNTHÈSE DE DÉRIVE (sur les médianes de plancher par session)")
    print("=" * 78)
    print("variante │   min    │   max    │ max/min │  CV méd. │ lecture")
    print("─" * 78)
    cvs = {}
    for v in VARIANTS:
        arr = np.array(medians[v], float)
        mn, mx = arr.min(), arr.max()
        ratio = mx / mn if mn > 0 else float("inf")
        cv = float(arr.std() / arr.mean()) if arr.mean() else float("nan")
        cvs[v] = cv
        pct = (ratio - 1.0) * 100.0
        lect = "stable" if ratio < 1.2 else ("dérive modérée" if ratio < 2 else "dérive FORTE")
        print(f"{v:8s} │ {mn:8.1f} │ {mx:8.1f} │ {ratio:6.2f}× │ {cv:7.3f} │ "
              f"{lect} (+{pct:.0f}% du min au max)")
    print("─" * 78)
    print(f"Repère Gate 1 : plancher 92→126 (+35 %, soit 1,37×) mesuré sur ~2 h.")

    # Test caché L1 (doc §7)
    print("\n" + "=" * 78)
    print("TEST CACHÉ L1 (doc §7) — la normalisation par paquet aplatit-elle le plancher ?")
    print("=" * 78)
    cv_raw, cv_l1 = cvs["raw"], cvs["L1"]
    if cv_raw > 0:
        red = (1 - cv_l1 / cv_raw) * 100.0
        print(f"  CV(médianes) raw = {cv_raw:.3f}   L1 = {cv_l1:.3f}   → L1 réduit la dispersion "
              f"inter-session de {red:+.0f} %")
        if cv_l1 < cv_raw * 0.6:
            print("  → L1 APLATIT NETTEMENT le plancher : dérive surtout MODE-COMMUN (gain/AGC).")
            print("    Lecture : L1 gagne sa place sur la dérive (ce que le Gate-1 instantané ne pouvait montrer).")
        elif cv_l1 > cv_raw * 0.9:
            print("  → L1 ≈ raw : la dérive n'est PAS mode-commun (plutôt fréquence-sélective / multipath).")
            print("    Lecture : la réponse est une BASELINE ADAPTATIVE classique, pas la normalisation.")
        else:
            print("  → L1 aide partiellement : dérive mixte (une part AGC, une part fréquence-sélective).")

    # ── Impact opérationnel : seuil Gate-1 figé ───────────────────────────────────
    seq = learn_seq_thresholds()
    print("\n" + "=" * 78)
    print("IMPACT OPÉRATIONNEL — seuil θ FIGÉ du détecteur Gate-1 appliqué au plancher vide")
    print("=" * 78)
    if seq is None:
        print(f"  (session {SEQ_FILE} absente — test sauté.)")
    else:
        for v in VARIANTS:
            th = seq[v]["theta"]
            print(f"\n  ── {v} ── θ_Gate1={th:.1f} (appris sur salon_seq vide→marche, "
                  f"AUC={seq[v]['auc']:.3f}, n_v={seq[v]['n_vide']} n_m={seq[v]['n_marche']})")
            print(f"     session                 créneau │ spécificité │ faux « marche »")
            print("     " + "─" * 60)
            for row in rows:
                f = row["floors"][v]
                spec = float(np.mean(f <= th))
                fp = (1 - spec) * 100.0
                flag = "" if fp < 5 else ("  ⚠️" if fp < 50 else "  ❌")
                print(f"     {row['meta']['name']:22s} {row['slot']:6s} │ "
                      f"{spec*100:9.1f} % │ {fp:6.1f} %{flag}")
        print("\n  Lecture : θ figé = un détecteur calibré UNE fois. Si la spécificité s'effondre")
        print("  sur les sessions tardives/chaudes, la pièce vide déclenche « marche » → la dérive")
        print("  EST opérationnellement nuisible → baseline adaptative requise. ⚠️ θ vient du 13/06 :")
        print("  valable SI l'ESP/AP n'a pas bougé depuis (sinon lire l'écart, pas la valeur absolue).")

    print("\n" + "=" * 78)
    print("🔒 STOP — dérive du plancher vide scorée. Manque pour la matrice de seuil figé")
    print("complète (Artefact 3) : un segment MARCHE par session (refaire des captures vide→marche).")
    print("=" * 78)

    if dump_json:
        payload = {"sessions": [{"name": r["meta"]["name"], "started_at": r["meta"]["started_at"],
                                 "slot": r["slot"], "n_active": r["n_active"],
                                 "medians": {v: float(np.median(r["floors"][v])) for v in VARIANTS},
                                 "iqr": {v: [float(np.percentile(r["floors"][v], 25)),
                                             float(np.percentile(r["floors"][v], 75))] for v in VARIANTS},
                                 "n_win": {v: int(len(r["floors"][v])) for v in VARIANTS}}
                                for r in rows],
                   "cv": cvs, "seq_thresholds": seq}
        with open(dump_json, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\n(dump JSON → {dump_json})")
    return 0


if __name__ == "__main__":
    dj = None
    if "--json" in sys.argv:
        i = sys.argv.index("--json")
        dj = sys.argv[i + 1] if i + 1 < len(sys.argv) else "results_drift.json"
    sys.exit(run(dj))
