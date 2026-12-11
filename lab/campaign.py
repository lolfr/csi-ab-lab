#!/usr/bin/env python3
"""campaign.py — Campagne de stabilité temporelle (couche scoring inter-sessions).

Charge les 6 sessions (réutilise le cache load→resample→features), score vide/marche
par variante raw/L0/L1, produit les TROIS artefacts (doc §4) et imprime le tableau de
verdict (§6). Puis STOP : ni baseline adaptative, ni L2/L3, ni chat, ni immobile.

⚠️ Un seul changement vs Gate 1 : fenêtres NON recouvrantes (FEAT_HOP_S = FEAT_WIN_S)
pour un N honnête (doc §8/§9). ⚠️ AUCUN z-score par session (doc §4) : θ figé s'applique
en unités absolues — c'est la dérive absolue qu'on mesure.

Usage :
  python3 campaign.py                 # scanne SESSIONS, score celles présentes
  python3 campaign.py --selftest      # valide l'orchestration sur dérive synthétique connue
"""
from __future__ import annotations

import os
import sys

import numpy as np

import features
# ── le SEUL paramètre changé pour cette campagne (honnêteté statistique, doc §9) ──
features.FEAT_HOP_S = features.FEAT_WIN_S      # fenêtres non recouvrantes

import load
import resample
import metrics
import stability

# ── Grille de capture : 3 moments × 2 jours. slot 0=matin 1=après-midi 2=soir ──────
SESSIONS = [
    {"name": "d1_morning",   "file": "salon_stab_d1_morning.bin",   "day": 1, "slot": 0},
    {"name": "d1_afternoon", "file": "salon_stab_d1_afternoon.bin", "day": 1, "slot": 1},
    {"name": "d1_evening",   "file": "salon_stab_d1_evening.bin",   "day": 1, "slot": 2},
    {"name": "d2_morning",   "file": "salon_stab_d2_morning.bin",   "day": 2, "slot": 0},
    {"name": "d2_afternoon", "file": "salon_stab_d2_afternoon.bin", "day": 2, "slot": 1},
    {"name": "d2_evening",   "file": "salon_stab_d2_evening.bin",   "day": 2, "slot": 2},
]
SESSIONS_DIR = os.environ.get("CSI_SESSIONS_DIR",
                              os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sessions"))
VARIANTS = ("raw", "L0", "L1")
ENTRY_S = 65.0      # transition vide→marche (protocole) ; override possible par sidecar
GUARD_S = 10.0      # bande de garde ±10 s autour de la transition


def _bands(t_end: float, entry_s: float, guard_s: float):
    return (5.0, entry_s - guard_s), (entry_s + guard_s, t_end - 5.0)


def score_session(r: dict, entry_s: float = ENTRY_S, guard_s: float = GUARD_S) -> dict:
    """Pour une session resamplée r, retourne par variante les nuages vide/marche de
    feature-fenêtres (fenêtres dans un trou écartées). Aucun recalcul de signal hors
    pipeline ; aucun z-score."""
    t_end = float(r["t_grid"][-1])
    (vlo, vhi), (mlo, mhi) = _bands(t_end, entry_s, guard_s)
    out = {"t_end": t_end, "bands": ((vlo, vhi), (mlo, mhi))}
    for variant in VARIANTS:
        c, f, gf = features.feature_series_t(r["G"], r["fs"], variant, r["t_grid"], r["in_gap"])
        keep = gf <= features.WIN_GAP_MAX_FRAC
        vmask = keep & (c >= vlo) & (c <= vhi)
        mmask = keep & (c >= mlo) & (c <= mhi)
        out[variant] = {"vide": f[vmask], "marche": f[mmask]}
    return out


# ── Artefacts ──────────────────────────────────────────────────────────────────
def artefact1_auc(scored: dict, names: list):
    print("\n" + "=" * 70)
    print("ARTEFACT 1 — AUC propre par session (stabilité de SÉPARATION, rang, sans seuil)")
    print("=" * 70)
    hdr = "session       │ n_vide n_mar │ " + " │ ".join(f"AUC {v:3s}" for v in VARIANTS)
    print(hdr)
    print("─" * len(hdr))
    for nm in names:
        s = scored[nm]
        nv = len(s["raw"]["vide"]); nm_ = len(s["raw"]["marche"])
        aucs = [stability.clean_auc(s[v]["marche"], s[v]["vide"]) for v in VARIANTS]
        print(f"{nm:13s} │ {nv:6d} {nm_:5d} │ " + " │ ".join(f"{a:7.3f}" for a in aucs))
    print("Lecture : ~1,0 attendu partout. Une AUC qui BAISSE = la séparation s'effondre "
          "à ce moment (cas grave, §6).")


def artefact2_drift(scored: dict, names: list):
    print("\n" + "=" * 70)
    print("ARTEFACT 2 — Carte de dérive du PLANCHER VIDE (sonde sans confondeur de comportement)")
    print("=" * 70)
    print("médiane [IQR] du nuage vide (et marche), ordonné dans le temps. Variantes raw & L1.")
    for variant in ("raw", "L1"):
        print(f"\n  ── {variant} ──")
        print("  session       │   vide médiane [Q1–Q3]     │   marche médiane [Q1–Q3]")
        print("  " + "─" * 64)
        for nm in names:
            v = scored[nm][variant]["vide"]; m = scored[nm][variant]["marche"]
            vmed, vq1, vq3 = np.median(v), np.percentile(v, 25), np.percentile(v, 75)
            mmed, mq1, mq3 = np.median(m), np.percentile(m, 25), np.percentile(m, 75)
            print(f"  {nm:13s} │ {vmed:9.1f} [{vq1:7.1f}–{vq3:7.1f}] │ "
                  f"{mmed:9.1f} [{mq1:7.1f}–{mq3:7.1f}]")
    print("\n  Lecture : nuages qui GLISSENT ensemble → dérive de SEUIL (récupérable). "
          "Nuages qui se BROUILLENT (vide rejoint marche) → perte de séparation (grave).")


def _pair_sense(si: dict, sj: dict) -> str:
    if si["name"] == sj["name"]:
        return "diag"
    if si["day"] == sj["day"]:
        return "intra"                       # même jour, créneau différent
    if si["slot"] == sj["slot"]:
        return "inter=h"                     # jour différent, même heure
    return "inter≠h"                         # jour différent, heure différente (inclut pire cas)


def artefact3_matrix(scored: dict, metas: list):
    names = [m["name"] for m in metas]
    print("\n" + "=" * 70)
    print("ARTEFACT 3 — Matrice de SEUIL FIGÉ train_i→test_j (balanced accuracy) ★ central")
    print("=" * 70)
    print("θ_i appris (Youden) sur i, appliqué FIGÉ sur j. Diagonale ~parfaite attendue ;")
    print("dégradation hors-diagonale = dérive de seuil. sens/spec reportés séparément.")

    summary = {}
    for variant in VARIANTS:
        thetas = {nm: stability.youden_threshold(scored[nm][variant]["marche"],
                                                  scored[nm][variant]["vide"])[0] for nm in names}
        print(f"\n  ── {variant} ── (lignes = train i ↓ , colonnes = test j →)")
        head = "  train\\test   │ " + " │ ".join(f"{nm[:11]:>11s}" for nm in names)
        print(head)
        print("  " + "─" * (len(head) - 2))
        groups = {"diag": [], "intra": [], "inter=h": [], "inter≠h": []}
        worst = None
        for mi in metas:
            i = mi["name"]
            cells = []
            for mj in metas:
                j = mj["name"]
                bal, sens, spec = stability.frozen_accuracy(
                    scored[j][variant]["marche"], scored[j][variant]["vide"], thetas[i])
                cells.append(bal)
                sense = _pair_sense(mi, mj)
                groups[sense].append((bal, sens, spec, i, j))
                # pire cas = écart temporel max inter-jour (slot extrêmes, jours différents)
                gap = abs((mi["day"] * 3 + mi["slot"]) - (mj["day"] * 3 + mj["slot"]))
                if mi["day"] != mj["day"] and (worst is None or gap > worst[0]):
                    worst = (gap, bal, sens, spec, i, j)
            print(f"  {i:12s} │ " + " │ ".join(f"{c:11.3f}" for c in cells))

        def _mean(g):
            return float(np.mean([x[0] for x in groups[g]])) if groups[g] else float("nan")
        print(f"    moyennes bal_acc : diag={_mean('diag'):.3f}  intra-jour={_mean('intra'):.3f}  "
              f"inter-jour=h={_mean('inter=h'):.3f}  inter-jour≠h={_mean('inter≠h'):.3f}")
        # sens/spec moyens sur les cellules INTER-JOUR (là où la dérive frappe)
        inter = groups["inter=h"] + groups["inter≠h"]
        if inter:
            sgn_sens = float(np.mean([x[1] for x in inter]))
            sgn_spec = float(np.mean([x[2] for x in inter]))
            print(f"    inter-jour (figé) : sens moy={sgn_sens:.3f}  spec moy={sgn_spec:.3f}  "
                  f"→ {'spec s effondre (plancher monte)' if sgn_spec < sgn_sens - 0.1 else 'symétrique'}")
        if worst:
            _, b, se, sp, i, j = worst
            print(f"    pire cas {i}→{j} : bal={b:.3f} sens={se:.3f} spec={sp:.3f}")
        summary[variant] = {"diag": _mean("diag"), "intra": _mean("intra"),
                            "inter_h": _mean("inter=h"), "inter_nh": _mean("inter≠h"),
                            "inter_all": float(np.mean([x[0] for x in inter])) if inter else float("nan")}
    return summary


def verdict(scored: dict, names: list, summary: dict):
    print("\n" + "=" * 70)
    print("🔒 GATE STABILITÉ — tableau de verdict (repères 0,9 ; lire le MOTIF, pas la cellule)")
    print("=" * 70)
    # AUC propre min par variante
    print("variante │ AUC propre min │ bal_acc inter-jour moy │ Δ vs raw (inter) │ lecture")
    print("─" * 70)
    raw_inter = summary["raw"]["inter_all"]
    for v in VARIANTS:
        aucmin = min(stability.clean_auc(scored[nm][v]["marche"], scored[nm][v]["vide"])
                     for nm in names)
        inter = summary[v]["inter_all"]
        d = inter - raw_inter
        if aucmin < 0.9:
            lect = "signature CHANGE → instab. physique"
        elif inter >= 0.9:
            lect = "seuil fixe survit → socle acquis"
        else:
            lect = "sépar. OK, seuil DÉRIVE → baseline adaptative"
        print(f"{v:8s} │ {aucmin:14.3f} │ {inter:22.3f} │ {d:+16.3f} │ {lect}")
    print("─" * 70)
    print("Test caché L1 (§7) : Δ(L1−raw) inter-jour NETTEMENT >0 et SYSTÉMATIQUE = L1 gagne sa")
    print("place (la dérive est mode-commun/AGC). Δ≈0 = dérive fréquence-sélective → L1 ne sauve")
    print("pas, baseline adaptative classique. Les deux issues sont informatives.")
    print("\n🔒 STOP — couche stabilité scorée. La branche (adaptative / immobile / chat) se")
    print("décide à froid en lisant le motif (inter-jour systématique ? spec qui s'effondre ?).")


# ── Pilote ───────────────────────────────────────────────────────────────────────
def run():
    present, missing = [], []
    for s in SESSIONS:
        p = os.path.join(SESSIONS_DIR, s["file"])
        (present if os.path.exists(p) else missing).append(s)
    print("=" * 70)
    print("CAMPAGNE STABILITÉ — scan des sessions")
    print("=" * 70)
    print(f"dossier : {SESSIONS_DIR}")
    print(f"présentes : {len(present)}/6   "
          f"fenêtres NON recouvrantes (hop={features.FEAT_HOP_S}s=fen) — N honnête")
    if missing:
        print("MANQUANTES (à capturer, protocole vide[5,55]→marche[75,135], ±10s, ~140s) :")
        for s in missing:
            print(f"   - {s['file']}")
    if len(present) < 3:
        print("\n⏸  < 3 sessions présentes : minimum viable = {d1_morning, d1_evening, d2_morning}")
        print("   (couvre un axe intra + un axe inter). Rien à scorer pour l'instant.")
        return 0

    scored = {}
    for s in present:
        p = os.path.join(SESSIONS_DIR, s["file"])
        r = resample.resample(load.load_bin(p))
        scored[s["name"]] = score_session(r)
        scored[s["name"]]["_meta"] = s
    names = [s["name"] for s in present]

    artefact1_auc(scored, names)
    artefact2_drift(scored, names)
    summary = artefact3_matrix(scored, present)
    verdict(scored, names, summary)
    if missing:
        print(f"\n(note : {len(missing)} session(s) manquante(s) — verdict partiel, "
              f"le carré inter-jour n'est complet qu'à 6/6.)")
    return 0


# ── Selftest : orchestration sur dérive synthétique connue (sans .bin réel) ────────
def _synth_session(name, day, slot, floor_std, osc_amp, seed, n_sub=12):
    """Fabrique un resample-dict synthétique : vide [0,55] bruit std=floor_std,
    marche [75,140] oscillation amp=osc_amp. Un plancher (floor_std) plus haut simule
    la dérive de variance (le 92→126 réel n'est PAS un offset DC mais une montée de
    variance — raw l'attrape)."""
    rng = np.random.default_rng(seed)
    fs = 20
    t_end = 140.0
    t = np.arange(0.0, t_end, 1.0 / fs)
    n = len(t)
    G = np.empty((n, n_sub))
    for k in range(n_sub):
        dc = 20.0 + k
        sig = np.full(n, dc)
        walk = t >= 65.0
        sig = sig + rng.normal(0, floor_std, n)                       # plancher (variance)
        sig[walk] += osc_amp * np.sin(2 * np.pi * 1.5 * t[walk] + k)  # marche
        G[:, k] = sig
    r = {"t_grid": t, "G": G, "active": np.arange(n_sub),
         "in_gap": np.zeros(n, bool), "fs": fs, "path": f"/tmp/{name}",
         "frac_in_gap": 0.0}
    return {"name": name, "file": f"{name}.bin", "day": day, "slot": slot, "_r": r}


def _selftest() -> int:
    print("=== GATE CAMPAIGN (orchestration sur dérive synthétique connue) ===")
    # 3 sessions : A & B sans dérive (plancher std 0.3), C avec plancher MONTÉ (std 3.0).
    # Le seuil de Youden tombe au midpoint (~76) entre nuages séparés ; la dérive de C doit
    # pousser sa variance-vide AU-DESSUS de ce midpoint pour que la spec figée s'effondre,
    # tout en restant SOUS sa marche (donc AUC propre de C ~1 : séparation intacte).
    metas = [
        _synth_session("d1_morning", 1, 0, floor_std=0.3, osc_amp=5.0, seed=1),
        _synth_session("d1_evening", 1, 2, floor_std=0.3, osc_amp=5.0, seed=2),
        _synth_session("d2_morning", 2, 0, floor_std=3.0, osc_amp=5.0, seed=3),
    ]
    scored, names = {}, []
    for m in metas:
        scored[m["name"]] = score_session(m["_r"])
        scored[m["name"]]["_meta"] = m
        names.append(m["name"])

    ok = True
    # AUC propre : séparation tient partout (même la session dérivée reste séparable)
    for nm in names:
        a = stability.clean_auc(scored[nm]["raw"]["marche"], scored[nm]["raw"]["vide"])
        ok &= a > 0.95
        print(f"  AUC propre raw {nm:12s} = {a:.3f}  (sépar. tient={a>0.95})")

    # matrice raw : diag haute ; θ appris sur session saine, testé sur session dérivée → chute
    thetas = {nm: stability.youden_threshold(scored[nm]["raw"]["marche"],
                                             scored[nm]["raw"]["vide"])[0] for nm in names}
    bal_diag = stability.frozen_accuracy(scored["d1_morning"]["raw"]["marche"],
                                         scored["d1_morning"]["raw"]["vide"],
                                         thetas["d1_morning"])[0]
    bal_cross, sens_c, spec_c = stability.frozen_accuracy(
        scored["d2_morning"]["raw"]["marche"], scored["d2_morning"]["raw"]["vide"],
        thetas["d1_morning"])           # θ session saine → session à plancher monté
    print(f"  diag bal_acc (d1_morning) = {bal_diag:.3f}")
    print(f"  figé d1_morning→d2_morning(dérive) : bal={bal_cross:.3f} "
          f"sens={sens_c:.3f} spec={spec_c:.3f}")
    ok &= bal_diag > 0.95
    ok &= bal_cross < bal_diag - 0.1            # la dérive DOIT dégrader le transfert
    ok &= spec_c < sens_c                        # et c'est la SPEC qui souffre (plancher monte)
    print(f"  dérive dégrade le transfert={bal_cross < bal_diag-0.1}  "
          f"spec<sens (plancher)={spec_c < sens_c}")

    print("✅ Gate CAMPAIGN OK" if ok else "❌ Gate CAMPAIGN FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(run())
