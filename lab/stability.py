#!/usr/bin/env python3
"""stability.py — Couche de scoring inter-sessions (campagne de stabilité temporelle).

Ne recalcule AUCUN signal : score des distributions de feature-fenêtres `vide`/`marche`
déjà produites par le pipeline (load→resample→features). Convention de sens figée :
la marche a une feature PLUS HAUTE que le vide → « prédire marche si feat > θ ».

Trois primitives :
  - youden_threshold(marche, vide)       → θ qui maximise J = sens + spec − 1 sur UNE session
  - frozen_accuracy(marche, vide, θ)     → (bal_acc, sens, spec) d'un θ FIGÉ sur une autre session
  - clean_auc(marche, vide)              → AUC de rang (threshold-free), réexport de metrics.auc

⚠️ Pas de z-score / standardisation par session : les features sont en unités absolues,
c'est précisément leur dérive absolue qu'on mesure (cf doc §4). θ s'applique tel quel.

Selftest : `python3 stability.py --selftest` (dérive connue → la spécificité figée doit
chuter, PAS la sensibilité).
"""
from __future__ import annotations

import sys

import numpy as np

import metrics


def youden_threshold(marche: np.ndarray, vide: np.ndarray):
    """Seuil de Youden sur une session : argmax_θ [ sens(θ) + spec(θ) − 1 ].

    sens(θ) = P(marche > θ), spec(θ) = P(vide ≤ θ). Candidats = points milieux entre
    valeurs uniques triées (+ bornes), pour des seuils qui séparent proprement sans
    ambiguïté d'ex æquo. Retourne (θ, J, sens, spec) au seuil retenu."""
    marche = np.asarray(marche, float)
    vide = np.asarray(vide, float)
    vals = np.unique(np.concatenate([marche, vide]))
    if len(vals) == 1:
        cands = np.array([vals[0] - 1.0, vals[0] + 1.0])
    else:
        mids = (vals[:-1] + vals[1:]) / 2.0
        span = vals[-1] - vals[0]
        cands = np.concatenate([[vals[0] - 0.01 * span], mids, [vals[-1] + 0.01 * span]])
    best = (-2.0, float(cands[0]), 0.0, 0.0)
    for th in cands:
        sens = float(np.mean(marche > th)) if len(marche) else 0.0
        spec = float(np.mean(vide <= th)) if len(vide) else 0.0
        j = sens + spec - 1.0
        if j > best[0]:
            best = (j, float(th), sens, spec)
    j, th, sens, spec = best
    return th, j, sens, spec


def frozen_accuracy(marche: np.ndarray, vide: np.ndarray, theta: float):
    """Applique un seuil FIGÉ θ (appris ailleurs) à cette session. En unités absolues.
    Retourne (bal_acc, sens, spec). sens = marches bien appelées marche ;
    spec = vides bien appelés vide. Si le plancher monte, c'est spec qui s'effondre."""
    marche = np.asarray(marche, float)
    vide = np.asarray(vide, float)
    sens = float(np.mean(marche > theta)) if len(marche) else float("nan")
    spec = float(np.mean(vide <= theta)) if len(vide) else float("nan")
    bal = (sens + spec) / 2.0
    return bal, sens, spec


def clean_auc(marche: np.ndarray, vide: np.ndarray) -> float:
    """AUC de rang (Mann-Whitney), threshold-free : stabilité de SÉPARATION."""
    return metrics.auc(np.asarray(marche, float), np.asarray(vide, float))


# ──────────────────────────────────────────────────────────────────────────────
def _gauss(rng, mu, sd, n):
    return rng.normal(mu, sd, n)


def _selftest() -> int:
    rng = np.random.default_rng(7)
    n = 400
    print("=== GATE STAB (stability) ===")
    ok = True

    # Session A (référence) : vide ~ N(20,1), marche ~ N(30,1) → bien séparé
    vide_A = _gauss(rng, 20, 1, n)
    marche_A = _gauss(rng, 30, 1, n)
    thA, jA, sensA, specA = youden_threshold(marche_A, vide_A)
    balAA, sAA, pAA = frozen_accuracy(marche_A, vide_A, thA)
    aucA = clean_auc(marche_A, vide_A)
    print(f"  A: θ={thA:.2f}  AUC_propre={aucA:.3f}  diag bal_acc={balAA:.3f} "
          f"(sens={sAA:.3f} spec={pAA:.3f})")
    ok &= aucA > 0.99 and balAA > 0.97 and 24.0 < thA < 26.0

    # Contrôle SANS dérive : B == loi de A → seuil figé de A doit toujours tenir
    vide_B0 = _gauss(rng, 20, 1, n)
    marche_B0 = _gauss(rng, 30, 1, n)
    balB0, sB0, pB0 = frozen_accuracy(marche_B0, vide_B0, thA)
    print(f"  B0 (pas de dérive): bal_acc={balB0:.3f} sens={sB0:.3f} spec={pB0:.3f}")
    ok &= balB0 > 0.95 and pB0 > 0.9 and sB0 > 0.9

    # DÉRIVE CONNUE : plancher monte de +8 (vide 20→28, marche 30→38).
    # Séparation INTACTE (AUC_propre de B ~1), mais θ_A figé : la spec doit S'EFFONDRER
    # (des vides passent au-dessus de θ_A → faux positifs « marche »), la sens reste haute.
    vide_B = _gauss(rng, 28, 1, n)
    marche_B = _gauss(rng, 38, 1, n)
    aucB = clean_auc(marche_B, vide_B)
    balB, sB, pB = frozen_accuracy(marche_B, vide_B, thA)
    print(f"  B  (plancher +8): AUC_propre={aucB:.3f}  θ_A figé → bal_acc={balB:.3f} "
          f"sens={sB:.3f} spec={pB:.3f}")
    sep_intact = aucB > 0.99                  # la séparation tient
    spec_collapsed = pB < 0.2                 # spécificité figée s'effondre
    sens_held = sB > 0.95                     # sensibilité épargnée
    print(f"     → séparation intacte={sep_intact}  spec s'effondre={spec_collapsed}  "
          f"sens épargnée={sens_held}  (asymétrie = signature de dérive de plancher)")
    ok &= sep_intact and spec_collapsed and sens_held

    # symétrie inverse : si TOUT le niveau BAISSE (vide 20→12, marche 30→22 < θ_A),
    # c'est la SENS qui s'effondre (faux négatifs : des marches passent sous θ), pas la spec.
    # Mode de dérive opposé → on vérifie qu'on ne le confond pas avec le précédent.
    vide_C = _gauss(rng, 12, 1, n)
    marche_C = _gauss(rng, 22, 1, n)
    balC, sC, pC = frozen_accuracy(marche_C, vide_C, thA)
    print(f"  C  (niveau −8): θ_A figé → bal_acc={balC:.3f} sens={sC:.3f} spec={pC:.3f} "
          f"(spec parfaite, sens s'effondre — mode inverse de B)")
    ok &= pC > 0.95 and sC < 0.2

    print("✅ Gate STAB OK" if ok else "❌ Gate STAB FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_selftest() if "--selftest" in sys.argv else 0)
