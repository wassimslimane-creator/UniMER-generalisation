"""Analyse du TP GPU (graine 42, MELD complet) et comparaison appariée avec la démo.

Lit les prédictions sauvegardées (lecture seule) et écrit resultats/phase4/tp_gpu/synthese/comparaisons_graine42.csv.
Comparaisons par bootstrap apparié (1 000 tirages, générateur numpy graine 42), alignées sur (dialogue_id, utterance_id) :
TP contre Gemma-3-4B prototypes (6 000 phrases, phase 2) et TP contre Gemma-3-270M prototypes (MELD complet, courbe).
Usage : python scripts/analyse_tp_gpu.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

R = "resultats"
CL = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
FICHIERS = {
    "TP GPU (12B, moyenne, MELD complet)": f"{R}/phase4/tp_gpu/graine42/predictions/tp_graine42_test_complet.csv",
    "Gemma-3-4B prototypes (6 000 phrases)": f"{R}/phase2/gemma-3-4b/graine42/predictions/prototype_graine42_test_complet.csv",
    "Gemma-3-270M prototypes (MELD complet)": f"{R}/courbe/n_complet/predictions/prototype_graine42_test_complet.csv",
}


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    """Exactitude, F1 pondéré, macro-F1, F1 par classe et parts de prédictions (en %)."""
    f = f1_score(y, p, labels=CL, average=None, zero_division=0)
    d = {"exactitude": accuracy_score(y, p), "f1_pondere": f1_score(y, p, labels=CL, average="weighted", zero_division=0),
         "macro_f1": f1_score(y, p, labels=CL, average="macro", zero_division=0)}
    d.update({f"f1_{c}": f[i] for i, c in enumerate(CL)})
    d.update({"part_disgust_fear": np.isin(p, ["disgust", "fear"]).mean(), "part_neutral": (p == "neutral").mean()})
    return {k: 100 * v for k, v in d.items()}


tables = {}
for nom, f in FICHIERS.items():
    d = pd.read_csv(f)
    assert len(d) == 2610 and not d.duplicated(["dialogue_id", "utterance_id"]).any(), nom
    tables[nom] = d.set_index(["dialogue_id", "utterance_id"]).sort_index()
ref = list(tables)[0]
for nom, d in tables.items():
    assert d.index.equals(tables[ref].index) and (d.y_true == tables[ref].y_true).all(), f"alignement {nom}"
y = tables[ref].y_true.to_numpy()

lignes = [{"modele": nom, **scores(y, d.y_pred.to_numpy())} for nom, d in tables.items()]
tirages = np.random.default_rng(42).integers(0, len(y), (1000, len(y)))
fn = {"exactitude": accuracy_score, "f1_pondere": lambda a, b: f1_score(a, b, labels=CL, average="weighted", zero_division=0),
      "macro_f1": lambda a, b: f1_score(a, b, labels=CL, average="macro", zero_division=0)}
pa = tables[ref].y_pred.to_numpy()
comp = []
for nom in list(tables)[1:]:
    pb = tables[nom].y_pred.to_numpy()
    for m, f in fn.items():
        d = np.array([f(y[i], pa[i]) - f(y[i], pb[i]) for i in tirages]) * 100
        comp.append({"comparaison": f"TP − {nom}", "mesure": m, "ecart": 100 * (f(y, pa) - f(y, pb)),
                     "ic_bas": np.percentile(d, 2.5), "ic_haut": np.percentile(d, 97.5)})
os.makedirs(f"{R}/phase4/tp_gpu/synthese", exist_ok=True)
pd.DataFrame(lignes).round(2).to_csv(f"{R}/phase4/tp_gpu/synthese/scores_graine42.csv", index=False)
pd.DataFrame(comp).round(2).to_csv(f"{R}/phase4/tp_gpu/synthese/comparaisons_graine42.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(lignes).round(1).to_string(index=False))
print(pd.DataFrame(comp).round(1).to_string(index=False))
