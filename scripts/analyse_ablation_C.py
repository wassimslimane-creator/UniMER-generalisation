"""Phase 4, ablation C : effet du 4 bits. Gemma-3-1B en NF4 contre Gemma-3-1B en float32 (phase 2), graine 42, test complet.

Pour les prototypes ET pour la référence gelée (modèle gelé + régression logistique) : scores, F1 par classe, parts des
prédictions, taux d'accord des prédictions entre les deux versions, et bootstrap apparié NF4 − float32
(1 000 tirages, numpy default_rng(42)). Lecture seule des prédictions ; écrit dans resultats/phase4/ablation/C/synthese/.
Usage : python scripts/analyse_ablation_C.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

C = "resultats/phase4/ablation/C"
S = f"{C}/synthese"
DOSSIERS = {"float32": "resultats/phase2/gemma-3-1b/graine42", "NF4": f"{C}/gemma-3-1b-nf4_graine42"}
FICHIERS = {"prototype": "prototype_graine42_test_complet.csv", "reference": "reference_graine-_test_complet.csv"}
CL = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    """Exactitude, F1 pondéré, macro-F1, F1 par classe et parts des prédictions, en %."""
    f = f1_score(y, p, labels=CL, average=None, zero_division=0)
    d = {"exactitude": accuracy_score(y, p), "f1_pondere": f1_score(y, p, labels=CL, average="weighted", zero_division=0),
         "macro_f1": f.mean()}
    d.update({f"f1_{c}": f[i] for i, c in enumerate(CL)})
    d.update({"part_disgust_fear": np.isin(p, ["disgust", "fear"]).mean(), "part_neutral": (p == "neutral").mean()})
    return {k: 100 * v for k, v in d.items()}


lignes, boot = [], []
tirages = np.random.default_rng(42).integers(0, 2610, (1000, 2610))
for variante, f in FICHIERS.items():
    t = {}
    for version, d in DOSSIERS.items():
        p = pd.read_csv(f"{d}/predictions/{f}")
        if len(p) != 2610 or p.duplicated(["dialogue_id", "utterance_id"]).any():
            raise RuntimeError(f"{version} {variante} : prédictions incomplètes ou en double")
        t[version] = p
        r = pd.read_csv(f"{d}/resultats.csv")
        r = r[(r.variante == variante) & (r.jeu_test == "test_complet")].iloc[-1]
        lignes.append({"variante": variante, "version": version, **scores(p.y_true.to_numpy(), p.y_pred.to_numpy()),
                       "duree_entrainement_s": r.duree_entrainement_s, "n_params_entrainables": r.n_params_entrainables})
    a, b = t["NF4"], t["float32"]
    if not ((a.dialogue_id == b.dialogue_id).all() and (a.utterance_id == b.utterance_id).all() and (a.y_true == b.y_true).all()):
        raise RuntimeError(f"{variante} : phrases différentes ou dans un autre ordre")
    pcol = [c for c in a.columns if c.startswith("p_")]
    accord = 100 * (a.y_pred == b.y_pred).mean()
    ecart_p = float(np.abs(a[pcol].to_numpy() - b[pcol].to_numpy()).mean())
    y, pa, pb = a.y_true.to_numpy(), a.y_pred.to_numpy(), b.y_pred.to_numpy()
    sa, sb = scores(y, pa), scores(y, pb)
    for m in ("exactitude", "f1_pondere", "macro_f1"):
        v = np.array([scores(y[i], pa[i])[m] - scores(y[i], pb[i])[m] for i in tirages])
        boot.append({"variante": variante, "mesure": m, "NF4": sa[m], "float32": sb[m], "ecart_NF4_moins_float32": sa[m] - sb[m],
                     "ic_bas": np.percentile(v, 2.5), "ic_haut": np.percentile(v, 97.5), "part_NF4_gagne": (v > 0).mean(),
                     "accord_predictions_pct": accord, "ecart_moyen_probabilites": ecart_p})

os.makedirs(S, exist_ok=True)
sc, bt = pd.DataFrame(lignes), pd.DataFrame(boot)
sc.round(3).to_csv(f"{S}/scores_nf4_float32.csv", index=False)
bt.round(4).to_csv(f"{S}/bootstrap_apparie_nf4_moins_float32.csv", index=False)
pd.set_option("display.width", 250)
print(sc.round(1).to_string(index=False))
print(bt.round(2).to_string(index=False))
