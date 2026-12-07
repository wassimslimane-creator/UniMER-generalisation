"""Phase 4, ablation B : chaque marche (une seule option changée) contre E0, graine 42, test complet (2 610 phrases).

Lit les prédictions sauvegardées (lecture seule) : E0 = resultats/courbe/n6000 (graine 42) ; marches = resultats/phase4/ablation/B/<marche>/.
Écrit dans resultats/phase4/ablation/B/synthese/ : scores_marches.csv (scores, parts des prédictions, durée, paramètres)
et bootstrap_apparie_contre_E0.csv (marche − E0, 1 000 tirages, numpy default_rng(42), mêmes tirages pour toutes les marches),
ainsi que la figure ecarts_macro_f1_contre_E0.png.
Usage : python scripts/analyse_ablation_B.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

B = "resultats/phase4/ablation/B"
S = f"{B}/synthese"
CL = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
MARCHES = {"E0": "resultats/courbe/n6000", "B1 contexte 8": f"{B}/B1_contexte8", "B3 format TP": f"{B}/B3_format_tp",
           "B4 pooling moyenne + linéaire": f"{B}/B4_pooling_moyenne", "B5 sans KL": f"{B}/B5_sans_kl",
           "B6 sans calendrier": f"{B}/B6_sans_calendrier", "B7 LoRA du TP": f"{B}/B7_lora_tp", "B8 réglages TP": f"{B}/B8_reglages_tp"}


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    """Exactitude, F1 pondéré, macro-F1, F1 par classe et parts des prédictions, en %."""
    f = f1_score(y, p, labels=CL, average=None, zero_division=0)
    d = {"exactitude": accuracy_score(y, p), "f1_pondere": f1_score(y, p, labels=CL, average="weighted", zero_division=0),
         "macro_f1": f.mean()}
    d.update({f"f1_{c}": f[i] for i, c in enumerate(CL)})
    d.update({"part_disgust_fear": np.isin(p, ["disgust", "fear"]).mean(), "part_neutral": (p == "neutral").mean()})
    return {k: 100 * v for k, v in d.items()}


preds, lignes = {}, []
for nom, d in MARCHES.items():
    p = pd.read_csv(f"{d}/predictions/prototype_graine42_test_complet.csv")
    if len(p) != 2610 or p.duplicated(["dialogue_id", "utterance_id"]).any():
        raise RuntimeError(f"{nom} : prédictions incomplètes ou en double")
    preds[nom] = p
    r = pd.read_csv(f"{d}/resultats.csv")
    r = r[(r.variante == "prototype") & (r.jeu_test == "test_complet")].iloc[-1]
    lignes.append({"marche": nom, "ablation": r.get("ablation", "aucune (E0)"), **scores(p.y_true.to_numpy(), p.y_pred.to_numpy()),
                   "duree_entrainement_s": r.duree_entrainement_s, "n_params_entrainables": r.n_params_entrainables})
e0 = preds["E0"]
for nom, p in preds.items():
    if not ((p.dialogue_id == e0.dialogue_id).all() and (p.utterance_id == e0.utterance_id).all() and (p.y_true == e0.y_true).all()):
        raise RuntimeError(f"{nom} : phrases différentes de E0 ou dans un autre ordre")
sc = pd.DataFrame(lignes)

y = e0.y_true.to_numpy()
tirages = np.random.default_rng(42).integers(0, len(y), (1000, len(y)))
pe = e0.y_pred.to_numpy()
boot = []
for nom, p in preds.items():
    if nom == "E0":
        continue
    pm = p.y_pred.to_numpy()
    sm, se = scores(y, pm), scores(y, pe)
    tir = {m: [] for m in ("exactitude", "f1_pondere", "macro_f1")}
    for i in tirages:
        a, b = scores(y[i], pm[i]), scores(y[i], pe[i])
        for m in tir:
            tir[m].append(a[m] - b[m])
    for m, v in tir.items():
        v = np.array(v)
        boot.append({"marche": nom, "mesure": m, "marche_score": sm[m], "E0": se[m], "ecart": sm[m] - se[m],
                     "ic_bas": np.percentile(v, 2.5), "ic_haut": np.percentile(v, 97.5), "part_marche_gagne": (v > 0).mean()})
boot = pd.DataFrame(boot)

os.makedirs(S, exist_ok=True)
sc.round(3).to_csv(f"{S}/scores_marches.csv", index=False)
boot.round(3).to_csv(f"{S}/bootstrap_apparie_contre_E0.csv", index=False)

mf = boot[boot.mesure == "macro_f1"]
fig, ax = plt.subplots(figsize=(7, 3.8))
yy = np.arange(len(mf))[::-1]
ax.errorbar(mf.ecart, yy, xerr=[mf.ecart - mf.ic_bas, mf.ic_haut - mf.ecart], fmt="o", capsize=3)
ax.axvline(0, color="grey", lw=1); ax.axvspan(-2, 2, color="grey", alpha=0.15, label="± 2 points (non interprétable, une graine)")
ax.set_yticks(yy, mf.marche); ax.set_xlabel("écart de macro-F1 avec E0 (points), IC bootstrap 95 %"); ax.legend(loc="lower left", fontsize=8)
ax.set_title("Mini-échelle d'ablation (Gemma-3-270M, 6 000 phrases, graine 42)")
fig.tight_layout(); fig.savefig(f"{S}/ecarts_macro_f1_contre_E0.png", dpi=150)

pd.set_option("display.width", 250)
print(sc.drop(columns="ablation").round(1).to_string(index=False))
print(boot.round(1).to_string(index=False))
