"""Phase 4, ablation A : prototypes sans pondération des classes contre E0 (avec pondération), 3 graines, test complet.

Lit les prédictions sauvegardées (lecture seule) :
- E0 : courbe d'apprentissage à 6 000 phrases (resultats/courbe/n6000 pour la graine 42, graine123/n6000, graine456/n6000) ;
- A  : resultats/phase4/ablation/A/graine<g>/.
Écrit dans resultats/phase4/ablation/A/synthese/ : scores_par_graine.csv, moyenne_ecarttype.csv,
bootstrap_apparie_par_graine.csv (A − E0, 1 000 tirages, numpy default_rng(42), mêmes tirages pour les deux modèles),
et la figure f1_par_classe_A_vs_E0.png.
Usage : python scripts/analyse_ablation_A.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

A = "resultats/phase4/ablation/A"
S = f"{A}/synthese"
GRAINES = [42, 123, 456]
CL = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]


def fichier(config: str, g: int) -> str:
    """Chemin des prédictions prototypes sur le test complet pour une configuration et une graine."""
    if config == "E0":
        base = "resultats/courbe/n6000" if g == 42 else f"resultats/courbe/graine{g}/n6000"
    else:
        base = f"{A}/graine{g}"
    return f"{base}/predictions/prototype_graine{g}_test_complet.csv"


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    """Exactitude, F1 pondéré, macro-F1, F1 par classe et parts des prédictions, en %."""
    f = f1_score(y, p, labels=CL, average=None, zero_division=0)
    d = {"exactitude": accuracy_score(y, p), "f1_pondere": f1_score(y, p, labels=CL, average="weighted", zero_division=0),
         "macro_f1": f.mean()}
    d.update({f"f1_{c}": f[i] for i, c in enumerate(CL)})
    d.update({"part_disgust_fear": np.isin(p, ["disgust", "fear"]).mean(), "part_neutral": (p == "neutral").mean()})
    return {k: 100 * v for k, v in d.items()}


preds, lignes = {}, []
for g in GRAINES:
    for config in ("E0", "A"):
        d = pd.read_csv(fichier(config, g))
        if len(d) != 2610 or d.duplicated(["dialogue_id", "utterance_id"]).any():
            raise RuntimeError(f"{config} graine {g} : fichier de prédictions incomplet ou en double")
        preds[config, g] = d.set_index(["dialogue_id", "utterance_id"])
        lignes.append({"config": config, "ponderation": config == "E0", "graine": g,
                       **scores(d.y_true.to_numpy(), d.y_pred.to_numpy())})
    if not (preds["A", g].index.equals(preds["E0", g].index) and (preds["A", g].y_true == preds["E0", g].y_true).all()):
        raise RuntimeError(f"graine {g} : A et E0 ne portent pas sur les mêmes phrases dans le même ordre")
sc = pd.DataFrame(lignes)

# contrôle : les scores E0 recalculés doivent retrouver la synthèse de la courbe (6 000 phrases)
ref = pd.read_csv("resultats/courbe/synthese_3graines/scores_par_graine.csv")
ref = ref[(ref.N.astype(str) == "6000") & (ref.variante == "prototype")].set_index("graine")
for g in GRAINES:
    e = sc[(sc.config == "E0") & (sc.graine == g)].iloc[0]
    for m, r in (("exactitude", "exactitude"), ("f1_pondere", "f1_pond"), ("macro_f1", "macro_f1")):
        if abs(e[m] - ref.loc[g, r]) > 1e-6:
            raise RuntimeError(f"E0 graine {g} : {m} recalculé {e[m]:.4f} ≠ synthèse {ref.loc[g, r]:.4f}")

mesures = [c for c in sc.columns if c not in ("config", "ponderation", "graine")]
moy = sc.groupby("config", sort=False)[mesures].agg(["mean", "std"])  # écart-type à n − 1, comme synthese_3graines
tab = pd.DataFrame({m: [f"{moy.loc[c, (m, 'mean')]:.1f} ± {moy.loc[c, (m, 'std')]:.1f}" for c in ("E0", "A")] for m in mesures},
                   index=["E0 (avec pondération)", "A (sans pondération)"])
ecart = pd.Series({m: moy.loc["A", (m, "mean")] - moy.loc["E0", (m, "mean")] for m in mesures}, name="A − E0 (moyenne)")

# bootstrap apparié A − E0, graine par graine
n = 2610
tirages = np.random.default_rng(42).integers(0, n, (1000, n))
boot = []
for g in GRAINES:
    y = preds["E0", g].y_true.to_numpy()
    pa, pe = preds["A", g].y_pred.to_numpy(), preds["E0", g].y_pred.to_numpy()
    sa, se = scores(y, pa), scores(y, pe)
    tir = {m: [] for m in ["exactitude", "f1_pondere", "macro_f1"] + [f"f1_{c}" for c in CL]}
    for i in tirages:
        ta, te = scores(y[i], pa[i]), scores(y[i], pe[i])
        for m in tir:
            tir[m].append(ta[m] - te[m])
    for m, v in tir.items():
        v = np.array(v)
        boot.append({"graine": g, "mesure": m, "A": sa[m], "E0": se[m], "ecart_A_moins_E0": sa[m] - se[m],
                     "ic_bas": np.percentile(v, 2.5), "ic_haut": np.percentile(v, 97.5), "part_A_gagne": (v > 0).mean()})
boot = pd.DataFrame(boot)

os.makedirs(S, exist_ok=True)
sc.round(3).to_csv(f"{S}/scores_par_graine.csv", index=False)
pd.concat([tab, ecart.round(1).astype(str).to_frame().T]).to_csv(f"{S}/moyenne_ecarttype.csv")
boot.round(3).to_csv(f"{S}/bootstrap_apparie_par_graine.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(CL))
for k, (c, lab) in enumerate((("E0", "E0 : avec pondération"), ("A", "A : sans pondération"))):
    ax.bar(x + (k - 0.5) * 0.38, [moy.loc[c, (f"f1_{cl}", "mean")] for cl in CL], 0.38,
           yerr=[moy.loc[c, (f"f1_{cl}", "std")] for cl in CL], capsize=3, label=lab)
ax.set_xticks(x, CL, rotation=30); ax.set_ylabel("F1 (%)"); ax.legend()
ax.set_title("F1 par classe, Gemma-3-270M prototypes, 6 000 phrases, moyenne ± écart-type sur 3 graines")
fig.tight_layout(); fig.savefig(f"{S}/f1_par_classe_A_vs_E0.png", dpi=150)

pd.set_option("display.width", 250)
print(tab.T.to_string()); print(ecart.round(1).to_string())
print(boot[boot.mesure.isin(["exactitude", "f1_pondere", "macro_f1", "f1_disgust", "f1_fear", "f1_neutral"])].round(1).to_string(index=False))
