"""Phase 3 : analyse par émotion (F1, précision, rappel, confusions), sans entraînement.

Lit les fichiers de prédictions déjà sauvegardés (test complet de MELD, 2 610 phrases)
et produit, dans resultats/phase3/ et figures/ :
- f1_par_emotion.csv : F1 par émotion, moyenne et écart-type sur les graines disponibles ;
- precision_rappel_par_emotion.csv : précision et rappel par émotion ;
- confusions_principales.csv : pour chaque émotion, la classe vers laquelle partent le plus ses erreurs ;
- les figures phase3_f1_par_emotion.png et phase3_matrices_confusion.png.

Usage, depuis la racine du dépôt : python scripts/analyse_phase3_par_emotion.py
Dépendances : pandas, numpy, scikit-learn, matplotlib.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

RACINE = Path(__file__).resolve().parents[1]
RES = RACINE / "resultats"
SORTIE = RES / "phase3"
FIG = RACINE / "figures"
EMOTIONS = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
NOMS_FR = ["neutre", "joie", "surprise", "colère", "tristesse", "dégoût", "peur"]

# Configurations analysées : libellé -> liste de fichiers (une entrée par graine)
CONFIGS: dict[str, list[str]] = {
    "Référence gelée 270M (800)": ["phase1/predictions/reference_graine-_test_complet.csv"],
    "Prototypes 270M (800)": [f"phase1/predictions/prototype_graine{g}_test_complet.csv" for g in (42, 123, 456)],
    "Référence gelée 270M (6 000)": ["courbe/n6000/predictions/reference_graine-_test_complet.csv"],
    "Prototypes 270M (6 000)": [
        "courbe/n6000/predictions/prototype_graine42_test_complet.csv",
        "courbe/graine123/n6000/predictions/prototype_graine123_test_complet.csv",
        "courbe/graine456/n6000/predictions/prototype_graine456_test_complet.csv",
    ],
    "Prototypes RoBERTa-base (6 000)": [f"phase2/roberta-base/graine{g}/predictions/prototype_graine{g}_test_complet.csv" for g in (42, 123, 456)],
    "Prototypes Qwen3-0.6B (6 000)": [f"phase2/qwen3-0.6b/graine{g}/predictions/prototype_graine{g}_test_complet.csv" for g in (42, 123, 456)],
    "Prototypes Gemma-3-1B (6 000)": [f"phase2/gemma-3-1b/graine{g}/predictions/prototype_graine{g}_test_complet.csv" for g in (42, 123, 456)],
    "Prototypes Gemma-3-4B (6 000, graine 42)": ["phase2/gemma-3-4b/graine42/predictions/prototype_graine42_test_complet.csv"],
    "TP GPU Gemma-3-12B (complet, graine 42)": ["phase4/tp_gpu/graine42/predictions/tp_graine42_test_complet.csv"],
}


def lire(chemin: str) -> pd.DataFrame:
    """Lit un fichier de prédictions et vérifie qu'il couvre bien le test complet."""
    df = pd.read_csv(RES / chemin)
    if len(df) != 2610:
        raise ValueError(f"{chemin} : {len(df)} lignes au lieu de 2 610")
    return df


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    lignes_f1, lignes_pr, lignes_conf, matrices = [], [], [], {}

    for nom, fichiers in CONFIGS.items():
        f1s, precs, rapps, cms = [], [], [], []
        for f in fichiers:
            df = lire(f)
            p, r, f1, _ = precision_recall_fscore_support(df.y_true, df.y_pred, labels=EMOTIONS, zero_division=0)
            f1s.append(f1)
            precs.append(p)
            rapps.append(r)
            cms.append(confusion_matrix(df.y_true, df.y_pred, labels=EMOTIONS))
        f1s, precs, rapps = np.array(f1s) * 100, np.array(precs) * 100, np.array(rapps) * 100
        cm = np.sum(cms, axis=0)
        cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100
        matrices[nom] = cm_norm
        for i, e in enumerate(EMOTIONS):
            lignes_f1.append({"configuration": nom, "emotion": e, "f1_moyenne": f1s[:, i].mean(),
                              "f1_ecart_type": f1s[:, i].std(ddof=1) if len(fichiers) > 1 else np.nan,
                              "n_graines": len(fichiers)})
            lignes_pr.append({"configuration": nom, "emotion": e, "precision": precs[:, i].mean(), "rappel": rapps[:, i].mean()})
            erreurs = cm_norm[i].copy()
            erreurs[i] = -1
            j = int(np.argmax(erreurs))
            lignes_conf.append({"configuration": nom, "emotion": e, "bien_classees_pct": cm_norm[i, i],
                                "confusion_principale": EMOTIONS[j], "part_vers_confusion_pct": cm_norm[i, j]})

    f1 = pd.DataFrame(lignes_f1)
    f1.round(1).to_csv(SORTIE / "f1_par_emotion.csv", index=False)
    pd.DataFrame(lignes_pr).round(1).to_csv(SORTIE / "precision_rappel_par_emotion.csv", index=False)
    pd.DataFrame(lignes_conf).round(1).to_csv(SORTIE / "confusions_principales.csv", index=False)

    # Figure 1 : carte des F1 par émotion
    tab = f1.pivot(index="configuration", columns="emotion", values="f1_moyenne").loc[list(CONFIGS), EMOTIONS]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    im = ax.imshow(tab.values, cmap="Blues", vmin=0, vmax=85, aspect="auto")
    ax.set_xticks(range(7), NOMS_FR, fontsize=11)
    ax.set_yticks(range(len(tab)), tab.index, fontsize=10)
    for i in range(tab.shape[0]):
        for j in range(7):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=10, color="white" if v > 50 else "#16202E")
    ax.set_title("F1 par émotion sur le test MELD (%), moyenne sur les graines disponibles", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.025, label="F1 (%)")
    fig.tight_layout()
    fig.savefig(FIG / "phase3_f1_par_emotion.png", dpi=150)
    plt.close(fig)

    # Figure 2 : matrices de confusion normalisées par ligne (vraie émotion)
    choix = ["Prototypes 270M (6 000)", "Prototypes Gemma-3-4B (6 000, graine 42)", "TP GPU Gemma-3-12B (complet, graine 42)"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8))
    for ax, nom in zip(axes, choix):
        m = matrices[nom]
        ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(7), NOMS_FR, rotation=45, ha="right", fontsize=10)
        ax.set_yticks(range(7), NOMS_FR, fontsize=10)
        ax.set_xlabel("Émotion prédite")
        ax.set_ylabel("Vraie émotion")
        ax.set_title(nom, fontsize=11)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if m[i, j] > 50 else "#16202E")
    fig.suptitle("Matrices de confusion (% de chaque vraie émotion)", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(FIG / "phase3_matrices_confusion.png", dpi=150)
    plt.close(fig)
    print(tab.round(1).to_string())


if __name__ == "__main__":
    main()
