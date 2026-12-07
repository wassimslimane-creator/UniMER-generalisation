"""Produit les figures de synthèse du rapport à partir des CSV de resultats/.

Usage, depuis la racine du dépôt : python scripts/figures_rapport.py
Dépendances : pandas, matplotlib.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
RES = RACINE / "resultats"
FIG = RACINE / "figures"
BLEU, GRIS, ORANGE, BLEU_CLAIR, ENCRE = "#2D5BD3", "#6B7686", "#E07B39", "#8FA8E6", "#16202E"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def moy_et(cellule: str) -> tuple[float, float]:
    """Lit une cellule « 41.6 ± 1.0 »."""
    m, e = str(cellule).split("±")
    return float(m), float(e)


def fig_variantes_800() -> None:
    s = pd.read_csv(RES / "phase1/mlp/tableaux/synthese_moyenne_ecarttype.csv")
    s = s[s.jeu_test == "test_complet"].set_index("variante")
    ordre = [("reference", "Référence gelée", GRIS), ("prototype", "Prototypes", BLEU),
             ("single_mlp", "Une tête + MLP", BLEU_CLAIR), ("single", "Tête unique", "#C3D0F3")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (col, titre) in zip(axes, [("macro_f1", "Macro-F1 (%)"), ("exactitude", "Exactitude (%)")]):
        for i, (v, nom, c) in enumerate(ordre):
            m = s.loc[v, f"{col}_moy"] * 100
            e = s.loc[v, f"{col}_std"] * 100 if pd.notna(s.loc[v, f"{col}_std"]) else 0
            ax.bar(i, m, yerr=e, color=c, capsize=4)
            ax.text(i, m + e + 1, f"{m:.1f}", ha="center", color=ENCRE)
        ax.set_xticks(range(4), [o[1] for o in ordre], fontsize=10)
        ax.set_title(titre)
    fig.suptitle("Version CPU telle quelle : 800 phrases, test complet, moyenne ± écart-type sur 3 graines")
    fig.tight_layout()
    fig.savefig(FIG / "fig_variantes_800.png", dpi=150)
    plt.close(fig)


def fig_courbe() -> None:
    s = pd.read_csv(RES / "courbe/synthese_3graines/moyenne_ecarttype.csv")
    tailles = ["800", "3000", "6000", "complet"]
    x = [800, 3000, 6000, 9989]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for v, nom, c in [("prototype", "Prototypes", BLEU), ("single", "Tête unique", BLEU_CLAIR), ("reference", "Référence gelée", GRIS)]:
        sub = s[s.variante == v].set_index("N").loc[tailles]
        mes = [moy_et(c_) for c_ in sub.macro_f1]
        ax.errorbar(x, [m for m, _ in mes], yerr=[e for _, e in mes], marker="o", color=c, label=nom, capsize=4, lw=2.5)
        if v == "prototype":
            for xi, (m, _) in zip(x, mes):
                ax.annotate(f"{m:.1f}", (xi, m), textcoords="offset points", xytext=(0, 8), ha="center", color=c)
    ax.set_xscale("log")
    ax.set_xticks(x, ["800", "3 000", "6 000", "9 989"])
    ax.minorticks_off()
    ax.set_xlabel("Nombre de phrases d'entraînement (échelle log)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("Courbe d'apprentissage (Gemma-3-270M, 3 graines)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_courbe_apprentissage.png", dpi=150)
    plt.close(fig)


def fig_llm() -> None:
    m3 = pd.read_csv(RES / "phase2/synthese/moyenne_ecarttype.csv")
    g42 = pd.read_csv(RES / "phase2/synthese/scores_graine42_avec_4b.csv")
    tp = pd.read_csv(RES / "phase4/tp_gpu/synthese/scores_graine42.csv")
    modeles = [("roberta-base", "RoBERTa\n125M"), ("gemma-3-270m", "Gemma\n270M"), ("qwen3-0.6b", "Qwen3\n0,6B"),
               ("gemma-3-1b", "Gemma\n1B"), ("gemma-3-4b", "Gemma\n4B*")]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, (m, nom) in enumerate(modeles):
        if m == "gemma-3-4b":
            r = g42[(g42.modele == m) & (g42.variante == "reference")].mf1.iloc[0]
            p, e = g42[(g42.modele == m) & (g42.variante == "prototype")].mf1.iloc[0], 0
        else:
            r = moy_et(m3[(m3.modele == m) & (m3.variante == "reference")].macro_f1.iloc[0])[0]
            p, e = moy_et(m3[(m3.modele == m) & (m3.variante == "prototype")].macro_f1.iloc[0])
        ax.bar(i - 0.2, r, 0.36, color=GRIS, label="Référence gelée" if i == 0 else None)
        ax.bar(i + 0.2, p, 0.36, yerr=e if e else None, color=BLEU, capsize=4, label="Prototypes (recette CPU, 6 000 phrases)" if i == 0 else None)
        ax.text(i - 0.2, r + 1, f"{r:.1f}", ha="center", fontsize=10, color=ENCRE)
        ax.text(i + 0.2, p + e + 1, f"{p:.1f}", ha="center", fontsize=10, color=ENCRE, fontweight="bold")
    t = tp.macro_f1.iloc[0]
    ax.bar(5, t, 0.5, color=ORANGE, label="TP GPU (moyenne, MELD complet)")
    ax.text(5, t + 1, f"{t:.1f}", ha="center", fontsize=10, color=ENCRE, fontweight="bold")
    ax.axhline(54.6, ls="--", color=ENCRE, lw=1.2)
    ax.text(5.4, 55.6, "Article, sans prototypes ni vidéo : 54,6", ha="right", fontsize=10)
    ax.set_xticks(range(6), [n for _, n in modeles] + ["TP GPU\n12B (4 bits)"])
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 72)
    ax.set_title("Macro-F1 par modèle de langage, rangés par taille (* : une seule graine)")
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_llm.png", dpi=150)
    plt.close(fig)


def fig_ablation_A() -> None:
    s = pd.read_csv(RES / "phase4/ablation/A/synthese/moyenne_ecarttype.csv", index_col=0)
    emos = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
    noms = ["neutre", "joie", "surprise", "colère", "tristesse", "dégoût", "peur"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [3, 1.3]})
    ax = axes[0]
    for k, (lig, nom, c) in enumerate([("E0 (avec pondération)", "Avec pondération", BLEU),
                                         ("A (sans pondération)", "Sans pondération", GRIS)]):
        mes = [moy_et(s.loc[lig, f"f1_{e}"]) for e in emos]
        ax.bar([i + (k - 0.5) * 0.38 for i in range(7)], [m for m, _ in mes], 0.38,
               yerr=[e for _, e in mes], color=c, capsize=3, label=nom)
    ax.set_xticks(range(7), noms)
    ax.set_ylabel("F1 (%)")
    ax.set_title("F1 par émotion")
    ax.legend(frameon=False)
    ax = axes[1]
    vals = [moy_et(s.loc["E0 (avec pondération)", "part_disgust_fear"])[0],
            moy_et(s.loc["A (sans pondération)", "part_disgust_fear"])[0], 4.5]
    ax.bar(range(3), vals, color=[BLEU, GRIS, ENCRE])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"{v:.1f} %", ha="center")
    ax.set_xticks(range(3), ["Avec", "Sans", "Réalité"])
    ax.set_ylim(0, 19)
    ax.set_title("Part prédite dégoût + peur")
    fig.suptitle("Ablation A : sans pondération des classes (Gemma-3-270M, 6 000 phrases, 3 graines)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_ablation_A.png", dpi=150)
    plt.close(fig)


def fig_ablation_B() -> None:
    b = pd.read_csv(RES / "phase4/ablation/B/synthese/bootstrap_apparie_contre_E0.csv")
    b = b[b.mesure == "macro_f1"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.axvspan(-2, 2, color="#ECEFF4", label="± 2 points : non interprétable (une graine)")
    ax.axvline(0, color=GRIS, lw=1)
    for i, r in enumerate(b.itertuples()):
        c = ORANGE if r.ic_haut < -2 else GRIS
        ax.errorbar(r.ecart, i, xerr=[[r.ecart - r.ic_bas], [r.ic_haut - r.ecart]], fmt="o", color=c, capsize=4, ms=7)
        ax.text(r.ic_bas - 0.6, i, f"{r.ecart:+.1f}".replace(".", ","), ha="right", va="center", fontsize=10)
    ax.set_yticks(range(len(b)), b.marche)
    ax.set_xlim(-34, 4)
    ax.set_xlabel("Écart de macro-F1 avec la version CPU de départ (points), IC bootstrap à 95 %")
    ax.set_title("Ablation B : un élément du TP à la fois (270M, 6 000 phrases, graine 42)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation_B.png", dpi=150)
    plt.close(fig)


def copies() -> None:
    """Figures déjà produites par les notebooks, recopiées sous un nom stable."""
    paires = {
        "phase1/figures/repartition_classes.png": "fig_repartition_classes.png",
        "phase1/figures/confusion_prototype_graine42_test_complet.png": "fig_confusion_prototypes_800.png",
        "phase1/figures/attention_prototype_graine42_exemple0.png": "fig_attention_exemple.png",
    }
    for src, dst in paires.items():
        shutil.copy2(RES / src, FIG / dst)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_variantes_800()
    fig_courbe()
    fig_llm()
    fig_ablation_A()
    fig_ablation_B()
    copies()
    print("Figures écrites dans", FIG)
