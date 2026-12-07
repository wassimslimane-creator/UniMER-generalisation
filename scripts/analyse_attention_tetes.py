"""Les têtes de classe regardent-elles des tokens différents ?

Lit les poids d'attention sauvegardés (10 phrases du test par configuration) et mesure,
pour chaque phrase, la distance de variation totale moyenne entre les 7 têtes
(0 = têtes identiques, 1 = têtes qui regardent des tokens totalement différents),
ainsi que la concentration de l'attention (entropie normalisée : 1 = attention uniforme).

Sortie : resultats/phase3/attention_tetes.csv
Usage, depuis la racine du dépôt : python scripts/analyse_attention_tetes.py
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
RES = RACINE / "resultats"

CONFIGS = {
    "Prototypes 270M (800, graine 42)": "phase1/attention/prototype_graine42.npz",
    "Prototypes 270M (6 000, graine 42)": "courbe/n6000/attention/prototype_graine42.npz",
    "Prototypes 270M (complet, graine 42)": "courbe/n_complet/attention/prototype_graine42.npz",
    "Prototypes Gemma-3-1B (6 000, graine 42)": "phase2/gemma-3-1b/graine42/attention/prototype_graine42.npz",
    "Prototypes Gemma-3-4B (6 000, graine 42)": "phase2/gemma-3-4b/graine42/attention/prototype_graine42.npz",
}


def mesures(chemin: Path) -> dict:
    """Distance moyenne entre têtes et entropie normalisée, moyennées sur les phrases."""
    z = np.load(chemin)
    alpha, masque = z["alpha"], z["attention_mask"].astype(bool)
    tv, ent = [], []
    for a, m in zip(alpha, masque):
        a = a[:, m]  # (7, T) sur les vrais tokens seulement
        a = a / a.sum(axis=1, keepdims=True)
        tv.append(np.mean([0.5 * np.abs(a[i] - a[j]).sum() for i, j in combinations(range(7), 2)]))
        h = -(a * np.log(a + 1e-12)).sum(axis=1) / np.log(a.shape[1])
        ent.append(h.mean())
    return {"n_phrases": len(alpha), "distance_moyenne_entre_tetes": float(np.mean(tv)),
            "entropie_normalisee": float(np.mean(ent))}


def main() -> None:
    lignes = []
    for nom, rel in CONFIGS.items():
        chemin = RES / rel
        if chemin.exists():
            lignes.append({"configuration": nom, **mesures(chemin)})
    df = pd.DataFrame(lignes).round(3)
    (RES / "phase3").mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "phase3" / "attention_tetes.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
