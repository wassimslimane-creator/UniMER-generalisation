# Données et résultats : où trouver quoi

Tous les résultats du rapport se retrouvent dans [resultats/](../resultats/). Ce document explique comment ce dossier est organisé et comment relire les fichiers.

## Organisation de `resultats/`

| Dossier | Contenu | Section du rapport |
|---|---|---|
| `phase1/` | version CPU telle quelle, 800 phrases, 3 graines (prototypes, tête unique, référence) | [2](../RAPPORT.md#2-reproduction-de-la-version-cpu-étapes-1-à-6-de-lénoncé) |
| `phase1/mlp/` | variante « une tête + MLP », 3 graines | 2 |
| `phase1/identite_arret/`, `phase1/nonreg_arret/` | contrôles de l'option d'arrêt anticipé | 2, 3 |
| `courbe/` | courbe d'apprentissage : 3 000, 6 000 et 9 989 phrases (graine 42 à la racine, graines 123 et 456 dans des sous-dossiers) | [3](../RAPPORT.md#3-pourquoi-la-version-cpu-échoue-t-elle-) |
| `courbe/synthese_3graines/` | moyennes, écarts-types et bootstrap de la courbe | 3 |
| `arret_anticipe/n6000/` | arrêt anticipé sur la validation, 6 000 phrases, 3 graines | 3 |
| `phase2/<modèle>/graine<g>/` | changement de modèle de langage, 6 000 phrases | [4](../RAPPORT.md#4-la-méthode-dépend-elle-du-modèle-de-langage-) |
| `phase2/synthese/` | moyennes, écarts-types et bootstrap de la phase 2 | 4 |
| `phase2/nonreg*_270m_graine42/` | contrôles de non-régression du notebook 02 | 4 |
| `phase4/tp_gpu/` | TP GPU, MELD complet, graine 42 | [5](../RAPPORT.md#5-pourquoi-les-versions-diffèrent-elles-) |
| `phase4/ablation/A/`, `B/`, `C/` | ablations : pondération, éléments du TP un à un, 4 bits | 3, 5 |
| `phase3/` | analyse par émotion et attention des têtes (calculée par les scripts, sans entraînement) | [6](../RAPPORT.md#6-quelles-émotions-posent-problème-) |
| `INDEX_PREDICTIONS.csv` | liste de tous les fichiers de prédictions, avec leur configuration | toutes |

Chaque dossier de lancement suit la même structure :

| Sous-dossier ou fichier | Contenu |
|---|---|
| `resultats.csv` | exactitude, F1 pondéré et macro-F1 de chaque variante, sur le test de 200 phrases et sur le test complet |
| `predictions/` | une ligne par phrase du test (format ci-dessous) |
| `tableaux/` | intervalles bootstrap, comparaisons appariées, rapport par classe, répartition des classes |
| `figures/` | matrices de confusion, carte d'attention d'un exemple, répartition des classes |
| `attention/` | poids d'attention de 10 phrases du test (`alpha` : phrases × 7 têtes × jetons) et jetons correspondants |

## Les fichiers de prédictions

Les noms suivent le modèle `<variante>_graine<g>_<test>.csv` :
- `variante` : `prototype`, `single` (tête unique), `single_mlp` (une tête + MLP), `reference` (modèle gelé + régression logistique, graine notée `-`) ou `tp` ;
- `test` : `test_200` (les 200 phrases de l'énoncé) ou `test_complet` (les 2 610 phrases du test de MELD).

| Colonne | Contenu |
|---|---|
| `dialogue_id`, `utterance_id` | identifiants de la phrase dans le test de MELD (`Dialogue_ID`, `Utterance_ID`) |
| `y_true` | émotion annotée |
| `y_pred` | émotion prédite (la plus probable) |
| `p_neutral` … `p_fear` | probabilités des 7 émotions (leur somme vaut 1) |

Tous les fichiers ont été vérifiés : nombre de lignes attendu (200 ou 2 610), aucun doublon, aucune valeur manquante, probabilités de somme 1, prédiction égale à l'émotion la plus probable, et vraies étiquettes identiques d'un fichier à l'autre.

**Recalculer un score** à partir d'un fichier :

```python
import pandas as pd
from sklearn.metrics import f1_score

d = pd.read_csv("resultats/phase2/gemma-3-1b/graine42/predictions/prototype_graine42_test_complet.csv")
print(f1_score(d.y_true, d.y_pred, average="macro"))  # macro-F1
```

## Les notebooks exécutés

Les notebooks de [notebooks/](../notebooks/) sont les versions de travail, avec leurs réglages par défaut. Chaque lancement a été fait sur une copie, exécutée de bout en bout ; ces copies, avec toutes leurs sorties, sont dans [notebooks/executes/](../notebooks/executes/), rangées selon la même arborescence que `resultats/`. Par exemple, les sorties de `resultats/phase2/gemma-3-1b/graine42/` ont été produites par `notebooks/executes/phase2/gemma-3-1b/graine42/02_changement_llm_execute_gemma-3-1b_graine42.ipynb`.

Les réglages propres à chaque lancement (graine, taille, option d'ablation) sont modifiés dans la copie exécutée elle-même, sur des lignes marquées `# [MODIF]`, ou passés par une variable d'environnement lue dans la cellule AJOUT de configuration (`UNIMER_RESULTATS` pour le dossier de sortie, par exemple). Ils sont visibles dans les premières sorties de chaque notebook exécuté.

## Les scripts

| Script | Rôle |
|---|---|
| [figures_rapport.py](../scripts/figures_rapport.py) | figures de synthèse du rapport, à partir des CSV |
| [analyse_phase3_par_emotion.py](../scripts/analyse_phase3_par_emotion.py) | F1, précision, rappel et confusions par émotion |
| [analyse_attention_tetes.py](../scripts/analyse_attention_tetes.py) | distance entre les têtes d'attention et entropie de l'attention |
| `analyse_ablation_A.py`, `_B.py`, `_C.py`, `analyse_tp_gpu.py` | synthèses et bootstrap des ablations et du TP |

Les scripts se lancent depuis la racine du dépôt (`python scripts/<nom>.py`), sans carte graphique.

## Les données MELD

Les fichiers `train_sent_emo.csv`, `dev_sent_emo.csv` et `test_sent_emo.csv` ne sont pas copiés dans ce dépôt : les notebooks les lisent directement depuis le dépôt officiel [declare-lab/MELD](https://github.com/declare-lab/MELD). Les fichiers de prédictions ne contiennent que les identifiants et les étiquettes, pas le texte des phrases.
