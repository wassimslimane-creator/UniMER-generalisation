# Environnement de calcul

Tous les résultats du dépôt ont été obtenus dans l'environnement ci-dessous. Les versions sont celles relevées sur la machine au début du projet.

| Élément | Valeur |
|---|---|
| Système | Ubuntu 24.04.5 LTS |
| Carte graphique | AMD Radeon RX 6950 XT, 16 Gio (ROCm 6.4) |
| Python | 3.12.3 |
| torch | 2.9.1+rocm6.4 |
| transformers | 4.57.6 |
| peft | 0.22.0 |
| bitsandbytes | 0.50.2 (TP GPU et ablation C seulement) |
| accelerate | 1.16.0 |
| numpy | 2.5.5 |

Les analyses ajoutées dans `scripts/` (figures, analyse par émotion) ne demandent que `pandas`, `numpy`, `scikit-learn` et `matplotlib`, et tournent sans carte graphique.

## Points de version à connaître

- **`transformers` 4.57.6 et `AutoModel`** : avec cette version, `AutoModel.from_pretrained("google/gemma-3-270m-it")` ne charge aucun poids du modèle, sans message d'erreur. Les notebooks passent donc par `AutoModelForCausalLM(...).model` (voir [annexes/MODIFICATIONS.md](annexes/MODIFICATIONS.md#1-le-chargement-du-modèle)).
- **Gemma 3 et float16** : le flux interne de Gemma 3 dépasse la valeur maximale du float16 (65 504) ; les calculs en float16 donnent des NaN, quelle que soit la machine. Les notebooks calculent en float32 (version CPU, changement de LLM) ou en bf16 (TP GPU, Gemma-3-4B).
- **`peft` 0.22.0** émet un avertissement de dépréciation avec `transformers` < 5.6, sans effet sur les résultats.

## Calcul sur carte graphique plutôt que sur processeur

La version CPU a été exécutée sur la carte graphique pour gagner du temps (environ 35 s par entraînement au lieu d'environ 10 min). Le résultat a été contrôlé : à graine égale, la version exécutée sur processeur et celle exécutée sur carte graphique donnent des scores à moins de 1,5 point l'une de l'autre sur le test de 200 phrases, et la référence gelée est identique (voir [le rapport, section 2](RAPPORT.md#2-reproduction-de-la-version-cpu-étapes-1-à-6-de-lénoncé)).
