# Méthode statistique

Deux sources de hasard peuvent faire varier un score. Chacune est mesurée par son propre outil.

| Source de hasard | Ce qui change | Outil |
|---|---|---|
| L'**entraînement** | valeurs de départ des paramètres entraînés, ordre des exemples, dropout | **plusieurs graines** (42, 123, 456) |
| Le **choix des phrases de test** | les phrases qui se trouvent dans le test | **le bootstrap**, calculé après coup sur les prédictions sauvegardées |

## Les graines

- La **graine des données** vaut toujours 42 : toutes les variantes s'entraînent sur exactement les mêmes phrases.
- La **graine d'entraînement** prend les valeurs 42, 123 et 456. On donne alors la moyenne ± l'écart-type (écart-type d'échantillon, sur 3 valeurs).
- La référence gelée (modèle figé + régression logistique) ne dépend d'aucune graine d'entraînement : elle n'a qu'une valeur.
- Sur notre machine, à graine fixée, un entraînement en float32 est **déterministe** : relancé, il redonne les mêmes prédictions, à la prédiction près. Ce n'est pas le cas du TP GPU (4 bits, bf16), voir [MODIFICATIONS.md](MODIFICATIONS.md#5-tp-gpu--03_tp_gpuipynb).

## Le bootstrap

**Intervalle de confiance d'un score.** On tire au hasard, avec remise, 2 610 phrases parmi les 2 610 du test, et l'on recalcule le score à partir des prédictions déjà sauvegardées. On répète 1 000 fois. L'intervalle à 95 % va du 2,5ᵉ au 97,5ᵉ centile des 1 000 scores.

**Bootstrap apparié.** Pour comparer deux modèles A et B, chaque tirage est appliqué **aux deux modèles en même temps** : on calcule l'écart A − B sur les mêmes phrases. On obtient 1 000 écarts, un intervalle à 95 % de l'écart, et la part des tirages où A gagne. Les deux modèles étant notés sur les mêmes phrases, un tirage riche en phrases difficiles les pénalise tous les deux, et cet effet s'annule dans l'écart. Le bootstrap apparié est donc bien plus précis que la comparaison de deux intervalles calculés séparément.

Le bootstrap mesure seulement le hasard du test, pas celui de l'entraînement : il complète les graines, il ne les remplace pas.

## Les niveaux de preuve

| Niveau | Critère |
|---|---|
| **Démontré** | le résultat tient sur les 3 graines, et l'intervalle du bootstrap apparié exclut 0 à chaque graine ; ou il est démontré « pour une graine » quand une seule graine a été lancée et que l'intervalle exclut 0 |
| **Plausible** | le résultat est cohérent, mais repose sur une seule graine, sur un intervalle qui contient 0 pour une partie des graines, ou sur une cause qui n'a pas été isolée |
| **Spéculatif** | une hypothèse qui n'a pas été testée |

**Seuil pratique.** À 6 000 phrases, l'écart-type entre graines vaut environ 1 point de macro-F1. Sur une seule graine, un écart de moins de 2 points n'est donc pas interprétable, même si l'intervalle du bootstrap exclut 0.

## Les mesures

- **Exactitude** : part des phrases bien classées. Elle est dominée par la classe « neutre » (48,1 % du test).
- **F1 pondéré** : moyenne des F1 des 7 classes, pondérée par la taille de chaque classe ; encore dominé par « neutre ».
- **Macro-F1** : moyenne simple des F1 des 7 classes. Chaque émotion compte autant ; c'est la mesure principale.
- Pour situer les valeurs : sur le test de MELD, répondre toujours « neutre » donne 48,1 % d'exactitude et 9,3 % de macro-F1 ; tirer une émotion au hasard selon les proportions réelles donne 14,3 % de macro-F1.

Les calculs sont faits dans les cellules AJOUT des notebooks et dans les scripts de [scripts/](../scripts/).
