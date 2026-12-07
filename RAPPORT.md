# UniMER est-il généralisable ? Rapport

Ce rapport évalue si la méthode UniMER (Qin et Anastasiu, EMNLP 2026) se généralise quand on change le modèle de langage, la quantité de données ou la version du pipeline. Tout le travail porte sur MELD en texte seul.

> **En bref**
> - La version CPU, telle quelle (800 phrases), fait **moins bien** qu'un modèle gelé suivi d'une régression logistique. La cause est la **quantité de données** : dès 3 000 phrases, UniMER dépasse cette référence d'environ 15 à 18 points de macro-F1. *(démontré, 3 graines)*
> - Avec la même recette, la méthode **se généralise à 5 modèles de langage** (de RoBERTa-base à Gemma-3-4B) : +13 à +24 points de macro-F1 sur leur propre référence gelée. La macro-F1 progresse avec la taille du modèle. *(démontré ; Gemma-3-4B sur une graine)*
> - Le TP GPU, avec un modèle de 12 milliards de paramètres, obtient une macro-F1 **plus basse** que Gemma-3-4B avec la recette de la version CPU. Les ablations attribuent l'écart aux choix d'entraînement (tête, calendrier du taux d'apprentissage, budget), pas à la quantification. *(plausible)*
> - La pondération des classes **cause** la sur-prédiction des émotions rares, sans améliorer la macro-F1. Le dégoût et la peur restent les émotions les plus difficiles pour tous les modèles. *(démontré pour la pondération ; plausible pour le reste)*

Les niveaux de preuve (démontré, plausible, spéculatif) sont définis dans [annexes/METHODE_STATISTIQUE.md](annexes/METHODE_STATISTIQUE.md). Chaque section se termine par une ligne **Sources** qui renvoie aux notebooks et aux fichiers de résultats.

## Table des matières

1. [Contexte et protocole](#1-contexte-et-protocole)
2. [Reproduction de la version CPU (étapes 1 à 6 de l'énoncé)](#2-reproduction-de-la-version-cpu-étapes-1-à-6-de-lénoncé)
3. [Pourquoi la version CPU échoue-t-elle ?](#3-pourquoi-la-version-cpu-échoue-t-elle-)
4. [La méthode dépend-elle du modèle de langage ?](#4-la-méthode-dépend-elle-du-modèle-de-langage-)
5. [Pourquoi les versions diffèrent-elles ?](#5-pourquoi-les-versions-diffèrent-elles-)
6. [Quelles émotions posent problème ?](#6-quelles-émotions-posent-problème-)
7. [Conclusion et limites](#7-conclusion-et-limites)

---

## 1. Contexte et protocole

> **En bref.** UniMER adapte un modèle de langage figé avec LoRA et résume chaque phrase avec une tête d'attention par émotion (les « prototypes »). Nous comparons trois versions du pipeline sur le même test : les 2 610 phrases du test de MELD.

### UniMER en une figure

Le modèle de langage reste figé ; seuls les adaptateurs LoRA, les prototypes, le MLP et la couche de sortie sont entraînés. La perte est une entropie croisée pondérée par classe (nombre effectif d'exemples, β = 0,9999), avec un lissage des étiquettes de 0,15 et un terme KL vers la distribution uniforme (λ = 0,02).

![Calcul d'une tête de classe](figures/schema_tete_prototype.svg)

### Les trois versions comparées

| | Article | TP GPU | Version CPU |
|---|---|---|---|
| Modèle | Gemma-3-12B, bf16 | Gemma-3-12B en 4 bits (NF4) | Gemma-3-270M, float32 |
| Entrée | texte + résumé vidéo | texte seul, noms des locuteurs | texte seul |
| Contexte / longueur max | 40 phrases / 1 024 jetons | 8 phrases / 512 jetons | 3 phrases / 128 jetons |
| LoRA | r = 64, attention + FFN | r = 64, attention + FFN | r = 8, attention seule |
| Tête | 7 prototypes | moyenne + couche linéaire | 7 prototypes |
| Terme KL | oui | non | oui |
| Entraînement | lr 5e-5, cosinus, lot 48, 1 époque, arrêt anticipé | lr 5e-5 constant, lot 48, 1 époque | lr 1e-4, cosinus, lot 8, 3 époques |
| Données d'entraînement | MELD complet (9 989) | MELD complet (9 989) | 800 phrases tirées au hasard |

### Protocole commun

- **Test** : toujours les 2 610 phrases du test de MELD, pour que tous les résultats soient comparables. Les résultats sur les 200 phrases de l'énoncé sont aussi sauvegardés.
- **Graines** : 3 graines d'entraînement (42, 123, 456) pour les résultats principaux ; les phrases d'entraînement sont toujours tirées avec la graine 42.
- **Comparaisons** : bootstrap apparié de 1 000 tirages sur le test, graine par graine (voir [annexes/METHODE_STATISTIQUE.md](annexes/METHODE_STATISTIQUE.md)).
- **Mesure principale** : la macro-F1, qui donne le même poids aux 7 émotions. L'exactitude est trompeuse ici : répondre toujours « neutre » donne déjà 48,1 %.
- **Fidélité au code d'origine** : les notebooks de travail sont des copies des notebooks d'origine. Les cellules d'origine sont conservées, les ajouts sont dans des cellules titrées « AJOUT », et chaque ligne modifiée porte un commentaire `# [MODIF]` ([annexes/MODIFICATIONS.md](annexes/MODIFICATIONS.md)).

**Sources** : [originaux/](originaux/) · [notebooks/](notebooks/) · [environnement.md](environnement.md)

---

## 2. Reproduction de la version CPU (étapes 1 à 6 de l'énoncé)

> **En bref.** Sur 800 phrases, après correction du chargement du modèle, les trois variantes entraînées restent **sous la référence gelée** : macro-F1 de 18,0 pour les prototypes contre 21,5 pour la référence. Les prototypes battent néanmoins la tête unique et la variante « une tête + MLP ». *(démontré, 3 graines)*

![Version CPU, 800 phrases](figures/fig_variantes_800.png)

| Variante (test complet, 3 graines) | Exactitude | F1 pondéré | Macro-F1 |
|---|---|---|---|
| Référence gelée + régression logistique | 38,1 | 37,4 | **21,5** |
| Prototypes | 20,2 ± 1,7 | 24,6 ± 1,3 | 18,0 ± 1,2 |
| Une tête + MLP (variante ajoutée) | 14,0 ± 1,1 | 17,0 ± 1,2 | 14,1 ± 0,5 |
| Tête unique | 11,3 ± 1,7 | 13,7 ± 2,1 | 11,4 ± 1,4 |

<details>
<summary><b>Étape 1 : données et répartition des classes</b></summary>

Le sous-ensemble d'entraînement compte 800 phrases sur 9 989 (8 %), tirées au hasard avec la graine 42, sans rééquilibrage.

| Émotion | Entraînement (800) | Test (200) | Test complet (2 610) | Article, MELD complet (tableau 2) |
|---|---|---|---|---|
| Neutre | 385 | 97 | 1 256 | 4 710 |
| Joie | 137 | 24 | 402 | 1 743 |
| Surprise | 90 | 24 | 281 | 1 205 |
| Colère | 97 | 31 | 345 | 1 109 |
| Tristesse | 52 | 20 | 208 | 683 |
| Dégoût | 21 | 2 | 68 | 271 |
| Peur | 18 | 2 | 50 | 268 |

Le déséquilibre est conservé volontairement : c'est le problème que la méthode prétend traiter, et le test réel est déséquilibré de la même façon. Le test de 200 phrases ne contient que 2 exemples de dégoût et 2 de peur : c'est pourquoi tous les résultats sont donnés sur le test complet.

![Répartition des classes](figures/fig_repartition_classes.png)
</details>

<details>
<summary><b>Étape 2 : trois exemples d'entrée commentés</b></summary>

1. **Contexte vide** (première phrase d'un dialogue, entraînement, émotion : neutre)
   `[CTX] none [UTT] also I was the point person on my company’s transition from the KL-5 to GR-6 system. [SEP]`
   Aucune phrase ne précède : le code écrit `none`. Le modèle doit décider à partir de la phrase seule.
2. **Contexte calme, phrase ambiguë** (entraînement, émotion : neutre)
   `[CTX] He’s a keeper. How are you feeling? Oh, I’m fine. [UTT] Can I just say, I really admire what you’re doing. Just raising her all alone. [SEP]`
   Le mot « admire » évoque la joie, mais l'annotation est « neutre » : le ton compte autant que les mots, et le texte seul ne le transmet pas.
3. **Contexte chargé d'autres émotions** (test, émotion : peur)
   `[CTX] Ross, tonight was about the two of you getting along.  Oh, would you just see my chiropractor, already. Yeah, I’m gonna go to a doctor who went to school in a mini-mall. Hey Pheebs, what are you doing? [UTT] I’m, I’m freaking out! [SEP]`
   Le contexte contient de la colère et du dégoût (exprimés par d'autres personnages) ; la phrase elle-même signale la peur. Les noms des locuteurs ne sont pas donnés : le modèle ne sait pas qui parle. L'ajout des noms a été testé (ablation B3) et ne change pas le score.
</details>

<details>
<summary><b>Étape 3 : référence sans adaptation</b></summary>

| Test | Exactitude | F1 pondéré | Macro-F1 |
|---|---|---|---|
| 200 phrases | 39,5 | 38,6 | 23,5 |
| Test complet | 38,1 | 37,4 | 21,5 |

L'exactitude est presque deux fois plus haute que la macro-F1 parce que la référence prédit surtout « neutre » (50 % de ses prédictions) : elle a raison sur la classe majoritaire et se trompe presque toujours sur les classes rares (F1 de 8,1 pour le dégoût, 2,9 pour la peur).
</details>

<details>
<summary><b>Étape 4 : LoRA</b></summary>

- **Paramètres entraînables (LoRA seul)** : 737 280 sur 268 835 456, soit **0,27 %**. Avec les prototypes, le MLP et la couche de sortie : 4 061 319.
- **LoRA, en quelques mots** : au lieu de modifier une grande matrice de poids W, on lui ajoute une correction de faible rang ΔW = B·A, où A et B sont deux petites matrices (rang 8). Le modèle d'origine reste figé, et seules A et B apprennent. On adapte ainsi le modèle à la tâche avec une fraction des paramètres et de la mémoire.
- **Pourquoi B est initialisé à zéro** : au départ, ΔW = B·A = 0, donc le modèle adapté est exactement le modèle d'origine. L'entraînement part de ce que le modèle sait déjà, au lieu de perturber ses représentations par un bruit aléatoire. A est aléatoire pour que B reçoive un gradient dès le premier pas (au premier pas, seule la moitié des matrices LoRA, les B, reçoit un gradient, ce que nous avons observé dans le TP GPU).
</details>

<details>
<summary><b>Étape 5 : pooling par prototypes, tests et poids de classes</b></summary>

- **Code** : classes `PrototypeAttentionPooling` et `SingleHeadAttentionPooling` dans [notebooks/01_version_cpu.ipynb](notebooks/01_version_cpu.ipynb) ; la variante ajoutée `SingleHeadMLPAttentionPooling` (une tête + MLP) sert à séparer l'effet des 7 têtes de celui du MLP.
- **Tests de vérification** (sortie du notebook) : chaque classe somme à 1 sur les jetons (`[1. 1. 1. 1. 1. 1. 1.]`), et le poids donné au remplissage vaut 0,0.
- **Paramètres du pooling** : 3 319 552 pour les prototypes + MLP, 861 568 pour une tête + MLP.
- **Poids de classes** (nombre effectif d'exemples, β = 0,9999, 800 phrases) :

| Neutre | Joie | Surprise | Colère | Tristesse | Dégoût | Peur |
|---|---|---|---|---|---|---|
| 0,12 | 0,33 | 0,51 | 0,47 | 0,88 | 2,17 | 2,53 |

Une erreur sur la peur coûte donc environ 21 fois plus qu'une erreur sur « neutre ». Le schéma du calcul pour une classe est donné en [section 1](#1-contexte-et-protocole).
</details>

<details>
<summary><b>Étape 6 : résultats détaillés, rapport par classe et attention</b></summary>

**Test de 200 phrases (3 graines)** : prototypes 20,3 ± 1,3 / 26,1 ± 1,3 / 18,0 ± 1,0 ; tête unique 11,0 ± 0,5 / 14,3 ± 0,3 / 11,1 ± 0,6 ; une tête + MLP 14,5 ± 1,0 / 18,0 ± 1,7 / 14,7 ± 1,3 (exactitude / F1 pondéré / macro-F1).

**Bootstrap apparié, macro-F1, graines 42 / 123 / 456** (test complet) :

| Comparaison | Écart (points) | Tirages gagnés par la première variante |
|---|---|---|
| Prototypes − tête unique | +6,5 / +5,5 / +7,6 | 100 % à chaque graine |
| Prototypes − une tête + MLP | +5,2 / +3,5 / +3,1 | 100 % à chaque graine |
| Une tête + MLP − tête unique | +1,4 / +2,0 / +4,5 | 95 à 100 % |
| Prototypes − référence gelée | −2,1 / −4,5 / −3,9 | 0 à 2 % |

Le gain des prototypes ne vient donc pas du seul MLP. Mais les prototypes ont environ 4 fois plus de paramètres (3,3 M contre 0,8 M) : l'effet de la capacité n'est pas isolé.

**Sur-prédiction des émotions rares** : le dégoût et la peur représentent 4,5 % du test, mais 34 à 49 % des prédictions des prototypes et 53 à 65 % de celles de la tête unique. Le modèle est très peu sûr de lui : ses probabilités moyennes restent proches de 1/7.

**Matrice de confusion des prototypes** (graine 42, test complet) :

![Matrice de confusion, prototypes, 800 phrases](figures/fig_confusion_prototypes_800.png)

**Les têtes regardent-elles des jetons différents ?** Très peu. Sur l'exemple ci-dessous, les 7 têtes ont des cartes d'attention presque identiques et presque uniformes. Mesuré sur 10 phrases du test, la distance moyenne entre deux têtes (variation totale, de 0 à 1) vaut 0,07, et l'entropie normalisée de l'attention vaut 0,998 (1 = attention uniforme). Ce constat se retrouve avec plus de données et avec des modèles plus grands (section 6).

![Attention des têtes de classe](figures/fig_attention_exemple.png)

**Exécution sur processeur et sur carte graphique** : à la graine 42 et sur le test de 200 phrases, la version exécutée sur processeur donne 22,0 / 27,3 / 18,9 pour les prototypes et 11,5 / 15,1 / 11,6 pour la tête unique, contre 20,5 / 26,3 / 17,7 et 11,0 / 14,5 / 11,8 sur carte graphique. La référence est identique (39,5 / 38,6 / 23,5). Les écarts restent sous 1,5 point, du même ordre que la dispersion entre graines.

**Comparaison avec l'article** : l'article obtient 70,7 ± 0,4 d'exactitude et 57,3 ± 1,3 de macro-F1 sur MELD (moyenne sur 5 graines). L'écart n'est pas interprétable à ce stade : modèle 45 fois plus petit, 12 fois moins de données, pas de vidéo.
</details>

**Sources** : [notebooks/01_version_cpu.ipynb](notebooks/01_version_cpu.ipynb) · [notebooks/executes/phase1/](notebooks/executes/phase1/) · [resultats/phase1/](resultats/phase1/) · [notebooks/00_version_cpu_correctif_chargement.ipynb](notebooks/00_version_cpu_correctif_chargement.ipynb) (exécution sur processeur)

---

## 3. Pourquoi la version CPU échoue-t-elle ?

> **En bref.** L'échec venait de la **quantité de données**, pas de l'architecture : dès 3 000 phrases, les prototypes dépassent la référence de 15 points de macro-F1. La **pondération des classes** explique la sur-prédiction des émotions rares, sans améliorer la macro-F1. *(démontré, 3 graines)*

### Plus de données : la courbe d'apprentissage

![Courbe d'apprentissage](figures/fig_courbe_apprentissage.png)

| Phrases d'entraînement | Référence gelée | Prototypes | Tête unique | Prototypes − référence |
|---|---|---|---|---|
| 800 | 21,5 | 18,0 ± 1,2 | 11,4 ± 1,4 | −3,5 |
| 3 000 | 22,5 | 38,0 ± 0,5 | 26,1 ± 6,2 | +15,4 |
| 6 000 | 23,3 | 41,6 ± 1,0 | 38,2 ± 1,7 | +18,3 |
| 9 989 (complet) | 26,7 | 44,2 ± 0,5 | 42,5 ± 0,4 | +17,4 |

*Macro-F1 (%), test complet, moyenne ± écart-type sur 3 graines. Seule la taille d'entraînement change ; les autres réglages sont ceux de la version CPU.*

- L'avantage des prototypes sur la tête unique **diminue quand les données augmentent** : +6,6, +11,8, +3,3 puis +1,7 points. Au jeu complet, il est du même ordre que le +1,4 rapporté par l'article sur MELD. *(plausible ; au jeu complet, l'intervalle contient 0 pour 2 graines sur 3)*
- Les prototypes sont **plus stables** d'une graine à l'autre quand les données sont limitées : écart-type de 0,5 contre 6,2 pour la tête unique à 3 000 phrases. *(plausible)*
- **Taille de travail pour la suite : 6 000 phrases.** Elles donnent 2,6 points de macro-F1 de moins que le jeu complet (démontré), pour environ 40 % de calcul en moins. Ce choix vaut pour des comparaisons relatives, à taille égale.

<details>
<summary><b>Détails : émotions rares, confiance et bootstrap par graine</b></summary>

| Phrases | F1 dégoût (prototypes) | F1 peur (prototypes) | Part prédite dégoût + peur (prototypes) |
|---|---|---|---|
| 800 | 8,9 ± 0,7 | 3,7 ± 0,4 | 43,7 % |
| 3 000 | 15,0 ± 1,2 | 8,5 ± 0,8 | 20,3 % |
| 6 000 | 15,1 ± 3,1 | 15,3 ± 0,5 | 16,2 % |
| 9 989 | 22,3 ± 2,4 | 16,1 ± 1,7 | 13,2 % |

La part réelle du dégoût et de la peur dans le test est de 4,5 %. La probabilité maximale moyenne prédite passe de 0,27 à 0,41 entre 800 phrases et le jeu complet (graine 42) : le modèle sort d'un régime presque uniforme. À 6 000 phrases, l'avantage des prototypes sur la tête unique est net pour le dégoût et la peur (environ +7 points de F1, intervalles excluant 0 pour 5 comparaisons sur 6). Le bootstrap apparié de chaque graine et de chaque taille est dans [resultats/courbe/synthese_3graines/bootstrap_par_graine.csv](resultats/courbe/synthese_3graines/bootstrap_par_graine.csv).
</details>

### La pondération des classes (ablation A)

![Ablation A](figures/fig_ablation_A.png)

| 270M, 6 000 phrases, 3 graines | Avec pondération | Sans pondération |
|---|---|---|
| Exactitude | 54,3 ± 1,2 | 65,1 ± 0,5 |
| F1 pondéré | 57,4 ± 0,8 | 62,3 ± 0,4 |
| Macro-F1 | 41,6 ± 1,0 | 42,6 ± 0,9 |
| Part prédite dégoût + peur (réel : 4,5 %) | 16,2 % | 1,1 % |
| Part prédite neutre (réel : 48,1 %) | 35,3 % | 58,8 % |

- La pondération **cause** la sur-prédiction : sans elle, le biais s'inverse et le dégoût et la peur ne sont presque plus prédits. Aucune des deux versions ne retrouve la vraie répartition. *(démontré)*
- Elle coûte 10,8 points d'exactitude **sans gain de macro-F1** : l'écart (+1,0 sans pondération) a un intervalle qui contient 0 aux 3 graines. À cette échelle, la pondération déplace les erreurs d'une classe à l'autre sans améliorer la mesure qu'elle vise. *(démontré pour ce réglage : 270M, 6 000 phrases)*
- Le mécanisme : la perte pèse chaque erreur selon la **vraie** émotion. Rater une vraie peur coûte environ 15 à 20 fois plus cher que prédire « peur » à tort sur une phrase neutre ; en cas de doute, le modèle a donc intérêt à prédire l'émotion rare.
- L'article n'ablate pas la pondération sur MELD : ce résultat est propre à ce travail.

### Plus d'époques : l'arrêt anticipé

Nous avons entraîné jusqu'à 10 époques, en gardant la meilleure selon la macro-F1 du jeu de validation de MELD (patience de 3, comme l'article), sur 6 000 phrases et 3 graines.

| Variante | 3 époques | Arrêt anticipé | Écart (bootstrap, graines 42 / 123 / 456) |
|---|---|---|---|
| Prototypes | 41,6 ± 1,0 | 40,4 ± 0,7 | −1,5 / −1,3 / −0,8 (intervalles contenant 0) |
| Tête unique | 38,2 ± 1,7 | 40,4 ± 2,0 | +2,5 / +2,0 / +1,8 (intervalles au-dessus de 0) |

L'arrêt anticipé aide la tête unique, pas les prototypes ; les deux finissent au même niveau (écart moyen 0,0). Lecture proposée : les prototypes n'atteignent pas un meilleur plafond, mais ils l'atteignent **plus vite et plus régulièrement**. *(plausible)* Deux limites : la validation ne contient que 22 phrases de dégoût et 40 de peur, ce qui rend le choix de la meilleure époque bruité ; et le calendrier du taux d'apprentissage est calculé sur 10 époques, ce qui mêle « plus d'époques » et « décroissance plus lente du taux ».

**Sources** : [resultats/courbe/](resultats/courbe/) · [resultats/phase4/ablation/A/](resultats/phase4/ablation/A/) · [resultats/arret_anticipe/](resultats/arret_anticipe/) · [notebooks/executes/courbe/](notebooks/executes/courbe/) · [notebooks/02_changement_llm.ipynb](notebooks/02_changement_llm.ipynb) (option `PONDERATION`)

---

## 4. La méthode dépend-elle du modèle de langage ?

> **En bref.** Non : avec la même recette, UniMER gagne **+13 à +24 points** de macro-F1 sur la référence gelée de chacun des 5 modèles testés, y compris un encodeur qui n'est pas un LLM. La macro-F1 progresse avec la taille (Gemma 270M → 1B → 4B). *(démontré sur 3 graines ; 4B sur une graine)*

![Macro-F1 par modèle de langage](figures/fig_llm.png)

| Modèle (6 000 phrases) | Référence gelée : macro-F1 / exactitude | Prototypes : macro-F1 / exactitude | Gain en macro-F1 |
|---|---|---|---|
| RoBERTa-base (125M, encodeur) | 28,4 / 54,2 | 41,2 ± 0,4 / 50,9 ± 1,0 | +12,8 |
| Gemma-3-270M | 23,3 / 41,8 | 41,6 ± 1,0 / 54,3 ± 1,2 | +18,3 |
| Qwen3-0.6B | 24,2 / 39,8 | 44,3 ± 0,6 / 57,5 ± 0,4 | +20,0 |
| Gemma-3-1B | 25,5 / 41,0 | 45,5 ± 0,6 / 57,9 ± 0,2 | +19,9 |
| Gemma-3-4B (graine 42 seule) | 25,0 / 42,6 | 48,7 / 61,8 | +23,7 |

*Réglages communs : recette de la version CPU (3 époques, lr 1e-4, LoRA r = 8 sur l'attention, prototypes), 6 000 phrases, sans adaptation par modèle.*

- **Axe taille (Gemma)** : 270M → 1B : +3,8 points de macro-F1 et +3,6 d'exactitude, intervalles au-dessus de 0 aux 3 graines *(démontré)*. 1B → 4B : +3,7 points à la graine 42 (intervalle [1,8 ; 5,7]) *(démontré pour cette graine)*. Pas de plafond visible dans cette gamme.
- **Axe type** : Qwen3-0.6B gagne +2,6 points sur Gemma-3-270M, mais l'écart n'est net que sur 2 graines sur 3, et Qwen est aussi deux fois plus gros *(plausible)*. RoBERTa-base, plus petit, atteint la même macro-F1 que Gemma-3-270M (écart −0,4, intervalles contenant 0) : la méthode n'a pas besoin d'un LLM génératif *(plausible)*.
- **Lecture transversale** : rangés par taille, tous types confondus, les modèles progressent régulièrement (41,2 → 41,6 → 44,3 → 45,5 → 48,7). La taille semble compter davantage que la famille. *(plausible, 5 points seulement)*

<details>
<summary><b>Comment lire « score brut » et « gain »</b></summary>

Le gain sur la référence gelée dépend de la force de cette référence. RoBERTa a le gain le plus faible (+12,8) parce que sa référence est la plus forte en exactitude (54,2), en prédisant « neutre » 68,8 % du temps et presque jamais le dégoût ou la peur (0,4 %). Avec les prototypes, RoBERTa échange de l'exactitude (−3,3) contre les classes rares (+12,8 de macro-F1). Il faut donc lire le score brut et le gain ensemble, sans privilégier l'un des deux.
</details>

<details>
<summary><b>Détails : émotions rares, bootstrap et limites</b></summary>

| Modèle | F1 dégoût | F1 peur | Part prédite dégoût + peur |
|---|---|---|---|
| RoBERTa-base | 18,4 ± 2,9 | 13,4 ± 0,6 | 17,5 % |
| Gemma-3-270M | 15,1 ± 3,1 | 15,3 ± 0,5 | 16,2 % |
| Qwen3-0.6B | 22,1 ± 0,9 | 17,2 ± 1,8 | 12,7 % |
| Gemma-3-1B | 24,0 ± 1,2 | 19,7 ± 1,1 | 13,2 % |
| Gemma-3-4B (graine 42) | 28,3 | 21,4 | 10,0 % |

Comparaisons appariées avec Gemma-3-270M (macro-F1, graines 42 / 123 / 456) : Gemma-3-1B +2,2 / +4,9 / +4,4 ; Qwen3-0.6B +0,8 / +3,4 / +3,8 ; RoBERTa-base −1,6 / −0,4 / +0,9.

Limites :
- les paramètres des prototypes croissent avec le carré de la taille cachée (4,8 M pour RoBERTa, 52,6 M pour le 4B) : comparer les modèles, c'est aussi comparer des têtes de tailles différentes ;
- la recette est celle de la version CPU, pensée pour le 270M, et n'a pas été adaptée à chaque modèle ;
- Gemma-3-4B a été exécuté en bf16 (le float32 ne tient pas en 16 Go), les autres modèles en float32 ;
- Gemma-3-4B n'a qu'une graine.
</details>

**Sources** : [resultats/phase2/](resultats/phase2/) · [resultats/phase2/synthese/](resultats/phase2/synthese/) · [notebooks/02_changement_llm.ipynb](notebooks/02_changement_llm.ipynb) · [notebooks/executes/phase2/](notebooks/executes/phase2/)

---

## 5. Pourquoi les versions diffèrent-elles ?

> **En bref.** Le TP GPU (Gemma-3-12B, MELD complet) obtient 42,4 de macro-F1, à 12 points de la ligne de l'article qui lui correspond (54,6) et en dessous de Gemma-3-4B avec la recette de la version CPU (48,7). Les ablations désignent les **choix d'entraînement** (tête, calendrier du taux, budget) ; ni la quantification en 4 bits, ni le format d'entrée, ni le terme KL, ni la configuration de LoRA ne pèsent de façon visible. *(plausible)*

### Le TP GPU face à l'article et à la version CPU

| Version (test complet) | Exactitude | F1 pondéré | Macro-F1 |
|---|---|---|---|
| Article, tableau 7 : sans prototypes ni résumé vidéo (graine 42) | 69,9 | 69,3 | 54,6 |
| **TP GPU** (Gemma-3-12B en 4 bits, moyenne, MELD complet, graine 42) | **62,0** [60,1 ; 64,0] | **60,9** [58,8 ; 62,9] | **42,4** [40,1 ; 44,7] |
| Version CPU, Gemma-3-4B, prototypes (6 000 phrases, graine 42) | 61,8 | 63,4 | 48,7 |
| Version CPU, Gemma-3-270M, prototypes (MELD complet, 3 graines) | 57,4 | 59,6 | 44,2 |

La ligne « sans prototypes ni résumé vidéo » du tableau 7 de l'article est le meilleur point de comparaison pour le TP, qui n'a ni l'un ni l'autre. Le TP a la même exactitude que Gemma-3-4B (écart +0,2, intervalle [−1,7 ; 2,1]), mais une **macro-F1 nettement plus basse** (−6,3, intervalle [−8,7 ; −3,8]). Face à Gemma-3-270M sur le jeu complet, il gagne en exactitude (+5,6, [3,6 ; 7,6]), surtout grâce à la classe neutre, sans différence nette en macro-F1 (−1,5, [−3,9 ; 1,0]). *(un seul lancement du TP)*

### Ce qui distingue la version CPU du TP (ablation B)

Nous partons de la version CPU (Gemma-3-270M, 6 000 phrases, graine 42 : macro-F1 de 42,8) et changeons **un seul élément à la fois** vers le choix du TP.

![Ablation B](figures/fig_ablation_B.png)

| Élément changé vers le choix du TP | Macro-F1 | Écart | Lecture |
|---|---|---|---|
| Format d'entrée du TP (noms des locuteurs) | 42,8 | 0,0 | aucun effet |
| Sans terme KL | 42,7 | 0,0 | aucun effet |
| LoRA du TP (r = 64, attention + FFN) | 41,5 | −1,2 | non interprétable (moins de 2 points, une graine) |
| Contexte de 8 phrases | 38,6 | −4,2 | faussé par la troncature (voir détails) |
| Taux d'apprentissage constant | 37,9 | −4,9 | la colère est presque perdue (F1 de 12,6 contre 43,6) |
| Moyenne + couche linéaire (tête du TP) | 36,4 | −6,3 | effet de la tête et de sa taille confondus |
| Réglages d'entraînement du TP (lr 5e-5, lot 48, 1 époque) | 14,2 | −28,6 | effondrement : 125 pas d'apprentissage seulement |

Le TP cumule les trois choix les plus coûteux (tête par moyenne, taux constant, budget court) : c'est cohérent avec sa bonne exactitude et sa macro-F1 plus basse. *(spéculatif : les effets n'ont pas été cumulés)*

<details>
<summary><b>Détails et limites de l'ablation B</b></summary>

- **Une seule graine** : à 6 000 phrases, l'écart-type entre graines vaut environ 1 point de macro-F1 ; un écart de moins de 2 points n'est pas interprétable.
- **Contexte de 8 phrases** : avec 128 jetons au maximum, 13 % des entrées sont tronquées, et la troncature se fait à droite : c'est la phrase à classer qui est coupée. Le −4,2 ne signifie donc pas que le contexte nuit. Allonger le contexte demande d'allonger aussi la longueur maximale.
- **512 jetons au lieu de 128** : non testé, car seules 0,17 % des entrées dépassent 128 jetons avec le contexte de 3 phrases.
- **Tête du TP** : la tête par moyenne a 0,74 M de paramètres entraînables contre 4,06 M pour les prototypes ; l'effet du pooling et celui de la capacité ne sont pas séparés.
- **Réglages du TP** : à 6 000 phrases, lot de 48 et 1 époque ne donnent que 125 pas d'optimisation. Le TP réel en fait environ 208 sur MELD complet, avec un modèle de 12B qui apprend plus vite par pas : ce résultat exagère le problème du TP réel. La leçon générale : les hyperparamètres dépendent de la taille des données et du modèle.
</details>

### La quantification en 4 bits (ablation C)

| Gemma-3-1B, 6 000 phrases, graine 42 | NF4 − float32, macro-F1 | Prédictions identiques |
|---|---|---|
| Référence gelée | −0,2 [−1,9 ; 1,7] | 62,3 % |
| Prototypes | −0,4 [−2,2 ; 1,2] | 81,7 % |

La quantification en 4 bits **ne change pas les scores** : démontré pour la référence gelée, qui ne dépend d'aucune graine ; plausible pour les prototypes. Pourtant, 38 % des prédictions individuelles de la référence changent : le 4 bits modifie les représentations sans dégrader le classement en moyenne. La quantification n'explique donc probablement pas l'écart entre le TP et l'article. *(spéculatif : extrapolation du 1B au 12B)*

### Les modifications qui distinguent la version CPU de l'original

Au regard de nos résultats, les réductions faites pour passer sur processeur n'ont pas toutes le même poids :

| Réduction | Effet mesuré |
|---|---|
| 800 phrases au lieu de 9 989 | **décisif** : fait passer UniMER sous la référence gelée (section 3) |
| Gemma-3-270M au lieu de 12B | important : environ +7 points de macro-F1 de 270M à 4B, à 6 000 phrases (section 4) |
| Pas de résumé vidéo | +2,7 points dans l'article sur MELD (non testé ici) |
| 3 époques, lr 1e-4, lot 8, calendrier cosinus | favorable par rapport aux réglages du TP sur un petit modèle (ablation B) |
| LoRA r = 8 sur l'attention seule | pas d'effet visible face à r = 64 + FFN (ablation B) |
| 3 phrases de contexte, 128 jetons | pas d'effet mesurable isolément ; 8 phrases exigent plus de 128 jetons |
| float32 au lieu de bf16 ou 4 bits | aucun effet visible de la quantification (ablation C) |

**Sources** : [notebooks/03_tp_gpu.ipynb](notebooks/03_tp_gpu.ipynb) · [resultats/phase4/tp_gpu/](resultats/phase4/tp_gpu/) · [resultats/phase4/ablation/B/](resultats/phase4/ablation/B/) · [resultats/phase4/ablation/C/](resultats/phase4/ablation/C/) · [annexes/MODIFICATIONS.md](annexes/MODIFICATIONS.md)

---

## 6. Quelles émotions posent problème ?

> **En bref.** Le classement des émotions par difficulté est **le même pour tous les modèles** : neutre, joie et surprise sont les mieux reconnues, le dégoût et la peur les moins bien (F1 de 28 au mieux). La taille du modèle améliore toutes les émotions, surtout la colère, la tristesse et le dégoût. Les erreurs partent surtout vers « neutre ». *(plausible)*

![F1 par émotion](figures/phase3_f1_par_emotion.png)

- **Même hiérarchie partout** : pour toutes les configurations entraînées sur 6 000 phrases, l'ordre est à peu près le même (neutre > joie ≈ surprise > colère > tristesse > dégoût ≈ peur). La limite vient donc surtout des données et de la tâche, pas du modèle.
- **La taille aide toutes les émotions** : de Gemma-3-270M à Gemma-3-4B, la colère gagne 8 points, la tristesse 10, le dégoût 13 et la peur 6 (4B sur une graine).
- **Le profil du TP est différent** : il reconnaît très bien « neutre » (85 % de rappel), mais très mal la tristesse (11 % de rappel, la moitié partant vers « neutre ») et la colère (24 %). Sans prototypes, les émotions moins fréquentes sont absorbées par la classe majoritaire.
- **Les émotions rares sont trouvées, mais mal ciblées** : pour les prototypes, le rappel du dégoût et de la peur atteint 32 à 40 %, mais leur précision reste de 10 à 22 %. C'est la signature de la pondération (section 3).

![Matrices de confusion](figures/phase3_matrices_confusion.png)

<details>
<summary><b>Détails : confusions principales</b></summary>

- Pour la référence gelée, toutes les émotions partent d'abord vers « neutre » (40 à 48 % de chaque émotion).
- Pour les prototypes (270M et 4B), la colère et le dégoût se confondent l'un avec l'autre (jusqu'à 21 % du dégoût prédit comme colère), et la peur part vers « neutre » ou la tristesse. L'article décrit des confusions du même type, liées à l'intensité émotionnelle, dans ses trois langues.
- Les chiffres complets (F1, précision, rappel et confusion principale de chaque émotion et de chaque configuration) sont dans [resultats/phase3/](resultats/phase3/).
</details>

### Les têtes de classe se spécialisent-elles ?

| Configuration (10 phrases du test) | Distance moyenne entre têtes (0 à 1) | Entropie normalisée (1 = uniforme) |
|---|---|---|
| Gemma-3-270M, 800 phrases | 0,068 | 0,998 |
| Gemma-3-270M, 6 000 phrases | 0,062 | 0,982 |
| Gemma-3-270M, jeu complet | 0,063 | 0,981 |
| Gemma-3-1B, 6 000 phrases | 0,056 | 0,983 |
| Gemma-3-4B, 6 000 phrases | 0,044 | 0,977 |

Dans nos réglages, les 7 têtes regardent presque les mêmes jetons, et leur attention reste presque uniforme. Les prototypes se comportent donc presque comme 7 moyennes légèrement différentes, suivies d'un MLP. Leur avantage sur la tête unique ne s'explique pas par une spécialisation visible des têtes ; la capacité supplémentaire de la tête reste une explication possible. *(plausible ; 10 phrases par configuration, 3 époques)*

**Sources** : [scripts/analyse_phase3_par_emotion.py](scripts/analyse_phase3_par_emotion.py) · [scripts/analyse_attention_tetes.py](scripts/analyse_attention_tetes.py) · [resultats/phase3/](resultats/phase3/) · [resultats/INDEX_PREDICTIONS.csv](resultats/INDEX_PREDICTIONS.csv)

---

## 7. Conclusion et limites

### Réponse à la question

| Question | Réponse | Preuve |
|---|---|---|
| La version CPU reproduit-elle l'idée d'UniMER ? | Oui pour les prototypes face à une tête ; non face à la référence gelée, à cause des 800 phrases | démontré |
| La méthode tient-elle avec plus de données ? | Oui : +15 à +18 points de macro-F1 sur la référence dès 3 000 phrases | démontré |
| Se généralise-t-elle à d'autres modèles de langage ? | Oui, aux 5 modèles testés, avec un gain qui croît avec la taille | démontré (4B : une graine) |
| Pourquoi le TP fait-il moins bien que la version CPU agrandie ? | Ses choix d'entraînement, pas la quantification | plausible |
| La pondération des classes est-elle utile ? | Elle crée la sur-prédiction des émotions rares, sans gain de macro-F1 à notre échelle | démontré (270M) |
| Les prototypes se spécialisent-ils par émotion ? | Pas de manière visible dans nos réglages | plausible |

UniMER se généralise d'un modèle de langage à l'autre, à condition de disposer d'assez de données et d'une recette d'entraînement adaptée. L'avantage propre des prototypes est réel mais modeste, et surtout net quand les données sont rares ou l'entraînement court.

### Limites

- **Graines** : Gemma-3-4B, le TP GPU et l'ablation B reposent sur une seule graine ; leurs conclusions sont au mieux plausibles.
- **Capacité de la tête** : les prototypes ont plus de paramètres que les têtes auxquelles nous les comparons ; l'effet de la capacité n'est pas isolé.
- **Recette unique** : les réglages de la version CPU n'ont pas été adaptés à chaque modèle de langage.
- **Texte seul** : le résumé vidéo, l'une des deux idées centrales de l'article, n'a pas été testé.
- **Arrêt anticipé** : le choix de la meilleure époque est bruité par la petite taille des classes rares dans la validation.
- **Reproductibilité du TP** : en 4 bits, bf16 et gradient checkpointing, le calcul n'est pas reproductible au bit près d'une exécution à l'autre ; un relancement à graine égale donnerait des scores légèrement différents.
- **Contraintes de calcul** : faute de temps de calcul, plusieurs expériences prévues n'ont pas été menées : les graines 123 et 456 de Gemma-3-4B et du TP GPU, la mesure de la variabilité du TP d'un lancement à l'autre, et une échelle d'ablation complète qui cumule les éléments un à un jusqu'au TP.

### Références

- Y. Qin et D. C. Anastasiu, *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026, p. 36646-36659. Code : [github.com/davidanastasiu/unimer](https://github.com/davidanastasiu/unimer).
- S. Poria et al., *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations*, ACL 2019. Données : [github.com/declare-lab/MELD](https://github.com/declare-lab/MELD).
- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Y. Cui et al., *Class-Balanced Loss Based on Effective Number of Samples*, CVPR 2019.
