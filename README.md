# UniMER est-il généralisable ?

Projet de deep learning sur la reconnaissance des émotions dans les conversations, à partir de la méthode **UniMER** (Qin et Anastasiu, EMNLP 2026) et du jeu de données **MELD**, en texte seul.

**La question :** la méthode garde-t-elle son intérêt quand on change le modèle de langage, la quantité de données ou la version du pipeline (version CPU, TP GPU, article) ?

**La réponse :** oui, d'un modèle de langage à l'autre, à condition d'avoir assez de données. Avec 800 phrases, la version CPU fait moins bien qu'un modèle gelé ; dès 3 000 phrases, elle le dépasse nettement, et ce gain se retrouve sur les 5 modèles testés. Les écarts entre versions viennent surtout de la recette d'entraînement, plus que de la taille du modèle.

![Macro-F1 par modèle de langage](figures/fig_llm.png)

## Les résultats en un tableau

| Question | Réponse | Preuve | Détails |
|---|---|---|---|
| La version CPU fonctionne-t-elle telle quelle ? | Non : à 800 phrases, macro-F1 de 18,0 contre 21,5 pour le modèle gelé | démontré, 3 graines | [§ 2](RAPPORT.md#2-reproduction-de-la-version-cpu-étapes-1-à-6-de-lénoncé) |
| Pourquoi ? | Trop peu de données : dès 3 000 phrases, +15 points sur le modèle gelé | démontré, 3 graines | [§ 3](RAPPORT.md#3-pourquoi-la-version-cpu-échoue-t-elle-) |
| Que fait la pondération des classes ? | Elle cause la sur-prédiction des émotions rares, sans gain de macro-F1 | démontré, 3 graines | [§ 3](RAPPORT.md#3-pourquoi-la-version-cpu-échoue-t-elle-) |
| La méthode dépend-elle du modèle de langage ? | Non : +13 à +24 points sur le modèle gelé pour 5 modèles ; meilleure avec un modèle plus grand | démontré (4B : une graine) | [§ 4](RAPPORT.md#4-la-méthode-dépend-elle-du-modèle-de-langage-) |
| Pourquoi le TP GPU fait-il moins bien ? | Ses choix d'entraînement (tête, calendrier, budget), pas la quantification | plausible | [§ 5](RAPPORT.md#5-pourquoi-les-versions-diffèrent-elles-) |
| Quelles émotions sont difficiles ? | Le dégoût et la peur, pour tous les modèles | plausible | [§ 6](RAPPORT.md#6-quelles-émotions-posent-problème-) |

## Comment lire ce dépôt

1. **[RAPPORT.md](RAPPORT.md)** : le rapport complet, organisé par question. Chaque section commence par un encadré « En bref » ; les détails sont repliés et s'ouvrent au clic.
2. **[annexes/](annexes/)** : ce qui sert à vérifier.
   - [MODIFICATIONS.md](annexes/MODIFICATIONS.md) : chaque modification des notebooks d'origine, avec sa raison ;
   - [METHODE_STATISTIQUE.md](annexes/METHODE_STATISTIQUE.md) : graines, bootstrap et niveaux de preuve ;
   - [DONNEES_ET_RESULTATS.md](annexes/DONNEES_ET_RESULTATS.md) : organisation des résultats et format des fichiers.

## Pourquoi trois dossiers de notebooks

Chaque notebook existe à trois stades, du code reçu au code réellement exécuté :

| Dossier | Ce que c'est | À quoi il sert |
|---|---|---|
| [originaux/](originaux/) | les deux notebooks reçus (version CPU et TP GPU), **inchangés** | point de départ, pour comparer avec nos versions |
| [notebooks/](notebooks/) | **nos copies de travail** : le code d'origine, plus nos cellules « AJOUT » et nos lignes `# [MODIF]`, avec les réglages par défaut | lire ce que nous avons changé, ou relancer une expérience |
| [notebooks/executes/](notebooks/executes/) | **une copie par lancement** (graine, taille, modèle ou ablation), exécutée de bout en bout, avec toutes ses sorties | preuve d'exécution : chaque chiffre de `resultats/` vient de l'une de ces copies |

Par exemple, [originaux/UniMER_CPU_demo_FR.ipynb](originaux/UniMER_CPU_demo_FR.ipynb) est devenu [notebooks/01_version_cpu.ipynb](notebooks/01_version_cpu.ipynb), qui a été exécuté avec la graine 42 dans [notebooks/executes/phase1/01_version_cpu_execute_graine42.ipynb](notebooks/executes/phase1/01_version_cpu_execute_graine42.ipynb). Les différences entre l'original et notre copie sont expliquées dans [MODIFICATIONS.md](annexes/MODIFICATIONS.md).

| Notebook de travail | Origine | Rôle |
|---|---|---|
| [00_version_cpu_correctif_chargement.ipynb](notebooks/00_version_cpu_correctif_chargement.ipynb) | version CPU | la version CPU avec le seul correctif de chargement du modèle |
| [01_version_cpu.ipynb](notebooks/01_version_cpu.ipynb) | version CPU | la version CPU avec sauvegardes, graines, bootstrap et options (une tête + MLP, arrêt anticipé) |
| [02_changement_llm.ipynb](notebooks/02_changement_llm.ipynb) | copie de `01` | changement de modèle de langage et ablations A, B, C |
| [03_tp_gpu.ipynb](notebooks/03_tp_gpu.ipynb) | TP GPU | le TP GPU exécutable sur notre machine |

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| [originaux/](originaux/), [notebooks/](notebooks/), [notebooks/executes/](notebooks/executes/) | les trois stades des notebooks (voir ci-dessus) |
| [resultats/](resultats/) | scores, tableaux, figures et **prédictions de chaque modèle sur chaque phrase du test**. Le fichier [INDEX_PREDICTIONS.csv](resultats/INDEX_PREDICTIONS.csv) liste tous les fichiers de prédictions et leur configuration ; leur format et la façon de les relire sont expliqués dans [DONNEES_ET_RESULTATS.md](annexes/DONNEES_ET_RESULTATS.md#les-fichiers-de-prédictions) |
| [figures/](figures/) | les figures du rapport |
| [scripts/](scripts/) | scripts d'analyse (figures, analyse par émotion, attention), exécutables sans carte graphique |
| [environnement.md](environnement.md) | machine et versions des bibliothèques |

## Reproduire

- **Les analyses** (figures, analyse par émotion) : `python scripts/figures_rapport.py`, `python scripts/analyse_phase3_par_emotion.py`, `python scripts/analyse_attention_tetes.py`, depuis la racine du dépôt. Elles relisent les fichiers de `resultats/`.
- **Les entraînements** : ouvrir un notebook de [notebooks/](notebooks/), régler les variables de la première cellule AJOUT (graine, modèle, options), puis tout exécuter. Les modèles Gemma demandent d'accepter leur licence sur Hugging Face. Les versions utilisées sont dans [environnement.md](environnement.md).

## Références

- Y. Qin et D. C. Anastasiu, *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026. L'article n'est pas inclus dans ce dépôt.
- S. Poria et al., *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations*, ACL 2019 ([declare-lab/MELD](https://github.com/declare-lab/MELD)).
