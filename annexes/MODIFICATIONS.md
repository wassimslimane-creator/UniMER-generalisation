# Modifications apportées aux notebooks d'origine

Les notebooks de travail sont des copies des notebooks d'origine, conservés intacts dans [originaux/](../originaux/). Trois règles ont été suivies partout :

1. **Aucune cellule d'origine n'est supprimée.** Une ligne d'origine qui change porte le commentaire `# [MODIF]`, suivi de la raison en quelques mots.
2. **Tout ajout est dans une cellule titrée « AJOUT »**, précédée d'une cellule de texte qui explique son rôle.
3. **Toutes les options ajoutées sont désactivées par défaut.** Avec les valeurs par défaut, chaque notebook reproduit exactement le comportement d'origine ; ce contrôle de non-régression a été fait avant chaque nouvelle série d'expériences (prédictions identiques, à la prédiction près).

Ce document explique **pourquoi** chaque modification a été faite. Le notebook, lui, donne la raison courte sur la ligne même.

| Notebook | Origine | Rôle |
|---|---|---|
| [00_version_cpu_correctif_chargement.ipynb](../notebooks/00_version_cpu_correctif_chargement.ipynb) | [UniMER_CPU_demo_FR.ipynb](../originaux/UniMER_CPU_demo_FR.ipynb) | la version CPU avec **uniquement** le correctif de chargement, exécutée sur processeur |
| [01_version_cpu.ipynb](../notebooks/01_version_cpu.ipynb) | [UniMER_CPU_demo_FR.ipynb](../originaux/UniMER_CPU_demo_FR.ipynb) | la version CPU avec sauvegarde des résultats, graines, bootstrap, variante « une tête + MLP » et arrêt anticipé |
| [02_changement_llm.ipynb](../notebooks/02_changement_llm.ipynb) | copie de `01_version_cpu.ipynb` | changement de modèle de langage et options des ablations A, B et C |
| [03_tp_gpu.ipynb](../notebooks/03_tp_gpu.ipynb) | [TP_UniMER_MELD.ipynb](../originaux/TP_UniMER_MELD.ipynb) | le TP GPU exécutable sur notre machine, avec sauvegarde des résultats |

---

## 1. Le chargement du modèle

**Constat.** Avec `transformers` 4.57.6, `AutoModel.from_pretrained("google/gemma-3-270m-it")` ne charge **aucun** des 236 tenseurs du fichier de poids : les clés du fichier commencent par `model.`, et cette classe ne les reconnaît pas. Le modèle reste initialisé au hasard, avec seulement un avertissement « newly initialized ». Un premier lancement de la version CPU a ainsi été fait avec un modèle aléatoire ; ses résultats ont été écartés.

**Correction (`# [MODIF]`, notebooks 00, 01 et 02).** Le modèle est chargé avec `AutoModelForCausalLM.from_pretrained(...)`, et l'on garde sa partie `.model`, qui est exactement le même réseau que celui qu'`AutoModel` devait renvoyer. La correction est appliquée aux trois endroits où le notebook d'origine charge le modèle (référence gelée, comptage des paramètres, entraînement).

**Garde-fou (AJOUT).** Une fonction compare les poids réellement chargés au fichier du modèle, tenseur par tenseur, et arrête le notebook en cas de clé manquante, en trop ou différente. Elle est appelée après chaque chargement. Pour le changement de modèle (notebook 02), elle est généralisée : préfixe des clés propre à chaque modèle, lecture clé par clé pour le 4B, poids 4 bits écartés de la comparaison (ils ne sont pas comparables à leur version non quantifiée).

Le 12B du TP GPU, lui, se charge correctement avec `AutoModel` : 0 clé manquante, vérifié par le même garde-fou.

## 2. La précision numérique

**Constat.** Le flux interne de Gemma 3 atteint des valeurs d'environ 100 000, au-delà du maximum du float16 (65 504). Tout calcul en float16 produit donc des NaN, avec ou sans quantification et quelle que soit la machine. Le TP d'origine calcule en float16 parce que la carte T4 de Colab ne gère pas le bf16.

**Corrections.**
- Version CPU et changement de LLM : calcul en float32, comme dans l'original de la version CPU.
- TP GPU (`# [MODIF]`) : `bnb_4bit_compute_dtype=torch.bfloat16` et `dtype=torch.bfloat16` pour les parties non quantifiées. Le bf16 a la même taille que le float16 mais une plage de valeurs bien plus grande. Vérifié sur quelques lots : NaN sur 4 lots sur 4 en float16, aucun en bf16.
- Gemma-3-4B (notebook 02) : bf16, le float32 ne tenant pas en 16 Gio.

## 3. Version CPU : `01_version_cpu.ipynb`

| Modification | Type | Raison |
|---|---|---|
| Configuration : graine d'entraînement, graine des données (toujours 42), dossier de sortie, choix du calcul sur carte graphique | AJOUT | relancer la même expérience sur 3 graines sans toucher au code ; tout ranger dans `resultats/` |
| Lots, modèle, poids de classes et tests envoyés sur la carte graphique, retour sur le processeur avant `numpy` | `# [MODIF]` | exécuter la version CPU sur carte graphique (environ 35 s au lieu de 10 min par entraînement) ; contrôlé : écarts de moins de 1,5 point à graine égale |
| Évaluation sur le test complet (2 610 phrases) en plus des 200 phrases | AJOUT | 2 exemples de dégoût et 2 de peur dans le test de 200 phrases : trop peu pour une macro-F1 fiable |
| Sauvegarde des prédictions (avec probabilités), de l'attention, des tableaux et des figures | AJOUT | analyser après coup (bootstrap, analyse par émotion) sans réentraîner |
| Bootstrap : intervalles de confiance et comparaisons appariées | AJOUT | savoir si un écart dépasse le hasard du choix des phrases de test |
| Synthèse sur les graines : moyenne ± écart-type, F1 par classe | AJOUT | étape 6 de l'énoncé |
| Variante « une tête + MLP » (`ACTIVER_TETE_MLP`) | AJOUT + `# [MODIF]` | séparer l'effet des 7 têtes de celui du MLP |
| Arrêt anticipé sur la validation (`ACTIVER_ARRET_ANTICIPE`, `EPOCHS_MAX`, `PATIENCE`) | AJOUT + `# [MODIF]` | tester plus d'époques en choisissant la meilleure sur la validation, jamais sur le test ; la fonction d'entraînement d'origine reste appelée telle quelle quand l'option est désactivée |
| Contrôle de non-écart avec l'exécution sur processeur | AJOUT | vérifier que le passage sur carte graphique ne change pas les résultats |

Deux contrôles ont validé l'option d'arrêt anticipé : option désactivée, prédictions identiques à celles d'avant ; option activée avec 3 époques et une patience infinie, pertes identiques à celles de la boucle d'origine.

## 4. Changement de LLM et ablations : `02_changement_llm.ipynb`

| Modification | Type | Raison |
|---|---|---|
| `MODELE_LLM` et une configuration par modèle (identifiant, chargement, dtype, modules LoRA, préfixe des clés) | AJOUT + `# [MODIF]` | changer de modèle par une seule variable : Gemma-3-270M, Gemma-3-1B, Gemma-3-4B, Qwen3-0.6B, RoBERTa-base |
| Chargement selon le modèle | AJOUT | `AutoModelForCausalLM(...).model` pour les modèles génératifs, partie texte seule pour Gemma-3-4B (modèle multimodal), `AutoModel` pour RoBERTa |
| Modules LoRA selon le modèle | `# [MODIF]` | les noms diffèrent : `q_proj`, `k_proj`, `v_proj`, `o_proj` pour Gemma et Qwen ; `query`, `key`, `value`, `attention.output.dense` pour RoBERTa |
| États cachés convertis en float32 avant le pooling | `# [MODIF]` | sans effet en float32, nécessaire en bf16 (Gemma-3-4B) |
| Libération de la mémoire de la carte après la référence | AJOUT | sans effet sur les calculs ; nécessaire pour Gemma-3-4B |
| `N_TRAIN = 6000` | `# [MODIF]` | taille de travail, choisie d'après la courbe d'apprentissage |
| Tête unique désactivée | `# [MODIF]` | la comparaison prototypes / tête unique est faite en phase 1 et dans la courbe d'apprentissage |

**Options des ablations**, toutes désactivées par défaut (valeur par défaut = version CPU) :

| Option | Ablation | Effet quand elle est activée |
|---|---|---|
| `PONDERATION = False` | A | perte sans poids de classes (lissage et terme KL inchangés) |
| `CONTEXTE_ABLATION = 8` | B1 | 8 phrases de contexte au lieu de 3 |
| `MAX_LEN_ABLATION = 512` | B2 | 512 jetons au lieu de 128 (non lancé : 0,17 % des entrées dépassent 128) |
| `FORMAT_TP = True` | B3 | format d'entrée du TP, avec les noms des locuteurs |
| `POOLING_MOYENNE = True` | B4 | moyenne des jetons + couche linéaire, comme le TP |
| `LAMBDA_KL_ABLATION = 0.0` | B5 | sans terme KL |
| `CALENDRIER = False` | B6 | taux d'apprentissage constant, comme le TP |
| `LORA_TP = True` | B7 | LoRA r = 64, α = 128, attention + FFN, comme le TP |
| `REGLAGES_TP = True` | B8 | lr 5e-5, lot effectif de 48 par accumulation de gradient, 1 époque, comme le TP |
| `MODELE_LLM = "gemma-3-1b-nf4"` | C | Gemma-3-1B avec ses couches linéaires en 4 bits (NF4), calculs en float32 |

## 5. TP GPU : `03_tp_gpu.ipynb`

| Modification | Type | Raison |
|---|---|---|
| `nvidia-smi` remplacé par `rocm-smi` ; `pip install` commenté | `# [MODIF]` | carte AMD ; versions des bibliothèques déjà installées (voir [environnement.md](../environnement.md)) |
| `git clone` remplacé par la lecture directe des CSV de MELD sur GitHub | `# [MODIF]` | mêmes fichiers, sans cloner le dépôt de MELD |
| `login()` commenté | `# [MODIF]` | jeton Hugging Face déjà enregistré localement : aucun secret dans le notebook |
| Calcul en bf16 | `# [MODIF]` | voir la [section 2](#2-la-précision-numérique) |
| Graine fixée (`GRAINE = 42`) | AJOUT | le TP d'origine n'en fixe aucune : sans graine, l'initialisation de LoRA et l'ordre des lots changent à chaque lancement |
| Garde-fou de chargement | AJOUT | même vérification que dans les notebooks 01 et 02 |
| `model.gradient_checkpointing_enable()` décommenté | `# [MODIF]` | sans cette ligne, prévue par le TP, la mémoire de la carte (16 Gio) est saturée dès le premier lot |
| `model.enable_input_require_grads()` ajouté juste avant | `# [MODIF]` | avec le gradient checkpointing seul, aucune matrice LoRA ne reçoit de gradient (« Gradients will be None ») : seule la tête apprendrait. Cette ligne, que PEFT utilise pour préparer un modèle 4 bits, rétablit les gradients des 672 matrices LoRA |
| Sauvegarde périodique de l'état d'entraînement et option de reprise (`REPRENDRE`) | AJOUT + `# [MODIF]` | entraînement long (environ 5 h) : il doit pouvoir reprendre au dernier point sauvegardé. Contrôlé : l'état restauré (poids, optimiseur, générateurs aléatoires) est identique au bit près à l'état sauvegardé |
| Sauvegarde des poids avant l'évaluation, évaluation reprenable, option `EVAL_SEULE` | AJOUT + `# [MODIF]` | l'évaluation du test complet dure environ 20 min ; elle peut être relancée seule, sans réentraîner |
| Historique de la perte, probabilités du test, durées | `# [MODIF]` | sauvegardes et analyse, sans changer le calcul des prédictions |
| Sauvegardes habituelles du projet (prédictions, scores avec intervalles bootstrap, rapport par classe, matrice de confusion) | AJOUT | même format que les autres notebooks |
| Google Drive retiré | `# [MODIF]` | sauvegarde locale ; les adaptateurs (environ 1 Go) ne sont pas versionnés |

**Reproductibilité.** Avec le 4 bits, le bf16 et le gradient checkpointing, deux exécutions identiques ne donnent pas les mêmes pertes au bit près (écarts d'environ 10⁻³). Un relancement du TP à graine égale donnerait donc des scores légèrement différents.
