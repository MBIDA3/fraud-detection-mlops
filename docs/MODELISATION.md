# Protocole de modélisation (porte 4)

Ce document **fige le protocole avant** la modélisation proprement dite : quels
modèles on compare, comment on découpe les données pour **ne pas sur-entraîner**,
avec quelle métrique on choisit, et **quel critère déclenche la validation** de la
porte 4. Tout est pensé pour se lire **sans ouvrir le code** ; les réglages exacts
sont dans [`params.yaml`](../params.yaml).

> Règle d'or rappelée : **jamais d'apprentissage sur les données d'évaluation.**
> Le test ne sert qu'**une fois**, à la fin (porte 5).

---

## 1. Découper les données pour ne pas sur-entraîner

Le **sur-entraînement** (overfitting) : le modèle apprend par cœur l'entraînement
au lieu de la règle générale — brillant sur ce qu'il a vu, nul sur du nouveau. On
l'empêche par **la façon de découper**. On découpe en **3 jeux, dans l'ordre du temps** :

```
mois:   0   1   2   3   4   |   5     |   6     |   7
       └──── TRAIN ────┘    | VALID.  |  TEST   |  PROD
       le modèle apprend    | réglage | juge    | démo
                            | hyper-  | UNE     | monitoring
                            | param.  | fois    |
```

| Jeu | Mois | Rôle |
|---|---|---|
| **Train** | 0-4 | le modèle apprend ici, et **seulement ici** |
| **Validation** | 5 | régler les hyperparamètres, choisir le modèle, fixer le seuil |
| **Test** | 6 | juge final, **touché une seule fois** (porte 5) |
| **Prod** | 7 | données « futures » pour la démo de monitoring |

**Pourquoi 3 jeux et pas 2 ?** Si on réglait les hyperparamètres sur le test, on
« collerait » au test → score faussement bon. Le test doit rester **vierge** ; on
règle donc sur la validation.

**Pourquoi découper par le temps et pas au hasard ?** La fraude évolue. Un découpage
aléatoire laisserait le modèle « voir le futur » pendant l'entraînement → **fuite de
données** → performance mensongère. Les mois d'entraînement (0-4) sont strictement
**antérieurs** au test (mois 6).

**Les garde-fous supplémentaires :**
- **Cross-validation temporelle** : au lieu de se fier à un seul découpage (coup de
  chance), on évalue sur plusieurs plis **respectant l'ordre du temps** (jamais de
  K-fold aléatoire ici). → estimation robuste.
- **Préprocessing appris sur le train seul**, dans un `Pipeline` scikit-learn :
  imputation, encodage et mise à l'échelle se calculent sur le train et s'appliquent
  à validation/test. Les calculer sur tout ferait fuiter le test dans l'entraînement.
- **`GridSearchCV`** règle précisément les boutons qui limitent le sur-entraînement
  (profondeur des arbres, régularisation, taux d'apprentissage).

**Comment on le voit :** un gros écart entre le score sur le train et le score sur la
validation signale un sur-entraînement.

---

## 2. Gérer les données comme les grandes boîtes (MLOps)

| Pratique « grand labo » | Où, dans le projet |
|---|---|
| Données **versionnées** (jamais « sur le portable ») | DVC + remote Backblaze B2 (épingle par empreinte md5) |
| Pipeline **reproductible** (un bouton rejoue tout) | `dvc repro` : split → clean → train ; tout dans `params.yaml` |
| **Zéro fuite** (préprocessing appris sur le train seul) | `Pipeline` scikit-learn dans `train.py` |
| **Traçabilité** des expériences | MLflow (paramètres, métriques, modèle de chaque run) |
| Déséquilibre géré **sans tricher** | `class_weight="balanced"` / `scale_pos_weight` (pas de fausses données) |
| Données **non sensibles / hors Git** | aucune donnée dans Git, rien de personnel envoyé à un outil |
| **Tests + CI** qui bloquent les régressions | `pytest` + job CI `verification-portes` (mois disjoints, train < test) |

---

## 3. Modèles comparés — et pourquoi

Choix guidé par les caractéristiques des données : **tabulaire**, **classification
binaire**, **~750 000 lignes** en entraînement, **~1 % de fraudes**, mélange
numérique + catégoriel, interactions non linéaires probables. On s'appuie sur le
*cheat-sheet* scikit-learn, complété par les pratiques du tabulaire moderne.

| Modèle | Rôle | Pourquoi lui |
|---|---|---|
| `dummy` | Référence naïve | **Obligatoire** : avec 1 % de fraudes, « toujours pas fraude » = 99 % d'accuracy mais 0 fraude détectée. Fixe le **plancher** à battre. |
| `logreg` | Linéaire, simple | Point de départ **interprétable** et rapide. Si un modèle complexe ne le bat pas, sa complexité ne se justifie pas. |
| `random_forest` | Ensemble d'arbres (bagging) | Capte **non-linéarités et interactions**, robuste aux valeurs extrêmes et aux échelles. |
| `knn` | Plus proches voisins (**TP du cours**) | Le modèle étudié en cours (pages 28, 37-40). Il compare chaque demande à celles du train : on l'entraîne sur un **échantillon de 50 000 lignes** pour qu'il reste utilisable, et on règle `n_neighbors` par `GridSearchCV`, comme dans le TP. |
| `isolation_forest` | Détection d'anomalies, **non supervisé** (cours, pages 32-33) | Apprend **sans les étiquettes** : une fraude est une anomalie. Montre l'autre famille d'apprentissage du cours ; `contamination` = taux de fraude du train. |
| `xgboost` | Boosting d'arbres | **Standard de la détection de fraude**, régularisation explicite. |
| `lightgbm` | Boosting d'arbres (histogrammes) | Prévu dans la présentation du sujet : très rapide sur ~700 000 lignes, souvent le meilleur sur tabulaire. Sa comparaison avec XGBoost montre l'effet de deux implémentations du boosting. |

---

## 4. Modèles écartés — et pourquoi

| Modèle | Pourquoi pas (ici) |
|---|---|
| **SVM à noyau (SVC)** | Coût ~quadratique/cubique en nombre de lignes → **infaisable** à cette échelle. |
| **Naïve Bayes** | Suppose les variables **indépendantes** (faux ici, elles sont corrélées) → plafond de performance bas. |
| **Réseau de neurones / deep learning** | Sur du tabulaire, les arbres battent presque toujours les réseaux, plus durs à régler et à justifier. Le deep learning brille sur image/texte. |
| **HistGradientBoosting** | Même famille que LightGBM (boosting par histogrammes), qui le remplace pour suivre la présentation. Gardé en réserve dans `train.py`. |

---

## 5. Protocole de validation

1. Entraînement sur le **train** (mois 0-4) uniquement.
2. **Recherche d'hyperparamètres** par `GridSearchCV` + **cross-validation temporelle**
   (voir les grilles dans `params.yaml` → `train.search`). Jamais sur le test.
3. **Sélection** du meilleur modèle sur la **validation** (mois 5), au sens de la PR-AUC.
4. Les **deux seuils de décision** sont fixés sur la validation (voir section 7).
5. **Diagnostic** du modèle retenu avec `learning_curve` et `validation_curve`
   (cours, pages 40-41) : étape `diagnostics` du pipeline, figures dans `reports/figures/`.
6. Le **test** (mois 6) reste **intact** jusqu'à la porte 5.

---

## 6. Métriques (métier, lisibles)

L'**accuracy est inutilisable** ici (un modèle qui répond toujours « pas fraude »
atteint ~99 %). On utilise donc :

- **PR-AUC** (average precision) — **métrique de choix** du modèle : qualité du
  classement des fraudes.
- **Rappel à 5 % de faux positifs** — **métrique métier** : part des fraudes
  détectées quand on n'accepte de bloquer à tort que 5 % des clients honnêtes.

---

## 7. Critère d'acceptation (le « feu vert » de la porte 4)

La porte 4 n'est **validée** que si le modèle retenu :

1. **bat nettement `dummy`** en PR-AUC (il apprend vraiment), **et**
2. atteint **rappel à 5 % de FPR ≥ 0,50** sur la **validation**
   (`evaluation.min_recall_at_fpr` dans `params.yaml`) : c'est l'objectif de la
   présentation du sujet, **détecter au moins la moitié des fraudes en dérangeant au
   plus 5 % des clients honnêtes**. Ce chiffre reste à valider avec le professeur.

**Sinon, on n'avance pas** : on itère (features, modèles, réglages).

**Décision en trois niveaux** (slide 4) : le modèle donne une probabilité, deux seuils
fixés sur la validation la transforment en décision.

| Score | Décision | Seuil |
|---|---|---|
| au-dessus du seuil « bloquer » | **bloquer** | 1 % de faux positifs (`evaluation.block_fpr`) |
| entre les deux seuils | **vérifier** (analyste) | jusqu'à 5 % de faux positifs (`evaluation.review_fpr`) |
| en dessous | **accepter** | — |

Au total, au plus 5 % des clients honnêtes sont dérangés. Les seuils et le rappel
obtenu à chacun sont écrits dans `reports/metrics.json` (`seuils_decision`).

---

## 8. Correspondance avec le cours « Python machine learning »

| Pratique du cours | Page(s) | Où dans le projet |
|---|---|---|
| Cycle : récupération, nettoyage, exploration, modélisation, évaluation, production | 8-14 | une étape DVC par phase (`split`, `clean`, `train`, `diagnostics`) + `notebooks/01_eda.ipynb` |
| Ne jamais apprendre sur les données d'évaluation ; train / validation / test | 19, 34-37 | découpage temporel mois 0-4 / 5 / 6 |
| scikit-learn : estimateur → `fit` → `score` → `predict` | 20-21 | `Pipeline` dans `train.py` ; `score` remplacé par la PR-AUC (`scoring: average_precision`) car l'accuracy est trompeuse |
| KNN (`KNeighborsClassifier`) et réglage de `n_neighbors` | 28, 37 | modèle `knn` + grille `n_neighbors` |
| Isolation Forest, `contamination` | 32-33 | modèle `isolation_forest` (non supervisé) |
| Validation croisée, `GridSearchCV` | 38-40 | `GridSearchCV` + `TimeSeriesSplit` (K-fold version temporelle) |
| Courbe d'apprentissage, courbe de validation | 40-41 | étape `diagnostics` |
| `OneHotEncoder` plutôt que des nombres « sans réel sens arithmétique » | 42-44 | `src/features/preprocess.py` |
| `RobustScaler` (MinMax/Standard sensibles aux valeurs aberrantes) | 45 | `src/features/preprocess.py` |
| « Comment choisir le bon modèle » (cheat-sheet) | 47 | section 3 de ce document |
| Quartet d'Anscombe : ne pas se fier à un seul chiffre | 13 | EDA graphique + plusieurs métriques + courbes |

---

## 9. Où sont les réglages

Tous les boutons sont dans [`params.yaml`](../params.yaml) :
`data.splits` (découpage), `train.models` (modèles), `train.subsample` (échantillon
du KNN), `train.search` (recherche d'hyperparamètres), `evaluation` (métrique, critère
d'acceptation et seuils de décision), `diagnostics` (courbes du cours). La
programmation de `train.py` (modélisation proprement dite) lit ces réglages — elle
fait l'objet d'une PR dédiée, une fois ce protocole figé.
