# Processus de développement obligatoire

Ce document **fige le processus de développement du projet**. Il combine le **cycle
de travail data science exigé par le cours** (« Gestion de Projet Big Data &
Développement d'applications Big Data », Partie 3 — Machine Learning, EDAH Kodjo) et
les **pratiques des grands laboratoires** (reproductibilité, versionnement, revue, CI).

> ⚠️ Ces six étapes sont des **portes (gates) non contournables**. On ne passe à
> l'étape suivante que lorsque la **Definition of Done** de l'étape courante est
> remplie. **Aucune étape ne se saute, dans aucun sens.**

```
Récupération → Nettoyage → Exploration → Modélisation → Évaluation & Interprétation → Mise en production
```

---

## Les règles d'or (jamais enfreintes)

1. **Jamais d'apprentissage sur les données d'évaluation.** Le jeu de **test ne sert
   qu'UNE seule fois**, à la toute fin. *(Cours : panneau « stop ».)*
2. **Séparation train / validation / test respectée à chaque expérience.** Ici le
   découpage est **temporel** : `train` = mois 0-4, `validation` = mois 5,
   `test` = mois 6, `prod` = mois 7. Aucune donnée « future » ne fuit vers le passé.
3. **Zéro fuite de données (data leakage).** Tout ce qui s'apprend (imputation,
   encodage, mise à l'échelle) est appris **dans un `Pipeline` scikit-learn sur le
   seul `train`**, puis appliqué tel quel à validation/test.
4. **Reproductibilité.** Tout paramètre vit dans `params.yaml` ; graine fixée
   (`seed`) ; pipeline rejouable par `dvc repro` ; données versionnées avec DVC
   (remote Backblaze B2). Aucune valeur « en dur » dans le code.
5. **Traçabilité des expériences.** Chaque run de modèle est enregistré dans
   **MLflow** (paramètres, métriques, modèle).
6. **Métrique métier, pas l'accuracy.** Données très déséquilibrées → on juge sur
   **PR-AUC** + **rappel à X % de faux positifs**, jamais sur `score`/accuracy.
7. **Rien n'entre dans `dev` / `staging` / `main` sans branche + PR + CI verte +
   revue.** Flux : `feat/* → dev → staging → main`. *(Voir `CONTRIBUTING.md`.)*

---

## Le cycle data science — les 6 portes

### 1. Récupération  —  *gate : données brutes versionnées et découpées*
- **Objet :** obtenir les données et les figer de façon reproductible.
- **Dans le projet :** stage DVC `split` (`src/data/download_data.py`). Données
  brutes versionnées par DVC (`data/raw/Base.csv.dvc`, remote B2), découpage
  **temporel** en `data/processed/{train,val,test,prod}.parquet`.
- **Definition of Done :**
  - [ ] Données brutes récupérées et **versionnées par DVC** (jamais dans Git).
  - [ ] Découpage train/val/test/prod reproductible, paramétré dans `params.yaml`.
  - [ ] `dvc repro split` passe.

### 2. Nettoyage  —  *gate : données propres, sans fuite*
- **Objet :** retirer les valeurs aberrantes/incohérentes **sans rien apprendre**
  des données (opérations ligne à ligne uniquement).
- **Dans le projet :** stage DVC `clean` (`src/data/clean.py`) : valeurs négatives
  codant un manque → `NaN`, colonnes constantes/inutiles retirées → `data/clean/*`.
- **Definition of Done :**
  - [ ] Nettoyage **identique sur tous les jeux** (aucune statistique apprise ici).
  - [ ] Choix (colonnes retirées, codes manquants) justifiés dans `params.yaml`.
  - [ ] Tests unitaires du nettoyage verts (`tests/`).

### 3. Exploration (EDA)  —  *gate : compréhension + décisions documentées*
- **Objet :** comprendre les comportements, détecter les schémas, poser des
  hypothèses sur les causes et les pistes de modélisation.
- **Dans le projet :** `notebooks/01_eda.ipynb`. L'EDA **nourrit les décisions**
  (colonnes, encodage, métrique) reportées dans `params.yaml` et documentées.
- **Definition of Done :**
  - [ ] Notebook exécuté sur les **vraies données**, graphiques et tableaux à l'appui.
  - [ ] Observations **écrites** + hypothèses sur les causes + pistes de modélisation.
  - [ ] Décisions de préparation tracées (et reportées dans `params.yaml`).

### 4. Modélisation  —  *gate : modèle entraîné et comparé, hyperparamètres réglés*
- **Objet :** entraîner et comparer des modèles. Les 4 étapes scikit-learn du cours :
  1) **choisir l'estimateur + ses hyperparamètres** (via le *cheat-sheet* sklearn),
  2) **entraîner** (`fit`), 3) **évaluer** (sur la validation), 4) **utiliser** (`predict`).
- **Dans le projet :** stage DVC `train` (`src/models/train.py`). Préprocessing +
  modèle dans un **même `Pipeline`** (appris sur `train` seul). Comparaison d'une
  **référence naïve** (`DummyClassifier`) et de modèles réels, suivi **MLflow**.
- **Bonnes pratiques exigées (grands labos + cours) :**
  - **Validation** en plus du train/test ; **cross-validation** (`cross_val_score`,
    K-Fold) **adaptée au temporel** (pas de K-Fold aléatoire qui violerait la règle d'or n°1).
  - **Recherche d'hyperparamètres** : `validation_curve` / **`GridSearchCV`**
    (jamais de valeurs posées au hasard et laissées telles quelles).
  - **Courbe d'apprentissage** pour juger la quantité de données utile.
  - Déséquilibre géré **sans fabriquer de fausses données** (`class_weight`, seuil).
- **Definition of Done :**
  - [ ] Une **référence naïve** + au moins un modèle réel entraînés et comparés.
  - [ ] Hyperparamètres **cherchés** (CV / GridSearchCV), pas posés arbitrairement.
  - [ ] Chaque run tracé dans **MLflow** ; meilleur modèle sauvegardé (`models/`).
  - [ ] Évaluation faite **sur la validation uniquement** ; le test reste intact.

### 5. Évaluation & Interprétation  —  *gate : verdict final sur le test, une fois*
- **Objet :** répondre aux 4 questions du cours — le modèle représente-t-il le
  phénomène ? résout-il le problème ? quelle marge d'erreur ? quelle performance ?
- **Dans le projet :** `src/models/metrics.py` (PR-AUC, ROC-AUC, rappel à X % FPR).
  L'**évaluation finale se fait UNE fois sur le test (mois 6)**, avec le seuil figé
  sur la validation.
- **Definition of Done :**
  - [ ] Métriques **finales sur le test** reportées (`reports/`), seuil figé AVANT.
  - [ ] **Interprétation écrite** : forces, limites, cas d'erreur.
  - [ ] **Critère d'acceptation** (`evaluation.min_recall_at_fpr`) fixé et confronté.

### 6. Mise en production  —  *gate : modèle servi et surveillé*
- **Objet :** déployer le modèle et mettre en place le suivi.
- **Dans le projet :** API **FastAPI** (`api/`) servant `models/model.joblib` ;
  **monitoring** de dérive à l'aide du jeu `prod` (mois 7). *(à venir)*
- **Definition of Done :**
  - [ ] Modèle servi par une API reproductible (chargement de `model.joblib`).
  - [ ] Monitoring / détection de dérive en place sur le jeu `prod`.
  - [ ] Procédure de redéploiement et de retour arrière documentée.

---

## État actuel (au fil du projet)

| Porte | Étape | État |
|---|---|---|
| 1 | Récupération | ✅ fait (`split`, DVC, remote B2) |
| 2 | Nettoyage | ✅ fait (`clean`) |
| 3 | Exploration | ✅ fait (notebook EDA) — observations à compléter au fil de l'eau |
| 4 | Modélisation | 🟡 baseline faite (dummy + logreg, MLflow) ; **à faire : cross-validation, GridSearchCV, courbe d'apprentissage** |
| 5 | Évaluation & Interprétation | 🟡 métriques sur validation faites ; **à faire : évaluation finale sur le test, interprétation écrite, critère d'acceptation** |
| 6 | Mise en production | ⬜ à venir (API FastAPI + monitoring) |

---

## Checklist avant chaque Pull Request

- [ ] Le travail correspond à **une seule porte** (ou une sous-partie claire).
- [ ] La **Definition of Done** de la porte concernée est respectée.
- [ ] **Aucune règle d'or** enfreinte (surtout : pas d'apprentissage sur le test, pas de fuite).
- [ ] Paramètres dans `params.yaml`, pipeline `dvc repro` à jour, runs MLflow tracés.
- [ ] `ruff` + `pytest` verts en local ; **CI verte** sur la PR.
- [ ] PR décrivant **problème → ce qui change → preuves → risques** ; revue demandée.
