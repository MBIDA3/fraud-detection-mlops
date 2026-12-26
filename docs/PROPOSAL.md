# Proposition de projet (à soumettre pour validation)

## Problématique

À l'ouverture d'un compte bancaire, comment détecter automatiquement les demandes frauduleuses
(fausse identité, compte mule) tout en limitant le nombre de clients honnêtes bloqués à tort ?

## Données

Jeu **Bank Account Fraud (BAF), NeurIPS 2022** (Feedzai), fichier `Base.csv` : 1 million de demandes
d'ouverture de compte, environ 1 % de fraudes, avec une dimension temporelle (colonne `month`, de 0 à 7).
Source : https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022

## Objectifs

1. Construire un modèle de classification supervisée capable de repérer les fraudes.
2. Comparer plusieurs modèles : référence naïve, régression logistique, Random Forest, XGBoost, LightGBM,
   ainsi que les modèles du cours (KNN, et Isolation Forest en détection d'anomalies non supervisée).
3. Expliquer les décisions du modèle (SHAP).
4. Industrialiser : pipeline reproductible, suivi d'expériences, déploiement d'une API, monitoring de la dérive.

## Métriques (à justifier dans le rapport)

- **PR-AUC** : adaptée au fort déséquilibre des classes (l'accuracy est trompeuse).
- **Rappel à 5 % de faux positifs** : métrique métier, proportion de fraudes détectées pour un taux
  de clients honnêtes bloqués plafonné.
- Critère d'acceptation : **rappel ≥ 50 % à 5 % de faux positifs** sur la validation (à valider avec le professeur).
- Décision en trois niveaux : accepter, vérifier (seuil à 5 % de faux positifs) ou bloquer (seuil à 1 %).

## Protocole d'évaluation

Découpage temporel : mois 0-4 entraînement, mois 5 validation (hyperparamètres et seuil), mois 6 test
final (utilisé une seule fois), mois 7 simulation de production pour le monitoring.
