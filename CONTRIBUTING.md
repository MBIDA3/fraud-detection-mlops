# Guide de contribution

## Workflow Git

- `main` est protégée : on ne pousse jamais directement dessus.
- Une branche par fonctionnalité : `feat/eda`, `feat/train-lightgbm`, `fix/split-bug`...
- Chaque modification passe par une **Pull Request** relue par au moins un autre membre.
- Les commits sont petits, fréquents et explicites.

## Messages de commit (format conventionnel)

```
feat: ajoute l'entraînement LightGBM avec suivi MLflow
fix: corrige la fuite de données dans le rééquilibrage
docs: documente le pipeline DVC
test: ajoute les tests du découpage temporel
chore: met à jour les dépendances
```

## Avant de proposer une PR

```bash
ruff check .
pytest -q
```

## Règles data science

- Aucune donnée dans Git : DVC uniquement.
- Toute valeur configurable va dans `params.yaml`.
- Le jeu de test (mois 6) n'est utilisé qu'une seule fois, à la fin.
