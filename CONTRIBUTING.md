# Guide de contribution

## Workflow Git

```
feat/... ou fix/...  ->  dev  ->  staging  ->  main
   (une tâche)        (intégration) (validation) (livrable)
```

| Branche | Rôle |
|---|---|
| `feat/...`, `fix/...` | Une tâche, une personne, partie de `dev` à jour |
| `dev` | Intégration du travail de l'équipe |
| `staging` | Validation : pipeline complet, évaluation finale, test de l'API dans Docker |
| `main` | Version stable et livrable |

- On ne pousse jamais directement sur `dev`, `staging` ou `main` : tout passe par une **Pull Request**.
- Chaque PR est relue par au moins un autre membre et la CI doit être verte avant la fusion.
- Une seule personne travaille sur un notebook donné à la fois (les notebooks se fusionnent mal).
- Les commits sont petits, fréquents et explicites.

Démarrer une nouvelle tâche :

```bash
git checkout dev
git pull
git checkout -b feat/ma-tache
```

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
