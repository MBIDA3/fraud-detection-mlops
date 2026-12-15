# Détection de fraude à l'ouverture de compte bancaire

Projet d'IA traditionnelle (Machine Learning) avec démarche MLOps : de l'analyse des données
au déploiement et au monitoring d'un modèle de détection de fraude.

> Statut : initialisation du projet. Les sections marquées _à venir_ sont complétées au fil de l'avancement.

## Équipe

| Membre | Rôle principal |
|---|---|
| _à compléter_ | Data / EDA |
| _à compléter_ | Modélisation |
| _à compléter_ | MLOps / CI |
| _à compléter_ | API / Monitoring |

## Problématique et données

Voir [docs/PROPOSAL.md](docs/PROPOSAL.md). Données : [Bank Account Fraud (NeurIPS 2022)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).

## Structure du dépôt

```
.
├── src/data/           # téléchargement et découpage temporel des données
├── tests/              # tests unitaires
├── api/                # API FastAPI (à venir)
├── notebooks/          # analyse exploratoire (à venir)
├── models/             # modèles entraînés (non versionnés par Git)
├── reports/            # rapports de monitoring et d'évaluation
├── docs/               # proposition et documentation
├── params.yaml         # tous les paramètres du projet
├── dvc.yaml            # pipeline reproductible
└── .github/workflows/  # intégration continue
```

## Installation

```bash
git clone <url-du-depot>
cd fraud-detection-mlops
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Récupérer les données

1. Créer un jeton Kaggle (Settings > API > Create New Token) et placer `kaggle.json` dans `~/.kaggle/`.
2. Lancer :

```bash
python -m src.data.download_data
```

Le script télécharge `Base.csv` puis le découpe par mois dans `data/processed/`
(train : mois 0-4, val : mois 5, test : mois 6, prod : mois 7).

## Versionnement des données (DVC)

Les données ne sont pas dans Git : Git ne garde que de petits fichiers « étiquettes » (`.dvc`, `dvc.lock`)
qui indiquent la version exacte des données utilisée.

```bash
dvc add data/raw/Base.csv   # versionne les données brutes (une fois, après téléchargement)
dvc repro                   # relance uniquement les étapes du pipeline qui ont changé
dvc dag                     # affiche l'enchaînement des étapes
```

Modifier un découpage dans `params.yaml` puis lancer `dvc repro` refait automatiquement l'étape concernée.

## Tests et qualité

```bash
ruff check .
pytest -q
```

## Choix MLOps

| Besoin | Outil | Statut |
|---|---|---|
| Reproductibilité | `params.yaml`, seeds, dépendances figées | en place |
| Versionnement des données et modèles | DVC | données et découpage en place, stockage distant à venir |
| Suivi des expériences | MLflow | à venir |
| Automatisation | DVC pipeline + GitHub Actions | CI sur `dev`, `staging` et `main` ; pipeline à compléter |
| Déploiement | FastAPI + Docker | à venir |
| Monitoring | Evidently | à venir |

## Utilisation de l'IA générative

Voir [AI_USAGE.md](AI_USAGE.md). Contribution de l'IA et de l'équipe détaillées.

## Contribuer

Voir [CONTRIBUTING.md](CONTRIBUTING.md).
