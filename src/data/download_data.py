"""Télécharge le jeu Bank Account Fraud (BAF, NeurIPS 2022) depuis Kaggle
et le découpe dans le temps (colonne `month`) en train / val / test / prod.

Prérequis :
    pip install kaggle pandas pyarrow
    Placer son jeton Kaggle dans ~/.kaggle/kaggle.json
    (kaggle.com > Settings > API > Create New Token)

Usage :
    python -m src.data.download_data            # télécharge + découpe
    python -m src.data.download_data --skip-download   # découpe seulement
"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd

DATASET = "sgpjesus/bank-account-fraud-dataset-neurips-2022"
FILE = "Base.csv"
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Découpage temporel : on n'évalue jamais sur des mois vus à l'entraînement.
SPLITS = {
    "train": [0, 1, 2, 3, 4],
    "val": [5],    # réglage des hyperparamètres et du seuil
    "test": [6],   # évaluation finale, utilisée une seule fois
    "prod": [7],   # données "futures" envoyées à l'API pour le monitoring
}


def download(raw_dir: Path = RAW_DIR) -> Path:
    from kaggle.api.kaggle_api_extended import KaggleApi

    raw_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_file(DATASET, FILE, path=str(raw_dir), force=False)

    zipped = raw_dir / f"{FILE}.zip"
    if zipped.exists():
        with zipfile.ZipFile(zipped) as z:
            z.extractall(raw_dir)
        zipped.unlink()
    return raw_dir / FILE


def split_by_month(df: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, months in SPLITS.items():
        part = df[df["month"].isin(months)]
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        stats[name] = (len(part), round(part["fraud_bool"].mean() * 100, 2))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    csv_path = RAW_DIR / FILE if args.skip_download else download()
    df = pd.read_csv(csv_path)
    for name, (n, rate) in split_by_month(df).items():
        print(f"{name:<6} {n:>8} lignes  |  fraude : {rate} %")


if __name__ == "__main__":
    main()
