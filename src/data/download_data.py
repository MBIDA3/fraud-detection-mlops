"""Télécharge le jeu Bank Account Fraud (BAF, NeurIPS 2022) depuis Kaggle
et le découpe dans le temps (colonne `month`) en train / val / test / prod.

Prérequis :
    pip install kaggle pandas pyarrow
    Placer sa clé Kaggle dans ~/.kaggle/kaggle.json
    (kaggle.com > Settings > Jetons API > Créer une clé API legacy)

Usage :
    python -m src.data.download_data            # télécharge + découpe
    python -m src.data.download_data --skip-download   # découpe seulement
"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd
import yaml

PARAMS_FILE = Path("params.yaml")
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Tous les réglages viennent de params.yaml (source unique, suivie par DVC).
with open(PARAMS_FILE, encoding="utf-8") as f:
    _DATA_PARAMS = yaml.safe_load(f)["data"]

DATASET = _DATA_PARAMS["dataset"]
FILE = _DATA_PARAMS["file"]
TARGET = _DATA_PARAMS["target"]
TIME_COLUMN = _DATA_PARAMS["time_column"]
# Découpage temporel : on n'évalue jamais sur des mois vus à l'entraînement.
SPLITS = _DATA_PARAMS["splits"]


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
        part = df[df[TIME_COLUMN].isin(months)]
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        stats[name] = (len(part), round(part[TARGET].mean() * 100, 2))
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
