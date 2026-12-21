"""Étape « Nettoyage » du cycle data science.

- Les valeurs négatives qui codent un manque deviennent des NaN : un modèle ne doit pas
  lire « -1 mois à l'adresse » comme une vraie durée.
- Les colonnes constantes ou inutiles sont retirées.

Le nettoyage ne fait que des transformations ligne par ligne, sans rien apprendre des
données : il peut donc être appliqué à tous les jeux sans fuite d'information.
L'imputation (qui, elle, apprend une médiane) se fait plus tard, dans le Pipeline
scikit-learn, uniquement sur l'entraînement.

Usage :
    python -m src.data.clean
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_params

PROCESSED_DIR = Path("data/processed")
CLEAN_DIR = Path("data/clean")


def clean(df: pd.DataFrame, negative_as_missing: list[str], drop_columns: list[str]) -> pd.DataFrame:
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])
    for col in negative_as_missing:
        if col in df.columns:
            df[col] = df[col].astype("float64").mask(df[col] < 0, np.nan)
    return df


def main():
    params = load_params()["clean"]
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test", "prod"]:
        df = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
        out = clean(df, params["negative_as_missing"], params["drop_columns"])
        out.to_parquet(CLEAN_DIR / f"{split}.parquet", index=False)
        print(f"{split:<6} {out.shape[0]:>8} lignes x {out.shape[1]} colonnes")


if __name__ == "__main__":
    main()
