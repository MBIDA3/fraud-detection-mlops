"""Prétraitement (cours, pages 42 à 45), regroupé dans un ColumnTransformer.

- Colonnes texte -> OneHotEncoder : les catégories n'ont pas d'ordre, un OrdinalEncoder
  inventerait des nombres « sans réel sens arithmétique ».
- Colonnes numériques -> imputation par la médiane (+ indicateur « valeur manquante »,
  car le fait qu'une valeur manque peut être un indice de fraude), puis RobustScaler,
  moins sensible aux valeurs aberrantes que StandardScaler ou MinMaxScaler.

Placé dans un Pipeline, ce prétraitement n'apprend (médianes, échelles, catégories)
que sur le jeu d'entraînement : pas de fuite de données vers la validation ou le test.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def split_columns(df: pd.DataFrame, exclude: list[str]) -> tuple[list[str], list[str]]:
    features = [c for c in df.columns if c not in exclude]
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    numerical = [c for c in features if c not in categorical]
    return numerical, categorical


def build_preprocessor(numerical: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", RobustScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numerical),
            # sparse_output=False : HistGradientBoosting n'accepte pas l'entrée creuse ;
            # dense convient à tous les modèles (peu de colonnes catégorielles dans BAF).
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
