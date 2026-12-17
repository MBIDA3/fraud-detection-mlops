"""Préparation des données (étape `features` du pipeline DVC).

Ce script applique les décisions prises dans l'analyse exploratoire
(notebooks/01_eda.ipynb, section 9) :

1. Nettoyage (identique pour tous les jeux, rien n'est « appris ») :
   - suppression des colonnes inutiles (`device_fraud_count`, `month`) ;
   - remplacement des valeurs manquantes codées (-1 ou négatif) par NaN ;
   - ajout d'une colonne indicatrice `<colonne>_manquant` (0/1).
2. Transformation (apprise sur le TRAIN uniquement, puis appliquée partout) :
   - variables numériques : imputation par la médiane + standardisation ;
   - variables catégorielles : one-hot encoding ;
   - variables binaires et indicatrices : gardées telles quelles.

Entrées  : data/processed/{train,val,test,prod}.parquet  (créés par download_data.py)
Sorties  : data/features/{train,val,test,prod}.parquet   (prêts pour l'entraînement)
           models/preprocessor.joblib                    (réutilisé par l'API)

Tous les paramètres sont lus dans params.yaml (section `preprocessing`).

Usage :
    python -m src.data.preprocess
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SUFFIXE_MANQUANT = "_manquant"


# ---------------------------------------------------------------------------
# 1. Paramètres
# ---------------------------------------------------------------------------
def charger_params(chemin: str | Path = "params.yaml") -> dict:
    """Lit params.yaml et renvoie son contenu sous forme de dictionnaire."""
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# 2. Nettoyage : mêmes règles pour tous les jeux, rien n'est appris
# ---------------------------------------------------------------------------
def marquer_manquants(
    df: pd.DataFrame, colonnes_moins_un: list[str], colonnes_negatives: list[str]
) -> pd.DataFrame:
    """Remplace les valeurs manquantes codées par NaN et ajoute une indicatrice.

    - `colonnes_moins_un`   : la valeur -1 signifie « manquant ».
    - `colonnes_negatives`  : toute valeur négative signifie « manquant ».

    Pour chaque colonne traitée, on ajoute `<colonne>_manquant` qui vaut 1 si la
    valeur manquait, 0 sinon : l'EDA a montré que l'absence d'une valeur est
    liée à la fraude, on garde donc cette information.
    """
    df = df.copy()  # on ne modifie jamais le tableau reçu
    regles = [(c, "moins_un") for c in colonnes_moins_un] + [
        (c, "negatif") for c in colonnes_negatives
    ]
    for colonne, regle in regles:
        if regle == "moins_un":
            manquant = df[colonne] == -1
        else:
            manquant = df[colonne] < 0
        df[colonne + SUFFIXE_MANQUANT] = manquant.astype("int8")
        # astype(float) : une colonne d'entiers ne peut pas contenir NaN
        df[colonne] = df[colonne].astype("float32").mask(manquant, np.nan)
    return df


def nettoyer(df: pd.DataFrame, cfg: dict, colonne_temps: str) -> pd.DataFrame:
    """Supprime les colonnes inutiles puis marque les valeurs manquantes."""
    a_supprimer = cfg["drop_columns"] + [colonne_temps]
    df = df.drop(columns=[c for c in a_supprimer if c in df.columns])
    return marquer_manquants(df, cfg["missing_minus_one"], cfg["missing_negative"])


# ---------------------------------------------------------------------------
# 3. Transformation : apprise sur le train, appliquée à tous les jeux
# ---------------------------------------------------------------------------
def repartir_colonnes(df: pd.DataFrame, cfg: dict, cible: str) -> dict[str, list[str]]:
    """Range chaque colonne (hors cible) dans l'un des trois groupes de traitement."""
    categorielles = list(cfg["categorical_columns"])
    binaires = list(cfg["binary_columns"]) + [
        c for c in df.columns if c.endswith(SUFFIXE_MANQUANT)
    ]
    numeriques = [
        c for c in df.columns if c not in categorielles + binaires and c != cible
    ]
    return {"numeriques": numeriques, "categorielles": categorielles, "binaires": binaires}


def construire_preprocesseur(colonnes: dict[str, list[str]], cfg: dict) -> ColumnTransformer:
    """Crée (sans l'entraîner) l'objet scikit-learn qui transforme les données."""
    etapes_numeriques = [("imputation", SimpleImputer(strategy=cfg["impute_strategy"]))]
    if cfg["scale_numeric"]:
        etapes_numeriques.append(("standardisation", StandardScaler()))

    preprocesseur = ColumnTransformer(
        transformers=[
            ("num", Pipeline(etapes_numeriques), colonnes["numeriques"]),
            # handle_unknown="ignore" : une modalité jamais vue dans le train
            # (par exemple en production) donne une ligne de 0 au lieu d'une erreur.
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.int8),
                colonnes["categorielles"],
            ),
            ("bin", "passthrough", colonnes["binaires"]),
        ],
        # garde des noms lisibles : "income", "payment_type_AA"... (sans préfixe "num__")
        verbose_feature_names_out=False,
    )
    # renvoie des DataFrame pandas (avec les noms de colonnes) au lieu de tableaux numpy
    return preprocesseur.set_output(transform="pandas")


def preparer(
    jeux: dict[str, pd.DataFrame], cfg: dict, cible: str, colonne_temps: str
) -> tuple[dict[str, pd.DataFrame], ColumnTransformer]:
    """Nettoie tous les jeux, apprend la transformation sur le train, l'applique partout.

    Renvoie les jeux transformés (cible incluse) et le préprocesseur entraîné.
    """
    propres = {nom: nettoyer(df, cfg, colonne_temps) for nom, df in jeux.items()}

    colonnes = repartir_colonnes(propres["train"], cfg, cible)
    preprocesseur = construire_preprocesseur(colonnes, cfg)

    # .fit : apprend médianes, moyennes, écarts-types et modalités -> TRAIN SEULEMENT
    train = propres["train"]
    preprocesseur.fit(train.drop(columns=[cible]), train[cible])

    sorties = {}
    for nom, df in propres.items():
        # .transform : applique ce qui a été appris sur le train, sans rien réapprendre
        X = preprocesseur.transform(df.drop(columns=[cible])).astype("float32")
        X[cible] = df[cible].astype("int8").to_numpy()
        sorties[nom] = X
    return sorties, preprocesseur


# ---------------------------------------------------------------------------
# 4. Point d'entrée : lecture, préparation, écriture
# ---------------------------------------------------------------------------
def main() -> None:
    params = charger_params()
    cfg = params["preprocessing"]
    cible = params["data"]["target"]
    colonne_temps = params["data"]["time_column"]

    dossier_entree = Path(cfg["input_dir"])
    dossier_sortie = Path(cfg["output_dir"])
    dossier_sortie.mkdir(parents=True, exist_ok=True)

    # Les noms des jeux (train, val, test, prod) viennent de params.yaml
    jeux = {
        nom: pd.read_parquet(dossier_entree / f"{nom}.parquet")
        for nom in params["data"]["splits"]
    }

    sorties, preprocesseur = preparer(jeux, cfg, cible, colonne_temps)

    for nom, df in sorties.items():
        df.to_parquet(dossier_sortie / f"{nom}.parquet", index=False)
        print(f"{nom:<6} {df.shape[0]:>8} lignes x {df.shape[1]} colonnes")

    chemin_modele = Path(cfg["preprocessor_path"])
    chemin_modele.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocesseur, chemin_modele)
    print(f"Préprocesseur sauvegardé : {chemin_modele}")


if __name__ == "__main__":
    main()
