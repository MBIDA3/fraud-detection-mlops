import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import (
    SUFFIXE_MANQUANT,
    charger_params,
    marquer_manquants,
    nettoyer,
    preparer,
)

PARAMS = charger_params()
CFG = PARAMS["preprocessing"]
CIBLE = PARAMS["data"]["target"]
TEMPS = PARAMS["data"]["time_column"]


def _fake_df(n=400, seed=0, os_values=("windows", "linux")):
    """Petit jeu factice qui a les mêmes colonnes utiles que Base.csv."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            CIBLE: (rng.random(n) < 0.1).astype("int64"),
            TEMPS: rng.integers(0, 5, n),
            "income": rng.random(n),
            "credit_risk_score": rng.integers(-50, 300, n),  # vrais négatifs
            "device_fraud_count": np.zeros(n, dtype="int64"),
            "intended_balcon_amount": rng.normal(0, 10, n),
        }
    )
    for c in CFG["missing_minus_one"]:
        df[c] = np.where(rng.random(n) < 0.3, -1, rng.integers(0, 100, n))
    for c in CFG["binary_columns"]:
        df[c] = rng.integers(0, 2, n)
    for c in CFG["categorical_columns"]:
        df[c] = rng.choice(["A", "B", "C"], n)
    df["device_os"] = rng.choice(list(os_values), n)
    return df


def test_moins_un_devient_nan_avec_indicatrice():
    df = pd.DataFrame({"x": [5, -1, 3, -1]})
    out = marquer_manquants(df, colonnes_moins_un=["x"], colonnes_negatives=[])
    assert out["x"].isna().tolist() == [False, True, False, True]
    assert out["x" + SUFFIXE_MANQUANT].tolist() == [0, 1, 0, 1]


def test_tout_negatif_devient_nan():
    df = pd.DataFrame({"montant": [10.0, -0.5, -12.3, 0.0]})
    out = marquer_manquants(df, colonnes_moins_un=[], colonnes_negatives=["montant"])
    assert out["montant"].isna().tolist() == [False, True, True, False]


def test_le_tableau_d_origine_n_est_pas_modifie():
    df = pd.DataFrame({"x": [5, -1]})
    marquer_manquants(df, colonnes_moins_un=["x"], colonnes_negatives=[])
    assert df["x"].tolist() == [5, -1]


def test_nettoyer_supprime_les_colonnes_inutiles():
    out = nettoyer(_fake_df(), CFG, TEMPS)
    assert "device_fraud_count" not in out.columns
    assert TEMPS not in out.columns


def test_nettoyer_garde_les_vrais_negatifs():
    out = nettoyer(_fake_df(), CFG, TEMPS)
    assert (out["credit_risk_score"] < 0).any()
    assert "credit_risk_score" + SUFFIXE_MANQUANT not in out.columns


@pytest.fixture
def resultat():
    jeux = {
        "train": _fake_df(seed=1),
        # "macintosh" n'existe pas dans le train : modalité inconnue
        "val": _fake_df(seed=2, os_values=("windows", "macintosh")),
    }
    return preparer(jeux, CFG, CIBLE, TEMPS)


def test_memes_colonnes_dans_tous_les_jeux(resultat):
    sorties, _ = resultat
    assert sorties["train"].columns.tolist() == sorties["val"].columns.tolist()


def test_plus_aucun_nan_apres_transformation(resultat):
    sorties, _ = resultat
    for df in sorties.values():
        assert not df.isna().any().any()


def test_modalite_inconnue_ne_plante_pas(resultat):
    sorties, _ = resultat
    colonnes_os = [c for c in sorties["val"].columns if c.startswith("device_os_")]
    assert "device_os_macintosh" not in colonnes_os  # appris sur le train seulement
    assert set(colonnes_os) == {"device_os_linux", "device_os_windows"}


def test_standardisation_apprise_sur_le_train(resultat):
    sorties, _ = resultat
    # Sur le train, une variable standardisée a une moyenne proche de 0
    assert abs(sorties["train"]["income"].mean()) < 1e-5


def test_la_cible_est_conservee(resultat):
    sorties, _ = resultat
    assert set(sorties["train"][CIBLE].unique()) <= {0, 1}
