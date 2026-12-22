import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit

from src.models.train import make_estimator, passes_acceptance, temporal_cv


def test_make_estimator_modeles_connus():
    assert isinstance(make_estimator("dummy", 0)[0], DummyClassifier)
    logreg, scale = make_estimator("logreg", 0)
    assert isinstance(logreg, LogisticRegression) and scale is True  # seul le linéaire est mis à l'échelle
    rf, scale = make_estimator("random_forest", 0)
    assert isinstance(rf, RandomForestClassifier) and scale is False
    hgb, scale = make_estimator("hist_gradient_boosting", 0)
    assert isinstance(hgb, HistGradientBoostingClassifier) and scale is False


def test_make_estimator_modele_inconnu():
    with pytest.raises(ValueError):
        make_estimator("inexistant", 0)


def test_make_estimator_xgboost():
    pytest.importorskip("xgboost")  # ignoré si xgboost n'est pas installé (ex. CI de lint)
    from xgboost import XGBClassifier

    est, scale = make_estimator("xgboost", 0, scale_pos_weight=99.0)
    assert isinstance(est, XGBClassifier) and scale is False
    assert est.get_params()["scale_pos_weight"] == 99.0


def test_temporal_cv_respecte_le_temps():
    cv = temporal_cv(3)
    assert isinstance(cv, TimeSeriesSplit) and cv.get_n_splits() == 3


def test_passes_acceptance():
    dummy = {"pr_auc": 0.01, "recall_at_5pct_fpr": 0.05}
    bon = {"pr_auc": 0.30, "recall_at_5pct_fpr": 0.65}
    rappel_faible = {"pr_auc": 0.30, "recall_at_5pct_fpr": 0.40}
    pas_mieux_que_dummy = {"pr_auc": 0.005, "recall_at_5pct_fpr": 0.90}

    assert passes_acceptance(bon, dummy, 0.05, 0.60) is True  # bat dummy ET rappel suffisant
    assert passes_acceptance(rappel_faible, dummy, 0.05, 0.60) is False  # rappel insuffisant
    assert passes_acceptance(bon, dummy, 0.05, None) is True  # pas de seuil -> battre dummy suffit
    assert passes_acceptance(pas_mieux_que_dummy, dummy, 0.05, None) is False  # ne bat pas dummy
