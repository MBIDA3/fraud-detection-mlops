import numpy as np
import pytest

from src.models.anomaly import IsolationForestScorer
from src.models.metrics import decide, decision_thresholds


def _donnees(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.05
    scores = rng.random(n) * 0.7 + y * 0.3
    return y, scores


def test_seuil_bloquer_plus_strict_que_verifier():
    y, scores = _donnees()
    t = decision_thresholds(y, scores, review_fpr=0.05, block_fpr=0.01)
    assert t["bloquer"] >= t["verifier"]
    assert t["rappel_bloquer"] <= t["rappel_verifier_ou_bloquer"]


def test_faux_positifs_plafonnes():
    y, scores = _donnees()
    t = decision_thresholds(y, scores, 0.05, 0.01)
    honnetes = ~y
    assert ((scores >= t["verifier"]) & honnetes).sum() / honnetes.sum() <= 0.05
    assert ((scores >= t["bloquer"]) & honnetes).sum() / honnetes.sum() <= 0.01


def test_decide_trois_niveaux():
    t = {"verifier": 0.5, "bloquer": 0.9}
    assert decide(0.1, t) == "accepter"
    assert decide(0.6, t) == "vérifier"
    assert decide(0.95, t) == "bloquer"


def test_block_fpr_incoherent_refuse():
    y, scores = _donnees()
    with pytest.raises(ValueError):
        decision_thresholds(y, scores, review_fpr=0.01, block_fpr=0.05)


def test_isolation_forest_note_plus_haut_les_anomalies():
    rng = np.random.default_rng(0)
    normaux = rng.normal(0, 1, size=(2000, 3))
    anomalies = rng.normal(8, 1, size=(20, 3))
    X = np.vstack([normaux, anomalies])
    model = IsolationForestScorer(n_estimators=100, random_state=0).fit(X)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (2020,) and ((proba >= 0) & (proba <= 1)).all()
    assert proba[-20:].mean() > proba[:2000].mean()
