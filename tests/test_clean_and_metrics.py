import numpy as np
import pandas as pd

from src.data.clean import clean
from src.models.metrics import evaluate, recall_at_fpr


def test_negative_values_become_missing():
    df = pd.DataFrame({"bank_months_count": [-1, 5, 12], "income": [0.1, 0.5, 0.9]})
    out = clean(df, ["bank_months_count"], [])
    assert out["bank_months_count"].isna().tolist() == [True, False, False]
    assert out["income"].tolist() == [0.1, 0.5, 0.9]  # les autres colonnes ne bougent pas


def test_drop_columns_ignores_missing_ones():
    df = pd.DataFrame({"device_fraud_count": [0, 0], "x": [1, 2]})
    out = clean(df, [], ["device_fraud_count", "absente"])
    assert list(out.columns) == ["x"]


def test_perfect_model_has_full_recall():
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.95])
    recall, _ = recall_at_fpr(y, scores, 0.05)
    assert recall == 1.0
    assert evaluate(y, scores)["pr_auc"] == 1.0


def test_recall_at_fpr_respects_fpr_limit():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.05
    scores = rng.random(5000) + y * 0.3
    recall, threshold = recall_at_fpr(y, scores, 0.05)
    fpr = ((scores >= threshold) & ~y).sum() / (~y).sum()
    assert fpr <= 0.05
    assert 0 < recall < 1
