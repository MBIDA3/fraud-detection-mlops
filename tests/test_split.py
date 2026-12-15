import numpy as np
import pandas as pd

from src.data.download_data import SPLITS, split_by_month


def _fake_df(n=5000):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "month": rng.integers(0, 8, n),
            "fraud_bool": rng.random(n) < 0.01,
            "x": rng.random(n),
        }
    )


def test_split_covers_all_rows_without_overlap(tmp_path):
    df = _fake_df()
    stats = split_by_month(df, tmp_path)
    assert sum(n for n, _ in stats.values()) == len(df)


def test_splits_respect_time_order(tmp_path):
    split_by_month(_fake_df(), tmp_path)
    train = pd.read_parquet(tmp_path / "train.parquet")
    test = pd.read_parquet(tmp_path / "test.parquet")
    assert train["month"].max() < test["month"].min()


def test_split_months_are_disjoint():
    seen = [m for months in SPLITS.values() for m in months]
    assert len(seen) == len(set(seen))
