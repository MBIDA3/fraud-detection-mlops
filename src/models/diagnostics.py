"""Diagnostic du modèle retenu, avec les outils du cours (pages 40-41).

- `learning_curve` (courbe d'apprentissage) : le score progresse-t-il encore quand on
  ajoute des données ? Répond à « quelle quantité de données pour bien apprendre ».
- `validation_curve` : effet d'UN hyperparamètre sur le score d'entraînement et de
  validation. Un grand écart entre les deux courbes signale un sur-apprentissage.

Les deux utilisent la validation croisée TEMPORELLE (TimeSeriesSplit) et la PR-AUC,
sur un échantillon du train (ordre du temps conservé) pour rester rapides.

Usage :
    python -m src.models.diagnostics
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve, validation_curve

from src.config import load_params
from src.features.preprocess import split_columns
from src.models.train import CLEAN_DIR, METRICS_PATH, MODEL_PATH, subsample, temporal_cv

FIGURES = Path("reports/figures")
DIAGNOSTICS_PATH = Path("reports/diagnostics.json")


def plot_curves(x, train_scores, val_scores, xlabel: str, title: str, path: Path, log_x: bool = False):
    fig, ax = plt.subplots(figsize=(7, 4))
    for scores, label in [(train_scores, "entraînement"), (val_scores, "validation croisée")]:
        mean, std = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(x, mean, marker="o", label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)
    if log_x:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="PR-AUC", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    plt.switch_backend("Agg")  # pas de fenêtre : on enregistre seulement les images
    params = load_params()
    target, time_col, seed = params["data"]["target"], params["data"]["time_column"], params["seed"]
    diag = params["diagnostics"]
    search = params["train"]["search"]

    best_name = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["best_model"]
    pipeline = joblib.load(MODEL_PATH)

    train = pd.read_parquet(CLEAN_DIR / "train.parquet").sort_values(time_col).reset_index(drop=True)
    numerical, categorical = split_columns(train, [target, time_col])
    X, y = subsample(train[numerical + categorical], train[target], diag["sample_size"], seed)
    cv = temporal_cv(search["cv_temporal_splits"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    report = {"model": best_name, "sample_size": len(X)}

    sizes, tr, va = learning_curve(
        pipeline, X, y, train_sizes=np.linspace(0.2, 1.0, 5), cv=cv,
        scoring=search["scoring"], n_jobs=-1,
    )
    plot_curves(sizes, tr, va, "nombre de lignes d'entraînement",
                f"Courbe d'apprentissage - {best_name}", FIGURES / "learning_curve.png")
    report["learning_curve"] = {
        "train_sizes": sizes.tolist(), "train": tr.mean(axis=1).tolist(), "validation": va.mean(axis=1).tolist(),
    }

    grid = search["grids"].get(best_name, {})
    tunable = {k: v for k, v in grid.items() if len(v) > 1 and all(isinstance(x, (int, float)) for x in v)}
    if tunable:
        param, values = next(iter(tunable.items()))
        tr, va = validation_curve(
            pipeline, X, y, param_name=f"model__{param}", param_range=values, cv=cv,
            scoring=search["scoring"], n_jobs=-1,
        )
        plot_curves(values, tr, va, param, f"Courbe de validation - {best_name}",
                    FIGURES / "validation_curve.png", log_x=param == "C")
        report["validation_curve"] = {
            "param": param, "values": values, "train": tr.mean(axis=1).tolist(), "validation": va.mean(axis=1).tolist(),
        }

    DIAGNOSTICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Diagnostics de {best_name} -> {FIGURES}/ et {DIAGNOSTICS_PATH}")


if __name__ == "__main__":
    main()
