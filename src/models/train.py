"""Étape « Modélisation » : entraîne et compare les modèles de référence.

Démarche du cours (page 21) : 1) choisir l'estimateur et ses hyperparamètres,
2) l'entraîner (fit), 3) l'évaluer, 4) l'utiliser (predict). L'évaluation se fait
sur le jeu de validation (mois 5) : le test (mois 6) reste intact jusqu'à la fin.

Chaque modèle est enregistré dans MLflow (paramètres, métriques, modèle) pour pouvoir
comparer les expériences. Le meilleur modèle (PR-AUC sur la validation) est sauvegardé
dans models/model.joblib et ses métriques dans reports/metrics.json (suivi par DVC).

Usage :
    python -m src.models.train
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # pour comparer les runs
"""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import load_params
from src.features.preprocess import build_preprocessor, split_columns
from src.models.metrics import evaluate

CLEAN_DIR = Path("data/clean")
MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("reports/metrics.json")


def make_estimator(name: str, params: dict, seed: int):
    if name == "dummy":
        # Référence naïve : prédit au hasard selon la proportion de fraudes.
        return DummyClassifier(strategy="stratified", random_state=seed), True
    if name == "logreg":
        # class_weight="balanced" compense le déséquilibre sans créer de fausses données (pas de SMOTE).
        p = params["logreg"]
        return (
            LogisticRegression(C=p["C"], max_iter=p["max_iter"], class_weight="balanced", random_state=seed),
            True,
        )
    raise ValueError(f"Modèle inconnu : {name}")


def main():
    params = load_params()
    target = params["data"]["target"]
    seed = params["seed"]
    target_fpr = params["evaluation"]["target_fpr"]
    train_params = params["train"]

    train = pd.read_parquet(CLEAN_DIR / "train.parquet")
    val = pd.read_parquet(CLEAN_DIR / "val.parquet")
    exclude = [target, params["data"]["time_column"]]  # le mois sert au découpage, pas à prédire
    numerical, categorical = split_columns(train, exclude)
    X_train, y_train = train[numerical + categorical], train[target]
    X_val, y_val = val[numerical + categorical], val[target]

    mlflow.set_tracking_uri(train_params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(train_params["mlflow"]["experiment"])

    results = {}
    for name in train_params["models"]:
        estimator, scale = make_estimator(name, train_params, seed)
        pipeline = Pipeline(
            [("preprocess", build_preprocessor(numerical, categorical, scale)), ("model", estimator)]
        )
        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)
            scores = pipeline.predict_proba(X_val)[:, 1]
            metrics = evaluate(y_val, scores, target_fpr)
            mlflow.log_params({"model": name, "seed": seed, **estimator.get_params()})
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
            # Format skops (plus sûr que pickle) ; numpy.dtype vient du OneHotEncoder.
            mlflow.sklearn.log_model(pipeline, name="model", skops_trusted_types=["numpy.dtype"])
        results[name] = (metrics, pipeline)
        print(f"{name:<8} " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    best = max(results, key=lambda n: results[n][0]["pr_auc"])
    best_metrics, best_pipeline = results[best]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps({"best_model": best, **{f"val_{k}": v for k, v in best_metrics.items()}}, indent=2),
        encoding="utf-8",
    )
    print(f"Meilleur modèle : {best} -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
