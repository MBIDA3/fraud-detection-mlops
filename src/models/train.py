"""Étape « Modélisation » (porte 4) : compare plusieurs modèles et choisit le meilleur.

Le protocole est figé dans docs/MODELISATION.md et paramétré dans params.yaml
(section `train`). En résumé :

1. On compare les modèles de `train.models` : 4 modèles (logreg, knn entraîné sur
   un échantillon, random_forest, xgboost) face à la référence naïve `dummy`.
   isolation_forest, lightgbm et hist_gradient_boosting sont codés et en réserve.
2. Pour chacun, les hyperparamètres sont cherchés par `GridSearchCV` avec une
   **validation croisée temporelle** (jamais de K-fold aléatoire) — grilles,
   nombre de plis et métrique dans `train.search`.
3. Chaque modèle est entraîné sur le train (mois 0-4) et évalué sur la
   **validation** (mois 5). Le **test (mois 6) reste intact** pour la porte 5.
4. On choisit le meilleur modèle sur la PR-AUC, puis on confronte le **critère
   d'acceptation** (`evaluation.min_recall_at_fpr`) : la porte 4 n'est validée
   que si le modèle bat nettement `dummy` ET atteint le rappel exigé.

Chaque run est tracé dans MLflow (paramètres, métriques). Le meilleur modèle est
sauvegardé dans models/model.joblib ; le verdict et les deux seuils de décision
(vérifier / bloquer, fixés sur la validation) dans reports/metrics.json.

xgboost, lightgbm et mlflow sont importés paresseusement : ainsi ce module s'importe (et se
teste) avec seulement scikit-learn.

Usage :
    python -m src.models.train
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # pour comparer les runs
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.config import load_params
from src.features.preprocess import build_preprocessor, split_columns
from src.models.anomaly import IsolationForestScorer
from src.models.metrics import decision_thresholds, evaluate

CLEAN_DIR = Path("data/clean")
MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("reports/metrics.json")


def make_estimator(name: str, seed: int, scale_pos_weight: float = 1.0, fraud_rate: float = 0.01):
    """Renvoie (estimateur, besoin_de_mise_à_l_échelle).

    Le déséquilibre est géré sans fabriquer de fausses données :
    `class_weight="balanced"` (logreg, forêt, boosting sklearn) ou
    `scale_pos_weight` (xgboost, lightgbm). Les modèles fondés sur des distances ou
    des coefficients (logreg, knn) ont besoin d'une mise à l'échelle ; les arbres y
    sont insensibles.
    """
    if name == "dummy":
        # Référence naïve : prédit au hasard selon la proportion de fraudes.
        return DummyClassifier(strategy="stratified", random_state=seed), False
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed), True
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1), False
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed), False
    if name == "xgboost":
        # lazy : dépendance lourde, absente de la CI de lint
        from xgboost import XGBClassifier

        return (
            XGBClassifier(
                tree_method="hist",
                eval_metric="aucpr",
                scale_pos_weight=scale_pos_weight,
                random_state=seed,
                n_jobs=1,
            ),
            False,
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier  # lazy, comme xgboost

        return (
            LGBMClassifier(scale_pos_weight=scale_pos_weight, random_state=seed, n_jobs=1, verbose=-1),
            False,
        )
    if name == "knn":
        # Modèle des TP du cours (pages 28 et 37-40). Distance -> mise à l'échelle obligatoire.
        return KNeighborsClassifier(n_jobs=1), True
    if name == "isolation_forest":
        # Détection d'anomalies, non supervisée (cours, pages 32-33).
        return IsolationForestScorer(contamination=fraud_rate, random_state=seed), False
    raise ValueError(f"Modèle inconnu : {name}")


def subsample(X, y, n: int | None, seed: int):
    """Échantillon de n lignes qui conserve l'ordre du temps (pour les modèles lents comme KNN)."""
    if not n or n >= len(X):
        return X, y
    idx = X.sample(n=n, random_state=seed).index.sort_values()
    return X.loc[idx], y.loc[idx]


def temporal_cv(n_splits: int) -> TimeSeriesSplit:
    """Validation croisée respectant l'ordre du temps (les données doivent être triées)."""
    return TimeSeriesSplit(n_splits=n_splits)


def passes_acceptance(metrics: dict, dummy_metrics: dict, target_fpr: float, min_recall) -> bool:
    """Critère d'acceptation de la porte 4 : battre `dummy` ET rappel@FPR ≥ seuil.

    Si `min_recall` vaut None, il suffit de battre `dummy` (le seuil n'est pas encore fixé).
    """
    recall_key = f"recall_at_{int(target_fpr * 100)}pct_fpr"
    beats_dummy = metrics["pr_auc"] > dummy_metrics["pr_auc"]
    meets_recall = min_recall is None or metrics[recall_key] >= min_recall
    return bool(beats_dummy and meets_recall)


def main():
    import mlflow  # lazy : absent de la CI de lint ; requis seulement à l'exécution

    params = load_params()
    target = params["data"]["target"]
    time_col = params["data"]["time_column"]
    seed = params["seed"]
    target_fpr = params["evaluation"]["target_fpr"]
    min_recall = params["evaluation"]["min_recall_at_fpr"]
    selection_metric = params["evaluation"]["selection_metric"]
    search = params["train"]["search"]

    # Tri par le temps : TimeSeriesSplit suppose les lignes ordonnées chronologiquement.
    train = pd.read_parquet(CLEAN_DIR / "train.parquet").sort_values(time_col).reset_index(drop=True)
    val = pd.read_parquet(CLEAN_DIR / "val.parquet")
    exclude = [target, time_col]  # le mois sert au découpage, pas à prédire
    numerical, categorical = split_columns(train, exclude)
    cols = numerical + categorical
    X_train, y_train = train[cols], train[target]
    X_val, y_val = val[cols], val[target]

    # Poids de la classe positive pour xgboost = nb négatifs / nb positifs.
    positives = int(y_train.sum())
    scale_pos_weight = float((len(y_train) - positives) / max(positives, 1))
    fraud_rate = positives / len(y_train)
    subsamples = params["train"].get("subsample", {}) or {}

    mlflow.set_tracking_uri(params["train"]["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["train"]["mlflow"]["experiment"])

    cv = temporal_cv(search["cv_temporal_splits"])
    results = {}
    for name in params["train"]["models"]:
        estimator, scale = make_estimator(name, seed, scale_pos_weight, fraud_rate)
        X_fit, y_fit = subsample(X_train, y_train, subsamples.get(name), seed)
        pipeline = Pipeline(
            [("preprocess", build_preprocessor(numerical, categorical, scale)), ("model", estimator)]
        )
        grid = {f"model__{k}": v for k, v in search["grids"].get(name, {}).items()}
        with mlflow.start_run(run_name=name):
            if grid:
                srch = GridSearchCV(
                    pipeline, grid, scoring=search["scoring"], cv=cv, n_jobs=-1, refit=True
                )
                srch.fit(X_fit, y_fit)
                best = srch.best_estimator_
                mlflow.log_params({f"best__{k}": v for k, v in srch.best_params_.items()})
            else:
                best = pipeline.fit(X_fit, y_fit)
            scores = best.predict_proba(X_val)[:, 1]
            metrics = evaluate(y_val, scores, target_fpr)
            mlflow.log_params({"model": name, "seed": seed, "n_train_rows": len(X_fit)})
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        results[name] = (metrics, best, scores)
        print(f"{name:<22} " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    best_name = max(results, key=lambda n: results[n][0][selection_metric])
    best_metrics, best_pipeline, best_scores = results[best_name]
    dummy_metrics = results.get("dummy", (best_metrics, None, None))[0]
    accepted = passes_acceptance(best_metrics, dummy_metrics, target_fpr, min_recall)
    # Deux seuils de décision (accepter / vérifier / bloquer), fixés sur la validation.
    thresholds = decision_thresholds(
        y_val, best_scores, params["evaluation"]["review_fpr"], params["evaluation"]["block_fpr"]
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    report = {
        "best_model": best_name,
        "porte_4_validee": accepted,
        "critere": {"target_fpr": target_fpr, "min_recall_at_fpr": min_recall},
        **{f"val_{k}": v for k, v in best_metrics.items()},
        "seuils_decision": thresholds,
        "comparaison_val_pr_auc": {n: r[0]["pr_auc"] for n, r in results.items()},
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    verdict = "VALIDÉE" if accepted else "NON VALIDÉE — itérer (features, modèles, réglages)"
    print(f"Meilleur modèle : {best_name} -> {MODEL_PATH} | Porte 4 : {verdict}")


if __name__ == "__main__":
    main()
