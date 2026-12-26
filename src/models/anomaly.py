"""Isolation Forest (cours, pages 32-33) utilisé comme détecteur de fraude NON supervisé.

L'Isolation Forest apprend sans les étiquettes : il isole les points « rares ». Une
fraude est une anomalie, donc il doit lui donner un score élevé. On l'enveloppe ici
pour qu'il expose `predict_proba`, comme un classifieur : il se range ainsi dans le
même Pipeline, la même recherche d'hyperparamètres et les mêmes métriques que les
modèles supervisés, ce qui rend la comparaison équitable.

`contamination` (cours, page 33) = proportion attendue d'anomalies. On la fixe au
taux de fraude observé sur l'entraînement. Elle ne change que le seuil de `predict`,
pas le classement des scores utilisé par nos métriques.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import IsolationForest


class IsolationForestScorer(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=200, contamination="auto", random_state=None, n_jobs=1):
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        # y est ignoré à l'apprentissage : c'est ce qui rend le modèle non supervisé.
        self.forest_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(X)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        # score_samples est d'autant plus BAS que le point est anormal : on l'inverse.
        anomaly = np.clip(-self.forest_.score_samples(X), 0.0, 1.0)
        return np.column_stack([1.0 - anomaly, anomaly])

    def predict(self, X):
        # IsolationForest.predict renvoie -1 pour une anomalie, 1 sinon.
        return (self.forest_.predict(X) == -1).astype(int)
