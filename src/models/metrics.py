"""Métriques adaptées au fort déséquilibre des classes.

L'accuracy (la métrique par défaut de `model.score`) est inutilisable ici : un modèle
qui répond toujours « pas fraude » obtient environ 99 %. On utilise donc :
- la PR-AUC (average precision) : qualité globale du classement des fraudes ;
- le rappel à X % de faux positifs : part des fraudes détectées quand on n'accepte
  de bloquer à tort que X % des clients honnêtes (métrique métier de BAF).
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def recall_at_fpr(y_true, scores, target_fpr: float = 0.05) -> tuple[float, float]:
    """Renvoie (rappel, seuil) pour le taux de faux positifs le plus proche sans dépasser target_fpr."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    ok = np.where(fpr <= target_fpr)[0]
    best = ok[-1]
    return float(tpr[best]), float(thresholds[best])


def evaluate(y_true, scores, target_fpr: float = 0.05) -> dict:
    recall, threshold = recall_at_fpr(y_true, scores, target_fpr)
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        f"recall_at_{int(target_fpr * 100)}pct_fpr": recall,
        "threshold": threshold,
    }
