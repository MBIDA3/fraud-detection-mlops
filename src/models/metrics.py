"""Métriques adaptées au fort déséquilibre des classes, et règle de décision.

L'accuracy (la métrique par défaut de `model.score`, cours page 21) est inutilisable
ici : un modèle qui répond toujours « pas fraude » obtient environ 99 %. On utilise :
- la PR-AUC (average precision) : qualité globale du classement des fraudes ;
- le rappel à X % de faux positifs : part des fraudes détectées quand on n'accepte
  de déranger à tort que X % des clients honnêtes (métrique métier de BAF).

Décision en trois niveaux (présentation, slide 4) : accepter, vérifier ou bloquer.
Deux seuils sont fixés sur la VALIDATION :
- « bloquer » au-delà du seuil qui donne `block_fpr` faux positifs (très sûr) ;
- « vérifier » entre ce seuil et celui qui donne `review_fpr` faux positifs ;
- « accepter » en dessous.
Au total, au plus `review_fpr` des clients honnêtes sont dérangés (vérifiés ou bloqués).
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

DECISIONS = ("accepter", "vérifier", "bloquer")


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


def decision_thresholds(y_true, scores, review_fpr: float = 0.05, block_fpr: float = 0.01) -> dict:
    """Seuils « vérifier » et « bloquer », avec le rappel obtenu à chacun."""
    if block_fpr > review_fpr:
        raise ValueError("block_fpr doit être inférieur ou égal à review_fpr")
    review_recall, review_threshold = recall_at_fpr(y_true, scores, review_fpr)
    block_recall, block_threshold = recall_at_fpr(y_true, scores, block_fpr)
    return {
        "verifier": review_threshold,
        "bloquer": block_threshold,
        "rappel_verifier_ou_bloquer": review_recall,
        "rappel_bloquer": block_recall,
    }


def decide(score: float, thresholds: dict) -> str:
    """Transforme une probabilité de fraude en décision métier."""
    if score >= thresholds["bloquer"]:
        return "bloquer"
    if score >= thresholds["verifier"]:
        return "vérifier"
    return "accepter"
