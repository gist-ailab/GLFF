import numpy as np
from scipy.integrate import trapezoid
from sklearn.metrics import roc_auc_score, roc_curve


def _failure_scores(outputs, targets):
    confidence = np.max(outputs, axis=1)
    predicted = np.argmax(outputs, axis=1)
    failures = (predicted != targets).astype(int)
    return confidence, failures


def compute_aurc(outputs, targets):
    """Compute the area under the risk-coverage curve."""
    confidence, failures = _failure_scores(outputs, targets)
    sorted_failures = failures[np.argsort(confidence)]
    prefix_sizes = np.arange(1, len(failures) + 1)
    coverage = prefix_sizes / len(failures)
    risk = np.cumsum(sorted_failures) / prefix_sizes
    return trapezoid(risk, coverage)


def compute_auroc(outputs, targets):
    """Compute ROC AUC for failure prediction."""
    confidence, failures = _failure_scores(outputs, targets)
    return roc_auc_score(failures, -confidence)


def compute_fpr95(outputs, targets):
    """Find the false positive rate at the point closest to 95% TPR."""
    confidence, failures = _failure_scores(outputs, targets)
    fpr, tpr, _ = roc_curve(failures, -confidence)
    return fpr[np.argmin(np.abs(tpr - 0.95))]
