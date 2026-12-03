"""AUC and Expected Calibration Error, robust to tiny test sets."""

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auc(y_true, proba_pos):
    """Binary AUC. Returns np.nan if only one class present in y_true."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, proba_pos)


def expected_calibration_error(y_true, proba_pos, n_bins=10):
    """Standard ECE with equal-width bins on the positive-class probability.

    y_true      : array of {0,1}
    proba_pos   : predicted P(y=1)
    """
    y_true = np.asarray(y_true).astype(int)
    proba_pos = np.asarray(proba_pos, dtype=float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(proba_pos, bins[1:-1], right=False)

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        conf = proba_pos[mask].mean()
        acc = y_true[mask].mean()          # fraction of positives in bin
        ece += (mask.sum() / n) * abs(acc - conf)
    return ece


def positive_class_proba(estimator, X):
    """Extract P(y = positive class) uniformly across estimators.
    Assumes binary classification; positive class = classes_[1]."""
    proba = estimator.predict_proba(X)
    # classes_ is sorted; column 1 is the 'positive' class for {0,1} labels
    return proba[:, 1]
