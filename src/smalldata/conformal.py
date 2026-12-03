"""Cross-conformal (CV+) and jackknife+ (LeaveOneOut) wrappers.

Design choices, per the frozen protocol:
  * n <= LOO_THRESHOLD -> LeaveOneOut() (jackknife+)
  * else               -> KFold (CV+), 5 splits
  * APS conformity score for classification (adaptive set sizes)
  * "plus" method for regression (== CV+/jackknife+)

Guarantees (Barber et al. 2021): jackknife+/CV+ give marginal coverage
>= 1 - 2*alpha. We report *empirical* coverage against the nominal target,
plus set size / interval width -- that gap is the reliability story.
"""

import numpy as np
from sklearn.model_selection import KFold, LeaveOneOut
from mapie.classification import CrossConformalClassifier
from mapie.regression import CrossConformalRegressor

from config import (CONFIDENCE_LEVEL, LOO_THRESHOLD, KFOLD_SPLITS,
                    CLASSIF_CONFORMITY, REGR_METHOD)


def _pick_cv(n, seed):
    """LOO (jackknife+) at very small n, else KFold (CV+)."""
    if n <= LOO_THRESHOLD:
        return LeaveOneOut(), "loo(jackknife+)"
    return KFold(n_splits=KFOLD_SPLITS, shuffle=True, random_state=seed), \
        f"kfold{KFOLD_SPLITS}(cv+)"


def conformal_eval_classification(estimator, X_train, y_train,
                                  X_test, y_test,
                                  confidence_level=CONFIDENCE_LEVEL, seed=0):
    """CV+/jackknife+ conformal classification.

    Returns a dict with empirical coverage, mean set size, the CV scheme
    used, and (on failure) an 'error' key instead of crashing the sweep.
    """
    n = len(y_train)
    cv, cv_name = _pick_cv(n, seed)

    try:
        ccc = CrossConformalClassifier(
            estimator=estimator,
            confidence_level=confidence_level,
            conformity_score=CLASSIF_CONFORMITY,
            cv=cv,
            random_state=seed,
        ).fit_conformalize(X_train, y_train)

        # predict_set returns (labels, sets) with sets shape
        # (n_test, n_class, n_confidence_levels). One level -> take [..., 0].
        _, pred_sets = ccc.predict_set(X_test)
        pred_sets = pred_sets[:, :, 0]

        # MAPIE orders set columns by the sorted unique training labels.
        classes = np.unique(y_train)
        class_to_col = {c: i for i, c in enumerate(classes)}
        col_idx = np.array([class_to_col[v] for v in y_test])

        covered = pred_sets[np.arange(len(y_test)), col_idx]
        coverage = float(covered.mean())
        mean_set_size = float(pred_sets.sum(axis=1).mean())

        return {
            "coverage": coverage,
            "mean_set_size": mean_set_size,
            "target": confidence_level,
            "cv_scheme": cv_name,
            "error": "",
        }
    except Exception as e:                       # noqa: BLE001 -- log, don't crash
        return {
            "coverage": np.nan,
            "mean_set_size": np.nan,
            "target": confidence_level,
            "cv_scheme": cv_name,
            "error": f"{type(e).__name__}: {e}",
        }


def conformal_eval_regression(estimator, X_train, y_train,
                              X_test, y_test,
                              confidence_level=CONFIDENCE_LEVEL, seed=0):
    """CV+/jackknife+ conformal regression (guarantee >= 1 - 2*alpha)."""
    n = len(y_train)
    cv, cv_name = _pick_cv(n, seed)

    try:
        ccr = CrossConformalRegressor(
            estimator=estimator,
            confidence_level=confidence_level,
            method=REGR_METHOD,        # "plus" == CV+/jackknife+
            cv=cv,
            random_state=seed,
        ).fit_conformalize(X_train, y_train)

        _, intervals = ccr.predict_interval(X_test)   # (n_test, 2, n_levels)
        lo, hi = intervals[:, 0, 0], intervals[:, 1, 0]

        y_test = np.asarray(y_test, dtype=float)
        coverage = float(((y_test >= lo) & (y_test <= hi)).mean())
        mean_width = float((hi - lo).mean())

        return {
            "coverage": coverage,
            "mean_interval_width": mean_width,
            "target": confidence_level,
            "cv_scheme": cv_name,
            "error": "",
        }
    except Exception as e:                       # noqa: BLE001
        return {
            "coverage": np.nan,
            "mean_interval_width": np.nan,
            "target": confidence_level,
            "cv_scheme": cv_name,
            "error": f"{type(e).__name__}: {e}",
        }
