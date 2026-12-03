"""Data loading, frozen test split, leakage-safe subsampling."""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from config import TEST_FRACTION, GLOBAL_SEED


def load_openml_classification(data_id):
    """Load a binary/multiclass OpenML dataset as (X, y) float/int arrays."""
    ds = fetch_openml(data_id=data_id, as_frame=True)
    X = ds.data.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    y = LabelEncoder().fit_transform(ds.target.to_numpy())
    # keep only complete rows (simple, transparent NA handling)
    keep = ~np.isnan(X).any(axis=1)
    return X[keep], y[keep]


def frozen_test_split(X, y, seed=GLOBAL_SEED):
    """Freeze the held-out test set ONCE, before any subsampling.
    Stratified so class balance is preserved in the frozen test set."""
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=TEST_FRACTION, random_state=seed, stratify=y
    )
    return X_pool, y_pool, X_test, y_test


def stratified_subsample(X_pool, y_pool, n, seed):
    """Draw a stratified subsample of size ~n from the training pool.
    Falls back gracefully if a class is too rare for exact stratification."""
    rng = np.random.RandomState(seed)
    classes = np.unique(y_pool)
    per_class = max(1, n // len(classes))

    idx = []
    for c in classes:
        c_idx = np.where(y_pool == c)[0]
        take = min(per_class, len(c_idx))
        idx.extend(rng.choice(c_idx, size=take, replace=False))
    idx = np.array(idx)

    # top up to n with random remaining samples if rounding left us short
    if len(idx) < n:
        remaining = np.setdiff1d(np.arange(len(y_pool)), idx)
        extra = min(n - len(idx), len(remaining))
        if extra > 0:
            idx = np.concatenate([idx, rng.choice(remaining, extra,
                                                  replace=False)])
    rng.shuffle(idx)
    return X_pool[idx], y_pool[idx]


def leakage_safe_preprocess(X_train_sub, X_test):
    """Fit the scaler ONLY on the subsample, then transform both.

    FAIRNESS NOTE (record in protocol doc): the same StandardScaler is
    applied to *all* method families, including TabPFN. TabPFN also does
    its own internal preprocessing and is robust to raw features, so
    scaling matters far less for it than for SVM/logreg. We keep one
    shared pipeline so preprocessing is not a hidden confound.
    """
    scaler = StandardScaler().fit(X_train_sub)
    return scaler.transform(X_train_sub), scaler.transform(X_test)
