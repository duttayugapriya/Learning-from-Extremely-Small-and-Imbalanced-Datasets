"""Main driver: reproduces the point-accuracy/ECE table with TabPFN added,
and runs CV+/jackknife+ conformal evaluation in the same loop.

Outputs (in results/):
  results_pointwise.csv   -> method,n,n_runs,auc_mean,auc_std,ece_mean  (+ std)
  results_conformal.csv   -> method,n,coverage_mean,set_size_mean,target,...
  failures.csv            -> logged per-cell failures (dropped configs)
"""

import os
import warnings
import numpy as np
import pandas as pd

from config import (METHODS, TRAIN_SIZES, N_REPEATS, GLOBAL_SEED,
                    ECE_N_BINS, CONFIDENCE_LEVEL)
from data import (load_openml_classification, frozen_test_split,
                  stratified_subsample, leakage_safe_preprocess)
from estimators import make_estimator
from metrics import compute_auc, expected_calibration_error, positive_class_proba
from conformal import conformal_eval_classification

warnings.filterwarnings("ignore")   # sklearn convergence spam at small n
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# (name, OpenML data_id). Sonar = 40, matching your existing run.
DATASETS = [("sonar", 40)]


def run_cell(method, X_pool, y_pool, X_test, y_test, n, repeat):
    """One (method, n, repeat) cell. Returns (pointwise_row, conformal_row)."""
    seed = GLOBAL_SEED + repeat
    X_sub, y_sub = stratified_subsample(X_pool, y_pool, n, seed)
    X_sub_s, X_test_s = leakage_safe_preprocess(X_sub, X_test)

    # --- point accuracy + calibration (fresh estimator) ---
    est = make_estimator(method, seed)
    est.fit(X_sub_s, y_sub)
    proba = positive_class_proba(est, X_test_s)
    auc = compute_auc(y_test, proba)
    ece = expected_calibration_error(y_test, proba, n_bins=ECE_N_BINS)

    # --- conformal (fresh estimator; MAPIE refits internally) ---
    conf_est = make_estimator(method, seed)
    conf = conformal_eval_classification(
        conf_est, X_sub_s, y_sub, X_test_s, y_test,
        confidence_level=CONFIDENCE_LEVEL, seed=seed,
    )

    point_row = {"method": method, "n": n, "repeat": repeat,
                 "auc": auc, "ece": ece}
    conf_row = {"method": method, "n": n, "repeat": repeat, **conf}
    return point_row, conf_row


def main():
    all_points, all_conf, failures = [], [], []

    for ds_name, data_id in DATASETS:
        print(f"\n=== Dataset: {ds_name} (OpenML {data_id}) ===")
        X, y = load_openml_classification(data_id)
        X_pool, y_pool, X_test, y_test = frozen_test_split(X, y)
        print(f"pool={len(y_pool)}  frozen_test={len(y_test)}  "
              f"features={X.shape[1]}")

        for method in METHODS:
            for n in TRAIN_SIZES:
                if n > len(y_pool):
                    continue
                for rep in range(N_REPEATS):
                    try:
                        p, c = run_cell(method, X_pool, y_pool,
                                        X_test, y_test, n, rep)
                        p["dataset"] = c["dataset"] = ds_name
                        all_points.append(p)
                        all_conf.append(c)
                        if c.get("error"):
                            failures.append({"dataset": ds_name,
                                             "method": method, "n": n,
                                             "repeat": rep,
                                             "error": c["error"]})
                    except Exception as e:               # noqa: BLE001
                        failures.append({"dataset": ds_name, "method": method,
                                         "n": n, "repeat": rep,
                                         "error": f"{type(e).__name__}: {e}"})
                print(f"  done: {method:8s} n={n}")

    _aggregate_and_save(all_points, all_conf, failures)


def _aggregate_and_save(all_points, all_conf, failures):
    pts = pd.DataFrame(all_points)
    conf = pd.DataFrame(all_conf)

    # ---- pointwise table (matches your existing CSV schema) ----
    grp = pts.groupby(["dataset", "method", "n"])
    point_summary = grp.agg(
        n_runs=("auc", "size"),
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        ece_mean=("ece", "mean"),
        ece_std=("ece", "std"),
    ).reset_index()
    point_summary.to_csv(f"{RESULTS_DIR}/results_pointwise.csv", index=False)

    # ---- conformal table ----
    if not conf.empty:
        cg = conf.groupby(["dataset", "method", "n"])
        conf_summary = cg.agg(
            n_runs=("coverage", "size"),
            coverage_mean=("coverage", "mean"),
            coverage_std=("coverage", "std"),
            set_size_mean=("mean_set_size", "mean"),
            n_failures=("error", lambda s: (s != "").sum()),
        ).reset_index()
        conf_summary["target"] = CONFIDENCE_LEVEL
        conf_summary.to_csv(f"{RESULTS_DIR}/results_conformal.csv", index=False)
        print("\n--- conformal summary ---")
        print(conf_summary.to_string(index=False))

    # ---- failure log ----
    pd.DataFrame(failures).to_csv(f"{RESULTS_DIR}/failures.csv", index=False)

    print("\n--- pointwise summary ---")
    print(point_summary.to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/  "
          f"({len(failures)} failures logged)")


if __name__ == "__main__":
    main()
