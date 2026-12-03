import warnings
warnings.filterwarnings("ignore")

import numpy as np
import openml
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.metrics import average_precision_score
from imblearn.over_sampling import SMOTE
from tabpfn import TabPFNClassifier

# ============================================
# CONFIGURATION (Adjust REPEATS=10 for final paper run)
# ============================================
DATASETS = [
    ("blood_transfusion", 1464),
    ("kc1",               1067),
    ("climate_crashes",   40994),
    ("pc1",               1068),
    ("ozone_8hr",         1487),
]
SAMPLE_SIZES = [20, 50, 100, 200]
REPEATS = 5
ALPHA = 0.10
MAX_CV_FOLDS = 3
TABPFN_ESTIMATORS = 2

# ============================================
# HELPERS: DATA, METRICS, CONFORMAL QUANTILES
# ============================================
def load_binary_openml(ds_id):
    ds = openml.datasets.get_dataset(ds_id)
    X_df, y_ser, _, _ = ds.get_data(target=ds.default_target_attribute)
    X = X_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)

    # Always map the rarer class to 1 (minority) and majority to 0
    y_raw = y_ser.to_numpy()
    vals, counts = np.unique(y_raw, return_counts=True)
    minority_val = vals[np.argmin(counts)]
    y = (y_raw == minority_val).astype(int)
    return X, y


def strat_subsample(Xp, yp, n, seed):
    rng = np.random.RandomState(seed)
    idx = []
    n_total = len(yp)
    # Guarantee at least 2 minority samples so 2-fold CV can always run
    min_pool = np.where(yp == 1)[0]
    maj_pool = np.where(yp == 0)[0]

    k_min = max(2, round(n * len(min_pool) / n_total))
    k_min = min(k_min, len(min_pool))
    k_maj = min(max(2, n - k_min), len(maj_pool))

    idx.extend(rng.choice(min_pool, k_min, replace=False))
    idx.extend(rng.choice(maj_pool, k_maj, replace=False))
    return np.array(idx)


def ece(y_true, proba, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total_ece, N = 0.0, len(y_true)
    for i in range(bins):
        mask = (proba >= edges[i]) & (proba <= edges[i + 1]) if i == 0 else (proba > edges[i]) & (proba <= edges[i + 1])
        if mask.sum() == 0:
            continue
        total_ece += (mask.sum() / N) * abs(y_true[mask].mean() - proba[mask].mean())
    return float(total_ece)


def conformal_quantile(scores, alpha):
    n_cal = len(scores)
    if n_cal == 0:
        return np.inf
    k = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal:
        return np.inf  # Finite-sample floor (n_c < ceil(1/alpha - 1)) -> conservative inclusion
    return float(np.sort(scores)[k - 1])


def make_methods():
    return {
        "LogReg": lambda: LogisticRegression(C=0.1, max_iter=2000),
        "SVM":    lambda: SVC(C=1.0, probability=True, random_state=0),
        "RF":     lambda: RandomForestClassifier(n_estimators=200, max_depth=4, random_state=0),
        "GP":     lambda: GaussianProcessClassifier(random_state=0),
        "TabPFN": lambda: TabPFNClassifier(device="cpu", n_estimators=TABPFN_ESTIMATORS, random_state=0),
    }


def evaluate_arm(make_fn, Xtr_raw, ytr, Xte_raw, yte, use_smote=False, alpha=0.10, seed=0):
    n_min = int(np.sum(ytr == 1))
    n_splits = min(MAX_CV_FOLDS, max(2, n_min))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_proba = np.zeros((len(ytr), 2))
    test_probas = []
    smote_triggered = 0

    for tr_f, cal_f in skf.split(Xtr_raw, ytr):
        # Leakage-safe preprocessing inside each inner fold
        imp = SimpleImputer(strategy="median").fit(Xtr_raw[tr_f])
        X_f = imp.transform(Xtr_raw[tr_f])
        X_cal = imp.transform(Xtr_raw[cal_f])
        X_te_f = imp.transform(Xte_raw)

        sc = StandardScaler().fit(X_f)
        X_f = sc.transform(X_f)
        X_cal = sc.transform(X_cal)
        X_te_f = sc.transform(X_te_f)
        y_f = ytr[tr_f]

        if use_smote:
            n_min_f = int(np.sum(y_f == 1))
            if n_min_f >= 2:
                k_n = min(5, n_min_f - 1)
                X_f, y_f = SMOTE(k_neighbors=k_n, random_state=seed).fit_resample(X_f, y_f)
                smote_triggered += 1

        m = make_fn().fit(X_f, y_f)
        oof_proba[cal_f] = m.predict_proba(X_cal)
        test_probas.append(m.predict_proba(X_te_f))

    test_proba = np.mean(test_probas, axis=0)
    pr_auc = float(average_precision_score(yte, test_proba[:, 1]))
    ece_val = ece(yte, test_proba[:, 1])

    # 1. Marginal Cross-Conformal
    cal_scores = 1.0 - oof_proba[np.arange(len(ytr)), ytr]
    q_marg = conformal_quantile(cal_scores, alpha)
    sets_marg = (1.0 - test_proba) <= q_marg

    # 2. Mondrian (Class-Conditional) Cross-Conformal
    sets_mond = np.zeros_like(test_proba, dtype=bool)
    q_min_mond = np.inf
    for c in (0, 1):
        c_scores = 1.0 - oof_proba[ytr == c, c]
        q_c = conformal_quantile(c_scores, alpha)
        if c == 1:
            q_min_mond = q_c
        sets_mond[:, c] = (1.0 - test_proba[:, c]) <= q_c

    min_mask = (yte == 1)
    return {
        "pr_auc": pr_auc,
        "ece": ece_val,
        "marg_cov": float(sets_marg[np.arange(len(yte)), yte].mean()),
        "marg_min_cov": float(sets_marg[min_mask, 1].mean()),
        "marg_size": float(sets_marg.sum(axis=1).mean()),
        "mond_cov": float(sets_mond[np.arange(len(yte)), yte].mean()),
        "mond_min_cov": float(sets_mond[min_mask, 1].mean()),
        "mond_size": float(sets_mond.sum(axis=1).mean()),
        "mond_nontrivial_min": float(np.isfinite(q_min_mond)),
        "smote_rate": smote_triggered / n_splits,
    }


# ============================================
# MAIN BENCHMARK LOOP (WITH CHECKPOINTING)
# ============================================
all_rows = []

for ds_name, ds_id in DATASETS:
    print(f"\n{'='*70}")
    print(f"📦 Dataset: {ds_name} (OpenML ID {ds_id})")
    X, y = load_binary_openml(ds_id)
    min_pct = 100.0 * y.mean()
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.35, stratify=y, random_state=0
    )
    print(f"   Total: {len(y)} rows × {X.shape[1]} features | Minority: {y.sum()} ({min_pct:.1f}%)")
    print(f"   Pool: {len(y_pool)} | Frozen Test: {len(y_test)} ({y_test.sum()} minority)")

    ds_results = defaultdict(list)

    for n in SAMPLE_SIZES:
        print(f"   ⏳ Running n={n} ({REPEATS} repeats)...")
        for seed in range(REPEATS):
            tr_idx = strat_subsample(X_pool, y_pool, n, seed)
            Xtr, ytr = X_pool[tr_idx], y_pool[tr_idx]

            for name, make in make_methods().items():
                for regime, use_smote in [("raw", False), ("smote", True)]:
                    try:
                        metrics = evaluate_arm(
                            make, Xtr, ytr, X_test, y_test,
                            use_smote=use_smote, alpha=ALPHA, seed=seed
                        )
                        metrics["n_min_train"] = int(np.sum(ytr == 1))
                        ds_results[(name, n, regime)].append(metrics)
                    except Exception as e:
                        print(f"      ⚠️ Skip {ds_name} | {name} | n={n} | {regime} | seed={seed}: {e}")

    # Aggregate this dataset and checkpoint immediately
    for (name, n, regime), lst in ds_results.items():
        row = {
            "dataset": ds_name,
            "openml_id": ds_id,
            "method": name,
            "n": n,
            "regime": regime,
            "runs": len(lst),
            "avg_n_min_train": round(np.mean([r["n_min_train"] for r in lst]), 1),
        }
        for k in [
            "pr_auc", "ece",
            "marg_cov", "marg_min_cov", "marg_size",
            "mond_cov", "mond_min_cov", "mond_size",
            "mond_nontrivial_min"
        ]:
            row[k] = round(float(np.mean([r[k] for r in lst])), 4)
        all_rows.append(row)

    pd.DataFrame(all_rows).to_csv("phase5_per_dataset.csv", index=False)
    print(f"   ✅ Checkpointed {ds_name} to phase5_per_dataset.csv")

# ============================================
# CROSS-DATASET AGGREGATE SUMMARY
# ============================================
df_all = pd.DataFrame(all_rows)
summary = (
    df_all.groupby(["n", "regime", "method"], as_index=False)[
        ["pr_auc", "ece", "marg_min_cov", "mond_min_cov", "marg_size", "mond_size", "mond_nontrivial_min"]
    ]
    .mean()
    .round(4)
    .sort_values(["n", "regime", "pr_auc"], ascending=[True, True, False])
)
summary.to_csv("phase5_summary.csv", index=False)

print("\n" + "=" * 95)
print("✅ PHASE 5: CROSS-DATASET SUMMARY (AVERAGED ACROSS ALL 5 OPENML DATASETS)")
print("=" * 95)
print(summary.to_string(index=False))
print("\nSaved detailed per-dataset results to: phase5_per_dataset.csv")
print("Saved cross-dataset summary to: phase5_summary.csv")