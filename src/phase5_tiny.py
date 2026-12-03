import warnings
warnings.filterwarnings("ignore")

import numpy as np
import openml
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.metrics import average_precision_score
from imblearn.over_sampling import SMOTE
from tabpfn import TabPFNClassifier

# ============================================
# CONFIGURATION: GENUINELY TINY DATASETS (N <= 306)
# ============================================
DATASETS = [
    ("fertility",      1473),  # N=100,  p=9,  12.0% minority
    ("mc2",            1054),  # N=161,  p=39, 32.3% minority
    ("planning_relax", 1490),  # N=182,  p=12, 28.6% minority
    ("parkinsons",     1488),  # N=195,  p=22, 24.6% minority
    ("haberman",         43),  # N=306,  p=3,  26.5% minority
]

OUTER_FOLDS = 5
REPEATS = 5          # 5 repeats x 5 outer folds = 25 stratified splits per dataset
INNER_CV_FOLDS = 3   # Inner cross-conformal calibration folds
ALPHA = 0.10         # 90% target coverage
TABPFN_ESTIMATORS = 2

# ============================================
# DATA & PREPROCESSING HELPERS
# ============================================
def load_binary_openml(ds_id):
    ds = openml.datasets.get_dataset(ds_id)
    X_df, y_ser, _, _ = ds.get_data(target=ds.default_target_attribute)

    # Always map the rarer class to 1 (minority) and majority to 0
    y_raw = y_ser.to_numpy()
    vals, counts = np.unique(y_raw, return_counts=True)
    minority_val = vals[np.argmin(counts)]
    y = (y_raw == minority_val).astype(int)
    return X_df.reset_index(drop=True), y


def build_preprocessor(X_df):
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("sc", StandardScaler()),
        ]), cat_cols))
    return ColumnTransformer(transformers)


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
        return np.inf  # Finite-sample impossibility floor -> conservative inclusion
    return float(np.sort(scores)[k - 1])


def make_methods():
    return {
        "LogReg": lambda: LogisticRegression(C=0.1, max_iter=2000),
        "SVM":    lambda: SVC(C=1.0, probability=True, random_state=0),
        "RF":     lambda: RandomForestClassifier(n_estimators=200, max_depth=4, random_state=0),
        "GP":     lambda: GaussianProcessClassifier(random_state=0),
        "TabPFN": lambda: TabPFNClassifier(device="cpu", n_estimators=TABPFN_ESTIMATORS, random_state=0),
    }


# ============================================
# NESTED OUTER-CV + INNER CROSS-CONFORMAL LOOP
# ============================================
def evaluate_dataset_repeat(X_df, y, make_fn, use_smote, repeat_seed):
    N = len(y)
    outer_skf = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=repeat_seed)

    oof_proba = np.zeros((N, 2))
    oof_sets_marg = np.zeros((N, 2), dtype=bool)
    oof_sets_mond = np.zeros((N, 2), dtype=bool)
    nontrivial_min_flags = []

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_skf.split(X_df, y)):
        Xtr_df, ytr = X_df.iloc[tr_idx], y[tr_idx]
        Xte_df = X_df.iloc[te_idx]

        n_min_tr = int(np.sum(ytr == 1))
        n_inner = min(INNER_CV_FOLDS, max(2, n_min_tr))
        inner_skf = StratifiedKFold(
            n_splits=n_inner, shuffle=True, random_state=repeat_seed * 100 + fold_idx
        )

        inner_oof = np.zeros((len(ytr), 2))
        te_probas = []

        for itr, ical in inner_skf.split(Xtr_df, ytr):
            pre = build_preprocessor(Xtr_df)
            X_f = pre.fit_transform(Xtr_df.iloc[itr])
            X_cal = pre.transform(Xtr_df.iloc[ical])
            X_te_f = pre.transform(Xte_df)
            y_f = ytr[itr]

            if use_smote:
                n_min_f = int(np.sum(y_f == 1))
                if n_min_f >= 2:
                    k_n = min(5, n_min_f - 1)
                    X_f, y_f = SMOTE(
                        k_neighbors=k_n, random_state=repeat_seed * 100 + fold_idx
                    ).fit_resample(X_f, y_f)

            m = make_fn().fit(X_f, y_f)
            inner_oof[ical] = m.predict_proba(X_cal)
            te_probas.append(m.predict_proba(X_te_f))

        fold_te_proba = np.mean(te_probas, axis=0)
        oof_proba[te_idx] = fold_te_proba

        # 1. Marginal Conformal Quantile (from outer-train inner OOF scores)
        q_marg = conformal_quantile(1.0 - inner_oof[np.arange(len(ytr)), ytr], ALPHA)
        oof_sets_marg[te_idx] = (1.0 - fold_te_proba) <= q_marg

        # 2. Mondrian (Class-Conditional) Conformal Quantiles
        for c in (0, 1):
            q_c = conformal_quantile(1.0 - inner_oof[ytr == c, c], ALPHA)
            if c == 1:
                nontrivial_min_flags.append(float(np.isfinite(q_c)))
            oof_sets_mond[te_idx, c] = (1.0 - fold_te_proba[:, c]) <= q_c

    min_mask = (y == 1)
    return {
        "pr_auc": float(average_precision_score(y, oof_proba[:, 1])),
        "ece": ece(y, oof_proba[:, 1]),
        "marg_cov": float(oof_sets_marg[np.arange(N), y].mean()),
        "marg_min_cov": float(oof_sets_marg[min_mask, 1].mean()),
        "marg_size": float(oof_sets_marg.sum(axis=1).mean()),
        "mond_cov": float(oof_sets_mond[np.arange(N), y].mean()),
        "mond_min_cov": float(oof_sets_mond[min_mask, 1].mean()),
        "mond_size": float(oof_sets_mond.sum(axis=1).mean()),
        "mond_nontrivial_min": float(np.mean(nontrivial_min_flags)),
    }


# ============================================
# MAIN RUNNER (WITH CHECKPOINTING)
# ============================================
all_rows = []

for ds_name, ds_id in DATASETS:
    print(f"\n{'='*72}")
    print(f"📦 Dataset: {ds_name} (OpenML ID {ds_id})")
    X_df, y = load_binary_openml(ds_id)
    print(f"   N={len(y)} rows × p={X_df.shape[1]} features | Minority: {y.sum()} ({100*y.mean():.1f}%)")

    ds_results = defaultdict(list)

    for name, make in make_methods().items():
        print(f"   ⏳ Evaluating {name} (Raw vs. SMOTE across {REPEATS}×{OUTER_FOLDS}-fold CV)...")
        for regime, use_smote in [("raw", False), ("smote", True)]:
            for rep in range(REPEATS):
                try:
                    metrics = evaluate_dataset_repeat(X_df, y, make, use_smote, rep)
                    ds_results[(name, regime)].append(metrics)
                except Exception as e:
                    print(f"      ⚠️ Skip {ds_name} | {name} | {regime} | rep={rep}: {e}")

    for (name, regime), lst in ds_results.items():
        row = {
            "dataset": ds_name,
            "openml_id": ds_id,
            "N": len(y),
            "p": X_df.shape[1],
            "min_pct": round(100.0 * y.mean(), 1),
            "method": name,
            "regime": regime,
            "repeats": len(lst),
        }
        for k in [
            "pr_auc", "ece",
            "marg_cov", "marg_min_cov", "marg_size",
            "mond_cov", "mond_min_cov", "mond_size",
            "mond_nontrivial_min"
        ]:
            row[k] = round(float(np.mean([r[k] for r in lst])), 4)
        row["pr_auc_std"] = round(float(np.std([r["pr_auc"] for r in lst])), 4)
        all_rows.append(row)

    pd.DataFrame(all_rows).to_csv("phase5_tiny_per_dataset.csv", index=False)
    print(f"   ✅ Checkpointed {ds_name} to phase5_tiny_per_dataset.csv")

# ============================================
# CROSS-DATASET AGGREGATE SUMMARY
# ============================================
df_all = pd.DataFrame(all_rows)
summary = (
    df_all.groupby(["regime", "method"], as_index=False)[
        ["pr_auc", "ece", "marg_cov", "marg_min_cov", "mond_cov", "mond_min_cov", "marg_size", "mond_size"]
    ]
    .mean()
    .round(4)
    .sort_values(["regime", "pr_auc"], ascending=[True, False])
)
summary.to_csv("phase5_tiny_summary.csv", index=False)

print("\n" + "=" * 98)
print("✅ PHASE 5 (GENUINELY TINY DATASETS, N = 100–306): CROSS-DATASET SUMMARY")
print("=" * 98)
print(summary.to_string(index=False))
print("\nSaved per-dataset results to: phase5_tiny_per_dataset.csv")
print("Saved cross-dataset summary to: phase5_tiny_summary.csv")