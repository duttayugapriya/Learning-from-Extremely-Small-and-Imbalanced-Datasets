import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.datasets import fetch_openml  # <-- REPLACEMENT for openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.metrics import roc_auc_score

# Try to import TabPFN (if installed)
try:
    from tabpfn import TabPFNClassifier
    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False
    print("⚠️ TabPFN not installed. Skipping TabPFN method.")

# ============================================
# 1. LOAD SONAR SAFELY (NO BROWSER!)
# ============================================
print("Loading Sonar dataset safely via fetch_openml...")
X, y = fetch_openml(data_id=40, return_X_y=True, as_frame=False)

# Convert to numpy and binarize (Sonar has labels like 'M' and 'R')
X = np.array(X)
classes = np.unique(y)
y = (y == classes[0]).astype(int)

print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")

# ============================================
# 2. FREEZE TEST SET
# ============================================
X_pool, X_test, y_pool, y_test = train_test_split(
    X, y, test_size=0.35, stratify=y, random_state=0
)
print(f"Pool: {X_pool.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ============================================
# 3. ECE FUNCTION
# ============================================
def ece(y_true, proba, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total_ece, N = 0.0, len(y_true)
    for i in range(bins):
        mask = (proba > edges[i]) & (proba <= edges[i + 1])
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = proba[mask].mean()
        total_ece += (mask.sum() / N) * abs(acc - conf)
    return total_ece

# ============================================
# 4. STRATIFIED SUBSAMPLE
# ============================================
def strat_subsample(Xp, yp, n, seed):
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(yp):
        pool = np.where(yp == c)[0]
        k = max(1, round(n * len(pool) / len(yp)))
        idx += list(rng.choice(pool, min(k, len(pool)), replace=False))
    return np.array(idx)

# ============================================
# 5. METHOD FACTORY (TabPFN only if available)
# ============================================
def make_methods():
    methods = {
        "LogReg": lambda: LogisticRegression(C=0.1, max_iter=2000),
        "SVM":    lambda: SVC(C=1.0, probability=True),
        "RF":     lambda: RandomForestClassifier(n_estimators=200, max_depth=4, random_state=0),
        "GP":     lambda: GaussianProcessClassifier(random_state=0),
    }
    if TABPFN_AVAILABLE:
        methods["TabPFN"] = lambda: TabPFNClassifier()
    return methods

# ============================================
# 6. RUN EXPERIMENT
# ============================================
results = defaultdict(list)
ns = [20, 50, 100]
repeats = 20

print(f"\nRunning {len(make_methods())} methods × {len(ns)} sample sizes × {repeats} repeats...")
print("This takes ~3-4 minutes. Please wait.\n")

for n in ns:
    for seed in range(repeats):
        tr_idx = strat_subsample(X_pool, y_pool, n, seed)
        
        if len(np.unique(y_pool[tr_idx])) < 2:
            continue
            
        # Scale for classical methods
        scaler = StandardScaler().fit(X_pool[tr_idx])
        Xtr_scaled = scaler.transform(X_pool[tr_idx])
        Xte_scaled = scaler.transform(X_test)
        
        # Raw (unscaled) data for TabPFN
        Xtr_raw = X_pool[tr_idx]
        Xte_raw = X_test
        
        for name, make in make_methods().items():
            try:
                if name == "TabPFN":
                    # TabPFN takes raw data (no scaling)
                    m = make().fit(Xtr_raw, y_pool[tr_idx])
                    proba = m.predict_proba(Xte_raw)[:, 1]
                else:
                    # Classical methods take scaled data
                    m = make().fit(Xtr_scaled, y_pool[tr_idx])
                    proba = m.predict_proba(Xte_scaled)[:, 1]
                
                auc = roc_auc_score(y_test, proba)
                ece_val = ece(y_test, proba)
                results[(name, n)].append({"auc": auc, "ece": ece_val})
            except Exception as e:
                print(f"⚠️ Skip {name} n={n} seed={seed}: {e}")

# ============================================
# 7. SAVE RESULTS
# ============================================
rows = []
for (name, n), lst in results.items():
    aucs = [r["auc"] for r in lst]
    eces = [r["ece"] for r in lst]
    rows.append({
        "method": name,
        "n": n,
        "runs": len(lst),
        "auc_mean": np.mean(aucs),
        "auc_std": np.std(aucs),
        "ece_mean": np.mean(eces)
    })

df = pd.DataFrame(rows).sort_values(["n", "auc_mean"], ascending=[True, False])
df.to_csv("week1_results_safe.csv", index=False)

# ============================================
# 8. PRINT TABLE
# ============================================
print("\n" + "="*60)
print("✅ WEEK 1 RESULTS (SAFE VERSION - NO BROWSER TABS!)")
print("="*60)
print(df.to_string(index=False))
print("\n✅ Results saved to: week1_results_safe.csv")