import numpy as np
import openml
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.metrics import roc_auc_score

# ============================================
# 1. LOAD DATA (Sonar, ID 40)
# ============================================
print("Loading Sonar dataset...")
ds = openml.datasets.get_dataset(40)
X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
X = X.select_dtypes(include=[np.number]).to_numpy()
classes = y.unique()
y = (y == classes[0]).astype(int).to_numpy()

# ============================================
# 2. FREEZE TEST SET (NEVER touch this during subsampling)
# ============================================
X_pool, X_test, y_pool, y_test = train_test_split(
    X, y, test_size=0.35, stratify=y, random_state=0
)
print(f"Pool: {X_pool.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ============================================
# 3. ECE FUNCTION (Calibration / Reliability)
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
# 4. STRATIFIED SUBSAMPLE (keeps class ratios even at n=20)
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
# 5. METHOD FACTORY (4 methods: Classical + Bayesian)
# ============================================
def make_methods():
    return {
        "LogReg": lambda: LogisticRegression(C=0.1, max_iter=2000),
        "SVM":    lambda: SVC(C=1.0, probability=True),
        "RF":     lambda: RandomForestClassifier(n_estimators=200, max_depth=4, random_state=0),
        "GP":     lambda: GaussianProcessClassifier(random_state=0),
    }

# ============================================
# 6. RUN THE EXPERIMENT
# ============================================
results = defaultdict(list)
ns = [20, 50, 100]
repeats = 20

print(f"\nRunning {len(make_methods())} methods × {len(ns)} sample sizes × {repeats} repeats...")
print("This takes ~2-3 minutes. Please wait.\n")

for n in ns:
    for seed in range(repeats):
        tr_idx = strat_subsample(X_pool, y_pool, n, seed)
        
        # Guard against degenerate draw (e.g., all one class)
        if len(np.unique(y_pool[tr_idx])) < 2:
            continue
            
        # Scale the tiny subsample
        scaler = StandardScaler().fit(X_pool[tr_idx])
        Xtr = scaler.transform(X_pool[tr_idx])
        Xte = scaler.transform(X_test)
        
        for name, make in make_methods().items():
            try:
                m = make().fit(Xtr, y_pool[tr_idx])
                proba = m.predict_proba(Xte)[:, 1]
                auc = roc_auc_score(y_test, proba)
                ece_val = ece(y_test, proba)
                results[(name, n)].append({"auc": auc, "ece": ece_val})
            except Exception as e:
                print(f"⚠️ Skip {name} n={n} seed={seed}: {e}")

# ============================================
# 7. SAVE RESULTS TO CSV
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
df.to_csv("week1_results_sonar.csv", index=False)

# ============================================
# 8. PRINT YOUR RESULTS TABLE
# ============================================
print("\n" + "="*60)
print("✅ WEEK 1 RESULTS TABLE (Ugly but Honest)")
print("="*60)
print(df.to_string(index=False))
print("\n✅ Results saved to: week1_results_sonar.csv")