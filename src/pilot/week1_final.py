# ============================================
# IMPORTS (Added by me)
# ============================================
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.metrics import roc_auc_score
from sklearn.datasets import fetch_openml   # SAFE: no browser tabs

# ============================================
# DATA LOADING (Added by me – SAFE version)
# ============================================
print("Loading Sonar dataset safely via fetch_openml...")
X, y = fetch_openml(data_id=40, return_X_y=True, as_frame=False)
X = np.array(X)
classes = np.unique(y)
y = (y == classes[0]).astype(int)
print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")

# --- OPTIONAL: If fetch_openml still opens tabs (it shouldn't), 
#     download sonar.csv manually and uncomment these lines:
# df = pd.read_csv("sonar.csv")
# X = df.iloc[:, :-1].values
# y = df.iloc[:, -1].values
# from sklearn.preprocessing import LabelEncoder
# y = LabelEncoder().fit_transform(y)

# ============================================
# FREEZE TEST SET (Added by me)
# ============================================
X_pool, X_test, y_pool, y_test = train_test_split(
    X, y, test_size=0.35, stratify=y, random_state=0
)
print(f"Pool: {X_pool.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ============================================
# STEP 2 — Uniform method interface (classical + Bayesian)
# (Copied EXACTLY from your file)
# ============================================
def make_methods():
    return {
        "logreg_l2": lambda: LogisticRegression(C=0.1, max_iter=2000),
        "svm_rbf":   lambda: SVC(C=1.0, probability=True),
        "rf":        lambda: RandomForestClassifier(n_estimators=200, max_depth=4, random_state=0),
        "gp":        lambda: GaussianProcessClassifier(random_state=0),  # Bayesian arm
    }

# ============================================
# STEP 3 — The full loop with stratified subsampling + variance
# (Copied EXACTLY from your file)
# ============================================
def strat_subsample(Xp, yp, n, seed):
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(yp):
        pool = np.where(yp == c)[0]
        k = max(1, round(n * len(pool) / len(yp)))
        idx += list(rng.choice(pool, min(k, len(pool)), replace=False))
    return np.array(idx)

def run_dataset(X_pool, y_pool, X_test, y_test, ns=(20,50,100), repeats=20):
    res = defaultdict(list)
    for n in ns:
        for seed in range(repeats):
            tr = strat_subsample(X_pool, y_pool, n, seed)
            if len(np.unique(y_pool[tr])) < 2:      # guard degenerate draw
                continue
            sc = StandardScaler().fit(X_pool[tr])
            Xtr, Xte = sc.transform(X_pool[tr]), sc.transform(X_test)
            for name, make in make_methods().items():
                try:
                    m = make().fit(Xtr, y_pool[tr])
                    p = m.predict_proba(Xte)[:,1]
                    res[(name,n)].append({
                        "auc": roc_auc_score(y_test, p),
                        "ece": ece(y_test, p),    # Step 4 function is defined below
                    })
                except Exception as e:
                    print("skip", name, n, seed, e)
    return res

# ============================================
# STEP 4 — ECE (your reliability metric)
# (Copied EXACTLY from your file)
# ============================================
def ece(y_true, proba, bins=10):
    edges = np.linspace(0,1,bins+1)
    e, N = 0.0, len(y_true)
    for i in range(bins):
        m = (proba > edges[i]) & (proba <= edges[i+1])
        if m.sum()==0: continue
        acc  = y_true[m].mean()
        conf = proba[m].mean()
        e += (m.sum()/N)*abs(acc-conf)
    return e

# ============================================
# STEP 5 — Summarize into your first results table
# (Copied EXACTLY from your file, with one minor addition: 
#  I added `import pandas as pd` at the top, so this runs fine.)
# ============================================
print("\nRunning experiment... (this takes ~2-3 minutes)")
res = run_dataset(X_pool, y_pool, X_test, y_test)

rows=[]
for (name,n),lst in res.items():
    a=[r["auc"] for r in lst]; c=[r["ece"] for r in lst]
    rows.append({"method":name,"n":n,"n_runs":len(lst),
                 "auc_mean":np.mean(a),"auc_std":np.std(a),
                 "ece_mean":np.mean(c)})
df=pd.DataFrame(rows).sort_values(["n","auc_mean"],ascending=[True,False])
df.to_csv("week1_results.csv",index=False)   # save every run
print("\n" + "="*60)
print("✅ WEEK 1 RESULTS TABLE")
print("="*60)
print(df.to_string(index=False))
print("\n✅ Results saved to: week1_results.csv")