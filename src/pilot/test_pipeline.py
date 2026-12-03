import numpy as np
import openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# 1. Load Sonar (ID 40) - you verified this ID!
print("Loading Sonar dataset from OpenML...")
ds = openml.datasets.get_dataset(40)
X, y, _, _ = ds.get_data(target=ds.default_target_attribute)

# Keep only numeric columns (Sonar is all numeric)
X = X.select_dtypes(include=[np.number]).to_numpy()

# Binarize the labels (Mines vs Rocks)
classes = y.unique()
y = (y == classes[0]).astype(int).to_numpy()
print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")

# 2. FREEZE the test set (Critical Rule: never subsample the test set)
X_pool, X_test, y_pool, y_test = train_test_split(
    X, y, test_size=0.35, stratify=y, random_state=0
)
print(f"Training pool: {X_pool.shape[0]} samples | Frozen Test set: {X_test.shape[0]} samples")

# 3. Draw a TINY subsample of size 50 from the training pool
rng = np.random.RandomState(1)
idx = rng.choice(len(X_pool), 50, replace=False)
print(f"Subsampled {len(idx)} samples for training")

# 4. Scale and train ONE method (Logistic Regression)
scaler = StandardScaler().fit(X_pool[idx])
clf = LogisticRegression(C=0.1, max_iter=2000).fit(scaler.transform(X_pool[idx]), y_pool[idx])

# 5. Predict on the FROZEN test set
proba = clf.predict_proba(scaler.transform(X_test))[:, 1]
auc = roc_auc_score(y_test, proba)

print(f"\n🎉 SUCCESS! First Result for Logistic Regression on Sonar (n=50):")
print(f"AUC = {auc:.4f}")