"""Estimator factory. All estimators expose the sklearn interface
(fit / predict / predict_proba) so the harness is uniform."""

import warnings
from config import TABPFN_DEVICE, USE_TABPFN_CLIENT


def make_estimator(name, seed):
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000, random_state=seed)

    if name == "svm":
        from sklearn.svm import SVC
        # probability=True is required for predict_proba (AUC / ECE)
        return SVC(probability=True, random_state=seed)

    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=seed)

    if name == "gp":
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        return GaussianProcessClassifier(kernel=kernel, random_state=seed)

    if name == "tabpfn":
        return _make_tabpfn(seed)

    raise ValueError(f"Unknown method: {name}")


def _make_tabpfn(seed):
    """Single forward pass; no per-dataset training/tuning."""
    if USE_TABPFN_CLIENT:
        # Hosted API fallback (no GPU needed). Same class name.
        from tabpfn_client import TabPFNClassifier
        return TabPFNClassifier()
    from tabpfn import TabPFNClassifier
    try:
        return TabPFNClassifier(device=TABPFN_DEVICE, random_state=seed)
    except TypeError:
        # Older/newer TabPFN signatures may not accept random_state
        warnings.warn("TabPFN did not accept random_state; falling back.")
        return TabPFNClassifier(device=TABPFN_DEVICE)


def make_regressor(name, seed):
    """Regression twin for the RMSE branch (used by conformal regression)."""
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(random_state=seed)
    if name == "svr":
        from sklearn.svm import SVR
        return SVR()
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=seed)
    if name == "gp":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        return GaussianProcessRegressor(kernel=kernel, random_state=seed,
                                        normalize_y=True)
    if name == "tabpfn":
        if USE_TABPFN_CLIENT:
            from tabpfn_client import TabPFNRegressor
            return TabPFNRegressor()
        from tabpfn import TabPFNRegressor
        try:
            return TabPFNRegressor(device=TABPFN_DEVICE, random_state=seed)
        except TypeError:
            return TabPFNRegressor(device=TABPFN_DEVICE)
    raise ValueError(f"Unknown regressor: {name}")
