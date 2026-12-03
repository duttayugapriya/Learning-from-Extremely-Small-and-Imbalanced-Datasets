"""Frozen experimental protocol. Edit here, nowhere else."""

# --- reproducibility -------------------------------------------------
GLOBAL_SEED = 42
N_REPEATS = 20                      # subsample repeats per (method, n) cell

# --- sample-size sweep ----------------------------------------------
TRAIN_SIZES = [20, 50, 100]         # the extremely-small regime

# --- frozen held-out test set ---------------------------------------
TEST_FRACTION = 0.30                # frozen once, per dataset, before any subsampling

# --- methods to run --------------------------------------------------
METHODS = ["logreg", "svm", "rf", "gp", "tabpfn"]

# --- conformal prediction -------------------------------------------
CONFIDENCE_LEVEL = 0.90             # nominal target coverage
# jackknife+ (LeaveOneOut) at very small n, CV+ (KFold) above it
LOO_THRESHOLD = 30                  # n <= this -> LOO; else 5-fold
KFOLD_SPLITS = 5
CLASSIF_CONFORMITY = "aps"          # adaptive; better-calibrated set sizes than "lac"
REGR_METHOD = "plus"               # "plus" == CV+/jackknife+ style

# --- TabPFN ----------------------------------------------------------
TABPFN_DEVICE = "cuda"              # "cpu" if no GPU; fine at n<=100
USE_TABPFN_CLIENT = False           # True -> hosted API (tabpfn-client)

# --- ECE -------------------------------------------------------------
ECE_N_BINS = 10                     # NOTE: coarse at small test sets; see caveat in report
