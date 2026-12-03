# Experiment 03: Multi-Dataset Mondrian Conformal Calibration & Non-Parametric Statistical Analysis

- **Phase:** Phase 3 (Multi-Dataset Scaling, Class-Conditional Conformal Phase Transition, & Statistical Testing)
- **Date:** 19 November 2026
- **Status:** Completed (Reported in *Applied Intelligence* manuscript `APIN-D-26-18754`)

## Objective
To test whether the findings from the Imbalanced Sonar pilot ([Experiment 01](./exp01_raw_vs_smote_sonar.md) and [Experiment 02](./exp02_cross_conformal_sonar.md)) generalize across diverse naturally imbalanced tabular domains, and to evaluate **Mondrian (class-conditional) cross-conformal prediction** against marginal cross-conformal prediction alongside paired Wilcoxon signed-rank and Friedman–Nemenyi statistical tests.

## Benchmark Suites (10 Additional OpenML Datasets; 11 Total Including Sonar)

### Suite A: Severe-Skew Learning-Curve Suite (5 OpenML Benchmarks)
Subsampled with stratified draws at $n \in \{20, 50, 100, 200\}$ across 5 repeats against a 35% stratified frozen test set (`random_state=0`), guaranteeing at least 2 minority training samples so inner cross-validation can execute:

| Dataset | OpenML ID | $\bar{n}_1$ at $n=20$ | $\bar{n}_1$ at $n=50$ | $\bar{n}_1$ at $n=100$ | $\bar{n}_1$ at $n=200$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blood_transfusion` | `1464` | 5.0 | 12.0 | 24.0 | 48.0 |
| `kc1` | `1067` | 3.0 | 8.0 | 15.0 | 31.0 |
| `climate_crashes` | `40994` | 2.0 | 4.0 | 9.0 | 17.0 |
| `pc1` | `1068` | 2.0 | 3.0 | 7.0 | 14.0 |
| `ozone_8hr` | `1487` | 2.0 | 3.0 | 6.0 | 13.0 |

### Suite B: Natively Tiny Validation Suite (5 OpenML Benchmarks, $N = 100$–$306$)
Evaluated without artificial subsampling via nested $5$-fold outer CV $\times$ $5$ repeats ($25$ stratified splits per dataset) with $3$-fold inner cross-conformal calibration:

| Dataset | OpenML ID | $N$ | Features ($p$) | Minority % |
| :--- | :---: | :---: | :---: | :---: |
| `fertility` | `1473` | 100 | 9 | 12.0% |
| `mc2` | `1054` | 161 | 39 | 32.3% |
| `planning_relax` | `1490` | 182 | 12 | 28.6% |
| `parkinsons` | `1488` | 195 | 22 | 24.6% |
| `haberman` | `43` | 306 | 3 | 26.5% |

## Experimental Setup
- **Models Evaluated (5 families):** L2 Logistic Regression (`C=0.1`, `max_iter=2000`), RBF-SVM (`C=1.0`, `probability=True`), Random Forest (`n_estimators=200`, `max_depth=4`), Gaussian Process Classifier, and TabPFN (`device="cpu"`, `n_estimators=2`).
- **Leakage-Safe Preprocessing:** Median imputation + `StandardScaler` (plus `OrdinalEncoder` for categorical columns in Suite B) and optional `SMOTE` (`k_neighbors = min(5, n_min_fold - 1)`) fit strictly inside each inner training fold.
- **Conformal Regimes ($\alpha = 0.10$, target coverage $1 - \alpha = 0.90$):**
  - **Marginal Cross-Conformal:** Single pooled finite-sample quantile $\hat{q}_{\text{marg}}$.
  - **Mondrian (Class-Conditional) Cross-Conformal:** Separate class-wise quantiles $\hat{q}_0, \hat{q}_1$; when class minority count $n_1 < \lceil 1/\alpha - 1 \rceil = 9$, the finite-sample quantile evaluates to $+\infty$ (conservative inclusion).

---

## Results

### 1. Suite A: Aggregate Learning-Curve Summary (5 Severe-Skew Datasets)

| $n$ | Regime | $\bar{n}_1$ | PR-AUC | ECE | Marg. Cov. | Marg. Min. Cov. | Marg. Size | Mond. Cov. | Mond. Min. Cov. | Mond. Size | Nontrivial Min. Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 20 | Raw | 2.8 | 0.2484 | 0.1209 | 0.9401 | 0.4937 | 1.3569 | 0.9723 | 1.0000 | 1.9587 | 0.0 |
| 20 | SMOTE | 2.8 | 0.2547 | 0.1468 | 0.9438 | 0.5474 | 1.3798 | 0.9722 | 1.0000 | 1.9597 | 0.0 |
| 50 | Raw | 6.0 | 0.3169 | 0.0932 | 0.9202 | 0.2781 | 1.1590 | 0.9489 | 0.9894 | 1.9002 | 0.2 |
| 50 | SMOTE | 6.0 | 0.3218 | 0.1467 | 0.9274 | 0.4867 | 1.2762 | 0.9430 | 0.9880 | 1.8904 | 0.2 |
| 100 | Raw | 12.2 | 0.3558 | 0.0866 | 0.9077 | 0.2350 | 1.0996 | 0.9331 | 0.9647 | 1.7629 | 0.6 |
| 100 | SMOTE | 12.2 | 0.3582 | 0.1524 | 0.9136 | 0.5252 | 1.2596 | 0.9236 | 0.9765 | 1.7587 | 0.6 |
| 200 | Raw | 24.6 | 0.4257 | 0.0781 | 0.9100 | 0.2430 | 1.0892 | 0.9276 | 0.9571 | 1.6653 | 1.0 |
| 200 | SMOTE | 24.6 | 0.4068 | 0.1666 | 0.9189 | 0.6301 | 1.2820 | 0.9201 | 0.9568 | 1.6503 | 1.0 |

At $n = 200$ (all 5 datasets nontrivial, `mond_nontrivial_min = 1.0`):
- **Raw `TabPFN`** achieves the highest mean PR-AUC (`0.4900 ± 0.212`) and lowest ECE (`0.0354 ± 0.014`), followed closely by **Raw `LogReg`** (`0.4824 ± 0.203` PR-AUC, `0.0378 ± 0.023` ECE).
- **Raw `LogReg`** leads PR-AUC at $n = 20$ (`0.3175`), $n = 50$ (`0.3843`), and $n = 100$ (`0.4261`).

### 2. Suite B: Natively Tiny Validation Summary (5 Datasets, $N = 100$–$306$)

| Regime | Method | PR-AUC | ECE | Marg. Cov. | Marg. Min. Cov. | Mond. Cov. | Mond. Min. Cov. | Marg. Size | Mond. Size |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw | GP | 0.4808 | 0.2313 | 0.9148 | 0.6685 | 0.9229 | 0.9199 | 1.3848 | 1.6506 |
| Raw | TabPFN | 0.4736 | 0.0393 | 0.9130 | 0.6400 | 0.9378 | 0.9573 | 1.3717 | 1.6747 |
| Raw | RF | 0.4682 | 0.0732 | 0.9142 | 0.6295 | 0.9367 | 0.9544 | 1.4076 | 1.6787 |
| Raw | SVM | 0.4426 | 0.0464 | 0.9125 | 0.6108 | 0.9328 | 0.9753 | 1.3954 | 1.7518 |
| Raw | LogReg | 0.4424 | 0.0672 | 0.9123 | 0.6190 | 0.9317 | 0.9430 | 1.4247 | 1.6989 |
| **Raw Mean** | **All 5** | **0.4615** | **0.0915** | **0.9134** | **0.6336** | **0.9324** | **0.9500** | **1.3968** | **1.6909** |
| SMOTE | TabPFN | 0.5068 | 0.0948 | 0.9374 | 0.7537 | 0.9427 | 0.9664 | 1.4648 | 1.6709 |
| SMOTE | RF | 0.5022 | 0.1261 | 0.9233 | 0.7615 | 0.9348 | 0.9426 | 1.4831 | 1.6817 |
| SMOTE | GP | 0.4839 | 0.2559 | 0.9160 | 0.8783 | 0.9204 | 0.9268 | 1.5402 | 1.6208 |
| SMOTE | SVM | 0.4738 | 0.1295 | 0.9322 | 0.7819 | 0.9339 | 0.9530 | 1.5103 | 1.6936 |
| SMOTE | LogReg | 0.4456 | 0.1960 | 0.9289 | 0.8734 | 0.9368 | 0.9461 | 1.6329 | 1.7144 |
| **SMOTE Mean** | **All 5** | **0.4825** | **0.1605** | **0.9276** | **0.8097** | **0.9337** | **0.9470** | **1.5263** | **1.6763** |

---

## Statistical Findings (Wilcoxon Signed-Rank & Friedman–Nemenyi)

1. **Mondrian vs. Marginal Minority Coverage (Wilcoxon Signed-Rank):**
   - **Suite A (All 100 pairs, Raw):** Mondrian improves minority coverage from `0.3125` to `0.9778` ($\Delta = +0.6653$, 100/100 wins, $p = 3.75 \times 10^{-18}$, $r = 1.000$). At $n = 200$ (25 pairs), minority coverage rises from `0.2430` to `0.9571` ($\Delta = +0.7140$, 25/25 wins, $p = 1.23 \times 10^{-5}$, $r = 1.000$).
   - **Suite B (25 pairs, Raw):** Mondrian improves minority coverage from `0.6336` to `0.9500` ($\Delta = +0.3164$, 25/25 wins, $p = 1.23 \times 10^{-5}$, $r = 1.000$).
2. **SMOTE Calibration Penalty & Ranking Effects (Wilcoxon Signed-Rank):**
   - **ECE degradation is universal:** Across Suite A pooled ($100$ pairs), SMOTE worsens ECE from `0.0947` to `0.1531` ($\Delta = +0.0584$, 77 wins / 6 losses / 17 ties, $p = 9.52 \times 10^{-15}$, $r = 0.979$). In Suite B ($25$ pairs), ECE rises from `0.0915` to `0.1605` ($\Delta = +0.0690$, $p = 1.01 \times 10^{-5}$, $r = 0.902$).
   - **No aggregate PR-AUC gain:** Across Suite A pooled, SMOTE vs. Raw PR-AUC is `0.3354` vs. `0.3367` ($p = 0.1107$, non-significant); across Suite B, `0.4825` vs. `0.4615` ($p = 0.1266$, non-significant). Within Suite A, SMOTE significantly *reduces* PR-AUC for `LogReg` ($p = 0.0093$, $r = -0.699$) and `TabPFN` ($p = 0.0021$, $r = -0.804$).
3. **Friedman–Nemenyi Model Rankings ($\alpha = 0.05$):**
   - **Combined 25 blocks ($\text{CD}_{0.05} = 1.2199$):**
     - Raw PR-AUC ($\chi^2 = 33.568$, $p = 9.14 \times 10^{-7}$): `LogReg` (`1.92`), `TabPFN` (`2.32`), `RF` (`2.92`), `GP` (`3.80`), `SVM` (`4.04`).
     - Raw ECE ($\chi^2 = 51.4549$, $p = 1.79 \times 10^{-10}$): `TabPFN` (`2.26`), `SVM` (`2.36`), `LogReg` (`2.42`), `RF` (`3.00`), `GP` (`4.96`).
   - **Suite A 20 blocks ($\text{CD}_{0.05} = 1.3639$):**
     - Raw PR-AUC ($\chi^2 = 44.72$, $p = 4.55 \times 10^{-9}$): `LogReg` (`1.55`), `TabPFN` (`2.15`), `RF` (`2.95`), `SVM` (`4.15`), `GP` (`4.20`).
     - Raw ECE ($\chi^2 = 43.1378$, $p = 9.69 \times 10^{-9}$): `LogReg` (`2.175`), `SVM` (`2.35`), `TabPFN` (`2.475`), `RF` (`3.00`), `GP` (`5.00`).

---

## Publication Figures (`figures/`)
- **Figure 1:** [`fig1_scaling_prauc_ece.png`](../figures/fig1_scaling_prauc_ece.png) / [PDF](../figures/fig1_scaling_prauc_ece.pdf) — PR-AUC and ECE scaling curves across $n \in \{20, 50, 100, 200\}$ (Raw vs. SMOTE).
- **Figure 2:** [`fig2_conformal_transition.png`](../figures/fig2_conformal_transition.png) / [PDF](../figures/fig2_conformal_transition.pdf) — Marginal coverage illusion and Mondrian finite-sample phase transition across $n_1 \ge 9$.
- **Figure 3:** [`fig3_skew_boundary_smote.png`](../figures/fig3_skew_boundary_smote.png) / [PDF](../figures/fig3_skew_boundary_smote.pdf) — Suite A vs. Suite B $\Delta\text{PR-AUC}$ and universal $\Delta\text{ECE}$ calibration penalty.
- **Figure 4:** [`fig4_nemenyi_cd_ranks.png`](../figures/fig4_nemenyi_cd_ranks.png) / [PDF](../figures/fig4_nemenyi_cd_ranks.pdf) — Friedman–Nemenyi average ranks and critical differences for Raw PR-AUC and Raw ECE.

---

## Artifacts & Reproducibility
- **Suite A Runner (5 Severe-Skew Benchmarks):** [`src/phase5_benchmark.py`](../src/phase5_benchmark.py)
- **Suite B Runner (5 Natively Tiny Benchmarks):** [`src/phase5_tiny.py`](../src/phase5_tiny.py)
- **Statistical Tests & Plot Generator:** [`src/phase5_stats_and_plots.py`](../src/phase5_stats_and_plots.py)
- **Suite A Results:** [`results/phase3/phase5_per_dataset.csv`](../results/phase3/phase5_per_dataset.csv), [`results/phase3/phase5_summary.csv`](../results/phase3/phase5_summary.csv)
- **Suite B Results:** [`results/phase3/phase5_tiny_per_dataset.csv`](../results/phase3/phase5_tiny_per_dataset.csv), [`results/phase3/phase5_tiny_summary.csv`](../results/phase3/phase5_tiny_summary.csv)
- **Statistical Outputs & LaTeX Table:** [`stats/phase5_wilcoxon_tests.csv`](../stats/phase5_wilcoxon_tests.csv), [`stats/phase5_friedman_nemenyi.csv`](../stats/phase5_friedman_nemenyi.csv), [`stats/phase5_severe_dispersion.csv`](../stats/phase5_severe_dispersion.csv), [`stats/table_n200_springer.tex`](../stats/table_n200_springer.tex)

---

*Back to [Repository Root](../README.md)*
