# Extremely Small Imbalanced Learning

> A reproducible research repository accompanying the *Applied Intelligence* manuscript **`APIN-D-26-18754`**, investigating supervised learning, synthetic oversampling, calibration reliability, and distribution-free conformal prediction for **extremely small and class-imbalanced tabular datasets** across **11 OpenML benchmarks**.

---

## 📌 Research Focus

This project investigates the intersection of two compounding challenges in real-world tabular machine learning:

1. **Extreme data scarcity** — training sets in the range of *n* ≈ 20–200 samples (and natively tiny benchmarks with *N* = 100–306)
2. **Class imbalance** — skewed label distributions that further reduce the effective sample size for minority classes ($n_1$)

The central research question is:

> *How much trustworthy prior information — regularised, Bayesian, or amortised via pretraining — and what class-conditional uncertainty calibration guarantees are required to achieve reliable minority-class discrimination, calibration, and finite-sample coverage in the extremely-small-imbalanced-data regime?*

---

## 🗂️ Repository Structure

```
extremely-small-imbalanced-learning/
│
├── literature-review/                          # Annotated reading log & synthesis
│   ├── README.md                               # Overview & navigation guide
│   ├── session-01_naser2025.md                 # Day 1–2: Initial survey read (Naser et al., 2025)
│   ├── session-02_naser2025_deep.md            # Day 3: Deep read + gap & tension analysis
│   └── session-03_targeted.md                  # Day 4: Targeted gap-closing papers
│
├── experiments/                                # Reproducible experiment logs & benchmark reports
│   ├── exp01_raw_vs_smote_sonar.md             # Phase 1: Raw vs. SMOTE on imbalanced Sonar
│   ├── exp02_cross_conformal_sonar.md          # Phase 2: Marginal cross-conformal coverage illusion
│   └── exp03_multidataset_mondrian_conformal.md # Phase 3: 10-dataset Suite A & B, Mondrian CP & stats
│
├── src/                                        # Experiment runner scripts & pipelines
│   ├── augmented_sonar.py                      # Phase 1 runner: Raw vs. SMOTE on imbalanced Sonar
│   ├── conformal.py                            # Phase 2 runner: Fold-safe marginal cross-conformal CP
│   ├── phase5_benchmark.py                     # Phase 3 Suite A: 5 severe-skew OpenML benchmarks
│   ├── phase5_tiny.py                          # Phase 3 Suite B: 5 natively tiny OpenML benchmarks
│   ├── phase5_stats_and_plots.py               # Wilcoxon, Friedman–Nemenyi, LaTeX table & Figs 1–4
│   ├── pilot/                                  # Early balanced Sonar baseline & sanity scripts
│   └── smalldata/                              # Modular MAPIE CV+/jackknife+ prototype package
│
├── results/                                    # Curated experimental benchmark metrics & CSVs
│   ├── pilot/                                  # Balanced Sonar pilot CSVs (week1_results*.csv)
│   ├── phase1/                                 # Phase 1 results (PR-AUC, ECE on imbalanced Sonar)
│   ├── phase2/                                 # Phase 2 results (Marginal cross-conformal coverage)
│   └── phase3/                                 # Phase 3 Suite A & Suite B per-dataset & summary CSVs
│
├── stats/                                      # Non-parametric statistical test outputs & LaTeX table
│   ├── phase5_wilcoxon_tests.csv               # Paired Wilcoxon signed-rank tests & effect sizes
│   ├── phase5_friedman_nemenyi.csv             # Friedman chi-square & Nemenyi average ranks / CD
│   ├── phase5_severe_dispersion.csv            # Cross-dataset mean ± std across Suite A
│   └── table_n200_springer.tex                 # Springer-formatted LaTeX summary table at n=200
│
├── figures/                                    # Publication-grade 300 DPI PDF & PNG figures (Figs 1–4)
│   ├── fig1_scaling_prauc_ece.{pdf,png}        # PR-AUC & ECE scaling curves (Raw vs. SMOTE)
│   ├── fig2_conformal_transition.{pdf,png}     # Marginal illusion & Mondrian n1 >= 9 transition
│   ├── fig3_skew_boundary_smote.{pdf,png}      # Suite A vs. Suite B SMOTE ΔPR-AUC & ΔECE penalty
│   └── fig4_nemenyi_cd_ranks.{pdf,png}         # Friedman–Nemenyi critical difference rank plots
│
├── notes/                                      # Raw working notes & drafts
└── README.md                                   # This file
```

---

## 📚 Literature Review

The [`literature-review/`](./literature-review/) folder contains a chronological reading log structured as *research sessions*. Each session document captures papers read, key learnings, gaps relative to our focus, tensions in the literature, and implications for the experimental design:

| Session | Focus | Key Sources |
|---------|-------|-------------|
| [Session 01](./literature-review/session-01_naser2025.md) | Survey overview — taxonomy & methods landscape | Naser et al. (2025) |
| [Session 02](./literature-review/session-02_naser2025_deep.md) | Deep read — gaps & tensions | Naser et al. (2025) |
| [Session 03](./literature-review/session-03_targeted.md) | Targeted reading — gap closing | Hollmann et al. (2025), Erickson et al. (2025), Larson (2023), Shen et al. (2020) |

---

## 🧪 Study Scope & Experimental Design

Across **11 OpenML binary classification benchmarks**, we evaluate **5 model families** under **raw imbalanced** vs. **fold-safe SMOTE** training and compare **marginal** vs. **Mondrian (class-conditional)** cross-conformal prediction ($\alpha = 0.10$, target coverage $90\%$):

- **Benchmarks (11 OpenML datasets):**
  - *Pilot (Phases 1–2):* **Sonar** (`40`; artificially skewed to 11.2% minority, $n \in \{20, 50, 81\}$).
  - *Suite A — Severe-Skew Learning Curves (Phase 3):* **blood_transfusion** (`1464`), **kc1** (`1067`), **climate_crashes** (`40994`), **pc1** (`1068`), **ozone_8hr** (`1487`) across $n \in \{20, 50, 100, 200\}$.
  - *Suite B — Natively Tiny Benchmarks (Phase 3):* **fertility** (`1473`, $N=100$), **mc2** (`1054`, $N=161$), **planning_relax** (`1490`, $N=182$), **parkinsons** (`1488`, $N=195$), **haberman** (`43`, $N=306$) under nested $5 \times 5$-fold CV.
- **Five Model Families:** L2 Logistic Regression (`LogReg`), RBF-SVM (`SVM`), Random Forest (`RF`), Gaussian Process Classifier (`GP`), and `TabPFN`.
- **Evaluation Metrics & Statistical Tests:** Minority **PR-AUC**, 10-bin **ECE**, overall & minority **conformal coverage**, **mean prediction set size**, paired **Wilcoxon signed-rank tests** (with rank-biserial correlation $r$), and **Friedman–Nemenyi** tests.

---

## 🔬 Experiment Log & Headline Findings

| Phase | Experiment | Date | Target Benchmark | Status | Key Focus |
|---|---|---|---|---|---|
| Pilot | [Balanced Baselines](./results/pilot/week1_results.csv) | 2026-08-14 | Balanced Sonar (`40`) | ✅ Completed | Initial ROC-AUC & ECE scaling across $n=20, 50, 100$ |
| Phase 1 | [Exp 01: Raw vs. SMOTE](./experiments/exp01_raw_vs_smote_sonar.md) | 2026-11-19 | Imbalanced Sonar (*n*=20, 50, 81) | ✅ Completed | Minority PR-AUC & ECE calibration under SMOTE |
| Phase 2 | [Exp 02: Marginal Cross-Conformal](./experiments/exp02_cross_conformal_sonar.md) | 2026-11-21 | Imbalanced Sonar (*n*=20, 50, 81) | ✅ Completed | Marginal coverage illusion & SMOTE geometric floor |
| Phase 3 | [Exp 03: Multi-Dataset Mondrian & Stats](./experiments/exp03_multidataset_mondrian_conformal.md) | 2026-11-19 | 10 OpenML Benchmarks (Suites A & B) | ✅ Completed | Mondrian $n_1 \ge 9$ phase transition, Wilcoxon & Friedman–Nemenyi |

### Headline Findings: Multi-Dataset Study (Experiments 01–03)
1. **The Marginal Coverage Illusion:** Across all 5 severe-skew datasets in Suite A, marginal cross-conformal prediction clears 90% overall coverage (`0.9077`–`0.9401` raw), yet **minority-class coverage collapses to `0.2350`–`0.2781`** for $n \in \{50, 100, 200\}$ (`0.2430` at $n=200$).
2. **Mondrian Calibration & the Finite-Sample $n_1 \ge 9$ Phase Transition:** Class-conditional (Mondrian) cross-conformal prediction eliminates minority under-coverage across every benchmark ($p = 3.75 \times 10^{-18}$, $r = 1.0$, 100/100 wins in Suite A; $p = 1.23 \times 10^{-5}$, 25/25 wins in Suite B). Below $n_1 < \lceil 1/\alpha - 1 \rceil = 9$, Mondrian calibration reverts to conservative full-set inclusion ($\hat{q}_1 = \infty$, nontrivial rate `0.0` at $n=20$, `0.2` at $n=50$, `0.6` at $n=100$); once $n = 200$ ($\bar{n}_1 = 24.6$), all 5 datasets achieve nontrivial sets (`1.6653` raw set size) with `0.9571` minority coverage.
3. **Universal SMOTE Calibration Penalty without Consistent PR-AUC Gain:** Fold-safe SMOTE produces no statistically significant aggregate PR-AUC improvement in Suite A ($p = 0.1107$) or Suite B ($p = 0.1266$) — and significantly harms `LogReg` ($p = 0.0093$) and `TabPFN` ($p = 0.0021$) in Suite A — while universally degrading ECE across all 5 model families (Suite A: `0.0947 → 0.1531`, $p = 9.52 \times 10^{-15}$, $r = 0.979$; Suite B: `0.0915 → 0.1605`, $p = 1.01 \times 10^{-5}$, $r = 0.902$).
4. **Model Hierarchy (Friedman–Nemenyi across 25 blocks, $\text{CD}_{0.05} = 1.22$):** Under raw training, `LogReg` (rank `1.92`) and `TabPFN` (`2.32`) lead PR-AUC ($\chi^2 = 33.57$, $p = 9.14 \times 10^{-7}$), and `TabPFN` (`2.26`), `SVM` (`2.36`), and `LogReg` (`2.42`) lead calibration ($\chi^2 = 51.45$, $p = 1.79 \times 10^{-10}$), while uncalibrated `GP` ranks worst in ECE (`4.96`). At $n = 200$, raw `TabPFN` achieves the highest mean PR-AUC (`0.490`) and lowest ECE (`0.035`).

---

## 📄 Manuscript & Citation

This repository contains the complete experimental code, result CSVs, non-parametric statistical test tables, and 300 DPI Springer figures for:

- **Manuscript ID:** `APIN-D-26-18754` (*Applied Intelligence*)

If you reference the primary survey that anchored the literature review, please cite:

```bibtex
@article{naser2025review,
  title   = {A review of machine learning with small and limited data},
  author  = {Naser, M. Z. and others},
  journal = {Journal of Big Data},
  year    = {2025}
}
```

---

## 🔖 Status

| Milestone | Status |
|-----------|--------|
| Literature review (Sessions 01–03) | ✅ Complete |
| Pilot: Balanced Sonar Baselines | ✅ Complete |
| Phase 1: Raw vs. SMOTE on Imbalanced Sonar (Exp 01) | ✅ Complete |
| Phase 2: Marginal Cross-Conformal Prediction (Exp 02) | ✅ Complete |
| Phase 3: 10-Dataset Mondrian Conformal & Stats (Exp 03) | ✅ Complete |
| Publication Figures (`fig1`–`fig4`) & LaTeX Tables | ✅ Complete |
| Manuscript Submission (*Applied Intelligence*, `APIN-D-26-18754`) | ✅ Submitted |

---

*Last updated: 03 December 2026*
