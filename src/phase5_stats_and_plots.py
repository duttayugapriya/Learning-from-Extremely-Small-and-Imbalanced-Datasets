import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SEV_CSV = (
    "phase5_per_dataset.csv"
    if os.path.exists("phase5_per_dataset.csv")
    else os.path.join("results", "phase3", "phase5_per_dataset.csv")
)
TINY_CSV = (
    "phase5_tiny_per_dataset.csv"
    if os.path.exists("phase5_tiny_per_dataset.csv")
    else os.path.join("results", "phase3", "phase5_tiny_per_dataset.csv")
)
OUT_STATS_DIR = "stats"
OUT_FIG_DIR = "figures"

os.makedirs(OUT_STATS_DIR, exist_ok=True)
os.makedirs(OUT_FIG_DIR, exist_ok=True)

METHODS = ["LogReg", "TabPFN", "SVM", "RF", "GP"]

# Colorblind-safe Okabe-Ito palette + distinct markers (Springer print-friendly)
STYLE = {
    "LogReg": {"color": "#0072B2", "marker": "o"},
    "TabPFN": {"color": "#D55E00", "marker": "s"},
    "SVM":    {"color": "#009E73", "marker": "^"},
    "RF":     {"color": "#CC79A7", "marker": "D"},
    "GP":     {"color": "#7F7F7F", "marker": "v"},
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ==============================================================================
# 1. STATISTICAL TEST HELPERS
# ==============================================================================
def nemenyi_q_alpha(k, alpha=0.05):
    """Exact Nemenyi critical value q_alpha = q_tukey(1-alpha, k, inf) / sqrt(2)."""
    try:
        return float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))
    except Exception:
        # Demšar (2006) Table 5 fallback for alpha=0.05
        fallback = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}
        return fallback[k]


def safe_wilcoxon(a, b, label_a="A", label_b="B"):
    """Paired two-sided Wilcoxon signed-rank test + rank-biserial effect size."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = b - a
    n_pairs = len(diff)
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    n_ties = n_pairs - n_pos - n_neg
    median_diff = float(np.median(diff))
    mean_diff = float(np.mean(diff))

    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        stat, p_val, r_rb = 0.0, 1.0, 0.0
    else:
        try:
            res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
            stat, p_val = float(res.statistic), float(res.pvalue)
        except Exception:
            stat, p_val = np.nan, np.nan
        # Rank-biserial correlation: r = (W+ - W-) / (W+ + W-)
        ranks = stats.rankdata(np.abs(nz))
        w_plus = float(np.sum(ranks[nz > 0]))
        w_minus = float(np.sum(ranks[nz < 0]))
        r_rb = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) > 0 else 0.0

    return {
        "comparison": f"{label_b} vs {label_a}",
        "n_pairs": n_pairs,
        "mean_A": round(float(np.mean(a)), 4),
        "mean_B": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_diff, 4),
        "median_diff": round(median_diff, 4),
        "wins_B": n_pos,
        "losses_B": n_neg,
        "ties": n_ties,
        "wilcoxon_W": round(stat, 3) if not np.isnan(stat) else np.nan,
        "p_value": p_val,
        "rank_biserial_r": round(r_rb, 3),
        "sig_0.05": "Yes" if (not np.isnan(p_val) and p_val < 0.05) else "No",
    }


def friedman_nemenyi(df_sub, block_cols, metric, higher_is_better=True, alpha=0.05):
    """Friedman chi-squared test + Nemenyi average ranks and Critical Difference."""
    piv = df_sub.pivot(index=block_cols, columns="method", values=metric)[METHODS].dropna()
    N_blocks, k = piv.shape
    ranks = piv.rank(axis=1, ascending=not higher_is_better, method="average")
    avg_ranks = ranks.mean(axis=0)

    stat, p_val = stats.friedmanchisquare(*[piv[m].values for m in METHODS])
    q_a = nemenyi_q_alpha(k, alpha=alpha)
    cd = q_a * np.sqrt(k * (k + 1) / (6.0 * N_blocks))

    return {
        "n_blocks": N_blocks,
        "k_models": k,
        "friedman_chi2": round(float(stat), 4),
        "p_value": float(p_val),
        "nemenyi_CD_0.05": round(float(cd), 4),
        "avg_ranks": avg_ranks.round(3).to_dict(),
    }


def run_all_stats(df_sev, df_tiny):
    wilcoxon_rows = []

    # A. Severe-Skew Suite: Raw vs SMOTE (5 datasets x 4 n = 20 pairs per model)
    for m in METHODS:
        sub = df_sev[df_sev["method"] == m]
        piv_r = sub[sub["regime"] == "raw"].set_index(["dataset", "n"]).sort_index()
        piv_s = sub[sub["regime"] == "smote"].set_index(["dataset", "n"]).sort_index()
        common = piv_r.index.intersection(piv_s.index)
        for metric in ["pr_auc", "ece", "marg_min_cov", "mond_min_cov", "mond_size"]:
            row = safe_wilcoxon(piv_r.loc[common, metric], piv_s.loc[common, metric], "Raw", "SMOTE")
            row.update({"suite": "Severe_Skew (5ds x 4n)", "scope": m, "metric": metric})
            wilcoxon_rows.append(row)

    # B. Severe-Skew Suite: All Pooled (5ds x 4n x 5 models = 100 pairs)
    piv_r_all = df_sev[df_sev["regime"] == "raw"].set_index(["dataset", "n", "method"]).sort_index()
    piv_s_all = df_sev[df_sev["regime"] == "smote"].set_index(["dataset", "n", "method"]).sort_index()
    common_all = piv_r_all.index.intersection(piv_s_all.index)
    for metric in ["pr_auc", "ece", "marg_min_cov", "mond_min_cov", "mond_size"]:
        row = safe_wilcoxon(piv_r_all.loc[common_all, metric], piv_s_all.loc[common_all, metric], "Raw", "SMOTE")
        row.update({"suite": "Severe_Skew (All Pooled)", "scope": "All 5 Models", "metric": metric})
        wilcoxon_rows.append(row)

    # C. Severe-Skew Suite at n=200 (All 5 datasets nontrivial, 25 pairs)
    sub200 = df_sev[df_sev["n"] == 200]
    p200_r = sub200[sub200["regime"] == "raw"].set_index(["dataset", "method"]).sort_index()
    p200_s = sub200[sub200["regime"] == "smote"].set_index(["dataset", "method"]).sort_index()
    c200 = p200_r.index.intersection(p200_s.index)
    for metric in ["pr_auc", "ece", "marg_min_cov", "mond_min_cov"]:
        row = safe_wilcoxon(p200_r.loc[c200, metric], p200_s.loc[c200, metric], "Raw", "SMOTE")
        row.update({"suite": "Severe_Skew (n=200)", "scope": "All 5 Models", "metric": metric})
        wilcoxon_rows.append(row)

    # D. Marginal vs Mondrian Conformal (Raw & SMOTE)
    for label, frame in [("Severe_Skew (All Pooled)", df_sev), ("Severe_Skew (n=200)", sub200)]:
        for reg in ["raw", "smote"]:
            s_reg = frame[frame["regime"] == reg]
            r_cov = safe_wilcoxon(s_reg["marg_min_cov"], s_reg["mond_min_cov"], "Marginal", "Mondrian")
            r_cov.update({"suite": label, "scope": f"Regime={reg}", "metric": "min_coverage"})
            wilcoxon_rows.append(r_cov)

            r_sz = safe_wilcoxon(s_reg["marg_size"], s_reg["mond_size"], "Marginal", "Mondrian")
            r_sz.update({"suite": label, "scope": f"Regime={reg}", "metric": "set_size"})
            wilcoxon_rows.append(r_sz)

    # E. Natively Tiny Suite (5 datasets x 5 models = 25 pairs)
    if df_tiny is not None:
        pt_r = df_tiny[df_tiny["regime"] == "raw"].set_index(["dataset", "method"]).sort_index()
        pt_s = df_tiny[df_tiny["regime"] == "smote"].set_index(["dataset", "method"]).sort_index()
        ct = pt_r.index.intersection(pt_s.index)
        for metric in ["pr_auc", "ece", "marg_min_cov", "mond_min_cov", "mond_size"]:
            row = safe_wilcoxon(pt_r.loc[ct, metric], pt_s.loc[ct, metric], "Raw", "SMOTE")
            row.update({"suite": "Natively_Tiny (5ds x 5m)", "scope": "All 5 Models", "metric": metric})
            wilcoxon_rows.append(row)

        for reg in ["raw", "smote"]:
            s_reg = df_tiny[df_tiny["regime"] == reg]
            r_cov = safe_wilcoxon(s_reg["marg_min_cov"], s_reg["mond_min_cov"], "Marginal", "Mondrian")
            r_cov.update({"suite": "Natively_Tiny (5ds x 5m)", "scope": f"Regime={reg}", "metric": "min_coverage"})
            wilcoxon_rows.append(r_cov)

    df_wilc = pd.DataFrame(wilcoxon_rows)
    cols_order = [
        "suite", "scope", "metric", "comparison", "n_pairs",
        "mean_A", "mean_B", "mean_diff", "median_diff",
        "wins_B", "losses_B", "ties", "wilcoxon_W", "p_value", "rank_biserial_r", "sig_0.05"
    ]
    df_wilc = df_wilc[cols_order]
    df_wilc.to_csv(os.path.join(OUT_STATS_DIR, "phase5_wilcoxon_tests.csv"), index=False)

    # F. Friedman + Nemenyi Across Models
    friedman_rows = []
    for reg in ["raw", "smote"]:
        sub = df_sev[df_sev["regime"] == reg]
        for metric, hib in [("pr_auc", True), ("ece", False), ("mond_size", False)]:
            res = friedman_nemenyi(sub, ["dataset", "n"], metric, higher_is_better=hib)
            row = {
                "suite": "Severe_Skew (20 blocks)", "regime": reg, "metric": metric,
                "n_blocks": res["n_blocks"], "friedman_chi2": res["friedman_chi2"],
                "p_value": res["p_value"], "nemenyi_CD_0.05": res["nemenyi_CD_0.05"],
            }
            for m in METHODS:
                row[f"rank_{m}"] = res["avg_ranks"][m]
            friedman_rows.append(row)

    if df_tiny is not None:
        df_s_blk = df_sev[["dataset", "n", "regime", "method", "pr_auc", "ece", "mond_size"]].copy()
        df_s_blk["block"] = df_s_blk["dataset"] + "_n" + df_s_blk["n"].astype(str)
        df_t_blk = df_tiny[["dataset", "regime", "method", "pr_auc", "ece", "mond_size"]].copy()
        df_t_blk["block"] = df_t_blk["dataset"] + "_tiny"
        df_comb = pd.concat([
            df_s_blk[["block", "regime", "method", "pr_auc", "ece", "mond_size"]],
            df_t_blk[["block", "regime", "method", "pr_auc", "ece", "mond_size"]]
        ], ignore_index=True)
        for reg in ["raw", "smote"]:
            sub = df_comb[df_comb["regime"] == reg]
            for metric, hib in [("pr_auc", True), ("ece", False), ("mond_size", False)]:
                res = friedman_nemenyi(sub, ["block"], metric, higher_is_better=hib)
                row = {
                    "suite": "Combined_All (25 blocks)", "regime": reg, "metric": metric,
                    "n_blocks": res["n_blocks"], "friedman_chi2": res["friedman_chi2"],
                    "p_value": res["p_value"], "nemenyi_CD_0.05": res["nemenyi_CD_0.05"],
                }
                for m in METHODS:
                    row[f"rank_{m}"] = res["avg_ranks"][m]
                friedman_rows.append(row)

    df_fried = pd.DataFrame(friedman_rows)
    df_fried.to_csv(os.path.join(OUT_STATS_DIR, "phase5_friedman_nemenyi.csv"), index=False)

    # G. Per-Dataset Dispersion Table + Springer LaTeX Table
    disp_sev = (
        df_sev.groupby(["n", "regime", "method"], as_index=False)
        .agg(
            pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
            ece_mean=("ece", "mean"), ece_std=("ece", "std"),
            marg_min_mean=("marg_min_cov", "mean"), marg_min_std=("marg_min_cov", "std"),
            mond_min_mean=("mond_min_cov", "mean"), mond_min_std=("mond_min_cov", "std"),
            mond_sz_mean=("mond_size", "mean"), mond_sz_std=("mond_size", "std"),
        )
        .round(4)
    )
    disp_sev.to_csv(os.path.join(OUT_STATS_DIR, "phase5_severe_dispersion.csv"), index=False)
    export_latex_table_n200(disp_sev, os.path.join(OUT_STATS_DIR, "table_n200_springer.tex"))
    return df_wilc, df_fried, disp_sev


def export_latex_table_n200(disp_sev, out_path):
    sub = disp_sev[disp_sev["n"] == 200].copy()
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-dataset performance at $n=200$ across five severely imbalanced OpenML benchmarks (mean $\pm$ std across datasets). Target conformal coverage $1-\alpha = 0.90$.}",
        r"\label{tab:phase5_n200}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Regime & Method & PR-AUC ($\uparrow$) & ECE ($\downarrow$) & Marg.\ Min.\ Cov. & Mond.\ Min.\ Cov. & Mond.\ Set Size \\",
        r"\midrule",
    ]
    for reg in ["raw", "smote"]:
        s_reg = sub[sub["regime"] == reg].sort_values("pr_auc_mean", ascending=False)
        for i, (_, r) in enumerate(s_reg.iterrows()):
            reg_label = reg.upper() if i == 0 else ""
            lines.append(
                f"{reg_label} & {r['method']} & "
                f"{r['pr_auc_mean']:.3f} $\\pm$ {r['pr_auc_std']:.3f} & "
                f"{r['ece_mean']:.3f} $\\pm$ {r['ece_std']:.3f} & "
                f"{r['marg_min_mean']:.3f} $\\pm$ {r['marg_min_std']:.3f} & "
                f"{r['mond_min_mean']:.3f} $\\pm$ {r['mond_min_std']:.3f} & "
                f"{r['mond_sz_mean']:.3f} $\\pm$ {r['mond_sz_std']:.3f} \\\\"
            )
        if reg == "raw":
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ==============================================================================
# 2. PUBLICATION-GRADE SPRINGER FIGURES (300 DPI PDF + PNG)
# ==============================================================================
def save_fig(fig, basename):
    fig.savefig(os.path.join(OUT_FIG_DIR, f"{basename}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIG_DIR, f"{basename}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig1_scaling_prauc_ece(df_sev):
    """Fig 1: PR-AUC and ECE scaling across n in {20, 50, 100, 200}, Solid=Raw, Dashed=SMOTE."""
    agg = df_sev.groupby(["n", "regime", "method"], as_index=False)[["pr_auc", "ece"]].mean()
    ns = sorted(df_sev["n"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharex=True)

    for m in METHODS:
        st = STYLE[m]
        r_df = agg[(agg["method"] == m) & (agg["regime"] == "raw")].sort_values("n")
        s_df = agg[(agg["method"] == m) & (agg["regime"] == "smote")].sort_values("n")

        axes[0].plot(r_df["n"], r_df["pr_auc"], color=st["color"], marker=st["marker"],
                     lw=2.0, ms=5.5, linestyle="-", label=f"{m} (Raw)")
        axes[0].plot(s_df["n"], s_df["pr_auc"], color=st["color"], marker=st["marker"],
                     lw=1.4, ms=4.5, linestyle="--", alpha=0.72, label=f"{m} (SMOTE)")

        axes[1].plot(r_df["n"], r_df["ece"], color=st["color"], marker=st["marker"],
                     lw=2.0, ms=5.5, linestyle="-")
        axes[1].plot(s_df["n"], s_df["ece"], color=st["color"], marker=st["marker"],
                     lw=1.4, ms=4.5, linestyle="--", alpha=0.72)

    axes[0].set_title("(a) Minority Discrimination (PR-AUC $\\uparrow$)")
    axes[0].set_xlabel("Training Sample Size ($n$)")
    axes[0].set_ylabel("Mean PR-AUC (5 Datasets)")
    axes[0].set_xticks(ns)
    axes[0].grid(True, linestyle=":", alpha=0.45)

    axes[1].set_title("(b) Probability Calibration Error (ECE $\\downarrow$)")
    axes[1].set_xlabel("Training Sample Size ($n$)")
    axes[1].set_ylabel("Mean 10-Bin ECE (5 Datasets)")
    axes[1].set_xticks(ns)
    axes[1].grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    save_fig(fig, "fig1_scaling_prauc_ece")


def plot_fig2_conformal_transition(df_sev):
    """Fig 2: Marginal Coverage Illusion & Mondrian Phase Transition across n_1 >= 9."""
    ns = sorted(df_sev["n"].unique())
    agg_n = df_sev.groupby(["n", "regime"], as_index=False)[
        ["marg_min_cov", "mond_min_cov", "marg_size", "mond_size", "mond_nontrivial_min"]
    ].mean()

    raw_n = agg_n[agg_n["regime"] == "raw"].sort_values("n")
    smo_n = agg_n[agg_n["regime"] == "smote"].sort_values("n")

    std_n = (
        df_sev.groupby(["n", "regime", "method"], as_index=False)[
            ["marg_min_cov", "mond_min_cov", "marg_size", "mond_size"]
        ]
        .mean()
        .groupby(["n", "regime"], as_index=False)
        .std(numeric_only=True)
    )
    raw_std = std_n[std_n["regime"] == "raw"].sort_values("n")
    smo_std = std_n[std_n["regime"] == "smote"].sort_values("n")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharex=True)

    # Panel (a): Minority Coverage
    h_targ = axes[0].axhline(0.90, color="black", linestyle=":", lw=1.4, label="Target Coverage ($1-\\alpha = 0.90$)")
    h_mond, = axes[0].plot(raw_n["n"], raw_n["mond_min_cov"], color="#009E73", marker="s", lw=2.2, label="Mondrian (Raw)")
    axes[0].fill_between(raw_n["n"],
                         np.clip(raw_n["mond_min_cov"] - raw_std["mond_min_cov"], 0, 1),
                         np.clip(raw_n["mond_min_cov"] + raw_std["mond_min_cov"], 0, 1),
                         color="#009E73", alpha=0.14)

    h_msmo, = axes[0].plot(smo_n["n"], smo_n["marg_min_cov"], color="#E69F00", marker="^", lw=2.0, linestyle="--", label="Marginal (SMOTE)")
    axes[0].fill_between(smo_n["n"],
                         np.clip(smo_n["marg_min_cov"] - smo_std["marg_min_cov"], 0, 1),
                         np.clip(smo_n["marg_min_cov"] + smo_std["marg_min_cov"], 0, 1),
                         color="#E69F00", alpha=0.14)

    h_mraw, = axes[0].plot(raw_n["n"], raw_n["marg_min_cov"], color="#D55E00", marker="o", lw=2.0, label="Marginal (Raw)")
    axes[0].fill_between(raw_n["n"],
                         np.clip(raw_n["marg_min_cov"] - raw_std["marg_min_cov"], 0, 1),
                         np.clip(raw_n["marg_min_cov"] + raw_std["marg_min_cov"], 0, 1),
                         color="#D55E00", alpha=0.14)

    axes[0].set_title("(a) Minority-Class Conformal Coverage")
    axes[0].set_xlabel("Training Sample Size ($n$)")
    axes[0].set_ylabel("Empirical Minority Coverage")
    axes[0].set_ylim(0.10, 1.05)
    axes[0].set_xticks(ns)
    axes[0].grid(True, linestyle=":", alpha=0.45)

    # Panel (b): Prediction Set Size + Feasibility Fraction Overlay
    ax2 = axes[1].twinx()
    h_bar = ax2.bar(raw_n["n"], raw_n["mond_nontrivial_min"] * 100.0, width=16,
                    color="#0072B2", alpha=0.18, label="% Datasets Crossing $n_1 \\geq 9$")
    ax2.set_ylabel("Datasets with Nontrivial Mondrian ($n_1 \\geq 9$) [%]", color="#0072B2")
    ax2.set_ylim(0, 118)
    ax2.tick_params(axis="y", labelcolor="#0072B2")
    ax2.spines["top"].set_visible(False)

    axes[1].plot(raw_n["n"], raw_n["mond_size"], color="#009E73", marker="s", lw=2.2)
    axes[1].plot(smo_n["n"], smo_n["marg_size"], color="#E69F00", marker="^", lw=2.0, linestyle="--")
    axes[1].plot(raw_n["n"], raw_n["marg_size"], color="#D55E00", marker="o", lw=2.0)

    axes[1].set_title("(b) Set-Size Efficiency & Finite-Sample Phase Transition")
    axes[1].set_xlabel("Training Sample Size ($n$)")
    axes[1].set_ylabel("Average Prediction Set Size")
    axes[1].set_ylim(0.95, 2.08)
    axes[1].set_xticks(ns)
    axes[1].grid(True, linestyle=":", alpha=0.45)

    # Clean unified legend below both panels (zero overlap with curves)
    fig.legend(
        [h_mond, h_msmo, h_mraw, h_targ, h_bar],
        ["Mondrian (Raw)", "Marginal (SMOTE)", "Marginal (Raw)",
         "Target ($1-\\alpha=0.90$)", "% Datasets Crossing $n_1 \\geq 9$"],
        loc="upper center", bbox_to_anchor=(0.5, -0.02),
        ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.4, fontsize=8.0
    )
    fig.tight_layout()
    save_fig(fig, "fig2_conformal_transition")


def plot_fig3_skew_boundary_smote(df_sev, df_tiny):
    """Fig 3: SMOTE Delta PR-AUC & Delta ECE — Severe Skew (n=200) vs Moderate Skew (Tiny Suite)."""
    if df_tiny is None:
        return

    s200 = df_sev[df_sev["n"] == 200].groupby(["regime", "method"])[["pr_auc", "ece"]].mean()
    tiny = df_tiny.groupby(["regime", "method"])[["pr_auc", "ece"]].mean()

    d_auc_sev = [s200.loc[("smote", m), "pr_auc"] - s200.loc[("raw", m), "pr_auc"] for m in METHODS]
    d_auc_tiny = [tiny.loc[("smote", m), "pr_auc"] - tiny.loc[("raw", m), "pr_auc"] for m in METHODS]

    d_ece_sev = [s200.loc[("smote", m), "ece"] - s200.loc[("raw", m), "ece"] for m in METHODS]
    d_ece_tiny = [tiny.loc[("smote", m), "ece"] - tiny.loc[("raw", m), "ece"] for m in METHODS]

    x = np.arange(len(METHODS))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    axes[0].axhline(0.0, color="black", lw=1.0)
    axes[0].bar(x - w/2, d_auc_sev, width=w, color="#D55E00", alpha=0.88,
                label="Severe Skew ($n=200$, 6–24% min.)")
    axes[0].bar(x + w/2, d_auc_tiny, width=w, color="#0072B2", alpha=0.88,
                label="Natively Tiny ($N=100$–$306$, 12–32% min.)")
    axes[0].set_title("(a) SMOTE Effect on Ranking ($\\Delta$PR-AUC = SMOTE $-$ Raw)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(METHODS)
    axes[0].set_ylabel("$\\Delta$PR-AUC (Positive = SMOTE Helps)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.45)

    axes[1].axhline(0.0, color="black", lw=1.0)
    axes[1].bar(x - w/2, d_ece_sev, width=w, color="#D55E00", alpha=0.88)
    axes[1].bar(x + w/2, d_ece_tiny, width=w, color="#0072B2", alpha=0.88)
    axes[1].set_title("(b) Universal SMOTE Calibration Penalty ($\\Delta$ECE = SMOTE $-$ Raw)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(METHODS)
    axes[1].set_ylabel("$\\Delta$ECE (Positive = Worse Calibration)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=2, frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig3_skew_boundary_smote")


def plot_fig4_nemenyi_ranks(df_fried):
    """Fig 4: Friedman-Nemenyi Average Rank Comparison (Raw PR-AUC & Raw ECE)."""
    target_suite = (
        "Combined_All (25 blocks)"
        if "Combined_All (25 blocks)" in df_fried["suite"].values
        else "Severe_Skew (20 blocks)"
    )
    sub = df_fried[(df_fried["suite"] == target_suite) & (df_fried["regime"] == "raw")]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))

    for ax, (metric, title) in zip(
        axes,
        [("pr_auc", "(a) Average Rank: Raw PR-AUC (Lower = Better)"),
         ("ece", "(b) Average Rank: Raw ECE (Lower = Better)")]
    ):
        row = sub[sub["metric"] == metric].iloc[0]
        cd = row["nemenyi_CD_0.05"]
        p_val = row["p_value"]
        p_str = "p < 10^{-6}" if p_val < 1e-6 else f"p = {p_val:.2e}"
        ranks = pd.Series({m: row[f"rank_{m}"] for m in METHODS}).sort_values()

        y_pos = np.arange(len(ranks))
        colors = [STYLE[m]["color"] for m in ranks.index]
        ax.barh(y_pos, ranks.values, color=colors, alpha=0.85, height=0.55)
        ax.set_ylim(5.35, -0.55)  # Leaves clean room below Rank 5 for CD bracket
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ranks.index)
        ax.set_xlim(0.5, 5.65)
        ax.set_xlabel("Mean Friedman Rank (1 = Best, 5 = Worst)")
        ax.set_title(f"{title}\nFriedman ${p_str}$, Nemenyi CD$_{{0.05}} = {cd:.2f}$", fontsize=9.2)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

        for i, v in enumerate(ranks.values):
            ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=8.3)

        x_end = 5.45
        x_start = x_end - cd
        ax.plot([x_start, x_end], [4.85, 4.85], color="black", lw=2.0)
        ax.plot([x_start, x_start], [4.72, 4.98], color="black", lw=1.4)
        ax.plot([x_end, x_end], [4.72, 4.98], color="black", lw=1.4)
        ax.text((x_start + x_end) / 2, 4.65, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "fig4_nemenyi_cd_ranks")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    if not os.path.exists(SEV_CSV):
        raise FileNotFoundError(f"Could not find {SEV_CSV}. Run phase5_benchmark.py first.")

    df_sev = pd.read_csv(SEV_CSV)
    df_tiny = pd.read_csv(TINY_CSV) if os.path.exists(TINY_CSV) else None

    print(f"Loaded {SEV_CSV}: {len(df_sev)} rows across {df_sev['dataset'].nunique()} datasets.")
    if df_tiny is not None:
        print(f"Loaded {TINY_CSV}: {len(df_tiny)} rows across {df_tiny['dataset'].nunique()} datasets.")

    df_wilc, df_fried, _ = run_all_stats(df_sev, df_tiny)

    pd.set_option("display.float_format", lambda x: f"{x:.4g}")
    print("\n" + "=" * 98)
    print("WILCOXON SIGNED-RANK TESTS")
    print("=" * 98)
    cols_show = [
        "suite", "scope", "metric", "comparison", "n_pairs",
        "mean_diff", "wins_B", "losses_B", "p_value", "rank_biserial_r", "sig_0.05"
    ]
    print(df_wilc[cols_show].to_string(index=False))

    print("\n" + "=" * 98)
    print("FRIEDMAN TEST & NEMENYI AVERAGE RANKS")
    print("=" * 98)
    print(df_fried.to_string(index=False))

    plot_fig1_scaling_prauc_ece(df_sev)
    plot_fig2_conformal_transition(df_sev)
    plot_fig3_skew_boundary_smote(df_sev, df_tiny)
    plot_fig4_nemenyi_ranks(df_fried)

    print("\nSaved statistical tables & LaTeX table to:", os.path.abspath(OUT_STATS_DIR))
    print("Saved Springer figures (PDF + PNG, 300 DPI) to:", os.path.abspath(OUT_FIG_DIR))


if __name__ == "__main__":
    main()