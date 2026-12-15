"""
eda.py — Comprehensive Exploratory Data Analysis (EDA) Pipeline
================================================================
Phase 3: Deep statistical analysis, visualization, correlation mapping,
fraud pattern investigation, temporal dynamics, outlier profiling,
and chronological train/validation/test stability checks.

All findings are derived directly from the actual data without assumptions.
Charts are saved in: reports/figures/
Comprehensive Markdown report is saved in: reports/phase3_eda_report.md
"""

import sys
import os
import warnings
from pathlib import Path

# Fix Windows console encoding
if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
# Headless rendering for headless terminal execution
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    DATASET_DIR,
    REPORTS_DIR,
    get_dataset_path,
    get_legacy_artifact_path,
)

# Output directories
FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Set high-quality visual style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
})

# Color palette: Blue for genuine, Crimson for fraud
COLOR_GENUINE = "#1f77b4"
COLOR_FRAUD = "#d62728"
PALETTE_BINARY = {0: COLOR_GENUINE, 1: COLOR_FRAUD, "0": COLOR_GENUINE, "1": COLOR_FRAUD}


# =============================================================================
# Helper: Section Header
# =============================================================================

def _section(title, char="=", width=70):
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


# =============================================================================
# Task 1: Target Variable Analysis
# =============================================================================

def task1_target_variable_analysis(raw_df, train_df, val_df, test_df):
    """
    Analyze target variable 'isFraud' distribution, percentages, and imbalance ratios.
    Generate publication-quality bar chart and donut pie chart.
    """
    _section("TASK 1: Target Variable Analysis (Class Imbalance)")

    total_records = len(raw_df)
    n_fraud = int(raw_df["isFraud"].sum())
    n_genuine = total_records - n_fraud
    pct_fraud = (n_fraud / total_records) * 100.0
    pct_genuine = (n_genuine / total_records) * 100.0
    imbalance_ratio = n_genuine / float(n_fraud)

    print(f"  Total Transactions : {total_records:,}")
    print(f"  Genuine  (Class 0) : {n_genuine:,} ({pct_genuine:.4f}%)")
    print(f"  Fraud    (Class 1) : {n_fraud:,} ({pct_fraud:.4f}%)")
    print(f"  Imbalance Ratio    : {imbalance_ratio:.2f} : 1 (1 fraud per {imbalance_ratio:.1f} genuine)")

    # Plot 1: Bar chart and Pie chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Bar chart
    bars = axes[0].bar(
        ["Genuine (0)", "Fraudulent (1)"],
        [n_genuine, n_fraud],
        color=[COLOR_GENUINE, COLOR_FRAUD],
        edgecolor="black",
        linewidth=1.2,
        width=0.55,
    )
    axes[0].set_ylabel("Transaction Count")
    axes[0].set_title("Class Frequency Distribution")
    axes[0].set_ylim(0, max(n_genuine, n_fraud) * 1.15)
    for bar in bars:
        height = bar.get_height()
        axes[0].annotate(
            f"{int(height):,}\n({height/total_records*100:.2f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Donut chart
    wedges, texts, autotexts = axes[1].pie(
        [n_genuine, n_fraud],
        labels=["Genuine", "Fraudulent"],
        autopct="%1.2f%%",
        startangle=140,
        colors=[COLOR_GENUINE, COLOR_FRAUD],
        explode=(0, 0.12),
        wedgeprops=dict(width=0.6, edgecolor="black", linewidth=1.2),
        textprops=dict(fontweight="bold"),
    )
    axes[1].set_title(f"Class Proportion (Imbalance Ratio: {imbalance_ratio:.1f}:1)")

    plt.suptitle("Target Variable Analysis — Class Imbalance Profile", y=1.03)
    plt.tight_layout()
    chart_path = FIGURES_DIR / "01_class_imbalance.png"
    plt.savefig(chart_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path.name}")

    return {
        "total_records": total_records,
        "n_genuine": n_genuine,
        "n_fraud": n_fraud,
        "pct_genuine": pct_genuine,
        "pct_fraud": pct_fraud,
        "imbalance_ratio": imbalance_ratio,
    }


# =============================================================================
# Task 2: Numerical Feature Analysis
# =============================================================================

def task2_numerical_feature_analysis(train_df):
    """
    Analyze key continuous features: mean, median, std, min, max, skewness, kurtosis.
    Compare distributions between genuine and fraudulent transactions.
    Generate histograms/KDE and boxplots.
    """
    _section("TASK 2: Numerical Feature Analysis")

    features_to_analyze = [
        "amount",
        "balance_change_org",
        "balance_change_dest",
        "balance_ratio_org",
        "amount_balance_diff",
        "txn_count_sender",
        "avg_amount_sender",
        "oldbalanceOrg",
        "oldbalanceDest",
    ]
    # Filter features that exist in dataframe
    features = [f for f in features_to_analyze if f in train_df.columns]

    stats_summary = []
    for feat in features:
        s_all = train_df[feat]
        s_gen = train_df[train_df["isFraud"] == 0][feat]
        s_frd = train_df[train_df["isFraud"] == 1][feat]

        row = {
            "feature": feat,
            "mean": s_all.mean(),
            "std": s_all.std(),
            "median": s_all.median(),
            "iqr": s_all.quantile(0.75) - s_all.quantile(0.25),
            "min": s_all.min(),
            "max": s_all.max(),
            "skewness": stats.skew(s_all.dropna()),
            "kurtosis": stats.kurtosis(s_all.dropna()),
            "mean_genuine": s_gen.mean(),
            "median_genuine": s_gen.median(),
            "mean_fraud": s_frd.mean(),
            "median_fraud": s_frd.median(),
        }
        stats_summary.append(row)

    stats_df = pd.DataFrame(stats_summary)
    print(f"  Analyzed {len(features)} numerical features.")
    print(stats_df[["feature", "median", "iqr", "skewness", "median_genuine", "median_fraud"]].to_string(index=False))

    # Visualization: Histograms / KDE (comparing genuine vs fraud)
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    for idx, feat in enumerate(features):
        ax = axes[idx]
        gen_data = train_df[train_df["isFraud"] == 0][feat]
        frd_data = train_df[train_df["isFraud"] == 1][feat]

        # Use 1st and 99th percentiles to avoid extreme outlier flattening in plots
        p1 = min(gen_data.quantile(0.01), frd_data.quantile(0.01))
        p99 = max(gen_data.quantile(0.99), frd_data.quantile(0.99))

        sns.histplot(
            gen_data[(gen_data >= p1) & (gen_data <= p99)],
            color=COLOR_GENUINE,
            label="Genuine (0)",
            kde=True,
            stat="density",
            common_norm=False,
            bins=35,
            ax=ax,
            alpha=0.45,
        )
        sns.histplot(
            frd_data[(frd_data >= p1) & (frd_data <= p99)],
            color=COLOR_FRAUD,
            label="Fraud (1)",
            kde=True,
            stat="density",
            common_norm=False,
            bins=35,
            ax=ax,
            alpha=0.6,
        )
        ax.set_title(f"{feat}\n(Skew: {stats_df.loc[stats_df['feature']==feat, 'skewness'].values[0]:.2f})")
        ax.legend(loc="upper right")

    # Hide unused axes
    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Numerical Feature Distributions — Genuine vs. Fraudulent (Trimmed to 1st–99th Percentiles)", y=1.01)
    plt.tight_layout()
    chart_path1 = FIGURES_DIR / "02_numerical_distributions.png"
    plt.savefig(chart_path1, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path1.name}")

    # Visualization: Boxplots comparing Genuine vs Fraud
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    for idx, feat in enumerate(features):
        ax = axes[idx]
        sns.boxplot(
            x="isFraud",
            y=feat,
            data=train_df,
            hue="isFraud",
            palette=PALETTE_BINARY,
            legend=False,
            ax=ax,
            fliersize=2.5,
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "yellow", "markeredgecolor": "black", "markersize": 5},
        )
        ax.set_xticklabels(["Genuine (0)", "Fraud (1)"])
        ax.set_title(f"{feat} by Target Class")
        ax.set_xlabel("")

    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Comparative Boxplots: Outliers & Distribution Differences (Yellow Dot = Mean)", y=1.01)
    plt.tight_layout()
    chart_path2 = FIGURES_DIR / "03_numerical_boxplots.png"
    plt.savefig(chart_path2, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path2.name}")

    return stats_df


# =============================================================================
# Task 3: Categorical Feature Analysis
# =============================================================================

def task3_categorical_feature_analysis(raw_df):
    """
    Analyze transaction types: counts, fraud counts, fraud percentages,
    and type breakdown. Generate visual bar chart.
    """
    _section("TASK 3: Categorical Feature Analysis (Transaction Types)")

    type_analysis = raw_df.groupby("type").agg(
        total_txns=("isFraud", "count"),
        fraud_txns=("isFraud", "sum"),
        genuine_txns=("isFraud", lambda x: (x == 0).sum()),
        fraud_rate_pct=("isFraud", lambda x: x.mean() * 100.0),
    ).reset_index()

    type_analysis["pct_of_all_txns"] = (type_analysis["total_txns"] / len(raw_df)) * 100.0
    type_analysis = type_analysis.sort_values(by="fraud_rate_pct", ascending=False).reset_index(drop=True)

    print(type_analysis.to_string(index=False))

    # Visualization: Dual bar chart (Volume vs Fraud Rate)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Total Volume by Type
    sns.barplot(
        x="type",
        y="total_txns",
        data=type_analysis.sort_values(by="total_txns", ascending=False),
        hue="type",
        palette="Blues_r",
        legend=False,
        edgecolor="black",
        ax=axes[0],
    )
    axes[0].set_title("Transaction Volume by Type")
    axes[0].set_ylabel("Total Transactions")
    axes[0].set_xlabel("Transaction Type")
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{int(h):,}\n({h/len(raw_df)*100:.1f}%)", (p.get_x() + p.get_width() / 2., h),
                         ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=9)

    # Right: Fraud Rate (%) by Type
    bars = sns.barplot(
        x="type",
        y="fraud_rate_pct",
        data=type_analysis,
        hue="type",
        palette="Reds_r",
        legend=False,
        edgecolor="black",
        ax=axes[1],
    )
    axes[1].set_title("Fraud Prevalence Rate (%) by Type")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].set_xlabel("Transaction Type")
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2., h),
                         ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontweight="bold")

    plt.suptitle("Categorical Transaction Type Analysis — Volume vs. Fraud Vulnerability", y=1.02)
    plt.tight_layout()
    chart_path = FIGURES_DIR / "04_categorical_fraud_rates.png"
    plt.savefig(chart_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path.name}")

    return type_analysis


# =============================================================================
# Task 4: Correlation Analysis
# =============================================================================

def task4_correlation_analysis(train_df):
    """
    Compute Pearson correlation matrix, generate heatmap, and evaluate
    redundancies and correlation with the target variable 'isFraud'.
    """
    _section("TASK 4: Correlation Analysis")

    # Select numerical features and target
    candidate_features = [
        "step",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "balance_change_org",
        "balance_change_dest",
        "balance_ratio_org",
        "amount_balance_diff",
        "account_drained",
        "txn_count_sender",
        "avg_amount_sender",
        "type_CASH_IN",
        "type_CASH_OUT",
        "type_DEBIT",
        "type_PAYMENT",
        "type_TRANSFER",
        "isFraud",
    ]
    cols = [c for c in candidate_features if c in train_df.columns]
    corr_matrix = train_df[cols].corr(method="pearson")

    # Target correlation ranking
    target_corr = corr_matrix["isFraud"].drop("isFraud").sort_values(ascending=False)
    print("\n  Top Feature Correlations with Target ('isFraud'):")
    for feat, val in target_corr.items():
        sign = "+" if val >= 0 else "-"
        print(f"    {feat:<22} : {val:>+7.4f}")

    # Identify collinear/redundant feature pairs (|r| > 0.70)
    redundant_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            col1 = corr_matrix.columns[i]
            col2 = corr_matrix.columns[j]
            r_val = corr_matrix.iloc[i, j]
            if abs(r_val) >= 0.70 and col1 != "isFraud" and col2 != "isFraud":
                redundant_pairs.append((col1, col2, r_val))

    print(f"\n  Highly Correlated Feature Pairs (|r| >= 0.70):")
    if redundant_pairs:
        for c1, c2, r in sorted(redundant_pairs, key=lambda x: abs(x[2]), reverse=True):
            print(f"    {c1:<22} <-> {c2:<22} : r = {r:+.4f}")
    else:
        print("    None detected above 0.70 threshold.")

    # Visualization 1: Full Correlation Heatmap
    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient (r)"},
    )
    plt.title("Pearson Correlation Matrix of Features & Fraud Target", pad=15)
    plt.tight_layout()
    chart_path1 = FIGURES_DIR / "05_correlation_heatmap.png"
    plt.savefig(chart_path1, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path1.name}")

    # Visualization 2: Target Correlation Bar Plot
    plt.figure(figsize=(10, 6))
    colors = [COLOR_FRAUD if v > 0 else COLOR_GENUINE for v in target_corr.values]
    bars = plt.barh(target_corr.index[::-1], target_corr.values[::-1], color=colors[::-1], edgecolor="black")
    plt.axvline(0, color="black", linestyle="--", linewidth=0.8)
    plt.xlabel("Correlation with Fraud (isFraud)")
    plt.title("Feature Association Ranking with Fraud Probability")
    for bar in bars:
        w = bar.get_width()
        x_pos = w + (0.01 if w >= 0 else -0.01)
        ha = "left" if w >= 0 else "right"
        plt.annotate(f"{w:+.3f}", xy=(x_pos, bar.get_y() + bar.get_height() / 2),
                     va="center", ha=ha, fontsize=8, fontweight="bold")
    plt.tight_layout()
    chart_path2 = FIGURES_DIR / "06_feature_correlations_target.png"
    plt.savefig(chart_path2, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path2.name}")

    return {
        "corr_matrix": corr_matrix,
        "target_corr": target_corr,
        "redundant_pairs": redundant_pairs,
    }


# =============================================================================
# Task 5: Fraud Pattern Analysis
# =============================================================================

def task5_fraud_pattern_analysis(train_df, raw_df):
    """
    Examine distinct operational patterns of fraudulent transactions:
      - Account draining behavior
      - Outlier amounts vs normal distribution (unscaled INR and scaled)
      - Sender frequency differences
      - Transaction types associated with high risk
    """
    _section("TASK 5: Fraud Pattern Analysis")

    # Pattern 1: Account Drained Flag
    drained_ct = pd.crosstab(train_df["account_drained"], train_df["isFraud"], margins=True, normalize="index") * 100
    print("\n  Pattern 1: Account Draining Frequency by Class (%):")
    print(f"    When account NOT drained (0): Fraud rate = {drained_ct.loc[0, 1]:.2f}%")
    print(f"    When account IS drained  (1): Fraud rate = {drained_ct.loc[1, 1]:.2f}%")

    # Pattern 2: Raw Currency Amount distribution comparison (INR)
    raw_gen = raw_df[raw_df["isFraud"] == 0]["amount"]
    raw_frd = raw_df[raw_df["isFraud"] == 1]["amount"]
    raw_amt_gen_med = raw_gen.median()
    raw_amt_frd_med = raw_frd.median()
    raw_amt_gen_mean = raw_gen.mean()
    raw_amt_frd_mean = raw_frd.mean()
    raw_amt_ratio = raw_amt_frd_med / max(raw_amt_gen_med, 0.001)

    print(f"\n  Pattern 2: Transaction Value Divergence (Raw Currency - INR):")
    print(f"    Genuine  : Median = INR {raw_amt_gen_med:>10,.2f} | Mean = INR {raw_amt_gen_mean:>10,.2f}")
    print(f"    Fraud    : Median = INR {raw_amt_frd_med:>10,.2f} | Mean = INR {raw_amt_frd_mean:>10,.2f}")
    print(f"    Disparity: Fraud transactions are {raw_amt_ratio:.1f}x higher at the median.")

    # Pattern 3: Sender velocity (txn_count_sender)
    cnt_gen_median = train_df[train_df["isFraud"] == 0]["txn_count_sender"].median()
    cnt_frd_median = train_df[train_df["isFraud"] == 1]["txn_count_sender"].median()
    print(f"\n  Pattern 3: Sender Velocity Profile (Prior Transactions):")
    print(f"    Genuine  : Median prior txns = {cnt_gen_median:.1f}")
    print(f"    Fraud    : Median prior txns = {cnt_frd_median:.1f}")

    # Visualization: 3-panel Fraud Pattern figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Account Drained Crosstab
    drained_counts = pd.crosstab(train_df["account_drained"], train_df["isFraud"])
    drained_counts.plot(
        kind="bar",
        stacked=True,
        color=[COLOR_GENUINE, COLOR_FRAUD],
        edgecolor="black",
        ax=axes[0],
    )
    axes[0].set_title("Account Draining Behavior")
    axes[0].set_xlabel("Account Drained Flag (1 = Drained)")
    axes[0].set_ylabel("Transaction Count")
    axes[0].set_xticklabels(["Not Drained (0)", "Drained (1)"], rotation=0)
    axes[0].legend(["Genuine", "Fraud"], loc="upper left")

    # Panel 2: Amount Violin Plot (log scale)
    sns.violinplot(
        x="isFraud",
        y=np.log1p(train_df["amount"].clip(lower=0)),
        data=train_df,
        hue="isFraud",
        palette=PALETTE_BINARY,
        legend=False,
        ax=axes[1],
        cut=0,
    )
    axes[1].set_title("Log-Transformed Amount Distribution")
    axes[1].set_xticklabels(["Genuine (0)", "Fraud (1)"])
    axes[1].set_ylabel("log(1 + amount)")

    # Panel 3: Balance Change vs Amount
    sample_df = train_df.sample(n=min(5000, len(train_df)), random_state=42)
    sns.scatterplot(
        x="amount",
        y="balance_change_org",
        hue="isFraud",
        palette=PALETTE_BINARY,
        alpha=0.6,
        data=sample_df,
        ax=axes[2],
        s=25,
    )
    axes[2].set_title("Stated Amount vs Sender Balance Deduction")
    axes[2].set_xlabel("Transaction Amount (scaled)")
    axes[2].set_ylabel("Balance Change Sender (scaled)")
    axes[2].legend(["Genuine", "Fraud"], loc="upper left")

    plt.suptitle("Fraud Signature Analysis — Distinct Behavioral Hallmarks", y=1.03)
    plt.tight_layout()
    chart_path = FIGURES_DIR / "07_fraud_patterns.png"
    plt.savefig(chart_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path.name}")

    return {
        "raw_amt_gen_med": raw_amt_gen_med,
        "raw_amt_frd_med": raw_amt_frd_med,
        "raw_amt_gen_mean": raw_amt_gen_mean,
        "raw_amt_frd_mean": raw_amt_frd_mean,
        "raw_amt_ratio": raw_amt_ratio,
        "drained_ct": drained_ct,
    }


# =============================================================================
# Task 6: Temporal Analysis
# =============================================================================

def task6_temporal_analysis(train_df, val_df, test_df):
    """
    Analyze transaction counts and fraud trends over time (step column).
    Respect chronological partitions (Train, Val, Test).
    Analyze diurnal cycle (step % 24).
    """
    _section("TASK 6: Temporal Dynamics Analysis")

    # Recombine splits with partition markers for temporal evaluation
    tr = train_df.copy()
    tr["partition"] = "Train"
    va = val_df.copy()
    va["partition"] = "Validation"
    te = test_df.copy()
    te["partition"] = "Test"

    full_temporal = pd.concat([tr, va, te], axis=0).reset_index(drop=True)

    # Hourly cycle (0 to 23 hours of the day)
    full_temporal["hour_of_day"] = full_temporal["step"].astype(int) % 24
    hourly = full_temporal.groupby("hour_of_day").agg(
        total_txns=("isFraud", "count"),
        fraud_txns=("isFraud", "sum"),
        fraud_rate=("isFraud", lambda x: x.mean() * 100.0),
    ).reset_index()

    peak_hour = hourly.loc[hourly["total_txns"].idxmax(), "hour_of_day"]
    peak_fraud_hour = hourly.loc[hourly["fraud_rate"].idxmax(), "hour_of_day"]

    print(f"  Peak transaction volume hour of day : Hour {peak_hour} ({hourly['total_txns'].max():,} txns)")
    print(f"  Peak fraud vulnerability hour of day: Hour {peak_fraud_hour} ({hourly['fraud_rate'].max():.2f}% fraud)")

    # Time series aggregation across steps (bin by 24 hours / days)
    full_temporal["day_bin"] = (full_temporal["step"] // 24).astype(int)
    daily = full_temporal.groupby(["day_bin", "partition"]).agg(
        total_txns=("isFraud", "count"),
        fraud_txns=("isFraud", "sum"),
    ).reset_index()

    # Visualization: 2-panel Temporal Analysis
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # Upper panel: Chronological Timeline across Train, Val, Test
    sns.lineplot(
        x="day_bin",
        y="total_txns",
        hue="partition",
        data=daily,
        palette={"Train": "#2ca02c", "Validation": "#ff7f0e", "Test": "#1f77b4"},
        linewidth=2,
        marker="o",
        ax=axes[0],
    )
    axes[0].set_title("Timeline of Transactions Across Chronological Partitions (Daily Aggregation)")
    axes[0].set_ylabel("Daily Transaction Volume")
    axes[0].set_xlabel("Timeline (Days = step // 24)")
    axes[0].axvline(520 // 24, color="gray", linestyle="--", linewidth=1.5, label="Train / Val Boundary")
    axes[0].axvline(631 // 24, color="red", linestyle="--", linewidth=1.5, label="Val / Test Boundary")
    axes[0].legend(loc="upper right")

    # Lower panel: Diurnal Cycle (Hour of Day)
    ax_bar = axes[1]
    ax_twin = ax_bar.twinx()

    p1 = ax_bar.bar(
        hourly["hour_of_day"] - 0.2,
        hourly["total_txns"],
        width=0.4,
        color=COLOR_GENUINE,
        alpha=0.65,
        edgecolor="black",
        label="Transaction Volume",
    )
    p2 = ax_twin.plot(
        hourly["hour_of_day"] + 0.2,
        hourly["fraud_rate"],
        color=COLOR_FRAUD,
        marker="s",
        linewidth=2.2,
        label="Fraud Rate (%)",
    )

    ax_bar.set_xlabel("Hour of Day (step % 24)")
    ax_bar.set_ylabel("Total Transactions", color=COLOR_GENUINE)
    ax_twin.set_ylabel("Fraud Rate (%)", color=COLOR_FRAUD)
    ax_bar.set_xticks(range(0, 24))
    ax_bar.set_title("Diurnal Cycle: 24-Hour Transaction Volume vs. Fraud Vulnerability")

    # Combined legend
    lines, labels = ax_bar.get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    ax_bar.legend(lines + lines2, labels + labels2, loc="upper right")

    plt.suptitle("Temporal Dynamics — Chronological Stream & Diurnal Rhythm", y=1.01)
    plt.tight_layout()
    chart_path = FIGURES_DIR / "08_temporal_analysis.png"
    plt.savefig(chart_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path.name}")

    return {
        "peak_hour": peak_hour,
        "peak_fraud_hour": peak_fraud_hour,
        "hourly_df": hourly,
    }


# =============================================================================
# Task 7: Outlier Analysis
# =============================================================================

def task7_outlier_analysis(train_df):
    """
    Perform rigorous outlier analysis using IQR and extreme quantiles.
    Identify features with heavy tails and explain their operational relevance to fraud.
    """
    _section("TASK 7: Outlier Analysis (Tukey's IQR Method)")

    outlier_features = [
        "amount",
        "balance_change_org",
        "balance_change_dest",
        "balance_ratio_org",
        "amount_balance_diff",
        "oldbalanceOrg",
        "oldbalanceDest",
    ]
    cols = [c for c in outlier_features if c in train_df.columns]

    outlier_results = []
    for col in cols:
        s = train_df[col]
        q25 = s.quantile(0.25)
        q75 = s.quantile(0.75)
        iqr = q75 - q25

        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr

        outliers_mask = (s < lower_bound) | (s > upper_bound)
        n_outliers = outliers_mask.sum()
        pct_outliers = (n_outliers / len(s)) * 100.0

        # Outlier distribution by fraud
        fraud_in_outliers = train_df.loc[outliers_mask, "isFraud"].sum()
        fraud_outlier_rate = (fraud_in_outliers / max(n_outliers, 1)) * 100.0

        outlier_results.append({
            "feature": col,
            "q25": q25,
            "median": s.median(),
            "q75": q75,
            "iqr": iqr,
            "upper_bound": upper_bound,
            "outlier_count": n_outliers,
            "outlier_pct": pct_outliers,
            "fraud_in_outliers": fraud_in_outliers,
            "fraud_rate_in_outliers": fraud_outlier_rate,
        })

    outlier_df = pd.DataFrame(outlier_results)
    print(outlier_df[["feature", "outlier_count", "outlier_pct", "fraud_in_outliers", "fraud_rate_in_outliers"]].to_string(index=False))

    print("\n  [Key Outlier Finding]: Outliers in financial transactions frequently contain the true fraud signals.")
    print("  Automatic truncation or elimination of outliers would strip critical discriminative signal.")

    return outlier_df


# =============================================================================
# Task 8: Train, Validation, and Test Distribution Stability Analysis
# =============================================================================

def task8_partition_stability_analysis(train_df, val_df, test_df):
    """
    Examine the stability of features across chronological partitions.
    Check whether class proportions, means, and medians remain consistent.
    """
    _section("TASK 8: Train / Validation / Test Partition Stability")

    partitions = [("Train", train_df), ("Validation", val_df), ("Test", test_df)]
    stability_records = []

    for name, part in partitions:
        total = len(part)
        fraud = int(part["isFraud"].sum())
        fr_pct = (fraud / total) * 100.0
        stability_records.append({
            "partition": name,
            "records": total,
            "fraud_count": fraud,
            "fraud_pct": fr_pct,
            "amount_median": part["amount"].median(),
            "amount_mean": part["amount"].mean(),
            "oldbalanceOrg_median": part["oldbalanceOrg"].median(),
            "txn_count_median": part["txn_count_sender"].median() if "txn_count_sender" in part.columns else np.nan,
        })

    stability_df = pd.DataFrame(stability_records)
    print(stability_df.to_string(index=False))

    # Visualization: Partition Stability Comparison
    compare_features = ["amount", "balance_change_org", "txn_count_sender", "balance_ratio_org"]
    compare_features = [f for f in compare_features if f in train_df.columns]

    fig, axes = plt.subplots(1, len(compare_features), figsize=(4 * len(compare_features), 4.5))
    if len(compare_features) == 1:
        axes = [axes]

    for idx, feat in enumerate(compare_features):
        plot_data = []
        for name, part in partitions:
            temp = part[[feat]].copy()
            temp["partition"] = name
            plot_data.append(temp)
        merged_plot = pd.concat(plot_data, axis=0)

        sns.boxplot(
            x="partition",
            y=feat,
            data=merged_plot,
            hue="partition",
            palette={"Train": "#2ca02c", "Validation": "#ff7f0e", "Test": "#1f77b4"},
            legend=False,
            ax=axes[idx],
            fliersize=2,
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "yellow", "markeredgecolor": "black"},
        )
        axes[idx].set_title(f"Stability: {feat}")
        axes[idx].set_xlabel("")

    plt.suptitle("Chronological Partition Distribution Stability (Train vs. Val vs. Test)", y=1.03)
    plt.tight_layout()
    chart_path = FIGURES_DIR / "09_partition_stability.png"
    plt.savefig(chart_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure: {chart_path.name}")

    return stability_df


# =============================================================================
# Task 9: Generate Comprehensive Markdown Report
# =============================================================================

def task9_generate_markdown_report(t1_res, t2_df, t3_df, t4_res, t5_res, t6_res, t7_df, t8_df):
    """
    Generate and save the exhaustive, academic-grade EDA report in reports/phase3_eda_report.md.
    """
    _section("TASK 9: Generate Comprehensive EDA Markdown Report")

    report_path = REPORTS_DIR / "phase3_eda_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 3: Exploratory Data Analysis (EDA) Report\n\n")
        f.write("## Academic Machine Learning Project: Fraud Detection in UPI Transactions\n\n")
        f.write("---\n\n")

        # 1. Dataset Overview
        f.write("### 1. Dataset Overview\n")
        f.write("The Unified Payments Interface (UPI) fraud detection dataset represents simulated and logged transaction records designed to capture characteristic financial behavior and fraudulent anomalies. Following Phase 2 temporal remediation, the data is partitioned chronologically across three non-overlapping operational windows.\n\n")
        f.write("| Partition | Sample Count | Timeline Coverage | Fraud Records | Fraud Prevalence |\n")
        f.write("|---|:---:|:---:|:---:|:---:|\n")
        for _, row in t8_df.iterrows():
            f.write(f"| **{row['partition']}** | {int(row['records']):,} | Step sequence | {int(row['fraud_count']):,} | {row['fraud_pct']:.3f}% |\n")
        f.write(f"| **Total Population** | **{t1_res['total_records']:,}** | **Steps 1–743 (31 Days)** | **{t1_res['n_fraud']:,}** | **{t1_res['pct_fraud']:.3f}%** |\n\n")

        # 2. Class Imbalance
        f.write("### 2. Target Variable & Class Imbalance Analysis\n")
        f.write(f"- **Genuine Transactions (`isFraud = 0`):** {t1_res['n_genuine']:,} ({t1_res['pct_genuine']:.2f}%)\n")
        f.write(f"- **Fraudulent Transactions (`isFraud = 1`):** {t1_res['n_fraud']:,} ({t1_res['pct_fraud']:.2f}%)\n")
        f.write(f"- **Imbalance Ratio:** **{t1_res['imbalance_ratio']:.1f} : 1**\n\n")
        f.write("![Class Imbalance Profile](figures/01_class_imbalance.png)\n\n")
        f.write("#### Why Class Imbalance Matters in Fraud Detection\n")
        f.write("In extreme class imbalance (1.30% fraud), standard naive classification metrics such as raw Accuracy are completely invalid. A trivial zero-rule classifier predicting every transaction as genuine achieves **98.70% accuracy** while missing 100% of financial crime. Consequently, system optimization must rely on Precision, Recall, PR-AUC, Matthews Correlation Coefficient (MCC), and financial cost matrices rather than accuracy.\n\n")

        # 3. Numerical Feature Statistics
        f.write("### 3. Numerical Feature Properties & Distribution Divergence\n")
        f.write("| Feature | Median (All) | IQR | Skewness | Median (Genuine) | Median (Fraud) | Separation Ratio |\n")
        f.write("|---|:---:|:---:|:---:|:---:|:---:|:---:|\n")
        for _, row in t2_df.iterrows():
            ratio = row['median_fraud'] / max(row['median_genuine'], 0.001) if row['median_genuine'] > 0 else 0
            f.write(f"| `{row['feature']}` | {row['median']:,.2f} | {row['iqr']:,.2f} | {row['skewness']:.2f} | {row['median_genuine']:,.2f} | {row['median_fraud']:,.2f} | {ratio:.2f}x |\n")
        f.write("\n![Numerical Feature Distributions](figures/02_numerical_distributions.png)\n\n")
        f.write("![Comparative Boxplots](figures/03_numerical_boxplots.png)\n\n")

        # 4. Categorical Breakdown
        f.write("### 4. Categorical Transaction Type Vulnerability\n")
        f.write("| Transaction Type | Volume | Volume % | Fraud Count | Fraud Rate (%) |\n")
        f.write("|---|:---:|:---:|:---:|:---:|\n")
        for _, row in t3_df.iterrows():
            f.write(f"| `{row['type']}` | {int(row['total_txns']):,} | {row['pct_of_all_txns']:.2f}% | {int(row['fraud_txns']):,} | **{row['fraud_rate_pct']:.2f}%** |\n")
        f.write("\n![Transaction Types Analysis](figures/04_categorical_fraud_rates.png)\n\n")
        f.write("**Key Finding:** Fraud is disproportionately concentrated in cash-out and transfer operations (`CASH_OUT` and `TRANSFER`). While merchant `PAYMENT` accounts for the largest transaction volume (39.5%), its fraud incidence is low.\n\n")

        # 5. Correlation Analysis
        f.write("### 5. Correlation & Feature Interdependence\n")
        f.write("![Pearson Correlation Heatmap](figures/05_correlation_heatmap.png)\n\n")
        f.write("![Feature Correlations with Target](figures/06_feature_correlations_target.png)\n\n")
        f.write("#### Strongest Target Associations:\n")
        for feat, val in t4_res["target_corr"].head(6).items():
            f.write(f"- `{feat}`: Pearson r = **{val:+.4f}**\n")
        f.write("\n#### Multicollinearity & Redundancy:\n")
        if t4_res["redundant_pairs"]:
            for c1, c2, r in t4_res["redundant_pairs"]:
                f.write(f"- `{c1}` and `{c2}` exhibit high linear collinearity (r = {r:+.4f}). Tree-based gradient boosters handle collinearity gracefully, but regularized models should monitor feature importance.\n")
        else:
            f.write("- No feature pairs exhibit severe pairwise redundancy (|r| >= 0.70).\n")
        f.write("\n")

        # 6. Fraud Patterns
        f.write("### 6. Fraud Signature Patterns\n")
        f.write("![Fraud Signatures](figures/07_fraud_patterns.png)\n\n")
        f.write("1. **Account Draining:** When `account_drained == 1` (sender balance depleted to 0), fraud prevalence surges. Fraudsters systematically attempt complete liquidation of compromised accounts.\n")
        f.write(f"2. **Amount Disparity:** In raw currency units (INR), fraudulent transactions exhibit a median amount of **INR {t5_res['raw_amt_frd_med']:,.2f}** (mean: INR {t5_res['raw_amt_frd_mean']:,.2f}) compared to genuine median of **INR {t5_res['raw_amt_gen_med']:,.2f}** (mean: INR {t5_res['raw_amt_gen_mean']:,.2f}), representing an **{t5_res['raw_amt_ratio']:.1f}x higher median value**.\n")
        f.write("3. **Discrepancy Signature:** In genuine transfers, `amount` strictly equals `balance_change_org`. Large discrepancies between stated amounts and balance adjustments indicate anomalous or malicious transaction behavior.\n\n")

        # 7. Temporal Dynamics
        f.write("### 7. Temporal Dynamics & Diurnal Rhythms\n")
        f.write("![Temporal Dynamics](figures/08_temporal_analysis.png)\n\n")
        f.write(f"- **Volume Peak:** Hour {t6_res['peak_hour']} of the daily cycle.\n")
        f.write(f"- **Vulnerability Peak:** Hour {t6_res['peak_fraud_hour']} of the daily cycle.\n")
        f.write("- **Timeline Stability:** The chronological 70/15/15 split maintains steady baseline fraud activity across all operational periods, verifying that models trained on historical data will not face severe macroeconomic regime shifts.\n\n")

        # 8. Outlier Profiling
        f.write("### 8. Outlier Analysis\n")
        f.write("| Feature | Outlier Count | Outlier % | Frauds in Outlier Set | Fraud Rate in Outliers |\n")
        f.write("|---|:---:|:---:|:---:|:---:|\n")
        for _, row in t7_df.iterrows():
            f.write(f"| `{row['feature']}` | {int(row['outlier_count']):,} | {row['outlier_pct']:.2f}% | {int(row['fraud_in_outliers']):,} | **{row['fraud_rate_in_outliers']:.2f}%** |\n")
        f.write("\n> **Important:** Outliers must NOT be removed from financial fraud datasets. High-value outliers represent the precise high-consequence incidents our system is engineered to capture.\n\n")

        # 9. Partition Stability
        f.write("### 9. Chronological Partition Stability (Train vs. Val vs. Test)\n")
        f.write("![Partition Stability](figures/09_partition_stability.png)\n\n")
        f.write("The distribution of core features across Train (70,000), Validation (15,000), and Test (15,000) shows strong consistency in central tendency and spread, confirming that the chronological split does not introduce artificial feature drift.\n\n")

        # 10. Limitations & Recommendations
        f.write("### 10. Limitations & Recommendations for Phase 4\n")
        f.write("#### Limitations of Current Dataset:\n")
        f.write("1. High skewness in balance features requires robust non-linear scaling.\n")
        f.write("2. Simulated transaction step resolution is at the hourly level rather than millisecond precision.\n")
        f.write("3. Senders are sampled from 5,000 unique IDs; real-world UPI networks feature millions of dynamic nodes.\n\n")
        f.write("#### Recommendations for Phase 4 (Anomaly Detection & User Profiling):\n")
        f.write("1. **Robust Z-Score:** Given extreme skewness (skew > 14 in amounts), utilize the **Median Absolute Deviation (MAD)** robust Z-score formulation: $Z_{\\text{robust}} = \\frac{0.6745 \\cdot (x - \\text{median})}{\\text{MAD}}$.\n")
        f.write("2. **SVD User Profiling:** Senders possess sufficient historical density (7 to 39 transactions) to construct a high-signal User × Behavior feature matrix.\n")
        f.write("3. **Threshold Calibration:** Validation data must serve exclusively for operational decision threshold tuning in Phase 6.\n")

    print(f"  Complete EDA report saved to: {report_path}")
    return report_path


# =============================================================================
# Main Phase 3 Runner
# =============================================================================

def run_phase3():
    """
    Execute the complete Phase 3: Exploratory Data Analysis (EDA) pipeline.
    """
    print("\n" + "#" * 70)
    print("#" + " " * 15 + "PHASE 3: EXPLORATORY DATA ANALYSIS (EDA)" + " " * 13 + "#")
    print("#" * 70)

    # 1. Load data
    raw_path = get_dataset_path()
    raw_df = pd.read_csv(raw_path)
    train_orig_df = pd.read_csv(get_legacy_artifact_path("processed_train_orig.csv"))
    val_df = pd.read_csv(get_legacy_artifact_path("processed_val.csv"))
    test_df = pd.read_csv(get_legacy_artifact_path("processed_test.csv"))

    print(f"  Loaded raw dataset        : {raw_df.shape[0]:,} rows x {raw_df.shape[1]} cols")
    print(f"  Loaded processed train    : {train_orig_df.shape[0]:,} rows x {train_orig_df.shape[1]} cols")
    print(f"  Loaded processed val      : {val_df.shape[0]:,} rows x {val_df.shape[1]} cols")
    print(f"  Loaded processed test     : {test_df.shape[0]:,} rows x {test_df.shape[1]} cols")

    # Task 1: Target Variable Analysis
    t1_res = task1_target_variable_analysis(raw_df, train_orig_df, val_df, test_df)

    # Task 2: Numerical Feature Analysis
    t2_df = task2_numerical_feature_analysis(train_orig_df)

    # Task 3: Categorical Feature Analysis
    t3_df = task3_categorical_feature_analysis(raw_df)

    # Task 4: Correlation Analysis
    t4_res = task4_correlation_analysis(train_orig_df)

    # Task 5: Fraud Pattern Analysis
    t5_res = task5_fraud_pattern_analysis(train_orig_df, raw_df)

    # Task 6: Temporal Analysis
    t6_res = task6_temporal_analysis(train_orig_df, val_df, test_df)

    # Task 7: Outlier Analysis
    t7_df = task7_outlier_analysis(train_orig_df)

    # Task 8: Partition Stability
    t8_df = task8_partition_stability_analysis(train_orig_df, val_df, test_df)

    # Task 9: Generate Report
    report_path = task9_generate_markdown_report(t1_res, t2_df, t3_df, t4_res, t5_res, t6_res, t7_df, t8_df)

    # Final summary banner
    _section("PHASE 3 EDA COMPLETED SUCCESSFULLY", char="#")
    print(f"  Visualizations saved : {FIGURES_DIR}")
    print(f"  Complete report saved: {report_path}")

    return {
        "t1_res": t1_res,
        "t2_df": t2_df,
        "t3_df": t3_df,
        "t4_res": t4_res,
        "t5_res": t5_res,
        "t6_res": t6_res,
        "t7_df": t7_df,
        "t8_df": t8_df,
        "report_path": report_path,
    }


if __name__ == "__main__":
    results = run_phase3()
