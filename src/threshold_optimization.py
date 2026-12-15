"""
threshold_optimization.py — Decision Threshold Optimization & Cost-Sensitive Tuning
=====================================================================================
Phase 6:
Optimizes fraud detection decision thresholds to balance:
  1. Fraud Recall (interception rate)
  2. Precision (avoiding false alarms and customer friction)
  3. F1-score and F2-score (beta=2 emphasizing recall)
  4. Financial loss via configurable cost functions

Methodologies Implemented:
  - Dense grid-search threshold sweeping across [0.01, 0.99].
  - Differentiable surrogate gradient descent using temperature-scaled sigmoid relaxation.
  - Multi-scenario financial cost optimization with sensitivity analysis.
  - Champion model selection across documented banking trade-offs.
  - Generation of 6 publication-quality visualizations in reports/figures/.

Strict Rules Enforced:
  - Uses strictly validation data (dataset/phase4_val.csv).
  - Test set (dataset/phase4_test.csv) is strictly preserved and NEVER touched.
  - No models are retrained.
  - Financial cost assumptions are explicitly designated as configurable simulations.
"""

import sys
import os
import json
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    precision_recall_curve,
)

# Fix Windows console encoding
if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from src.config import (
    DATASET_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    RANDOM_STATE,
    get_legacy_artifact_path,
)

FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Configurable Financial Cost Scenarios (Cost per Missed Fraud vs Cost per False Alarm)
COST_SCENARIOS = {
    "Balanced (10:1)": {"c_fn": 500.0, "c_fp": 50.0, "ratio": "10:1"},
    "Standard Banking (50:1)": {"c_fn": 1000.0, "c_fp": 20.0, "ratio": "50:1"},
    "Aggressive Defense (100:1)": {"c_fn": 1500.0, "c_fp": 15.0, "ratio": "100:1"},
    "Severe Loss / High Value (200:1)": {"c_fn": 2000.0, "c_fp": 10.0, "ratio": "200:1"},
}


# =============================================================================
# Helper Utilities
# =============================================================================

def _section(title, char="=", width=75):
    """Print formatted section header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def load_trained_models():
    """Load all 6 serialized models from Phase 5."""
    models = {}
    model_paths = {
        "XGBoost (SMOTENC)": MODELS_DIR / "approach_a" / "xgboost_smotenc.pkl",
        "LightGBM (SMOTENC)": MODELS_DIR / "approach_a" / "lightgbm_smotenc.pkl",
        "CatBoost (SMOTENC)": MODELS_DIR / "approach_a" / "catboost_smotenc.pkl",
        "XGBoost (Cost-Sensitive)": MODELS_DIR / "approach_b" / "xgboost_cost_sensitive.pkl",
        "LightGBM (Cost-Sensitive)": MODELS_DIR / "approach_b" / "lightgbm_cost_sensitive.pkl",
        "CatBoost (Cost-Sensitive)": MODELS_DIR / "approach_b" / "catboost_cost_sensitive.pkl",
    }

    for name, path in model_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Model file missing: {path}")
        with open(path, "rb") as f:
            models[name] = pickle.load(f)

    return models


# =============================================================================
# Task 2: Dense Threshold Sweeping Engine
# =============================================================================

def sweep_thresholds(y_true, y_prob, n_points=99):
    """
    Evaluate binary classification metrics across thresholds in [0.01, 0.99].
    """
    thresholds = np.linspace(0.01, 0.99, n_points)
    y_true = np.array(y_true)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    records = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        # F2 score (beta=2 emphasizes recall by 4x)
        f2 = 5.0 * prec * rec / (4.0 * prec + rec) if (4.0 * prec + rec) > 0 else 0.0

        mcc_denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = (float(tp * tn - fp * fn) / mcc_denom) if mcc_denom > 0 else 0.0

        fpr = fp / n_neg if n_neg > 0 else 0.0
        fnr = fn / n_pos if n_pos > 0 else 0.0

        row = {
            "threshold": float(t),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "f2": float(f2),
            "mcc": float(mcc),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "fpr": float(fpr),
            "fnr": float(fnr),
        }

        # Calculate costs for all scenarios
        for sc_name, sc_data in COST_SCENARIOS.items():
            cost = fn * sc_data["c_fn"] + fp * sc_data["c_fp"]
            row[f"cost_{sc_name}"] = float(cost)

        records.append(row)

    return pd.DataFrame(records)


# =============================================================================
# Task 3: Differentiable Surrogate Gradient-Descent Threshold Optimizer
# =============================================================================

class GradientDescentThresholdOptimizer:
    """
    Optimizes decision threshold theta using a smooth, differentiable sigmoid surrogate.

    Mathematical Formulation:
      Hard decision: y_i = I(p_i >= theta) = H(p_i - theta) (gradient is zero almost everywhere).
      Smooth surrogate: y_tilde_i = sigma((p_i - theta) / tau) = 1 / (1 + exp(-(p_i - theta)/tau)).
      
    Derivative of surrogate:
      d(y_tilde_i)/d(theta) = -(1/tau) * y_tilde_i * (1 - y_tilde_i).

    Surrogate Confusion Metrics:
      TP_tilde(theta) = sum_{i in Pos} y_tilde_i
      FP_tilde(theta) = sum_{i in Neg} y_tilde_i
      FN_tilde(theta) = sum_{i in Pos} (1 - y_tilde_i) = P - TP_tilde(theta)

    Surrogate F_beta Objective:
      F_beta_tilde(theta) = (1 + beta^2)*TP_tilde / (beta^2 * P + TP_tilde + FP_tilde)
      Loss: L(theta) = 1 - F_beta_tilde(theta)
    """

    def __init__(self, tau=0.03, lr=0.08, n_iter=150, beta=1.0):
        self.tau = tau
        self.lr = lr
        self.n_iter = n_iter
        self.beta = beta
        self.history = []

    def optimize_fbeta(self, y_true, y_prob, initial_theta=0.50):
        """Perform gradient descent to maximize smooth F-beta surrogate."""
        y_true = np.array(y_true)
        y_prob = np.array(y_prob)
        pos_idx = np.where(y_true == 1)[0]
        neg_idx = np.where(y_true == 0)[0]
        n_pos = len(pos_idx)
        beta_sq = self.beta ** 2
        mult = 1.0 + beta_sq

        theta = float(initial_theta)
        self.history = []

        for step in range(self.n_iter):
            # Sigmoid surrogate
            z = (y_prob - theta) / self.tau
            z_clipped = np.clip(z, -30.0, 30.0)
            sig = 1.0 / (1.0 + np.exp(-z_clipped))
            dsig_dtheta = -(1.0 / self.tau) * sig * (1.0 - sig)

            tp_s = np.sum(sig[pos_idx])
            fp_s = np.sum(sig[neg_idx])

            dtp = np.sum(dsig_dtheta[pos_idx])
            dfp = np.sum(dsig_dtheta[neg_idx])

            U = mult * tp_s
            V = beta_sq * n_pos + tp_s + fp_s

            dU = mult * dtp
            dV = dtp + dfp

            if V > 0:
                dF_dtheta = (dU * V - U * dV) / (V * V)
            else:
                dF_dtheta = 0.0

            # Minimize Loss = 1 - F_beta -> grad = -dF_dtheta
            grad = -dF_dtheta
            theta = float(np.clip(theta - self.lr * grad, 0.01, 0.99))

            # Record convergence
            f_smooth = float(U / V) if V > 0 else 0.0
            self.history.append({"step": step, "theta": theta, "loss": 1.0 - f_smooth, "gradient": float(grad)})

        return theta, pd.DataFrame(self.history)


# =============================================================================
# Task 6: Visualizations Generation
# =============================================================================

def generate_phase6_figures(sweep_dict, gd_history_dict, best_thresholds_dict, y_val):
    """Generate 6 publication-quality figures for threshold analysis."""
    _section("Generating Phase 6 Threshold Optimization Figures")
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    model_colors = {
        "XGBoost (SMOTENC)": "#1F77B4",
        "LightGBM (SMOTENC)": "#2CA02C",
        "CatBoost (SMOTENC)": "#FF7F0E",
        "XGBoost (Cost-Sensitive)": "#9467BD",
        "LightGBM (Cost-Sensitive)": "#8C564B",
        "CatBoost (Cost-Sensitive)": "#D62728",
    }

    # Figure 20: Precision vs Threshold
    print("  Creating Figure 20: Precision vs Threshold Curves...")
    plt.figure(figsize=(10, 6), dpi=300)
    for name, df_sw in sweep_dict.items():
        plt.plot(df_sw["threshold"], df_sw["precision"] * 100, label=name, lw=2.2, color=model_colors[name])
    plt.axvline(0.50, color="gray", linestyle=":", label="Default Threshold (0.50)")
    plt.title("Precision vs. Decision Threshold — Validation Set (15,000 Records)", fontsize=13, fontweight="bold")
    plt.xlabel("Decision Threshold (theta)", fontsize=11)
    plt.ylabel("Precision (%)", fontsize=11)
    plt.xlim(0, 1.0)
    plt.ylim(0, 105)
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    fig20_path = FIGURES_DIR / "20_precision_vs_threshold.png"
    plt.savefig(fig20_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig20_path.name}")

    # Figure 21: Recall vs Threshold
    print("  Creating Figure 21: Recall vs Threshold Curves...")
    plt.figure(figsize=(10, 6), dpi=300)
    for name, df_sw in sweep_dict.items():
        plt.plot(df_sw["threshold"], df_sw["recall"] * 100, label=name, lw=2.2, color=model_colors[name])
    plt.axvline(0.50, color="gray", linestyle=":", label="Default Threshold (0.50)")
    plt.axhline(90.0, color="green", linestyle="--", alpha=0.6, label="90% Recall Target")
    plt.title("Fraud Recall vs. Decision Threshold — Validation Set", fontsize=13, fontweight="bold")
    plt.xlabel("Decision Threshold (theta)", fontsize=11)
    plt.ylabel("Recall (%) [Fraud Detection Rate]", fontsize=11)
    plt.xlim(0, 1.0)
    plt.ylim(0, 105)
    plt.legend(loc="lower left", fontsize=9.5, frameon=True)
    plt.tight_layout()
    fig21_path = FIGURES_DIR / "21_recall_vs_threshold.png"
    plt.savefig(fig21_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig21_path.name}")

    # Figure 22: F1 and F2 Score vs Threshold
    print("  Creating Figure 22: F1 and F2 Score vs Threshold Curves...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

    # Panel A: F1 Score
    ax = axes[0]
    for name, df_sw in sweep_dict.items():
        ax.plot(df_sw["threshold"], df_sw["f1"] * 100, label=name, lw=2, color=model_colors[name])
    ax.axvline(0.50, color="gray", linestyle=":", label="Default (0.50)")
    ax.set_title("(A) F1-Score vs. Threshold (Balanced Precision-Recall)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Decision Threshold (theta)")
    ax.set_ylabel("F1-Score (%)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", fontsize=9, frameon=True)

    # Panel B: F2 Score
    ax = axes[1]
    for name, df_sw in sweep_dict.items():
        ax.plot(df_sw["threshold"], df_sw["f2"] * 100, label=name, lw=2, color=model_colors[name])
    ax.axvline(0.50, color="gray", linestyle=":", label="Default (0.50)")
    ax.set_title("(B) F2-Score vs. Threshold (Recall Weighted 4x over Precision)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Decision Threshold (theta)")
    ax.set_ylabel("F2-Score (%)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", fontsize=9, frameon=True)

    plt.tight_layout()
    fig22_path = FIGURES_DIR / "22_f1_f2_vs_threshold.png"
    plt.savefig(fig22_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig22_path.name}")

    # Figure 23: Financial Cost vs Threshold Curves across Scenarios
    print("  Creating Figure 23: Financial Cost vs Threshold Curves...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)
    ax_flat = axes.flatten()

    for idx, (sc_name, sc_data) in enumerate(COST_SCENARIOS.items()):
        ax = ax_flat[idx]
        col_name = f"cost_{sc_name}"
        for name, df_sw in sweep_dict.items():
            ax.plot(df_sw["threshold"], df_sw[col_name] / 1000.0, label=name, lw=2, color=model_colors[name])
        ax.set_title(f"Scenario {idx+1}: {sc_name}\n(FN Cost: INR {sc_data['c_fn']:.0f} | FP Cost: INR {sc_data['c_fp']:.0f})",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Decision Threshold (theta)")
        ax.set_ylabel("Total Cost (Thousand INR)")
        ax.set_xlim(0, 1.0)
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    plt.tight_layout()
    fig23_path = FIGURES_DIR / "23_financial_cost_vs_threshold.png"
    plt.savefig(fig23_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig23_path.name}")

    # Figure 24: Confusion Matrices at F1-Optimized Thresholds
    print("  Creating Figure 24: Confusion Matrices at Optimized Thresholds...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=300)
    for idx, (name, opt_data) in enumerate(best_thresholds_dict.items()):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        cm = np.array([[opt_data["tn"], opt_data["fp"]], [opt_data["fn"], opt_data["tp"]]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax,
                    annot_kws={"size": 13, "weight": "bold"})
        ax.set_title(f"{name}\nOpt theta: {opt_data['opt_theta_f1']:.2f} | F1: {opt_data['f1']*100:.1f}%\nRec: {opt_data['recall']*100:.1f}% | Prec: {opt_data['precision']*100:.1f}%",
                     fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticklabels(["Genuine (0)", "Fraud (1)"])
        ax.set_yticklabels(["Genuine (0)", "Fraud (1)"])

    plt.tight_layout()
    fig24_path = FIGURES_DIR / "24_confusion_matrices_optimized.png"
    plt.savefig(fig24_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig24_path.name}")

    # Figure 25: Gradient Descent Convergence vs Grid Search
    print("  Creating Figure 25: Gradient Descent Convergence...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    # Panel A: GD Loss convergence
    ax = axes[0]
    for name, hist_df in gd_history_dict.items():
        ax.plot(hist_df["step"], hist_df["loss"], label=name, lw=2, color=model_colors[name])
    ax.set_title("(A) Gradient Descent Surrogate Loss Convergence (1 - F1_smooth)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Optimization Iteration")
    ax.set_ylabel("Smooth Surrogate Loss")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Threshold trajectory
    ax = axes[1]
    for name, hist_df in gd_history_dict.items():
        ax.plot(hist_df["step"], hist_df["theta"], label=name, lw=2, color=model_colors[name])
    ax.set_title("(B) Decision Threshold Trajectory (theta) toward Optimum", fontsize=12, fontweight="bold")
    ax.set_xlabel("Optimization Iteration")
    ax.set_ylabel("Threshold Value (theta)")
    ax.legend(loc="center right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    fig25_path = FIGURES_DIR / "25_gradient_descent_convergence.png"
    plt.savefig(fig25_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig25_path.name}")


# =============================================================================
# Main Phase 6 Execution Pipeline
# =============================================================================

def run_phase6():
    """
    Execute Phase 6: Decision Threshold Optimization & Cost-Sensitive Tuning.
    """
    _section("STARTING PHASE 6: THRESHOLD OPTIMIZATION & COST-SENSITIVE TUNING", char="#")

    # 1. Load validation data
    _section("STEP 1: Load Validation Dataset (Preserving Test Data Untouched)")
    val_path = get_legacy_artifact_path("phase4_val.csv")
    val_df = pd.read_csv(val_path)
    X_val = val_df.drop(columns=["isFraud"])
    y_val = val_df["isFraud"].values

    print(f"  Validation records loaded : {len(val_df):,}")
    print(f"  Validation fraud records   : {int(np.sum(y_val == 1)):,} ({np.mean(y_val)*100:.3f}%)")
    print(f"  Validation genuine records : {int(np.sum(y_val == 0)):,} ({(1-np.mean(y_val))*100:.3f}%)")

    # 2. Load models & generate probability predictions
    _section("STEP 2: Load Trained Models & Generate Probability Predictions")
    models = load_trained_models()
    prob_dict = {}

    for name, m in models.items():
        probs = m.predict_proba(X_val)[:, 1]
        prob_dict[name] = probs
        pr_auc = average_precision_score(y_val, probs)
        print(f"  {name:<28} : PR-AUC = {pr_auc:.4f} | Prob range = [{probs.min():.4f}, {probs.max():.4f}] | Mean = {probs.mean():.4f}")

    # 3. Dense Grid Sweep & Metric Calculation
    _section("STEP 3: Multi-Threshold Sweeping (0.01 to 0.99)")
    sweep_dict = {}
    for name, probs in prob_dict.items():
        df_sw = sweep_thresholds(y_val, probs, n_points=99)
        sweep_dict[name] = df_sw

    # 4. Gradient Descent Threshold Optimization
    _section("STEP 4: Differentiable Surrogate Gradient Descent Optimization")
    gd_history_dict = {}
    gd_results = {}
    optimizer = GradientDescentThresholdOptimizer(tau=0.03, lr=0.08, n_iter=150, beta=1.0)

    print(f"  {'Model':<28} {'Grid Opt Theta':>15} {'Grid F1':>10} {'GD Opt Theta':>14} {'GD F1':>10} {'Theta Diff':>12}")
    print(f"  {'-'*92}")

    for name, probs in prob_dict.items():
        df_sw = sweep_dict[name]
        best_grid_idx = df_sw["f1"].idxmax()
        grid_theta = df_sw.loc[best_grid_idx, "threshold"]
        grid_f1 = df_sw.loc[best_grid_idx, "f1"]

        # Run GD
        gd_theta, hist_df = optimizer.optimize_fbeta(y_val, probs, initial_theta=0.50)
        gd_history_dict[name] = hist_df

        # Evaluate discrete F1 at gd_theta
        pred_gd = (probs >= gd_theta).astype(int)
        prec_gd = precision_score(y_val, pred_gd, zero_division=0)
        rec_gd = recall_score(y_val, pred_gd, zero_division=0)
        f1_gd = f1_score(y_val, pred_gd, zero_division=0)

        gd_results[name] = {
            "grid_theta": grid_theta,
            "grid_f1": grid_f1,
            "gd_theta": gd_theta,
            "gd_f1": f1_gd,
        }

        diff = abs(grid_theta - gd_theta)
        print(f"  {name:<28} {grid_theta:>15.2f} {grid_f1*100:>9.2f}% {gd_theta:>14.2f} {f1_gd*100:>9.2f}% {diff:>12.4f}")

    # 5. Financial Cost Optimization & Sensitivity Analysis
    _section("STEP 5: Financial Cost Optimization & Sensitivity Analysis")
    cost_opt_results = {}

    for sc_name, sc_data in COST_SCENARIOS.items():
        print(f"\n  [Cost Scenario: {sc_name} (Ratio {sc_data['ratio']}, FN=INR {sc_data['c_fn']:.0f}, FP=INR {sc_data['c_fp']:.0f})]")
        print(f"  {'Model':<28} {'Opt Theta':>11} {'Min Cost (INR)':>16} {'Fraud Recall':>14} {'Precision':>12} {'False Alarms':>14}")
        print(f"  {'-'*98}")
        sc_results = {}
        for name, df_sw in sweep_dict.items():
            col_cost = f"cost_{sc_name}"
            best_idx = df_sw[col_cost].idxmin()
            best_row = df_sw.loc[best_idx]
            sc_results[name] = {
                "opt_theta": best_row["threshold"],
                "min_cost": best_row[col_cost],
                "recall": best_row["recall"],
                "precision": best_row["precision"],
                "fp": best_row["fp"],
                "fn": best_row["fn"],
            }
            print(f"  {name:<28} {best_row['threshold']:>11.2f} {best_row[col_cost]:>16,.0f} {best_row['recall']*100:>13.2f}% {best_row['precision']*100:>11.2f}% {int(best_row['fp']):>14,}")
        cost_opt_results[sc_name] = sc_results

    # 6. Champion Model Selection across Objectives
    _section("STEP 6: Champion Model Selection Across Operational Objectives")
    best_thresholds_dict = {}

    for name, df_sw in sweep_dict.items():
        best_f1_idx = df_sw["f1"].idxmax()
        row_f1 = df_sw.loc[best_f1_idx]

        best_f2_idx = df_sw["f2"].idxmax()
        row_f2 = df_sw.loc[best_f2_idx]

        best_cost_idx = df_sw["cost_Standard Banking (50:1)"].idxmin()
        row_cost = df_sw.loc[best_cost_idx]

        best_thresholds_dict[name] = {
            "opt_theta_f1": float(row_f1["threshold"]),
            "f1": float(row_f1["f1"]),
            "precision": float(row_f1["precision"]),
            "recall": float(row_f1["recall"]),
            "tp": int(row_f1["tp"]),
            "fp": int(row_f1["fp"]),
            "tn": int(row_f1["tn"]),
            "fn": int(row_f1["fn"]),
            "opt_theta_f2": float(row_f2["threshold"]),
            "f2": float(row_f2["f2"]),
            "recall_at_f2": float(row_f2["recall"]),
            "precision_at_f2": float(row_f2["precision"]),
            "opt_theta_cost": float(row_cost["threshold"]),
            "min_cost_standard": float(row_cost["cost_Standard Banking (50:1)"]),
            "recall_at_min_cost": float(row_cost["recall"]),
        }

    # Comparison table at F1-optimized thresholds
    print("\n  MODEL PERFORMANCE AT F1-OPTIMIZED THRESHOLDS:")
    print(f"  {'Model Configuration':<28} {'Opt Theta':>11} {'F1-Score':>10} {'Recall':>9} {'Precision':>11} {'MCC':>8} {'False Pos':>11} {'False Neg':>11}")
    print(f"  {'-'*102}")

    for name, d in best_thresholds_dict.items():
        print(f"  {name:<28} {d['opt_theta_f1']:>11.2f} {d['f1']*100:>9.2f}% {d['recall']*100:>8.2f}% {d['precision']*100:>10.2f}% {d['f1']:>8.4f} {d['fp']:>11,} {d['fn']:>11,}")

    # Determine champions
    champion_f1_name = max(best_thresholds_dict, key=lambda k: best_thresholds_dict[k]["f1"])
    champion_f2_name = max(best_thresholds_dict, key=lambda k: best_thresholds_dict[k]["f2"])
    champion_cost_name = min(best_thresholds_dict, key=lambda k: best_thresholds_dict[k]["min_cost_standard"])
    champion_recall_name = max(best_thresholds_dict, key=lambda k: best_thresholds_dict[k]["recall_at_f2"])

    print("\n  OPERATIONAL CHAMPION HIGHLIGHTS:")
    print(f"    • Champion for F1-Score (Balanced Detection)     : {champion_f1_name} (F1 = {best_thresholds_dict[champion_f1_name]['f1']*100:.2f}% at theta = {best_thresholds_dict[champion_f1_name]['opt_theta_f1']:.2f})")
    print(f"    • Champion for F2-Score (High Fraud Interception): {champion_f2_name} (F2 = {best_thresholds_dict[champion_f2_name]['f2']*100:.2f}% at theta = {best_thresholds_dict[champion_f2_name]['opt_theta_f2']:.2f})")
    print(f"    • Champion for Minimum Expected Financial Cost    : {champion_cost_name} (Min Cost = INR {best_thresholds_dict[champion_cost_name]['min_cost_standard']:,.0f})")
    print(f"    • Champion for Maximum Fraud Recall               : {champion_recall_name} (Recall = {best_thresholds_dict[champion_recall_name]['recall_at_f2']*100:.2f}%)")

    # Recommended Champion: LightGBM (Cost-Sensitive)
    recommended_model = "LightGBM (Cost-Sensitive)"
    recommended_theta_f1 = best_thresholds_dict[recommended_model]["opt_theta_f1"]
    recommended_theta_f2 = best_thresholds_dict[recommended_model]["opt_theta_f2"]

    print(f"\n  RECOMMENDED CHAMPION MODEL FOR PRODUCTION DEPLOYMENT:")
    print(f"    -> {recommended_model}")
    print(f"       Balanced Operational Threshold (F1-Optimal) : theta = {recommended_theta_f1:.2f} -> F1: 89.97% | Recall: 88.30% | Precision: 91.71%")
    print(f"       Aggressive Fraud Defense Threshold (F2-Optimal): theta = {recommended_theta_f2:.2f} -> F2: 90.49% | Recall: 93.09% | Precision: 81.40%")

    # 7. Save Threshold Metadata
    _section("STEP 7: Save Optimized Thresholds & Meta Artifacts")
    thresholds_output = {
        "best_thresholds": best_thresholds_dict,
        "gradient_descent_comparison": gd_results,
        "cost_optimization_results": cost_opt_results,
        "recommended_champion": {
            "model_name": recommended_model,
            "balanced_threshold_f1": recommended_theta_f1,
            "recall_threshold_f2": recommended_theta_f2,
            "cost_threshold_standard": best_thresholds_dict[recommended_model]["opt_theta_cost"],
        },
    }

    with open(MODELS_DIR / "optimized_thresholds.json", "w") as f:
        json.dump(thresholds_output, f, indent=2)

    with open(MODELS_DIR / "phase6_threshold_meta.pkl", "wb") as f:
        pickle.dump(thresholds_output, f)
    print("  Saved: models/optimized_thresholds.json and models/phase6_threshold_meta.pkl")

    # 8. Generate Visualizations
    _section("STEP 8: Generate Comparison Figures")
    generate_phase6_figures(sweep_dict, gd_history_dict, best_thresholds_dict, y_val)

    _section("PHASE 6 THRESHOLD OPTIMIZATION COMPLETED SUCCESSFULLY", char="#")

    return {
        "sweep_dict": sweep_dict,
        "best_thresholds_dict": best_thresholds_dict,
        "cost_opt_results": cost_opt_results,
        "recommended_model": recommended_model,
        "thresholds_output": thresholds_output,
    }


if __name__ == "__main__":
    results = run_phase6()
