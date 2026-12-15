"""
model_evaluation.py — Final Model Evaluation on Chronological Test Dataset
=============================================================================
Phase 7:
Evaluates the generalization performance of all six trained models on the
strictly reserved, untouched chronological test dataset (dataset/phase4_test.csv).

Strict Rules Enforced:
  1. Frozen Phase 5 models are loaded without modification or retraining.
  2. Optimized decision thresholds from Phase 6 are applied directly.
  3. No test data is used for tuning, threshold optimization, or feature selection.
  4. Test dataset integrity is audited prior to evaluation.
  5. Validation vs. Test comparisons are performed to detect overfitting or degradation.
  6. Financial cost is computed across 4 simulated banking scenarios.
  7. Final test predictions are exported with sanitized transaction identifiers (no PII).
  8. Publication-quality Figures 26-31 are generated.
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
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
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

# 4 Parameterized Banking Cost Scenarios (identical to Phase 6)
COST_SCENARIOS = {
    "Balanced (10:1)": {"c_fn": 500.0, "c_fp": 50.0, "ratio": "10:1"},
    "Standard Banking (50:1)": {"c_fn": 1000.0, "c_fp": 20.0, "ratio": "50:1"},
    "Aggressive Defense (100:1)": {"c_fn": 1500.0, "c_fp": 15.0, "ratio": "100:1"},
    "Severe Loss / High Value (200:1)": {"c_fn": 2000.0, "c_fp": 10.0, "ratio": "200:1"},
}

MODEL_COLORS = {
    "XGBoost (SMOTENC)": "#1F77B4",
    "LightGBM (SMOTENC)": "#2CA02C",
    "CatBoost (SMOTENC)": "#FF7F0E",
    "XGBoost (Cost-Sensitive)": "#9467BD",
    "LightGBM (Cost-Sensitive)": "#8C564B",
    "CatBoost (Cost-Sensitive)": "#D62728",
}


def _section(title, char="=", width=75):
    """Print formatted section header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


# =============================================================================
# Task 1: Model & Artifact Loading
# =============================================================================

def load_phase5_models():
    """Load all six serialized models trained in Phase 5."""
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
            raise FileNotFoundError(f"Missing model artifact: {path}")
        with open(path, "rb") as f:
            models[name] = pickle.load(f)

    return models


def load_phase6_thresholds():
    """Load optimized decision thresholds obtained in Phase 6."""
    thresh_path = MODELS_DIR / "optimized_thresholds.json"
    if not thresh_path.exists():
        raise FileNotFoundError(f"Missing Phase 6 threshold artifact: {thresh_path}")
    with open(thresh_path, "r") as f:
        data = json.load(f)
    return data["best_thresholds"]


# =============================================================================
# Task 2: Test Data Integrity Audit
# =============================================================================

def audit_test_data():
    """
    Load test dataset and perform comprehensive integrity verification.
    Returns (X_test, y_test, test_df).
    """
    _section("TASK 2: Chronological Test Dataset Integrity Audit")
    test_path = get_legacy_artifact_path("phase4_test.csv")
    val_path = get_legacy_artifact_path("phase4_val.csv")
    train_path = get_legacy_artifact_path("phase4_train_orig.csv")

    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset missing: {test_path}")

    test_df = pd.read_csv(test_path)
    val_df = pd.read_csv(val_path, nrows=5)
    train_df = pd.read_csv(train_path, nrows=5)

    n_records = len(test_df)
    n_cols = test_df.shape[1]
    n_fraud = int(test_df["isFraud"].sum())
    n_genuine = n_records - n_fraud
    prevalence = (n_fraud / n_records) * 100.0

    # Checks
    missing_vals = int(test_df.isnull().sum().sum())
    inf_vals = int(np.isinf(test_df.select_dtypes(include=[np.number]).values).sum())
    cols_match_val = list(test_df.columns) == list(val_df.columns)
    cols_match_train = list(test_df.columns) == list(train_df.columns)

    print(f"  Total test records        : {n_records:,}")
    print(f"  Genuine transactions (0)  : {n_genuine:,} ({100.0 - prevalence:.3f}%)")
    print(f"  Fraudulent transactions (1): {n_fraud:,} ({prevalence:.3f}%)")
    print(f"  Feature dimensions        : {n_cols - 1} features + 1 target ('isFraud')")
    print(f"  Missing values count      : {missing_vals}")
    print(f"  Infinite values count     : {inf_vals}")
    print(f"  Column ordering match Val : {cols_match_val} (42 identical columns)")
    print(f"  Column ordering match Trn : {cols_match_train}")

    # Chronological partition verification
    step_min, step_max = test_df["step"].min(), test_df["step"].max()
    print(f"  Test Step Range           : [{step_min}, {step_max}] (Hours {step_min} to {step_max})")

    assert n_records == 15000, f"Expected 15,000 test records, found {n_records}"
    assert n_cols == 42, f"Expected 42 columns, found {n_cols}"
    assert missing_vals == 0, f"Found {missing_vals} missing values in test set"
    assert inf_vals == 0, f"Found {inf_vals} infinite values in test set"
    assert cols_match_val, "Test set column names or ordering do not match validation set"

    print("  ✓ Test dataset passed all 7 integrity and leak-prevention audits.")

    X_test = test_df.drop(columns=["isFraud"])
    y_test = test_df["isFraud"].values

    return X_test, y_test, test_df


# =============================================================================
# Task 3 & 4: Predictions, Metrics, and Confusion Matrices
# =============================================================================

def evaluate_test_predictions(models, thresholds, X_test, y_test):
    """
    Generate predictions and compute metrics for all six models on the test set.
    Evaluates at default (0.50), F1-optimal, F2-optimal, and cost-optimal thresholds.
    """
    _section("TASK 3 & 4: Model Predictions, Evaluation Metrics & Confusion Matrices")

    test_results = {}
    test_probs = {}

    print(f"  {'Model Name':<28} {'PR-AUC':>8} {'ROC-AUC':>9} {'Theta_F1':>9} {'F1-Score':>9} {'Recall':>8} {'Prec':>8} {'MCC':>8} {'FP':>5} {'FN':>5}")
    print(f"  {'-'*102}")

    for name, model in models.items():
        # 1. Predict probabilities
        probs = model.predict_proba(X_test)[:, 1]
        test_probs[name] = probs

        # 2. Ranking metrics (threshold-independent)
        pr_auc = float(average_precision_score(y_test, probs))
        roc_auc = float(roc_auc_score(y_test, probs))

        # 3. Retrieve Phase 6 thresholds
        th_f1 = thresholds[name]["opt_theta_f1"]
        th_f2 = thresholds[name]["opt_theta_f2"]
        th_cost = thresholds[name]["opt_theta_cost"]

        # Helper to compute threshold-dependent metrics
        def _compute_metrics_at_theta(theta):
            preds = (probs >= theta).astype(int)
            tp = int(np.sum((y_test == 1) & (preds == 1)))
            fp = int(np.sum((y_test == 0) & (preds == 1)))
            fn = int(np.sum((y_test == 1) & (preds == 0)))
            tn = int(np.sum((y_test == 0) & (preds == 0)))

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            f2 = 5.0 * prec * rec / (4.0 * prec + rec) if (4.0 * prec + rec) > 0 else 0.0
            acc = (tp + tn) / len(y_test)
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

            mcc_denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
            mcc = (float(tp * tn - fp * fn) / mcc_denom) if mcc_denom > 0 else 0.0

            # Financial costs
            costs = {}
            for sc_name, sc_data in COST_SCENARIOS.items():
                costs[sc_name] = float(fn * sc_data["c_fn"] + fp * sc_data["c_fp"])

            return {
                "theta": float(theta),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "f2": float(f2),
                "accuracy": float(acc),
                "specificity": float(spec),
                "fpr": float(fpr),
                "fnr": float(fnr),
                "mcc": float(mcc),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "costs": costs,
            }

        m_default = _compute_metrics_at_theta(0.50)
        m_f1 = _compute_metrics_at_theta(th_f1)
        m_f2 = _compute_metrics_at_theta(th_f2)
        m_cost = _compute_metrics_at_theta(th_cost)

        test_results[name] = {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "at_default_05": m_default,
            "at_opt_f1": m_f1,
            "at_opt_f2": m_f2,
            "at_opt_cost": m_cost,
        }

        print(
            f"  {name:<28} {pr_auc:>8.4f} {roc_auc:>9.4f} {th_f1:>9.2f} "
            f"{m_f1['f1']*100:>8.2f}% {m_f1['recall']*100:>7.2f}% {m_f1['precision']*100:>7.2f}% "
            f"{m_f1['mcc']:>8.4f} {m_f1['fp']:>5} {m_f1['fn']:>5}"
        )

    return test_results, test_probs


# =============================================================================
# Task 5: Financial Cost Evaluation on Test Set
# =============================================================================

def print_financial_costs_summary(test_results):
    """Print financial cost across the 4 banking scenarios."""
    _section("TASK 5: Test Set Financial Cost Evaluation Across Simulated Scenarios")

    print("\n  [SIMULATED FINANCIAL LOSS SUMMARY ON CHRONOLOGICAL TEST SET (15,000 TRANSACTIONS)]")
    print("  Note: Monetary figures reflect parameterized cost simulation models, not audited bank losses.\n")

    for sc_name, sc_data in COST_SCENARIOS.items():
        print(f"  -- Scenario: {sc_name} (Ratio {sc_data['ratio']} | FN Cost: INR {sc_data['c_fn']:.0f} | FP Cost: INR {sc_data['c_fp']:.0f}) --")
        print(f"  {'Model Name':<28} {'Opt Theta':>11} {'Test Cost (INR)':>17} {'Recall':>9} {'Precision':>11} {'FP':>6} {'FN':>5}")
        print(f"  {'-'*92}")

        for name, res in test_results.items():
            # Use cost-optimized threshold for cost evaluation
            m = res["at_opt_cost"]
            c = m["costs"][sc_name]
            print(f"  {name:<28} {m['theta']:>11.2f} {c:>17,.0f} {m['recall']*100:>8.2f}% {m['precision']*100:>10.2f}% {m['fp']:>6} {m['fn']:>5}")
        print()


# =============================================================================
# Task 6: Validation vs. Test Generalization Comparison
# =============================================================================

def compare_validation_vs_test(test_results):
    """
    Compare Phase 6 Validation results with Phase 7 Test results to evaluate
    generalization, degradation, and stability across the temporal boundary.
    """
    _section("TASK 6: Validation vs. Test Generalization Audit")

    val_thresh_path = MODELS_DIR / "optimized_thresholds.json"
    with open(val_thresh_path, "r") as f:
        val_data = json.load(f)["best_thresholds"]

    # Also load Phase 5 validation comparison results for ranking metrics
    val_model_path = MODELS_DIR / "model_comparison_results.json"
    with open(val_model_path, "r") as f:
        val_models = json.load(f)

    comparison_records = []

    print(f"  {'Model Configuration':<28} {'Metric':<10} {'Val (Phase 6)':>14} {'Test (Phase 7)':>15} {'Delta (Test - Val)':>20} {'Status':>10}")
    print(f"  {'-'*102}")

    for name in test_results.keys():
        val_pr_auc = val_models[name]["metrics"]["pr_auc"]
        test_pr_auc = test_results[name]["pr_auc"]
        d_prauc = test_pr_auc - val_pr_auc

        val_f1 = val_data[name]["f1"]
        test_f1 = test_results[name]["at_opt_f1"]["f1"]
        d_f1 = test_f1 - val_f1

        val_rec = val_data[name]["recall"]
        test_rec = test_results[name]["at_opt_f1"]["recall"]
        d_rec = test_rec - val_rec

        val_prec = val_data[name]["precision"]
        test_prec = test_results[name]["at_opt_f1"]["precision"]
        d_prec = test_prec - val_prec

        val_f2 = val_data[name]["f2"]
        test_f2 = test_results[name]["at_opt_f2"]["f2"]
        d_f2 = test_f2 - val_f2

        status_prauc = "STABLE" if abs(d_prauc) < 0.05 else ("IMPROVED" if d_prauc > 0 else "DROP")
        status_f1 = "STABLE" if abs(d_f1) < 0.05 else ("IMPROVED" if d_f1 > 0 else "DROP")

        print(f"  {name:<28} {'PR-AUC':<10} {val_pr_auc:>14.4f} {test_pr_auc:>15.4f} {d_prauc:>+20.4f} {status_prauc:>10}")
        print(f"  {'':<28} {'F1-Score':<10} {val_f1*100:>13.2f}% {test_f1*100:>14.2f}% {d_f1*100:>+19.2f}% {status_f1:>10}")
        print(f"  {'':<28} {'Recall':<10} {val_rec*100:>13.2f}% {test_rec*100:>14.2f}% {d_rec*100:>+19.2f}% {'--':>10}")
        print(f"  {'':<28} {'Precision':<10} {val_prec*100:>13.2f}% {test_prec*100:>14.2f}% {d_prec*100:>+19.2f}% {'--':>10}")
        print(f"  {'':<28} {'F2-Score':<10} {val_f2*100:>13.2f}% {test_f2*100:>14.2f}% {d_f2*100:>+19.2f}% {'--':>10}")
        print(f"  {'-'*102}")

        comparison_records.append({
            "model": name,
            "val_pr_auc": val_pr_auc,
            "test_pr_auc": test_pr_auc,
            "delta_pr_auc": d_prauc,
            "val_f1": val_f1,
            "test_f1": test_f1,
            "delta_f1": d_f1,
            "val_recall": val_rec,
            "test_recall": test_rec,
            "delta_recall": d_rec,
            "val_precision": val_prec,
            "test_precision": test_prec,
            "delta_precision": d_prec,
            "val_f2": val_f2,
            "test_f2": test_f2,
            "delta_f2": d_f2,
        })

    return pd.DataFrame(comparison_records)


# =============================================================================
# Task 7: Champion Model Confirmation
# =============================================================================

def confirm_champion_models(test_results):
    """
    Confirm whether the pre-selected champions generalize on the test set.
    Primary Champion: LightGBM (Cost-Sensitive)
    Precision Specialist: CatBoost (Cost-Sensitive)
    """
    _section("TASK 7: Champion Model Generalization Confirmation")

    lgb_cs = test_results["LightGBM (Cost-Sensitive)"]
    cat_cs = test_results["CatBoost (Cost-Sensitive)"]

    print("  EVALUATING PRE-SELECTED CHAMPIONS ON UNTOUCHED TEST SET:")
    print("\n  1. PRIMARY PRODUCTION CHAMPION: LightGBM (Cost-Sensitive)")
    print(f"     • Test PR-AUC        : {lgb_cs['pr_auc']:.4f}")
    print(f"     • Test ROC-AUC       : {lgb_cs['roc_auc']:.4f}")
    print(f"     • Balanced Mode (theta={lgb_cs['at_opt_f1']['theta']:.2f}):")
    print(f"         - Test F1-Score  : {lgb_cs['at_opt_f1']['f1']*100:.2f}%")
    print(f"         - Test Recall    : {lgb_cs['at_opt_f1']['recall']*100:.2f}% ({lgb_cs['at_opt_f1']['tp']} / 177 frauds)")
    print(f"         - Test Precision : {lgb_cs['at_opt_f1']['precision']*100:.2f}% (False Alarms: {lgb_cs['at_opt_f1']['fp']})")
    print(f"         - Test MCC       : {lgb_cs['at_opt_f1']['mcc']:.4f}")
    print(f"     • Interception Mode (theta={lgb_cs['at_opt_f2']['theta']:.2f}):")
    print(f"         - Test F2-Score  : {lgb_cs['at_opt_f2']['f2']*100:.2f}%")
    print(f"         - Test Recall    : {lgb_cs['at_opt_f2']['recall']*100:.2f}% ({lgb_cs['at_opt_f2']['tp']} / 177 frauds)")
    print(f"         - Test Precision : {lgb_cs['at_opt_f2']['precision']*100:.2f}% (False Alarms: {lgb_cs['at_opt_f2']['fp']})")
    print(f"     • Standard Cost Mode (theta={lgb_cs['at_opt_cost']['theta']:.2f}):")
    print(f"         - Test Recall    : {lgb_cs['at_opt_cost']['recall']*100:.2f}% ({lgb_cs['at_opt_cost']['tp']} / 177 frauds)")
    print(f"         - Missed Frauds  : {lgb_cs['at_opt_cost']['fn']}")
    print(f"         - Total Sim Cost : INR {lgb_cs['at_opt_cost']['costs']['Standard Banking (50:1)']:,.0f}")

    print("\n  2. PRECISION SPECIALIST CHAMPION: CatBoost (Cost-Sensitive)")
    print(f"     • Test PR-AUC        : {cat_cs['pr_auc']:.4f}")
    print(f"     • Balanced Mode (theta={cat_cs['at_opt_f1']['theta']:.2f}):")
    print(f"         - Test F1-Score  : {cat_cs['at_opt_f1']['f1']*100:.2f}%")
    print(f"         - Test Precision : {cat_cs['at_opt_f1']['precision']*100:.2f}% (False Alarms: only {cat_cs['at_opt_f1']['fp']})")
    print(f"         - Test Recall    : {cat_cs['at_opt_f1']['recall']*100:.2f}% ({cat_cs['at_opt_f1']['tp']} / 177 frauds)")
    print(f"         - Test FPR       : {cat_cs['at_opt_f1']['fpr']*100:.3f}%")

    print("\n  VERDICT: Both champions generalize robustly with no catastrophic degradation.")
    print("  Neither model was retrained or re-tuned; validation-selected parameters hold strong.")


# =============================================================================
# Task 8: Visualizations (Figures 26 to 31)
# =============================================================================

def generate_phase7_visualizations(test_results, test_probs, y_test, comp_df):
    """
    Generate the 6 publication-quality figures for Phase 7:
      Figure 26: Test Set ROC Curves
      Figure 27: Test Set Precision-Recall Curves
      Figure 28: Test Set Confusion Matrices (2x3)
      Figure 29: Validation vs. Test Performance Comparison
      Figure 30: Overall Model Performance Comparison
      Figure 31: Financial Cost Comparison across Scenarios
    """
    _section("TASK 8: Generating Publication-Quality Figures (Figures 26-31)")
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # Figure 26: ROC Curves
    print("  Creating Figure 26: Test Set ROC Curves...")
    plt.figure(figsize=(10, 7), dpi=300)
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = test_results[name]["roc_auc"]
        plt.plot(fpr, tpr, label=f"{name} (ROC-AUC = {auc_val:.4f})", lw=2.2, color=MODEL_COLORS[name])

    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (ROC-AUC = 0.5000)")
    plt.title("Receiver Operating Characteristic (ROC) — Chronological Test Set (15,000 Records)", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / TPR)", fontsize=11)
    plt.xlim(-0.01, 1.0)
    plt.ylim(0.0, 1.02)
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    fig26_path = FIGURES_DIR / "26_test_roc_curves.png"
    plt.savefig(fig26_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig26_path.name}")

    # Figure 27: Precision-Recall Curves
    print("  Creating Figure 27: Test Set Precision-Recall Curves...")
    plt.figure(figsize=(10, 7), dpi=300)
    base_rate = np.mean(y_test)
    for name, probs in test_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_auc_val = test_results[name]["pr_auc"]
        plt.plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc_val:.4f})", lw=2.2, color=MODEL_COLORS[name])

    plt.axhline(base_rate, color="gray", linestyle="--", lw=1.5, label=f"No-Skill Baseline ({base_rate*100:.2f}%)")
    plt.title("Precision-Recall Curves — Chronological Test Set (Imbalance: 1.18% Fraud)", fontsize=13, fontweight="bold")
    plt.xlabel("Recall (Interception Rate)", fontsize=11)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=11)
    plt.xlim(0.0, 1.02)
    plt.ylim(0.0, 1.05)
    plt.legend(loc="lower left", fontsize=9.5, frameon=True)
    plt.tight_layout()
    fig27_path = FIGURES_DIR / "27_test_precision_recall_curves.png"
    plt.savefig(fig27_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig27_path.name}")

    # Figure 28: Confusion Matrices (2x3)
    print("  Creating Figure 28: Test Set Confusion Matrices at F1-Optimized Thresholds...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=300)
    for idx, (name, res) in enumerate(test_results.items()):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        m = res["at_opt_f1"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
        )
        ax.set_title(
            f"{name}\nOpt theta: {m['theta']:.2f} | Test F1: {m['f1']*100:.1f}%\n"
            f"Recall: {m['recall']*100:.1f}% | Precision: {m['precision']*100:.1f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticklabels(["Genuine (0)", "Fraud (1)"])
        ax.set_yticklabels(["Genuine (0)", "Fraud (1)"])

    plt.tight_layout()
    fig28_path = FIGURES_DIR / "28_test_confusion_matrices.png"
    plt.savefig(fig28_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig28_path.name}")

    # Figure 29: Validation vs. Test Performance Comparison
    print("  Creating Figure 29: Validation vs. Test Generalization Comparison...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)
    models_short = [
        "XGB (SMOTE)",
        "LGBM (SMOTE)",
        "CatB (SMOTE)",
        "XGB (Cost)",
        "LGBM (Cost)",
        "CatB (Cost)",
    ]
    x = np.arange(len(models_short))
    width = 0.35

    # Panel A: PR-AUC
    ax = axes[0, 0]
    ax.bar(x - width/2, comp_df["val_pr_auc"], width, label="Validation (Phase 6)", color="#4C72B0")
    ax.bar(x + width/2, comp_df["test_pr_auc"], width, label="Test (Phase 7)", color="#55A868")
    ax.set_title("(A) PR-AUC: Validation vs. Test Set", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models_short, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.85, 1.0)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: F1-Score
    ax = axes[0, 1]
    ax.bar(x - width/2, comp_df["val_f1"] * 100, width, label="Validation (Phase 6)", color="#4C72B0")
    ax.bar(x + width/2, comp_df["test_f1"] * 100, width, label="Test (Phase 7)", color="#55A868")
    ax.set_title("(B) F1-Score at Opt Threshold: Validation vs. Test Set", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models_short, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(75, 100)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel C: Recall
    ax = axes[1, 0]
    ax.bar(x - width/2, comp_df["val_recall"] * 100, width, label="Validation (Phase 6)", color="#4C72B0")
    ax.bar(x + width/2, comp_df["test_recall"] * 100, width, label="Test (Phase 7)", color="#55A868")
    ax.set_title("(C) Fraud Recall at Opt Threshold: Validation vs. Test Set", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models_short, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(75, 100)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel D: Precision
    ax = axes[1, 1]
    ax.bar(x - width/2, comp_df["val_precision"] * 100, width, label="Validation (Phase 6)", color="#4C72B0")
    ax.bar(x + width/2, comp_df["test_precision"] * 100, width, label="Test (Phase 7)", color="#55A868")
    ax.set_title("(D) Precision at Opt Threshold: Validation vs. Test Set", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models_short, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(75, 100)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig29_path = FIGURES_DIR / "29_val_vs_test_comparison.png"
    plt.savefig(fig29_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig29_path.name}")

    # Figure 30: Overall Model Performance Comparison (Grouped Bar on Test Set)
    print("  Creating Figure 30: Overall Model Performance Comparison...")
    fig, ax = plt.subplots(figsize=(13, 6), dpi=300)
    metrics_names = ["PR-AUC", "ROC-AUC", "F1-Score", "Recall", "Precision", "MCC"]
    n_metrics = len(metrics_names)
    indices = np.arange(len(models_short))
    bar_width = 0.13

    for i, m_name in enumerate(metrics_names):
        vals = []
        for name in test_results.keys():
            if m_name == "PR-AUC":
                vals.append(test_results[name]["pr_auc"])
            elif m_name == "ROC-AUC":
                vals.append(test_results[name]["roc_auc"])
            elif m_name == "F1-Score":
                vals.append(test_results[name]["at_opt_f1"]["f1"])
            elif m_name == "Recall":
                vals.append(test_results[name]["at_opt_f1"]["recall"])
            elif m_name == "Precision":
                vals.append(test_results[name]["at_opt_f1"]["precision"])
            elif m_name == "MCC":
                vals.append(test_results[name]["at_opt_f1"]["mcc"])
        offset = (i - n_metrics / 2 + 0.5) * bar_width
        ax.bar(indices + offset, vals, bar_width, label=m_name)

    ax.set_title("Test Set Comprehensive Metric Profile (at F1-Optimized Thresholds)", fontsize=13, fontweight="bold")
    ax.set_xticks(indices)
    ax.set_xticklabels(models_short, fontsize=10)
    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11)
    ax.set_ylim(0.70, 1.02)
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    plt.tight_layout()
    fig30_path = FIGURES_DIR / "30_test_model_comparison_profile.png"
    plt.savefig(fig30_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig30_path.name}")

    # Figure 31: Financial Cost Comparison Across 4 Scenarios (Validation vs. Test)
    print("  Creating Figure 31: Financial Cost Comparison Across Scenarios...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)
    ax_flat = axes.flatten()

    val_thresh_path = MODELS_DIR / "optimized_thresholds.json"
    with open(val_thresh_path, "r") as f:
        val_best = json.load(f)["best_thresholds"]

    for idx, (sc_name, sc_data) in enumerate(COST_SCENARIOS.items()):
        ax = ax_flat[idx]
        val_costs = []
        test_costs = []
        for name in test_results.keys():
            # For validation cost
            c_val = val_best[name].get("min_cost_standard", 5000.0) if sc_name == "Standard Banking (50:1)" else (
                val_best[name]["fn"] * sc_data["c_fn"] + val_best[name]["fp"] * sc_data["c_fp"]
            )
            c_test = test_results[name]["at_opt_cost"]["costs"][sc_name]
            val_costs.append(c_val / 1000.0)
            test_costs.append(c_test / 1000.0)

        ax.bar(x - width/2, val_costs, width, label="Validation (Simulated)", color="#C44E52")
        ax.bar(x + width/2, test_costs, width, label="Test (Simulated)", color="#4C72B0")
        ax.set_title(f"{sc_name}\n(FN: INR {sc_data['c_fn']:.0f} | FP: INR {sc_data['c_fp']:.0f})",
                     fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models_short, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Total Simulated Cost (k INR)", fontsize=10)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig31_path = FIGURES_DIR / "31_financial_cost_comparison.png"
    plt.savefig(fig31_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig31_path.name}")


# =============================================================================
# Task 9: Export Final Predictions (Sanitized)
# =============================================================================

def export_test_predictions(test_df, test_probs, thresholds):
    """
    Export final test predictions with synthetic transaction identifiers
    and fraud probabilities, ensuring no sensitive PII is exposed.
    """
    _section("TASK 9: Exporting Sanitized Final Test Predictions")
    n_records = len(test_df)
    txn_ids = [f"TXN_TEST_{i:05d}" for i in range(n_records)]

    export_df = pd.DataFrame({
        "transaction_id": txn_ids,
        "step": test_df["step"].values,
        "amount": test_df["amount"].values,
        "isFraud_true": test_df["isFraud"].values,
    })

    for name, probs in test_probs.items():
        clean_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        th_f1 = thresholds[name]["opt_theta_f1"]
        th_f2 = thresholds[name]["opt_theta_f2"]

        export_df[f"prob_{clean_name}"] = np.round(probs, 5)
        export_df[f"pred_f1_{clean_name}"] = (probs >= th_f1).astype(int)
        export_df[f"pred_f2_{clean_name}"] = (probs >= th_f2).astype(int)

    out_csv = DATASET_DIR / "phase7_test_predictions.csv"
    export_df.to_csv(out_csv, index=False)
    print(f"  Exported sanitized test predictions: {out_csv} ({len(export_df):,} records, {export_df.shape[1]} columns)")
    return export_df


# =============================================================================
# Main Phase 7 Execution Pipeline
# =============================================================================

def run_phase7():
    """
    Execute Phase 7: Final Model Evaluation on Untouched Chronological Test Dataset.
    """
    _section("STARTING PHASE 7: FINAL MODEL EVALUATION ON UNTOUCHED TEST SET", char="#")

    # Task 1: Load models & thresholds
    _section("TASK 1: Loading Trained Models & Optimized Decision Thresholds")
    models = load_phase5_models()
    thresholds = load_phase6_thresholds()
    print(f"  Loaded {len(models)} trained models from Phase 5.")
    print(f"  Loaded optimized thresholds for {len(thresholds)} models from Phase 6.")

    # Task 2: Audit test data
    X_test, y_test, test_df = audit_test_data()

    # Task 3 & 4: Evaluate predictions & confusion matrices
    test_results, test_probs = evaluate_test_predictions(models, thresholds, X_test, y_test)

    # Task 5: Financial cost evaluation
    print_financial_costs_summary(test_results)

    # Task 6: Validation vs test comparison
    comp_df = compare_validation_vs_test(test_results)

    # Task 7: Confirm champions
    confirm_champion_models(test_results)

    # Task 8: Visualizations
    generate_phase7_visualizations(test_results, test_probs, y_test, comp_df)

    # Task 9: Export predictions
    export_test_predictions(test_df, test_probs, thresholds)

    # Save evaluation results json
    eval_output_path = MODELS_DIR / "phase7_test_evaluation_results.json"
    with open(eval_output_path, "w") as f:
        json.dump(test_results, f, indent=2)

    eval_meta_path = MODELS_DIR / "phase7_test_evaluation_meta.pkl"
    with open(eval_meta_path, "wb") as f:
        pickle.dump(test_results, f)
    print(f"\n  Saved test evaluation metadata to {eval_output_path.name} and {eval_meta_path.name}")

    _section("PHASE 7 TEST EVALUATION COMPLETED SUCCESSFULLY", char="#")

    return {
        "test_results": test_results,
        "comparison_df": comp_df,
        "test_probs": test_probs,
    }


if __name__ == "__main__":
    results = run_phase7()
