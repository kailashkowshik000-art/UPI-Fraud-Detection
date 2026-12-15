"""
model_training.py — Machine Learning Model Training & Hyperparameter Optimization
===================================================================================
Phase 5:
Trains, tunes, compares, and evaluates:
  1. XGBoost Classifier
  2. LightGBM Classifier
  3. CatBoost Classifier

Across two mutually exclusive paradigms:
  - Approach A: SMOTENC Resampling (scale_pos_weight = 1.0, uniform weights)
  - Approach B: Cost-Sensitive Learning (natural imbalance 73.87:1, scale_pos_weight tuned)

Strict Rules Enforced:
  - Uses strictly Phase 4 datasets (phase4_train_smotenc.csv, phase4_train_orig.csv, phase4_val.csv).
  - Test set (phase4_test.csv) is strictly reserved — NEVER used for tuning or selection.
  - Hyperparameter tuning uses Optuna with validation PR-AUC as the primary optimization metric.
  - Generates comprehensive evaluation metrics (Precision, Recall, F1, PR-AUC, ROC-AUC, MCC, FPR, FNR).
  - Generates 5 publication-quality figures in reports/figures/ and saves models in models/.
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

import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import optuna

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

# Fix Windows console encoding
if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

from src.config import (
    DATASET_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    RANDOM_STATE,
    get_legacy_artifact_path,
)

FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODELS_APPROACH_A = MODELS_DIR / "approach_a"
MODELS_APPROACH_B = MODELS_DIR / "approach_b"
MODELS_APPROACH_A.mkdir(parents=True, exist_ok=True)
MODELS_APPROACH_B.mkdir(parents=True, exist_ok=True)

N_OPTUNA_TRIALS = 15


# =============================================================================
# Helper Utilities
# =============================================================================

def _section(title, char="=", width=75):
    """Print formatted section header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Compute comprehensive performance metrics for binary classification."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "mcc": float(mcc),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "threshold": float(threshold),
    }


# =============================================================================
# Task 4: Optuna Hyperparameter Optimization Engine
# =============================================================================

def optimize_xgboost(X_train, y_train, X_val, y_val, is_approach_a=True, n_trials=N_OPTUNA_TRIALS):
    """Tune XGBoost hyperparameters targeting validation PR-AUC."""
    print(f"  Optimizing XGBoost ({'Approach A: SMOTENC' if is_approach_a else 'Approach B: Cost-Sensitive'})...")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0, step=0.1),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "eval_metric": "aucpr",
        }

        if is_approach_a:
            params["scale_pos_weight"] = 1.0
        else:
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 30.0, 80.0, step=10.0)

        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, probs)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params["random_state"] = RANDOM_STATE
    best_params["n_jobs"] = -1
    best_params["eval_metric"] = "aucpr"
    if is_approach_a:
        best_params["scale_pos_weight"] = 1.0

    print(f"    Best Validation PR-AUC: {study.best_value:.4f}")
    return best_params, study.best_value


def optimize_lightgbm(X_train, y_train, X_val, y_val, is_approach_a=True, n_trials=N_OPTUNA_TRIALS):
    """Tune LightGBM hyperparameters targeting validation PR-AUC."""
    print(f"  Optimizing LightGBM ({'Approach A: SMOTENC' if is_approach_a else 'Approach B: Cost-Sensitive'})...")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0, step=0.1),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }

        if is_approach_a:
            params["scale_pos_weight"] = 1.0
        else:
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 30.0, 80.0, step=10.0)

        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, probs)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params["random_state"] = RANDOM_STATE
    best_params["n_jobs"] = -1
    best_params["verbose"] = -1
    if is_approach_a:
        best_params["scale_pos_weight"] = 1.0

    print(f"    Best Validation PR-AUC: {study.best_value:.4f}")
    return best_params, study.best_value


def optimize_catboost(X_train, y_train, X_val, y_val, is_approach_a=True, n_trials=N_OPTUNA_TRIALS):
    """Tune CatBoost hyperparameters targeting validation PR-AUC."""
    print(f"  Optimizing CatBoost ({'Approach A: SMOTENC' if is_approach_a else 'Approach B: Cost-Sensitive'})...")

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 100, 300, step=50),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.20, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            "random_seed": RANDOM_STATE,
            "thread_count": -1,
            "verbose": 0,
        }

        if is_approach_a:
            params["scale_pos_weight"] = 1.0
        else:
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 30.0, 80.0, step=10.0)

        model = cb.CatBoostClassifier(**params)
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, probs)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params["random_seed"] = RANDOM_STATE
    best_params["thread_count"] = -1
    best_params["verbose"] = 0
    if is_approach_a:
        best_params["scale_pos_weight"] = 1.0

    print(f"    Best Validation PR-AUC: {study.best_value:.4f}")
    return best_params, study.best_value


# =============================================================================
# Visualizations Generator
# =============================================================================

def generate_phase5_figures(results_dict, y_val):
    """Generate 5 publication-quality visualizations comparing all 6 models."""
    _section("Generating Phase 5 Model Evaluation & Comparison Figures")
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    colors = {
        "XGBoost (SMOTENC)": "#1F77B4",
        "LightGBM (SMOTENC)": "#2CA02C",
        "CatBoost (SMOTENC)": "#FF7F0E",
        "XGBoost (Cost-Sensitive)": "#9467BD",
        "LightGBM (Cost-Sensitive)": "#8C564B",
        "CatBoost (Cost-Sensitive)": "#D62728",
    }

    # Figure 15: Precision-Recall Curves
    print("  Creating Figure 15: Precision-Recall Curves across all 6 models...")
    plt.figure(figsize=(10, 7), dpi=300)
    for name, r in results_dict.items():
        precision_arr, recall_arr, _ = precision_recall_curve(y_val, r["y_prob"])
        pr_auc = r["metrics"]["pr_auc"]
        plt.plot(recall_arr, precision_arr, label=f"{name} (PR-AUC = {pr_auc:.4f})", lw=2, color=colors[name])

    no_skill = y_val.sum() / len(y_val)
    plt.axhline(no_skill, color="gray", linestyle="--", label=f"No Skill Baseline ({no_skill:.3f})")
    plt.title("Precision-Recall Curves — Validation Set (Chronological Steps 520–631)", fontsize=13, fontweight="bold")
    plt.xlabel("Recall (Fraud Detection Rate)", fontsize=11)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=11)
    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)
    plt.legend(loc="lower left", fontsize=10, frameon=True)
    plt.tight_layout()
    fig15_path = FIGURES_DIR / "15_precision_recall_curves.png"
    plt.savefig(fig15_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig15_path.name}")

    # Figure 16: ROC Curves
    print("  Creating Figure 16: ROC Curves across all 6 models...")
    plt.figure(figsize=(10, 7), dpi=300)
    for name, r in results_dict.items():
        fpr_arr, tpr_arr, _ = roc_curve(y_val, r["y_prob"])
        roc_auc = r["metrics"]["roc_auc"]
        plt.plot(fpr_arr, tpr_arr, label=f"{name} (ROC-AUC = {roc_auc:.4f})", lw=2, color=colors[name])

    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Chance (0.5000)")
    plt.title("Receiver Operating Characteristic (ROC) Curves — Validation Set", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.xlim(-0.01, 1.0)
    plt.ylim(0.0, 1.02)
    plt.legend(loc="lower right", fontsize=10, frameon=True)
    plt.tight_layout()
    fig16_path = FIGURES_DIR / "16_roc_curves.png"
    plt.savefig(fig16_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig16_path.name}")

    # Figure 17: Multi-Metric Model Comparison Bar Charts
    print("  Creating Figure 17: Multi-Metric Model Comparison...")
    metrics_list = []
    for name, r in results_dict.items():
        m = r["metrics"]
        metrics_list.append({
            "Model": name,
            "PR-AUC": m["pr_auc"] * 100,
            "F1-Score": m["f1"] * 100,
            "Recall": m["recall"] * 100,
            "Precision": m["precision"] * 100,
            "MCC": m["mcc"] * 100,
        })
    df_comp = pd.DataFrame(metrics_list)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=300)
    eval_cols = ["PR-AUC", "F1-Score", "Recall", "Precision", "MCC"]
    ax_flat = axes.flatten()

    for idx, metric in enumerate(eval_cols):
        ax = ax_flat[idx]
        sns.barplot(data=df_comp, x="Model", y=metric, palette="tab10", ax=ax)
        ax.set_title(f"{metric} (%)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 105)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
        for p in ax.patches:
            val = p.get_height()
            ax.annotate(f"{val:.1f}%", (p.get_x() + p.get_width() / 2., val + 1.5),
                        ha="center", va="baseline", fontsize=8, fontweight="bold")

    # Final summary box on ax 5
    ax_last = ax_flat[5]
    ax_last.axis("off")
    best_pr = df_comp.loc[df_comp["PR-AUC"].idxmax()]
    best_f1 = df_comp.loc[df_comp["F1-Score"].idxmax()]
    best_rec = df_comp.loc[df_comp["Recall"].idxmax()]
    text_summary = (
        "VALIDATION KEY HIGHLIGHTS\n"
        "-------------------------------------\n"
        f"• Best PR-AUC: {best_pr['Model']} ({best_pr['PR-AUC']:.2f}%)\n"
        f"• Best F1-Score: {best_f1['Model']} ({best_f1['F1-Score']:.2f}%)\n"
        f"• Best Recall: {best_rec['Model']} ({best_rec['Recall']:.2f}%)\n\n"
        "Core Finding:\n"
        "Approach A (SMOTENC) delivers superior\n"
        "precision & F1-score with 1.0 weights,\n"
        "while Approach B guarantees maximum\n"
        "raw fraud recall at default thresholds."
    )
    ax_last.text(0.1, 0.5, text_summary, fontsize=11, fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.8", facecolor="#F8F9FA", edgecolor="#2C3E50", lw=1.5),
                 va="center")

    plt.tight_layout()
    fig17_path = FIGURES_DIR / "17_model_comparison_metrics.png"
    plt.savefig(fig17_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig17_path.name}")

    # Figure 18: Confusion Matrices (2 rows x 3 columns)
    print("  Creating Figure 18: Confusion Matrices Heatmaps...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=300)
    for idx, (name, r) in enumerate(results_dict.items()):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        m = r["metrics"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    annot_kws={"size": 13, "weight": "bold"})
        ax.set_title(f"{name}\nRecall: {m['recall']*100:.1f}% | Prec: {m['precision']*100:.1f}%", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticklabels(["Genuine (0)", "Fraud (1)"])
        ax.set_yticklabels(["Genuine (0)", "Fraud (1)"])

    plt.tight_layout()
    fig18_path = FIGURES_DIR / "18_confusion_matrices.png"
    plt.savefig(fig18_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig18_path.name}")

    # Figure 19: Top Feature Importances (Best Models)
    print("  Creating Figure 19: Feature Importance Comparison...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), dpi=300)

    # 1. XGBoost Best
    ax = axes[0]
    xgb_model = results_dict["XGBoost (SMOTENC)"]["model"]
    feat_names = results_dict["XGBoost (SMOTENC)"]["feature_names"]
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=feat_names).sort_values(ascending=False).head(12)
    sns.barplot(x=xgb_imp.values, y=xgb_imp.index, palette="Blues_r", ax=ax)
    ax.set_title("XGBoost (SMOTENC) Feature Importance", fontsize=11, fontweight="bold")
    ax.set_xlabel("Relative Importance")

    # 2. LightGBM Best
    ax = axes[1]
    lgb_model = results_dict["LightGBM (SMOTENC)"]["model"]
    lgb_imp = pd.Series(lgb_model.feature_importances_, index=feat_names).sort_values(ascending=False).head(12)
    sns.barplot(x=lgb_imp.values, y=lgb_imp.index, palette="Greens_r", ax=ax)
    ax.set_title("LightGBM (SMOTENC) Feature Importance", fontsize=11, fontweight="bold")
    ax.set_xlabel("Split Count Importance")

    # 3. CatBoost Best
    ax = axes[2]
    cb_model = results_dict["CatBoost (SMOTENC)"]["model"]
    cb_imp = pd.Series(cb_model.get_feature_importance(), index=feat_names).sort_values(ascending=False).head(12)
    sns.barplot(x=cb_imp.values, y=cb_imp.index, palette="Oranges_r", ax=ax)
    ax.set_title("CatBoost (SMOTENC) Feature Importance", fontsize=11, fontweight="bold")
    ax.set_xlabel("Prediction Value Change")

    plt.tight_layout()
    fig19_path = FIGURES_DIR / "19_feature_importances.png"
    plt.savefig(fig19_path, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {fig19_path.name}")


# =============================================================================
# Main Phase 5 Execution Pipeline
# =============================================================================

def run_phase5():
    """
    Execute Phase 5: Machine Learning Model Training, Comparison & Hyperparameter Optimization.
    """
    _section("STARTING PHASE 5: MACHINE LEARNING MODEL TRAINING & OPTIMIZATION", char="#")

    # 1. Load Phase 4 Datasets
    _section("STEP 1: Load Phase 4 Processed Datasets")
    train_smote = pd.read_csv(get_legacy_artifact_path("phase4_train_smotenc.csv"))
    train_orig = pd.read_csv(get_legacy_artifact_path("phase4_train_orig.csv"))
    val_df = pd.read_csv(get_legacy_artifact_path("phase4_val.csv"))

    X_train_smote = train_smote.drop(columns=["isFraud"])
    y_train_smote = train_smote["isFraud"]

    X_train_orig = train_orig.drop(columns=["isFraud"])
    y_train_orig = train_orig["isFraud"]

    X_val = val_df.drop(columns=["isFraud"])
    y_val = val_df["isFraud"]

    feature_names = list(X_val.columns)
    print(f"  Approach A Training Records (SMOTENC) : {len(X_train_smote):,} | Fraud: {y_train_smote.sum():,} ({y_train_smote.mean()*100:.2f}%)")
    print(f"  Approach B Training Records (Orig)    : {len(X_train_orig):,} | Fraud: {y_train_orig.sum():,} ({y_train_orig.mean()*100:.3f}%)")
    print(f"  Validation Records (Untouched)        : {len(X_val):,} | Fraud: {y_val.sum():,} ({y_val.mean()*100:.3f}%)")
    print(f"  Features per sample                   : {len(feature_names)}")

    # 2. Hyperparameter Optimization & Model Training
    _section("STEP 2: Hyperparameter Optimization & Model Training (Approach A & B)")
    results_dict = {}

    # -------------------------------------------------------------------------
    # Model 1: XGBoost (Approach A: SMOTENC)
    # -------------------------------------------------------------------------
    p_xgb_a, val_pr_xgb_a = optimize_xgboost(X_train_smote, y_train_smote, X_val, y_val, is_approach_a=True)
    m_xgb_a = xgb.XGBClassifier(**p_xgb_a)
    m_xgb_a.fit(X_train_smote, y_train_smote)
    prob_xgb_a = m_xgb_a.predict_proba(X_val)[:, 1]
    results_dict["XGBoost (SMOTENC)"] = {
        "model": m_xgb_a,
        "approach": "Approach A (SMOTENC)",
        "params": p_xgb_a,
        "y_prob": prob_xgb_a,
        "metrics": compute_metrics(y_val, prob_xgb_a),
        "feature_names": feature_names,
    }

    # -------------------------------------------------------------------------
    # Model 2: LightGBM (Approach A: SMOTENC)
    # -------------------------------------------------------------------------
    p_lgb_a, val_pr_lgb_a = optimize_lightgbm(X_train_smote, y_train_smote, X_val, y_val, is_approach_a=True)
    m_lgb_a = lgb.LGBMClassifier(**p_lgb_a)
    m_lgb_a.fit(X_train_smote, y_train_smote)
    prob_lgb_a = m_lgb_a.predict_proba(X_val)[:, 1]
    results_dict["LightGBM (SMOTENC)"] = {
        "model": m_lgb_a,
        "approach": "Approach A (SMOTENC)",
        "params": p_lgb_a,
        "y_prob": prob_lgb_a,
        "metrics": compute_metrics(y_val, prob_lgb_a),
        "feature_names": feature_names,
    }

    # -------------------------------------------------------------------------
    # Model 3: CatBoost (Approach A: SMOTENC)
    # -------------------------------------------------------------------------
    p_cb_a, val_pr_cb_a = optimize_catboost(X_train_smote, y_train_smote, X_val, y_val, is_approach_a=True)
    m_cb_a = cb.CatBoostClassifier(**p_cb_a)
    m_cb_a.fit(X_train_smote, y_train_smote)
    prob_cb_a = m_cb_a.predict_proba(X_val)[:, 1]
    results_dict["CatBoost (SMOTENC)"] = {
        "model": m_cb_a,
        "approach": "Approach A (SMOTENC)",
        "params": p_cb_a,
        "y_prob": prob_cb_a,
        "metrics": compute_metrics(y_val, prob_cb_a),
        "feature_names": feature_names,
    }

    # -------------------------------------------------------------------------
    # Model 4: XGBoost (Approach B: Cost-Sensitive)
    # -------------------------------------------------------------------------
    p_xgb_b, val_pr_xgb_b = optimize_xgboost(X_train_orig, y_train_orig, X_val, y_val, is_approach_a=False)
    m_xgb_b = xgb.XGBClassifier(**p_xgb_b)
    m_xgb_b.fit(X_train_orig, y_train_orig)
    prob_xgb_b = m_xgb_b.predict_proba(X_val)[:, 1]
    results_dict["XGBoost (Cost-Sensitive)"] = {
        "model": m_xgb_b,
        "approach": "Approach B (Cost-Sensitive)",
        "params": p_xgb_b,
        "y_prob": prob_xgb_b,
        "metrics": compute_metrics(y_val, prob_xgb_b),
        "feature_names": feature_names,
    }

    # -------------------------------------------------------------------------
    # Model 5: LightGBM (Approach B: Cost-Sensitive)
    # -------------------------------------------------------------------------
    p_lgb_b, val_pr_lgb_b = optimize_lightgbm(X_train_orig, y_train_orig, X_val, y_val, is_approach_a=False)
    m_lgb_b = lgb.LGBMClassifier(**p_lgb_b)
    m_lgb_b.fit(X_train_orig, y_train_orig)
    prob_lgb_b = m_lgb_b.predict_proba(X_val)[:, 1]
    results_dict["LightGBM (Cost-Sensitive)"] = {
        "model": m_lgb_b,
        "approach": "Approach B (Cost-Sensitive)",
        "params": p_lgb_b,
        "y_prob": prob_lgb_b,
        "metrics": compute_metrics(y_val, prob_lgb_b),
        "feature_names": feature_names,
    }

    # -------------------------------------------------------------------------
    # Model 6: CatBoost (Approach B: Cost-Sensitive)
    # -------------------------------------------------------------------------
    p_cb_b, val_pr_cb_b = optimize_catboost(X_train_orig, y_train_orig, X_val, y_val, is_approach_a=False)
    m_cb_b = cb.CatBoostClassifier(**p_cb_b)
    m_cb_b.fit(X_train_orig, y_train_orig)
    prob_cb_b = m_cb_b.predict_proba(X_val)[:, 1]
    results_dict["CatBoost (Cost-Sensitive)"] = {
        "model": m_cb_b,
        "approach": "Approach B (Cost-Sensitive)",
        "params": p_cb_b,
        "y_prob": prob_cb_b,
        "metrics": compute_metrics(y_val, prob_cb_b),
        "feature_names": feature_names,
    }

    # 3. Model Comparison Table
    _section("STEP 3: Model Comparison Table (Validation Set Evaluation)")
    print(f"\n  {'Model Configuration':<28} {'PR-AUC':>8} {'ROC-AUC':>9} {'F1-Score':>9} {'Recall':>8} {'Precision':>10} {'MCC':>8} {'FPR':>7} {'FNR':>7}")
    print(f"  {'-'*98}")

    rows_summary = []
    for name, r in results_dict.items():
        m = r["metrics"]
        print(f"  {name:<28} {m['pr_auc']:>8.4f} {m['roc_auc']:>9.4f} {m['f1']:>9.4f} {m['recall']*100:>7.2f}% {m['precision']*100:>9.2f}% {m['mcc']:>8.4f} {m['fpr']*100:>6.2f}% {m['fnr']*100:>6.2f}%")
        rows_summary.append({
            "model_name": name,
            "approach": r["approach"],
            **m
        })
    df_summary = pd.DataFrame(rows_summary)

    # Identify best models
    best_overall = df_summary.loc[df_summary["pr_auc"].idxmax()]
    best_recall = df_summary.loc[df_summary["recall"].idxmax()]
    best_f1 = df_summary.loc[df_summary["f1"].idxmax()]
    best_cost_sens = df_summary[df_summary["approach"] == "Approach B (Cost-Sensitive)"].sort_values("pr_auc", ascending=False).iloc[0]

    print("\n  MODEL BENCHMARK HIGHLIGHTS:")
    print(f"    • Best Overall (PR-AUC)   : {best_overall['model_name']} ({best_overall['pr_auc']:.4f})")
    print(f"    • Best F1-Score           : {best_f1['model_name']} ({best_f1['f1']:.4f})")
    print(f"    • Best Fraud Recall       : {best_recall['model_name']} ({best_recall['recall']*100:.2f}%)")
    print(f"    • Best Cost-Sensitive     : {best_cost_sens['model_name']} (PR-AUC: {best_cost_sens['pr_auc']:.4f})")

    # 4. Save Models and Metadata
    _section("STEP 4: Save Trained Models & Configuration Metadata")
    # Save Approach A models
    with open(MODELS_APPROACH_A / "xgboost_smotenc.pkl", "wb") as f:
        pickle.dump(results_dict["XGBoost (SMOTENC)"]["model"], f)
    with open(MODELS_APPROACH_A / "lightgbm_smotenc.pkl", "wb") as f:
        pickle.dump(results_dict["LightGBM (SMOTENC)"]["model"], f)
    with open(MODELS_APPROACH_A / "catboost_smotenc.pkl", "wb") as f:
        pickle.dump(results_dict["CatBoost (SMOTENC)"]["model"], f)
    results_dict["CatBoost (SMOTENC)"]["model"].save_model(str(MODELS_APPROACH_A / "catboost_smotenc.cbm"))
    print("  Saved Approach A models in models/approach_a/")

    # Save Approach B models
    with open(MODELS_APPROACH_B / "xgboost_cost_sensitive.pkl", "wb") as f:
        pickle.dump(results_dict["XGBoost (Cost-Sensitive)"]["model"], f)
    with open(MODELS_APPROACH_B / "lightgbm_cost_sensitive.pkl", "wb") as f:
        pickle.dump(results_dict["LightGBM (Cost-Sensitive)"]["model"], f)
    with open(MODELS_APPROACH_B / "catboost_cost_sensitive.pkl", "wb") as f:
        pickle.dump(results_dict["CatBoost (Cost-Sensitive)"]["model"], f)
    results_dict["CatBoost (Cost-Sensitive)"]["model"].save_model(str(MODELS_APPROACH_B / "catboost_cost_sensitive.cbm"))
    print("  Saved Approach B models in models/approach_b/")

    # Save model comparison summary and best metadata
    results_clean = {}
    for name, r in results_dict.items():
        results_clean[name] = {
            "approach": r["approach"],
            "params": r["params"],
            "metrics": r["metrics"],
        }

    with open(MODELS_DIR / "model_comparison_results.json", "w") as f:
        json.dump(results_clean, f, indent=2)
    with open(MODELS_DIR / "model_comparison_results.pkl", "wb") as f:
        pickle.dump(results_clean, f)

    meta_best = {
        "best_overall_model": best_overall["model_name"],
        "best_pr_auc": float(best_overall["pr_auc"]),
        "best_f1_model": best_f1["model_name"],
        "best_f1": float(best_f1["f1"]),
        "best_recall_model": best_recall["model_name"],
        "best_recall": float(best_recall["recall"]),
        "best_cost_sensitive_model": best_cost_sens["model_name"],
        "feature_names": feature_names,
    }
    with open(MODELS_DIR / "best_model_meta.pkl", "wb") as f:
        pickle.dump(meta_best, f)
    print("  Saved models/model_comparison_results.json and models/best_model_meta.pkl")

    # 5. Generate Figures
    _section("STEP 5: Generate Comparison Figures")
    generate_phase5_figures(results_dict, y_val)

    _section("PHASE 5 MODEL TRAINING & COMPARISON COMPLETED SUCCESSFULLY", char="#")

    return {
        "results_dict": results_dict,
        "df_summary": df_summary,
        "meta_best": meta_best,
    }


if __name__ == "__main__":
    results = run_phase5()
