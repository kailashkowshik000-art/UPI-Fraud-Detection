"""Stage 13 Training, SMOTENC vs Cost-Sensitive Comparison, Tier 1/Tier 2 Ablation, and Internal Validation.

STRICT POLICY:
- Uses ONLY dataset/custom_80k_20k/raw/upi_fraud_train_80k.csv.
- Does NOT open or access upi_fraud_demo_20k.csv anywhere in this script.
- Saves all models to models/custom_80k_20k/ and metrics/plots to results/custom_80k_20k/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.custom_80k_20k.config import CustomDatasetConfig, load_custom_config
from src.custom_80k_20k.preprocessing import CustomFeaturePipeline, chronological_split
from src.custom_80k_20k.training import (
    RANDOM_SEED,
    SmotencFeaturePipeline,
    build_model,
    compute_classification_metrics,
    extract_feature_importance,
    find_cost_threshold,
    find_optimal_f1_threshold,
    save_artifact_bundle,
)

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]
TIERS = ["tier1_app_behavioral", "tier2_with_receiver_intel"]
STRATEGIES = ["cost_sensitive", "smotenc"]


def run_chronological_suite(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    cfg: CustomDatasetConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train all 2x2x5 configurations strictly on train_60d, select on val_15d, evaluate on internal_test_15d."""
    records: list[dict[str, Any]] = []
    fitted_artifacts: dict[str, Any] = {}

    for tier in TIERS:
        # Cache fitted preprocessors/resampled training matrices per tier & strategy
        cs_pipe = CustomFeaturePipeline(tier=tier, config=cfg)
        x_tr_cs, y_tr_cs = cs_pipe.fit_transform(tr_df)
        x_va_cs, y_va_cs = cs_pipe.transform(va_df)
        x_te_cs, y_te_cs = cs_pipe.transform(te_df)

        sm_pipe = SmotencFeaturePipeline(tier=tier, sampling_strategy=0.5, config=cfg)
        x_tr_sm, y_tr_sm = sm_pipe.fit_resample(tr_df)
        x_va_sm, y_va_sm = sm_pipe.transform(va_df)
        x_te_sm, y_te_sm = sm_pipe.transform(te_df)

        strategy_data = {
            "cost_sensitive": (cs_pipe, x_tr_cs, y_tr_cs.to_numpy(), x_va_cs, y_va_cs.to_numpy(), x_te_cs, y_te_cs.to_numpy()),
            "smotenc": (sm_pipe.eval_pipeline, x_tr_sm, y_tr_sm.to_numpy(), x_va_sm, y_va_sm.to_numpy(), x_te_sm, y_te_sm.to_numpy()),
        }

        for strategy in STRATEGIES:
            pipe, x_tr, y_tr, x_va, y_va, x_te, y_te = strategy_data[strategy]

            for model_name in MODEL_NAMES:
                t0 = time.perf_counter()
                model = build_model(model_name, strategy, y_tr)
                with joblib.parallel_backend("threading", n_jobs=4):
                    model.fit(x_tr, y_tr)
                elapsed = round(time.perf_counter() - t0, 2)

                with joblib.parallel_backend("threading", n_jobs=4):
                    va_prob = model.predict_proba(x_va)[:, 1]
                    te_prob = model.predict_proba(x_te)[:, 1]

                thr_f1 = find_optimal_f1_threshold(y_va, va_prob)
                thr_cost = find_cost_threshold(y_va, va_prob, fn_cost=10.0, fp_cost=1.0)

                va_metrics = compute_classification_metrics(y_va, va_prob, thr_f1)
                te_metrics = compute_classification_metrics(y_te, te_prob, thr_f1)
                te_cost_metrics = compute_classification_metrics(y_te, te_prob, thr_cost)

                run_key = f"{tier}__{strategy}__{model_name}"
                fitted_artifacts[run_key] = {
                    "tier": tier,
                    "strategy": strategy,
                    "model_name": model_name,
                    "model": model,
                    "pipeline": pipe,
                    "va_prob": va_prob,
                    "te_prob": te_prob,
                    "thr_f1": thr_f1,
                    "thr_cost": thr_cost,
                    "val_pr_auc": va_metrics["pr_auc"],
                    "val_roc_auc": va_metrics["roc_auc"],
                    "test_pr_auc": te_metrics["pr_auc"],
                    "test_roc_auc": te_metrics["roc_auc"],
                    "feature_count": x_tr.shape[1],
                    "train_rows": int(len(y_tr)),
                    "train_pos": int((y_tr == 1).sum()),
                }

                records.append(
                    {
                        "run_key": run_key,
                        "tier": tier,
                        "strategy": strategy,
                        "model": model_name,
                        "train_rows": int(len(y_tr)),
                        "train_pos": int((y_tr == 1).sum()),
                        "features": int(x_tr.shape[1]),
                        "fit_seconds": elapsed,
                        "val_thr_f1": va_metrics["threshold"],
                        "val_pr_auc": va_metrics["pr_auc"],
                        "val_roc_auc": va_metrics["roc_auc"],
                        "val_f1": va_metrics["f1"],
                        "val_precision": va_metrics["precision"],
                        "val_recall": va_metrics["recall"],
                        "val_brier": va_metrics["brier_score"],
                        "test_pr_auc": te_metrics["pr_auc"],
                        "test_roc_auc": te_metrics["roc_auc"],
                        "test_f1": te_metrics["f1"],
                        "test_precision": te_metrics["precision"],
                        "test_recall": te_metrics["recall"],
                        "test_brier": te_metrics["brier_score"],
                        "test_recall_1pct_fpr": te_metrics["recall_at_1pct_fpr"],
                        "test_recall_2pct_fpr": te_metrics["recall_at_2pct_fpr"],
                        "test_tn": te_metrics["tn"],
                        "test_fp": te_metrics["fp"],
                        "test_fn": te_metrics["fn"],
                        "test_tp": te_metrics["tp"],
                        "val_thr_cost_10to1": te_cost_metrics["threshold"],
                        "test_cost_precision": te_cost_metrics["precision"],
                        "test_cost_recall": te_cost_metrics["recall"],
                        "test_cost_f1": te_cost_metrics["f1"],
                    }
                )
                print(
                    f"[{tier} | {strategy:14s} | {model_name:19s}] "
                    f"val_PRAUC={va_metrics['pr_auc']:.4f} test_PRAUC={te_metrics['pr_auc']:.4f} "
                    f"test_ROCAUC={te_metrics['roc_auc']:.4f} test_F1={te_metrics['f1']:.4f} ({elapsed}s)"
                )

    results_df = pd.DataFrame(records).sort_values(["tier", "val_pr_auc"], ascending=[True, False]).reset_index(drop=True)
    return results_df, fitted_artifacts


def run_sender_grouped_diagnostic(
    tr_df: pd.DataFrame,
    cfg: CustomDatasetConfig,
) -> pd.DataFrame:
    """5-fold StratifiedGroupKFold(Sender_ID) strictly inside train_60d to measure unseen-sender generalization."""
    sgkf = StratifiedGroupKFold(n_splits=5)
    y_all = tr_df[cfg.target_column].to_numpy()
    groups_all = tr_df["Sender_ID"].to_numpy()

    fold_records: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(tr_df, y_all, groups_all), start=1):
        f_tr_df = tr_df.iloc[tr_idx].reset_index(drop=True)
        f_va_df = tr_df.iloc[va_idx].reset_index(drop=True)

        overlap = set(f_tr_df["Sender_ID"]) & set(f_va_df["Sender_ID"])
        assert len(overlap) == 0, f"Sender leak across CV fold {fold_idx}: {len(overlap)}"

        for tier in TIERS:
            pipe = CustomFeaturePipeline(tier=tier, config=cfg)
            x_tr, y_tr = pipe.fit_transform(f_tr_df)
            x_va, y_va = pipe.transform(f_va_df)
            y_tr_np = y_tr.to_numpy()
            y_va_np = y_va.to_numpy()

            for model_name in MODEL_NAMES:
                model = build_model(model_name, "cost_sensitive", y_tr_np)
                with joblib.parallel_backend("threading", n_jobs=4):
                    model.fit(x_tr, y_tr_np)
                    probs = model.predict_proba(x_va)[:, 1]
                thr = find_optimal_f1_threshold(y_va_np, probs)
                m = compute_classification_metrics(y_va_np, probs, thr)
                fold_records.append(
                    {
                        "fold": fold_idx,
                        "tier": tier,
                        "strategy": "cost_sensitive",
                        "model": model_name,
                        "val_rows": int(len(y_va_np)),
                        "val_pos": int((y_va_np == 1).sum()),
                        "pr_auc": m["pr_auc"],
                        "roc_auc": m["roc_auc"],
                        "f1_opt": m["f1"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                    }
                )

        # Also test SMOTENC on Tier 1 across grouped folds for unseen-sender strategy validation
        sm_pipe = SmotencFeaturePipeline(tier="tier1_app_behavioral", sampling_strategy=0.5, config=cfg)
        x_tr_sm, y_tr_sm = sm_pipe.fit_resample(f_tr_df)
        x_va_sm, y_va_sm = sm_pipe.transform(f_va_df)
        y_tr_sm_np = y_tr_sm.to_numpy()
        y_va_sm_np = y_va_sm.to_numpy()
        for model_name in MODEL_NAMES:
            model = build_model(model_name, "smotenc", y_tr_sm_np)
            with joblib.parallel_backend("threading", n_jobs=4):
                model.fit(x_tr_sm, y_tr_sm_np)
                probs = model.predict_proba(x_va_sm)[:, 1]
            thr = find_optimal_f1_threshold(y_va_sm_np, probs)
            m = compute_classification_metrics(y_va_sm_np, probs, thr)
            fold_records.append(
                {
                    "fold": fold_idx,
                    "tier": "tier1_app_behavioral",
                    "strategy": "smotenc",
                    "model": model_name,
                    "val_rows": int(len(y_va_sm_np)),
                    "val_pos": int((y_va_sm_np == 1).sum()),
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "f1_opt": m["f1"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                }
            )
        print(f"[Grouped CV Fold {fold_idx}/5] completed cleanly (0 overlapping Sender_IDs).")

    raw_folds_df = pd.DataFrame(fold_records)
    agg_df = (
        raw_folds_df.groupby(["tier", "strategy", "model"], as_index=False)
        .agg(
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            f1_mean=("f1_opt", "mean"),
            f1_std=("f1_opt", "std"),
            recall_mean=("recall", "mean"),
            precision_mean=("precision", "mean"),
        )
        .sort_values(["tier", "pr_auc_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return raw_folds_df, agg_df


def compute_error_slices(
    te_df: pd.DataFrame,
    prob: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Post-hoc audit on internal_test_15d across Fraud_Type, cold-start flag, and Auth method."""
    pred = (prob >= threshold).astype(int)
    audit = te_df[["Fraud_Label", "Fraud_Type", "Authentication_Method", "Previous_Transaction_Count"]].copy()
    audit["pred"] = pred
    audit["prob"] = prob
    audit["is_first_sender_txn"] = (audit["Previous_Transaction_Count"] == 0).astype(int)

    rows = []
    # Fraud_Type detection recall
    fraud_only = audit[audit["Fraud_Label"] == 1]
    for ftype, grp in fraud_only.groupby("Fraud_Type"):
        rows.append(
            {
                "slice_group": "Fraud_Type",
                "slice_value": str(ftype),
                "total": int(len(grp)),
                "fraud_count": int(len(grp)),
                "detected_tp": int(grp["pred"].sum()),
                "missed_fn": int((1 - grp["pred"]).sum()),
                "recall_pct": round(float(grp["pred"].mean() * 100.0), 2),
                "fpr_pct": None,
            }
        )

    # First-sender-txn vs repeat-sender
    for flag, grp in audit.groupby("is_first_sender_txn"):
        pos = grp[grp["Fraud_Label"] == 1]
        neg = grp[grp["Fraud_Label"] == 0]
        rows.append(
            {
                "slice_group": "is_first_sender_txn",
                "slice_value": str(flag),
                "total": int(len(grp)),
                "fraud_count": int(len(pos)),
                "detected_tp": int(pos["pred"].sum()),
                "missed_fn": int((1 - pos["pred"]).sum()),
                "recall_pct": round(float(pos["pred"].mean() * 100.0), 2) if len(pos) else None,
                "fpr_pct": round(float(neg["pred"].mean() * 100.0), 2) if len(neg) else None,
            }
        )

    # Authentication_Method
    for auth, grp in audit.groupby("Authentication_Method"):
        pos = grp[grp["Fraud_Label"] == 1]
        neg = grp[grp["Fraud_Label"] == 0]
        rows.append(
            {
                "slice_group": "Authentication_Method",
                "slice_value": str(auth),
                "total": int(len(grp)),
                "fraud_count": int(len(pos)),
                "detected_tp": int(pos["pred"].sum()),
                "missed_fn": int((1 - pos["pred"]).sum()),
                "recall_pct": round(float(pos["pred"].mean() * 100.0), 2) if len(pos) else None,
                "fpr_pct": round(float(neg["pred"].mean() * 100.0), 2) if len(neg) else None,
            }
        )

    return pd.DataFrame(rows)


def generate_plots(
    results_df: pd.DataFrame,
    fitted: dict[str, Any],
    te_df: pd.DataFrame,
    tier1_imp: pd.DataFrame,
    tier2_imp: pd.DataFrame,
    tier1_win_key: str,
    tier2_win_key: str,
    plots_dir: Path,
) -> None:
    """Create diagnostic charts under results/custom_80k_20k/plots/."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Factorial PR-AUC & ROC-AUC comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    pivot_pr = results_df.pivot(index="model", columns=["tier", "strategy"], values="test_pr_auc").loc[MODEL_NAMES]
    pivot_roc = results_df.pivot(index="model", columns=["tier", "strategy"], values="test_roc_auc").loc[MODEL_NAMES]
    pivot_pr.plot(kind="bar", ax=axes[0], width=0.78)
    axes[0].set_title("Internal Test (15d) PR-AUC: Model x Tier x Strategy", fontweight="bold")
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_ylim(0.5, 1.01)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(title="Tier / Strategy", fontsize=8)

    pivot_roc.plot(kind="bar", ax=axes[1], width=0.78)
    axes[1].set_title("Internal Test (15d) ROC-AUC: Model x Tier x Strategy", fontweight="bold")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0.85, 1.005)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(title="Tier / Strategy", fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison_prauc_rocauc.png", dpi=160)
    plt.close(fig)

    # 2. PR & ROC curves for Tier 1 Cost-Sensitive models + Tier 2 Winner
    y_te = te_df["Fraud_Label"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    curve_keys = [f"tier1_app_behavioral__cost_sensitive__{m}" for m in MODEL_NAMES] + [tier2_win_key]
    for key in curve_keys:
        art = fitted[key]
        label = f"{'T2' if 'tier2' in key else 'T1'} {art['model_name']} (PR={art['test_pr_auc']:.3f})"
        p, r, _ = precision_recall_curve(y_te, art["te_prob"])
        fpr, tpr, _ = roc_curve(y_te, art["te_prob"])
        ls = "--" if "tier2" in key else "-"
        axes[0].plot(r, p, linestyle=ls, linewidth=1.8, label=label)
        axes[1].plot(fpr, tpr, linestyle=ls, linewidth=1.8, label=f"{'T2' if 'tier2' in key else 'T1'} {art['model_name']} (ROC={art['test_roc_auc']:.3f})")
    axes[0].set_title("Precision-Recall Curves (Internal Test 15d)", fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].set_title("ROC Curves (Internal Test 15d)", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "pr_roc_curves_internal_test.png", dpi=160)
    plt.close(fig)

    # 3. Confusion matrices (Tier 1 Cost-Sensitive Winner, Tier 1 SMOTENC best, Tier 2 Winner)
    t1_sm_row = results_df[(results_df["tier"] == "tier1_app_behavioral") & (results_df["strategy"] == "smotenc")].iloc[0]
    cm_keys = [tier1_win_key, str(t1_sm_row["run_key"]), tier2_win_key]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key in zip(axes, cm_keys):
        row = results_df[results_df["run_key"] == key].iloc[0]
        cm = np.array([[int(row["test_tn"]), int(row["test_fp"])], [int(row["test_fn"]), int(row["test_tp"])]])
        im = ax.imshow(cm, cmap="Blues")
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, f"{val:,}", ha="center", va="center", color="white" if val > cm.max() / 2 else "black", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Genuine", "Pred Fraud"])
        ax.set_yticklabels(["Actual Genuine", "Actual Fraud"])
        ax.set_title(f"{row['tier'].split('_')[0].upper()} | {row['strategy']}\n{row['model']} (thr={row['val_thr_f1']:.3f})", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrices_internal_test.png", dpi=160)
    plt.close(fig)

    # 4. Top 20 Feature Importance (Tier 1 Winner & Tier 2 Winner)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    t1_top = tier1_imp.head(20).iloc[::-1]
    t2_top = tier2_imp.head(20).iloc[::-1]
    axes[0].barh(t1_top["feature"], t1_top["normalized_importance"], color="#00BFA5")
    axes[0].set_title(f"Top 20 Features — Tier 1 ({fitted[tier1_win_key]['model_name']})", fontweight="bold")
    axes[0].set_xlabel("Normalized Importance")
    axes[1].barh(t2_top["feature"], t2_top["normalized_importance"], color="#22B8CF")
    axes[1].set_title(f"Top 20 Features — Tier 2 ({fitted[tier2_win_key]['model_name']})", fontweight="bold")
    axes[1].set_xlabel("Normalized Importance")
    plt.tight_layout()
    plt.savefig(plots_dir / "feature_importance_top20.png", dpi=160)
    plt.close(fig)


def main() -> None:
    cfg = load_custom_config()
    paths = cfg.paths
    metrics_dir = paths["metrics_dir"]
    plots_dir = paths["plots_dir"]
    models_dir = paths["models_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load ONLY the 80K training file; never touch demo_20k.csv
    train_raw = pd.read_csv(paths["train_raw_csv"])
    cfg.validate_raw_dataframe(train_raw)
    tr_df, va_df, te_df = chronological_split(train_raw, cfg)

    print(
        f"Loaded train_80k ({len(train_raw):,} rows). Split chronologically: "
        f"train_60d={len(tr_df):,}, val_15d={len(va_df):,}, internal_test_15d={len(te_df):,}."
    )
    print("CONFIRMED: upi_fraud_demo_20k.csv NOT accessed during training or internal validation.")

    # 1. Chronological 2x2x5 training & validation suite
    results_df, fitted = run_chronological_suite(tr_df, va_df, te_df, cfg)
    results_df.to_csv(metrics_dir / "chronological_and_internal_test_metrics.csv", index=False)

    # 2. Identify winners strictly by val_15d PR-AUC
    t1_best_row = results_df[results_df["tier"] == "tier1_app_behavioral"].iloc[0]
    t2_best_row = results_df[results_df["tier"] == "tier2_with_receiver_intel"].iloc[0]
    t1_win_key = str(t1_best_row["run_key"])
    t2_win_key = str(t2_best_row["run_key"])

    # Also grab best Tier 1 Cost-Sensitive and best Tier 1 SMOTENC explicitly if winner is one of them
    t1_cs_best_key = str(
        results_df[(results_df["tier"] == "tier1_app_behavioral") & (results_df["strategy"] == "cost_sensitive")].iloc[0]["run_key"]
    )
    t1_sm_best_key = str(
        results_df[(results_df["tier"] == "tier1_app_behavioral") & (results_df["strategy"] == "smotenc")].iloc[0]["run_key"]
    )

    # 3. Post-hoc Platt probability calibration fit ONLY on val_15d for Tier 1 winner & Tier 2 winner
    y_va_np = va_df[cfg.target_column].to_numpy()
    y_te_np = te_df[cfg.target_column].to_numpy()
    calibration_summary = {}
    for label, key in [("tier1_champion", t1_win_key), ("tier2_champion", t2_win_key)]:
        art = fitted[key]
        va_p = np.clip(art["va_prob"], 1e-6, 1.0 - 1e-6)
        te_p = np.clip(art["te_prob"], 1e-6, 1.0 - 1e-6)
        va_logit = np.log(va_p / (1.0 - va_p)).reshape(-1, 1)
        te_logit = np.log(te_p / (1.0 - te_p)).reshape(-1, 1)
        platt = LogisticRegression(C=1e6, max_iter=500)
        platt.fit(va_logit, y_va_np)
        te_cal_p = platt.predict_proba(te_logit)[:, 1]
        va_cal_p = platt.predict_proba(va_logit)[:, 1]
        cal_thr = find_optimal_f1_threshold(y_va_np, va_cal_p)
        raw_m = compute_classification_metrics(y_te_np, te_p, art["thr_f1"])
        cal_m = compute_classification_metrics(y_te_np, te_cal_p, cal_thr)
        calibration_summary[label] = {
            "run_key": key,
            "uncalibrated_test": raw_m,
            "platt_calibrated_test": cal_m,
        }
        art["platt_calibrator"] = platt
        art["platt_thr_f1"] = cal_thr

    # 4. Save winning model bundles under models/custom_80k_20k/
    for bundle_name, key in [
        ("tier1_champion", t1_win_key),
        ("tier1_cost_sensitive_best", t1_cs_best_key),
        ("tier1_smotenc_best", t1_sm_best_key),
        ("tier2_champion", t2_win_key),
    ]:
        art = fitted[key]
        row = results_df[results_df["run_key"] == key].iloc[0].to_dict()
        meta = {
            "bundle_name": bundle_name,
            "run_key": key,
            "tier": art["tier"],
            "strategy": art["strategy"],
            "model_name": art["model_name"],
            "feature_names": art["pipeline"].feature_names,
            "val_selected_f1_threshold": float(art["thr_f1"]),
            "val_selected_cost_threshold_10to1": float(art["thr_cost"]),
            "chronological_metrics": row,
            "random_seed": RANDOM_SEED,
            "demo_20k_accessed": False,
        }
        save_artifact_bundle(models_dir, bundle_name, art["model"], art["pipeline"], meta)
        if "platt_calibrator" in art:
            import joblib
            joblib.dump(art["platt_calibrator"], models_dir / bundle_name / "platt_calibrator.joblib")

    # 5. Complementary Unseen-Sender Diagnostic (StratifiedGroupKFold on train_60d)
    raw_folds_df, agg_cv_df = run_sender_grouped_diagnostic(tr_df, cfg)
    raw_folds_df.to_csv(metrics_dir / "grouped_cv_sender_folds.csv", index=False)
    agg_cv_df.to_csv(metrics_dir / "grouped_cv_sender_summary.csv", index=False)

    # 6. Feature Importance & SHAP summary (for tree champion on internal_test_15d sample)
    t1_imp = extract_feature_importance(fitted[t1_win_key]["model_name"], fitted[t1_win_key]["model"], fitted[t1_win_key]["pipeline"].feature_names)
    t2_imp = extract_feature_importance(fitted[t2_win_key]["model_name"], fitted[t2_win_key]["model"], fitted[t2_win_key]["pipeline"].feature_names)
    t1_imp.to_csv(metrics_dir / "feature_importance_tier1_champion.csv", index=False)
    t2_imp.to_csv(metrics_dir / "feature_importance_tier2_champion.csv", index=False)

    shap_top15: list[dict[str, Any]] = []
    t1_art = fitted[t1_win_key]
    if t1_art["model_name"] in ("lightgbm", "xgboost", "catboost", "random_forest"):
        x_te_t1, _ = t1_art["pipeline"].transform(te_df)
        sample_x = x_te_t1.iloc[:2000]
        explainer = shap.TreeExplainer(t1_art["model"])
        shap_vals = explainer.shap_values(sample_x)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        shap_df = (
            pd.DataFrame({"feature": t1_art["pipeline"].feature_names, "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .head(15)
        )
        shap_df.to_csv(metrics_dir / "shap_top15_tier1_champion.csv", index=False)
        shap_top15 = shap_df.to_dict(orient="records")

    # 7. Per-scenario & error slice audits on internal_test_15d
    slices_t1 = compute_error_slices(te_df, fitted[t1_win_key]["te_prob"], fitted[t1_win_key]["thr_f1"])
    slices_t2 = compute_error_slices(te_df, fitted[t2_win_key]["te_prob"], fitted[t2_win_key]["thr_f1"])
    slices_t1.to_csv(metrics_dir / "error_slices_internal_test_tier1.csv", index=False)
    slices_t2.to_csv(metrics_dir / "error_slices_internal_test_tier2.csv", index=False)

    # 8. Plots
    generate_plots(results_df, fitted, te_df, t1_imp, t2_imp, t1_win_key, t2_win_key, plots_dir)

    # 9. Manifest
    manifest = {
        "pipeline": "custom_80k_20k",
        "stage": "stage13_training_and_internal_validation",
        "random_seed": RANDOM_SEED,
        "demo_20k_accessed": False,
        "splits": {
            "train_60d_rows": int(len(tr_df)),
            "train_60d_fraud": int(tr_df[cfg.target_column].sum()),
            "val_15d_rows": int(len(va_df)),
            "val_15d_fraud": int(va_df[cfg.target_column].sum()),
            "internal_test_15d_rows": int(len(te_df)),
            "internal_test_15d_fraud": int(te_df[cfg.target_column].sum()),
        },
        "tier1_champion": t1_best_row.to_dict(),
        "tier2_champion": t2_best_row.to_dict(),
        "calibration_summary": calibration_summary,
        "shap_top15_tier1_champion": shap_top15,
    }
    with (metrics_dir / "training_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("\n=== STAGE 13 TRAINING & INTERNAL VALIDATION COMPLETE ===")
    print(f"Tier 1 Champion: {t1_win_key} | val_PR_AUC={t1_best_row['val_pr_auc']} | internal_test_PR_AUC={t1_best_row['test_pr_auc']} | F1={t1_best_row['test_f1']}")
    print(f"Tier 2 Champion: {t2_win_key} | val_PR_AUC={t2_best_row['val_pr_auc']} | internal_test_PR_AUC={t2_best_row['test_pr_auc']} | F1={t2_best_row['test_f1']}")


if __name__ == "__main__":
    main()
