"""Stage 14: Final Frozen 20K Demo Evaluation for custom_80k_20k Champion Bundles.

STRICT COMPLIANCE:
- Loads frozen models, preprocessors, Platt calibrators, and thresholds from:
    1) models/custom_80k_20k/tier1_champion
    2) models/custom_80k_20k/tier2_champion
- Zero retraining, recalibration, tuning, feature selection, or threshold modification.
- Evaluates once on dataset/custom_80k_20k/raw/upi_fraud_demo_20k.csv.
- Records SHA-256 hashes of inputs and frozen artifacts.
- Outputs exclusively into results/custom_80k_20k/stage14/.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.custom_80k_20k.config import load_custom_config

CHAMPION_BUNDLES = ["tier1_champion", "tier2_champion"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Compute 10-bin Expected Calibration Error and per-bin summary."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_out.append({"bin": f"[{lo:.1f}, {hi:.1f}]", "count": 0, "mean_pred": None, "frac_pos": None})
            continue
        mean_p = float(y_prob[mask].mean())
        frac_pos = float(y_true[mask].mean())
        ece += (cnt / n) * abs(mean_p - frac_pos)
        bins_out.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": cnt,
                "mean_pred": round(mean_p, 6),
                "frac_pos": round(frac_pos, 6),
            }
        )
    return round(float(ece), 6), bins_out


def compute_full_metrics(
    y_true: np.ndarray,
    y_prob_raw: np.ndarray,
    y_prob_platt: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute all 10 required Stage 14 metrics cleanly."""
    y_pred = (y_prob_raw >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    return {
        "threshold": round(float(threshold), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob_raw)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_raw)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(recall, 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "specificity": round(specificity, 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "brier_score_raw": round(float(brier_score_loss(y_true, y_prob_raw)), 6),
        "brier_score_platt": round(float(brier_score_loss(y_true, y_prob_platt)), 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_positive": int(tp + fp),
        "support_positive": int(tp + fn),
        "support_negative": int(tn + fp),
    }


def stage13_row_from_metadata(meta: dict[str, Any], brier_platt: float) -> dict[str, Any]:
    """Derive exact apples-to-apples Stage 13 internal_test_15d metrics from frozen metadata."""
    rec = meta["chronological_metrics"]
    tn, fp, fn, tp = int(rec["test_tn"]), int(rec["test_fp"]), int(rec["test_fn"]), int(rec["test_tp"])
    tot = tn + fp + fn + tp
    rec_val = float(rec["test_recall"])
    spec_val = float(tn / (tn + fp))
    return {
        "threshold": round(float(rec["val_thr_f1"]), 6),
        "pr_auc": round(float(rec["test_pr_auc"]), 6),
        "roc_auc": round(float(rec["test_roc_auc"]), 6),
        "precision": round(float(rec["test_precision"]), 6),
        "recall": round(rec_val, 6),
        "f1_score": round(float(rec["test_f1"]), 6),
        "specificity": round(spec_val, 6),
        "accuracy": round(float((tp + tn) / tot), 6),
        "balanced_accuracy": round(float((rec_val + spec_val) / 2.0), 6),
        "brier_score_raw": round(float(rec["test_brier"]), 6),
        "brier_score_platt": round(float(brier_platt), 6),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "predicted_positive": int(tp + fp),
        "support_positive": int(tp + fn),
        "support_negative": int(tn + fp),
    }


def evaluate_bundle_on_demo(
    bundle_name: str,
    demo_df: pd.DataFrame,
    seen_sender_mask: np.ndarray,
    cfg: Any,
    stage13_manifest: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Load one frozen champion bundle, assert invariants, and score demo_20k."""
    bdir = cfg.paths["models_dir"] / bundle_name
    model = joblib.load(bdir / "model.joblib")
    prep = joblib.load(bdir / "preprocessor.joblib")
    platt = joblib.load(bdir / "platt_calibrator.joblib")
    with (bdir / "metadata.json").open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    # Strict preprocessing & feature-order verification
    assert prep.feature_names == meta["feature_names"], f"Feature name order drift in {bundle_name}"
    quarantined = cfg.excluded_columns
    leaked = [f for f in prep.feature_names if any(q in f for q in quarantined)]
    assert not leaked, f"Quarantined column detected in {bundle_name}: {leaked}"

    x_demo, y_demo = prep.transform(demo_df)
    assert list(x_demo.columns) == meta["feature_names"], f"Transformed DataFrame columns mismatch in {bundle_name}"
    y_true = y_demo.to_numpy()

    prob_raw = model.predict_proba(x_demo)[:, 1]
    p_clip = np.clip(prob_raw, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    prob_platt = platt.predict_proba(logits)[:, 1]

    thr = float(meta["val_selected_f1_threshold"])
    demo_metrics = compute_full_metrics(y_true, prob_raw, prob_platt, thr)

    # Also pull Stage 13 internal_test_15d Platt Brier from stage13_manifest for exact comparison
    s13_platt_brier = float(
        stage13_manifest["calibration_summary"][bundle_name]["platt_calibrated_test"]["brier_score"]
    )
    s13_metrics = stage13_row_from_metadata(meta, s13_platt_brier)

    ece_raw, bins_raw = compute_ece(y_true, prob_raw, n_bins=10)
    ece_platt, bins_platt = compute_ece(y_true, prob_platt, n_bins=10)

    # Scenario performance (post-evaluation only using Fraud_Type)
    y_pred = (prob_raw >= thr).astype(np.int64)
    scenario_rows: list[dict[str, Any]] = []
    fraud_df = demo_df[demo_df["Fraud_Label"] == 1]
    for ftype in sorted(fraud_df["Fraud_Type"].dropna().unique()):
        mask = (demo_df["Fraud_Label"] == 1) & (demo_df["Fraud_Type"] == ftype)
        cnt = int(mask.sum())
        tp_s = int((y_pred[mask] == 1).sum())
        fn_s = int((y_pred[mask] == 0).sum())
        scenario_rows.append(
            {
                "bundle": bundle_name,
                "tier": meta["tier"],
                "strategy": meta["strategy"],
                "model": meta["model_name"],
                "fraud_scenario": str(ftype),
                "total_rows": cnt,
                "tp": tp_s,
                "fn": fn_s,
                "fp": 0,
                "tn": 0,
                "recall": round(float(tp_s / cnt), 6) if cnt else 0.0,
                "fpr": None,
                "mean_prob_raw": round(float(prob_raw[mask].mean()), 6),
                "mean_prob_platt": round(float(prob_platt[mask].mean()), 6),
            }
        )

    # Genuine slice (Fraud_Type is NULL on all Fraud_Label==0 rows; source of all False Positives)
    gen_mask = demo_df["Fraud_Label"] == 0
    gen_cnt = int(gen_mask.sum())
    tn_g = int((y_pred[gen_mask] == 0).sum())
    fp_g = int((y_pred[gen_mask] == 1).sum())
    scenario_rows.append(
        {
            "bundle": bundle_name,
            "tier": meta["tier"],
            "strategy": meta["strategy"],
            "model": meta["model_name"],
            "fraud_scenario": "Genuine (Fraud_Type=NULL; FP source)",
            "total_rows": gen_cnt,
            "tp": 0,
            "fn": 0,
            "fp": fp_g,
            "tn": tn_g,
            "recall": None,
            "fpr": round(float(fp_g / gen_cnt), 6),
            "mean_prob_raw": round(float(prob_raw[gen_mask].mean()), 6),
            "mean_prob_platt": round(float(prob_platt[gen_mask].mean()), 6),
        }
    )

    # Diagnostic slices explaining Stage 13 vs Stage 14 behavior
    first_txn_mask = (demo_df["Previous_Transaction_Count"] == 0).to_numpy()
    diagnostic_slices = {}
    for sname, smask in [
        ("is_first_sender_txn_1", first_txn_mask),
        ("is_first_sender_txn_0", ~first_txn_mask),
        ("sender_seen_in_train80k", seen_sender_mask),
        ("sender_unseen_in_train80k", ~seen_sender_mask),
    ]:
        cnt = int(smask.sum())
        pos = int((y_true[smask] == 1).sum())
        if cnt == 0:
            continue
        sub_pred = y_pred[smask]
        sub_y = y_true[smask]
        sub_p = prob_raw[smask]
        tn_s, fp_s, fn_s, tp_s = confusion_matrix(sub_y, sub_pred, labels=[0, 1]).ravel()
        diagnostic_slices[sname] = {
            "rows": cnt,
            "fraud_count": pos,
            "pr_auc": round(float(average_precision_score(sub_y, sub_p)), 6) if pos > 0 and pos < cnt else None,
            "roc_auc": round(float(roc_auc_score(sub_y, sub_p)), 6) if pos > 0 and pos < cnt else None,
            "precision": round(float(precision_score(sub_y, sub_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(sub_y, sub_pred, zero_division=0)), 6),
            "f1": round(float(f1_score(sub_y, sub_pred, zero_division=0)), 6),
            "tn": int(tn_s),
            "fp": int(fp_s),
            "fn": int(fn_s),
            "tp": int(tp_s),
        }

    # False Positive & False Negative characteristic breakdown
    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_df = demo_df[fp_mask]
    fn_df = demo_df[fn_mask]
    error_profile = {
        "fp_count": int(fp_mask.sum()),
        "fp_by_transaction_type": {str(k): int(v) for k, v in fp_df["Transaction_Type"].value_counts().items()},
        "fp_by_auth_method": {str(k): int(v) for k, v in fp_df["Authentication_Method"].value_counts().items()},
        "fp_high_risk_receiver_count": int((fp_df["High_Risk_Receiver"] == 1).sum()),
        "fp_new_beneficiary_count": int((fp_df["Is_New_Beneficiary"] == 1).sum()),
        "fp_new_device_count": int((fp_df["Is_New_Device"] == 1).sum()),
        "fp_vpn_count": int((fp_df["Is_VPN_Used"] == 1).sum()),
        "fp_first_txn_count": int((fp_df["Previous_Transaction_Count"] == 0).sum()),
        "fp_median_amount_inr": round(float(fp_df["Transaction_Amount_INR"].median()), 2) if len(fp_df) else None,
        "fp_median_amount_deviation": round(float(fp_df["Amount_Deviation"].median()), 4) if len(fp_df) else None,
        "fn_count": int(fn_mask.sum()),
        "fn_by_fraud_type": {str(k): int(v) for k, v in fn_df["Fraud_Type"].value_counts().items()},
        "fn_by_auth_method": {str(k): int(v) for k, v in fn_df["Authentication_Method"].value_counts().items()},
        "fn_high_risk_receiver_count": int((fn_df["High_Risk_Receiver"] == 1).sum()),
        "fn_first_txn_count": int((fn_df["Previous_Transaction_Count"] == 0).sum()),
        "fn_median_amount_inr": round(float(fn_df["Transaction_Amount_INR"].median()), 2) if len(fn_df) else None,
        "fn_median_amount_deviation": round(float(fn_df["Amount_Deviation"].median()), 4) if len(fn_df) else None,
    }

    artifact_hashes = {
        fname: sha256_file(bdir / fname)
        for fname in ["model.joblib", "preprocessor.joblib", "platt_calibrator.joblib", "metadata.json"]
    }

    summary = {
        "bundle_name": bundle_name,
        "run_key": meta["run_key"],
        "tier": meta["tier"],
        "strategy": meta["strategy"],
        "model_name": meta["model_name"],
        "feature_count": len(meta["feature_names"]),
        "artifact_sha256": artifact_hashes,
        "stage13_internal_test": s13_metrics,
        "stage14_demo_20k": demo_metrics,
        "calibration": {
            "ece_raw": ece_raw,
            "ece_platt": ece_platt,
            "bins_raw": bins_raw,
            "bins_platt": bins_platt,
        },
        "diagnostic_slices": diagnostic_slices,
        "error_profile": error_profile,
    }
    return summary, scenario_rows, prob_raw, prob_platt


def plot_confusion_matrices(summaries: list[dict[str, Any]], out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for ax, s in zip(axes, summaries):
        m = s["stage14_demo_20k"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues")
        row_sums = cm.sum(axis=1, keepdims=True)
        for (i, j), val in np.ndenumerate(cm):
            pct = (val / row_sums[i, 0]) * 100.0
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, f"{val:,}\n({pct:.2f}%)", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Genuine", "Pred Fraud"])
        ax.set_yticklabels(["Actual Genuine", "Actual Fraud"])
        ax.set_title(
            f"{s['bundle_name']} ({s['strategy']} {s['model_name']})\n"
            f"PR-AUC={m['pr_auc']:.4f} | F1={m['f1_score']:.4f} | Thr={m['threshold']:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
    fig.suptitle("Stage 14 Confusion Matrices — Sealed 20K Demo Holdout (20,000 Rows, 1,000 Frauds)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_precision_recall_curves(
    y_true: np.ndarray,
    probs_map: dict[str, tuple[dict[str, Any], np.ndarray]],
    out_path: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    colors = {"tier1_champion": "#00BFA5", "tier2_champion": "#22B8CF"}

    for bname, (summary, prob_raw) in probs_map.items():
        m = summary["stage14_demo_20k"]
        s13 = summary["stage13_internal_test"]
        p, r, _ = precision_recall_curve(y_true, prob_raw)
        color = colors.get(bname, "#1f77b4")
        ax.plot(
            r,
            p,
            color=color,
            linewidth=2.3,
            label=f"{bname} ({summary['strategy']} {summary['model_name']}) — Demo PR-AUC={m['pr_auc']:.4f} (S13={s13['pr_auc']:.4f})",
        )
        ax.scatter(
            [m["recall"]],
            [m["precision"]],
            color=color,
            edgecolor="black",
            s=85,
            zorder=5,
            label=f"  Locked Thr={m['threshold']:.3f}: P={m['precision']:.3f}, R={m['recall']:.3f}, F1={m['f1_score']:.3f}",
        )

    baseline = float(y_true.mean())
    ax.axhline(baseline, linestyle=":", color="#8FA3B8", linewidth=1.4, label=f"No-Skill Baseline (Fraud Rate={baseline:.3f})")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Stage 14 Precision-Recall Curves — Sealed 20K Demo Holdout", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    cfg = load_custom_config()
    out_dir = cfg.paths["reports_dir"].parent / "stage14"
    out_dir.mkdir(parents=True, exist_ok=True)

    demo_path = cfg.paths["demo_raw_csv"]
    train_path = cfg.paths["train_raw_csv"]
    demo_sha256_before = sha256_file(demo_path)

    demo_df = pd.read_csv(demo_path)
    cfg.validate_raw_dataframe(demo_df)
    assert len(demo_df) == 20000, f"Expected 20000 demo rows, got {len(demo_df)}"
    pos_count = int((demo_df[cfg.target_column] == 1).sum())
    neg_count = int((demo_df[cfg.target_column] == 0).sum())
    assert pos_count == 1000 and neg_count == 19000, f"Unexpected label distribution: pos={pos_count}, neg={neg_count}"

    # Verify Sender_ID overlap for methodology limitation reporting (Sender_IDs only)
    train_senders = set(pd.read_csv(train_path, usecols=["Sender_ID"])["Sender_ID"].unique())
    demo_senders_series = demo_df["Sender_ID"]
    seen_sender_mask = demo_senders_series.isin(train_senders).to_numpy()
    demo_unique_senders = set(demo_senders_series.unique())
    overlap_unique_senders = demo_unique_senders & train_senders

    with (cfg.paths["metrics_dir"] / "training_manifest.json").open("r", encoding="utf-8") as fh:
        stage13_manifest = json.load(fh)

    summaries: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    scenario_rows_all: list[dict[str, Any]] = []
    probs_map: dict[str, tuple[dict[str, Any], np.ndarray]] = {}

    for bname in CHAMPION_BUNDLES:
        summary, sc_rows, prob_raw, _ = evaluate_bundle_on_demo(
            bname, demo_df, seen_sender_mask, cfg, stage13_manifest
        )
        summaries.append(summary)
        scenario_rows_all.extend(sc_rows)
        probs_map[bname] = (summary, prob_raw)

        for eval_split, m_dict in [
            ("stage13_internal_test_15d", summary["stage13_internal_test"]),
            ("stage14_demo_20k", summary["stage14_demo_20k"]),
        ]:
            comparison_rows.append(
                {
                    "bundle": bname,
                    "tier": summary["tier"],
                    "strategy": summary["strategy"],
                    "model": summary["model_name"],
                    "feature_count": summary["feature_count"],
                    "evaluation_split": eval_split,
                    **m_dict,
                }
            )
        # Also append delta row (Stage 14 Demo - Stage 13 Internal Test)
        s13 = summary["stage13_internal_test"]
        s14 = summary["stage14_demo_20k"]
        comparison_rows.append(
            {
                "bundle": bname,
                "tier": summary["tier"],
                "strategy": summary["strategy"],
                "model": summary["model_name"],
                "feature_count": summary["feature_count"],
                "evaluation_split": "delta_demo_minus_internal_test",
                "threshold": s14["threshold"],
                "pr_auc": round(s14["pr_auc"] - s13["pr_auc"], 6),
                "roc_auc": round(s14["roc_auc"] - s13["roc_auc"], 6),
                "precision": round(s14["precision"] - s13["precision"], 6),
                "recall": round(s14["recall"] - s13["recall"], 6),
                "f1_score": round(s14["f1_score"] - s13["f1_score"], 6),
                "specificity": round(s14["specificity"] - s13["specificity"], 6),
                "accuracy": round(s14["accuracy"] - s13["accuracy"], 6),
                "balanced_accuracy": round(s14["balanced_accuracy"] - s13["balanced_accuracy"], 6),
                "brier_score_raw": round(s14["brier_score_raw"] - s13["brier_score_raw"], 6),
                "brier_score_platt": round(s14["brier_score_platt"] - s13["brier_score_platt"], 6),
                "tn": s14["tn"] - s13["tn"],
                "fp": s14["fp"] - s13["fp"],
                "fn": s14["fn"] - s13["fn"],
                "tp": s14["tp"] - s13["tp"],
                "predicted_positive": s14["predicted_positive"] - s13["predicted_positive"],
                "support_positive": s14["support_positive"] - s13["support_positive"],
                "support_negative": s14["support_negative"] - s13["support_negative"],
            }
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(out_dir / "stage14_model_comparison.csv", index=False)

    scen_df = pd.DataFrame(scenario_rows_all)
    scen_df.to_csv(out_dir / "stage14_scenario_performance.csv", index=False)

    y_true = demo_df[cfg.target_column].to_numpy()
    plot_confusion_matrices(summaries, out_dir / "stage14_confusion_matrices.png")
    plot_precision_recall_curves(y_true, probs_map, out_dir / "stage14_precision_recall_curves.png")

    demo_sha256_after = sha256_file(demo_path)
    assert demo_sha256_before == demo_sha256_after, "Demo CSV hash altered unexpectedly!"

    manifest = {
        "stage": "stage14_final_demo_evaluation",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "evaluation_nature": "unseen-transaction, in-distribution evaluation (NOT unseen-user generalisation or real-world external validation)",
        "dataset": {
            "path": "dataset/custom_80k_20k/raw/upi_fraud_demo_20k.csv",
            "rows": int(len(demo_df)),
            "fraud_count": pos_count,
            "genuine_count": neg_count,
            "fraud_rate_pct": round(pos_count / len(demo_df) * 100.0, 4),
            "sha256_before": demo_sha256_before,
            "sha256_after": demo_sha256_after,
            "bytes": int(demo_path.stat().st_size),
        },
        "sender_overlap_with_train_80k": {
            "demo_unique_senders": int(len(demo_unique_senders)),
            "overlap_unique_senders": int(len(overlap_unique_senders)),
            "overlap_unique_pct": round(len(overlap_unique_senders) / len(demo_unique_senders) * 100.0, 4),
            "demo_rows_with_seen_sender": int(seen_sender_mask.sum()),
            "demo_rows_with_unseen_sender": int((~seen_sender_mask).sum()),
            "demo_rows_seen_sender_pct": round(float(seen_sender_mask.mean() * 100.0), 4),
        },
        "champions_evaluated": summaries,
    }
    with (out_dir / "stage14_evaluation_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("STAGE14_EVAL_COMPLETE")
    for s in summaries:
        m = s["stage14_demo_20k"]
        print(
            f"[{s['bundle_name']}] PR-AUC={m['pr_auc']:.6f} ROC-AUC={m['roc_auc']:.6f} "
            f"P={m['precision']:.6f} R={m['recall']:.6f} F1={m['f1_score']:.6f} "
            f"Spec={m['specificity']:.6f} Acc={m['accuracy']:.6f} BalAcc={m['balanced_accuracy']:.6f} "
            f"BrierRaw={m['brier_score_raw']:.6f} BrierPlatt={m['brier_score_platt']:.6f} "
            f"CM=(TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']})"
        )


if __name__ == "__main__":
    main()
