"""
ml_lab/supervised_lab.py — Isolated Supervised Learning & Leakage-Guard Engine
===============================================================================
Implements Phase 15 Step 3 in a strictly isolated experimental workspace:
  - Discovers Dataset Studio cleaned CSVs and safe non-holdout training datasets.
  - Explicitly blocks sealed holdout files (upi_fraud_demo_20k.csv, stage8_34k, test.csv, etc.).
  - Enforces hard quarantine on post-outcome leakage fields (Fraud_Type, Transaction_Status,
    fraud_scenario, etc.), target aliases, identifiers, and raw timestamps.
  - Fits imputation, RobustScaler, and OneHotEncoder strictly on the training split.
  - Supports chronological time-ordered splitting when timestamps exist, or stratified splitting.
  - Trains Logistic Regression, Decision Tree, LightGBM, XGBoost, and CatBoost with class
    imbalance handling, computing PR-AUC, ROC-AUC, Precision, Recall, F1, confusion matrices,
    ROC/PR curves, top feature importances, and student-friendly plain-English summaries.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.backend.core.config import PROJECT_ROOT
from src.backend.services.dataset_service import (
    CANDIDATE_TARGET_NAMES,
    DATE_COL_NAMES,
    ID_COL_NAMES,
    LEAKAGE_AUDIT_COLS,
    TIMESTAMP_COL_NAMES,
    WORKSPACE_DATASETS_DIR,
)

WORKSPACE_SUPERVISED_RUNS_DIR = PROJECT_ROOT / "results" / "workspace_sessions" / "supervised_runs"

SEALED_HOLDOUT_TOKENS = (
    "upi_fraud_demo_20k",
    "upi_synthetic_stage8_34k",
    "upi_demo_500_transactions",
    "final_holdout",
)
SEALED_HOLDOUT_EXACT_NAMES = {
    "upi_fraud_demo_20k.csv",
    "upi_synthetic_stage8_34k.csv",
    "test.csv",
    "validation.csv",
    "upi_demo_500_transactions.csv",
}

EXTRA_QUARANTINE_NAMES = {
    "index",
    "unnamed: 0",
    "ground_truth",
    "actual_label",
    "alert_status",
    "investigation_outcome",
    "chargeback_flag",
}
ALL_POST_OUTCOME_LEAKAGE = LEAKAGE_AUDIT_COLS | EXTRA_QUARANTINE_NAMES

BINARY_POSITIVE_TOKENS = {"1", "1.0", "true", "yes", "fraud"}
BINARY_NEGATIVE_TOKENS = {"0", "0.0", "false", "no", "genuine"}

EXPERIMENTAL_DISCLAIMER = (
    "Experimental Supervised Lab Output: Models trained here are stored solely inside the isolated "
    "workspace_sessions directory and are NOT registered into live production fraud scoring endpoints "
    "or frozen Stage 6-14 champions. Synthetic dataset performance does not prove real-world banking performance."
)

BUILTIN_TRAINING_DATASETS: Dict[str, Dict[str, Any]] = {
    "builtin:custom_80k_train": {
        "name": "Custom 80K Pre-Auth Training Dataset (upi_fraud_train_80k.csv)",
        "relative_path": "dataset/custom_80k_20k/raw/upi_fraud_train_80k.csv",
        "description": (
            "80,000-row labelled synthetic pre-authorization training corpus (5.0% fraud prevalence, "
            "38 columns, Fraud_Label target, Fraud_Type automatically quarantined)."
        ),
        "default_target": "Fraud_Label",
    }
}

SUPPORTED_MODELS_CATALOG: List[Dict[str, Any]] = [
    {
        "model_id": "logistic_regression",
        "display_name": "Logistic Regression",
        "family": "Linear Probabilistic Baseline",
        "supports_class_weight": True,
        "description": (
            "Interpretable L2-regularized linear baseline useful as a sanity check against tree models."
        ),
    },
    {
        "model_id": "decision_tree",
        "display_name": "Decision Tree Classifier",
        "family": "Single Interpretable Tree",
        "supports_class_weight": True,
        "description": (
            "Depth-constrained CART tree capturing non-linear splits while illustrating single-tree variance."
        ),
    },
    {
        "model_id": "lightgbm",
        "display_name": "LightGBM Classifier",
        "family": "Leaf-Wise Gradient Boosting",
        "supports_class_weight": True,
        "description": (
            "Fast histogram gradient-boosted decision trees optimized for tabular fraud signals."
        ),
    },
    {
        "model_id": "xgboost",
        "display_name": "XGBoost Classifier",
        "family": "Depth-Wise Gradient Boosting",
        "supports_class_weight": True,
        "description": (
            "Regularized depth-wise boosted ensemble using scale_pos_weight for rare-event fraud detection."
        ),
    },
    {
        "model_id": "catboost",
        "display_name": "CatBoost Classifier",
        "family": "Oblivious Gradient Boosting",
        "supports_class_weight": True,
        "description": (
            "Symmetric tree ensemble resistant to overfitting on mixed numerical and categorical features."
        ),
    },
]
SUPPORTED_MODEL_IDS = {m["model_id"] for m in SUPPORTED_MODELS_CATALOG}


def is_sealed_holdout_name(name_or_path: str) -> bool:
    """Returns True if filename/path matches a sealed demo or final evaluation holdout."""
    p = Path(name_or_path)
    lname = p.name.lower()
    if lname in SEALED_HOLDOUT_EXACT_NAMES:
        return True
    return any(tok in lname for tok in SEALED_HOLDOUT_TOKENS)


def validate_binary_target_series(series: pd.Series, col_name: str) -> Tuple[bool, str, Optional[pd.Series]]:
    """
    Validates that a series represents a binary fraud target with both classes present.
    Returns (is_valid, explanation_message, normalized_0_1_series_or_None).
    """
    if col_name.strip().lower() in ALL_POST_OUTCOME_LEAKAGE:
        return (
            False,
            f"Column '{col_name}' is a post-outcome / audit metadata field and cannot serve as the binary target.",
            None,
        )

    non_null = series.dropna()
    if len(non_null) == 0:
        return False, f"Column '{col_name}' contains only missing values.", None

    norm_str = non_null.astype(str).str.strip().str.lower()
    uniq = set(norm_str.unique())
    allowed = BINARY_POSITIVE_TOKENS | BINARY_NEGATIVE_TOKENS
    if not uniq.issubset(allowed):
        return (
            False,
            f"Column '{col_name}' contains non-binary values ({sorted(list(uniq))[:5]}); "
            "supervised fraud classification requires binary values (0/1, False/True, or Genuine/Fraud).",
            None,
        )

    has_pos = any(u in BINARY_POSITIVE_TOKENS for u in uniq)
    has_neg = any(u in BINARY_NEGATIVE_TOKENS for u in uniq)
    if not (has_pos and has_neg):
        return (
            False,
            f"Column '{col_name}' is single-class ({sorted(list(uniq))}); "
            "both Genuine (0) and Fraud (1) classes are required to train and evaluate classifiers.",
            None,
        )

    mapped = pd.Series(np.nan, index=series.index, dtype="float64")
    full_str = series.astype(str).str.strip().str.lower()
    mapped[full_str.isin(BINARY_POSITIVE_TOKENS)] = 1.0
    mapped[full_str.isin(BINARY_NEGATIVE_TOKENS)] = 0.0
    pos_cnt = int((mapped == 1.0).sum())
    total_valid = int(mapped.notna().sum())
    pct = (pos_cnt / max(total_valid, 1)) * 100.0
    return (
        True,
        f"Validated binary target '{col_name}': {pos_cnt:,} Fraud (1) and {total_valid - pos_cnt:,} Genuine (0) ({pct:.2f}% fraud).",
        mapped,
    )


def classify_column_role_for_supervised(col_name: str, selected_target: Optional[str]) -> Tuple[str, str]:
    """
    Classifies a dataset column into:
      'target' | 'quarantined_leakage' | 'identifier' | 'temporal_source' | 'ml_input'
    with an educational rationale.
    """
    cl = col_name.strip().lower()
    if selected_target and col_name == selected_target:
        return "target", "Selected supervision target label (y) — predicted outcome, strictly excluded from features (X)."
    if cl in ALL_POST_OUTCOME_LEAKAGE:
        return (
            "quarantined_leakage",
            "Quarantined post-outcome / audit field (e.g. Fraud_Type or status) — using this would leak target ground truth.",
        )
    if cl in CANDIDATE_TARGET_NAMES:
        return (
            "quarantined_leakage",
            "Target-label alias excluded from model features (X) to prevent direct target leakage.",
        )
    if cl in ID_COL_NAMES:
        return (
            "identifier",
            "Entity/record identifier quarantined so models learn behavioral risk rather than memorizing synthetic IDs.",
        )
    if cl in TIMESTAMP_COL_NAMES or cl in DATE_COL_NAMES:
        return (
            "temporal_source",
            "Used strictly for chronological train/test ordering and causal hour/day extraction, never passed raw as text.",
        )
    return "ml_input", "Permitted pre-authorization / behavioral feature (X)."


class SupervisedLabEngine:
    """Executes isolated, leakage-safe supervised ML experiments."""

    def __init__(
        self,
        datasets_workspace_dir: Optional[Path] = None,
        runs_dir: Optional[Path] = None,
        project_root: Optional[Path] = None,
    ):
        self.datasets_workspace_dir = datasets_workspace_dir or WORKSPACE_DATASETS_DIR
        self.runs_dir = runs_dir or WORKSPACE_SUPERVISED_RUNS_DIR
        self.project_root = project_root or PROJECT_ROOT
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def resolve_dataset_path(
        self,
        dataset_ref: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Tuple[Path, str, str]:
        """
        Resolves 'session:<id>' or 'builtin:<key>' to (csv_path, display_name, source_type),
        enforcing sealed-holdout protection and Dataset Studio session ownership.
        """
        if dataset_ref.startswith("session:"):
            session_id = dataset_ref.split(":", 1)[1].strip()
            if not session_id or "/" in session_id or "\\" in session_id or ".." in session_id:
                raise ValueError("Invalid dataset session reference.")
            sdir = (self.datasets_workspace_dir / session_id).resolve()
            if not str(sdir).startswith(str(self.datasets_workspace_dir.resolve())):
                raise ValueError("Invalid dataset session path.")
            cleaned_path = sdir / "cleaned.csv"
            audit_path = sdir / "audit.json"
            if not cleaned_path.exists() or not audit_path.exists():
                raise FileNotFoundError(f"Dataset Studio session '{session_id}' not found.")
            with audit_path.open("r", encoding="utf-8") as fh:
                audit = json.load(fh)
            if not is_admin and audit.get("owner_user_id") != owner_user_id:
                raise PermissionError("You do not have permission to access this dataset session.")
            orig_name = audit["overview"]["dataset_name"]
            if is_sealed_holdout_name(orig_name):
                raise ValueError(
                    f"Dataset '{orig_name}' is a sealed evaluation/demo holdout and cannot be used for supervised training."
                )
            return cleaned_path, f"{orig_name} (Cleaned Studio Session)", "dataset_studio_session"

        if dataset_ref in BUILTIN_TRAINING_DATASETS:
            meta = BUILTIN_TRAINING_DATASETS[dataset_ref]
            csv_path = (self.project_root / meta["relative_path"]).resolve()
            if is_sealed_holdout_name(csv_path.name) or not csv_path.exists():
                raise FileNotFoundError(f"Built-in training dataset '{dataset_ref}' is unavailable.")
            return csv_path, meta["name"], "builtin_training_corpus"

        raise ValueError(f"Unknown dataset reference '{dataset_ref}'.")

    def list_available_datasets(
        self,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> List[Dict[str, Any]]:
        """Lists safe labelled and uploaded Dataset Studio datasets owned by caller (never sealed holdouts)."""
        items: List[Dict[str, Any]] = []

        # 1. Uploaded & cleaned Dataset Studio sessions
        if self.datasets_workspace_dir.exists():
            session_entries = []
            for entry in self.datasets_workspace_dir.iterdir():
                if not entry.is_dir():
                    continue
                audit_path = entry / "audit.json"
                cleaned_path = entry / "cleaned.csv"
                if not audit_path.exists() or not cleaned_path.exists():
                    continue
                try:
                    with audit_path.open("r", encoding="utf-8") as fh:
                        audit = json.load(fh)
                    if not is_admin and audit.get("owner_user_id") != owner_user_id:
                        continue
                    ov = audit["overview"]
                    sc = audit["schema_classification"]
                    if is_sealed_holdout_name(ov["dataset_name"]):
                        continue
                    session_entries.append((ov["created_at"], ov, sc))
                except Exception:
                    continue

            session_entries.sort(key=lambda x: x[0], reverse=True)
            for _, ov, sc in session_entries:
                items.append(
                    {
                        "dataset_ref": f"session:{ov['session_id']}",
                        "name": ov["dataset_name"],
                        "source_type": "dataset_studio_session",
                        "rows": ov["cleaned_rows"],
                        "columns": ov["cleaned_columns"],
                        "detected_schema": sc["detected_schema"],
                        "detected_target_column": sc.get("detected_target_column"),
                        "target_validation_status": sc["target_validation_status"],
                        "recommended_learning_mode": sc["recommended_learning_mode"],
                        "timestamp_column": ov.get("timestamp_column_detected"),
                        "created_at": ov["created_at"],
                    }
                )

        # 2. Safe curated built-in training corpora
        for ref, meta in BUILTIN_TRAINING_DATASETS.items():
            csv_path = self.project_root / meta["relative_path"]
            if csv_path.exists() and not is_sealed_holdout_name(csv_path.name):
                items.append(
                    {
                        "dataset_ref": ref,
                        "name": meta["name"],
                        "source_type": "builtin_training_corpus",
                        "rows": 80000,
                        "columns": 38,
                        "detected_schema": "custom_80k_20k_38_columns",
                        "detected_target_column": meta["default_target"],
                        "target_validation_status": "VALID_BINARY_SUPERVISED",
                        "recommended_learning_mode": "supervised",
                        "timestamp_column": "Transaction_Timestamp",
                        "created_at": None,
                        "description": meta["description"],
                    }
                )

        return items

    def _detect_timestamp_column(self, df: pd.DataFrame) -> Optional[str]:
        for col in df.columns:
            if col.strip().lower() in TIMESTAMP_COL_NAMES:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if float(parsed.notna().mean()) >= 0.90:
                    return col
        for col in df.columns:
            if col.strip().lower() in DATE_COL_NAMES:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if float(parsed.notna().mean()) >= 0.90:
                    return col
        return None

    def inspect_dataset(
        self,
        dataset_ref: str,
        target_column: Optional[str] = None,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Dict[str, Any]:
        """Inspects columns, feature vs target separation, class balance, and temporal readiness."""
        csv_path, display_name, source_type = self.resolve_dataset_path(
            dataset_ref, owner_user_id=owner_user_id, is_admin=is_admin
        )
        df = pd.read_csv(csv_path, low_memory=False)
        cols = list(df.columns)
        ts_col = self._detect_timestamp_column(df)

        # Find valid binary target candidates
        valid_targets: List[str] = []
        candidate_targets: List[str] = []
        for c in cols:
            cl = c.strip().lower()
            if cl in ALL_POST_OUTCOME_LEAKAGE or cl in ID_COL_NAMES or cl in TIMESTAMP_COL_NAMES or cl in DATE_COL_NAMES:
                continue
            ok, _, _ = validate_binary_target_series(df[c], c)
            if cl in CANDIDATE_TARGET_NAMES:
                candidate_targets.append(c)
            if ok and (cl in CANDIDATE_TARGET_NAMES or df[c].dropna().nunique() == 2):
                valid_targets.append(c)

        selected_target = target_column
        if selected_target and selected_target not in cols:
            raise ValueError(f"Target column '{selected_target}' does not exist in dataset.")
        if not selected_target:
            selected_target = next((c for c in candidate_targets if c in valid_targets), None)
            if not selected_target and valid_targets:
                selected_target = valid_targets[0]

        target_valid = False
        target_reason = "No binary fraud label selected or detected; select a valid binary target or use Unsupervised Lab."
        class_distribution: Dict[str, Any] = {
            "genuine_count": 0,
            "fraud_count": 0,
            "total_labelled": 0,
            "fraud_prevalence_pct": 0.0,
            "imbalance_ratio": None,
        }

        if selected_target:
            target_valid, target_reason, mapped_y = validate_binary_target_series(
                df[selected_target], selected_target
            )
            if target_valid and mapped_y is not None:
                valid_y = mapped_y.dropna()
                fraud_cnt = int((valid_y == 1.0).sum())
                genuine_cnt = int((valid_y == 0.0).sum())
                total_lbl = fraud_cnt + genuine_cnt
                ratio = round(genuine_cnt / max(fraud_cnt, 1), 2)
                class_distribution = {
                    "genuine_count": genuine_cnt,
                    "fraud_count": fraud_cnt,
                    "total_labelled": total_lbl,
                    "fraud_prevalence_pct": round((fraud_cnt / max(total_lbl, 1)) * 100.0, 3),
                    "imbalance_ratio": f"{ratio}:1",
                }

        column_details: List[Dict[str, Any]] = []
        allowed_features: List[str] = []
        quarantined_columns: List[Dict[str, str]] = []

        for c in cols:
            role, rationale = classify_column_role_for_supervised(c, selected_target)
            missing_cnt = int(df[c].isna().sum())
            unique_cnt = int(df[c].nunique(dropna=True))
            dtype_kind = "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical"
            if role == "ml_input" and unique_cnt <= 1:
                role = "quarantined_leakage"
                rationale = "Constant / zero-variance column excluded automatically."
            column_details.append(
                {
                    "column_name": c,
                    "role": role,
                    "dtype_kind": dtype_kind,
                    "missing_count": missing_cnt,
                    "unique_count": unique_cnt,
                    "rationale": rationale,
                }
            )
            if role == "ml_input":
                allowed_features.append(c)
            elif role != "target":
                quarantined_columns.append({"column_name": c, "role": role, "reason": rationale})

        return {
            "dataset_ref": dataset_ref,
            "dataset_name": display_name,
            "source_type": source_type,
            "total_rows": int(len(df)),
            "total_columns": int(len(cols)),
            "timestamp_column": ts_col,
            "chronological_split_available": ts_col is not None,
            "candidate_target_columns": candidate_targets,
            "valid_binary_targets": valid_targets,
            "selected_target_column": selected_target,
            "target_is_valid": target_valid,
            "target_validation_message": target_reason,
            "class_distribution": class_distribution,
            "allowed_feature_columns": allowed_features,
            "quarantined_columns": quarantined_columns,
            "columns": column_details,
            "sealed_holdouts_excluded_note": (
                "Sealed evaluation holdouts (upi_fraud_demo_20k.csv, stage8_34k, test/validation CSVs) "
                "are strictly blocked from Supervised Lab training."
            ),
        }

    def _build_estimator(
        self,
        model_id: str,
        use_class_weight: bool,
        imbalance_ratio: float,
        random_seed: int,
    ) -> Any:
        if model_id == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                class_weight="balanced" if use_class_weight else None,
                random_state=random_seed,
            )
        if model_id == "decision_tree":
            return DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=20,
                class_weight="balanced" if use_class_weight else None,
                random_state=random_seed,
            )
        if model_id == "lightgbm":
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=150,
                learning_rate=0.06,
                num_leaves=31,
                subsample_for_bin=50000,
                class_weight="balanced" if use_class_weight else None,
                random_state=random_seed,
                n_jobs=-1,
                verbose=-1,
            )
        if model_id == "xgboost":
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=imbalance_ratio if use_class_weight else 1.0,
                eval_metric="logloss",
                random_state=random_seed,
                n_jobs=-1,
            )
        if model_id == "catboost":
            from catboost import CatBoostClassifier

            return CatBoostClassifier(
                iterations=200,
                depth=6,
                learning_rate=0.08,
                auto_class_weights="Balanced" if use_class_weight else None,
                random_seed=random_seed,
                verbose=0,
            )
        raise ValueError(f"Unsupported model_id '{model_id}'.")

    def _downsample_curve(self, x_arr: np.ndarray, y_arr: np.ndarray, max_pts: int = 25) -> List[Dict[str, float]]:
        n = len(x_arr)
        if n == 0:
            return []
        if n <= max_pts:
            idxs = np.arange(n)
        else:
            idxs = np.unique(np.linspace(0, n - 1, max_pts, dtype=int))
        return [{"x": round(float(x_arr[i]), 4), "y": round(float(y_arr[i]), 4)} for i in idxs]

    def _extract_feature_importances(
        self,
        estimator: Any,
        feature_names: List[str],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        raw_imp: Optional[np.ndarray] = None
        if hasattr(estimator, "feature_importances_"):
            raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
        elif hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float)
            raw_imp = np.abs(coef[0] if coef.ndim > 1 else coef)

        if raw_imp is None or len(raw_imp) != len(feature_names):
            return []

        total = float(np.sum(raw_imp)) or 1.0
        order = np.argsort(raw_imp)[::-1][:top_k]
        return [
            {
                "feature_name": str(feature_names[i]),
                "importance": round(float(raw_imp[i]), 5),
                "normalized_pct": round((float(raw_imp[i]) / total) * 100.0, 2),
            }
            for i in order
            if raw_imp[i] > 0
        ]

    def _explain_model_performance(
        self,
        display_name: str,
        precision: float,
        recall: float,
        f1: float,
        pr_auc: float,
        roc_auc: float,
        tp: int,
        fp: int,
        fn: int,
        test_fraud_pct: float,
    ) -> str:
        return (
            f"{display_name} achieved PR-AUC {pr_auc:.3f} and ROC-AUC {roc_auc:.3f} on the held-out split "
            f"({test_fraud_pct:.2f}% fraud prevalence). At the active threshold, it caught {tp} fraud cases "
            f"({recall * 100:.1f}% Recall) with {fp} false alarms ({precision * 100:.1f}% Precision, F1={f1:.3f}) "
            f"and missed {fn} fraud cases."
        )

    def run_experiment(
        self,
        run_id: str,
        dataset_ref: str,
        target_column: str,
        model_ids: List[str],
        selected_features: Optional[List[str]] = None,
        split_strategy: str = "chronological",
        train_ratio: float = 0.75,
        max_rows: Optional[int] = 25000,
        scaler_type: str = "robust",
        imbalance_strategy: str = "balanced_weights",
        decision_threshold: float = 0.5,
        random_seed: int = 42,
        progress_cb: Optional[Callable[[int, str, List[str]], None]] = None,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Dict[str, Any]:
        """Executes end-to-end leakage-checked training, evaluation, and isolated artifact storage."""
        def _progress(pct: int, stage: str, done_models: List[str]) -> None:
            if progress_cb:
                progress_cb(pct, stage, done_models)

        _progress(5, "Validating dataset & enforcing leakage quarantine", [])
        csv_path, dataset_name, source_type = self.resolve_dataset_path(
            dataset_ref, owner_user_id=owner_user_id, is_admin=is_admin
        )

        if not model_ids:
            raise ValueError("Select at least one supervised model to train.")
        unknown_models = [m for m in model_ids if m not in SUPPORTED_MODEL_IDS]
        if unknown_models:
            raise ValueError(f"Unsupported model ID(s): {unknown_models}")

        df = pd.read_csv(csv_path, low_memory=False)
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")

        # 1. Validate target label strictly
        t_valid, t_msg, mapped_y = validate_binary_target_series(df[target_column], target_column)
        if not t_valid or mapped_y is None:
            raise ValueError(t_msg)

        df = df.copy()
        df["_supervised_target_y"] = mapped_y
        df = df[df["_supervised_target_y"].notna()].reset_index(drop=True)
        df["_supervised_target_y"] = df["_supervised_target_y"].astype(int)

        # 2. Identify timestamp column for chronological ordering (and causal hour/day derivation)
        ts_col = self._detect_timestamp_column(df)
        effective_split = split_strategy
        if split_strategy == "chronological":
            if ts_col is None:
                effective_split = "stratified_random"
            else:
                df["_sort_ts"] = pd.to_datetime(df[ts_col], errors="coerce")
                df = df.sort_values("_sort_ts", kind="mergesort").reset_index(drop=True)

        # Optional deterministic row cap (chronological prefix or stratified sample)
        rows_before_cap = len(df)
        if max_rows and max_rows > 0 and len(df) > max_rows:
            if effective_split == "chronological":
                df = df.iloc[:max_rows].reset_index(drop=True)
            else:
                df, _ = train_test_split(
                    df,
                    train_size=max_rows,
                    stratify=df["_supervised_target_y"],
                    random_state=random_seed,
                )
                df = df.reset_index(drop=True)

        # 3. Leakage quarantine & explicit feature validation
        quarantined_reasons: Dict[str, str] = {}
        allowed_cols: List[str] = []
        for c in df.columns:
            if c in ("_supervised_target_y", "_sort_ts"):
                continue
            role, rationale = classify_column_role_for_supervised(c, target_column)
            if role == "ml_input" and df[c].nunique(dropna=True) > 1:
                allowed_cols.append(c)
            elif role != "target":
                quarantined_reasons[c] = rationale

        if selected_features is not None:
            if len(selected_features) == 0:
                raise ValueError("At least one input feature must be selected.")
            missing_req = [c for c in selected_features if c not in df.columns]
            if missing_req:
                raise ValueError(f"Requested feature(s) not found in dataset: {missing_req}")
            forbidden_req = [
                c
                for c in selected_features
                if c == target_column or c in quarantined_reasons or c.strip().lower() in ALL_POST_OUTCOME_LEAKAGE
            ]
            if forbidden_req:
                raise ValueError(
                    f"Leakage guard blocked forbidden column(s) from model inputs: {forbidden_req}. "
                    "Target, Fraud_Type/post-outcome fields, IDs, and raw timestamps cannot be features."
                )
            feature_cols = [c for c in selected_features if c in allowed_cols]
        else:
            feature_cols = allowed_cols

        if not feature_cols:
            raise ValueError("No valid pre-authorization ML input features remain after leakage quarantine.")

        # 4. Row-local causal feature engineering (never crosses rows)
        X_all = df[feature_cols].copy()
        derived_features_added: List[str] = []
        if ts_col is not None and "_sort_ts" in df.columns:
            if "hour_of_day" not in X_all.columns:
                X_all["derived_hour_of_day"] = df["_sort_ts"].dt.hour.fillna(0).astype(int)
                derived_features_added.append("derived_hour_of_day")
            if "day_of_week" not in X_all.columns:
                X_all["derived_day_of_week"] = df["_sort_ts"].dt.dayofweek.fillna(0).astype(int)
                derived_features_added.append("derived_day_of_week")

        if "Last_Transaction_Gap_Minutes" in X_all.columns:
            gap_num = pd.to_numeric(X_all["Last_Transaction_Gap_Minutes"], errors="coerce")
            X_all["is_first_sender_txn"] = (gap_num == 9999.0).astype(int)
            X_all["Last_Transaction_Gap_Minutes"] = gap_num.where(gap_num != 9999.0, 0.0)
            derived_features_added.append("is_first_sender_txn")

        y_all = df["_supervised_target_y"].to_numpy()

        # 5. Train / Test split BEFORE fitting any preprocessing statistics
        _progress(15, f"Splitting data ({effective_split}, {int(train_ratio * 100)}/{int((1 - train_ratio) * 100)})", [])
        if effective_split == "chronological":
            split_idx = int(len(df) * train_ratio)
            if split_idx < 20 or (len(df) - split_idx) < 10:
                raise ValueError("Dataset too small after split to evaluate reliably.")
            X_train = X_all.iloc[:split_idx].copy()
            X_test = X_all.iloc[split_idx:].copy()
            y_train = y_all[:split_idx]
            y_test = y_all[split_idx:]
            split_note = (
                f"Chronological split on '{ts_col}': earliest {len(X_train):,} transactions for training, "
                f"subsequent {len(X_test):,} transactions held out for future evaluation."
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X_all, y_all, train_size=train_ratio, stratify=y_all, random_state=random_seed
            )
            split_note = (
                f"Stratified random split (seed={random_seed}): {len(X_train):,} training rows, "
                f"{len(X_test):,} held-out test rows preserving class balance."
            )

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            raise ValueError(
                "One of the train/test partitions contains only a single class under the chosen split. "
                "Adjust the train/test ratio or switch to Stratified Random splitting."
            )

        # 6. Fit preprocessor STRICTLY on X_train
        _progress(25, "Fitting imputer, scaler & encoder strictly on training partition", [])
        num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
        cat_cols = [c for c in X_train.columns if c not in num_cols]

        scaler_step = StandardScaler() if scaler_type == "standard" else RobustScaler()
        transformers = []
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scaler_step)]),
                    num_cols,
                )
            )
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "ohe",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    max_categories=25,
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                )
            )

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        X_train_proc = preprocessor.fit_transform(X_train)
        X_test_proc = preprocessor.transform(X_test)
        try:
            proc_feature_names = [str(n).split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
        except Exception:
            proc_feature_names = [f"feature_{i}" for i in range(X_train_proc.shape[1])]

        X_train_df = pd.DataFrame(X_train_proc, columns=proc_feature_names)
        X_test_df = pd.DataFrame(X_test_proc, columns=proc_feature_names)

        train_pos = int((y_train == 1).sum())
        train_neg = int((y_train == 0).sum())
        test_pos = int((y_test == 1).sum())
        test_neg = int((y_test == 0).sum())
        imbalance_ratio = float(train_neg / max(train_pos, 1))
        use_weights = imbalance_strategy == "balanced_weights"

        # Prepare isolated run directory
        run_dir = self.runs_dir / run_id
        models_dir = run_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        with (models_dir / "preprocessor.pkl").open("wb") as fh:
            pickle.dump(preprocessor, fh)

        # 7. Train & evaluate each selected algorithm
        model_results: List[Dict[str, Any]] = []
        completed_ids: List[str] = []
        catalog_lookup = {m["model_id"]: m for m in SUPPORTED_MODELS_CATALOG}
        total_models = len(model_ids)

        for idx, mid in enumerate(model_ids):
            base_pct = 30 + int((idx / total_models) * 60)
            disp = catalog_lookup[mid]["display_name"]
            _progress(base_pct, f"Training {disp} ({idx + 1}/{total_models})", list(completed_ids))

            t0 = time.perf_counter()
            estimator = self._build_estimator(
                model_id=mid,
                use_class_weight=use_weights,
                imbalance_ratio=imbalance_ratio,
                random_seed=random_seed,
            )
            estimator.fit(X_train_df, y_train)
            train_sec = round(time.perf_counter() - t0, 3)

            with (models_dir / f"{mid}.pkl").open("wb") as fh:
                pickle.dump(estimator, fh)

            y_prob = np.asarray(estimator.predict_proba(X_test_df)[:, 1], dtype=float)
            y_pred = (y_prob >= decision_threshold).astype(int)

            tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()]
            precision = float(precision_score(y_test, y_pred, zero_division=0))
            recall = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            accuracy = float(accuracy_score(y_test, y_pred))
            specificity = float(tn / max(tn + fp, 1))
            roc_auc = float(roc_auc_score(y_test, y_prob))
            pr_auc = float(average_precision_score(y_test, y_prob))

            fpr, tpr, _ = roc_curve(y_test, y_prob)
            pr_prec, pr_rec, pr_thresh = precision_recall_curve(y_test, y_prob)
            f1_curve = (2 * pr_prec[:-1] * pr_rec[:-1]) / np.maximum(pr_prec[:-1] + pr_rec[:-1], 1e-12)
            if len(f1_curve) > 0:
                best_idx = int(np.argmax(f1_curve))
                best_f1_thresh = float(pr_thresh[best_idx])
                best_f1_val = float(f1_curve[best_idx])
            else:
                best_f1_thresh, best_f1_val = decision_threshold, f1

            top_feats = self._extract_feature_importances(estimator, proc_feature_names, top_k=10)
            test_fraud_pct = (test_pos / max(len(y_test), 1)) * 100.0

            model_results.append(
                {
                    "model_id": mid,
                    "display_name": disp,
                    "family": catalog_lookup[mid]["family"],
                    "training_time_sec": train_sec,
                    "metrics": {
                        "pr_auc": round(pr_auc, 4),
                        "roc_auc": round(roc_auc, 4),
                        "f1_score": round(f1, 4),
                        "precision": round(precision, 4),
                        "recall": round(recall, 4),
                        "accuracy": round(accuracy, 4),
                        "specificity": round(specificity, 4),
                        "best_f1_threshold": round(best_f1_thresh, 4),
                        "best_f1_score": round(best_f1_val, 4),
                    },
                    "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                    "roc_curve": self._downsample_curve(fpr, tpr, max_pts=25),
                    "pr_curve": self._downsample_curve(pr_rec, pr_prec, max_pts=25),
                    "top_features": top_feats,
                    "plain_english_summary": self._explain_model_performance(
                        disp, precision, recall, f1, pr_auc, roc_auc, tp, fp, fn, test_fraud_pct
                    ),
                    "artifact_path": str(
                        (models_dir / f"{mid}.pkl").relative_to(self.project_root)
                        if (models_dir / f"{mid}.pkl").is_relative_to(self.project_root)
                        else (models_dir / f"{mid}.pkl").relative_to(self.runs_dir)
                    ),
                    "experimental_model": True,
                    "production_registered": False,
                }
            )
            completed_ids.append(mid)

        _progress(95, "Synthesizing model comparison & educational summary", list(completed_ids))

        best_pr = max(model_results, key=lambda r: r["metrics"]["pr_auc"])
        best_f1 = max(model_results, key=lambda r: r["metrics"]["f1_score"])
        test_fraud_pct = (test_pos / max(len(y_test), 1)) * 100.0
        comparison_narrative = (
            f"Best ranking model on imbalanced fraud data is {best_pr['display_name']} "
            f"(PR-AUC={best_pr['metrics']['pr_auc']:.4f}, ROC-AUC={best_pr['metrics']['roc_auc']:.4f}). "
            f"Best thresholded F1-balance at threshold {decision_threshold:.2f} is {best_f1['display_name']} "
            f"(F1={best_f1['metrics']['f1_score']:.4f}, Precision={best_f1['metrics']['precision']:.4f}, "
            f"Recall={best_f1['metrics']['recall']:.4f}). "
            f"Why PR-AUC over Accuracy: with {test_fraud_pct:.2f}% fraud prevalence, predicting all transactions Genuine "
            f"already scores {100.0 - test_fraud_pct:.2f}% Accuracy while catching 0% of fraud."
        )

        record = {
            "run_id": run_id,
            "status": "completed",
            "progress_pct": 100,
            "current_stage": "Experiment completed",
            "completed_models": completed_ids,
            "dataset_ref": dataset_ref,
            "dataset_name": dataset_name,
            "source_type": source_type,
            "target_column": target_column,
            "rows_loaded": int(rows_before_cap),
            "rows_used": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_class_counts": {"genuine": train_neg, "fraud": train_pos},
            "test_class_counts": {"genuine": test_neg, "fraud": test_pos},
            "split_strategy": effective_split,
            "split_note": split_note,
            "preprocessor_fit_scope": f"Fit strictly on X_train ({len(X_train):,} rows, {X_train_df.shape[1]} processed features); transformed X_test without refitting.",
            "scaler_type": scaler_type,
            "imbalance_strategy": imbalance_strategy,
            "decision_threshold": decision_threshold,
            "random_seed": random_seed,
            "selected_raw_features": feature_cols,
            "derived_causal_features": derived_features_added,
            "quarantined_columns": [
                {"column_name": k, "reason": v} for k, v in quarantined_reasons.items()
            ],
            "best_model_id": best_pr["model_id"],
            "best_model_name": best_pr["display_name"],
            "comparison_narrative": comparison_narrative,
            "models": model_results,
            "experimental_only": True,
            "production_registered": False,
            "disclaimer": EXPERIMENTAL_DISCLAIMER,
        }

        with (run_dir / "run_record.json").open("w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)

        return record
