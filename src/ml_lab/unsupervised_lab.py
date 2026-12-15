"""
ml_lab/unsupervised_lab.py — Isolated Unsupervised Anomaly Detection Engine
===========================================================================
Implements Phase 15 Step 4 in a strictly isolated experimental workspace:
  - Discovers Dataset Studio cleaned CSVs (labelled or unlabelled) and safe training corpora.
  - Strictly blocks sealed holdouts (upi_fraud_demo_20k.csv, stage8_34k, test/validation CSVs).
  - Enforces hard quarantine: Fraud_Label / target labels, Fraud_Type, Transaction_Status,
    identifiers, and raw timestamps are NEVER used during preprocessing or model fitting.
  - Supports runtime-verified unsupervised detectors:
      * Local Outlier Factor (LOF)
      * DBSCAN Density Clustering (with adaptive k-NN eps calibration)
      * PCA Reconstruction Error
      * One-Class SVM
    (IsolationForest is omitted because sklearn.ensemble triggers a host Application Control
    block on _hist_gradient_boosting.histogram in this Windows runtime.)
  - Generates per-transaction robust deviation explanations, 2D PCA visualization coordinates,
    score distribution histograms, optional post-hoc-only label overlap diagnostics, and CSV export.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM

from src.backend.core.config import PROJECT_ROOT
from src.backend.services.dataset_service import (
    CANDIDATE_TARGET_NAMES,
    DATE_COL_NAMES,
    ID_COL_NAMES,
    TIMESTAMP_COL_NAMES,
    WORKSPACE_DATASETS_DIR,
)
from src.ml_lab.supervised_lab import (
    ALL_POST_OUTCOME_LEAKAGE,
    BUILTIN_TRAINING_DATASETS,
    is_sealed_holdout_name,
    validate_binary_target_series,
)

WORKSPACE_UNSUPERVISED_RUNS_DIR = PROJECT_ROOT / "results" / "workspace_sessions" / "unsupervised_runs"

UNSUPERVISED_DISCLAIMER = (
    "Experimental Unsupervised Anomaly Lab: Anomaly scores measure statistical deviation from "
    "typical patterns in unlabelled feature space — NOT calibrated fraud probabilities and NOT "
    "confirmed fraudulent intent. Results remain isolated inside workspace_sessions."
)

SUPPORTED_UNSUPERVISED_ALGORITHMS: List[Dict[str, Any]] = [
    {
        "algo_id": "local_outlier_factor",
        "display_name": "Local Outlier Factor (LOF)",
        "family": "Neighborhood Density Outlier Detection",
        "description": (
            "Measures how isolated each transaction is compared to its local k-nearest neighbors; "
            "effective at spotting unusual transactions within localized spending clusters."
        ),
        "default_params": {"n_neighbors": 20},
    },
    {
        "algo_id": "dbscan",
        "display_name": "DBSCAN Density Clustering",
        "family": "Density-Based Spatial Clustering",
        "description": (
            "Groups dense transaction regimes into clusters and flags sparse unclustered points "
            "(label = -1) as structural density anomalies using adaptive k-distance eps calibration."
        ),
        "default_params": {"min_samples": 6},
    },
    {
        "algo_id": "pca_reconstruction",
        "display_name": "PCA Reconstruction Error",
        "family": "Subspace Projection Anomaly Detector",
        "description": (
            "Learns dominant linear correlations across normal transactions and flags rows with high "
            "orthogonal reconstruction MSE that violate typical feature relationships."
        ),
        "default_params": {"variance_retained": 0.90},
    },
    {
        "algo_id": "one_class_svm",
        "display_name": "One-Class SVM (RBF Kernel)",
        "family": "Support Vector Boundary Estimation",
        "description": (
            "Fits a non-linear boundary around typical feature regions and scores points lying outside "
            "the normal frontier."
        ),
        "default_params": {},
    },
]
SUPPORTED_UNSUPERVISED_IDS = {a["algo_id"] for a in SUPPORTED_UNSUPERVISED_ALGORITHMS}

SKIPPED_ALGORITHMS_NOTES: List[Dict[str, str]] = [
    {
        "algo_id": "isolation_forest",
        "display_name": "Isolation Forest",
        "reason": (
            "Omitted on this Windows host because importing sklearn.ensemble loads "
            "sklearn.ensemble._hist_gradient_boosting.histogram, which is blocked by host Application Control."
        ),
    }
]


def classify_column_role_for_unsupervised(col_name: str) -> Tuple[str, str]:
    """
    Classifies any column strictly without needing a target label:
      - target labels -> quarantined_label (MUST NOT be passed to unsupervised fit)
      - post-outcome leakage -> quarantined_leakage
      - identifiers -> identifier (kept only for human inspection display, never fit)
      - timestamps -> temporal_source (used only for display & row-local hour/day)
      - otherwise -> ml_input
    """
    cl = col_name.strip().lower()
    if cl in CANDIDATE_TARGET_NAMES:
        return (
            "quarantined_label",
            "Ground-truth label excluded from unsupervised fitting so anomaly detection remains label-free.",
        )
    if cl in ALL_POST_OUTCOME_LEAKAGE:
        return (
            "quarantined_leakage",
            "Post-outcome / audit metadata excluded from unsupervised inputs to prevent hindsight leakage.",
        )
    if cl in ID_COL_NAMES:
        return (
            "identifier",
            "Identifier preserved only for analyst row lookup, never used as a numerical/categorical ML input.",
        )
    if cl in TIMESTAMP_COL_NAMES or cl in DATE_COL_NAMES:
        return (
            "temporal_source",
            "Timestamp preserved for display; only causal hour/day may be derived without raw strings.",
        )
    return "ml_input", "Permitted pre-authorization feature for unsupervised anomaly scoring."


class UnsupervisedLabEngine:
    """Executes label-free anomaly detection, deviation explanation, and visualization synthesis."""

    def __init__(
        self,
        datasets_workspace_dir: Optional[Path] = None,
        runs_dir: Optional[Path] = None,
        project_root: Optional[Path] = None,
    ):
        self.datasets_workspace_dir = datasets_workspace_dir or WORKSPACE_DATASETS_DIR
        self.runs_dir = runs_dir or WORKSPACE_UNSUPERVISED_RUNS_DIR
        self.project_root = project_root or PROJECT_ROOT
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def resolve_dataset_path(
        self,
        dataset_ref: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Tuple[Path, str, str]:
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
                    f"Dataset '{orig_name}' is a sealed evaluation/demo holdout and cannot be analyzed in Unsupervised Lab."
                )
            return cleaned_path, f"{orig_name} (Cleaned Studio Session)", "dataset_studio_session"

        if dataset_ref in BUILTIN_TRAINING_DATASETS:
            meta = BUILTIN_TRAINING_DATASETS[dataset_ref]
            csv_path = (self.project_root / meta["relative_path"]).resolve()
            if is_sealed_holdout_name(csv_path.name) or not csv_path.exists():
                raise FileNotFoundError(f"Built-in dataset '{dataset_ref}' is unavailable.")
            return csv_path, meta["name"], "builtin_training_corpus"

        raise ValueError(f"Unknown dataset reference '{dataset_ref}'.")

    def list_available_datasets(
        self,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> List[Dict[str, Any]]:
        """Lists ALL safe Dataset Studio sessions owned by caller (unlabelled & labelled) plus safe built-in data."""
        items: List[Dict[str, Any]] = []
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
                        "has_binary_label": sc["target_validation_status"] == "VALID_BINARY_SUPERVISED",
                        "detected_label_column": sc.get("detected_target_column"),
                        "recommended_learning_mode": sc["recommended_learning_mode"],
                        "created_at": ov["created_at"],
                    }
                )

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
                        "has_binary_label": True,
                        "detected_label_column": meta["default_target"],
                        "recommended_learning_mode": "supervised",
                        "created_at": None,
                        "description": meta["description"],
                    }
                )

        return items

    def inspect_dataset(
        self,
        dataset_ref: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Dict[str, Any]:
        csv_path, display_name, source_type = self.resolve_dataset_path(
            dataset_ref, owner_user_id=owner_user_id, is_admin=is_admin
        )
        df = pd.read_csv(csv_path, low_memory=False)
        cols = list(df.columns)

        allowed_features: List[str] = []
        quarantined_columns: List[Dict[str, str]] = []
        column_details: List[Dict[str, Any]] = []
        detected_label_col: Optional[str] = None
        has_valid_binary_label = False

        for c in cols:
            role, rationale = classify_column_role_for_unsupervised(c)
            missing_cnt = int(df[c].isna().sum())
            unique_cnt = int(df[c].nunique(dropna=True))
            dtype_kind = "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical"

            if role == "quarantined_label" and not has_valid_binary_label:
                ok, _, _ = validate_binary_target_series(df[c], c)
                if ok:
                    detected_label_col = c
                    has_valid_binary_label = True

            if role == "ml_input" and unique_cnt <= 1:
                role = "quarantined_leakage"
                rationale = "Constant / zero-variance column excluded automatically."

            mean_str: Optional[str] = None
            std_str: Optional[str] = None
            if dtype_kind == "numeric":
                num_s = pd.to_numeric(df[c], errors="coerce").dropna()
                if len(num_s) > 0:
                    mean_str = f"{num_s.mean():.4g}"
                    std_str = f"{num_s.std():.4g}"

            column_details.append(
                {
                    "column_name": c,
                    "role": role,
                    "dtype_kind": dtype_kind,
                    "missing_count": missing_cnt,
                    "unique_count": unique_cnt,
                    "mean_value": mean_str,
                    "std_value": std_str,
                    "rationale": rationale,
                }
            )
            if role == "ml_input":
                allowed_features.append(c)
            else:
                quarantined_columns.append({"column_name": c, "role": role, "reason": rationale})

        total_missing = int(df.isna().sum().sum())
        return {
            "dataset_ref": dataset_ref,
            "dataset_name": display_name,
            "source_type": source_type,
            "total_rows": int(len(df)),
            "total_columns": int(len(cols)),
            "total_missing_cells": total_missing,
            "has_binary_label": has_valid_binary_label,
            "detected_label_column": detected_label_col,
            "allowed_feature_columns": allowed_features,
            "quarantined_columns": quarantined_columns,
            "columns": column_details,
            "label_policy_note": (
                "Labels (e.g. Fraud_Label / is_fraud), post-outcome fields (Fraud_Type), IDs, and raw timestamps "
                "are quarantined and NEVER passed to unsupervised preprocessing or anomaly model fitting."
            ),
        }

    def _compute_normalized_scores(self, raw_scores: np.ndarray) -> np.ndarray:
        """Maps raw unbounded anomaly scores onto an intuitive [0, 100] severity index (NOT fraud probability)."""
        s = np.asarray(raw_scores, dtype=float)
        if len(s) == 0:
            return s
        lo = float(np.percentile(s, 1))
        hi = float(np.percentile(s, 99.5))
        if hi <= lo + 1e-12:
            lo = float(np.min(s))
            hi = float(np.max(s))
        if hi <= lo + 1e-12:
            return np.zeros_like(s)
        scaled = np.clip((s - lo) / (hi - lo), 0.0, 1.0) * 100.0
        return np.round(scaled, 2)

    def _fit_and_score_algorithm(
        self,
        algo_id: str,
        X_proc: np.ndarray,
        contamination: float,
        n_neighbors: int,
        dbscan_min_samples: int,
        dbscan_eps: Optional[float],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Fits unsupervised detector strictly on preprocessed feature matrix X_proc (zero labels).
        Returns (raw_scores_higher_more_anomalous, is_anomaly_bool_arr, params_used).
        """
        n_samples, n_feats = X_proc.shape

        if algo_id == "local_outlier_factor":
            k = max(2, min(n_neighbors, max(n_samples - 1, 2)))
            lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
            preds = lof.fit_predict(X_proc)
            raw_scores = -np.asarray(lof.negative_outlier_factor_, dtype=float)
            is_anom = preds == -1
            return raw_scores, is_anom, {"n_neighbors": k, "contamination": contamination}

        if algo_id == "dbscan":
            min_samp = max(3, min(dbscan_min_samples, max(n_samples // 4, 3)))
            if dbscan_eps is not None and dbscan_eps > 0:
                eps_val = float(dbscan_eps)
                eps_source = "user_specified"
            else:
                k_nn = min(min_samp, max(n_samples - 1, 2))
                nn = NearestNeighbors(n_neighbors=k_nn).fit(X_proc)
                dists, _ = nn.kneighbors(X_proc)
                kth_dists = dists[:, -1]
                eps_val = float(np.quantile(kth_dists, max(0.50, 1.0 - contamination)))
                eps_val = max(eps_val, 1e-4)
                eps_source = f"adaptive_knn_q{round((1.0 - contamination) * 100, 1)}"

            db = DBSCAN(eps=eps_val, min_samples=min_samp)
            labels = db.fit_predict(X_proc)
            is_anom = labels == -1

            core_mask = np.zeros(n_samples, dtype=bool)
            if hasattr(db, "core_sample_indices_") and len(db.core_sample_indices_) > 0:
                core_mask[db.core_sample_indices_] = True
                core_pts = X_proc[core_mask]
                nn_core = NearestNeighbors(n_neighbors=1).fit(core_pts)
                core_dists, _ = nn_core.kneighbors(X_proc)
                raw_scores = core_dists[:, 0]
            else:
                nn_fallback = NearestNeighbors(n_neighbors=min(min_samp, max(n_samples - 1, 2))).fit(X_proc)
                d_fb, _ = nn_fallback.kneighbors(X_proc)
                raw_scores = d_fb[:, -1]

            n_clusters = len(set(labels) - {-1})
            return raw_scores, is_anom, {
                "eps": round(eps_val, 4),
                "eps_source": eps_source,
                "min_samples": min_samp,
                "clusters_found": int(n_clusters),
            }

        if algo_id == "pca_reconstruction":
            max_comp = max(1, min(n_feats - 1, n_samples - 1, 16))
            n_comp = max(1, min(max_comp, max(1, int(round(n_feats * 0.65)))))
            pca = PCA(n_components=n_comp, random_state=42)
            Z = pca.fit_transform(X_proc)
            X_rec = pca.inverse_transform(Z)
            sq_err = (X_proc - X_rec) ** 2
            raw_scores = np.mean(sq_err, axis=1)
            cutoff = float(np.quantile(raw_scores, max(0.50, 1.0 - contamination)))
            is_anom = raw_scores >= cutoff
            return raw_scores, is_anom, {
                "n_components": int(pca.n_components_),
                "explained_variance_pct": round(float(np.sum(pca.explained_variance_ratio_) * 100.0), 2),
                "score_cutoff_mse": round(cutoff, 4),
            }

        if algo_id == "one_class_svm":
            svm = OneClassSVM(kernel="rbf", gamma="scale", nu=contamination)
            preds = svm.fit_predict(X_proc)
            raw_scores = -np.asarray(svm.decision_function(X_proc), dtype=float)
            is_anom = preds == -1
            return raw_scores, is_anom, {"kernel": "rbf", "nu": contamination}

        raise ValueError(f"Unsupported unsupervised algorithm '{algo_id}'.")

    def _build_feature_baseline_stats(self, X_raw_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Computes dataset-wide non-label medians, IQRs, and categorical frequencies for explanations."""
        stats: Dict[str, Dict[str, Any]] = {}
        n_total = max(len(X_raw_df), 1)
        for col in X_raw_df.columns:
            if pd.api.types.is_numeric_dtype(X_raw_df[col]):
                s = pd.to_numeric(X_raw_df[col], errors="coerce").dropna()
                if len(s) == 0:
                    continue
                med = float(s.median())
                q25 = float(s.quantile(0.25))
                q75 = float(s.quantile(0.75))
                iqr = q75 - q25
                std = float(s.std()) if len(s) > 1 else 0.0
                scale = iqr if iqr > 1e-6 else (std if std > 1e-6 else max(abs(med) * 0.1, 1.0))
                stats[col] = {"kind": "numeric", "median": med, "scale": scale}
            else:
                vc = X_raw_df[col].fillna("MISSING").astype(str).value_counts()
                freqs = {k: float(v / n_total) for k, v in vc.items()}
                stats[col] = {"kind": "categorical", "freqs": freqs, "mode": str(vc.index[0]) if len(vc) else ""}
        return stats

    def _explain_row_anomaly(
        self,
        row: pd.Series,
        stats: Dict[str, Dict[str, Any]],
        norm_score: float,
        is_anomaly: bool,
        algo_display: str,
        top_k: int = 4,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Generates transparent per-row statistical deviation reasons (never claiming confirmed fraud)."""
        drivers: List[Dict[str, Any]] = []
        for col, meta in stats.items():
            val = row.get(col)
            if pd.isna(val):
                continue
            if meta["kind"] == "numeric":
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                z_dev = (fval - meta["median"]) / meta["scale"]
                abs_z = abs(z_dev)
                if abs_z >= 0.75:
                    direction = "ABOVE_TYPICAL" if z_dev > 0 else "BELOW_TYPICAL"
                    rel = "above" if z_dev > 0 else "below"
                    drivers.append(
                        {
                            "feature_name": col,
                            "observed_value": round(fval, 4),
                            "baseline_reference": f"median={meta['median']:.4g}",
                            "deviation_score": round(float(abs_z), 2),
                            "direction": direction,
                            "reason": (
                                f"{col} = {fval:,.4g} deviates {abs_z:.1f}x scale {rel} "
                                f"dataset median ({meta['median']:,.4g})."
                            ),
                        }
                    )
            else:
                sval = str(val)
                freq = meta["freqs"].get(sval, 0.0)
                if freq < 0.12:
                    rarity_score = round((1.0 - freq) * 3.0, 2)
                    drivers.append(
                        {
                            "feature_name": col,
                            "observed_value": sval,
                            "baseline_reference": f"freq={freq * 100:.1f}% (mode={meta['mode']})",
                            "deviation_score": rarity_score,
                            "direction": "RARE_CATEGORY",
                            "reason": (
                                f"Uncommon category {col} = '{sval}' appears in only {freq * 100:.1f}% "
                                f"of analyzed transactions (most common: '{meta['mode']}')."
                            ),
                        }
                    )

        drivers.sort(key=lambda d: d["deviation_score"], reverse=True)
        top_drivers = drivers[:top_k]

        if is_anomaly:
            if top_drivers:
                summary = (
                    f"Flagged as statistical anomaly by {algo_display} (severity {norm_score:.1f}/100): "
                    f"top deviation — {top_drivers[0]['reason']}"
                )
            else:
                summary = (
                    f"Flagged by {algo_display} (severity {norm_score:.1f}/100) due to combined multi-feature "
                    "density/boundary isolation rather than a single univariate extreme."
                )
        else:
            summary = (
                f"Within typical unlabelled pattern bounds under {algo_display} "
                f"(severity {norm_score:.1f}/100)."
            )
        return top_drivers, summary

    def run_analysis(
        self,
        run_id: str,
        dataset_ref: str,
        algo_id: str,
        selected_features: Optional[List[str]] = None,
        contamination: float = 0.05,
        max_rows: int = 3000,
        scaler_type: str = "robust",
        n_neighbors: int = 20,
        dbscan_min_samples: int = 6,
        dbscan_eps: Optional[float] = None,
        include_post_hoc_evaluation: bool = True,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Dict[str, Any]:
        """Executes strict label-free unsupervised anomaly analysis."""
        def _progress(pct: int, stage: str) -> None:
            if progress_cb:
                progress_cb(pct, stage)

        _progress(5, "Validating dataset & enforcing strict zero-label quarantine")
        if algo_id not in SUPPORTED_UNSUPERVISED_IDS:
            raise ValueError(f"Unsupported unsupervised algorithm '{algo_id}'.")

        csv_path, dataset_name, source_type = self.resolve_dataset_path(
            dataset_ref, owner_user_id=owner_user_id, is_admin=is_admin
        )
        df = pd.read_csv(csv_path, low_memory=False)
        if len(df) < 15:
            raise ValueError("Dataset must contain at least 15 rows for density/outlier analysis.")

        # 1. Inspect roles & quarantine all labels, leakage fields, IDs, and timestamps
        quarantined_reasons: Dict[str, str] = {}
        allowed_cols: List[str] = []
        metadata_cols: List[str] = []
        post_hoc_label_col: Optional[str] = None

        for c in df.columns:
            role, rationale = classify_column_role_for_unsupervised(c)
            if role == "quarantined_label":
                quarantined_reasons[c] = rationale
                if post_hoc_label_col is None:
                    ok, _, _ = validate_binary_target_series(df[c], c)
                    if ok:
                        post_hoc_label_col = c
            elif role == "quarantined_leakage":
                quarantined_reasons[c] = rationale
            elif role in ("identifier", "temporal_source"):
                quarantined_reasons[c] = rationale
                metadata_cols.append(c)
            elif role == "ml_input":
                if df[c].nunique(dropna=True) > 1:
                    allowed_cols.append(c)
                else:
                    quarantined_reasons[c] = "Constant / zero-variance column excluded automatically."

        if selected_features is not None:
            if len(selected_features) == 0:
                raise ValueError("Select at least one valid input feature for anomaly detection.")
            forbidden = [c for c in selected_features if c in quarantined_reasons]
            if forbidden:
                raise ValueError(
                    f"Unsupervised leakage guard blocked forbidden column(s): {forbidden}. "
                    "Labels (Fraud_Label), Fraud_Type, IDs, and raw timestamps cannot be fitted."
                )
            unknown = [c for c in selected_features if c not in set(allowed_cols)]
            if unknown:
                raise ValueError(f"Requested feature(s) missing or constant: {unknown}")
            feature_cols = list(selected_features)
        else:
            feature_cols = allowed_cols

        if not feature_cols:
            raise ValueError("No eligible unsupervised features remain after quarantine.")

        # Preserve original row number for traceability
        df = df.copy()
        df["_orig_row_number"] = np.arange(1, len(df) + 1)

        total_rows_available = len(df)
        if max_rows and len(df) > max_rows:
            df = df.iloc[:max_rows].reset_index(drop=True)

        # Hold back optional label ONLY for post-analysis diagnostic (NEVER enters X!)
        y_post_hoc: Optional[np.ndarray] = None
        if include_post_hoc_evaluation and post_hoc_label_col is not None:
            ok, _, mapped = validate_binary_target_series(df[post_hoc_label_col], post_hoc_label_col)
            if ok and mapped is not None:
                y_post_hoc = mapped.to_numpy()

        # 2. Construct STRICTLY unlabelled feature matrix X_raw
        _progress(20, "Building label-free feature matrix & fitting preprocessing")
        X_raw = df[feature_cols].copy()
        if "Last_Transaction_Gap_Minutes" in X_raw.columns:
            gap_num = pd.to_numeric(X_raw["Last_Transaction_Gap_Minutes"], errors="coerce")
            X_raw["is_first_sender_txn"] = (gap_num == 9999.0).astype(int)
            X_raw["Last_Transaction_Gap_Minutes"] = gap_num.where(gap_num != 9999.0, 0.0)

        # Double-check invariant: NO target or leakage column name can exist in X_raw
        for col_check in X_raw.columns:
            if col_check.strip().lower() in (CANDIDATE_TARGET_NAMES | ALL_POST_OUTCOME_LEAKAGE | ID_COL_NAMES):
                raise RuntimeError(f"Internal leakage invariant violation: '{col_check}' entered X_raw!")

        num_cols = [c for c in X_raw.columns if pd.api.types.is_numeric_dtype(X_raw[c])]
        cat_cols = [c for c in X_raw.columns if c not in num_cols]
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
                            ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False)),
                        ]
                    ),
                    cat_cols,
                )
            )

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        X_proc = preprocessor.fit_transform(X_raw)

        # 3. Execute selected unsupervised detector
        algo_meta = next(a for a in SUPPORTED_UNSUPERVISED_ALGORITHMS if a["algo_id"] == algo_id)
        _progress(45, f"Running {algo_meta['display_name']} (unlabelled fitting)")
        t0 = time.perf_counter()
        raw_scores, is_anom, params_used = self._fit_and_score_algorithm(
            algo_id=algo_id,
            X_proc=X_proc,
            contamination=contamination,
            n_neighbors=n_neighbors,
            dbscan_min_samples=dbscan_min_samples,
            dbscan_eps=dbscan_eps,
        )
        runtime_sec = round(time.perf_counter() - t0, 3)
        norm_scores = self._compute_normalized_scores(raw_scores)

        # 4. 2D PCA Projection strictly for Normal vs Anomaly visual clustering plot
        _progress(65, "Computing 2D projection & per-transaction deviation explanations")
        n_pc = min(2, X_proc.shape[1], X_proc.shape[0])
        if n_pc >= 2:
            pca_2d = PCA(n_components=2, random_state=42)
            coords_2d = pca_2d.fit_transform(X_proc)
            var_2d = [round(float(v * 100.0), 2) for v in pca_2d.explained_variance_ratio_]
        else:
            coords_2d = np.column_stack([X_proc[:, 0], np.zeros(len(X_proc))])
            var_2d = [100.0, 0.0]

        # 5. Explainability + CSV export generation
        stats = self._build_feature_baseline_stats(X_raw)

        id_col_lookup = next((c for c in df.columns if c.strip().lower() in {"transaction_id", "txn_id"}), None)
        sender_col_lookup = next((c for c in df.columns if c.strip().lower() == "sender_id"), None)
        receiver_col_lookup = next((c for c in df.columns if c.strip().lower() == "receiver_id"), None)
        ts_col_lookup = next((c for c in df.columns if c.strip().lower() in TIMESTAMP_COL_NAMES), None)
        amt_col_lookup = next(
            (c for c in df.columns if c.strip().lower() in {"amount", "transaction_amount_inr", "transaction_amount"}),
            None,
        )

        # Build detailed inspection records for top anomalies + representative normal records (and export all rows to CSV)
        order_desc = np.argsort(norm_scores)[::-1]
        anom_indices = [int(i) for i in order_desc if is_anom[i]]
        normal_indices = [int(i) for i in order_desc if not is_anom[i]]
        detail_indices = anom_indices[:200] + normal_indices[:100]

        records_for_ui: List[Dict[str, Any]] = []
        top_reason_by_row: Dict[int, str] = {}

        for idx in detail_indices:
            row_series = df.iloc[idx]
            x_row = X_raw.iloc[idx]
            drivers, summary = self._explain_row_anomaly(
                x_row, stats, float(norm_scores[idx]), bool(is_anom[idx]), algo_meta["display_name"]
            )
            top_reason_by_row[idx] = drivers[0]["reason"] if drivers else summary

            raw_snapshot = {
                c: (None if pd.isna(row_series[c]) else (float(row_series[c]) if isinstance(row_series[c], (np.floating, float)) else int(row_series[c]) if isinstance(row_series[c], (np.integer, int)) else str(row_series[c])))
                for c in feature_cols
            }
            records_for_ui.append(
                {
                    "row_number": int(row_series["_orig_row_number"]),
                    "transaction_id": str(row_series[id_col_lookup]) if id_col_lookup and not pd.isna(row_series[id_col_lookup]) else f"ROW_{int(row_series['_orig_row_number'])}",
                    "sender_id": str(row_series[sender_col_lookup]) if sender_col_lookup and not pd.isna(row_series[sender_col_lookup]) else None,
                    "receiver_id": str(row_series[receiver_col_lookup]) if receiver_col_lookup and not pd.isna(row_series[receiver_col_lookup]) else None,
                    "timestamp": str(row_series[ts_col_lookup]) if ts_col_lookup and not pd.isna(row_series[ts_col_lookup]) else None,
                    "amount": float(row_series[amt_col_lookup]) if amt_col_lookup and pd.notna(pd.to_numeric(row_series[amt_col_lookup], errors="coerce")) else None,
                    "anomaly_score": float(norm_scores[idx]),
                    "raw_anomaly_score": round(float(raw_scores[idx]), 5),
                    "is_anomaly": bool(is_anom[idx]),
                    "primary_reason": top_reason_by_row[idx],
                    "explanation_summary": summary,
                    "top_deviations": drivers,
                    "feature_values": raw_snapshot,
                }
            )

        # Build export CSV covering ALL analyzed rows (preserving no-label safety; never exporting target)
        _progress(85, "Writing anomaly export CSV & score distributions")
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "preprocessor.pkl").open("wb") as fh:
            pickle.dump(preprocessor, fh)

        export_df = pd.DataFrame()
        export_df["row_number"] = df["_orig_row_number"].astype(int)
        if id_col_lookup:
            export_df["transaction_id"] = df[id_col_lookup]
        if ts_col_lookup:
            export_df["timestamp"] = df[ts_col_lookup]
        if sender_col_lookup:
            export_df["sender_id"] = df[sender_col_lookup]
        if receiver_col_lookup:
            export_df["receiver_id"] = df[receiver_col_lookup]
        export_df["anomaly_score_0_to_100"] = norm_scores
        export_df["raw_anomaly_score"] = np.round(raw_scores, 6)
        export_df["is_anomaly"] = is_anom.astype(bool)
        export_df["primary_anomaly_reason"] = [
            top_reason_by_row.get(
                i,
                "Within typical unlabelled pattern bounds."
                if not is_anom[i]
                else self._explain_row_anomaly(X_raw.iloc[i], stats, float(norm_scores[i]), True, algo_meta["display_name"])[1],
            )
            for i in range(len(df))
        ]
        for fc in feature_cols:
            export_df[fc] = df[fc]

        export_csv_path = run_dir / "anomaly_results.csv"
        export_df.sort_values("anomaly_score_0_to_100", ascending=False).to_csv(export_csv_path, index=False)

        # Build histogram (10 bins 0..100)
        bins = np.linspace(0, 100, 11)
        hist_items: List[Dict[str, Any]] = []
        for b in range(10):
            lo, hi = float(bins[b]), float(bins[b + 1])
            if b == 9:
                in_bin = (norm_scores >= lo) & (norm_scores <= hi)
            else:
                in_bin = (norm_scores >= lo) & (norm_scores < hi)
            hist_items.append(
                {
                    "bin_label": f"{int(lo)}-{int(hi)}",
                    "normal_count": int(np.sum(in_bin & (~is_anom))),
                    "anomaly_count": int(np.sum(in_bin & is_anom)),
                }
            )

        # Build 2D scatter plot points (all anomalies up to 350 + sample of normal points up to 450)
        anom_idx_all = np.where(is_anom)[0]
        norm_idx_all = np.where(~is_anom)[0]
        if len(anom_idx_all) > 350:
            anom_sample = anom_idx_all[np.linspace(0, len(anom_idx_all) - 1, 350, dtype=int)]
        else:
            anom_sample = anom_idx_all
        if len(norm_idx_all) > 450:
            norm_sample = norm_idx_all[np.linspace(0, len(norm_idx_all) - 1, 450, dtype=int)]
        else:
            norm_sample = norm_idx_all

        scatter_points: List[Dict[str, Any]] = []
        for idx in np.concatenate([norm_sample, anom_sample]):
            scatter_points.append(
                {
                    "pc1": round(float(coords_2d[idx, 0]), 4),
                    "pc2": round(float(coords_2d[idx, 1]), 4),
                    "anomaly_score": float(norm_scores[idx]),
                    "is_anomaly": bool(is_anom[idx]),
                    "transaction_id": str(df.iloc[idx][id_col_lookup]) if id_col_lookup and not pd.isna(df.iloc[idx][id_col_lookup]) else f"ROW_{int(df.iloc[idx]['_orig_row_number'])}",
                }
            )

        # Optional strictly post-hoc diagnostic overlap (NEVER touched fit/scaling/thresholds)
        post_hoc_summary: Optional[Dict[str, Any]] = None
        if y_post_hoc is not None:
            valid_mask = ~np.isnan(y_post_hoc)
            if np.any(valid_mask):
                y_clean = y_post_hoc[valid_mask].astype(int)
                a_clean = is_anom[valid_mask]
                both_fraud_anom = int(np.sum((y_clean == 1) & a_clean))
                total_fraud = int(np.sum(y_clean == 1))
                total_gen = int(np.sum(y_clean == 0))
                flagged_gen = int(np.sum((y_clean == 0) & a_clean))
                flagged_tot = int(np.sum(a_clean))
                post_hoc_summary = {
                    "label_column": post_hoc_label_col,
                    "flagged_total": flagged_tot,
                    "flagged_true_fraud_overlap": both_fraud_anom,
                    "flagged_genuine_outliers": flagged_gen,
                    "fraud_capture_rate_pct": round((both_fraud_anom / max(total_fraud, 1)) * 100.0, 2),
                    "anomaly_precision_vs_label_pct": round((both_fraud_anom / max(flagged_tot, 1)) * 100.0, 2),
                    "genuine_false_alarm_rate_pct": round((flagged_gen / max(total_gen, 1)) * 100.0, 2),
                    "note": (
                        f"Post-Hoc Diagnostic Only: '{post_hoc_label_col}' played ZERO role in feature scaling, "
                        "fitting, hyperparameter choice, or anomaly flagging. Genuine outliers often reflect "
                        "unusual but legitimate behavior (e.g. high-value legitimate transfers)."
                    ),
                }

        anomaly_count = int(np.sum(is_anom))
        normal_count = int(len(df) - anomaly_count)
        anomaly_pct = round((anomaly_count / max(len(df), 1)) * 100.0, 2)

        distinction_note = (
            f"{algo_meta['display_name']} flagged {anomaly_count:,} of {len(df):,} transactions ({anomaly_pct:.2f}%) "
            "as statistical anomalies without seeing any fraud labels. An anomaly score measures statistical rarity "
            "or density isolation — NOT a fraud probability and NOT proof of fraudulent intent."
        )

        record = {
            "run_id": run_id,
            "status": "completed",
            "progress_pct": 100,
            "current_stage": "Anomaly analysis completed",
            "dataset_ref": dataset_ref,
            "dataset_name": dataset_name,
            "source_type": source_type,
            "algo_id": algo_id,
            "algo_name": algo_meta["display_name"],
            "algo_family": algo_meta["family"],
            "runtime_sec": runtime_sec,
            "rows_available": int(total_rows_available),
            "rows_analyzed": int(len(df)),
            "anomaly_count": anomaly_count,
            "normal_count": normal_count,
            "anomaly_rate_pct": anomaly_pct,
            "mean_anomaly_score": round(float(np.mean(norm_scores)), 2),
            "max_anomaly_score": round(float(np.max(norm_scores)), 2),
            "contamination": contamination,
            "scaler_type": scaler_type,
            "params_used": params_used,
            "used_labels_during_fit": False,
            "selected_features": feature_cols,
            "quarantined_columns": [
                {"column_name": k, "reason": v} for k, v in quarantined_reasons.items()
            ],
            "pca_variance_explained_pct": var_2d,
            "score_histogram": hist_items,
            "scatter_points": scatter_points,
            "transactions": records_for_ui,
            "post_hoc_overlap": post_hoc_summary,
            "summary_narrative": distinction_note,
            "export_csv_path": str(export_csv_path),
            "experimental_only": True,
            "production_registered": False,
            "disclaimer": UNSUPERVISED_DISCLAIMER,
        }

        with (run_dir / "run_record.json").open("w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)

        return record
