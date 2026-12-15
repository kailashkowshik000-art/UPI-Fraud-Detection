"""Isolated training, resampling (SMOTENC), calibration, and metrics utilities for custom_80k_20k."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from xgboost import XGBClassifier

from src.custom_80k_20k.config import CustomDatasetConfig, load_custom_config
from src.custom_80k_20k.preprocessing import CustomFeaturePipeline, derive_causal_features

RANDOM_SEED = 42


@dataclass
class SmotencFeaturePipeline:
    """Fits scaling/encoding strictly on raw_train_df and applies SMOTENC only to training folds."""

    tier: str = "tier1_app_behavioral"
    sampling_strategy: float | str = 0.5
    random_state: int = RANDOM_SEED
    config: CustomDatasetConfig = field(default_factory=load_custom_config)

    _eval_pipeline: CustomFeaturePipeline | None = field(default=None, init=False, repr=False)
    _num_scaler: RobustScaler | None = field(default=None, init=False, repr=False)
    _ord_encoder: OrdinalEncoder | None = field(default=None, init=False, repr=False)
    _ohe_from_ordinal: OneHotEncoder | None = field(default=None, init=False, repr=False)
    _feature_names: list[str] = field(default_factory=list, init=False, repr=False)

    def fit_resample(self, raw_train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Fit encoders strictly on raw_train_df and return SMOTENC-resampled (X_df, y_ser)."""
        groups = self.config.get_feature_groups(self.tier)
        enriched = derive_causal_features(raw_train_df, self.config)
        y_ser = raw_train_df[self.config.target_column].astype(np.int64).reset_index(drop=True)

        # Standard evaluation pipeline preserves exact column alignment for val/test transforms
        self._eval_pipeline = CustomFeaturePipeline(tier=self.tier, config=self.config)
        self._eval_pipeline.fit(raw_train_df)
        self._feature_names = self._eval_pipeline.feature_names

        num_cols = groups["numerical"]
        bin_cols = groups["binary"]
        cat_cols = groups["categorical"]

        self._num_scaler = RobustScaler()
        x_num = self._num_scaler.fit_transform(enriched[num_cols].to_numpy(dtype=np.float64))
        x_bin = enriched[bin_cols].to_numpy(dtype=np.float64)

        self._ord_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        )
        x_cat_ord = self._ord_encoder.fit_transform(enriched[cat_cols])

        # SMOTENC treats both binary flags and ordinal-encoded categories as categorical indices
        x_pre_smote = np.hstack([x_num, x_bin, x_cat_ord])
        n_num = len(num_cols)
        n_bin = len(bin_cols)
        n_cat = len(cat_cols)
        cat_indices = list(range(n_num, n_num + n_bin + n_cat))

        smote = SMOTENC(
            categorical_features=cat_indices,
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
        )
        with joblib.parallel_backend("threading", n_jobs=4):
            x_res, y_res = smote.fit_resample(x_pre_smote, y_ser.to_numpy())

        x_res_num = x_res[:, :n_num]
        x_res_bin = x_res[:, n_num : n_num + n_bin]
        x_res_cat_ord = np.rint(x_res[:, n_num + n_bin :]).astype(np.int64)

        # Match categories ordering of CustomFeaturePipeline's OneHotEncoder
        cats_categories = [np.arange(len(c)) for c in self._ord_encoder.categories_]
        self._ohe_from_ordinal = OneHotEncoder(
            categories=cats_categories,
            handle_unknown="ignore",
            sparse_output=False,
        )
        self._ohe_from_ordinal.fit(x_cat_ord)
        x_res_cat_ohe = self._ohe_from_ordinal.transform(x_res_cat_ord)

        x_res_full = np.hstack([x_res_num, x_res_bin, x_res_cat_ohe])
        x_df = pd.DataFrame(x_res_full, columns=self._feature_names)
        y_out = pd.Series(y_res.astype(np.int64), name=self.config.target_column)
        return x_df, y_out

    def transform(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Transform validation/test partitions without resampling."""
        if self._eval_pipeline is None:
            raise RuntimeError("SmotencFeaturePipeline must call fit_resample() before transform().")
        return self._eval_pipeline.transform(raw_df)

    @property
    def eval_pipeline(self) -> CustomFeaturePipeline:
        if self._eval_pipeline is None:
            raise RuntimeError("Pipeline not fitted yet.")
        return self._eval_pipeline


def build_model(model_name: str, strategy: str, y_train: np.ndarray) -> Any:
    """Construct one of the 5 benchmark classifiers for cost-sensitive or SMOTENC training."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos = float(n_neg / max(n_pos, 1))
    use_class_weights = strategy == "cost_sensitive"

    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1500,
            C=1.0,
            class_weight="balanced" if use_class_weights else None,
            random_state=RANDOM_SEED,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            class_weight="balanced_subsample" if use_class_weights else None,
            n_jobs=4,
            random_state=RANDOM_SEED,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos if use_class_weights else 1.0,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=4,
            random_state=RANDOM_SEED,
        )
    if model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=400,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced" if use_class_weights else None,
            n_jobs=4,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
    if model_name == "catboost":
        return CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_pos if use_class_weights else 1.0,
            eval_metric="PRAUC",
            random_seed=RANDOM_SEED,
            thread_count=4,
            verbose=0,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select probability threshold maximizing F1 strictly on validation labels."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def find_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> float:
    """Select threshold minimizing operational fraud cost (FN weight vs FP weight)."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best_thr = 0.5
    best_cost = float("inf")
    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost:
            best_cost = cost
            best_thr = float(thr)
    return best_thr


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    """Compute highest recall achievable while keeping FPR <= max_fpr."""
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    fprs = fp_cum / n_neg
    valid = np.where(fprs <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tp_cum[valid[-1]] / n_pos)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute full ranking, thresholded, calibration, and confusion matrix metrics."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "recall_at_1pct_fpr": round(recall_at_fpr(y_true, y_prob, 0.01), 6),
        "recall_at_2pct_fpr": round(recall_at_fpr(y_true, y_prob, 0.02), 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "support_pos": int((y_true == 1).sum()),
        "support_neg": int((y_true == 0).sum()),
    }


def extract_feature_importance(model_name: str, model: Any, feature_names: list[str]) -> pd.DataFrame:
    """Return normalized descending feature importances for any of the 5 benchmark models."""
    if model_name == "logistic_regression":
        raw_imp = np.abs(model.coef_[0])
    elif model_name in ("random_forest", "xgboost", "lightgbm"):
        raw_imp = np.asarray(model.feature_importances_, dtype=np.float64)
    elif model_name == "catboost":
        raw_imp = np.asarray(model.get_feature_importance(), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported model_name for importance: {model_name}")

    total = float(raw_imp.sum())
    norm_imp = raw_imp / total if total > 0 else raw_imp
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "raw_importance": raw_imp,
                "normalized_importance": norm_imp,
            }
        )
        .sort_values("normalized_importance", ascending=False)
        .reset_index(drop=True)
    )


def save_artifact_bundle(
    output_dir: Path,
    bundle_name: str,
    model: Any,
    pipeline: CustomFeaturePipeline,
    metadata: dict[str, Any],
) -> None:
    """Persist trained model, preprocessing pipeline, and metadata under models/custom_80k_20k/."""
    bundle_dir = output_dir / bundle_name
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, bundle_dir / "model.joblib")
    joblib.dump(pipeline, bundle_dir / "preprocessor.joblib")
    with (bundle_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
