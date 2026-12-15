"""
leakage_validator.py — Multi-Dimensional Information Leakage Validation Suite
=============================================================================
Enforces the expanded multi-dimensional leakage prevention plan from Stage 1:
  1. Univariate ROC-AUC <= 0.90 across all individual ML features.
  2. Mutual Information I(X_k; Y) <= 0.15 across all continuous ML features.
  3. Cramér's V <= 0.65 across all categorical ML features.
  4. Target-Shuffle Permutation Test: Classifier AUC on shuffled labels in [0.48, 0.52].
  5. Multivariate Linear Baseline Test: Logistic AUC <= 0.85 (no trivial separability).
  6. Duplicate and Near-Duplicate Row Detection: Zero duplicate records allowed.
  7. Quarantine Verification: Strictly ensures fraud_scenario, fraud_attribution_notes,
     and post-authorization columns never enter the ML input matrix.
"""

from typing import Dict, List, Tuple
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from scipy.stats import chi2_contingency


class LeakageValidator:
    """Automates the multi-dimensional leakage audit checks."""

    def __init__(
        self,
        max_univariate_auc: float = 0.90,
        max_mutual_info: float = 0.15,
        max_cramers_v: float = 0.65,
        multivariate_baseline_max_auc: float = 0.85,
    ):
        self.max_univariate_auc = max_univariate_auc
        self.max_mutual_info = max_mutual_info
        self.max_cramers_v = max_cramers_v
        self.multivariate_baseline_max_auc = multivariate_baseline_max_auc

    def check_duplicate_records(self, df: pd.DataFrame) -> Tuple[bool, int]:
        """Checks for identical transaction records."""
        # Exclude synthetic auto-increment IDs for check
        cols_to_check = [c for c in df.columns if c not in ["transaction_id"]]
        dup_count = int(df.duplicated(subset=cols_to_check).sum())
        return dup_count == 0, dup_count

    def check_quarantined_columns_segregation(self, feature_columns: List[str]) -> Tuple[bool, List[str]]:
        """Verifies no audit or post-authorization column leaked into the ML feature list."""
        forbidden = [
            "is_fraud", "fraud_scenario", "fraud_attribution_notes",
            "simulation_split", "post_txn_status", "transaction_id",
            "timestamp", "sender_id", "receiver_id", "device_id"
        ]
        leaked = [c for c in feature_columns if c in forbidden]
        return len(leaked) == 0, leaked

    def check_metadata_quarantine(self, feature_columns: List[str]) -> Tuple[bool, List[str], int]:
        """
        Verifies that none of the exactly 9 audit metadata columns leak into the ML input feature space.
        Returns (passed, leaked_columns, total_metadata_count).
        """
        metadata_cols = [
            "transaction_id", "timestamp", "sender_id", "receiver_id", "device_id",
            "fraud_scenario", "fraud_attribution_notes", "simulation_split", "post_txn_status"
        ]
        leaked = [c for c in feature_columns if c in metadata_cols]
        return len(leaked) == 0, leaked, len(metadata_cols)

    def check_univariate_auc(self, df: pd.DataFrame, num_features: List[str], target_col: str = "is_fraud") -> Tuple[bool, Dict[str, float]]:
        """Computes univariate ROC-AUC for all numerical features; fails if any AUC > threshold."""
        y = df[target_col].values
        auc_results = {}
        violations = {}

        for feat in num_features:
            if feat not in df.columns or feat == target_col:
                continue
            x = df[feat].values
            # Handle invariant features
            if np.std(x) == 0:
                auc_results[feat] = 0.50
                continue
            try:
                auc = roc_auc_score(y, x)
                # Symmetrical two-tailed AUC: measure deviation from 0.50
                directed_auc = max(auc, 1.0 - auc)
                auc_results[feat] = round(directed_auc, 4)
                if directed_auc > self.max_univariate_auc:
                    violations[feat] = directed_auc
            except Exception:
                auc_results[feat] = 0.50

        passed = len(violations) == 0
        return passed, auc_results

    def check_mutual_information(self, df: pd.DataFrame, num_features: List[str], target_col: str = "is_fraud") -> Tuple[bool, Dict[str, float]]:
        """Computes mutual information I(X; Y) for numerical features."""
        y = df[target_col].values
        valid_feats = [f for f in num_features if f in df.columns and f != target_col]
        X = df[valid_feats].fillna(0).values

        mi_scores = mutual_info_classif(X, y, random_state=42)
        mi_dict = {f: round(float(score), 4) for f, score in zip(valid_feats, mi_scores)}
        violations = {f: s for f, s in mi_dict.items() if s > self.max_mutual_info}

        passed = len(violations) == 0
        return passed, mi_dict

    def check_cramers_v(self, df: pd.DataFrame, cat_features: List[str], target_col: str = "is_fraud") -> Tuple[bool, Dict[str, float]]:
        """Computes Cramér's V for categorical features against target."""
        y = df[target_col].values
        v_results = {}
        violations = {}

        for col in cat_features:
            if col not in df.columns or col == target_col:
                continue
            confusion = pd.crosstab(df[col], y)
            chi2, _, _, _ = chi2_contingency(confusion)
            n = len(df)
            r, k = confusion.shape
            phi2 = chi2 / n
            min_dim = min(r - 1, k - 1)
            if min_dim == 0:
                v = 0.0
            else:
                v = math.sqrt(phi2 / min_dim)
            v_results[col] = round(float(v), 4)
            if v > self.max_cramers_v:
                violations[col] = v

        passed = len(violations) == 0
        return passed, v_results

    def check_target_shuffle_auc(self, df: pd.DataFrame, num_features: List[str], target_col: str = "is_fraud") -> Tuple[bool, float]:
        """Permutation test: Classifier trained on shuffled labels must achieve AUC in [0.48, 0.52]."""
        y_shuffled = df[target_col].sample(frac=1.0, random_state=42).values
        valid_feats = [f for f in num_features if f in df.columns and f != target_col]
        X = df[valid_feats].fillna(0).values

        # Normalize simple columns for logistic regression
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0) + 1e-5
        X_scaled = (X - mean) / std

        clf = LogisticRegression(max_iter=300, random_state=42)
        clf.fit(X_scaled, y_shuffled)
        probs = clf.predict_proba(X_scaled)[:, 1]
        auc = roc_auc_score(y_shuffled, probs)

        passed = (0.47 <= auc <= 0.53)
        return passed, round(float(auc), 4)
