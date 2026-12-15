"""
services/preprocessing_service.py — Transaction Preprocessing Pipeline
======================================================================
Transforms raw client payloads into scaled, one-hot encoded feature matrices
strictly conforming to Stage 4 RobustScaler medians/IQRs and categorical mappings.
Enforces exclusion of audit metadata and conditional validation of network telemetry.
"""

from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np
from fastapi import HTTPException

from src.backend.core.model_loader import model_registry
from src.backend.schemas.transaction import TransactionPayload
from src.backend.core.logging_config import logger


class PreprocessingService:
    """Handles online scaling, dummy encoding, and feature alignment."""

    def __init__(self):
        self._metadata_cols = [
            "transaction_id", "timestamp", "sender_id", "receiver_id", "device_id",
            "fraud_scenario", "fraud_attribution_notes", "simulation_split", "post_txn_status"
        ]

    def _validate_telemetry_requirements(
        self,
        payload_dict: Dict[str, Any],
        feature_group: str
    ) -> None:
        """Ensures central network features are explicitly provided when required."""
        if feature_group == "combined":
            missing = []
            if payload_dict.get("receiver_inflow_to_outflow_ratio_24h") is None:
                missing.append("receiver_inflow_to_outflow_ratio_24h")
            if payload_dict.get("receiver_distinct_senders_last_24h") is None:
                missing.append("receiver_distinct_senders_last_24h")

            if missing:
                err_msg = (
                    f"Combined clearing house models require central network telemetry: {missing}. "
                    "In client application environments (PSP), select an Application-Only model "
                    "(e.g. 'optimized_lightgbm_app') or provide verified clearing house telemetry."
                )
                logger.warning(f"Validation rejection: {err_msg}")
                raise HTTPException(status_code=422, detail=err_msg)

    def preprocess_payload(
        self,
        payload: TransactionPayload,
        feature_group: str
    ) -> pd.DataFrame:
        """Transforms a single TransactionPayload into a 1-row DataFrame aligned with the model."""
        return self.preprocess_payloads_batch([payload], feature_group)

    def preprocess_payloads_batch(
        self,
        payloads: List[TransactionPayload],
        feature_group: str
    ) -> pd.DataFrame:
        """
        Transforms a batch of TransactionPayload objects into an aligned DataFrame.
        Guarantees that no audit metadata enters the model and column order is exact.
        """
        raw_dicts = []
        for p in payloads:
            p_dict = p.model_dump()
            self._validate_telemetry_requirements(p_dict, feature_group)
            raw_dicts.append(p_dict)

        df_raw = pd.DataFrame(raw_dicts)

        # 1. Strictly drop any client-supplied tracking metadata
        for m in self._metadata_cols:
            if m in df_raw.columns:
                df_raw.drop(columns=[m], inplace=True)

        proc_meta = model_registry.preprocessing_metadata
        feat_mapping = model_registry.feature_mapping
        scaling_info = proc_meta["scaling"]

        # 2. Continuous numerical scaling with frozen RobustScaler parameters
        num_cols = scaling_info["numerical_features_scaled"]
        medians = scaling_info["center_medians"]
        iqrs = scaling_info["scale_iqrs"]

        num_scaled_df = pd.DataFrame(index=df_raw.index)
        for col in num_cols:
            if col in ["receiver_inflow_to_outflow_ratio_24h", "receiver_distinct_senders_last_24h"]:
                if feature_group != "combined":
                    continue  # Not needed for application-only models

            val_series = df_raw[col].astype(float)
            med = medians[col]
            iqr = iqrs[col]
            scale_val = iqr if iqr > 1e-6 else 1.0
            num_scaled_df[col] = (val_series - med) / scale_val

        # 3. Binary risk markers (unscaled 0/1 integers)
        bin_cols = feat_mapping["binary_features"]
        bin_df = df_raw[bin_cols].astype(int)

        # 4. Categorical one-hot dummy encoding matching frozen Stage 4 mappings
        cat_encoded_dfs = []
        for cat_col, mapping in feat_mapping["categorical_mappings"].items():
            expected_dummies = mapping["encoded_columns"]
            actual_dummies = pd.get_dummies(df_raw[cat_col], prefix=cat_col, dtype=int)
            # Impute 0 for any missing dummy category
            for d in expected_dummies:
                if d not in actual_dummies.columns:
                    actual_dummies[d] = 0
            actual_dummies = actual_dummies[expected_dummies]
            cat_encoded_dfs.append(actual_dummies)

        # 5. Concatenate numerical, binary, and one-hot features
        encoded_full = pd.concat([num_scaled_df, bin_df] + cat_encoded_dfs, axis=1)

        # 6. Align and slice to the target feature set
        if feature_group == "application_only":
            target_features = model_registry.feature_names_app
        elif feature_group == "combined":
            target_features = model_registry.feature_names_combined
        else:
            raise ValueError(f"Unknown feature_group '{feature_group}'.")

        # Verify all target features exist in encoded_full
        for f in target_features:
            if f not in encoded_full.columns:
                raise ValueError(f"Feature pipeline anomaly: missing expected feature '{f}'")

        aligned_df = encoded_full[target_features]
        return aligned_df


preprocessing_service = PreprocessingService()
