"""
schema_validator.py — Schema Integrity and Quarantined Metadata Validator
========================================================================
Validates that generated datasets strictly adhere to the 57-column specification
defined in configs/dataset_config.json and docs/feature_dictionary.md.

Verification Checks:
  1. Column count is exactly 57.
  2. Column names and ordering exactly match the schema specification.
  3. No null/NaN values in any column.
  4. Exactly 47 pre-authorization features designated for ML.
  5. Exactly 10 columns quarantined from ML input (1 target + 9 audit metadata).
  6. Telemetry tiers (Application-Level vs Simulated Network-Level) properly categorized.
"""

from typing import Dict, List, Tuple
import json
from pathlib import Path
import pandas as pd
import numpy as np


class SchemaValidator:
    """Enforces strict schema compliance against configs/dataset_config.json."""

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent.parent / "configs" / "dataset_config.json"
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.expected_columns = [col["name"] for col in self.config["feature_schema"]]
        self.ml_columns = [col["name"] for col in self.config["feature_schema"] if col["allowed_as_ml_input"]]
        self.quarantined_columns = self.config["acceptance_criteria"]["quarantined_columns"]
        self.target_column = self.config["dataset_metadata"].get("target_column", "is_fraud")
        self.audit_metadata_columns = [c for c in self.quarantined_columns if c != self.target_column]
        self.network_telemetry_cols = [
            col["name"] for col in self.config["feature_schema"]
            if col.get("telemetry_tier") == "simulated_network_level"
        ]

    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Runs full schema validation on a generated DataFrame.
        Returns (is_valid, list_of_errors).
        """
        errors = []

        # 1. Total column count
        if df.shape[1] != 57:
            errors.append(f"Column count mismatch: Expected 57, got {df.shape[1]}.")

        # 2. Column ordering
        if list(df.columns) != self.expected_columns:
            missing = set(self.expected_columns) - set(df.columns)
            extra = set(df.columns) - set(self.expected_columns)
            if missing:
                errors.append(f"Missing columns ({len(missing)}): {list(missing)[:5]}")
            if extra:
                errors.append(f"Unexpected extra columns ({len(extra)}): {list(extra)[:5]}")
            if not missing and not extra and list(df.columns) != self.expected_columns:
                errors.append("Column sequence does not match master schema ordering.")

        # 3. Missing values
        null_counts = df.isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0]
        if len(cols_with_nulls) > 0:
            errors.append(f"Null values detected in columns: {dict(cols_with_nulls)}")

        # 4. ML column count
        if len(self.ml_columns) != 47:
            errors.append(f"Expected 47 ML columns in schema, got {len(self.ml_columns)}.")
        if len(self.audit_metadata_columns) != 9:
            errors.append(f"Expected 9 audit metadata columns, got {len(self.audit_metadata_columns)}.")

        # 5. Quarantined columns presence
        for q_col in self.quarantined_columns:
            if q_col not in df.columns:
                errors.append(f"Required quarantined audit column '{q_col}' missing from DataFrame.")

        # 6. Network telemetry features
        for net_col in self.network_telemetry_cols:
            if net_col not in df.columns:
                errors.append(f"Network telemetry column '{net_col}' missing.")

        # 7. Target column validation
        if "is_fraud" in df.columns:
            unique_targets = set(df["is_fraud"].unique())
            if not unique_targets.issubset({0, 1}):
                errors.append(f"Invalid target values: {unique_targets}. Expected subset of {{0, 1}}.")

        is_valid = len(errors) == 0
        return is_valid, errors
