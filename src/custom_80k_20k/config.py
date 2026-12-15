"""Configuration loader and schema validator for the custom 80k/20k pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "custom_80k_20k_config.json"
)


@dataclass(frozen=True)
class CustomDatasetConfig:
    """Immutable configuration wrapper for the 38-column custom_80k_20k pipeline."""

    raw: dict[str, Any]
    repo_root: Path

    @property
    def paths(self) -> dict[str, Path]:
        return {k: self.repo_root / v for k, v in self.raw["paths"].items()}

    @property
    def expected_columns(self) -> list[str]:
        return list(self.raw["raw_schema"]["expected_columns"])

    @property
    def column_roles(self) -> dict[str, Any]:
        return self.raw["column_roles"]

    @property
    def target_column(self) -> str:
        return str(self.column_roles["target"])

    @property
    def excluded_columns(self) -> set[str]:
        """Columns that must never enter model feature matrices."""
        roles = self.column_roles
        excluded = {roles["target"]}
        for key in (
            "audit_metadata",
            "post_transaction_excluded",
            "identifiers",
            "temporal_source",
        ):
            excluded.update(roles[key])
        return excluded

    def get_feature_groups(self, tier: str = "tier1_app_behavioral") -> dict[str, list[str]]:
        """Return numerical, binary, and categorical feature lists for a feature tier."""
        tiers = self.raw["feature_tiers"]
        if tier not in tiers:
            raise ValueError(f"Unknown feature tier '{tier}'. Expected one of {sorted(tiers)}.")

        include_receiver = bool(tiers[tier]["include_receiver_intel"])
        roles = self.column_roles
        derived = self.raw["derived_causal_features"]

        numerical = list(roles["numerical_pre_auth"]) + [
            "hour_of_day",
            "day_of_week",
        ]
        binary = list(roles["binary_pre_auth"]) + [
            "is_weekend",
            "is_first_sender_txn",
        ]
        categorical = list(roles["categorical_pre_auth"])

        if include_receiver:
            numerical.extend(roles["receiver_intel_numerical"])
            binary.extend(roles["receiver_intel_binary"])

        # Sanity guarantee against configuration drift
        all_selected = set(numerical) | set(binary) | set(categorical)
        overlap = all_selected & self.excluded_columns
        if overlap:
            raise AssertionError(f"Quarantined columns leaked into feature config: {sorted(overlap)}")

        _ = derived  # Referenced to ensure key presence in validated config
        return {
            "numerical": numerical,
            "binary": binary,
            "categorical": categorical,
        }

    def validate_raw_dataframe(self, df: pd.DataFrame) -> None:
        """Verify exact 38-column schema compatibility before preprocessing."""
        expected = self.expected_columns
        actual = list(df.columns)
        if actual != expected:
            missing = [c for c in expected if c not in actual]
            extra = [c for c in actual if c not in expected]
            raise ValueError(
                f"Raw DataFrame schema mismatch. Missing={missing}, Extra={extra}, "
                f"ExpectedLen={len(expected)}, ActualLen={len(actual)}"
            )


def load_custom_config(config_path: str | Path | None = None) -> CustomDatasetConfig:
    """Load and validate custom_80k_20k_config.json."""
    resolved = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with resolved.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    repo_root = resolved.resolve().parents[1]
    return CustomDatasetConfig(raw=raw, repo_root=repo_root)
