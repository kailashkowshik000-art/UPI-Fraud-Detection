"""Causal feature engineering, chronological splitting, and leakage-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.custom_80k_20k.config import CustomDatasetConfig, load_custom_config


def derive_causal_features(
    df: pd.DataFrame,
    config: CustomDatasetConfig | None = None,
) -> pd.DataFrame:
    """Derive row-wise causal temporal features and sentinel flags without future leakage."""
    cfg = config or load_custom_config()
    cfg.validate_raw_dataframe(df)

    out = df.copy()
    ts = pd.to_datetime(out[cfg.raw["splitting"]["timestamp_column"]], errors="raise")

    out["hour_of_day"] = ts.dt.hour.astype(np.int64)
    out["day_of_week"] = ts.dt.dayofweek.astype(np.int64)
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(np.int64)

    sentinel_spec = cfg.raw["derived_causal_features"]["sentinel_flags"]["is_first_sender_txn"]
    gap_col = sentinel_spec["source_column"]
    sentinel_val = float(sentinel_spec["sentinel_value"])
    replacement_val = float(sentinel_spec["clipped_gap_replacement"])

    is_first = np.isclose(out[gap_col].astype(float), sentinel_val)
    out["is_first_sender_txn"] = is_first.astype(np.int64)
    out[gap_col] = np.where(is_first, replacement_val, out[gap_col].astype(float))

    return out


def chronological_split(
    df: pd.DataFrame,
    config: CustomDatasetConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split training data strictly by Transaction_Date windows (default 60d/15d/15d)."""
    cfg = config or load_custom_config()
    split_cfg = cfg.raw["splitting"]
    ts_col = split_cfg["timestamp_column"]
    date_col = split_cfg["date_column"]

    sorted_df = df.copy()
    sorted_df["_parsed_ts"] = pd.to_datetime(sorted_df[ts_col], errors="raise")
    sorted_df = sorted_df.sort_values(["_parsed_ts", "Transaction_ID"]).reset_index(drop=True)

    unique_dates = sorted(sorted_df[date_col].unique())
    train_days = int(split_cfg["train_window_days"])
    val_days = int(split_cfg["val_window_days"])
    test_days = int(split_cfg["internal_test_window_days"])

    if len(unique_dates) < train_days + val_days + test_days:
        raise ValueError(
            f"Expected at least {train_days + val_days + test_days} unique dates, got {len(unique_dates)}."
        )

    train_dates = set(unique_dates[:train_days])
    val_dates = set(unique_dates[train_days : train_days + val_days])
    test_dates = set(unique_dates[train_days + val_days : train_days + val_days + test_days])

    train_df = sorted_df[sorted_df[date_col].isin(train_dates)].drop(columns=["_parsed_ts"]).reset_index(drop=True)
    val_df = sorted_df[sorted_df[date_col].isin(val_dates)].drop(columns=["_parsed_ts"]).reset_index(drop=True)
    test_df = sorted_df[sorted_df[date_col].isin(test_dates)].drop(columns=["_parsed_ts"]).reset_index(drop=True)
    return train_df, val_df, test_df


@dataclass
class CustomFeaturePipeline:
    """Leakage-guarded ColumnTransformer wrapper for the custom_80k_20k feature space."""

    tier: str = "tier1_app_behavioral"
    config: CustomDatasetConfig = field(default_factory=load_custom_config)
    _transformer: ColumnTransformer | None = field(default=None, init=False, repr=False)
    _feature_names: list[str] = field(default_factory=list, init=False, repr=False)

    def _build_transformer(self) -> ColumnTransformer:
        groups = self.config.get_feature_groups(self.tier)
        self._assert_no_quarantined_inputs(groups)

        return ColumnTransformer(
            transformers=[
                ("num", RobustScaler(), groups["numerical"]),
                ("bin", "passthrough", groups["binary"]),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    groups["categorical"],
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    def _assert_no_quarantined_inputs(self, groups: dict[str, list[str]]) -> None:
        selected = set(groups["numerical"]) | set(groups["binary"]) | set(groups["categorical"])
        leaked = selected & self.config.excluded_columns
        if leaked:
            raise RuntimeError(f"Blocked attempt to include quarantined columns: {sorted(leaked)}")

    def fit(self, raw_train_df: pd.DataFrame) -> "CustomFeaturePipeline":
        """Fit scaling and encoding parameters strictly on a training dataframe."""
        enriched = derive_causal_features(raw_train_df, self.config)
        self._transformer = self._build_transformer()
        self._transformer.fit(enriched)
        self._feature_names = [str(name) for name in self._transformer.get_feature_names_out()]
        return self

    def transform(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Transform a split into model features X and binary target y without refitting."""
        if self._transformer is None:
            raise RuntimeError("CustomFeaturePipeline must be fitted before calling transform().")

        enriched = derive_causal_features(raw_df, self.config)
        matrix = self._transformer.transform(enriched)
        x_df = pd.DataFrame(matrix, columns=self._feature_names, index=raw_df.index)
        y_ser = raw_df[self.config.target_column].astype(np.int64)
        return x_df, y_ser

    def fit_transform(self, raw_train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Fit on raw_train_df and return transformed features and target."""
        self.fit(raw_train_df)
        return self.transform(raw_train_df)

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)
