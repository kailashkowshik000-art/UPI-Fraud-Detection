"""
services/csv_feature_mapper.py — Flexible CSV Ingestion & Feature Mapping Engine
================================================================================
Normalizes variable-column CSV files, maps recognized aliases to canonical Stage 4
UPI features, computes supported derived features without fabricating missing
source data, validates data types/nulls/duplicates, and aligns the output to
the exact feature vector expected by each registered ML model.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry


# Canonical metadata columns (never fed into ML models)
METADATA_FIELDS = (
    "transaction_id",
    "timestamp",
    "sender_id",
    "receiver_id",
    "device_id",
)

# Canonical 47 raw features (45 application + 2 central clearing-house telemetry)
NETWORK_TELEMETRY_FIELDS = (
    "receiver_inflow_to_outflow_ratio_24h",
    "receiver_distinct_senders_last_24h",
)

# Configurable alias table: normalized alias -> canonical field
COLUMN_ALIASES: Dict[str, str] = {
    # Metadata
    "transaction_id": "transaction_id",
    "txn_id": "transaction_id",
    "tx_id": "transaction_id",
    "transactionid": "transaction_id",
    "upi_transaction_id": "transaction_id",
    "upi_txn_id": "transaction_id",
    "timestamp": "timestamp",
    "transaction_timestamp": "timestamp",
    "txn_timestamp": "timestamp",
    "transaction_time": "timestamp",
    "txn_time": "timestamp",
    "date_time": "timestamp",
    "datetime": "timestamp",
    "created_at": "timestamp",
    "sender_id": "sender_id",
    "sender": "sender_id",
    "payer_id": "sender_id",
    "sender_vpa": "sender_id",
    "payer_vpa": "sender_id",
    "from_account": "sender_id",
    "receiver_id": "receiver_id",
    "receiver": "receiver_id",
    "payee_id": "receiver_id",
    "receiver_vpa": "receiver_id",
    "payee_vpa": "receiver_id",
    "to_account": "receiver_id",
    "device_id": "device_id",
    "device": "device_id",
    # Numerical features
    "step": "step",
    "hour_of_day": "hour_of_day",
    "hour": "hour_of_day",
    "txn_hour": "hour_of_day",
    "day_of_week": "day_of_week",
    "weekday": "day_of_week",
    "amount": "amount",
    "transaction_amount": "amount",
    "txn_amount": "amount",
    "transaction_value": "amount",
    "amount_inr": "amount",
    "transaction_amount_inr": "amount",
    "amt": "amount",
    "sender_account_age_days": "sender_account_age_days",
    "account_age_days": "sender_account_age_days",
    "sender_age_days": "sender_account_age_days",
    "sender_balance_before": "sender_balance_before",
    "balance_before": "sender_balance_before",
    "opening_balance": "sender_balance_before",
    "sender_opening_balance": "sender_balance_before",
    "ip_reputation_score": "ip_reputation_score",
    "ip_risk_score": "ip_reputation_score",
    "ip_score": "ip_reputation_score",
    "geo_distance_from_home_km": "geo_distance_from_home_km",
    "distance_from_home_km": "geo_distance_from_home_km",
    "geo_distance_from_last_txn_km": "geo_distance_from_last_txn_km",
    "distance_from_last_txn_km": "geo_distance_from_last_txn_km",
    "speed_from_last_txn_kmh": "speed_from_last_txn_kmh",
    "transit_speed_kmh": "speed_from_last_txn_kmh",
    "sender_historical_txn_count": "sender_historical_txn_count",
    "historical_txn_count": "sender_historical_txn_count",
    "sender_historical_avg_amount": "sender_historical_avg_amount",
    "historical_avg_amount": "sender_historical_avg_amount",
    "sender_historical_std_amount": "sender_historical_std_amount",
    "historical_std_amount": "sender_historical_std_amount",
    "sender_historical_max_amount": "sender_historical_max_amount",
    "historical_max_amount": "sender_historical_max_amount",
    "amount_to_historical_avg_ratio": "amount_to_historical_avg_ratio",
    "amount_to_historical_max_ratio": "amount_to_historical_max_ratio",
    "balance_utilization_ratio": "balance_utilization_ratio",
    "txn_count_last_10m": "txn_count_last_10m",
    "velocity_10m": "txn_count_last_10m",
    "txn_amount_sum_last_10m": "txn_amount_sum_last_10m",
    "txn_count_last_1h": "txn_count_last_1h",
    "velocity_1h": "txn_count_last_1h",
    "txn_amount_sum_last_1h": "txn_amount_sum_last_1h",
    "txn_count_last_24h": "txn_count_last_24h",
    "velocity_24h": "txn_count_last_24h",
    "txn_amount_sum_last_24h": "txn_amount_sum_last_24h",
    "receiver_age_days": "receiver_age_days",
    "device_distinct_users_count": "device_distinct_users_count",
    "receiver_distinct_senders_last_24h": "receiver_distinct_senders_last_24h",
    "receiver_unique_senders_24h": "receiver_distinct_senders_last_24h",
    "unique_senders_24h": "receiver_distinct_senders_last_24h",
    "receiver_inflow_to_outflow_ratio_24h": "receiver_inflow_to_outflow_ratio_24h",
    "inflow_outflow_ratio_24h": "receiver_inflow_to_outflow_ratio_24h",
    "receiver_inflow_outflow_ratio": "receiver_inflow_to_outflow_ratio_24h",
    # Binary features
    "is_weekend": "is_weekend",
    "weekend": "is_weekend",
    "receiver_is_merchant": "receiver_is_merchant",
    "is_merchant": "receiver_is_merchant",
    "is_interbank": "is_interbank",
    "interbank": "is_interbank",
    "is_device_rooted": "is_device_rooted",
    "device_rooted": "is_device_rooted",
    "is_rooted": "is_device_rooted",
    "is_emulator": "is_emulator",
    "emulator": "is_emulator",
    "device_app_version_outdated": "device_app_version_outdated",
    "app_version_outdated": "device_app_version_outdated",
    "is_vpn_or_proxy": "is_vpn_or_proxy",
    "vpn_or_proxy": "is_vpn_or_proxy",
    "is_vpn": "is_vpn_or_proxy",
    "is_proxy": "is_vpn_or_proxy",
    "is_unusual_location": "is_unusual_location",
    "unusual_location": "is_unusual_location",
    "is_first_interaction_with_receiver": "is_first_interaction_with_receiver",
    "first_interaction_with_receiver": "is_first_interaction_with_receiver",
    "is_nocturnal_transaction": "is_nocturnal_transaction",
    "is_nocturnal": "is_nocturnal_transaction",
    "nocturnal": "is_nocturnal_transaction",
    "is_new_device_for_user": "is_new_device_for_user",
    "new_device_for_user": "is_new_device_for_user",
    # Categorical features
    "transaction_type": "transaction_type",
    "txn_type": "transaction_type",
    "tx_type": "transaction_type",
    "channel": "channel",
    "payment_channel": "channel",
    "payment_method": "channel",
    "upi_channel": "channel",
    "merchant_category": "merchant_category",
    "mcc_category": "merchant_category",
    "category": "merchant_category",
    "sender_bank": "sender_bank",
    "payer_bank": "sender_bank",
    "from_bank": "sender_bank",
    "receiver_bank": "receiver_bank",
    "payee_bank": "receiver_bank",
    "to_bank": "receiver_bank",
    "device_os": "device_os",
    "os": "device_os",
    "device_platform": "device_os",
    "network_type": "network_type",
    "connection_type": "network_type",
    "sim_card_carrier": "sim_card_carrier",
    "carrier": "sim_card_carrier",
    "sim_carrier": "sim_card_carrier",
    "telecom_carrier": "sim_card_carrier",
    "sender_state": "sender_state",
    "origin_state": "sender_state",
    "state": "sender_state",
}

DERIVABLE_FEATURES_INFO: Dict[str, str] = {
    "hour_of_day": "Derived from 'timestamp' when provided.",
    "day_of_week": "Derived from 'timestamp' when provided.",
    "step": "Derived from 'timestamp' hours when provided.",
    "is_weekend": "Derived from 'day_of_week' or 'timestamp'.",
    "is_nocturnal_transaction": "Derived from 'hour_of_day' or 'timestamp' (23:00–05:59).",
    "is_interbank": "Derived by comparing 'sender_bank' and 'receiver_bank'.",
    "receiver_is_merchant": "Derived from 'merchant_category' (0 for P2P_TRANSFER, else 1).",
    "amount_to_historical_avg_ratio": "Derived from 'amount / sender_historical_avg_amount'.",
    "amount_to_historical_max_ratio": "Derived from 'amount / sender_historical_max_amount'.",
    "balance_utilization_ratio": "Derived from 'min(1.0, amount / sender_balance_before)'.",
    "is_unusual_location": "Derived from 'geo_distance_from_home_km > 50' or 'geo_distance_from_last_txn_km > 50'.",
}

NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nil", "#n/a"}


def normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _is_null_like(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str) and val.strip().lower() in NULL_TOKENS:
        return True
    return False


def _parse_datetime(val: Any) -> Optional[datetime]:
    if _is_null_like(val):
        return None
    s = str(val).strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _to_float(val: Any) -> Optional[float]:
    if _is_null_like(val):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _to_binary(val: Any) -> Optional[int]:
    if _is_null_like(val):
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        iv = int(round(float(val)))
        return iv if iv in (0, 1) else None
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y"):
        return 1
    if s in ("0", "false", "no", "n"):
        return 0
    return None


@dataclass
class CsvMappingReport:
    filename: Optional[str]
    model_id: str
    feature_group: str
    total_rows_detected: int
    total_columns_detected: int
    valid_rows_count: int
    invalid_rows_count: int
    mapped_columns: Dict[str, str] = field(default_factory=dict)  # raw_col -> canonical_col
    derived_features: List[str] = field(default_factory=list)
    ignored_columns: List[str] = field(default_factory=list)
    ambiguous_columns: Dict[str, List[str]] = field(default_factory=dict)
    missing_essential_fields: List[Dict[str, str]] = field(default_factory=list)
    duplicate_transaction_ids: List[str] = field(default_factory=list)
    row_issues: List[Dict[str, Any]] = field(default_factory=list)
    status_messages: List[str] = field(default_factory=list)
    can_score: bool = False
    prepared_records: List[Dict[str, Any]] = field(default_factory=list)
    extra_snapshots: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "model_id": self.model_id,
            "feature_group": self.feature_group,
            "total_rows_detected": self.total_rows_detected,
            "total_columns_detected": self.total_columns_detected,
            "valid_rows_count": self.valid_rows_count,
            "invalid_rows_count": self.invalid_rows_count,
            "mapped_columns": self.mapped_columns,
            "mapped_count": len(self.mapped_columns),
            "derived_features": self.derived_features,
            "derived_count": len(self.derived_features),
            "ignored_columns": self.ignored_columns,
            "ignored_count": len(self.ignored_columns),
            "ambiguous_columns": self.ambiguous_columns,
            "missing_essential_fields": self.missing_essential_fields,
            "missing_count": len(self.missing_essential_fields),
            "duplicate_transaction_ids": self.duplicate_transaction_ids,
            "row_issues": self.row_issues[:50],
            "status_messages": self.status_messages,
            "can_score": self.can_score,
        }


class CsvFeatureMapper:
    """Inspects arbitrary UPI transaction CSVs and maps them to Stage 4 model contracts."""

    def required_raw_features(self, feature_group: str) -> List[str]:
        feat_mapping = model_registry.feature_mapping
        nums = list(feat_mapping["numerical_features"])
        bins = list(feat_mapping["binary_features"])
        cats = list(feat_mapping["categorical_features"])
        all_feats = nums + bins + cats
        if feature_group == "application_only":
            return [f for f in all_feats if f not in NETWORK_TELEMETRY_FIELDS]
        return all_feats

    def parse_csv_bytes(self, content: bytes) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
        text = content.decode("utf-8-sig", errors="replace")
        reader = csv.reader(io.StringIO(text))
        rows_raw = [r for r in reader if not (len(r) == 1 and r[0].strip() == "")]
        if not rows_raw or len(rows_raw) < 2:
            raise ValueError("CSV file must contain a header row and at least one data row.")

        headers = [h.strip() for h in rows_raw[0]]
        if not any(headers):
            raise ValueError("CSV header row is empty.")

        data_rows: List[Dict[str, Any]] = []
        structural_issues: List[Dict[str, Any]] = []
        for idx, raw_vals in enumerate(rows_raw[1:], start=1):
            if len(raw_vals) != len(headers):
                structural_issues.append({
                    "row_number": idx,
                    "reason": f"Expected {len(headers)} columns but found {len(raw_vals)}.",
                })
                continue
            row_dict = {
                headers[c_i]: (raw_vals[c_i].strip() if c_i < len(raw_vals) else "")
                for c_i in range(len(headers))
                if headers[c_i]
            }
            data_rows.append(row_dict)

        return headers, data_rows, structural_issues

    def inspect_and_prepare(
        self,
        headers: List[str],
        rows: List[Dict[str, Any]],
        model_id: str,
        filename: Optional[str] = None,
        structural_issues: Optional[List[Dict[str, Any]]] = None,
    ) -> CsvMappingReport:
        if model_id not in settings.AVAILABLE_MODELS:
            raise ValueError(f"Invalid model_id '{model_id}'.")

        model_meta = settings.AVAILABLE_MODELS[model_id]
        feature_group = model_meta["feature_group"]
        required_features = self.required_raw_features(feature_group)

        proc_meta = model_registry.preprocessing_metadata
        feat_mapping = model_registry.feature_mapping
        medians: Dict[str, float] = proc_meta["scaling"]["center_medians"]
        binary_set: Set[str] = set(feat_mapping["binary_features"])
        categorical_set: Set[str] = set(feat_mapping["categorical_features"])
        numerical_set: Set[str] = set(feat_mapping["numerical_features"])

        # 1. Normalize & map columns; detect ambiguities and extra columns
        canonical_to_sources: Dict[str, List[str]] = {}
        mapped_columns: Dict[str, str] = {}
        ignored_columns: List[str] = []

        for raw_h in headers:
            if not raw_h:
                continue
            norm = normalize_column_name(raw_h)
            canonical = COLUMN_ALIASES.get(norm)
            if canonical:
                canonical_to_sources.setdefault(canonical, []).append(raw_h)
            else:
                ignored_columns.append(raw_h)

        ambiguous_columns: Dict[str, List[str]] = {}
        for canonical, sources in canonical_to_sources.items():
            if len(sources) == 1:
                mapped_columns[sources[0]] = canonical
            else:
                # Prefer exact canonical match if present; otherwise flag ambiguity
                exact = [s for s in sources if normalize_column_name(s) == canonical]
                if len(exact) == 1:
                    mapped_columns[exact[0]] = canonical
                    for s in sources:
                        if s != exact[0]:
                            ignored_columns.append(s)
                else:
                    ambiguous_columns[canonical] = sources

        present_canonical: Set[str] = set(mapped_columns.values())

        # 2. Determine which derivable features can genuinely be computed from present columns
        can_derive: Set[str] = set()
        has_ts = "timestamp" in present_canonical
        if "hour_of_day" not in present_canonical and has_ts:
            can_derive.add("hour_of_day")
        if "day_of_week" not in present_canonical and has_ts:
            can_derive.add("day_of_week")
        if "step" not in present_canonical and has_ts:
            can_derive.add("step")

        has_dow = "day_of_week" in present_canonical or "day_of_week" in can_derive
        has_hour = "hour_of_day" in present_canonical or "hour_of_day" in can_derive

        if "is_weekend" not in present_canonical and has_dow:
            can_derive.add("is_weekend")
        if "is_nocturnal_transaction" not in present_canonical and has_hour:
            can_derive.add("is_nocturnal_transaction")
        if "is_interbank" not in present_canonical and {"sender_bank", "receiver_bank"}.issubset(present_canonical):
            can_derive.add("is_interbank")
        if "receiver_is_merchant" not in present_canonical and "merchant_category" in present_canonical:
            can_derive.add("receiver_is_merchant")
        if "amount_to_historical_avg_ratio" not in present_canonical and {"amount", "sender_historical_avg_amount"}.issubset(present_canonical):
            can_derive.add("amount_to_historical_avg_ratio")
        if "amount_to_historical_max_ratio" not in present_canonical and {"amount", "sender_historical_max_amount"}.issubset(present_canonical):
            can_derive.add("amount_to_historical_max_ratio")
        if "balance_utilization_ratio" not in present_canonical and {"amount", "sender_balance_before"}.issubset(present_canonical):
            can_derive.add("balance_utilization_ratio")
        if "is_unusual_location" not in present_canonical and (
            "geo_distance_from_home_km" in present_canonical or "geo_distance_from_last_txn_km" in present_canonical
        ):
            can_derive.add("is_unusual_location")

        # 3. Check missing essential fields (not mapped and not derivable)
        missing_essential_fields: List[Dict[str, str]] = []
        for req in required_features:
            if req in present_canonical or req in can_derive:
                continue
            if req in NETWORK_TELEMETRY_FIELDS and feature_group == "combined":
                missing_essential_fields.append({
                    "field": req,
                    "reason": "Required central clearing-house telemetry for Combined models.",
                    "resolution": "Provide clearing-house telemetry or switch to 'optimized_lightgbm_app'.",
                })
            elif req in DERIVABLE_FEATURES_INFO:
                missing_essential_fields.append({
                    "field": req,
                    "reason": "Missing feature and its prerequisite source columns are also absent.",
                    "resolution": DERIVABLE_FEATURES_INFO[req],
                })
            else:
                missing_essential_fields.append({
                    "field": req,
                    "reason": "Essential source feature required by the trained model.",
                    "resolution": f"Include '{req}' (or a supported alias) in the uploaded CSV.",
                })

        # 4. Validate and transform rows
        row_issues: List[Dict[str, Any]] = list(structural_issues or [])
        prepared_records: List[Dict[str, Any]] = []
        extra_snapshots: List[Dict[str, Any]] = []
        seen_tx_ids: Set[str] = set()
        duplicate_tx_ids: List[str] = []

        reverse_map = {canonical: raw for raw, canonical in mapped_columns.items()}
        can_build_rows = len(missing_essential_fields) == 0 and len(ambiguous_columns) == 0

        for idx, raw_row in enumerate(rows, start=1):
            canonical_row: Dict[str, Any] = {}
            extra_row: Dict[str, Any] = {}

            for raw_k, raw_v in raw_row.items():
                if raw_k in mapped_columns:
                    canonical_row[mapped_columns[raw_k]] = raw_v
                elif raw_k in ignored_columns and not _is_null_like(raw_v):
                    extra_row[raw_k] = raw_v

            # Track duplicate transaction IDs
            raw_tid = canonical_row.get("transaction_id")
            if not _is_null_like(raw_tid):
                tid_str = str(raw_tid).strip()
                canonical_row["transaction_id"] = tid_str
                if tid_str in seen_tx_ids:
                    if tid_str not in duplicate_tx_ids:
                        duplicate_tx_ids.append(tid_str)
                else:
                    seen_tx_ids.add(tid_str)
            else:
                canonical_row["transaction_id"] = None

            if not can_build_rows:
                continue

            row_errors: List[str] = []

            # Parse timestamp if present
            dt_val: Optional[datetime] = None
            if "timestamp" in canonical_row and not _is_null_like(canonical_row["timestamp"]):
                dt_val = _parse_datetime(canonical_row["timestamp"])
                if dt_val is None:
                    row_errors.append("Invalid ISO-8601 timestamp format")
                else:
                    canonical_row["timestamp"] = dt_val.isoformat()

            # Compute supported derived features
            if "hour_of_day" in can_derive and dt_val is not None:
                canonical_row["hour_of_day"] = dt_val.hour
            if "day_of_week" in can_derive and dt_val is not None:
                canonical_row["day_of_week"] = dt_val.weekday()
            if "step" in can_derive and dt_val is not None:
                canonical_row["step"] = max(0, int(dt_val.timestamp() // 3600) % 10000)

            # Parse numerical features (impute missing cell with frozen training median if column exists; fail on invalid type)
            for num_col in numerical_set:
                if num_col not in required_features:
                    continue
                raw_val = canonical_row.get(num_col)
                if num_col in can_derive and _is_null_like(raw_val):
                    continue  # Derived after base numerics are parsed
                if _is_null_like(raw_val):
                    if num_col == "amount":
                        row_errors.append("Missing required 'amount'")
                    else:
                        canonical_row[num_col] = float(medians.get(num_col, 0.0))
                else:
                    parsed_f = _to_float(raw_val)
                    if parsed_f is None:
                        row_errors.append(f"Invalid numeric value for '{reverse_map.get(num_col, num_col)}'")
                    else:
                        if num_col == "amount" and parsed_f <= 0.0:
                            row_errors.append("'amount' must be greater than 0")
                        canonical_row[num_col] = parsed_f

            # Derive ratio/binary features after base numerics are parsed
            if "amount_to_historical_avg_ratio" in can_derive:
                amt = canonical_row.get("amount")
                avg_a = canonical_row.get("sender_historical_avg_amount")
                if amt is not None and avg_a is not None:
                    canonical_row["amount_to_historical_avg_ratio"] = round(float(amt) / max(float(avg_a), 1.0), 6)
            if "amount_to_historical_max_ratio" in can_derive:
                amt = canonical_row.get("amount")
                max_a = canonical_row.get("sender_historical_max_amount")
                if amt is not None and max_a is not None:
                    canonical_row["amount_to_historical_max_ratio"] = round(float(amt) / max(float(max_a), 1.0), 6)
            if "balance_utilization_ratio" in can_derive:
                amt = canonical_row.get("amount")
                bal = canonical_row.get("sender_balance_before")
                if amt is not None and bal is not None:
                    canonical_row["balance_utilization_ratio"] = round(min(1.0, max(0.0, float(amt) / max(float(bal), 1.0))), 6)
            if "is_weekend" in can_derive:
                dow = canonical_row.get("day_of_week")
                if dow is not None:
                    canonical_row["is_weekend"] = 1 if int(round(float(dow))) in (5, 6) else 0
            if "is_nocturnal_transaction" in can_derive:
                hr = canonical_row.get("hour_of_day")
                if hr is not None:
                    canonical_row["is_nocturnal_transaction"] = 1 if (int(round(float(hr))) >= 23 or int(round(float(hr))) <= 5) else 0
            if "is_interbank" in can_derive:
                sb = str(canonical_row.get("sender_bank", "")).strip().upper()
                rb = str(canonical_row.get("receiver_bank", "")).strip().upper()
                canonical_row["is_interbank"] = 1 if (sb and rb and sb != rb) else 0
            if "receiver_is_merchant" in can_derive:
                mc = str(canonical_row.get("merchant_category", "")).strip().upper()
                canonical_row["receiver_is_merchant"] = 0 if mc == "P2P_TRANSFER" else 1
            if "is_unusual_location" in can_derive:
                d_home = float(canonical_row.get("geo_distance_from_home_km") or 0.0)
                d_last = float(canonical_row.get("geo_distance_from_last_txn_km") or 0.0)
                canonical_row["is_unusual_location"] = 1 if (d_home > 50.0 or d_last > 50.0) else 0

            # Validate binary features
            for bin_col in binary_set:
                if bin_col not in required_features:
                    continue
                raw_val = canonical_row.get(bin_col)
                if _is_null_like(raw_val):
                    row_errors.append(f"Missing binary value for '{bin_col}'")
                else:
                    b_val = _to_binary(raw_val)
                    if b_val is None:
                        row_errors.append(f"Invalid binary value (0/1) for '{bin_col}'")
                    else:
                        canonical_row[bin_col] = b_val

            # Validate categorical features (normalize uppercase with underscores)
            for cat_col in categorical_set:
                if cat_col not in required_features:
                    continue
                raw_val = canonical_row.get(cat_col)
                if _is_null_like(raw_val):
                    row_errors.append(f"Missing categorical value for '{cat_col}'")
                else:
                    canonical_row[cat_col] = str(raw_val).strip().upper().replace(" ", "_")

            if row_errors:
                row_issues.append({
                    "row_number": idx,
                    "transaction_id": canonical_row.get("transaction_id"),
                    "reason": "; ".join(row_errors),
                })
            else:
                prepared_records.append(canonical_row)
                extra_snapshots.append(extra_row)

        total_rows = len(rows) + len(structural_issues or [])
        valid_count = len(prepared_records)
        invalid_count = total_rows - valid_count
        can_score = can_build_rows and valid_count > 0

        status_messages = [
            f"{len(headers)} column(s) detected across {total_rows} row(s).",
            f"{len(mapped_columns)} column(s) mapped successfully to canonical features.",
        ]
        if can_derive:
            status_messages.append(f"{len(can_derive)} derived feature(s) generated automatically.")
        if ignored_columns:
            status_messages.append(f"{len(ignored_columns)} extra column(s) safely ignored for ML (preserved in audit snapshot).")
        if ambiguous_columns:
            status_messages.append(
                f"{len(ambiguous_columns)} ambiguous column mapping(s) require disambiguation: {', '.join(ambiguous_columns.keys())}."
            )
        if missing_essential_fields:
            status_messages.append(
                f"{len(missing_essential_fields)} essential source field(s) missing: {', '.join(m['field'] for m in missing_essential_fields[:6])}{'...' if len(missing_essential_fields) > 6 else ''}."
            )

        return CsvMappingReport(
            filename=filename,
            model_id=model_id,
            feature_group=feature_group,
            total_rows_detected=total_rows,
            total_columns_detected=len(headers),
            valid_rows_count=valid_count,
            invalid_rows_count=invalid_count,
            mapped_columns=mapped_columns,
            derived_features=sorted(can_derive),
            ignored_columns=ignored_columns,
            ambiguous_columns=ambiguous_columns,
            missing_essential_fields=missing_essential_fields,
            duplicate_transaction_ids=duplicate_tx_ids,
            row_issues=row_issues,
            status_messages=status_messages,
            can_score=can_score,
            prepared_records=prepared_records,
            extra_snapshots=extra_snapshots,
        )

    def align_records_to_model_matrix(
        self,
        records: List[Dict[str, Any]],
        feature_group: str,
    ) -> pd.DataFrame:
        """
        Vectorized transformation of mapped/derived canonical records into the exact
        Stage 4 scaled + one-hot feature matrix expected by the trained model.
        """
        df_raw = pd.DataFrame(records)
        for m in METADATA_FIELDS:
            if m in df_raw.columns:
                df_raw.drop(columns=[m], inplace=True)

        proc_meta = model_registry.preprocessing_metadata
        feat_mapping = model_registry.feature_mapping
        scaling_info = proc_meta["scaling"]

        num_cols = scaling_info["numerical_features_scaled"]
        medians = scaling_info["center_medians"]
        iqrs = scaling_info["scale_iqrs"]

        num_scaled_df = pd.DataFrame(index=df_raw.index)
        for col in num_cols:
            if col in NETWORK_TELEMETRY_FIELDS and feature_group != "combined":
                continue
            val_series = df_raw[col].astype(float)
            med = medians[col]
            iqr = iqrs[col]
            scale_val = iqr if iqr > 1e-6 else 1.0
            num_scaled_df[col] = (val_series - med) / scale_val

        bin_cols = feat_mapping["binary_features"]
        bin_df = df_raw[bin_cols].astype(int)

        cat_encoded_dfs = []
        for cat_col, mapping in feat_mapping["categorical_mappings"].items():
            expected_dummies = mapping["encoded_columns"]
            actual_dummies = pd.get_dummies(df_raw[cat_col], prefix=cat_col, dtype=int)
            for d in expected_dummies:
                if d not in actual_dummies.columns:
                    actual_dummies[d] = 0
            actual_dummies = actual_dummies[expected_dummies]
            cat_encoded_dfs.append(actual_dummies)

        encoded_full = pd.concat([num_scaled_df, bin_df] + cat_encoded_dfs, axis=1)

        if feature_group == "application_only":
            target_features = model_registry.feature_names_app
        elif feature_group == "combined":
            target_features = model_registry.feature_names_combined
        else:
            raise ValueError(f"Unknown feature_group '{feature_group}'.")

        for f in target_features:
            if f not in encoded_full.columns:
                raise ValueError(f"Feature pipeline anomaly: missing expected feature '{f}'")

        return encoded_full[target_features]


csv_feature_mapper = CsvFeatureMapper()
