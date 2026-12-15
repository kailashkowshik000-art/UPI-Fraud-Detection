"""
services/dataset_service.py — Dataset Inspection, Cleaning, Profiling & Export Service
====================================================================================
Implements Phase 15 Step 1 with strict integrity rules:
  - Stores uploaded & cleaned CSVs strictly in isolated workspace sessions (never overwrites datasets).
  - Never fabricates missing critical transaction amounts, IDs, timestamps, or labels.
  - Never silently drops conflicting records (removes only exact 100%-identical duplicate rows).
  - Preserves original human-readable column names and raw values in exported cleaned CSVs,
    distinct from model-ready RobustScaler/OHE feature matrices.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import HTTPException

from src.backend.core.config import PROJECT_ROOT
from src.backend.core.logging_config import logger
from src.backend.schemas.dataset import (
    CleaningOperationItem,
    ColumnProfileItem,
    DatasetOverview,
    DatasetPreviewResponse,
    DatasetSessionListResponse,
    DatasetSessionSummary,
    DatasetUploadResponse,
    PreviewRowItem,
    SchemaClassificationInfo,
)

WORKSPACE_DATASETS_DIR = PROJECT_ROOT / "results" / "workspace_sessions" / "datasets"
SYNTHETIC_2026_CONFIG = PROJECT_ROOT / "configs" / "dataset_config.json"
CUSTOM_80K_CONFIG = PROJECT_ROOT / "configs" / "custom_80k_20k_config.json"

NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nil", "#n/a"}
CANDIDATE_TARGET_NAMES = {
    "fraud_label",
    "is_fraud",
    "isfraud",
    "fraud",
    "label",
    "target",
    "class",
    "y",
}
TIMESTAMP_COL_NAMES = {
    "transaction_timestamp",
    "timestamp",
    "txn_timestamp",
    "created_at",
}
DATE_COL_NAMES = {"transaction_date", "date"}
ID_COL_NAMES = {
    "transaction_id",
    "txn_id",
    "sender_id",
    "receiver_id",
    "device_id",
    "ip_address",
}
AMOUNT_COL_NAMES = {
    "transaction_amount_inr",
    "amount",
    "transaction_amount",
    "average_transaction_amount_inr",
    "sender_balance_before",
    "sender_historical_avg_amount",
    "sender_historical_max_amount",
    "txn_amount_sum_last_10m",
    "txn_amount_sum_last_1h",
    "txn_amount_sum_last_24h",
}
NON_NEGATIVE_NUMERIC_HINTS = (
    "amount",
    "count",
    "age_days",
    "distance",
    "speed",
    "velocity",
    "attempts",
    "balance",
    "unique_senders",
)
LEAKAGE_AUDIT_COLS = {
    "fraud_type",
    "transaction_status",
    "fraud_scenario",
    "fraud_attribution_notes",
    "simulation_split",
    "post_txn_status",
}


class DatasetService:
    """Manages isolated CSV ingestion, auditing, human-readable cleaning, and CSV export."""

    def __init__(self, workspace_dir: Optional[Path] = None):
        self.workspace_dir = workspace_dir or WORKSPACE_DATASETS_DIR
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._schema_specs = self._load_schema_specs()

    def _load_schema_specs(self) -> Dict[str, Any]:
        specs: Dict[str, Any] = {
            "synthetic_ml_47": set(),
            "synthetic_all_57": set(),
            "synthetic_quarantined": set(),
            "custom_38": set(),
            "custom_quarantined": set(),
        }
        if SYNTHETIC_2026_CONFIG.exists():
            with SYNTHETIC_2026_CONFIG.open("r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            for item in cfg.get("feature_schema", []):
                name = item["name"]
                specs["synthetic_all_57"].add(name)
                if item.get("allowed_as_ml_input"):
                    specs["synthetic_ml_47"].add(name)
                else:
                    specs["synthetic_quarantined"].add(name)

        if CUSTOM_80K_CONFIG.exists():
            with CUSTOM_80K_CONFIG.open("r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            specs["custom_38"] = set(cfg.get("raw_schema", {}).get("expected_columns", []))
            roles = cfg.get("column_roles", {})
            q = {roles.get("target", "Fraud_Label")}
            for k in ("audit_metadata", "post_transaction_excluded", "identifiers", "temporal_source"):
                q.update(roles.get(k, []))
            specs["custom_quarantined"] = q
        return specs

    def _validate_session_id(self, session_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", session_id):
            raise HTTPException(status_code=400, detail="Invalid dataset session_id format.")
        root_dir = self.workspace_dir.resolve()
        sdir = (self.workspace_dir / session_id).resolve()
        if sdir.parent != root_dir or sdir.is_symlink():
            raise HTTPException(status_code=400, detail="Invalid dataset session path.")
        if not sdir.exists() or not sdir.is_dir():
            raise HTTPException(status_code=404, detail=f"Dataset session '{session_id}' not found.")
        return sdir

    def _sanitize_filename(self, filename: Optional[str]) -> str:
        base = Path(filename or "uploaded_dataset.csv").name
        clean = re.sub(r"[^A-Za-z0-9._-]", "_", base)
        return clean if clean.lower().endswith(".csv") else f"{clean}.csv"

    def _is_null_token(self, val: Any) -> bool:
        if val is None:
            return True
        if isinstance(val, float) and math.isnan(val):
            return True
        s = str(val).strip().lower()
        return s in NULL_TOKENS

    def _to_json_safe(self, val: Any) -> Any:
        if val is None or val is pd.NA:
            return None
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating, float)):
            f = float(val)
            return None if (math.isnan(f) or math.isinf(f)) else f
        if isinstance(val, (np.bool_, bool)):
            return bool(val)
        s = str(val)
        return None if s.lower() in {"", "nan", "<na>", "nat"} else s

    def _classify_schema_and_target(
        self,
        df_cleaned: pd.DataFrame,
    ) -> SchemaClassificationInfo:
        cols = list(df_cleaned.columns)
        col_set = set(cols)

        syn_47 = self._schema_specs["synthetic_ml_47"]
        syn_57 = self._schema_specs["synthetic_all_57"]
        cust_38 = self._schema_specs["custom_38"]

        syn_ml_match = len(col_set & syn_47) / max(len(syn_47), 1)
        cust_match = len(col_set & cust_38) / max(len(cust_38), 1)

        if syn_47 and col_set >= syn_47:
            detected_schema = "synthetic_2026_47_features"
            schema_label = (
                "Synthetic 2026 Full 57-Col Research Schema (47 ML Features)"
                if syn_57 <= col_set
                else "Synthetic 2026 47-Feature Scoring Schema"
            )
            match_pct = round(len(col_set & syn_57) / max(len(syn_57), 1) * 100.0, 2)
        elif cust_38 and cust_match >= 0.92:
            detected_schema = "custom_80k_20k_38_columns"
            schema_label = "Custom 80K/20K Pre-Auth Schema (38 Columns)"
            match_pct = round(cust_match * 100.0, 2)
        else:
            detected_schema = "generic_csv"
            schema_label = "Generic Tabular CSV Schema"
            match_pct = round(max(syn_ml_match, cust_match) * 100.0, 2)

        # Candidate target detection with content validation (never blindly trust column name)
        candidates = [c for c in cols if c.strip().lower() in CANDIDATE_TARGET_NAMES]
        detected_target = candidates[0] if candidates else None
        target_status = "NONE_DETECTED"
        target_reason = "No candidate label column (e.g. Fraud_Label, is_fraud) detected; unsupervised anomaly analysis recommended."
        rec_mode = "unsupervised"

        if detected_target:
            ser = df_cleaned[detected_target]
            non_null = ser.dropna()
            if len(non_null) == 0:
                target_status = "INVALID_OR_UNUSABLE"
                target_reason = f"Candidate column '{detected_target}' contains only null values."
            else:
                norm_vals = {str(v).strip().lower() for v in non_null.unique()}
                binary_sets = [
                    {"0", "1"},
                    {"0.0", "1.0"},
                    {"false", "true"},
                    {"no", "yes"},
                    {"genuine", "fraud"},
                ]
                is_binary_encoding = any(norm_vals <= bs for bs in binary_sets)
                if not is_binary_encoding:
                    target_status = "INVALID_OR_UNUSABLE"
                    target_reason = (
                        f"Column '{detected_target}' has non-binary values {sorted(list(norm_vals))[:5]} "
                        "and cannot be used directly as a binary fraud target without validation."
                    )
                elif len(norm_vals) < 2:
                    target_status = "INVALID_OR_UNUSABLE"
                    target_reason = (
                        f"Column '{detected_target}' is single-class/constant ({sorted(list(norm_vals))}); "
                        "binary supervised training requires both genuine and fraud examples."
                    )
                else:
                    target_status = "VALID_BINARY_SUPERVISED"
                    pos_count = int(non_null.astype(str).str.strip().str.lower().isin({"1", "1.0", "true", "yes", "fraud"}).sum())
                    pct = (pos_count / len(non_null)) * 100.0
                    target_reason = (
                        f"Column '{detected_target}' validated as binary target with both classes present "
                        f"({pos_count:,} positives / {len(non_null):,} non-null rows, {pct:.2f}%)."
                    )
                    rec_mode = "supervised"

        quarantined: List[str] = []
        ml_inputs: List[str] = []
        for c in cols:
            cl = c.strip().lower()
            if c == detected_target or cl in LEAKAGE_AUDIT_COLS or cl in ID_COL_NAMES or cl in TIMESTAMP_COL_NAMES or cl in DATE_COL_NAMES:
                quarantined.append(c)
            else:
                ml_inputs.append(c)

        return SchemaClassificationInfo(
            detected_schema=detected_schema,
            schema_label=schema_label,
            schema_match_pct=match_pct,
            candidate_target_columns=candidates,
            detected_target_column=detected_target,
            target_validation_status=target_status,
            target_validation_reason=target_reason,
            recommended_learning_mode=rec_mode,
            quarantined_columns=quarantined,
            ml_input_columns=ml_inputs,
        )

    def _column_role(self, col: str, schema_info: SchemaClassificationInfo) -> str:
        cl = col.strip().lower()
        if col == schema_info.detected_target_column:
            return "target"
        if cl in LEAKAGE_AUDIT_COLS:
            return "quarantined_metadata"
        if cl in ID_COL_NAMES:
            return "identifier"
        if cl in TIMESTAMP_COL_NAMES or cl in DATE_COL_NAMES:
            return "temporal_source"
        if col in schema_info.ml_input_columns:
            return "ml_input"
        return "unclassified"

    def _compute_numeric_stats(self, series: pd.Series) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        num = pd.to_numeric(series, errors="coerce").dropna()
        if len(num) == 0:
            return None, None, None
        return f"{num.min():.4g}", f"{num.max():.4g}", f"{num.mean():.4g}"

    def ingest_and_clean(
        self,
        file_bytes: bytes,
        original_filename: str,
        owner_user_id: Optional[int] = None,
    ) -> DatasetUploadResponse:
        """
        Ingests raw CSV bytes into an isolated session workspace, performs transparent
        human-readable cleaning without fabricating critical values, and records full audit metadata.
        """
        if not file_bytes or not file_bytes.strip():
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        session_id = f"ds_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        session_dir = self.workspace_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        try:
            return self._ingest_and_clean_dir(
                session_id=session_id,
                session_dir=session_dir,
                file_bytes=file_bytes,
                original_filename=original_filename,
                owner_user_id=owner_user_id,
            )
        except Exception:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise

    def _ingest_and_clean_dir(
        self,
        session_id: str,
        session_dir: Path,
        file_bytes: bytes,
        original_filename: str,
        owner_user_id: Optional[int],
    ) -> DatasetUploadResponse:
        safe_name = self._sanitize_filename(original_filename)
        raw_path = session_dir / "raw.csv"
        cleaned_path = session_dir / "cleaned.csv"
        raw_path.write_bytes(file_bytes)

        try:
            decoded = file_bytes.decode("utf-8-sig", errors="replace")
            raw_header = next(csv.reader(io.StringIO(decoded)), [])
        except Exception as exc:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail=f"Failed to parse CSV header: {str(exc)}")

        if len(raw_header) == 0:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail="Uploaded CSV contains no header row.")

        stripped_raw_header = [str(c).strip() if str(c).strip() else f"unnamed_col_{i}" for i, c in enumerate(raw_header)]
        if len(set(stripped_raw_header)) != len(stripped_raw_header):
            shutil.rmtree(session_dir, ignore_errors=True)
            raise HTTPException(
                status_code=422,
                detail="CSV contains duplicate column names after whitespace normalization.",
            )

        try:
            df_raw_text = pd.read_csv(raw_path, dtype=str, keep_default_na=False, index_col=False)
        except Exception as exc:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail=f"Failed to parse CSV file: {str(exc)}")

        if df_raw_text.empty or len(df_raw_text.columns) == 0:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail="Uploaded CSV must contain headers and at least one data row.")

        # 1. Clean column headers (strip outer whitespace)
        orig_cols = list(df_raw_text.columns)
        stripped_cols = [str(c).strip() if str(c).strip() else f"unnamed_col_{i}" for i, c in enumerate(orig_cols)]
        header_trimmed = sum(1 for a, b in zip(orig_cols, stripped_cols) if a != b)

        # Build canonical "before" view with null tokens mapped consistently for profiling
        df_before = df_raw_text.copy()
        df_before.columns = stripped_cols
        df_before_nulls = df_before.replace("", pd.NA)

        df_work = df_before.copy()
        n_raw_rows = len(df_work)
        n_cols = len(stripped_cols)

        # Per-cell tracking relative to raw upload (row indices are 0-based before dedup)
        modified_cells_by_orig_row: Dict[int, set[str]] = {i: set() for i in range(n_raw_rows)}
        flagged_cells_by_orig_row: Dict[int, set[str]] = {i: set() for i in range(n_raw_rows)}
        flags_detail_by_orig_row: Dict[int, List[str]] = {i: [] for i in range(n_raw_rows)}

        # 2. Trim string whitespace and standardize explicit null tokens
        whitespace_trimmed_cells = 0
        null_tokens_standardized = 0
        for col in stripped_cols:
            col_vals = df_work[col].astype(str)
            trimmed = col_vals.str.strip()
            trim_diff = trimmed != col_vals
            if trim_diff.any():
                whitespace_trimmed_cells += int(trim_diff.sum())
                for ridx in np.where(trim_diff)[0]:
                    modified_cells_by_orig_row[int(ridx)].add(col)

            lowered = trimmed.str.lower()
            is_null_tok = lowered.isin(NULL_TOKENS)
            # Only count non-empty explicit tokens ("N/A", "NULL", "None", "nan") as standardized
            non_empty_tok = is_null_tok & (trimmed != "")
            if non_empty_tok.any():
                null_tokens_standardized += int(non_empty_tok.sum())
                for ridx in np.where(non_empty_tok)[0]:
                    modified_cells_by_orig_row[int(ridx)].add(col)

            df_work[col] = np.where(is_null_tok, pd.NA, trimmed)

        # 3. Exact 100%-identical duplicate removal (keep first occurrence)
        dup_mask = df_work.duplicated(keep="first")
        removed_dup_orig_indices = [int(i) for i in np.where(dup_mask)[0]]
        removed_dup_row_numbers = [i + 1 for i in removed_dup_orig_indices]

        # Preserve original 1-based row number mapping across deduplication
        df_work["_orig_row_num"] = np.arange(1, n_raw_rows + 1, dtype=int)
        df_cleaned_work = df_work[~dup_mask].copy().reset_index(drop=True)

        # 4. Check conflicting duplicate IDs (NEVER silently removed)
        duplicate_conflict_ids: List[str] = []
        id_col_present = next((c for c in stripped_cols if c.lower() in {"transaction_id", "txn_id"}), None)
        if id_col_present:
            id_ser = df_cleaned_work[id_col_present].dropna()
            id_counts = id_ser.value_counts()
            conflict_ids = [str(k) for k, v in id_counts.items() if v > 1]
            duplicate_conflict_ids = conflict_ids
            if conflict_ids:
                conflict_mask = df_cleaned_work[id_col_present].isin(conflict_ids)
                for _, crow in df_cleaned_work[conflict_mask].iterrows():
                    orig_idx = int(crow["_orig_row_num"]) - 1
                    flagged_cells_by_orig_row[orig_idx].add(id_col_present)
                    flags_detail_by_orig_row[orig_idx].append(
                        f"Conflicting duplicate {id_col_present}='{crow[id_col_present]}' preserved for review"
                    )

        # 5. Timestamp validation & canonical ISO/standard formatting (no fabrication)
        timestamp_col_detected: Optional[str] = None
        chronological_timestamps: Optional[bool] = None
        invalid_timestamp_count = 0
        standardized_timestamp_count = 0

        for col in stripped_cols:
            cl = col.lower()
            if cl in TIMESTAMP_COL_NAMES or cl in DATE_COL_NAMES:
                is_date_only = cl in DATE_COL_NAMES
                if cl in TIMESTAMP_COL_NAMES and timestamp_col_detected is None:
                    timestamp_col_detected = col
                parsed = pd.to_datetime(df_cleaned_work[col], errors="coerce", format="mixed")
                non_null_mask = df_cleaned_work[col].notna()
                invalid_mask = non_null_mask & parsed.isna()
                if invalid_mask.any():
                    invalid_timestamp_count += int(invalid_mask.sum())
                    for _, crow in df_cleaned_work[invalid_mask].iterrows():
                        orig_idx = int(crow["_orig_row_num"]) - 1
                        flagged_cells_by_orig_row[orig_idx].add(col)
                        flags_detail_by_orig_row[orig_idx].append(
                            f"Unparseable timestamp in '{col}': '{crow[col]}' (kept unfabricated)"
                        )
                valid_mask = non_null_mask & parsed.notna()
                fmt = "%Y-%m-%d" if is_date_only else "%Y-%m-%d %H:%M:%S"
                formatted = parsed.dt.strftime(fmt)
                changed_ts = valid_mask & (formatted != df_cleaned_work[col].astype(str))
                if changed_ts.any():
                    standardized_timestamp_count += int(changed_ts.sum())
                    for _, crow in df_cleaned_work[changed_ts].iterrows():
                        orig_idx = int(crow["_orig_row_num"]) - 1
                        modified_cells_by_orig_row[orig_idx].add(col)
                df_cleaned_work.loc[valid_mask, col] = formatted[valid_mask]

                if col == timestamp_col_detected:
                    valid_ts = parsed.dropna()
                    if len(valid_ts) >= 2:
                        chronological_timestamps = bool((valid_ts.diff().dropna() >= pd.Timedelta(0)).all())

        # 6. Numeric validation & clean coercion (handles comma formatting, detects negative anomalies)
        numeric_cols_cleaned: List[str] = []
        corrupted_numeric_count = 0
        negative_value_flags = 0

        for col in stripped_cols:
            cl = col.lower()
            if cl in TIMESTAMP_COL_NAMES or cl in DATE_COL_NAMES or cl in ID_COL_NAMES or cl in LEAKAGE_AUDIT_COLS:
                continue
            non_null = df_cleaned_work[col].dropna().astype(str)
            if len(non_null) == 0:
                continue
            # Strip thousands commas safely before numeric check
            no_commas = non_null.str.replace(",", "", regex=False)
            coerced = pd.to_numeric(no_commas, errors="coerce")
            valid_ratio = float(coerced.notna().mean())
            # Treat as numeric column if >= 80% of non-null rows parse cleanly as numbers
            if valid_ratio >= 0.80:
                numeric_cols_cleaned.append(col)
                full_no_commas = df_cleaned_work[col].astype("string").str.replace(",", "", regex=False)
                full_coerced = pd.to_numeric(full_no_commas, errors="coerce")
                bad_num_mask = df_cleaned_work[col].notna() & full_coerced.isna()
                if bad_num_mask.any():
                    corrupted_numeric_count += int(bad_num_mask.sum())
                    for _, crow in df_cleaned_work[bad_num_mask].iterrows():
                        orig_idx = int(crow["_orig_row_num"]) - 1
                        flagged_cells_by_orig_row[orig_idx].add(col)
                        flags_detail_by_orig_row[orig_idx].append(
                            f"Non-numeric value '{crow[col]}' in numeric column '{col}' (not fabricated)"
                        )
                # Flag negative anomalies on strictly non-negative fields
                if any(h in cl for h in NON_NEGATIVE_NUMERIC_HINTS):
                    neg_mask = full_coerced.notna() & (full_coerced < 0)
                    if neg_mask.any():
                        negative_value_flags += int(neg_mask.sum())
                        for _, crow in df_cleaned_work[neg_mask].iterrows():
                            orig_idx = int(crow["_orig_row_num"]) - 1
                            flagged_cells_by_orig_row[orig_idx].add(col)
                            flags_detail_by_orig_row[orig_idx].append(
                                f"Negative anomaly in '{col}': {crow[col]} (flagged for review)"
                            )
                # Store clean typed values back (integers when whole-valued, no decimals, and no corrupted strings)
                if not bad_num_mask.any():
                    finite_vals = full_coerced.dropna()
                    has_decimal = bool(non_null.str.contains(".", regex=False).any())
                    if not has_decimal and len(finite_vals) > 0 and bool((finite_vals % 1 == 0).all()):
                        df_cleaned_work[col] = full_coerced.astype("Int64")
                    else:
                        df_cleaned_work[col] = full_coerced.astype("float64")
                    # Detect comma-formatted numeric cleanup
                    comma_changed = df_cleaned_work[col].notna() & df_before.loc[
                        df_cleaned_work["_orig_row_num"] - 1, col
                    ].astype(str).str.contains(",", regex=False).to_numpy()
                    if comma_changed.any():
                        for _, crow in df_cleaned_work[comma_changed].iterrows():
                            orig_idx = int(crow["_orig_row_num"]) - 1
                            modified_cells_by_orig_row[orig_idx].add(col)

        # 7. Sentinel inspection (e.g. Last_Transaction_Gap_Minutes == 9999.0) without modifying human CSV
        sentinel_rows = 0
        if "Last_Transaction_Gap_Minutes" in df_cleaned_work.columns:
            gap_num = pd.to_numeric(df_cleaned_work["Last_Transaction_Gap_Minutes"], errors="coerce")
            sentinel_rows = int(np.isclose(gap_num.fillna(-1.0), 9999.0).sum())

        # 8. Schema classification & candidate target check
        df_export = df_cleaned_work.drop(columns=["_orig_row_num"]).copy()
        schema_info = self._classify_schema_and_target(df_export)

        # 9. Structural audit nulls vs. Critical missing-value flagging
        structural_nulls_count = 0
        if "Fraud_Type" in df_export.columns and "Fraud_Label" in df_export.columns:
            fl_num = pd.to_numeric(df_export["Fraud_Label"], errors="coerce")
            struct_mask = (fl_num == 0) & df_export["Fraud_Type"].isna()
            structural_nulls_count = int(struct_mask.sum())

        critical_cols = [
            c for c in stripped_cols
            if (
                c.lower() in ID_COL_NAMES
                or c.lower() in {"transaction_amount_inr", "amount"}
                or c.lower() in TIMESTAMP_COL_NAMES
                or c == schema_info.detected_target_column
            )
        ]
        critical_missing_alerts: List[Dict[str, Any]] = []
        critical_missing_count = 0
        for col in critical_cols:
            miss_mask = df_cleaned_work[col].isna()
            if miss_mask.any():
                cnt = int(miss_mask.sum())
                critical_missing_count += cnt
                sample_rows = [int(r) for r in df_cleaned_work.loc[miss_mask, "_orig_row_num"].head(10).tolist()]
                critical_missing_alerts.append(
                    {
                        "column": col,
                        "missing_count": cnt,
                        "sample_row_numbers": sample_rows,
                        "policy": "FLAGGED_NOT_FABRICATED",
                    }
                )
                for _, crow in df_cleaned_work[miss_mask].iterrows():
                    orig_idx = int(crow["_orig_row_num"]) - 1
                    flagged_cells_by_orig_row[orig_idx].add(col)
                    flags_detail_by_orig_row[orig_idx].append(
                        f"Missing critical value in '{col}' (flagged, never fabricated)"
                    )

        # 10. Save cleaned human-readable CSV (original column names preserved!)
        df_export.to_csv(cleaned_path, index=False)

        # 11. Build Before vs After Column Statistics & Cleaning Operations Log
        total_missing_before = int(df_before_nulls.isna().sum().sum())
        total_missing_after = int(df_export.isna().sum().sum())

        column_stats: List[ColumnProfileItem] = []
        for col in stripped_cols:
            role = self._column_role(col, schema_info)
            s_before = df_before_nulls[col]
            s_after = df_export[col]
            raw_dtype = str(df_before[col].dtype)
            clean_dtype = str(s_after.dtype)
            min_b, max_b, mean_b = self._compute_numeric_stats(s_before)
            min_a, max_a, mean_a = self._compute_numeric_stats(s_after)
            samples = [str(v) for v in s_after.dropna().unique()[:4].tolist()]
            column_stats.append(
                ColumnProfileItem(
                    column_name=col,
                    raw_dtype=raw_dtype,
                    cleaned_dtype=clean_dtype,
                    semantic_role=role,
                    missing_before=int(s_before.isna().sum()),
                    missing_after=int(s_after.isna().sum()),
                    unique_before=int(s_before.nunique(dropna=True)),
                    unique_after=int(s_after.nunique(dropna=True)),
                    min_before=min_b,
                    max_before=max_b,
                    mean_before=mean_b,
                    min_after=min_a,
                    max_after=max_a,
                    mean_after=mean_a,
                    sample_values=samples,
                )
            )

        cleaning_operations: List[CleaningOperationItem] = [
            CleaningOperationItem(
                operation_code="TRIM_WHITESPACE",
                title="Header & Cell Whitespace Normalization",
                description="Trimmed leading/trailing whitespace on CSV headers and string fields.",
                records_affected=whitespace_trimmed_cells + header_trimmed,
                fields_affected=stripped_cols if (whitespace_trimmed_cells + header_trimmed) > 0 else [],
                severity="CLEANED" if (whitespace_trimmed_cells + header_trimmed) > 0 else "INFO",
            ),
            CleaningOperationItem(
                operation_code="STANDARDIZE_NULL_TOKENS",
                title="Canonical Null Token Standardization",
                description="Converted placeholder tokens ('N/A', 'NULL', 'None', 'nan') to standardized empty nulls.",
                records_affected=null_tokens_standardized,
                fields_affected=[c for c in stripped_cols if int(df_export[c].isna().sum()) > 0],
                severity="CLEANED" if null_tokens_standardized > 0 else "INFO",
            ),
            CleaningOperationItem(
                operation_code="REMOVE_EXACT_DUPLICATES",
                title="Exact Full-Row Duplicate Removal",
                description="Removed only 100%-identical duplicate rows (keep='first'); conflicting IDs preserved.",
                records_affected=len(removed_dup_row_numbers),
                fields_affected=stripped_cols if removed_dup_row_numbers else [],
                severity="CLEANED" if removed_dup_row_numbers else "INFO",
            ),
            CleaningOperationItem(
                operation_code="VALIDATE_TIMESTAMPS",
                title="Timestamp Parsing & Canonical Formatting",
                description="Validated timestamps and standardized parseable values to YYYY-MM-DD HH:MM:SS without fabricating invalid dates.",
                records_affected=standardized_timestamp_count + invalid_timestamp_count,
                fields_affected=[c for c in stripped_cols if c.lower() in TIMESTAMP_COL_NAMES or c.lower() in DATE_COL_NAMES],
                severity="FLAGGED" if invalid_timestamp_count > 0 else ("CLEANED" if standardized_timestamp_count > 0 else "INFO"),
            ),
            CleaningOperationItem(
                operation_code="VALIDATE_NUMERIC_TYPES",
                title="Numeric Coercion & Domain Range Check",
                description="Validated numeric fields, stripped formatting commas, and flagged non-numeric or negative anomalies.",
                records_affected=corrupted_numeric_count + negative_value_flags,
                fields_affected=numeric_cols_cleaned,
                severity="FLAGGED" if (corrupted_numeric_count + negative_value_flags) > 0 else "INFO",
            ),
            CleaningOperationItem(
                operation_code="FLAG_CRITICAL_MISSING",
                title="Critical Field Missing-Value Audit",
                description="Flagged missing values in IDs, amounts, timestamps, or targets without inventing transaction values.",
                records_affected=critical_missing_count,
                fields_affected=[a["column"] for a in critical_missing_alerts],
                severity="FLAGGED" if critical_missing_count > 0 else "INFO",
            ),
            CleaningOperationItem(
                operation_code="PRESERVE_SENTINELS_AND_AUDIT",
                title="Audit Labels & Sentinel Preservation",
                description=(
                    f"Preserved target/audit fields (including {structural_nulls_count:,} structural Fraud_Type nulls on genuine rows"
                    + (f" and {sentinel_rows:,} 9999.0 first-txn gap sentinels" if sentinel_rows else "")
                    + ") in human-readable CSV while tagging leakage-prone fields as ML-quarantined."
                ),
                records_affected=structural_nulls_count + sentinel_rows,
                fields_affected=schema_info.quarantined_columns,
                severity="PRESERVED",
            ),
        ]

        validation_warnings: List[str] = []
        if duplicate_conflict_ids:
            validation_warnings.append(
                f"Detected {len(duplicate_conflict_ids)} transaction IDs appearing multiple times with differing attributes; kept intact for review."
            )
        if critical_missing_count > 0:
            validation_warnings.append(
                f"Flagged {critical_missing_count} missing value(s) in critical fields without fabricating values."
            )
        if invalid_timestamp_count > 0:
            validation_warnings.append(
                f"Found {invalid_timestamp_count} unparseable timestamp cell(s); preserved original text and flagged rows."
            )
        if negative_value_flags > 0:
            validation_warnings.append(
                f"Detected {negative_value_flags} negative value anomaly(ies) in non-negative columns."
            )

        total_cells_modified = sum(len(cols_set) for cols_set in modified_cells_by_orig_row.values())
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        overview = DatasetOverview(
            session_id=session_id,
            dataset_name=safe_name,
            file_size_bytes=len(file_bytes),
            raw_rows=n_raw_rows,
            raw_columns=n_cols,
            cleaned_rows=len(df_export),
            cleaned_columns=n_cols,
            total_cells_modified=total_cells_modified,
            total_missing_before=total_missing_before,
            total_missing_after=total_missing_after,
            structural_nulls_count=structural_nulls_count,
            critical_missing_count=critical_missing_count,
            exact_duplicates_removed=len(removed_dup_row_numbers),
            duplicate_id_conflicts=len(duplicate_conflict_ids),
            chronological_timestamps=chronological_timestamps,
            timestamp_column_detected=timestamp_col_detected,
            created_at=created_at,
        )

        # Persist session audit state cleanly
        audit_payload = {
            "owner_user_id": owner_user_id,
            "overview": overview.model_dump(),
            "schema_classification": schema_info.model_dump(),
            "cleaning_operations": [op.model_dump() for op in cleaning_operations],
            "column_stats": [cs.model_dump() for cs in column_stats],
            "removed_duplicate_rows": removed_dup_row_numbers,
            "duplicate_conflict_ids": duplicate_conflict_ids[:50],
            "critical_missing_alerts": critical_missing_alerts,
            "validation_warnings": validation_warnings,
            "cleaned_orig_row_numbers": df_cleaned_work["_orig_row_num"].astype(int).tolist(),
            "modified_cells_by_orig_row": {str(k): sorted(list(v)) for k, v in modified_cells_by_orig_row.items() if v},
            "flagged_cells_by_orig_row": {str(k): sorted(list(v)) for k, v in flagged_cells_by_orig_row.items() if v},
            "flags_detail_by_orig_row": {str(k): v for k, v in flags_detail_by_orig_row.items() if v},
        }
        with (session_dir / "audit.json").open("w", encoding="utf-8") as fh:
            json.dump(audit_payload, fh, indent=2)

        initial_preview = self.get_preview(
            session_id,
            page=1,
            page_size=25,
            filter_mode="all",
            owner_user_id=owner_user_id,
            is_admin=(owner_user_id is None),
        )

        logger.info(
            f"Dataset session created: id={session_id}, name={safe_name}, "
            f"raw={n_raw_rows}x{n_cols}, cleaned={len(df_export)}x{n_cols}, dedup={len(removed_dup_row_numbers)}"
        )

        return DatasetUploadResponse(
            overview=overview,
            schema_classification=schema_info,
            cleaning_operations=cleaning_operations,
            column_stats=column_stats,
            removed_duplicate_rows=removed_dup_row_numbers,
            duplicate_conflict_ids=duplicate_conflict_ids[:50],
            critical_missing_alerts=critical_missing_alerts,
            validation_warnings=validation_warnings,
            initial_preview=initial_preview,
        )

    @staticmethod
    def _authorize_audit_access(
        audit: Dict[str, Any],
        owner_user_id: Optional[int],
        is_admin: bool,
    ) -> None:
        if is_admin:
            return
        record_owner = audit.get("owner_user_id")
        if owner_user_id is None or record_owner != owner_user_id:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to access this dataset session.",
            )

    def get_summary(
        self,
        session_id: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> DatasetUploadResponse:
        sdir = self._validate_session_id(session_id)
        with (sdir / "audit.json").open("r", encoding="utf-8") as fh:
            audit = json.load(fh)
        self._authorize_audit_access(audit, owner_user_id=owner_user_id, is_admin=is_admin)
        preview = self.get_preview(
            session_id,
            page=1,
            page_size=25,
            filter_mode="all",
            owner_user_id=owner_user_id,
            is_admin=is_admin,
        )
        return DatasetUploadResponse(
            overview=DatasetOverview(**audit["overview"]),
            schema_classification=SchemaClassificationInfo(**audit["schema_classification"]),
            cleaning_operations=[CleaningOperationItem(**op) for op in audit["cleaning_operations"]],
            column_stats=[ColumnProfileItem(**cs) for cs in audit["column_stats"]],
            removed_duplicate_rows=audit["removed_duplicate_rows"],
            duplicate_conflict_ids=audit["duplicate_conflict_ids"],
            critical_missing_alerts=audit["critical_missing_alerts"],
            validation_warnings=audit["validation_warnings"],
            initial_preview=preview,
        )

    def get_preview(
        self,
        session_id: str,
        page: int = 1,
        page_size: int = 25,
        filter_mode: str = "all",
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> DatasetPreviewResponse:
        sdir = self._validate_session_id(session_id)
        with (sdir / "audit.json").open("r", encoding="utf-8") as fh:
            audit = json.load(fh)
        self._authorize_audit_access(audit, owner_user_id=owner_user_id, is_admin=is_admin)

        df_raw = pd.read_csv(sdir / "raw.csv", dtype=str, keep_default_na=False)
        cols = [str(c).strip() if str(c).strip() else f"unnamed_col_{i}" for i, c in enumerate(df_raw.columns)]
        df_raw.columns = cols
        df_cleaned = pd.read_csv(sdir / "cleaned.csv", dtype=str, keep_default_na=False)

        removed_set = set(audit["removed_duplicate_rows"])
        cleaned_orig_nums: List[int] = audit["cleaned_orig_row_numbers"]
        mod_map: Dict[str, List[str]] = audit["modified_cells_by_orig_row"]
        flag_map: Dict[str, List[str]] = audit["flagged_cells_by_orig_row"]
        detail_map: Dict[str, List[str]] = audit["flags_detail_by_orig_row"]

        cleaned_lookup = {orig_num: idx for idx, orig_num in enumerate(cleaned_orig_nums)}

        # Determine eligible 1-based original row numbers according to filter_mode
        all_row_nums = list(range(1, len(df_raw) + 1))
        if filter_mode == "modified_only":
            eligible_nums = [
                rn for rn in all_row_nums
                if rn in removed_set or str(rn - 1) in mod_map
            ]
        elif filter_mode == "flagged_only":
            eligible_nums = [rn for rn in all_row_nums if str(rn - 1) in flag_map]
        else:
            eligible_nums = all_row_nums

        total_filtered = len(eligible_nums)
        total_pages = max(1, math.ceil(total_filtered / page_size))
        safe_page = min(max(1, page), total_pages)
        start = (safe_page - 1) * page_size
        end = start + page_size
        page_nums = eligible_nums[start:end]

        raw_preview: List[PreviewRowItem] = []
        cleaned_preview: List[PreviewRowItem] = []

        for rn in page_nums:
            orig_idx_str = str(rn - 1)
            mods = mod_map.get(orig_idx_str, [])
            flags = flag_map.get(orig_idx_str, [])
            details = detail_map.get(orig_idx_str, [])
            is_removed = rn in removed_set

            status = (
                "REMOVED_DUPLICATE"
                if is_removed
                else ("FLAGGED" if flags else ("MODIFIED" if mods else "UNCHANGED"))
            )
            raw_row_dict = {c: self._to_json_safe(df_raw.iloc[rn - 1][c]) for c in cols}
            raw_preview.append(
                PreviewRowItem(
                    original_row_number=rn,
                    status=status,
                    modified_columns=mods,
                    flagged_columns=flags,
                    flags_detail=details,
                    data=raw_row_dict,
                )
            )

            if not is_removed and rn in cleaned_lookup:
                cidx = cleaned_lookup[rn]
                clean_row_dict = {c: self._to_json_safe(df_cleaned.iloc[cidx][c]) for c in cols}
                cleaned_preview.append(
                    PreviewRowItem(
                        original_row_number=rn,
                        status=status,
                        modified_columns=mods,
                        flagged_columns=flags,
                        flags_detail=details,
                        data=clean_row_dict,
                    )
                )

        col_dtypes = {cs["column_name"]: cs["cleaned_dtype"] for cs in audit["column_stats"]}

        return DatasetPreviewResponse(
            session_id=session_id,
            dataset_name=audit["overview"]["dataset_name"],
            page=safe_page,
            page_size=page_size,
            total_raw_rows=total_filtered if filter_mode != "all" else audit["overview"]["raw_rows"],
            total_cleaned_rows=len(cleaned_preview) if filter_mode != "all" else audit["overview"]["cleaned_rows"],
            total_pages=total_pages,
            filter_mode=filter_mode,
            columns=cols,
            column_dtypes=col_dtypes,
            raw_rows=raw_preview,
            cleaned_rows=cleaned_preview,
        )

    def get_download_info(
        self,
        session_id: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Tuple[Path, str]:
        sdir = self._validate_session_id(session_id)
        cleaned_path = sdir / "cleaned.csv"
        if not cleaned_path.exists():
            raise HTTPException(status_code=404, detail="Cleaned dataset file not found.")
        with (sdir / "audit.json").open("r", encoding="utf-8") as fh:
            audit = json.load(fh)
        self._authorize_audit_access(audit, owner_user_id=owner_user_id, is_admin=is_admin)
        orig_name = audit["overview"]["dataset_name"]
        return cleaned_path, f"cleaned_{orig_name}"

    def list_sessions(
        self,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> DatasetSessionListResponse:
        """Lists valid cleaned Dataset Studio workspace sessions scoped by ownership, newest first."""
        sessions: List[DatasetSessionSummary] = []
        if not self.workspace_dir.exists():
            return DatasetSessionListResponse(total=0, sessions=[])

        for entry in self.workspace_dir.iterdir():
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
                sessions.append(
                    DatasetSessionSummary(
                        session_id=ov["session_id"],
                        dataset_name=ov["dataset_name"],
                        cleaned_rows=ov["cleaned_rows"],
                        cleaned_columns=ov["cleaned_columns"],
                        detected_schema=sc["detected_schema"],
                        detected_target_column=sc.get("detected_target_column"),
                        target_validation_status=sc["target_validation_status"],
                        recommended_learning_mode=sc["recommended_learning_mode"],
                        timestamp_column_detected=ov.get("timestamp_column_detected"),
                        created_at=ov["created_at"],
                    )
                )
            except Exception as exc:
                logger.warning(f"Skipping unreadable dataset session '{entry.name}': {exc}")

        sessions.sort(key=lambda s: s.created_at, reverse=True)
        return DatasetSessionListResponse(total=len(sessions), sessions=sessions)


dataset_service = DatasetService()
