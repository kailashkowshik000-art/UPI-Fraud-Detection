"""
schemas/dataset.py — Dataset Management, Cleaning & Inspection Schemas
======================================================================
Pydantic V2 schemas for Phase 15 Step 1: CSV upload, raw vs. cleaned preview,
schema classification preparation, missing/duplicate audit, and CSV export.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CleaningOperationItem(BaseModel):
    operation_code: str
    title: str
    description: str
    records_affected: int
    fields_affected: List[str] = Field(default_factory=list)
    severity: str = Field(..., description="INFO, CLEANED, FLAGGED, or PRESERVED")


class ColumnProfileItem(BaseModel):
    column_name: str
    raw_dtype: str
    cleaned_dtype: str
    semantic_role: str = Field(
        ...,
        description="ml_input, target, quarantined_metadata, identifier, temporal_source, or unclassified",
    )
    missing_before: int
    missing_after: int
    unique_before: int
    unique_after: int
    min_before: Optional[str] = None
    max_before: Optional[str] = None
    mean_before: Optional[str] = None
    min_after: Optional[str] = None
    max_after: Optional[str] = None
    mean_after: Optional[str] = None
    sample_values: List[str] = Field(default_factory=list)


class SchemaClassificationInfo(BaseModel):
    detected_schema: str = Field(
        ...,
        description="synthetic_2026_47_features, custom_80k_20k_38_columns, or generic_csv",
    )
    schema_label: str
    schema_match_pct: float
    candidate_target_columns: List[str] = Field(default_factory=list)
    detected_target_column: Optional[str] = None
    target_validation_status: str = Field(
        ...,
        description="VALID_BINARY_SUPERVISED, INVALID_OR_UNUSABLE, or NONE_DETECTED",
    )
    target_validation_reason: str
    recommended_learning_mode: str = Field(..., description="supervised or unsupervised")
    quarantined_columns: List[str] = Field(default_factory=list)
    ml_input_columns: List[str] = Field(default_factory=list)


class DatasetOverview(BaseModel):
    session_id: str
    dataset_name: str
    file_size_bytes: int
    raw_rows: int
    raw_columns: int
    cleaned_rows: int
    cleaned_columns: int
    total_cells_modified: int
    total_missing_before: int
    total_missing_after: int
    structural_nulls_count: int
    critical_missing_count: int
    exact_duplicates_removed: int
    duplicate_id_conflicts: int
    chronological_timestamps: Optional[bool] = None
    timestamp_column_detected: Optional[str] = None
    created_at: str


class PreviewRowItem(BaseModel):
    original_row_number: int
    status: str = Field(..., description="UNCHANGED, MODIFIED, FLAGGED, or REMOVED_DUPLICATE")
    modified_columns: List[str] = Field(default_factory=list)
    flagged_columns: List[str] = Field(default_factory=list)
    flags_detail: List[str] = Field(default_factory=list)
    data: Dict[str, Any]


class DatasetPreviewResponse(BaseModel):
    session_id: str
    dataset_name: str
    page: int
    page_size: int
    total_raw_rows: int
    total_cleaned_rows: int
    total_pages: int
    filter_mode: str
    columns: List[str]
    column_dtypes: Dict[str, str]
    raw_rows: List[PreviewRowItem]
    cleaned_rows: List[PreviewRowItem]


class DatasetUploadResponse(BaseModel):
    overview: DatasetOverview
    schema_classification: SchemaClassificationInfo
    cleaning_operations: List[CleaningOperationItem]
    column_stats: List[ColumnProfileItem]
    removed_duplicate_rows: List[int] = Field(default_factory=list)
    duplicate_conflict_ids: List[str] = Field(default_factory=list)
    critical_missing_alerts: List[Dict[str, Any]] = Field(default_factory=list)
    validation_warnings: List[str] = Field(default_factory=list)
    initial_preview: DatasetPreviewResponse


class DatasetSessionSummary(BaseModel):
    session_id: str
    dataset_name: str
    cleaned_rows: int
    cleaned_columns: int
    detected_schema: str
    detected_target_column: Optional[str] = None
    target_validation_status: str
    recommended_learning_mode: str
    timestamp_column_detected: Optional[str] = None
    created_at: str


class DatasetSessionListResponse(BaseModel):
    total: int
    sessions: List[DatasetSessionSummary]
