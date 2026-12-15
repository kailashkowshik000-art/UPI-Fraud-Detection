"""
schemas/unsupervised.py — Unsupervised Learning Lab Schemas (Phase 15 Step 4)
=============================================================================
Pydantic V2 schemas for label-free dataset inspection, algorithm selection,
live progress polling, anomaly deviation explanations, scatter/histogram visualizations,
optional post-hoc label overlap diagnostics, and CSV export.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class UnsupervisedAlgorithmItem(BaseModel):
    algo_id: str
    display_name: str
    family: str
    description: str
    default_params: Dict[str, Any] = Field(default_factory=dict)


class SkippedAlgorithmNote(BaseModel):
    algo_id: str
    display_name: str
    reason: str


class UnsupervisedDatasetOption(BaseModel):
    dataset_ref: str
    name: str
    source_type: str
    rows: int
    columns: int
    detected_schema: str
    has_binary_label: bool
    detected_label_column: Optional[str] = None
    recommended_learning_mode: str
    created_at: Optional[str] = None
    description: Optional[str] = None


class UnsupervisedCatalogResponse(BaseModel):
    datasets: List[UnsupervisedDatasetOption]
    algorithms: List[UnsupervisedAlgorithmItem]
    skipped_algorithms: List[SkippedAlgorithmNote]
    sealed_holdout_policy: str
    disclaimer: str


class UnsupervisedColumnInfo(BaseModel):
    column_name: str
    role: str
    dtype_kind: str
    missing_count: int
    unique_count: int
    mean_value: Optional[str] = None
    std_value: Optional[str] = None
    rationale: str


class UnsupervisedQuarantinedColumn(BaseModel):
    column_name: str
    role: Optional[str] = None
    reason: str


class UnsupervisedDatasetInspectResponse(BaseModel):
    dataset_ref: str
    dataset_name: str
    source_type: str
    total_rows: int
    total_columns: int
    total_missing_cells: int
    has_binary_label: bool
    detected_label_column: Optional[str] = None
    allowed_feature_columns: List[str]
    quarantined_columns: List[UnsupervisedQuarantinedColumn]
    columns: List[UnsupervisedColumnInfo]
    label_policy_note: str


class UnsupervisedAnalyzeRequest(BaseModel):
    dataset_ref: str
    algo_id: str = Field(..., description="local_outlier_factor, dbscan, pca_reconstruction, or one_class_svm")
    selected_features: Optional[List[str]] = None
    contamination: float = Field(0.05, ge=0.01, le=0.25)
    max_rows: int = Field(3000, ge=25, le=15000)
    scaler_type: str = Field("robust", pattern="^(robust|standard)$")
    n_neighbors: int = Field(20, ge=3, le=100)
    dbscan_min_samples: int = Field(6, ge=3, le=50)
    dbscan_eps: Optional[float] = Field(None, gt=0.0, le=50.0)
    include_post_hoc_evaluation: bool = True


class AnomalyDeviationItem(BaseModel):
    feature_name: str
    observed_value: Any
    baseline_reference: str
    deviation_score: float
    direction: str
    reason: str


class AnomalyTransactionItem(BaseModel):
    row_number: int
    transaction_id: str
    sender_id: Optional[str] = None
    receiver_id: Optional[str] = None
    timestamp: Optional[str] = None
    amount: Optional[float] = None
    anomaly_score: float
    raw_anomaly_score: float
    is_anomaly: bool
    primary_reason: str
    explanation_summary: str
    top_deviations: List[AnomalyDeviationItem] = Field(default_factory=list)
    feature_values: Dict[str, Any] = Field(default_factory=dict)


class ScoreHistogramBin(BaseModel):
    bin_label: str
    normal_count: int
    anomaly_count: int


class ScatterPointItem(BaseModel):
    pc1: float
    pc2: float
    anomaly_score: float
    is_anomaly: bool
    transaction_id: str


class PostHocOverlapSummary(BaseModel):
    label_column: str
    flagged_total: int
    flagged_true_fraud_overlap: int
    flagged_genuine_outliers: int
    fraud_capture_rate_pct: float
    anomaly_precision_vs_label_pct: float
    genuine_false_alarm_rate_pct: float
    note: str


class UnsupervisedRunResult(BaseModel):
    run_id: str
    status: str
    progress_pct: int
    current_stage: str
    dataset_ref: str
    dataset_name: str
    source_type: str
    algo_id: str
    algo_name: str
    algo_family: str
    runtime_sec: float
    rows_available: int
    rows_analyzed: int
    anomaly_count: int
    normal_count: int
    anomaly_rate_pct: float
    mean_anomaly_score: float
    max_anomaly_score: float
    contamination: float
    scaler_type: str
    params_used: Dict[str, Any]
    used_labels_during_fit: bool = False
    selected_features: List[str]
    quarantined_columns: List[UnsupervisedQuarantinedColumn]
    pca_variance_explained_pct: List[float]
    score_histogram: List[ScoreHistogramBin]
    scatter_points: List[ScatterPointItem]
    transactions: List[AnomalyTransactionItem]
    post_hoc_overlap: Optional[PostHocOverlapSummary] = None
    summary_narrative: str
    export_csv_path: str
    experimental_only: bool = True
    production_registered: bool = False
    disclaimer: str


class UnsupervisedRunStatusResponse(BaseModel):
    run_id: str
    status: str = Field(..., description="queued, running, completed, or failed")
    progress_pct: int
    current_stage: str
    created_at: str
    error_message: Optional[str] = None
    result: Optional[UnsupervisedRunResult] = None


class UnsupervisedRunSummaryItem(BaseModel):
    run_id: str
    dataset_name: str
    algo_id: str
    algo_name: str
    rows_analyzed: int
    anomaly_count: int
    anomaly_rate_pct: float
    created_at: str


class UnsupervisedRunListResponse(BaseModel):
    total: int
    runs: List[UnsupervisedRunSummaryItem]
