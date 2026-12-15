"""
schemas/supervised.py — Supervised Learning Lab Schemas (Phase 15 Step 3)
=========================================================================
Pydantic V2 schemas for dataset/target selection, leakage quarantine reporting,
training configuration, live progress polling, and experimental model evaluation.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SupervisedModelCatalogItem(BaseModel):
    model_id: str
    display_name: str
    family: str
    supports_class_weight: bool
    description: str


class SupervisedDatasetOption(BaseModel):
    dataset_ref: str
    name: str
    source_type: str
    rows: int
    columns: int
    detected_schema: str
    detected_target_column: Optional[str] = None
    target_validation_status: str
    recommended_learning_mode: str
    timestamp_column: Optional[str] = None
    created_at: Optional[str] = None
    description: Optional[str] = None


class SupervisedCatalogResponse(BaseModel):
    datasets: List[SupervisedDatasetOption]
    models: List[SupervisedModelCatalogItem]
    sealed_holdout_policy: str
    disclaimer: str


class SupervisedClassDistribution(BaseModel):
    genuine_count: int
    fraud_count: int
    total_labelled: int
    fraud_prevalence_pct: float
    imbalance_ratio: Optional[str] = None


class SupervisedColumnInfo(BaseModel):
    column_name: str
    role: str
    dtype_kind: str
    missing_count: int
    unique_count: int
    rationale: str


class SupervisedQuarantinedColumn(BaseModel):
    column_name: str
    role: Optional[str] = None
    reason: str


class SupervisedDatasetInspectResponse(BaseModel):
    dataset_ref: str
    dataset_name: str
    source_type: str
    total_rows: int
    total_columns: int
    timestamp_column: Optional[str] = None
    chronological_split_available: bool
    candidate_target_columns: List[str]
    valid_binary_targets: List[str]
    selected_target_column: Optional[str] = None
    target_is_valid: bool
    target_validation_message: str
    class_distribution: SupervisedClassDistribution
    allowed_feature_columns: List[str]
    quarantined_columns: List[SupervisedQuarantinedColumn]
    columns: List[SupervisedColumnInfo]
    sealed_holdouts_excluded_note: str


class SupervisedTrainRequest(BaseModel):
    dataset_ref: str
    target_column: str
    model_ids: List[str] = Field(..., min_length=1)
    selected_features: Optional[List[str]] = None
    split_strategy: str = Field("chronological", pattern="^(chronological|stratified_random)$")
    train_ratio: float = Field(0.75, ge=0.50, le=0.90)
    max_rows: Optional[int] = Field(25000, ge=100, le=200000)
    scaler_type: str = Field("robust", pattern="^(robust|standard)$")
    imbalance_strategy: str = Field("balanced_weights", pattern="^(balanced_weights|none)$")
    decision_threshold: float = Field(0.50, ge=0.05, le=0.95)
    random_seed: int = Field(42, ge=0, le=99999)


class CurvePoint(BaseModel):
    x: float
    y: float


class FeatureImportanceItem(BaseModel):
    feature_name: str
    importance: float
    normalized_pct: float


class ConfusionMatrixCounts(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class SupervisedModelMetrics(BaseModel):
    pr_auc: float
    roc_auc: float
    f1_score: float
    precision: float
    recall: float
    accuracy: float
    specificity: float
    best_f1_threshold: float
    best_f1_score: float


class SupervisedModelResult(BaseModel):
    model_id: str
    display_name: str
    family: str
    training_time_sec: float
    metrics: SupervisedModelMetrics
    confusion_matrix: ConfusionMatrixCounts
    roc_curve: List[CurvePoint]
    pr_curve: List[CurvePoint]
    top_features: List[FeatureImportanceItem]
    plain_english_summary: str
    artifact_path: str
    experimental_model: bool = True
    production_registered: bool = False


class SupervisedRunResult(BaseModel):
    run_id: str
    status: str
    progress_pct: int
    current_stage: str
    completed_models: List[str]
    dataset_ref: str
    dataset_name: str
    source_type: str
    target_column: str
    rows_loaded: int
    rows_used: int
    train_rows: int
    test_rows: int
    train_class_counts: Dict[str, int]
    test_class_counts: Dict[str, int]
    split_strategy: str
    split_note: str
    preprocessor_fit_scope: str
    scaler_type: str
    imbalance_strategy: str
    decision_threshold: float
    random_seed: int
    selected_raw_features: List[str]
    derived_causal_features: List[str]
    quarantined_columns: List[SupervisedQuarantinedColumn]
    best_model_id: str
    best_model_name: str
    comparison_narrative: str
    models: List[SupervisedModelResult]
    experimental_only: bool = True
    production_registered: bool = False
    disclaimer: str


class SupervisedRunStatusResponse(BaseModel):
    run_id: str
    status: str = Field(..., description="queued, running, completed, or failed")
    progress_pct: int
    current_stage: str
    completed_models: List[str] = Field(default_factory=list)
    created_at: str
    error_message: Optional[str] = None
    result: Optional[SupervisedRunResult] = None


class SupervisedRunSummaryItem(BaseModel):
    run_id: str
    dataset_name: str
    target_column: str
    split_strategy: str
    train_rows: int
    test_rows: int
    best_model_name: str
    best_pr_auc: float
    model_count: int
    created_at: str


class SupervisedRunListResponse(BaseModel):
    total: int
    runs: List[SupervisedRunSummaryItem]
