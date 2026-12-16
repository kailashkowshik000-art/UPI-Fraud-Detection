"""
schemas/prediction.py — Prediction Request & Response Schemas
=============================================================
Defines structured API responses for individual and batch predictions,
health monitoring, and model registry introspection.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from src.backend.schemas.transaction import TransactionPayload
from src.backend.schemas.explanation import HumanReasonItem


class SinglePredictionRequest(BaseModel):
    """Request payload for single transaction inference."""
    transaction: TransactionPayload
    model_id: Optional[str] = Field(
        "optimized_lightgbm_app",
        description="Model identifier to evaluate. Defaults to primary application champion."
    )


class SinglePredictionResponse(BaseModel):
    """Response containing fraud prediction score, calibration, and classification."""
    transaction_id: Optional[str] = Field(None, description="Tracking identifier from payload")
    model_id: str = Field(..., description="Model identifier used for inference")
    model_name: str = Field(..., description="Full descriptive name of model")
    feature_group: str = Field(..., description="application_only (93) or combined (95)")
    features_used_count: int = Field(..., description="Number of model input features evaluated")
    
    # Mathematical Outputs
    raw_margin_score: float = Field(..., description="Raw model margin output f(x) (pre-sigmoid log-odds)")
    raw_probability: float = Field(..., description="Uncalibrated logistic probability p_raw = sigmoid(f(x))")
    calibrated_probability: float = Field(
        ..., description="Platt-calibrated probability p_cal = sigmoid(w*f(x) + b)"
    )
    
    # Classification & Decision Rule
    operating_threshold: float = Field(..., description="Stage 7 cost-optimized decision threshold t*")
    predicted_class: int = Field(..., description="Binary classification (1 = FRAUD, 0 = GENUINE)")
    predicted_label: str = Field(..., description="Human-readable decision ('FRAUD' or 'GENUINE')")
    risk_level: str = Field(..., description="Risk category: 'LOW', 'MEDIUM', 'HIGH', or 'CRITICAL'")
    
    # Execution Metadata
    inference_time_ms: float = Field(..., description="Inference latency in milliseconds")
    disclaimer: str = Field(..., description="Academic synthetic data research disclaimer")

    # Human-Readable SHAP Narrative & Investigation Guidance
    explanation_summary: Optional[str] = None
    top_risk_reasons: List[HumanReasonItem] = Field(default_factory=list)
    top_mitigating_reasons: List[HumanReasonItem] = Field(default_factory=list)
    recommended_actions: List[str] = Field(default_factory=list)
    evidence_distinction: Optional[str] = None


class BatchPredictionRequest(BaseModel):
    """Request payload for batch transaction inference."""
    transactions: List[TransactionPayload] = Field(
        ..., min_length=1, max_length=1000,
        description="List of transactions (1 to 1000 transactions per batch)"
    )
    model_id: Optional[str] = Field(
        "optimized_lightgbm_app",
        description="Model identifier to evaluate on entire batch."
    )
    workspace_id: str = Field("private", description="Workspace scope: 'private' or 'shared_demo'")
    visibility: str = Field("PRIVATE", description="Visibility: 'PRIVATE', 'SHARED_DEMO', or 'SHARED'")
    filename: Optional[str] = Field(None, description="Optional uploaded CSV filename")


class BatchSummary(BaseModel):
    """Summary statistics for a processed batch."""
    total_transactions: int
    predicted_fraud_count: int
    predicted_genuine_count: int
    fraud_prevalence_pct: float
    average_calibrated_probability: float
    high_or_critical_risk_count: int
    high_risk_count: int = 0
    critical_risk_count: int = 0
    operating_threshold: float


class BatchPredictionResponse(BaseModel):
    """Complete response for batch evaluation."""
    batch_id: Optional[str] = None
    workspace_id: str = "private"
    visibility: str = "PRIVATE"
    model_id: str
    summary: BatchSummary
    predictions: List[SinglePredictionResponse]
    total_batch_latency_ms: float
    disclaimer: str
    mapping_summary: Optional[Dict[str, Any]] = None


class CsvInspectionResponse(BaseModel):
    """Result of flexible CSV column & schema inspection prior to scoring."""
    filename: Optional[str] = None
    model_id: str
    feature_group: str
    total_rows_detected: int
    total_columns_detected: int
    valid_rows_count: int
    invalid_rows_count: int
    mapped_columns: Dict[str, str]
    mapped_count: int
    derived_features: List[str]
    derived_count: int
    ignored_columns: List[str]
    ignored_count: int
    ambiguous_columns: Dict[str, List[str]]
    missing_essential_fields: List[Dict[str, str]]
    missing_count: int
    duplicate_transaction_ids: List[str]
    row_issues: List[Dict[str, Any]]
    status_messages: List[str]
    can_score: bool


class ModelComparisonSummary(BaseModel):
    model_id: str
    model_name: str
    feature_group: str
    feature_count: int
    operating_threshold: float
    fraud_count: int
    genuine_count: int
    average_probability: float
    high_or_critical_risk_count: int
    latency_ms: float
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    pr_auc: Optional[float] = None
    roc_auc: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None


class BatchComparisonRow(BaseModel):
    transaction_id: str
    actual_label: Optional[int] = None
    primary_probability: float
    primary_prediction: str
    primary_risk_level: str
    secondary_probability: float
    secondary_prediction: str
    secondary_risk_level: str
    disagreement: bool


class BatchComparisonResponse(BaseModel):
    batch_id: Optional[str] = None
    filename: Optional[str] = None
    total_transactions: int
    has_ground_truth: bool = False
    primary_model: ModelComparisonSummary
    secondary_model: ModelComparisonSummary
    agreement_count: int
    agreement_pct: float
    disagreement_count: int
    disagreement_pct: float
    primary_only_fraud_count: int
    secondary_only_fraud_count: int
    both_fraud_count: int = 0
    both_genuine_count: int = 0
    investigations_created: int = 0
    rows: List[BatchComparisonRow]
    disclaimer: str


class ModelInfoItem(BaseModel):
    """Model information item for registry introspection."""
    model_id: str
    name: str
    tier: str
    feature_group: str
    feature_count: int
    operating_threshold: float
    calibrator: str
    requires_network_telemetry: bool
    is_default: bool
    description: str


class ModelListResponse(BaseModel):
    """Response schema for GET /api/v1/models."""
    total_models_available: int
    default_model: str
    models: List[ModelInfoItem]
    disclaimer: str


class HealthResponse(BaseModel):
    """Response schema for GET /api/v1/health."""
    status: str = "healthy"
    version: str
    models_loaded: int
    loaded_model_ids: List[str]
    database_connected: bool = True
    disclaimer: str
