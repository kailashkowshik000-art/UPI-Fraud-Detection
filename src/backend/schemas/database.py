"""
schemas/database.py — Pydantic Schemas for Database Entities & Analytics
=======================================================================
Defines serializable schemas for transactions, predictions, fraud alerts,
and system-wide analytics summary metrics.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, computed_field


class TransactionResponseItem(BaseModel):
    id: int
    transaction_id: str
    transaction_timestamp: datetime
    transaction_amount: float
    sender_id: Optional[str] = None
    receiver_id: Optional[str] = None
    transaction_channel: Optional[str] = None
    transaction_type: Optional[str] = None
    sender_bank: Optional[str] = None
    receiver_bank: Optional[str] = None
    transaction_status: str
    batch_id: Optional[str] = None
    workspace_id: str = "private"
    visibility: str = "PRIVATE"
    shared_with_user_ids: Optional[List[int]] = None
    raw_feature_snapshot: Optional[Dict[str, Any]] = None
    created_at: datetime

    @computed_field
    @property
    def has_feature_snapshot(self) -> bool:
        return bool(self.raw_feature_snapshot)

    model_config = {"from_attributes": True}


class PredictionResponseItem(BaseModel):
    id: int
    transaction_id: str
    model_name: str
    model_configuration: str
    raw_model_score: float
    calibrated_probability: float
    decision_threshold: float
    predicted_class: int
    risk_level: str
    prediction_timestamp: datetime
    inference_duration_ms: float
    analysis_user_id: Optional[int] = None
    batch_id: Optional[str] = None
    workspace_id: str = "private"
    explanation_json: Optional[Dict[str, Any]] = None

    model_config = {"from_attributes": True}


class AlertResponseItem(BaseModel):
    id: int
    prediction_id: int
    transaction_id: str
    alert_level: str
    alert_status: str
    alert_description: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class TransactionDetailResponse(BaseModel):
    transaction: TransactionResponseItem
    predictions: List[PredictionResponseItem]
    alerts: List[AlertResponseItem]


class TransactionListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    transactions: List[TransactionResponseItem]


class PredictionListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    predictions: List[PredictionResponseItem]


class AlertListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    alerts: List[AlertResponseItem]


class AlertStatusUpdate(BaseModel):
    alert_status: str = Field(
        ...,
        description="Updated status: OPEN, UNDER_REVIEW, RESOLVED, or FALSE_POSITIVE"
    )
    notes: Optional[str] = Field(None, description="Optional investigative audit notes")


class TransactionShareRequest(BaseModel):
    user_ids: List[int] = Field(..., description="User IDs granted read access to this transaction")
    visibility: str = Field("SHARED", description="'SHARED' or 'PRIVATE'")


class BatchRunSummaryItem(BaseModel):
    batch_id: str
    owner_user_id: int
    workspace_id: str
    visibility: str
    filename: Optional[str] = None
    model_used: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    fraud_count: int
    genuine_count: int
    high_risk_count: int
    critical_risk_count: int
    processing_duration_ms: float
    mapping_summary_json: Optional[Dict[str, Any]] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class AnalyticsSummaryResponse(BaseModel):
    total_transactions_analyzed: int
    total_predictions: int
    predicted_fraud_count: int
    predicted_genuine_count: int
    fraud_prediction_percentage: float
    open_alerts: int
    resolved_alerts: int
    high_risk_transactions: int
    disclaimer: str
