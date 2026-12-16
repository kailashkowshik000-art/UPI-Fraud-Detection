"""
schemas/disagreement.py — Model Disagreement Investigation Schemas
================================================================
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DisagreementHistoryItem(BaseModel):
    id: int
    investigation_id: str
    actor_user_id: Optional[int] = None
    actor_username: Optional[str] = None
    action_type: str
    previous_status: Optional[str] = None
    new_status: Optional[str] = None
    previous_priority: Optional[str] = None
    new_priority: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class DisagreementInvestigationItem(BaseModel):
    id: int
    investigation_id: str
    transaction_id: str
    batch_id: str
    owner_user_id: int
    workspace_id: str
    visibility: str
    lightgbm_probability: float
    lightgbm_prediction: str
    lightgbm_threshold: float
    catboost_probability: float
    catboost_prediction: str
    catboost_threshold: float
    probability_delta: float
    disagreement_category: str
    investigation_priority: str
    review_status: str
    analyst_notes: Optional[str] = None
    reviewer_id: Optional[int] = None
    reviewed_at: Optional[datetime] = None
    ground_truth_label: Optional[int] = None
    transaction_amount: Optional[float] = None
    transaction_type: Optional[str] = None
    channel: Optional[str] = None
    sender_id: Optional[str] = None
    receiver_id: Optional[str] = None
    transaction_timestamp: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DisagreementSummaryResponse(BaseModel):
    total_disagreements: int
    lightgbm_only_fraud: int
    catboost_only_fraud: int
    both_fraud: int
    both_genuine: int
    unreviewed_count: int
    confirmed_fraud_count: int
    false_positive_count: int


class DisagreementListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    summary: DisagreementSummaryResponse
    items: List[DisagreementInvestigationItem]


class DisagreementAnalysisBlock(BaseModel):
    flagged_model: str
    cleared_model: str
    probability_delta: float
    lightgbm_threshold_margin: float
    catboost_threshold_margin: float
    near_threshold_flag: bool
    additional_features_only_in_combined: List[str]
    additional_feature_values: Dict[str, Any] = Field(default_factory=dict)
    objective_summary: str


class DisagreementDetailResponse(BaseModel):
    investigation: DisagreementInvestigationItem
    transaction_metadata: Dict[str, Any]
    analysis: DisagreementAnalysisBlock
    history: List[DisagreementHistoryItem]


class ModelShapFeatureItem(BaseModel):
    feature_name: str
    raw_value: Any = None
    shap_value: float
    direction: str


class ModelExplainabilityBlock(BaseModel):
    model_id: str
    model_name: str
    available: bool
    unavailable_reason: Optional[str] = None
    calibrated_probability: Optional[float] = None
    operating_threshold: Optional[float] = None
    predicted_label: Optional[str] = None
    top_positive_contributors: List[ModelShapFeatureItem] = Field(default_factory=list)
    top_negative_contributors: List[ModelShapFeatureItem] = Field(default_factory=list)


class FeatureImportanceComparisonItem(BaseModel):
    feature_name: str
    lightgbm_shap: Optional[float] = None
    catboost_shap: Optional[float] = None
    raw_value: Any = None


class DisagreementExplainabilityResponse(BaseModel):
    investigation_id: str
    transaction_id: str
    lightgbm_explanation: ModelExplainabilityBlock
    catboost_explanation: ModelExplainabilityBlock
    feature_importance_comparison: List[FeatureImportanceComparisonItem] = Field(default_factory=list)
    evidence_note: str


class DisagreementStatusUpdateRequest(BaseModel):
    review_status: Optional[str] = Field(
        None,
        description="PENDING, UNDER_REVIEW, CONFIRMED_FRAUD, FALSE_POSITIVE, or INCONCLUSIVE",
    )
    investigation_priority: Optional[str] = Field(
        None,
        description="CRITICAL, HIGH, MEDIUM, or LOW",
    )
    analyst_notes: Optional[str] = Field(None, max_length=4000)


class DisagreementNoteCreateRequest(BaseModel):
    note: str = Field(..., min_length=1, max_length=4000)
