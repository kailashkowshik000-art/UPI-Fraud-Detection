"""
schemas/explanation.py — SHAP Prediction Explanation Schemas
============================================================
Defines request and response schemas for local feature attributions
via TreeExplainer in raw margin space.
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from src.backend.schemas.transaction import TransactionPayload


class FeatureAttribution(BaseModel):
    """Individual feature attribution item."""
    feature_name: str
    feature_value: Any
    raw_value: Optional[Any] = None
    shap_attribution: float = Field(
        ..., description="Additive contribution in raw log-odds margin space f(x)"
    )
    direction: str = Field(
        ..., description="'INCREASES_FRAUD_RISK' if positive, 'DECREASES_FRAUD_RISK' if negative"
    )


class HumanReasonItem(BaseModel):
    """Human-readable SHAP driver mapped back to unscaled telemetry."""
    feature_name: str
    raw_field: str
    raw_value: Any
    shap_attribution: float
    direction: str
    category: str
    title: Optional[str] = None
    reason: str


class ExplanationRequest(BaseModel):
    """Request schema for POST /api/v1/explain."""
    transaction: TransactionPayload
    model_id: Optional[str] = Field(
        "optimized_lightgbm_app",
        description="Model to explain. Defaults to optimized_lightgbm_app."
    )
    top_n: Optional[int] = Field(
        5, ge=1, le=25,
        description="Number of top positive and top negative contributors to highlight."
    )


class ExplanationResponse(BaseModel):
    """Response schema containing local Shapley explanations."""
    transaction_id: Optional[str] = None
    model_id: str
    model_name: str
    feature_group: str
    feature_count: int
    
    # Mathematical Coordinates
    base_value: float = Field(
        ..., description="Expected model log-odds margin over training distribution phi_0"
    )
    raw_margin_score: float = Field(
        ..., description="Reconstructed raw model margin f(x) = phi_0 + sum(phi_j)"
    )
    calibrated_probability: float
    operating_threshold: float
    predicted_label: str
    risk_level: Optional[str] = None

    # Feature Attribution Breakdown
    top_positive_risk_contributors: List[FeatureAttribution] = Field(
        ..., description="Top features that increased the fraud prediction score"
    )
    top_negative_risk_contributors: List[FeatureAttribution] = Field(
        ..., description="Top features that decreased the fraud prediction score (trust anchors)"
    )
    all_feature_attributions: Dict[str, float] = Field(
        ..., description="Dictionary mapping all feature names to their respective SHAP values"
    )

    # Human-Readable Narrative & Investigative Guidance
    human_summary: Optional[str] = None
    human_readable_reasons: List[HumanReasonItem] = Field(default_factory=list)
    mitigating_reasons: List[HumanReasonItem] = Field(default_factory=list)
    recommended_actions: List[str] = Field(default_factory=list)
    evidence_distinction: Optional[str] = None
    snapshot_source: Optional[str] = None

    # Technical & Academic Notes
    output_space: str = "Raw Model Log-Odds Margin Space (f(x))"
    explanation_note: str = (
        "SHAP values quantify additive shifts in the model's raw log-odds margin f(x). "
        "Due to the non-linear sigmoid transformation of Platt calibration, SHAP values "
        "cannot be interpreted directly as linear percentage-point changes in calibrated probability."
    )
    disclaimer: str
