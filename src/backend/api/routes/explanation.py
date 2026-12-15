"""
api/routes/explanation.py — SHAP Prediction Explanation Endpoint
================================================================
"""

from fastapi import APIRouter, Depends
from src.backend.middleware.auth import AuthenticatedContext, require_analyst_or_admin
from src.backend.schemas.explanation import (
    ExplanationRequest,
    ExplanationResponse
)
from src.backend.services.explanation_service import explanation_service

router = APIRouter(tags=["Explainable AI (SHAP)"])


@router.post("/explain", response_model=ExplanationResponse)
def explain_transaction_prediction(
    request: ExplanationRequest,
    _: AuthenticatedContext = Depends(require_analyst_or_admin),
) -> ExplanationResponse:
    """
    Computes local SHAP attributions using TreeExplainer in raw margin space f(x).
    Identifies the key features pushing the transaction toward a fraud classification
    or acting as mitigating trust anchors.
    """
    return explanation_service.explain_transaction(
        payload=request.transaction,
        model_id=request.model_id,
        top_n=request.top_n or 5
    )
