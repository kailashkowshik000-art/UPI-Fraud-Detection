"""
api/routes/prediction.py — Individual Transaction Fraud Inference Endpoint
===========================================================================
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.backend.db.dependencies import get_db
from src.backend.middleware.auth import (
    AuthenticatedContext,
    principal_owner_id,
    require_analyst_or_admin,
)
from src.backend.schemas.prediction import (
    SinglePredictionRequest,
    SinglePredictionResponse
)
from src.backend.services.prediction_service import prediction_service
from src.backend.services.persistence_service import persistence_service

router = APIRouter(tags=["Fraud Inference"])


@router.post("/predict", response_model=SinglePredictionResponse)
def predict_transaction_fraud(
    request: SinglePredictionRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db)
) -> SinglePredictionResponse:
    """
    Evaluates an individual UPI transaction for fraudulent activity.
    Performs RobustScaler normalization, one-hot encoding, raw margin inference,
    Platt probability calibration, and Stage 7 cost-optimized threshold classification.
    Atomically records transaction, prediction, and fraud alert in PostgreSQL.
    """
    # 1. Execute ML inference pipeline
    pred_response = prediction_service.predict_single(
        payload=request.transaction,
        model_id=request.model_id
    )

    # 2. Persist to relational database
    persistence_service.persist_single_prediction(
        db=db,
        payload=request.transaction,
        pred_resp=pred_response,
        owner_user_id=principal_owner_id(principal),
    )

    return pred_response
