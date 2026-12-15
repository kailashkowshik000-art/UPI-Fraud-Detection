"""
api/routes/batch.py — Batch Transaction Fraud Inference Endpoint
================================================================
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
    BatchPredictionRequest,
    BatchPredictionResponse
)
from src.backend.services.batch_service import batch_service
from src.backend.services.persistence_service import persistence_service

router = APIRouter(tags=["Fraud Inference"])


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_transactions_batch(
    request: BatchPredictionRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db)
) -> BatchPredictionResponse:
    """
    Evaluates a batch of up to 1,000 UPI transactions using vectorized preprocessing and scoring.
    Returns per-transaction classification decisions and aggregated batch prevalence statistics.
    Bulk-persists transactions, predictions, and alerts in PostgreSQL.
    """
    # 0. Validate ownership of all submitted transaction IDs before ML inference.
    #    Rejects the entire batch with HTTP 403 on any cross-user ownership conflict,
    #    including transactions with NULL ownership.
    submitted_ids = [t.transaction_id for t in request.transactions if t.transaction_id]
    persistence_service.validate_transaction_ownership(
        db=db,
        transaction_ids=submitted_ids,
        owner_user_id=principal_owner_id(principal),
    )

    # 1. Execute vectorized ML inference pipeline
    batch_response = batch_service.predict_batch(
        payloads=request.transactions,
        model_id=request.model_id
    )

    # 2. Bulk persist to relational database
    persistence_service.persist_batch_predictions(
        db=db,
        payloads=request.transactions,
        batch_resp=batch_response,
        owner_user_id=principal_owner_id(principal),
    )

    return batch_response
