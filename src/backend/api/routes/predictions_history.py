"""
api/routes/predictions_history.py — Relational Prediction History Endpoints
==========================================================================
"""

from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_
from sqlalchemy.orm import Session

from src.backend.db.dependencies import get_db
from src.backend.db.models.prediction import PredictionModel
from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_viewer_or_above,
)
from src.backend.schemas.database import (
    PredictionListResponse,
    PredictionResponseItem
)

router = APIRouter(prefix="/predictions", tags=["Prediction History"])


@router.get("", response_model=PredictionListResponse)
def list_predictions(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    model_name: Optional[str] = Query(None),
    predicted_class: Optional[int] = Query(None, ge=0, le=1),
    risk_level: Optional[str] = Query(None),
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db)
) -> PredictionListResponse:
    """Retrieves paginated historical predictions scoped to the caller (or all for administrators)."""
    query = db.query(PredictionModel)
    if not is_admin_principal(principal):
        owner_id = principal_owner_id(principal)
        if owner_id is None:
            raise HTTPException(status_code=403, detail="User ownership context required.")
        query = query.filter(
            or_(
                PredictionModel.owner_user_id == owner_id,
                PredictionModel.analysis_user_id == owner_id,
            )
        )

    if model_name:
        query = query.filter(PredictionModel.model_name == model_name)
    if predicted_class is not None:
        query = query.filter(PredictionModel.predicted_class == predicted_class)
    if risk_level:
        query = query.filter(PredictionModel.risk_level == risk_level.upper())
    if start_date:
        query = query.filter(PredictionModel.prediction_timestamp >= start_date)
    if end_date:
        query = query.filter(PredictionModel.prediction_timestamp <= end_date)

    total = query.count()
    records = query.order_by(PredictionModel.id.desc()).offset(offset).limit(limit).all()

    return PredictionListResponse(
        total=total,
        limit=limit,
        offset=offset,
        predictions=[PredictionResponseItem.model_validate(r) for r in records]
    )


@router.get("/{prediction_id}", response_model=PredictionResponseItem)
def get_prediction_details(
    prediction_id: int,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db)
) -> PredictionResponseItem:
    """Retrieves an individual historical prediction record by ID."""
    pred = db.query(PredictionModel).filter_by(id=prediction_id).first()
    if not pred:
        raise HTTPException(
            status_code=404,
            detail=f"Prediction record with id '{prediction_id}' not found."
        )
    owner_id = principal_owner_id(principal)
    has_access = (
        is_admin_principal(principal)
        or (owner_id is not None and pred.owner_user_id == owner_id)
        or (owner_id is not None and getattr(pred, "analysis_user_id", None) == owner_id)
    )
    if not has_access:
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to access this prediction record."
        )

    return PredictionResponseItem.model_validate(pred)
