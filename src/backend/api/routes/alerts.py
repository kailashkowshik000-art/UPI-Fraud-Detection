"""
api/routes/alerts.py — Fraud Alert Management Endpoints
=======================================================
"""

from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from src.backend.db.dependencies import get_db
from src.backend.db.models.fraud_alert import FraudAlertModel
from src.backend.db.models.system_log import SystemLogModel
from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_analyst_or_admin,
    require_viewer_or_above,
)
from src.backend.schemas.database import (
    AlertListResponse,
    AlertResponseItem,
    AlertStatusUpdate
)

router = APIRouter(prefix="/alerts", tags=["Fraud Alerts"])

VALID_STATUSES = {"OPEN", "UNDER_REVIEW", "RESOLVED", "FALSE_POSITIVE"}


@router.get("", response_model=AlertListResponse)
def list_alerts(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    alert_status: Optional[str] = Query(None),
    alert_level: Optional[str] = Query(None),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db)
) -> AlertListResponse:
    """Retrieves paginated fraud alerts scoped to the caller (or all for administrators)."""
    query = db.query(FraudAlertModel)
    if not is_admin_principal(principal):
        owner_id = principal_owner_id(principal)
        if owner_id is None:
            raise HTTPException(status_code=403, detail="User ownership context required.")
        query = query.filter(
            FraudAlertModel.owner_user_id.is_not(None),
            FraudAlertModel.owner_user_id == owner_id,
        )

    if alert_status:
        query = query.filter(FraudAlertModel.alert_status == alert_status.upper())
    if alert_level:
        query = query.filter(FraudAlertModel.alert_level == alert_level.upper())

    total = query.count()
    records = query.order_by(FraudAlertModel.id.desc()).offset(offset).limit(limit).all()

    return AlertListResponse(
        total=total,
        limit=limit,
        offset=offset,
        alerts=[AlertResponseItem.model_validate(r) for r in records]
    )


@router.get("/{alert_id}", response_model=AlertResponseItem)
def get_alert_details(
    alert_id: int,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db)
) -> AlertResponseItem:
    """Retrieves details of an individual permitted fraud alert."""
    alert = db.query(FraudAlertModel).filter_by(id=alert_id).first()
    if not alert:
        raise HTTPException(
            status_code=404,
            detail=f"Fraud alert with id '{alert_id}' not found."
        )
    owner_id = principal_owner_id(principal)
    if not is_admin_principal(principal) and (
        alert.owner_user_id is None or owner_id is None or alert.owner_user_id != owner_id
    ):
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to access this fraud alert."
        )
    return AlertResponseItem.model_validate(alert)


@router.patch("/{alert_id}", response_model=AlertResponseItem)
def update_alert_status(
    alert_id: int,
    payload: AlertStatusUpdate,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db)
) -> AlertResponseItem:
    """Updates the investigative status of a fraud alert owned by the caller (or any alert for admin)."""
    status_upper = payload.alert_status.upper()
    if status_upper not in VALID_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid alert status '{payload.alert_status}'. Valid statuses: {sorted(list(VALID_STATUSES))}"
        )

    alert = db.query(FraudAlertModel).filter_by(id=alert_id).first()
    if not alert:
        raise HTTPException(
            status_code=404,
            detail=f"Fraud alert with id '{alert_id}' not found."
        )
    owner_id = principal_owner_id(principal)
    if not is_admin_principal(principal) and (
        alert.owner_user_id is None or owner_id is None or alert.owner_user_id != owner_id
    ):
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to modify this fraud alert."
        )

    old_status = alert.alert_status
    alert.alert_status = status_upper
    alert.updated_at = datetime.now(timezone.utc)

    # Log status transition
    note_info = f" Notes: {payload.notes}" if payload.notes else ""
    log_event = SystemLogModel(
        event_type="ALERT_STATUS_UPDATED",
        event_description=(
            f"Alert #{alert.id} (Txn: {alert.transaction_id}) status transitioned "
            f"from '{old_status}' to '{status_upper}'.{note_info}"
        ),
        severity="INFO"
    )
    db.add(log_event)

    db.commit()
    db.refresh(alert)
    return AlertResponseItem.model_validate(alert)
