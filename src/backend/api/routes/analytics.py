"""
api/routes/analytics.py — Database-Backed Analytics Summary Endpoints
=====================================================================
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.backend.db.dependencies import get_db
from src.backend.db.models.transaction import TransactionModel
from src.backend.db.models.prediction import PredictionModel
from src.backend.db.models.fraud_alert import FraudAlertModel
from src.backend.core.config import settings
from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_viewer_or_above,
)
from src.backend.schemas.database import AnalyticsSummaryResponse

router = APIRouter(prefix="/analytics", tags=["System Analytics"])


@router.get("/summary", response_model=AnalyticsSummaryResponse)
def get_analytics_summary(
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> AnalyticsSummaryResponse:
    """
    Computes aggregate metrics from PostgreSQL tables.
    - Admin & Viewer: authorized read-only platform-wide aggregate statistics (zero PII).
    - Analyst: strictly scoped to the analyst's own transactions, predictions, and alerts.
    """
    role = (principal.user.role or "").lower() if principal.user else ""
    scope_to_owner = not (is_admin_principal(principal) or role == "viewer")
    owner_id = principal_owner_id(principal)

    txn_q = db.query(TransactionModel)
    pred_q = db.query(PredictionModel)
    alert_q = db.query(FraudAlertModel)

    if scope_to_owner:
        txn_q = txn_q.filter(TransactionModel.owner_user_id == owner_id)
        pred_q = pred_q.filter(PredictionModel.owner_user_id == owner_id)
        alert_q = alert_q.filter(FraudAlertModel.owner_user_id == owner_id)

    total_txns = txn_q.count()
    total_preds = pred_q.count()
    fraud_preds = pred_q.filter(PredictionModel.predicted_class == 1).count()
    genuine_preds = total_preds - fraud_preds
    fraud_pct = (fraud_preds / total_preds * 100.0) if total_preds > 0 else 0.0

    open_alerts = alert_q.filter(FraudAlertModel.alert_status == "OPEN").count()
    resolved_alerts = alert_q.filter(
        FraudAlertModel.alert_status.in_(["RESOLVED", "FALSE_POSITIVE"])
    ).count()
    high_risk_txns = pred_q.filter(
        PredictionModel.risk_level.in_(["HIGH", "CRITICAL"])
    ).count()

    return AnalyticsSummaryResponse(
        total_transactions_analyzed=total_txns,
        total_predictions=total_preds,
        predicted_fraud_count=fraud_preds,
        predicted_genuine_count=genuine_preds,
        fraud_prediction_percentage=round(fraud_pct, 4),
        open_alerts=open_alerts,
        resolved_alerts=resolved_alerts,
        high_risk_transactions=high_risk_txns,
        disclaimer=settings.DISCLAIMER
    )
