"""
api/routes/transactions.py — Relational Transaction Query Endpoints
==================================================================
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_
from sqlalchemy.orm import Session

from src.backend.db.dependencies import get_db
from src.backend.db.models.transaction import TransactionModel
from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_analyst_or_admin,
    require_viewer_or_above,
)
from src.backend.schemas.database import (
    TransactionListResponse,
    TransactionDetailResponse,
    TransactionResponseItem,
    TransactionShareRequest,
    PredictionResponseItem,
    AlertResponseItem
)
from src.backend.schemas.explanation import ExplanationResponse
from src.backend.services.explanation_service import explanation_service

router = APIRouter(prefix="/transactions", tags=["Transaction History"])


@router.get("", response_model=TransactionListResponse)
def list_transactions(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    sender_id: Optional[str] = Query(None),
    receiver_id: Optional[str] = Query(None),
    transaction_status: Optional[str] = Query(None),
    min_amount: Optional[float] = Query(None, ge=0.0),
    max_amount: Optional[float] = Query(None, ge=0.0),
    include_shared_demo: bool = Query(False, description="Include shared_demo workspace transactions"),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db)
) -> TransactionListResponse:
    """Retrieves paginated transaction records scoped to the caller (or all for administrators)."""
    query = db.query(TransactionModel)
    if not is_admin_principal(principal):
        owner_id = principal_owner_id(principal)
        if owner_id is None:
            raise HTTPException(status_code=403, detail="User ownership context required.")
        allowed_clauses = [
            TransactionModel.owner_user_id == owner_id,
            TransactionModel.visibility == "SHARED",
        ]
        if include_shared_demo:
            allowed_clauses.append(TransactionModel.visibility == "SHARED_DEMO")
        query = query.filter(or_(*allowed_clauses))

    if sender_id:
        query = query.filter(TransactionModel.sender_id == sender_id)
    if receiver_id:
        query = query.filter(TransactionModel.receiver_id == receiver_id)
    if transaction_status:
        query = query.filter(TransactionModel.transaction_status == transaction_status)
    if min_amount is not None:
        query = query.filter(TransactionModel.transaction_amount >= min_amount)
    if max_amount is not None:
        query = query.filter(TransactionModel.transaction_amount <= max_amount)

    if is_admin_principal(principal):
        total = query.count()
        records = query.order_by(TransactionModel.id.desc()).offset(offset).limit(limit).all()
    else:
        owner_id = principal_owner_id(principal)
        all_candidates = query.order_by(TransactionModel.id.desc()).all()
        permitted = [
            r for r in all_candidates
            if r.owner_user_id == owner_id
            or (include_shared_demo and getattr(r, "visibility", "PRIVATE") == "SHARED_DEMO")
            or (
                getattr(r, "visibility", "PRIVATE") == "SHARED"
                and owner_id in (getattr(r, "shared_with_user_ids", None) or [])
            )
        ]
        total = len(permitted)
        records = permitted[offset:offset + limit]

    return TransactionListResponse(
        total=total,
        limit=limit,
        offset=offset,
        transactions=[TransactionResponseItem.model_validate(r) for r in records]
    )


@router.get("/{transaction_id}", response_model=TransactionDetailResponse)
def get_transaction_details(
    transaction_id: str,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db)
) -> TransactionDetailResponse:
    """Retrieves full details, prediction history, and alerts for a permitted transaction."""
    txn = db.query(TransactionModel).filter_by(transaction_id=transaction_id).first()
    if not txn:
        raise HTTPException(
            status_code=404,
            detail=f"Transaction with id '{transaction_id}' not found."
        )
    owner_id = principal_owner_id(principal)
    is_shared_demo = getattr(txn, "visibility", "PRIVATE") == "SHARED_DEMO"
    shared_list = getattr(txn, "shared_with_user_ids", None) or []
    is_shared_to_user = getattr(txn, "visibility", "PRIVATE") == "SHARED" and owner_id in shared_list
    if not is_admin_principal(principal) and not is_shared_demo and not is_shared_to_user and (
        txn.owner_user_id is None or owner_id is None or txn.owner_user_id != owner_id
    ):
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to access this transaction."
        )

    return TransactionDetailResponse(
        transaction=TransactionResponseItem.model_validate(txn),
        predictions=[PredictionResponseItem.model_validate(p) for p in txn.predictions],
        alerts=[AlertResponseItem.model_validate(a) for a in txn.alerts]
    )


@router.get("/{transaction_id}/explain", response_model=ExplanationResponse)
def explain_persisted_transaction(
    transaction_id: str,
    model_id: Optional[str] = Query(None, description="Optional model override for SHAP attribution."),
    top_n: int = Query(5, ge=1, le=25),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> ExplanationResponse:
    """
    Recomputes authentic TreeSHAP explanations and investigative recommendations
    from a persisted transaction's captured raw_feature_snapshot.
    """
    return explanation_service.explain_persisted_transaction(
        db=db,
        transaction_id=transaction_id,
        model_id=model_id,
        top_n=top_n,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.post("/{transaction_id}/share", response_model=TransactionResponseItem)
def share_transaction(
    transaction_id: str,
    payload: TransactionShareRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db),
) -> TransactionResponseItem:
    """Explicitly shares a transaction with authorized user IDs (owner or admin only)."""
    txn = db.query(TransactionModel).filter_by(transaction_id=transaction_id).first()
    if not txn:
        raise HTTPException(status_code=404, detail=f"Transaction '{transaction_id}' not found.")

    owner_id = principal_owner_id(principal)
    if not is_admin_principal(principal) and txn.owner_user_id != owner_id:
        raise HTTPException(status_code=403, detail="Only the transaction owner or an administrator can share this record.")

    vis = payload.visibility.upper()
    if vis not in {"SHARED", "PRIVATE"}:
        raise HTTPException(status_code=400, detail="Visibility must be 'SHARED' or 'PRIVATE'.")

    txn.visibility = vis
    txn.shared_with_user_ids = sorted(set(int(u) for u in payload.user_ids)) if vis == "SHARED" else []
    db.commit()
    db.refresh(txn)
    return TransactionResponseItem.model_validate(txn)
