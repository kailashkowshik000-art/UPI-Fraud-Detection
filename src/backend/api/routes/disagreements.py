"""
api/routes/disagreements.py — Model Disagreement Investigation Endpoints
======================================================================
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.backend.db.dependencies import get_db
from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_analyst_or_admin,
    require_viewer_or_above,
)
from src.backend.schemas.disagreement import (
    DisagreementDetailResponse,
    DisagreementExplainabilityResponse,
    DisagreementHistoryItem,
    DisagreementListResponse,
    DisagreementNoteCreateRequest,
    DisagreementStatusUpdateRequest,
    DisagreementSummaryResponse,
)
from src.backend.services.disagreement_service import disagreement_service

router = APIRouter(prefix="/disagreements", tags=["Model Disagreement Investigation"])


@router.get("", response_model=DisagreementListResponse)
def list_disagreement_investigations(
    batch_id: Optional[str] = Query(None),
    disagreement_category: Optional[str] = Query(None),
    priority: Optional[str] = Query(None),
    review_status: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    include_shared_demo: bool = Query(False),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> DisagreementListResponse:
    return disagreement_service.list_investigations(
        db=db,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
        batch_id=batch_id,
        disagreement_category=disagreement_category,
        priority=priority,
        review_status=review_status,
        search=search,
        include_shared_demo=include_shared_demo,
        limit=limit,
        offset=offset,
    )


@router.get("/summary", response_model=DisagreementSummaryResponse)
def get_disagreement_summary(
    batch_id: Optional[str] = Query(None),
    include_shared_demo: bool = Query(False),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> DisagreementSummaryResponse:
    return disagreement_service.get_summary(
        db=db,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
        batch_id=batch_id,
        include_shared_demo=include_shared_demo,
    )


@router.get("/{investigation_id}", response_model=DisagreementDetailResponse)
def get_disagreement_detail(
    investigation_id: str,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> DisagreementDetailResponse:
    return disagreement_service.get_detail(
        db=db,
        investigation_id=investigation_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/{investigation_id}/explain", response_model=DisagreementExplainabilityResponse)
def get_disagreement_explainability(
    investigation_id: str,
    top_n: int = Query(5, ge=1, le=15),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> DisagreementExplainabilityResponse:
    return disagreement_service.get_explainability(
        db=db,
        investigation_id=investigation_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
        top_n=top_n,
    )


@router.patch("/{investigation_id}", response_model=DisagreementDetailResponse)
def update_disagreement_investigation(
    investigation_id: str,
    payload: DisagreementStatusUpdateRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db),
) -> DisagreementDetailResponse:
    actor_name = principal.user.username if principal.user else None
    return disagreement_service.update_investigation(
        db=db,
        investigation_id=investigation_id,
        owner_user_id=principal_owner_id(principal),
        actor_username=actor_name,
        is_admin=is_admin_principal(principal),
        review_status=payload.review_status,
        investigation_priority=payload.investigation_priority,
        analyst_notes=payload.analyst_notes,
    )


@router.post("/{investigation_id}/notes", response_model=DisagreementDetailResponse)
def add_disagreement_note(
    investigation_id: str,
    payload: DisagreementNoteCreateRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db),
) -> DisagreementDetailResponse:
    actor_name = principal.user.username if principal.user else None
    return disagreement_service.add_note(
        db=db,
        investigation_id=investigation_id,
        owner_user_id=principal_owner_id(principal),
        actor_username=actor_name,
        is_admin=is_admin_principal(principal),
        note=payload.note,
    )


@router.get("/{investigation_id}/history", response_model=List[DisagreementHistoryItem])
def get_disagreement_history(
    investigation_id: str,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> List[DisagreementHistoryItem]:
    return disagreement_service.get_history(
        db=db,
        investigation_id=investigation_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )
