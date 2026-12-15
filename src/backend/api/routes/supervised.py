"""
api/routes/supervised.py — Supervised Learning Lab Endpoints (Phase 15 Step 3)
==============================================================================
"""

from typing import Optional
from fastapi import APIRouter, Depends, Query

from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_analyst_or_admin,
    require_viewer_or_above,
)
from src.backend.schemas.supervised import (
    SupervisedCatalogResponse,
    SupervisedDatasetInspectResponse,
    SupervisedRunListResponse,
    SupervisedRunStatusResponse,
    SupervisedTrainRequest,
)
from src.backend.services.supervised_service import supervised_service

router = APIRouter(prefix="/supervised", tags=["Supervised Learning Lab"])


@router.get("/datasets", response_model=SupervisedCatalogResponse)
def get_supervised_catalog(
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> SupervisedCatalogResponse:
    """Lists safe labelled datasets (owned by caller) & training corpora and supported models."""
    return supervised_service.get_catalog(
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/datasets/inspect", response_model=SupervisedDatasetInspectResponse)
def inspect_supervised_dataset(
    dataset_ref: str = Query(..., description="Dataset reference (e.g. session:<id> or builtin:custom_80k_train)"),
    target_column: Optional[str] = Query(None, description="Explicit binary target column to inspect"),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> SupervisedDatasetInspectResponse:
    """Inspects features vs. target label, class imbalance, chronological availability, and leakage quarantine."""
    return supervised_service.inspect_dataset(
        dataset_ref=dataset_ref,
        target_column=target_column,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.post("/train", response_model=SupervisedRunStatusResponse)
def start_supervised_training(
    request: SupervisedTrainRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
) -> SupervisedRunStatusResponse:
    """Validates dataset/target/features against leakage rules and launches isolated model training."""
    return supervised_service.start_training(
        request,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/runs", response_model=SupervisedRunListResponse)
def list_supervised_runs(
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> SupervisedRunListResponse:
    """Lists completed experimental Supervised Lab runs owned by the caller (or all for admin)."""
    return supervised_service.list_runs(
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/runs/{run_id}", response_model=SupervisedRunStatusResponse)
def get_supervised_run_status(
    run_id: str,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> SupervisedRunStatusResponse:
    """Polls live training progress and retrieves completed model evaluation metrics & curves."""
    return supervised_service.get_run_status(
        run_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )
