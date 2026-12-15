"""
api/routes/unsupervised.py — Unsupervised Learning Lab Endpoints (Phase 15 Step 4)
================================================================================
"""

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_analyst_or_admin,
    require_viewer_or_above,
)
from src.backend.schemas.unsupervised import (
    UnsupervisedAnalyzeRequest,
    UnsupervisedCatalogResponse,
    UnsupervisedDatasetInspectResponse,
    UnsupervisedRunListResponse,
    UnsupervisedRunStatusResponse,
)
from src.backend.services.unsupervised_service import unsupervised_service

router = APIRouter(prefix="/unsupervised", tags=["Unsupervised Learning Lab"])


@router.get("/datasets", response_model=UnsupervisedCatalogResponse)
def get_unsupervised_catalog(
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> UnsupervisedCatalogResponse:
    """Lists safe datasets (owned by caller) and compatible unsupervised detectors."""
    return unsupervised_service.get_catalog(
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/datasets/inspect", response_model=UnsupervisedDatasetInspectResponse)
def inspect_unsupervised_dataset(
    dataset_ref: str = Query(..., description="Dataset reference (session:<id> or builtin:custom_80k_train)"),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> UnsupervisedDatasetInspectResponse:
    """Inspects columns, data types, missing values, and quarantined labels/leakage fields."""
    return unsupervised_service.inspect_dataset(
        dataset_ref=dataset_ref,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.post("/analyze", response_model=UnsupervisedRunStatusResponse)
def start_unsupervised_analysis(
    request: UnsupervisedAnalyzeRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
) -> UnsupervisedRunStatusResponse:
    """Validates feature quarantine (zero labels) and launches isolated anomaly detection."""
    return unsupervised_service.start_analysis(
        request,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/runs", response_model=UnsupervisedRunListResponse)
def list_unsupervised_runs(
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> UnsupervisedRunListResponse:
    """Lists completed experimental Unsupervised Lab runs owned by the caller (or all for admin)."""
    return unsupervised_service.list_runs(
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/runs/{run_id}", response_model=UnsupervisedRunStatusResponse)
def get_unsupervised_run_status(
    run_id: str,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> UnsupervisedRunStatusResponse:
    """Polls live anomaly detection progress and retrieves scored results & scatter/histogram data."""
    return unsupervised_service.get_run_status(
        run_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/runs/{run_id}/export")
def export_unsupervised_results_csv(
    run_id: str,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
) -> FileResponse:
    """Exports scored transactions, anomaly scores (0-100), flags, and reasons as CSV."""
    csv_path, filename = unsupervised_service.get_export_csv_info(
        run_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )
    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename=filename,
        headers={"X-Content-Type-Options": "nosniff"},
    )
