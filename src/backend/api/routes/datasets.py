"""
api/routes/datasets.py — Dataset Management, Cleaning, Preview & Export Endpoints
===============================================================================
Implements Phase 15 Step 1 APIs under /api/v1/datasets.
"""

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_analyst_or_admin,
    require_viewer_or_above,
)
from src.backend.schemas.dataset import (
    DatasetPreviewResponse,
    DatasetSessionListResponse,
    DatasetUploadResponse,
)
from src.backend.services.dataset_service import dataset_service

router = APIRouter(prefix="/datasets", tags=["Dataset Studio"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB guard


@router.get("", response_model=DatasetSessionListResponse)
def list_dataset_sessions(
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> DatasetSessionListResponse:
    """Lists previously uploaded and cleaned Dataset Studio workspace sessions owned by caller."""
    return dataset_service.list_sessions(
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.post("/upload", response_model=DatasetUploadResponse)
async def upload_and_clean_dataset(
    file: UploadFile = File(...),
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
) -> DatasetUploadResponse:
    """
    Uploads a CSV transaction dataset to an isolated session workspace, performs transparent
    human-readable cleaning and schema classification, and returns before/after audit stats.
    """
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    allowed_content_types = {
        "",
        "text/csv",
        "application/csv",
        "application/vnd.ms-excel",
        "text/plain",
        "application/octet-stream",
    }
    ctype = (file.content_type or "").split(";")[0].strip().lower()
    if ctype not in allowed_content_types:
        raise HTTPException(status_code=400, detail=f"Unsupported upload Content-Type '{ctype}'.")

    # Stream upload in bounded chunks to reject oversized payloads before full RAM buffering
    chunks: list[bytes] = []
    total_read = 0
    chunk_size = 1024 * 1024  # 1 MB
    try:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Uploaded CSV exceeds 50 MB workspace limit.")
            chunks.append(chunk)
    finally:
        await file.close()

    contents = b"".join(chunks)
    if b"\x00" in contents:
        raise HTTPException(status_code=400, detail="Invalid CSV upload: binary NUL bytes detected.")

    return dataset_service.ingest_and_clean(
        file_bytes=contents,
        original_filename=file.filename,
        owner_user_id=principal_owner_id(principal),
    )


@router.get("/{session_id}", response_model=DatasetUploadResponse)
def get_dataset_summary(
    session_id: str,
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> DatasetUploadResponse:
    """Retrieves full audit summary and initial preview for a permitted uploaded dataset session."""
    return dataset_service.get_summary(
        session_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/{session_id}/preview", response_model=DatasetPreviewResponse)
def preview_dataset(
    session_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=5, le=100),
    filter_mode: str = Query("all", pattern="^(all|modified_only|flagged_only)$"),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> DatasetPreviewResponse:
    """Returns paginated raw and cleaned dataset previews with row/cell diff metadata."""
    return dataset_service.get_preview(
        session_id=session_id,
        page=page,
        page_size=page_size,
        filter_mode=filter_mode,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )


@router.get("/{session_id}/download")
def download_cleaned_dataset(
    session_id: str,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
) -> FileResponse:
    """Downloads the cleaned, human-readable CSV preserving original columns and values."""
    cleaned_path, download_name = dataset_service.get_download_info(
        session_id,
        owner_user_id=principal_owner_id(principal),
        is_admin=is_admin_principal(principal),
    )
    return FileResponse(
        path=str(cleaned_path),
        media_type="text/csv",
        filename=download_name,
        headers={"X-Content-Type-Options": "nosniff"},
    )
