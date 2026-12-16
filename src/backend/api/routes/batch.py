"""
api/routes/batch.py — Batch Transaction Fraud Inference & Flexible CSV Endpoints
================================================================================
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.db.dependencies import get_db
from src.backend.db.models.batch_run import BatchAnalysisRunModel
from src.backend.middleware.auth import (
    AuthenticatedContext,
    is_admin_principal,
    principal_owner_id,
    require_analyst_or_admin,
    require_viewer_or_above,
)
from src.backend.schemas.database import BatchRunSummaryItem
from src.backend.schemas.prediction import (
    BatchComparisonResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    CsvInspectionResponse,
)
from src.backend.services.batch_service import batch_service
from src.backend.services.csv_feature_mapper import csv_feature_mapper
from src.backend.services.disagreement_service import disagreement_service
from src.backend.services.persistence_service import persistence_service

router = APIRouter(tags=["Fraud Inference"])

MAX_CSV_UPLOAD_BYTES = 25 * 1024 * 1024


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_transactions_batch(
    request: BatchPredictionRequest,
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db),
) -> BatchPredictionResponse:
    """
    Evaluates a batch of up to 1,000 UPI transactions using vectorized preprocessing and scoring.
    Supports private batches and shared demonstration workspace scoring without cross-user overwrite.
    """
    submitted_ids = [t.transaction_id for t in request.transactions if t.transaction_id]
    persistence_service.validate_transaction_ownership(
        db=db,
        transaction_ids=submitted_ids,
        owner_user_id=principal_owner_id(principal),
    )

    batch_response = batch_service.predict_batch(
        payloads=request.transactions,
        model_id=request.model_id,
    )

    persistence_service.persist_batch_predictions(
        db=db,
        payloads=request.transactions,
        batch_resp=batch_response,
        owner_user_id=principal_owner_id(principal),
        workspace_id=request.workspace_id,
        visibility=request.visibility,
        filename=request.filename,
    )

    return batch_response


async def _read_and_inspect_csv(
    file: UploadFile,
    model_id: str,
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > MAX_CSV_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="CSV file exceeds maximum 25 MB limit.")

    try:
        headers, rows, structural_issues = csv_feature_mapper.parse_csv_bytes(raw_bytes)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    if len(rows) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"CSV contains {len(rows)} rows, exceeding the maximum batch limit of {settings.MAX_BATCH_SIZE}.",
        )

    try:
        return csv_feature_mapper.inspect_and_prepare(
            headers=headers,
            rows=rows,
            model_id=model_id,
            filename=file.filename,
            structural_issues=structural_issues,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/predict/batch/inspect", response_model=CsvInspectionResponse)
async def inspect_batch_csv(
    file: UploadFile = File(...),
    model_id: str = Form("optimized_lightgbm_app"),
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
) -> CsvInspectionResponse:
    """
    Inspects an uploaded CSV of arbitrary column count and naming, returning
    mapped columns, derived features, ignored extra columns, and any missing
    essential source fields without scoring.
    """
    report = await _read_and_inspect_csv(file=file, model_id=model_id)
    return CsvInspectionResponse(**report.to_summary_dict())


@router.post("/predict/batch/upload", response_model=BatchPredictionResponse)
async def upload_and_predict_batch_csv(
    file: UploadFile = File(...),
    model_id: str = Form("optimized_lightgbm_app"),
    workspace_id: str = Form("private"),
    visibility: str = Form("PRIVATE"),
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db),
) -> BatchPredictionResponse:
    """
    Accepts a flexible CSV upload (variable column counts, aliases, extra columns,
    and supported derived features), validates ownership/shared-demo access,
    executes vectorized ML scoring, and persists batch results.
    """
    report = await _read_and_inspect_csv(file=file, model_id=model_id)
    summary_dict = report.to_summary_dict()

    if not report.can_score:
        reason_text = " ".join(report.status_messages)
        raise HTTPException(
            status_code=422,
            detail={
                "message": f"CSV cannot be scored yet. {reason_text}",
                "mapping_summary": summary_dict,
            },
        )

    submitted_ids = [
        str(r["transaction_id"])
        for r in report.prepared_records
        if r.get("transaction_id")
    ]
    persistence_service.validate_transaction_ownership(
        db=db,
        transaction_ids=submitted_ids,
        owner_user_id=principal_owner_id(principal),
    )

    batch_response = batch_service.predict_batch_from_records(
        records=report.prepared_records,
        model_id=model_id,
        mapping_summary=summary_dict,
        workspace_id=workspace_id,
        visibility=visibility,
    )

    persistence_service.persist_batch_predictions(
        db=db,
        payloads=report.prepared_records,
        batch_resp=batch_response,
        owner_user_id=principal_owner_id(principal),
        workspace_id=workspace_id,
        visibility=visibility,
        filename=file.filename,
        extra_snapshots=report.extra_snapshots,
        mapping_summary=summary_dict,
    )

    return batch_response


@router.post("/predict/batch/compare", response_model=BatchComparisonResponse)
async def compare_batch_models_csv(
    file: UploadFile = File(...),
    primary_model_id: str = Form("optimized_lightgbm_app"),
    secondary_model_id: str = Form("optimized_catboost_combined"),
    workspace_id: str = Form("private"),
    visibility: str = Form("PRIVATE"),
    principal: AuthenticatedContext = Depends(require_analyst_or_admin),
    db: Session = Depends(get_db),
) -> BatchComparisonResponse:
    """
    Compares predictions from two registered ML models (e.g. LightGBM App-Only
    vs. CatBoost Combined) on the exact same uploaded CSV transaction sequence.
    """
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > MAX_CSV_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="CSV file exceeds maximum 25 MB limit.")

    try:
        headers, rows, structural_issues = csv_feature_mapper.parse_csv_bytes(raw_bytes)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    if len(rows) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"CSV contains {len(rows)} rows, exceeding the maximum batch limit of {settings.MAX_BATCH_SIZE}.",
        )

    try:
        rep_primary = csv_feature_mapper.inspect_and_prepare(
            headers=headers,
            rows=rows,
            model_id=primary_model_id,
            filename=file.filename,
            structural_issues=structural_issues,
        )
        rep_secondary = csv_feature_mapper.inspect_and_prepare(
            headers=headers,
            rows=rows,
            model_id=secondary_model_id,
            filename=file.filename,
            structural_issues=structural_issues,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    for label, rep in ((primary_model_id, rep_primary), (secondary_model_id, rep_secondary)):
        if not rep.can_score:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"Model '{label}' cannot score this CSV: {' '.join(rep.status_messages)}",
                    "mapping_summary": rep.to_summary_dict(),
                },
            )

    # Extract actual labels if genuinely present in uploaded CSV (never fabricated)
    label_col = next(
        (h for h in headers if h.strip().lower() in ("is_fraud", "fraud_label")),
        None,
    )
    actual_labels = None
    if label_col is not None and len(rep_primary.prepared_records) == len(rows):
        parsed_labels = []
        valid_gt = True
        for r in rows:
            raw_l = str(r.get(label_col, "")).strip()
            if raw_l in ("0", "1"):
                parsed_labels.append(int(raw_l))
            else:
                valid_gt = False
                break
        if valid_gt:
            actual_labels = parsed_labels

    comparison = batch_service.compare_models_on_records(
        records_primary=rep_primary.prepared_records,
        records_secondary=rep_secondary.prepared_records,
        primary_model_id=primary_model_id,
        secondary_model_id=secondary_model_id,
        filename=file.filename,
        actual_labels=actual_labels,
    )

    owner_id = principal_owner_id(principal)
    if owner_id is not None:
        disagreement_service.create_investigations_from_comparison(
            db=db,
            comparison=comparison,
            prepared_records_combined=rep_secondary.prepared_records,
            owner_user_id=owner_id,
            actor_username=principal.user.username if principal.user else None,
            workspace_id=workspace_id,
            visibility=visibility,
        )

    return comparison


@router.get("/predict/batches", response_model=List[BatchRunSummaryItem])
def list_batch_runs(
    limit: int = Query(25, ge=1, le=100),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
    db: Session = Depends(get_db),
) -> List[BatchRunSummaryItem]:
    """Lists recent batch analysis runs scoped to the caller (or all for Admin)."""
    query = db.query(BatchAnalysisRunModel)
    if not is_admin_principal(principal):
        owner_id = principal_owner_id(principal)
        if owner_id is None:
            raise HTTPException(status_code=403, detail="User ownership context required.")
        query = query.filter(BatchAnalysisRunModel.owner_user_id == owner_id)

    runs = query.order_by(BatchAnalysisRunModel.id.desc()).limit(limit).all()
    return [BatchRunSummaryItem.model_validate(r) for r in runs]


@router.get("/predict/batch/template", response_class=PlainTextResponse)
def download_batch_template(
    model_id: str = Query("optimized_lightgbm_app"),
    principal: AuthenticatedContext = Depends(require_viewer_or_above),
) -> PlainTextResponse:
    """Returns a sample CSV template compatible with the flexible batch pipeline."""
    headers = [
        "transaction_id",
        "timestamp",
        "sender_id",
        "receiver_id",
        "amount",
        "sender_account_age_days",
        "sender_balance_before",
        "ip_reputation_score",
        "geo_distance_from_home_km",
        "geo_distance_from_last_txn_km",
        "speed_from_last_txn_kmh",
        "sender_historical_txn_count",
        "sender_historical_avg_amount",
        "sender_historical_std_amount",
        "sender_historical_max_amount",
        "txn_count_last_10m",
        "txn_amount_sum_last_10m",
        "txn_count_last_1h",
        "txn_amount_sum_last_1h",
        "txn_count_last_24h",
        "txn_amount_sum_last_24h",
        "receiver_age_days",
        "device_distinct_users_count",
        "is_device_rooted",
        "is_emulator",
        "device_app_version_outdated",
        "is_vpn_or_proxy",
        "is_first_interaction_with_receiver",
        "is_new_device_for_user",
        "transaction_type",
        "channel",
        "merchant_category",
        "sender_bank",
        "receiver_bank",
        "device_os",
        "network_type",
        "sim_card_carrier",
        "sender_state",
    ]
    if model_id in settings.AVAILABLE_MODELS and settings.AVAILABLE_MODELS[model_id]["requires_network_telemetry"]:
        headers.extend(["receiver_inflow_to_outflow_ratio_24h", "receiver_distinct_senders_last_24h"])

    row1 = [
        "DEMO_TEMPLATE_001", "2026-12-15T14:30:00Z", "SENDER_101", "REC_201",
        "2400.0", "850", "45000.0", "0.05", "4.5", "1.2", "1.0",
        "45", "1850.0", "600.0", "8500.0",
        "0", "0.0", "1", "2400.0", "3", "6200.0",
        "1200", "1", "0", "0", "0", "0", "0", "0",
        "PAYMENT", "QR_CODE", "GROCERY", "HDFC", "ICICI", "ANDROID", "4G", "JIO", "MAHARASHTRA",
    ]
    row2 = [
        "DEMO_TEMPLATE_002", "2026-12-15T03:15:00Z", "SENDER_102", "REC_202",
        "87500.0", "180", "92000.0", "0.94", "185.0", "240.0", "420.0",
        "12", "4200.0", "1500.0", "15000.0",
        "4", "87500.0", "5", "98000.0", "8", "145000.0",
        "15", "3", "1", "1", "1", "1", "1", "1",
        "COLLECT_REQUEST", "APP_PAY", "P2P_TRANSFER", "SBI", "YES_BANK", "ANDROID", "5G", "AIRTEL", "KARNATAKA",
    ]
    if len(headers) > 38:
        row1.extend(["1.05", "4"])
        row2.extend(["14.8", "28"])

    csv_body = "\n".join([",".join(headers), ",".join(row1), ",".join(row2)])
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="upi_batch_flexible_template.csv"'},
    )
