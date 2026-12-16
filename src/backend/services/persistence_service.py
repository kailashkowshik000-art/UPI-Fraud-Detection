"""
services/persistence_service.py — Relational Persistence Engine
================================================================
Manages atomic transactions, batch insertions, prediction logging,
and fraud alert generation across PostgreSQL tables.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple, Optional
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from fastapi import HTTPException

from src.backend.core.logging_config import logger
from src.backend.schemas.transaction import TransactionPayload
from src.backend.schemas.prediction import SinglePredictionResponse, BatchPredictionResponse
from src.backend.db.models.transaction import TransactionModel
from src.backend.db.models.batch_run import BatchAnalysisRunModel
from src.backend.db.models.prediction import PredictionModel
from src.backend.db.models.fraud_alert import FraudAlertModel
from src.backend.db.models.system_log import SystemLogModel


class PersistenceService:
    """Orchestrates database persistence for inference operations."""

    def _parse_timestamp(self, ts_str: Optional[str]) -> datetime:
        """Parses an ISO timestamp string or defaults to current UTC datetime."""
        if not ts_str:
            return datetime.now(timezone.utc)
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            return datetime.now(timezone.utc)

    def _build_raw_snapshot(
        self, payload: TransactionPayload, effective_txn_id: str
    ) -> Dict[str, Any]:
        snapshot = payload.model_dump(mode="json", exclude_none=True)
        snapshot["transaction_id"] = effective_txn_id
        return snapshot

    def _build_explanation_snapshot(
        self, pred_resp: SinglePredictionResponse
    ) -> Optional[Dict[str, Any]]:
        if not (
            pred_resp.explanation_summary
            or pred_resp.top_risk_reasons
            or pred_resp.recommended_actions
        ):
            return None
        return {
            "human_summary": pred_resp.explanation_summary,
            "top_risk_reasons": [r.model_dump(mode="json") for r in pred_resp.top_risk_reasons],
            "top_mitigating_reasons": [r.model_dump(mode="json") for r in pred_resp.top_mitigating_reasons],
            "recommended_actions": list(pred_resp.recommended_actions),
            "evidence_distinction": pred_resp.evidence_distinction,
        }

    def persist_single_prediction(
        self,
        db: Session,
        payload: TransactionPayload,
        pred_resp: SinglePredictionResponse,
        owner_user_id: Optional[int] = None,
    ) -> Tuple[TransactionModel, PredictionModel, Optional[FraudAlertModel]]:
        """
        Atomically records transaction, model prediction, and alert in PostgreSQL.
        Guarantees that a database failure never results in silent false success.
        """
        try:
            # 1. Resolve or assign tracking transaction_id
            effective_txn_id = payload.transaction_id or f"TXN_{uuid.uuid4().hex[:12].upper()}"
            pred_resp.transaction_id = effective_txn_id

            # 2. Find or create Transaction record with authentic raw feature snapshot
            raw_snapshot = self._build_raw_snapshot(payload, effective_txn_id)
            txn = db.query(TransactionModel).filter_by(transaction_id=effective_txn_id).first()
            if not txn:
                txn = TransactionModel(
                    transaction_id=effective_txn_id,
                    transaction_timestamp=self._parse_timestamp(payload.timestamp),
                    transaction_amount=float(payload.amount),
                    sender_id=payload.sender_id,
                    receiver_id=payload.receiver_id,
                    transaction_channel=payload.channel,
                    transaction_type=payload.transaction_type,
                    sender_bank=payload.sender_bank,
                    receiver_bank=payload.receiver_bank,
                    transaction_status="COMPLETED",
                    owner_user_id=owner_user_id,
                    raw_feature_snapshot=raw_snapshot,
                )
                db.add(txn)
                db.flush()
            else:
                if owner_user_id is not None and txn.owner_user_id != owner_user_id:
                    raise HTTPException(
                        status_code=403,
                        detail=f"Transaction '{effective_txn_id}' is owned by another user account.",
                    )
                if not txn.raw_feature_snapshot:
                    txn.raw_feature_snapshot = raw_snapshot
                    db.flush()

            # 3. Create Prediction record with persisted SHAP explanation snapshot
            pred = PredictionModel(
                transaction_id=txn.transaction_id,
                model_name=pred_resp.model_id,
                model_configuration=pred_resp.feature_group,
                raw_model_score=pred_resp.raw_margin_score,
                calibrated_probability=pred_resp.calibrated_probability,
                decision_threshold=pred_resp.operating_threshold,
                predicted_class=pred_resp.predicted_class,
                risk_level=pred_resp.risk_level,
                inference_duration_ms=pred_resp.inference_time_ms,
                owner_user_id=owner_user_id if owner_user_id is not None else txn.owner_user_id,
                explanation_json=self._build_explanation_snapshot(pred_resp),
            )
            db.add(pred)
            db.flush()

            # 4. Generate FraudAlert if transaction meets alert criteria
            alert: Optional[FraudAlertModel] = None
            if pred_resp.predicted_class == 1 or pred_resp.risk_level in ("HIGH", "CRITICAL"):
                alert_desc = (
                    f"Suspicious activity flagged by {pred_resp.model_name}: "
                    f"calibrated risk {pred_resp.calibrated_probability:.6f} "
                    f"(operating threshold {pred_resp.operating_threshold:.2f}, level {pred_resp.risk_level})."
                )
                alert = FraudAlertModel(
                    prediction_id=pred.id,
                    transaction_id=txn.transaction_id,
                    alert_level=pred_resp.risk_level,
                    alert_status="OPEN",
                    alert_description=alert_desc,
                    owner_user_id=owner_user_id if owner_user_id is not None else txn.owner_user_id,
                )
                db.add(alert)

            # 5. Record system event audit
            log_event = SystemLogModel(
                event_type="TRANSACTION_EVALUATED",
                event_description=(
                    f"Transaction {txn.transaction_id} evaluated by {pred_resp.model_id}. "
                    f"Decision: {pred_resp.predicted_label} (p_cal={pred_resp.calibrated_probability:.4f})"
                ),
                severity="WARNING" if pred_resp.predicted_class == 1 else "INFO"
            )
            db.add(log_event)

            # 6. Commit transaction atomically
            db.commit()
            db.refresh(txn)
            db.refresh(pred)
            if alert:
                db.refresh(alert)

            logger.info(
                f"Database persistence committed for txn={effective_txn_id}, "
                f"pred_id={pred.id}, alert_created={alert is not None}"
            )
            return txn, pred, alert

        except HTTPException:
            db.rollback()
            raise
        except SQLAlchemyError as sqle:
            db.rollback()
            logger.error(f"Database error during single transaction persistence: {str(sqle)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Database persistence error: failed to record transaction prediction."
            )
        except Exception as e:
            db.rollback()
            logger.error(f"Unexpected error during persistence: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal database persistence failure."
            )

    def validate_transaction_ownership(
        self,
        db: Session,
        transaction_ids: List[str],
        owner_user_id: Optional[int],
        allow_shared_demo: bool = True,
    ) -> None:
        """
        Validates that every existing transaction with the given IDs is accessible to the
        authenticated user:
          - Owned by `owner_user_id`
          - Explicitly in the shared demonstration workspace (`visibility == 'SHARED_DEMO'` or `workspace_id == 'shared_demo'`)
          - Explicitly shared with `owner_user_id` (`visibility == 'SHARED'` and `owner_user_id in shared_with_user_ids`)

        Raises HTTP 403 if any existing private transaction is owned by a different user or
        has NULL ownership while an authenticated owner is present.
        """
        if owner_user_id is None or not transaction_ids:
            return
        existing_txns = (
            db.query(TransactionModel)
            .filter(TransactionModel.transaction_id.in_(transaction_ids))
            .all()
        )
        for txn in existing_txns:
            is_demo = allow_shared_demo and (
                getattr(txn, "visibility", "PRIVATE") == "SHARED_DEMO"
                or getattr(txn, "workspace_id", "private") == "shared_demo"
            )
            shared_list = getattr(txn, "shared_with_user_ids", None) or []
            is_shared_to_user = (
                getattr(txn, "visibility", "PRIVATE") == "SHARED"
                and owner_user_id in shared_list
            )
            if txn.owner_user_id != owner_user_id and not is_demo and not is_shared_to_user:
                raise HTTPException(
                    status_code=403,
                    detail=f"Transaction '{txn.transaction_id}' is owned by another user account.",
                )

    def persist_batch_predictions(
        self,
        db: Session,
        payloads: List[Any],
        batch_resp: BatchPredictionResponse,
        owner_user_id: Optional[int] = None,
        workspace_id: str = "private",
        visibility: str = "PRIVATE",
        filename: Optional[str] = None,
        extra_snapshots: Optional[List[Dict[str, Any]]] = None,
        mapping_summary: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Bulk-persists a batch run, transactions, per-user predictions, and alerts atomically.
        Supports both TransactionPayload objects and canonical dict records.
        """
        try:
            batch_id = f"BATCH_{uuid.uuid4().hex[:12].upper()}"
            batch_resp.batch_id = batch_id
            batch_resp.workspace_id = workspace_id
            batch_resp.visibility = visibility

            norm_visibility = (visibility or "PRIVATE").upper()
            norm_workspace = (workspace_id or "private").strip() or "private"
            if norm_workspace == "shared_demo":
                norm_visibility = "SHARED_DEMO"

            def _get_val(obj: Any, key: str, default: Any = None) -> Any:
                if isinstance(obj, dict):
                    return obj.get(key, default)
                return getattr(obj, key, default)

            def _set_tid(obj: Any, tid: str) -> None:
                if isinstance(obj, dict):
                    obj["transaction_id"] = tid
                else:
                    obj.transaction_id = tid

            def _to_snapshot(obj: Any, tid: str, extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
                if isinstance(obj, dict):
                    snap = {k: v for k, v in obj.items() if v is not None}
                else:
                    snap = obj.model_dump(mode="json", exclude_none=True)
                snap["transaction_id"] = tid
                if extra:
                    snap["_extra_csv_columns"] = extra
                return snap

            # 1. Resolve transaction IDs: generate unique batch-scoped IDs when omitted
            submitted_ids = []
            for i, p in enumerate(payloads):
                tid = _get_val(p, "transaction_id")
                if not tid:
                    prefix = "DEMO_BATCH" if norm_visibility == "SHARED_DEMO" else "TXN_BATCH"
                    tid = f"{prefix}_{batch_id[6:14]}_{i + 1:04d}"
                    _set_tid(p, tid)
                batch_resp.predictions[i].transaction_id = tid
                submitted_ids.append(tid)

            # 2. Validate ownership / shared-demo / shared access
            self.validate_transaction_ownership(
                db=db,
                transaction_ids=submitted_ids,
                owner_user_id=owner_user_id,
            )

            existing_txns = (
                db.query(
                    TransactionModel.transaction_id,
                    TransactionModel.owner_user_id,
                    TransactionModel.visibility,
                    TransactionModel.workspace_id,
                )
                .filter(TransactionModel.transaction_id.in_(submitted_ids))
                .all()
            )
            existing_owner_map = {t[0]: t[1] for t in existing_txns}
            existing_id_set = set(existing_owner_map.keys())

            # 3. Bulk insert only genuinely new transactions (never overwrite existing demo/shared txns)
            new_txns = []
            seen_new_ids = set()
            for i, p in enumerate(payloads):
                tid = _get_val(p, "transaction_id")
                if tid not in existing_id_set and tid not in seen_new_ids:
                    seen_new_ids.add(tid)
                    extra = extra_snapshots[i] if extra_snapshots and i < len(extra_snapshots) else None
                    new_txns.append(
                        TransactionModel(
                            transaction_id=tid,
                            transaction_timestamp=self._parse_timestamp(_get_val(p, "timestamp")),
                            transaction_amount=float(_get_val(p, "amount")),
                            sender_id=_get_val(p, "sender_id"),
                            receiver_id=_get_val(p, "receiver_id"),
                            transaction_channel=_get_val(p, "channel"),
                            transaction_type=_get_val(p, "transaction_type"),
                            sender_bank=_get_val(p, "sender_bank"),
                            receiver_bank=_get_val(p, "receiver_bank"),
                            transaction_status="COMPLETED",
                            owner_user_id=owner_user_id,
                            batch_id=batch_id,
                            workspace_id=norm_workspace,
                            visibility=norm_visibility,
                            raw_feature_snapshot=_to_snapshot(p, tid, extra),
                        )
                    )
            if new_txns:
                db.add_all(new_txns)
                db.flush()

            # 4. Add per-user prediction records with analysis_user_id and batch_id
            predictions_to_add = []
            for pred_item in batch_resp.predictions:
                resolved_owner = (
                    owner_user_id
                    if owner_user_id is not None
                    else existing_owner_map.get(pred_item.transaction_id)
                )
                pred_model = PredictionModel(
                    transaction_id=pred_item.transaction_id,
                    model_name=pred_item.model_id,
                    model_configuration=pred_item.feature_group,
                    raw_model_score=pred_item.raw_margin_score,
                    calibrated_probability=pred_item.calibrated_probability,
                    decision_threshold=pred_item.operating_threshold,
                    predicted_class=pred_item.predicted_class,
                    risk_level=pred_item.risk_level,
                    inference_duration_ms=pred_item.inference_time_ms,
                    owner_user_id=resolved_owner,
                    analysis_user_id=owner_user_id,
                    batch_id=batch_id,
                    workspace_id=norm_workspace,
                    explanation_json=self._build_explanation_snapshot(pred_item),
                )
                predictions_to_add.append(pred_model)
                db.add(pred_model)

            db.flush()

            # 5. Add alerts scoped to the analyzing user and batch
            alerts_to_add = []
            for pred_item, pred_orm in zip(batch_resp.predictions, predictions_to_add):
                if pred_item.predicted_class == 1 or pred_item.risk_level in ("HIGH", "CRITICAL"):
                    alert = FraudAlertModel(
                        prediction_id=pred_orm.id,
                        transaction_id=pred_item.transaction_id,
                        alert_level=pred_item.risk_level,
                        alert_status="OPEN",
                        alert_description=(
                            f"Batch alert by {pred_item.model_name}: "
                            f"risk {pred_item.calibrated_probability:.4f} >= threshold {pred_item.operating_threshold:.2f}."
                        ),
                        owner_user_id=pred_orm.owner_user_id,
                        batch_id=batch_id,
                    )
                    alerts_to_add.append(alert)

            if alerts_to_add:
                db.add_all(alerts_to_add)

            # 6. Persist BatchAnalysisRunModel when authenticated owner is present
            if owner_user_id is not None:
                m_sum = mapping_summary or {}
                batch_run = BatchAnalysisRunModel(
                    batch_id=batch_id,
                    owner_user_id=owner_user_id,
                    workspace_id=norm_workspace,
                    visibility=norm_visibility,
                    filename=filename,
                    model_used=batch_resp.model_id,
                    total_rows=m_sum.get("total_rows_detected", len(payloads)),
                    valid_rows=m_sum.get("valid_rows_count", len(payloads)),
                    invalid_rows=m_sum.get("invalid_rows_count", 0),
                    fraud_count=batch_resp.summary.predicted_fraud_count,
                    genuine_count=batch_resp.summary.predicted_genuine_count,
                    high_risk_count=batch_resp.summary.high_risk_count,
                    critical_risk_count=batch_resp.summary.critical_risk_count,
                    processing_duration_ms=batch_resp.total_batch_latency_ms,
                    mapping_summary_json=mapping_summary,
                )
                db.add(batch_run)

            # 7. Record batch execution audit
            batch_log = SystemLogModel(
                event_type="BATCH_EVALUATED",
                event_description=(
                    f"Batch {batch_id} ({norm_workspace}/{norm_visibility}) of {len(payloads)} transactions "
                    f"evaluated by user={owner_user_id} using {batch_resp.model_id}. "
                    f"Predicted fraud: {batch_resp.summary.predicted_fraud_count}, "
                    f"prevalence: {batch_resp.summary.fraud_prevalence_pct:.2f}%"
                ),
                severity="INFO"
            )
            db.add(batch_log)

            db.commit()
            logger.info(
                f"Batch persistence committed: batch_id={batch_id}, N={len(payloads)}, "
                f"alerts={len(alerts_to_add)}"
            )
            return batch_id

        except HTTPException:
            db.rollback()
            raise
        except SQLAlchemyError as sqle:
            db.rollback()
            logger.error(f"Database error during batch persistence: {str(sqle)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Database error: failed to persist batch transaction predictions."
            )
        except Exception as e:
            db.rollback()
            logger.error(f"Unexpected error during batch persistence: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal batch persistence error."
            )


persistence_service = PersistenceService()
