"""
services/disagreement_service.py — Model Disagreement Investigation Service
===========================================================================
Manages persistent model-disagreement investigations, configurable priority
classification, objective disagreement analysis, dual-model TreeSHAP
explainability, and immutable analyst audit history.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import HTTPException
from sqlalchemy import or_
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.core.logging_config import logger
from src.backend.core.model_loader import model_registry
from src.backend.db.models.batch_run import BatchAnalysisRunModel
from src.backend.db.models.disagreement_investigation import (
    DisagreementAuditLogModel,
    ModelDisagreementInvestigationModel,
)
from src.backend.schemas.disagreement import (
    DisagreementAnalysisBlock,
    DisagreementDetailResponse,
    DisagreementExplainabilityResponse,
    DisagreementHistoryItem,
    DisagreementInvestigationItem,
    DisagreementListResponse,
    DisagreementSummaryResponse,
    FeatureImportanceComparisonItem,
    ModelExplainabilityBlock,
    ModelShapFeatureItem,
)
from src.backend.schemas.prediction import BatchComparisonResponse
from src.backend.services.csv_feature_mapper import (
    NETWORK_TELEMETRY_FIELDS,
    csv_feature_mapper,
)
from src.backend.services.explanation_service import explanation_service

VALID_REVIEW_STATUSES = {
    "PENDING",
    "UNDER_REVIEW",
    "CONFIRMED_FRAUD",
    "FALSE_POSITIVE",
    "INCONCLUSIVE",
}
VALID_PRIORITIES = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}


class DisagreementService:
    """Service layer for Model Disagreement Investigation workflows."""

    def classify_priority(
        self,
        lgb_prob: float,
        lgb_pred: str,
        lgb_threshold: float,
        cb_prob: float,
        cb_pred: str,
        cb_threshold: float,
    ) -> str:
        """
        Determines investigation priority using configurable thresholds:
          - CRITICAL: Both models predict FRAUD.
          - HIGH: One model predicts FRAUD with probability >= DISAGREEMENT_HIGH_CONFIDENCE_THRESHOLD (default 0.80).
          - MEDIUM: One model predicts FRAUD with probability >= DISAGREEMENT_MODERATE_CONFIDENCE_THRESHOLD (default 0.40).
          - LOW: Models disagree near their respective thresholds or with low confidence.
        """
        if lgb_pred == "FRAUD" and cb_pred == "FRAUD":
            return "CRITICAL"

        flagged_prob = lgb_prob if lgb_pred == "FRAUD" else cb_prob
        flagged_thresh = lgb_threshold if lgb_pred == "FRAUD" else cb_threshold
        near_margin = settings.DISAGREEMENT_NEAR_THRESHOLD_MARGIN

        if flagged_prob >= settings.DISAGREEMENT_HIGH_CONFIDENCE_THRESHOLD:
            return "HIGH"
        if abs(flagged_prob - flagged_thresh) <= near_margin and flagged_prob < settings.DISAGREEMENT_MODERATE_CONFIDENCE_THRESHOLD:
            return "LOW"
        if flagged_prob >= settings.DISAGREEMENT_MODERATE_CONFIDENCE_THRESHOLD:
            return "MEDIUM"
        return "LOW"

    def _to_item(self, rec: ModelDisagreementInvestigationModel) -> DisagreementInvestigationItem:
        snap = rec.transaction_snapshot_json or {}
        return DisagreementInvestigationItem(
            id=rec.id,
            investigation_id=rec.investigation_id,
            transaction_id=rec.transaction_id,
            batch_id=rec.batch_id,
            owner_user_id=rec.owner_user_id,
            workspace_id=rec.workspace_id,
            visibility=rec.visibility,
            lightgbm_probability=rec.lightgbm_probability,
            lightgbm_prediction=rec.lightgbm_prediction,
            lightgbm_threshold=rec.lightgbm_threshold,
            catboost_probability=rec.catboost_probability,
            catboost_prediction=rec.catboost_prediction,
            catboost_threshold=rec.catboost_threshold,
            probability_delta=rec.probability_delta,
            disagreement_category=rec.disagreement_category,
            investigation_priority=rec.investigation_priority,
            review_status=rec.review_status,
            analyst_notes=rec.analyst_notes,
            reviewer_id=rec.reviewer_id,
            reviewed_at=rec.reviewed_at,
            ground_truth_label=rec.ground_truth_label,
            transaction_amount=snap.get("amount"),
            transaction_type=snap.get("transaction_type"),
            channel=snap.get("channel"),
            sender_id=snap.get("sender_id"),
            receiver_id=snap.get("receiver_id"),
            transaction_timestamp=snap.get("timestamp"),
            created_at=rec.created_at,
            updated_at=rec.updated_at,
        )

    def create_investigations_from_comparison(
        self,
        db: Session,
        comparison: BatchComparisonResponse,
        prepared_records_combined: List[Dict[str, Any]],
        owner_user_id: int,
        actor_username: Optional[str],
        workspace_id: str = "private",
        visibility: str = "PRIVATE",
        batch_id: Optional[str] = None,
    ) -> int:
        """
        Persists disagreement investigations (LIGHTGBM_ONLY_FRAUD, CATBOOST_ONLY_FRAUD,
        and BOTH_FRAUD) for a comparison batch while preventing duplicates for the same
        (batch_id, transaction_id, owner_user_id).
        """
        effective_batch_id = batch_id or f"CMP_{uuid.uuid4().hex[:12].upper()}"
        comparison.batch_id = effective_batch_id

        norm_vis = (visibility or "PRIVATE").upper()
        norm_ws = (workspace_id or "private").strip() or "private"
        if norm_ws == "shared_demo":
            norm_vis = "SHARED_DEMO"

        lgb_t = comparison.primary_model.operating_threshold
        cb_t = comparison.secondary_model.operating_threshold

        # Preload existing (batch_id, transaction_id) for this owner to prevent duplicates
        existing_txns = {
            row[0]
            for row in db.query(ModelDisagreementInvestigationModel.transaction_id)
            .filter(
                ModelDisagreementInvestigationModel.batch_id == effective_batch_id,
                ModelDisagreementInvestigationModel.owner_user_id == owner_user_id,
            )
            .all()
        }

        created_count = 0
        both_fraud_count = 0
        both_genuine_count = 0

        for idx, row in enumerate(comparison.rows):
            if row.primary_prediction == "FRAUD" and row.secondary_prediction == "FRAUD":
                both_fraud_count += 1
                category = "BOTH_FRAUD"
            elif row.primary_prediction == "FRAUD" and row.secondary_prediction == "GENUINE":
                category = "LIGHTGBM_ONLY_FRAUD"
            elif row.primary_prediction == "GENUINE" and row.secondary_prediction == "FRAUD":
                category = "CATBOOST_ONLY_FRAUD"
            else:
                both_genuine_count += 1
                continue  # Both genuine: counted in KPIs without cluttering investigation queue

            if row.transaction_id in existing_txns:
                continue
            existing_txns.add(row.transaction_id)

            inv_id = f"DINV_{uuid.uuid4().hex[:12].upper()}"
            priority = self.classify_priority(
                lgb_prob=row.primary_probability,
                lgb_pred=row.primary_prediction,
                lgb_threshold=lgb_t,
                cb_prob=row.secondary_probability,
                cb_pred=row.secondary_prediction,
                cb_threshold=cb_t,
            )
            snap = dict(prepared_records_combined[idx]) if idx < len(prepared_records_combined) else {}
            snap.setdefault("transaction_id", row.transaction_id)

            inv = ModelDisagreementInvestigationModel(
                investigation_id=inv_id,
                transaction_id=row.transaction_id,
                batch_id=effective_batch_id,
                owner_user_id=owner_user_id,
                workspace_id=norm_ws,
                visibility=norm_vis,
                lightgbm_probability=row.primary_probability,
                lightgbm_prediction=row.primary_prediction,
                lightgbm_threshold=lgb_t,
                catboost_probability=row.secondary_probability,
                catboost_prediction=row.secondary_prediction,
                catboost_threshold=cb_t,
                probability_delta=round(abs(row.primary_probability - row.secondary_probability), 6),
                disagreement_category=category,
                investigation_priority=priority,
                review_status="PENDING",
                ground_truth_label=row.actual_label,
                transaction_snapshot_json=snap,
            )
            db.add(inv)
            db.add(
                DisagreementAuditLogModel(
                    investigation_id=inv_id,
                    actor_user_id=owner_user_id,
                    actor_username=actor_username,
                    action_type="CREATED",
                    previous_status=None,
                    new_status="PENDING",
                    previous_priority=None,
                    new_priority=priority,
                    notes=f"Auto-created from model comparison batch {effective_batch_id} ({category}).",
                )
            )
            created_count += 1

        comparison.both_fraud_count = both_fraud_count
        comparison.both_genuine_count = both_genuine_count
        comparison.investigations_created = created_count

        # Record comparison summary on BatchAnalysisRunModel if not already present
        existing_run = (
            db.query(BatchAnalysisRunModel)
            .filter(BatchAnalysisRunModel.batch_id == effective_batch_id)
            .first()
        )
        if not existing_run:
            db.add(
                BatchAnalysisRunModel(
                    batch_id=effective_batch_id,
                    owner_user_id=owner_user_id,
                    workspace_id=norm_ws,
                    visibility=norm_vis,
                    filename=comparison.filename,
                    model_used=f"{comparison.primary_model.model_id} vs {comparison.secondary_model.model_id}",
                    total_rows=comparison.total_transactions,
                    valid_rows=comparison.total_transactions,
                    invalid_rows=0,
                    fraud_count=comparison.primary_model.fraud_count,
                    genuine_count=both_genuine_count,
                    high_risk_count=comparison.disagreement_count,
                    critical_risk_count=both_fraud_count,
                    processing_duration_ms=comparison.primary_model.latency_ms + comparison.secondary_model.latency_ms,
                    mapping_summary_json={
                        "comparison_mode": True,
                        "both_genuine_count": both_genuine_count,
                        "both_fraud_count": both_fraud_count,
                        "disagreement_count": comparison.disagreement_count,
                    },
                )
            )

        db.commit()
        logger.info(
            f"Disagreement investigations persisted: batch={effective_batch_id}, "
            f"created={created_count}, both_genuine={both_genuine_count}"
        )
        return created_count

    def _scope_query(
        self,
        db: Session,
        owner_user_id: Optional[int],
        is_admin: bool,
        include_shared_demo: bool = False,
    ):
        q = db.query(ModelDisagreementInvestigationModel)
        if is_admin:
            return q
        if owner_user_id is None:
            raise HTTPException(status_code=403, detail="User ownership context required.")
        if include_shared_demo:
            return q.filter(
                or_(
                    ModelDisagreementInvestigationModel.owner_user_id == owner_user_id,
                    ModelDisagreementInvestigationModel.visibility == "SHARED_DEMO",
                )
            )
        return q.filter(ModelDisagreementInvestigationModel.owner_user_id == owner_user_id)

    def get_summary(
        self,
        db: Session,
        owner_user_id: Optional[int],
        is_admin: bool,
        batch_id: Optional[str] = None,
        include_shared_demo: bool = False,
    ) -> DisagreementSummaryResponse:
        q = self._scope_query(db, owner_user_id, is_admin, include_shared_demo)
        if batch_id:
            q = q.filter(ModelDisagreementInvestigationModel.batch_id == batch_id)
        records = q.all()

        lgb_only = sum(1 for r in records if r.disagreement_category == "LIGHTGBM_ONLY_FRAUD")
        cb_only = sum(1 for r in records if r.disagreement_category == "CATBOOST_ONLY_FRAUD")
        both_fraud = sum(1 for r in records if r.disagreement_category == "BOTH_FRAUD")
        total_disagreements = lgb_only + cb_only
        unreviewed = sum(1 for r in records if r.review_status in ("PENDING", "UNDER_REVIEW"))
        confirmed = sum(1 for r in records if r.review_status == "CONFIRMED_FRAUD")
        false_pos = sum(1 for r in records if r.review_status == "FALSE_POSITIVE")

        # Compute both_genuine from matching comparison BatchAnalysisRunModel records
        run_q = db.query(BatchAnalysisRunModel)
        if not is_admin and owner_user_id is not None:
            run_q = run_q.filter(BatchAnalysisRunModel.owner_user_id == owner_user_id)
        if batch_id:
            run_q = run_q.filter(BatchAnalysisRunModel.batch_id == batch_id)
        both_genuine = 0
        for run in run_q.all():
            meta = run.mapping_summary_json or {}
            if meta.get("comparison_mode"):
                both_genuine += int(meta.get("both_genuine_count", 0))

        return DisagreementSummaryResponse(
            total_disagreements=total_disagreements,
            lightgbm_only_fraud=lgb_only,
            catboost_only_fraud=cb_only,
            both_fraud=both_fraud,
            both_genuine=both_genuine,
            unreviewed_count=unreviewed,
            confirmed_fraud_count=confirmed,
            false_positive_count=false_pos,
        )

    def list_investigations(
        self,
        db: Session,
        owner_user_id: Optional[int],
        is_admin: bool,
        batch_id: Optional[str] = None,
        disagreement_category: Optional[str] = None,
        priority: Optional[str] = None,
        review_status: Optional[str] = None,
        search: Optional[str] = None,
        include_shared_demo: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> DisagreementListResponse:
        summary = self.get_summary(
            db=db,
            owner_user_id=owner_user_id,
            is_admin=is_admin,
            batch_id=batch_id,
            include_shared_demo=include_shared_demo,
        )
        q = self._scope_query(db, owner_user_id, is_admin, include_shared_demo)
        if batch_id:
            q = q.filter(ModelDisagreementInvestigationModel.batch_id == batch_id)
        if disagreement_category:
            cat = disagreement_category.upper()
            if cat == "ALL_DISAGREEMENTS":
                q = q.filter(
                    ModelDisagreementInvestigationModel.disagreement_category.in_(
                        ["LIGHTGBM_ONLY_FRAUD", "CATBOOST_ONLY_FRAUD"]
                    )
                )
            else:
                q = q.filter(ModelDisagreementInvestigationModel.disagreement_category == cat)
        if priority:
            q = q.filter(ModelDisagreementInvestigationModel.investigation_priority == priority.upper())
        if review_status:
            rs = review_status.upper()
            if rs == "REVIEWED":
                q = q.filter(
                    ModelDisagreementInvestigationModel.review_status.in_(
                        ["CONFIRMED_FRAUD", "FALSE_POSITIVE", "INCONCLUSIVE"]
                    )
                )
            elif rs == "PENDING":
                q = q.filter(
                    ModelDisagreementInvestigationModel.review_status.in_(["PENDING", "UNDER_REVIEW"])
                )
            else:
                q = q.filter(ModelDisagreementInvestigationModel.review_status == rs)
        if search:
            term = f"%{search.strip()}%"
            q = q.filter(
                or_(
                    ModelDisagreementInvestigationModel.transaction_id.ilike(term),
                    ModelDisagreementInvestigationModel.investigation_id.ilike(term),
                    ModelDisagreementInvestigationModel.batch_id.ilike(term),
                )
            )

        total = q.count()
        rows = (
            q.order_by(ModelDisagreementInvestigationModel.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return DisagreementListResponse(
            total=total,
            limit=limit,
            offset=offset,
            summary=summary,
            items=[self._to_item(r) for r in rows],
        )

    def _get_accessible_record(
        self,
        db: Session,
        investigation_id: str,
        owner_user_id: Optional[int],
        is_admin: bool,
        require_write: bool = False,
    ) -> ModelDisagreementInvestigationModel:
        rec = (
            db.query(ModelDisagreementInvestigationModel)
            .filter(ModelDisagreementInvestigationModel.investigation_id == investigation_id)
            .first()
        )
        if not rec:
            raise HTTPException(
                status_code=404,
                detail=f"Disagreement investigation '{investigation_id}' not found.",
            )
        if is_admin:
            return rec
        if owner_user_id is None:
            raise HTTPException(status_code=403, detail="User ownership context required.")
        if rec.owner_user_id == owner_user_id:
            return rec
        if not require_write and rec.visibility == "SHARED_DEMO":
            return rec
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to access or modify this investigation.",
        )

    def get_detail(
        self,
        db: Session,
        investigation_id: str,
        owner_user_id: Optional[int],
        is_admin: bool,
    ) -> DisagreementDetailResponse:
        rec = self._get_accessible_record(db, investigation_id, owner_user_id, is_admin, require_write=False)
        snap = dict(rec.transaction_snapshot_json or {})

        if rec.disagreement_category == "BOTH_FRAUD":
            flagged = "Both LightGBM App-Only and CatBoost Combined"
            cleared = "Neither model"
            summary_txt = (
                f"Both models flagged this transaction as FRAUD "
                f"(LightGBM p={rec.lightgbm_probability:.4f} >= {rec.lightgbm_threshold:.2f}; "
                f"CatBoost p={rec.catboost_probability:.4f} >= {rec.catboost_threshold:.2f})."
            )
        elif rec.disagreement_category == "LIGHTGBM_ONLY_FRAUD":
            flagged = "Optimized LightGBM (Application-Only)"
            cleared = "Optimized CatBoost (Combined)"
            summary_txt = (
                f"LightGBM App-Only flagged FRAUD (p={rec.lightgbm_probability:.4f} >= {rec.lightgbm_threshold:.2f}), "
                f"while CatBoost Combined classified GENUINE (p={rec.catboost_probability:.4f} < {rec.catboost_threshold:.2f}). "
                f"CatBoost Combined also evaluates 2 clearing-house network features unavailable to LightGBM App-Only."
            )
        else:
            flagged = "Optimized CatBoost (Combined)"
            cleared = "Optimized LightGBM (Application-Only)"
            summary_txt = (
                f"CatBoost Combined flagged FRAUD (p={rec.catboost_probability:.4f} >= {rec.catboost_threshold:.2f}), "
                f"while LightGBM App-Only classified GENUINE (p={rec.lightgbm_probability:.4f} < {rec.lightgbm_threshold:.2f}). "
                f"CatBoost Combined evaluates 2 clearing-house network features unavailable to LightGBM App-Only."
            )

        lgb_margin = round(rec.lightgbm_probability - rec.lightgbm_threshold, 6)
        cb_margin = round(rec.catboost_probability - rec.catboost_threshold, 6)
        near_thresh = (
            abs(lgb_margin) <= settings.DISAGREEMENT_NEAR_THRESHOLD_MARGIN
            or abs(cb_margin) <= settings.DISAGREEMENT_NEAR_THRESHOLD_MARGIN
        )
        add_vals = {f: snap.get(f) for f in NETWORK_TELEMETRY_FIELDS if f in snap}

        metadata = {
            k: snap.get(k)
            for k in (
                "transaction_id",
                "amount",
                "transaction_type",
                "channel",
                "sender_id",
                "receiver_id",
                "device_id",
                "timestamp",
                "sender_bank",
                "receiver_bank",
                "merchant_category",
                "sender_state",
                "device_os",
                "network_type",
            )
            if snap.get(k) is not None
        }

        return DisagreementDetailResponse(
            investigation=self._to_item(rec),
            transaction_metadata=metadata,
            analysis=DisagreementAnalysisBlock(
                flagged_model=flagged,
                cleared_model=cleared,
                probability_delta=rec.probability_delta,
                lightgbm_threshold_margin=lgb_margin,
                catboost_threshold_margin=cb_margin,
                near_threshold_flag=near_thresh,
                additional_features_only_in_combined=list(NETWORK_TELEMETRY_FIELDS),
                additional_feature_values=add_vals,
                objective_summary=summary_txt,
            ),
            history=[DisagreementHistoryItem.model_validate(h) for h in rec.history],
        )

    def get_explainability(
        self,
        db: Session,
        investigation_id: str,
        owner_user_id: Optional[int],
        is_admin: bool,
        top_n: int = 5,
    ) -> DisagreementExplainabilityResponse:
        rec = self._get_accessible_record(db, investigation_id, owner_user_id, is_admin, require_write=False)
        snap = rec.transaction_snapshot_json

        if not snap:
            unavail = "Transaction feature snapshot is unavailable; authentic TreeSHAP cannot be computed."
            return DisagreementExplainabilityResponse(
                investigation_id=rec.investigation_id,
                transaction_id=rec.transaction_id,
                lightgbm_explanation=ModelExplainabilityBlock(
                    model_id="optimized_lightgbm_app",
                    model_name=settings.AVAILABLE_MODELS["optimized_lightgbm_app"]["name"],
                    available=False,
                    unavailable_reason=unavail,
                ),
                catboost_explanation=ModelExplainabilityBlock(
                    model_id="optimized_catboost_combined",
                    model_name=settings.AVAILABLE_MODELS["optimized_catboost_combined"]["name"],
                    available=False,
                    unavailable_reason=unavail,
                ),
                feature_importance_comparison=[],
                evidence_note="Explanations are unavailable because no persisted feature snapshot exists.",
            )

        model_registry.initialize()
        shap_maps: Dict[str, Dict[str, float]] = {}

        def _compute_for_model(model_id: str, prob: float, pred: str) -> ModelExplainabilityBlock:
            meta = settings.AVAILABLE_MODELS[model_id]
            fg = meta["feature_group"]
            try:
                if fg == "combined" and (
                    snap.get("receiver_inflow_to_outflow_ratio_24h") is None
                    or snap.get("receiver_distinct_senders_last_24h") is None
                ):
                    return ModelExplainabilityBlock(
                        model_id=model_id,
                        model_name=meta["name"],
                        available=False,
                        unavailable_reason="Clearing-house network telemetry snapshot is unavailable for CatBoost Combined.",
                    )
                X_df = csv_feature_mapper.align_records_to_model_matrix([snap], fg)
                shap_mat, _ = explanation_service._extract_shap_matrix_and_base(model_id, X_df)
                shap_vec = shap_mat[0]
                fnames = list(X_df.columns)
                shap_maps[model_id] = {fnames[i]: float(shap_vec[i]) for i in range(len(fnames))}

                pos_items: List[ModelShapFeatureItem] = []
                neg_items: List[ModelShapFeatureItem] = []
                for i, fn in enumerate(fnames):
                    sv = round(float(shap_vec[i]), 6)
                    rv = snap.get(fn)
                    item = ModelShapFeatureItem(
                        feature_name=fn,
                        raw_value=rv,
                        shap_value=sv,
                        direction="INCREASES_FRAUD_RISK" if sv >= 0 else "DECREASES_FRAUD_RISK",
                    )
                    if sv >= 0:
                        pos_items.append(item)
                    else:
                        neg_items.append(item)

                pos_items.sort(key=lambda x: x.shap_value, reverse=True)
                neg_items.sort(key=lambda x: x.shap_value)
                return ModelExplainabilityBlock(
                    model_id=model_id,
                    model_name=meta["name"],
                    available=True,
                    calibrated_probability=prob,
                    operating_threshold=meta["threshold"],
                    predicted_label=pred,
                    top_positive_contributors=pos_items[:top_n],
                    top_negative_contributors=neg_items[:top_n],
                )
            except Exception as exc:
                return ModelExplainabilityBlock(
                    model_id=model_id,
                    model_name=meta["name"],
                    available=False,
                    unavailable_reason=f"Unable to compute TreeSHAP from snapshot: {str(exc)}",
                )

        lgb_block = _compute_for_model(
            "optimized_lightgbm_app", rec.lightgbm_probability, rec.lightgbm_prediction
        )
        cb_block = _compute_for_model(
            "optimized_catboost_combined", rec.catboost_probability, rec.catboost_prediction
        )

        # Build top feature comparison across both models
        lgb_map = shap_maps.get("optimized_lightgbm_app", {})
        cb_map = shap_maps.get("optimized_catboost_combined", {})
        all_fnames = set(lgb_map.keys()) | set(cb_map.keys())
        ranked = sorted(
            all_fnames,
            key=lambda fn: max(abs(lgb_map.get(fn, 0.0)), abs(cb_map.get(fn, 0.0))),
            reverse=True,
        )[:10]
        comp_items = [
            FeatureImportanceComparisonItem(
                feature_name=fn,
                lightgbm_shap=round(lgb_map[fn], 6) if fn in lgb_map else None,
                catboost_shap=round(cb_map[fn], 6) if fn in cb_map else None,
                raw_value=snap.get(fn),
            )
            for fn in ranked
        ]

        return DisagreementExplainabilityResponse(
            investigation_id=rec.investigation_id,
            transaction_id=rec.transaction_id,
            lightgbm_explanation=lgb_block,
            catboost_explanation=cb_block,
            feature_importance_comparison=comp_items,
            evidence_note=(
                "SHAP attributions explain statistical model log-odds contributions from the transaction snapshot. "
                "They are model inferences, not verified proof of fraud."
            ),
        )

    def update_investigation(
        self,
        db: Session,
        investigation_id: str,
        owner_user_id: Optional[int],
        actor_username: Optional[str],
        is_admin: bool,
        review_status: Optional[str] = None,
        investigation_priority: Optional[str] = None,
        analyst_notes: Optional[str] = None,
    ) -> DisagreementDetailResponse:
        rec = self._get_accessible_record(db, investigation_id, owner_user_id, is_admin, require_write=True)

        prev_status = rec.review_status
        prev_prio = rec.investigation_priority
        changed = False

        if review_status is not None:
            st = review_status.upper()
            if st not in VALID_REVIEW_STATUSES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid review_status '{review_status}'. Allowed: {sorted(VALID_REVIEW_STATUSES)}",
                )
            rec.review_status = st
            changed = True

        if investigation_priority is not None:
            pr = investigation_priority.upper()
            if pr not in VALID_PRIORITIES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid investigation_priority '{investigation_priority}'. Allowed: {sorted(VALID_PRIORITIES)}",
                )
            rec.investigation_priority = pr
            changed = True

        if analyst_notes is not None:
            rec.analyst_notes = analyst_notes.strip()
            changed = True

        if changed:
            rec.reviewer_id = owner_user_id
            rec.reviewed_at = datetime.now(timezone.utc)
            db.add(
                DisagreementAuditLogModel(
                    investigation_id=rec.investigation_id,
                    actor_user_id=owner_user_id,
                    actor_username=actor_username,
                    action_type="STATUS_UPDATED" if review_status else "PRIORITY_UPDATED",
                    previous_status=prev_status,
                    new_status=rec.review_status,
                    previous_priority=prev_prio,
                    new_priority=rec.investigation_priority,
                    notes=analyst_notes.strip() if analyst_notes else None,
                )
            )
            db.commit()
            db.refresh(rec)

        return self.get_detail(db, investigation_id, owner_user_id, is_admin)

    def add_note(
        self,
        db: Session,
        investigation_id: str,
        owner_user_id: Optional[int],
        actor_username: Optional[str],
        is_admin: bool,
        note: str,
    ) -> DisagreementDetailResponse:
        rec = self._get_accessible_record(db, investigation_id, owner_user_id, is_admin, require_write=True)
        clean_note = note.strip()
        rec.analyst_notes = clean_note
        rec.reviewer_id = owner_user_id
        rec.reviewed_at = datetime.now(timezone.utc)
        db.add(
            DisagreementAuditLogModel(
                investigation_id=rec.investigation_id,
                actor_user_id=owner_user_id,
                actor_username=actor_username,
                action_type="NOTE_ADDED",
                previous_status=rec.review_status,
                new_status=rec.review_status,
                previous_priority=rec.investigation_priority,
                new_priority=rec.investigation_priority,
                notes=clean_note,
            )
        )
        db.commit()
        db.refresh(rec)
        return self.get_detail(db, investigation_id, owner_user_id, is_admin)

    def get_history(
        self,
        db: Session,
        investigation_id: str,
        owner_user_id: Optional[int],
        is_admin: bool,
    ) -> List[DisagreementHistoryItem]:
        rec = self._get_accessible_record(db, investigation_id, owner_user_id, is_admin, require_write=False)
        return [DisagreementHistoryItem.model_validate(h) for h in rec.history]


disagreement_service = DisagreementService()
