"""
services/explanation_service.py — SHAP Local Feature Explanation Service
========================================================================
Generates local Shapley explanations using TreeExplainer in raw margin space f(x),
identifying top risk drivers and mitigating trust anchors for single transactions.
"""

from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry
from src.backend.core.logging_config import logger
from src.backend.db.models.transaction import TransactionModel
from src.backend.schemas.transaction import TransactionPayload
from src.backend.schemas.explanation import (
    ExplanationResponse,
    FeatureAttribution,
    HumanReasonItem,
)
from src.backend.services.preprocessing_service import preprocessing_service
from src.ml_lab.explanation_mapper import resolve_raw_feature_value, synthesize_narrative


class ExplanationService:
    """Provides local SHAP attributions and human-readable narratives for transaction risk scores."""

    def _extract_shap_matrix_and_base(
        self,
        selected_model_id: str,
        X_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, float]:
        """Compute TreeExplainer SHAP matrix (N x F) in raw margin space and extract base value."""
        explainer = model_registry.get_explainer(selected_model_id)
        shap_raw = explainer.shap_values(X_df)

        if isinstance(shap_raw, list):
            mat = np.asarray(shap_raw[1], dtype=np.float64)
        elif hasattr(shap_raw, "values"):
            vals = np.asarray(shap_raw.values, dtype=np.float64)
            mat = vals[:, :, 1] if vals.ndim == 3 and vals.shape[-1] == 2 else vals
        elif isinstance(shap_raw, np.ndarray):
            mat = shap_raw[:, :, 1] if shap_raw.ndim == 3 and shap_raw.shape[-1] == 2 else shap_raw
        else:
            mat = np.asarray(shap_raw, dtype=np.float64)

        if mat.ndim == 1:
            mat = mat.reshape(1, -1)

        expected_val = explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            base_val = float(expected_val[1]) if len(expected_val) > 1 else float(expected_val[0])
        else:
            base_val = float(expected_val)

        return mat, base_val

    def explain_batch_features(
        self,
        X_df: pd.DataFrame,
        raw_payloads: List[Dict[str, Any]],
        model_id: str,
        calibrated_probabilities: np.ndarray,
        risk_levels: List[str],
        predicted_labels: List[str],
        top_n: int = 4,
    ) -> List[Dict[str, Any]]:
        """Run vectorized TreeSHAP across a preprocessed batch and map rows to human narratives."""
        shap_matrix, _ = self._extract_shap_matrix_and_base(model_id, X_df)
        feature_names = list(X_df.columns)
        scaled_rows = X_df.to_dict(orient="records")

        narratives: List[Dict[str, Any]] = []
        for idx in range(len(raw_payloads)):
            narratives.append(
                synthesize_narrative(
                    feature_names=feature_names,
                    shap_vec=shap_matrix[idx],
                    raw_payload=raw_payloads[idx],
                    scaled_row=scaled_rows[idx],
                    calibrated_probability=float(calibrated_probabilities[idx]),
                    risk_level=risk_levels[idx],
                    predicted_label=predicted_labels[idx],
                    top_n=top_n,
                )
            )
        return narratives

    def explain_transaction(
        self,
        payload: TransactionPayload,
        model_id: Optional[str] = None,
        top_n: int = 5,
        snapshot_source: str = "request_payload",
    ) -> ExplanationResponse:
        """
        Computes TreeExplainer additive feature attributions in raw log-odds space
        paired with unscaled raw transaction values and analyst action recommendations.
        """
        from src.backend.services.prediction_service import prediction_service

        selected_model_id = model_id or "optimized_lightgbm_app"
        if selected_model_id not in settings.AVAILABLE_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_id '{selected_model_id}'. Available: {list(settings.AVAILABLE_MODELS.keys())}"
            )

        model_meta = settings.AVAILABLE_MODELS[selected_model_id]
        feature_group = model_meta["feature_group"]
        threshold = model_meta["threshold"]

        # 1. Preprocess payload into model-ready DataFrame
        X_df = preprocessing_service.preprocess_payload(payload, feature_group)

        # 2. Get prediction details without redundant SHAP evaluation
        pred = prediction_service.predict_single(
            payload, selected_model_id, include_explanation=False
        )

        # 3. Compute TreeSHAP matrix and base value
        shap_matrix, base_val = self._extract_shap_matrix_and_base(selected_model_id, X_df)
        shap_vec = shap_matrix[0]

        feature_names = list(X_df.columns)
        raw_payload = payload.model_dump()
        scaled_row = X_df.iloc[0].to_dict()
        all_attributions: Dict[str, float] = {}
        attribution_items: List[FeatureAttribution] = []

        for fname, s_val in zip(feature_names, shap_vec):
            s_float = round(float(s_val), 6)
            all_attributions[fname] = s_float
            val_in_input = scaled_row[fname]
            if isinstance(val_in_input, (np.floating, float)):
                val_repr = round(float(val_in_input), 4)
            elif isinstance(val_in_input, (np.integer, int)):
                val_repr = int(val_in_input)
            else:
                val_repr = str(val_in_input)

            _, raw_val = resolve_raw_feature_value(fname, raw_payload, val_repr)
            direction = "INCREASES_FRAUD_RISK" if s_float > 0 else "DECREASES_FRAUD_RISK"
            attribution_items.append(
                FeatureAttribution(
                    feature_name=fname,
                    feature_value=val_repr,
                    raw_value=raw_val,
                    shap_attribution=s_float,
                    direction=direction
                )
            )

        # Partition into positive and negative contributors
        positive_items = [item for item in attribution_items if item.shap_attribution > 0]
        negative_items = [item for item in attribution_items if item.shap_attribution < 0]

        positive_items.sort(key=lambda x: x.shap_attribution, reverse=True)
        top_positive = positive_items[:top_n]

        negative_items.sort(key=lambda x: x.shap_attribution, reverse=False)
        top_negative = negative_items[:top_n]

        narrative = synthesize_narrative(
            feature_names=feature_names,
            shap_vec=shap_vec,
            raw_payload=raw_payload,
            scaled_row=scaled_row,
            calibrated_probability=pred.calibrated_probability,
            risk_level=pred.risk_level,
            predicted_label=pred.predicted_label,
            top_n=top_n,
        )

        logger.info(
            f"SHAP explanation generated: model={selected_model_id}, "
            f"base_val={base_val:.4f}, margin={pred.raw_margin_score:.4f}, "
            f"top_pos={len(top_positive)}, top_neg={len(top_negative)}, source={snapshot_source}"
        )

        return ExplanationResponse(
            transaction_id=payload.transaction_id,
            model_id=selected_model_id,
            model_name=model_meta["name"],
            feature_group=feature_group,
            feature_count=len(feature_names),
            base_value=round(base_val, 6),
            raw_margin_score=pred.raw_margin_score,
            calibrated_probability=pred.calibrated_probability,
            operating_threshold=threshold,
            predicted_label=pred.predicted_label,
            risk_level=pred.risk_level,
            top_positive_risk_contributors=top_positive,
            top_negative_risk_contributors=top_negative,
            all_feature_attributions=all_attributions,
            human_summary=narrative["human_summary"],
            human_readable_reasons=[HumanReasonItem(**r) for r in narrative["human_readable_reasons"]],
            mitigating_reasons=[HumanReasonItem(**r) for r in narrative["mitigating_reasons"]],
            recommended_actions=narrative["recommended_actions"],
            evidence_distinction=narrative["evidence_distinction"],
            snapshot_source=snapshot_source,
            disclaimer=settings.DISCLAIMER
        )

    def explain_persisted_transaction(
        self,
        db: Session,
        transaction_id: str,
        model_id: Optional[str] = None,
        top_n: int = 5,
        owner_user_id: Optional[int] = None,
        is_admin: bool = False,
    ) -> ExplanationResponse:
        """
        Recomputes authentic TreeSHAP explanations for a persisted transaction using
        its captured raw_feature_snapshot. Rejects legacy rows without snapshots rather
        than substituting preset templates, and enforces per-user ownership.
        """
        txn = db.query(TransactionModel).filter_by(transaction_id=transaction_id).first()
        if not txn:
            raise HTTPException(
                status_code=404,
                detail=f"Transaction '{transaction_id}' was not found."
            )
        if not is_admin and txn.owner_user_id != owner_user_id:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to view explanations for this transaction."
            )

        if not txn.raw_feature_snapshot:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"SNAPSHOT_UNAVAILABLE: Transaction '{transaction_id}' predates Step 2 raw "
                    "feature snapshot capture. Authentic SHAP cannot be recomputed without fabricated defaults."
                ),
            )

        resolved_model_id = model_id
        if not resolved_model_id:
            if txn.predictions:
                latest_pred = max(txn.predictions, key=lambda p: p.id)
                if latest_pred.model_name in settings.AVAILABLE_MODELS:
                    resolved_model_id = latest_pred.model_name
            if not resolved_model_id:
                resolved_model_id = "optimized_lightgbm_app"

        snapshot_data = dict(txn.raw_feature_snapshot)
        snapshot_data.setdefault("transaction_id", txn.transaction_id)
        payload = TransactionPayload(**snapshot_data)
        return self.explain_transaction(
            payload=payload,
            model_id=resolved_model_id,
            top_n=top_n,
            snapshot_source="persisted_snapshot",
        )


explanation_service = ExplanationService()
