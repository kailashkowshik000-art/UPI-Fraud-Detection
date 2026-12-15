"""
services/prediction_service.py — Single Transaction Fraud Prediction Service
===========================================================================
Executes raw model inference, Platt probability calibration, operational threshold
comparison, and risk-level categorization for individual UPI transactions.
"""

import time
import numpy as np
import pandas as pd
from typing import Optional
from fastapi import HTTPException

from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry
from src.backend.core.logging_config import logger
from src.backend.schemas.transaction import TransactionPayload
from src.backend.schemas.prediction import SinglePredictionResponse
from src.backend.schemas.explanation import HumanReasonItem
from src.backend.services.preprocessing_service import preprocessing_service


class PredictionService:
    """Manages inference, calibration, and classification for single transactions."""

    def _get_raw_margin(self, model: any, model_id: str, X_df: pd.DataFrame) -> float:
        """Extracts the raw model margin f(x) (pre-sigmoid log-odds)."""
        if "lightgbm" in model_id.lower():
            margin_arr = model.predict(X_df, raw_score=True)
        elif "catboost" in model_id.lower():
            margin_arr = model.predict(X_df, prediction_type="RawFormulaVal")
        elif "xgboost" in model_id.lower():
            margin_arr = model.predict(X_df, output_margin=True)
        else:
            # Fallback for generic scikit-learn classifiers with decision_function
            if hasattr(model, "decision_function"):
                margin_arr = model.decision_function(X_df)
            else:
                prob_arr = model.predict_proba(X_df)[:, 1]
                prob_arr = np.clip(prob_arr, 1e-12, 1.0 - 1e-12)
                margin_arr = np.log(prob_arr / (1.0 - prob_arr))

        return float(margin_arr[0])

    def _determine_risk_level(self, p_cal: float, threshold: float) -> str:
        """
        Maps calibrated fraud probability to standardized risk levels:
          LOW:      p_cal < 0.05
          MEDIUM:   0.05 <= p_cal < threshold
          HIGH:     threshold <= p_cal < 0.80
          CRITICAL: p_cal >= 0.80
        """
        if p_cal < settings.RISK_LEVEL_LOW_MAX:
            return "LOW"
        elif p_cal < threshold:
            return "MEDIUM"
        elif p_cal < settings.RISK_LEVEL_CRITICAL_MIN:
            return "HIGH"
        else:
            return "CRITICAL"

    def predict_single(
        self,
        payload: TransactionPayload,
        model_id: Optional[str] = None,
        include_explanation: bool = True,
    ) -> SinglePredictionResponse:
        """
        Executes single transaction inference with Platt probability calibration and
        optional local TreeSHAP human-readable narrative attachment.
        """
        start_time = time.perf_counter()

        selected_model_id = model_id or "optimized_lightgbm_app"
        if selected_model_id not in settings.AVAILABLE_MODELS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid model_id '{selected_model_id}'. "
                    f"Available models: {list(settings.AVAILABLE_MODELS.keys())}"
                )
            )

        model_meta = settings.AVAILABLE_MODELS[selected_model_id]
        feature_group = model_meta["feature_group"]
        threshold = model_meta["threshold"]

        # 1. Transform raw payload to scaled & aligned feature matrix
        X_df = preprocessing_service.preprocess_payload(payload, feature_group)

        # 2. Extract model & calibrator from memory registry
        model = model_registry.get_model(selected_model_id)
        calibrator = model_registry.get_calibrator(selected_model_id)

        # 3. Compute raw log-odds margin f(x) and raw probability
        raw_margin = self._get_raw_margin(model, selected_model_id, X_df)
        raw_prob = 1.0 / (1.0 + np.exp(-raw_margin))

        # 4. Compute Platt-calibrated probability
        if calibrator is not None:
            # Calibrator was fit on raw margin f(x)
            margin_input = np.array([[raw_margin]], dtype=np.float64)
            p_cal = float(calibrator.predict_proba(margin_input)[0, 1])
        else:
            p_cal = float(raw_prob)

        # 5. Apply Stage 7 cost-optimized decision threshold t*
        predicted_class = 1 if p_cal >= threshold else 0
        predicted_label = "FRAUD" if predicted_class == 1 else "GENUINE"
        risk_level = self._determine_risk_level(p_cal, threshold)

        explanation_summary = None
        top_risk_reasons = []
        top_mitigating_reasons = []
        recommended_actions = []
        evidence_distinction = None

        if include_explanation:
            from src.backend.services.explanation_service import explanation_service

            narratives = explanation_service.explain_batch_features(
                X_df=X_df,
                raw_payloads=[payload.model_dump()],
                model_id=selected_model_id,
                calibrated_probabilities=np.array([p_cal], dtype=np.float64),
                risk_levels=[risk_level],
                predicted_labels=[predicted_label],
                top_n=5,
            )
            if narratives:
                n0 = narratives[0]
                explanation_summary = n0["human_summary"]
                top_risk_reasons = [HumanReasonItem(**r) for r in n0["human_readable_reasons"]]
                top_mitigating_reasons = [HumanReasonItem(**r) for r in n0["mitigating_reasons"]]
                recommended_actions = n0["recommended_actions"]
                evidence_distinction = n0["evidence_distinction"]

        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(
            f"Prediction completed: model={selected_model_id}, "
            f"p_cal={p_cal:.6f}, t*={threshold:.2f}, label={predicted_label}, "
            f"latency={inference_time_ms:.2f}ms"
        )

        return SinglePredictionResponse(
            transaction_id=payload.transaction_id,
            model_id=selected_model_id,
            model_name=model_meta["name"],
            feature_group=feature_group,
            features_used_count=len(X_df.columns),
            raw_margin_score=round(raw_margin, 6),
            raw_probability=round(raw_prob, 6),
            calibrated_probability=round(p_cal, 6),
            operating_threshold=threshold,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            risk_level=risk_level,
            inference_time_ms=round(inference_time_ms, 3),
            disclaimer=settings.DISCLAIMER,
            explanation_summary=explanation_summary,
            top_risk_reasons=top_risk_reasons,
            top_mitigating_reasons=top_mitigating_reasons,
            recommended_actions=recommended_actions,
            evidence_distinction=evidence_distinction,
        )


prediction_service = PredictionService()
