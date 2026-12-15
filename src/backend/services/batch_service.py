"""
services/batch_service.py — Vectorized Batch Fraud Prediction Service
=====================================================================
Performs high-throughput, vectorized inference and calibration across batches
of up to 1,000 transactions, generating per-transaction predictions and aggregated summaries.
"""

import time
import numpy as np
import pandas as pd
from typing import List, Optional
from fastapi import HTTPException

from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry
from src.backend.core.logging_config import logger
from src.backend.schemas.transaction import TransactionPayload
from src.backend.schemas.prediction import (
    SinglePredictionResponse,
    BatchPredictionResponse,
    BatchSummary
)
from src.backend.schemas.explanation import HumanReasonItem
from src.backend.services.preprocessing_service import preprocessing_service
from src.backend.services.explanation_service import explanation_service


class BatchService:
    """Manages high-throughput vectorized batch transaction inference."""

    def _determine_risk_level(self, p_cal: float, threshold: float) -> str:
        if p_cal < settings.RISK_LEVEL_LOW_MAX:
            return "LOW"
        elif p_cal < threshold:
            return "MEDIUM"
        elif p_cal < settings.RISK_LEVEL_CRITICAL_MIN:
            return "HIGH"
        else:
            return "CRITICAL"

    def predict_batch(
        self,
        payloads: List[TransactionPayload],
        model_id: Optional[str] = None
    ) -> BatchPredictionResponse:
        """
        Processes a batch of transactions using vectorized DataFrame operations.
        """
        start_time = time.perf_counter()

        if not payloads:
            raise HTTPException(status_code=400, detail="Batch contains no transactions.")
        if len(payloads) > settings.MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size ({len(payloads)}) exceeds maximum limit of {settings.MAX_BATCH_SIZE}."
            )

        selected_model_id = model_id or "optimized_lightgbm_app"
        if selected_model_id not in settings.AVAILABLE_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_id '{selected_model_id}'. Available: {list(settings.AVAILABLE_MODELS.keys())}"
            )

        model_meta = settings.AVAILABLE_MODELS[selected_model_id]
        feature_group = model_meta["feature_group"]
        threshold = model_meta["threshold"]

        # 1. Vectorized preprocessing across all transactions
        X_df = preprocessing_service.preprocess_payloads_batch(payloads, feature_group)

        # 2. Extract model & calibrator
        model = model_registry.get_model(selected_model_id)
        calibrator = model_registry.get_calibrator(selected_model_id)

        # 3. Vectorized raw margin extraction
        if "lightgbm" in selected_model_id.lower():
            margins = model.predict(X_df, raw_score=True)
        elif "catboost" in selected_model_id.lower():
            margins = model.predict(X_df, prediction_type="RawFormulaVal")
        elif "xgboost" in selected_model_id.lower():
            margins = model.predict(X_df, output_margin=True)
        else:
            prob_arr = model.predict_proba(X_df)[:, 1]
            prob_arr = np.clip(prob_arr, 1e-12, 1.0 - 1e-12)
            margins = np.log(prob_arr / (1.0 - prob_arr))

        margins = np.asarray(margins, dtype=np.float64)
        raw_probs = 1.0 / (1.0 + np.exp(-margins))

        # 4. Vectorized Platt calibration
        if calibrator is not None:
            p_cals = calibrator.predict_proba(margins.reshape(-1, 1))[:, 1]
        else:
            p_cals = raw_probs

        # 5. Vectorized TreeSHAP human-readable batch explanations
        total_count = len(payloads)
        pred_classes = [1 if float(p_cals[i]) >= threshold else 0 for i in range(total_count)]
        pred_labels = ["FRAUD" if c == 1 else "GENUINE" for c in pred_classes]
        risk_levels = [self._determine_risk_level(float(p_cals[i]), threshold) for i in range(total_count)]

        narratives = explanation_service.explain_batch_features(
            X_df=X_df,
            raw_payloads=[p.model_dump() for p in payloads],
            model_id=selected_model_id,
            calibrated_probabilities=p_cals,
            risk_levels=risk_levels,
            predicted_labels=pred_labels,
            top_n=4,
        )

        # 6. Build individual prediction items
        predictions: List[SinglePredictionResponse] = []
        fraud_count = sum(pred_classes)
        high_crit_count = sum(1 for r in risk_levels if r in ("HIGH", "CRITICAL"))

        for i in range(total_count):
            p_cal = float(p_cals[i])
            raw_m = float(margins[i])
            raw_p = float(raw_probs[i])
            narr = narratives[i]

            predictions.append(
                SinglePredictionResponse(
                    transaction_id=payloads[i].transaction_id,
                    model_id=selected_model_id,
                    model_name=model_meta["name"],
                    feature_group=feature_group,
                    features_used_count=len(X_df.columns),
                    raw_margin_score=round(raw_m, 6),
                    raw_probability=round(raw_p, 6),
                    calibrated_probability=round(p_cal, 6),
                    operating_threshold=threshold,
                    predicted_class=pred_classes[i],
                    predicted_label=pred_labels[i],
                    risk_level=risk_levels[i],
                    inference_time_ms=0.0,  # Vectorized, accounted for in total batch latency
                    disclaimer=settings.DISCLAIMER,
                    explanation_summary=narr["human_summary"],
                    top_risk_reasons=[HumanReasonItem(**r) for r in narr["human_readable_reasons"]],
                    top_mitigating_reasons=[HumanReasonItem(**r) for r in narr["mitigating_reasons"]],
                    recommended_actions=narr["recommended_actions"],
                    evidence_distinction=narr["evidence_distinction"],
                )
            )

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0
        genuine_count = total_count - fraud_count
        prevalence = (fraud_count / total_count) * 100.0 if total_count > 0 else 0.0
        avg_prob = float(np.mean(p_cals)) if total_count > 0 else 0.0

        summary = BatchSummary(
            total_transactions=total_count,
            predicted_fraud_count=fraud_count,
            predicted_genuine_count=genuine_count,
            fraud_prevalence_pct=round(prevalence, 4),
            average_calibrated_probability=round(avg_prob, 6),
            high_or_critical_risk_count=high_crit_count,
            operating_threshold=threshold
        )

        logger.info(
            f"Batch processed: N={total_count}, fraud={fraud_count}, "
            f"prevalence={prevalence:.2f}%, latency={total_latency_ms:.2f}ms"
        )

        return BatchPredictionResponse(
            model_id=selected_model_id,
            summary=summary,
            predictions=predictions,
            total_batch_latency_ms=round(total_latency_ms, 3),
            disclaimer=settings.DISCLAIMER
        )


batch_service = BatchService()
