"""
services/batch_service.py — Vectorized Batch Fraud Prediction Service
=====================================================================
Performs high-throughput, vectorized inference and calibration across batches
of up to 1,000 transactions, generating per-transaction predictions and aggregated summaries.
"""

import time
import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Any
from fastapi import HTTPException

from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry
from src.backend.core.logging_config import logger
from src.backend.schemas.transaction import TransactionPayload
from src.backend.schemas.prediction import (
    SinglePredictionResponse,
    BatchPredictionResponse,
    BatchSummary,
    BatchComparisonResponse,
    BatchComparisonRow,
    ModelComparisonSummary,
)
from src.backend.schemas.explanation import HumanReasonItem
from src.backend.services.preprocessing_service import preprocessing_service
from src.backend.services.csv_feature_mapper import csv_feature_mapper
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
        raw_dicts = [p.model_dump() for p in payloads]
        txn_ids = [p.transaction_id for p in payloads]
        return self._score_aligned_matrix(
            X_df=X_df,
            raw_dicts=raw_dicts,
            txn_ids=txn_ids,
            selected_model_id=selected_model_id,
            model_meta=model_meta,
            start_time=start_time,
        )

    def predict_batch_from_records(
        self,
        records: List[Dict[str, Any]],
        model_id: Optional[str] = None,
        mapping_summary: Optional[Dict[str, Any]] = None,
        workspace_id: str = "private",
        visibility: str = "PRIVATE",
    ) -> BatchPredictionResponse:
        """
        Scores canonicalized/derived dictionary records (e.g., from flexible CSV upload)
        using the exact Stage 4 aligned feature matrix and frozen models.
        """
        start_time = time.perf_counter()

        if not records:
            raise HTTPException(status_code=400, detail="Batch contains no valid transactions.")
        if len(records) > settings.MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size ({len(records)}) exceeds maximum limit of {settings.MAX_BATCH_SIZE}."
            )

        selected_model_id = model_id or "optimized_lightgbm_app"
        if selected_model_id not in settings.AVAILABLE_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_id '{selected_model_id}'. Available: {list(settings.AVAILABLE_MODELS.keys())}"
            )

        model_meta = settings.AVAILABLE_MODELS[selected_model_id]
        feature_group = model_meta["feature_group"]

        X_df = csv_feature_mapper.align_records_to_model_matrix(records, feature_group)
        txn_ids = [r.get("transaction_id") for r in records]
        resp = self._score_aligned_matrix(
            X_df=X_df,
            raw_dicts=records,
            txn_ids=txn_ids,
            selected_model_id=selected_model_id,
            model_meta=model_meta,
            start_time=start_time,
        )
        resp.workspace_id = workspace_id
        resp.visibility = visibility
        resp.mapping_summary = mapping_summary
        return resp

    def compare_models_on_records(
        self,
        records_primary: List[Dict[str, Any]],
        records_secondary: List[Dict[str, Any]],
        primary_model_id: str = "optimized_lightgbm_app",
        secondary_model_id: str = "optimized_catboost_combined",
        filename: Optional[str] = None,
        actual_labels: Optional[List[Optional[int]]] = None,
    ) -> BatchComparisonResponse:
        """
        Scores the exact same transaction sequence on two registered models and
        computes agreement, disagreement, probability averages, and optional
        ground-truth evaluation metrics (when genuine labels are supplied).
        """
        if len(records_primary) != len(records_secondary) or not records_primary:
            raise HTTPException(
                status_code=400,
                detail="Both models must receive the exact same non-empty sequence of transactions.",
            )

        res_p = self.predict_batch_from_records(records_primary, model_id=primary_model_id)
        res_s = self.predict_batch_from_records(records_secondary, model_id=secondary_model_id)

        meta_p = settings.AVAILABLE_MODELS[primary_model_id]
        meta_s = settings.AVAILABLE_MODELS[secondary_model_id]

        total = len(res_p.predictions)
        rows: List[BatchComparisonRow] = []
        agree = 0
        p_only = 0
        s_only = 0

        has_gt = (
            actual_labels is not None
            and len(actual_labels) == total
            and all(v in (0, 1) for v in actual_labels)
        )

        for i in range(total):
            pp = res_p.predictions[i]
            sp = res_s.predictions[i]
            tid = pp.transaction_id or sp.transaction_id or f"ROW_{i + 1:04d}"
            disagree = pp.predicted_class != sp.predicted_class
            if not disagree:
                agree += 1
            elif pp.predicted_class == 1 and sp.predicted_class == 0:
                p_only += 1
            elif sp.predicted_class == 1 and pp.predicted_class == 0:
                s_only += 1

            rows.append(
                BatchComparisonRow(
                    transaction_id=tid,
                    actual_label=actual_labels[i] if has_gt and actual_labels else None,
                    primary_probability=pp.calibrated_probability,
                    primary_prediction=pp.predicted_label,
                    primary_risk_level=pp.risk_level,
                    secondary_probability=sp.calibrated_probability,
                    secondary_prediction=sp.predicted_label,
                    secondary_risk_level=sp.risk_level,
                    disagreement=disagree,
                )
            )

        disagree_count = total - agree
        summary_p = ModelComparisonSummary(
            model_id=primary_model_id,
            model_name=meta_p["name"],
            feature_group=meta_p["feature_group"],
            feature_count=meta_p["feature_count"],
            operating_threshold=meta_p["threshold"],
            fraud_count=res_p.summary.predicted_fraud_count,
            genuine_count=res_p.summary.predicted_genuine_count,
            average_probability=res_p.summary.average_calibrated_probability,
            high_or_critical_risk_count=res_p.summary.high_or_critical_risk_count,
            latency_ms=res_p.total_batch_latency_ms,
        )
        summary_s = ModelComparisonSummary(
            model_id=secondary_model_id,
            model_name=meta_s["name"],
            feature_group=meta_s["feature_group"],
            feature_count=meta_s["feature_count"],
            operating_threshold=meta_s["threshold"],
            fraud_count=res_s.summary.predicted_fraud_count,
            genuine_count=res_s.summary.predicted_genuine_count,
            average_probability=res_s.summary.average_calibrated_probability,
            high_or_critical_risk_count=res_s.summary.high_or_critical_risk_count,
            latency_ms=res_s.total_batch_latency_ms,
        )

        if has_gt and actual_labels is not None:
            from sklearn.metrics import (
                average_precision_score,
                confusion_matrix,
                f1_score,
                precision_score,
                recall_score,
                roc_auc_score,
            )

            y_true = np.asarray(actual_labels, dtype=int)
            for summary_obj, res_obj in ((summary_p, res_p), (summary_s, res_s)):
                y_pred = np.asarray([p.predicted_class for p in res_obj.predictions], dtype=int)
                y_prob = np.asarray([p.calibrated_probability for p in res_obj.predictions], dtype=float)
                summary_obj.precision = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
                summary_obj.recall = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
                summary_obj.f1_score = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
                summary_obj.confusion_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
                if len(np.unique(y_true)) == 2:
                    summary_obj.pr_auc = round(float(average_precision_score(y_true, y_prob)), 6)
                    summary_obj.roc_auc = round(float(roc_auc_score(y_true, y_prob)), 6)

        return BatchComparisonResponse(
            filename=filename,
            total_transactions=total,
            has_ground_truth=has_gt,
            primary_model=summary_p,
            secondary_model=summary_s,
            agreement_count=agree,
            agreement_pct=round((agree / total) * 100.0, 2),
            disagreement_count=disagree_count,
            disagreement_pct=round((disagree_count / total) * 100.0, 2),
            primary_only_fraud_count=p_only,
            secondary_only_fraud_count=s_only,
            rows=rows,
            disclaimer=settings.DISCLAIMER,
        )

    def _score_aligned_matrix(
        self,
        X_df: pd.DataFrame,
        raw_dicts: List[Dict[str, Any]],
        txn_ids: List[Optional[str]],
        selected_model_id: str,
        model_meta: Dict[str, Any],
        start_time: float,
    ) -> BatchPredictionResponse:
        feature_group = model_meta["feature_group"]
        threshold = model_meta["threshold"]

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
        total_count = len(raw_dicts)
        pred_classes = [1 if float(p_cals[i]) >= threshold else 0 for i in range(total_count)]
        pred_labels = ["FRAUD" if c == 1 else "GENUINE" for c in pred_classes]
        risk_levels = [self._determine_risk_level(float(p_cals[i]), threshold) for i in range(total_count)]

        narratives = explanation_service.explain_batch_features(
            X_df=X_df,
            raw_payloads=raw_dicts,
            model_id=selected_model_id,
            calibrated_probabilities=p_cals,
            risk_levels=risk_levels,
            predicted_labels=pred_labels,
            top_n=4,
        )

        # 6. Build individual prediction items
        predictions: List[SinglePredictionResponse] = []
        fraud_count = sum(pred_classes)
        high_risk_count = sum(1 for r in risk_levels if r == "HIGH")
        critical_risk_count = sum(1 for r in risk_levels if r == "CRITICAL")
        high_crit_count = high_risk_count + critical_risk_count

        for i in range(total_count):
            p_cal = float(p_cals[i])
            raw_m = float(margins[i])
            raw_p = float(raw_probs[i])
            narr = narratives[i]

            predictions.append(
                SinglePredictionResponse(
                    transaction_id=txn_ids[i],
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
            high_risk_count=high_risk_count,
            critical_risk_count=critical_risk_count,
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
