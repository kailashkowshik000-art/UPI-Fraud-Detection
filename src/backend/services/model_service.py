"""
services/model_service.py — Model Metadata and Registry Inspection
===================================================================
Provides discovery and descriptive introspection into verified Stage 6 models,
their operating thresholds, feature requirements, and tiers.
"""

from typing import List
from fastapi import HTTPException

from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry
from src.backend.schemas.prediction import ModelListResponse, ModelInfoItem


class ModelService:
    """Manages metadata retrieval and discovery of available models."""

    def list_models(self) -> ModelListResponse:
        """Returns catalog of all registered models and their operational settings."""
        items: List[ModelInfoItem] = []
        default_id = "optimized_lightgbm_app"

        for mid, meta in settings.AVAILABLE_MODELS.items():
            if meta.get("is_default"):
                default_id = mid

            items.append(
                ModelInfoItem(
                    model_id=mid,
                    name=meta["name"],
                    tier=meta["tier"],
                    feature_group=meta["feature_group"],
                    feature_count=meta["feature_count"],
                    operating_threshold=meta["threshold"],
                    calibrator="Platt Scaling (Logistic Regression)",
                    requires_network_telemetry=meta["requires_network_telemetry"],
                    is_default=meta.get("is_default", False),
                    description=meta["description"]
                )
            )

        return ModelListResponse(
            total_models_available=len(items),
            default_model=default_id,
            models=items,
            disclaimer=settings.DISCLAIMER
        )

    def get_model_details(self, model_id: str) -> ModelInfoItem:
        """Returns detailed specifications for a specific registered model."""
        if model_id not in settings.AVAILABLE_MODELS:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_id}' not found in registry. Available models: {list(settings.AVAILABLE_MODELS.keys())}"
            )

        meta = settings.AVAILABLE_MODELS[model_id]
        return ModelInfoItem(
            model_id=model_id,
            name=meta["name"],
            tier=meta["tier"],
            feature_group=meta["feature_group"],
            feature_count=meta["feature_count"],
            operating_threshold=meta["threshold"],
            calibrator="Platt Scaling (Logistic Regression)",
            requires_network_telemetry=meta["requires_network_telemetry"],
            is_default=meta.get("is_default", False),
            description=meta["description"]
        )


model_service = ModelService()
