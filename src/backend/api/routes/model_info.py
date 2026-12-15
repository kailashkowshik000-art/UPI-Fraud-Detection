"""
api/routes/model_info.py — Model Catalog and Specifications
===========================================================
"""

from fastapi import APIRouter
from src.backend.services.model_service import model_service
from src.backend.schemas.prediction import ModelListResponse, ModelInfoItem

router = APIRouter(prefix="/models", tags=["Model Registry"])


@router.get("", response_model=ModelListResponse)
def list_available_models() -> ModelListResponse:
    """
    Returns the catalog of all Stage 6 trained models, their feature sets,
    operational thresholds (Stage 7), and intended deployment tiers.
    """
    return model_service.list_models()


@router.get("/{model_id}", response_model=ModelInfoItem)
def get_model_specifications(model_id: str) -> ModelInfoItem:
    """
    Returns detailed configuration for an individual model.
    """
    return model_service.get_model_details(model_id)
