"""
api/routes/health.py — System Health & Model Status Endpoint
============================================================
"""

from fastapi import APIRouter
from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry
from src.backend.db.database import check_db_connection
from src.backend.schemas.prediction import HealthResponse

router = APIRouter(tags=["System & Health"])


@router.get("/health", response_model=HealthResponse)
def get_health_status() -> HealthResponse:
    """
    Checks operational health of the FastAPI service, model registry, and PostgreSQL database.
    """
    loaded_ids = list(model_registry._models.keys())
    db_health = check_db_connection()
    is_healthy = model_registry.is_ready and db_health["connected"]

    return HealthResponse(
        status="healthy" if is_healthy else "degraded",
        version=settings.VERSION,
        models_loaded=len(loaded_ids),
        loaded_model_ids=loaded_ids,
        database_connected=db_health["connected"],
        disclaimer=settings.DISCLAIMER
    )
