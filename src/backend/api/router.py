"""
api/router.py — Primary API v1 Router Aggregator
================================================
Combines all functional API endpoints under the /api/v1 prefix.
Public endpoints are strictly limited to health checks and auth flows;
all ML, database, investigative, Dataset Studio, and ML Lab routes enforce
backend authentication via `require_authenticated_principal`.
"""

from fastapi import APIRouter, Depends

from src.backend.middleware.auth import require_authenticated_principal
from src.backend.api.routes.health import router as health_router
from src.backend.api.routes.auth import router as auth_router
from src.backend.api.routes.model_info import router as model_info_router
from src.backend.api.routes.prediction import router as prediction_router
from src.backend.api.routes.batch import router as batch_router
from src.backend.api.routes.explanation import router as explanation_router
from src.backend.api.routes.transactions import router as transactions_router
from src.backend.api.routes.predictions_history import router as predictions_history_router
from src.backend.api.routes.alerts import router as alerts_router
from src.backend.api.routes.analytics import router as analytics_router
from src.backend.api.routes.datasets import router as datasets_router
from src.backend.api.routes.disagreements import router as disagreements_router
from src.backend.api.routes.supervised import router as supervised_router
from src.backend.api.routes.unsupervised import router as unsupervised_router

api_v1_router = APIRouter()

_auth_guard = [Depends(require_authenticated_principal)]

# Public System Readiness & Authentication Routes
api_v1_router.include_router(health_router)
api_v1_router.include_router(auth_router)

# Protected Stage 10 Core ML Routes
api_v1_router.include_router(model_info_router, dependencies=_auth_guard)
api_v1_router.include_router(prediction_router, dependencies=_auth_guard)
api_v1_router.include_router(batch_router, dependencies=_auth_guard)
api_v1_router.include_router(disagreements_router, dependencies=_auth_guard)
api_v1_router.include_router(explanation_router, dependencies=_auth_guard)

# Protected Stage 11 PostgreSQL Relational History & Management Routes
api_v1_router.include_router(transactions_router, dependencies=_auth_guard)
api_v1_router.include_router(predictions_history_router, dependencies=_auth_guard)
api_v1_router.include_router(alerts_router, dependencies=_auth_guard)
api_v1_router.include_router(analytics_router, dependencies=_auth_guard)

# Protected Stage 15 Dataset Studio & ML Lab Routes
api_v1_router.include_router(datasets_router, dependencies=_auth_guard)
api_v1_router.include_router(supervised_router, dependencies=_auth_guard)
api_v1_router.include_router(unsupervised_router, dependencies=_auth_guard)
