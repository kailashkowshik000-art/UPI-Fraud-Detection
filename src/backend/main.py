"""
main.py — FastAPI Application Entrypoint
========================================
Assembles the modular FastAPI application, configures CORS, registers exception handlers,
and manages startup lifecycle preloading of ML models and calibrators.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.backend.core.config import settings
from src.backend.core.logging_config import logger
from src.backend.core.model_loader import model_registry
from src.backend.middleware.error_handler import (
    http_exception_handler,
    validation_exception_handler,
    global_exception_handler
)
from src.backend.api.router import api_v1_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Preloads frozen models, calibrators, and preprocessing artifacts into memory upon boot.
    """
    logger.info("FastAPI service starting up: preloading model registry...")
    try:
        model_registry.initialize()
        logger.info(
            f"Model registry initialized successfully with {len(model_registry._models)} models."
        )
        for sec_warn in settings.get_production_security_warnings():
            logger.warning(f"PRODUCTION SECURITY NOTICE: {sec_warn}")
    except Exception as e:
        logger.critical(f"Fatal error initializing model registry: {str(e)}", exc_info=True)
        raise e

    yield

    logger.info("FastAPI service shutting down.")


def create_application() -> FastAPI:
    """Factory function for FastAPI application instance."""
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=(
            "High-throughput, explainable machine learning backend for fraud detection in UPI transactions. "
            "Evaluates transaction risk using gradient-boosted trees (LightGBM, CatBoost, XGBoost), "
            "Platt probability calibration, cost-optimized operational thresholds, and local SHAP explanations."
        ),
        docs_url="/docs" if settings.ENABLE_API_DOCS else None,
        redoc_url="/redoc" if settings.ENABLE_API_DOCS else None,
        openapi_url="/openapi.json" if settings.ENABLE_API_DOCS else None,
        lifespan=lifespan
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if request.url.path.startswith(f"{settings.API_V1_PREFIX}/auth"):
            response.headers["Cache-Control"] = "no-store"
        if settings.APP_ENV == "production" and settings.AUTH_COOKIE_SECURE:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response

    # Configure explicit CORS origins for credentialed cookie sessions
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization", "X-CSRF-Token", "X-Service-Key"],
    )

    # Register standardized exception handlers
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, global_exception_handler)

    # Register API routes
    app.include_router(api_v1_router, prefix=settings.API_V1_PREFIX)

    @app.get("/", tags=["System & Health"])
    def root():
        """Root API landing route."""
        return {
            "project": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "status": "online",
            "api_documentation": "/docs",
            "disclaimer": settings.DISCLAIMER
        }

    return app


app = create_application()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.backend.main:app", host="0.0.0.0", port=8000, reload=True)
