"""
core/config.py — Backend Configuration and Settings
===================================================
Manages system settings, authoritative file paths, risk thresholds,
and model registry metadata for the UPI Fraud Detection backend.
"""

import os
from pathlib import Path
from typing import Dict, Any, List

from pydantic import BaseModel
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    PROJECT_NAME: str = "UPI Fraud Detection API"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"

    APP_ENV: str = os.getenv("APP_ENV", "development").lower()
    DEBUG: bool = False

    ENABLE_API_DOCS: bool = (
        os.getenv(
            "ENABLE_API_DOCS",
            "false"
            if os.getenv("APP_ENV", "development").lower() == "production"
            else "true",
        ).lower()
        == "true"
    )

    # CORS Origins (never wildcard when credentials=True)
    CORS_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://127.0.0.1:5173,http://localhost:5173,"
            "http://127.0.0.1:4173,http://localhost:4173",
        ).split(",")
        if origin.strip() and origin.strip() != "*"
    ]

    # Proxy header trust
    TRUST_PROXY_HEADERS: bool = (
        os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true"
    )

    TRUSTED_PROXY_IPS: List[str] = [
        ip.strip()
        for ip in os.getenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1").split(",")
        if ip.strip()
    ]

    # Authentication & Session Security Settings
    SESSION_COOKIE_NAME: str = "upi_session"
    CSRF_COOKIE_NAME: str = "upi_csrf"

    AUTH_COOKIE_SECURE: bool = (
        os.getenv(
            "AUTH_COOKIE_SECURE",
            "true"
            if os.getenv("APP_ENV", "development").lower() == "production"
            else "false",
        ).lower()
        == "true"
    )

    SESSION_TTL_HOURS: int = int(os.getenv("SESSION_TTL_HOURS", "12"))
    SESSION_REMEMBER_DAYS: int = int(os.getenv("SESSION_REMEMBER_DAYS", "14"))
    PASSWORD_RESET_EXPIRE_MINUTES: int = int(
        os.getenv("PASSWORD_RESET_EXPIRE_MINUTES", "30")
    )
    ACCOUNT_RECOVERY_TOKEN_EXPIRE_MINUTES: int = int(
        os.getenv("ACCOUNT_RECOVERY_TOKEN_EXPIRE_MINUTES", "15")
    )
    EMAIL_VERIFICATION_EXPIRE_HOURS: int = int(
        os.getenv("EMAIL_VERIFICATION_EXPIRE_HOURS", "24")
    )
    MAX_FAILED_LOGIN_ATTEMPTS: int = int(
        os.getenv("MAX_FAILED_LOGIN_ATTEMPTS", "5")
    )
    ACCOUNT_LOCKOUT_MINUTES: int = int(
        os.getenv("ACCOUNT_LOCKOUT_MINUTES", "15")
    )
    AUTH_RATE_LIMIT_WINDOW_SECONDS: int = int(
        os.getenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "60")
    )
    AUTH_LOGIN_RATE_LIMIT_MAX: int = int(
        os.getenv("AUTH_LOGIN_RATE_LIMIT_MAX", "20")
    )
    AUTH_SENSITIVE_RATE_LIMIT_MAX: int = int(
        os.getenv("AUTH_SENSITIVE_RATE_LIMIT_MAX", "10")
    )

    INTERNAL_SERVICE_API_KEY: str = os.getenv(
        "INTERNAL_SERVICE_API_KEY", ""
    )

    # SMTP Configuration
    # Credentials must come from environment variables.
    SMTP_HOST: str = os.getenv("SMTP_HOST", "")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USER: str = os.getenv("SMTP_USER", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SMTP_FROM_EMAIL: str = os.getenv("SMTP_FROM_EMAIL", "")
    SMTP_USE_TLS: bool = (
        os.getenv("SMTP_USE_TLS", "true").lower() == "true"
    )

    FRONTEND_BASE_URL: str = os.getenv(
        "FRONTEND_BASE_URL", "http://127.0.0.1:5173"
    )

    # Database Configuration
    # Never hardcode database usernames or passwords.
    # Set these values in your local .env file.
    DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()
    TEST_DATABASE_URL: str = os.getenv("TEST_DATABASE_URL", "").strip()

    # Academic synthetic research disclaimer
    DISCLAIMER: str = (
        "Academic Research Prototype: All predictions, probability "
        "calibrations, and SHAP explanations are computed using synthetic "
        "UPI transaction models trained on simulated attack archetypes. "
        "This system does not connect to real banking infrastructure or NPCI "
        "networks, and does not represent validated commercial banking "
        "performance."
    )

    # Storage paths to verified Stage 4, 6, 7, and 9 artifacts
    MODELS_DIR: Path = PROJECT_ROOT / "results" / "stage6" / "models"
    CONFIGS_DIR: Path = PROJECT_ROOT / "results" / "stage7" / "configurations"
    PROCESSED_DIR: Path = (
        PROJECT_ROOT / "dataset" / "synthetic_2026" / "processed"
    )
    SHAP_DIR: Path = (
        PROJECT_ROOT / "results" / "stage9" / "shap_values"
    )

    # Preprocessing file paths
    PREPROCESSING_METADATA_PATH: Path = (
        PROCESSED_DIR / "preprocessing_metadata.json"
    )
    FEATURE_MAPPING_PATH: Path = PROCESSED_DIR / "feature_mapping.json"
    FEATURE_NAMES_APP_PATH: Path = (
        MODELS_DIR / "feature_names_app.json"
    )
    FEATURE_NAMES_COMBINED_PATH: Path = (
        MODELS_DIR / "feature_names_combined.json"
    )

    # Batch limits
    MAX_BATCH_SIZE: int = 1000

    # Risk Categories (Calibrated probability boundaries)
    # LOW: p_cal < 0.05
    # MEDIUM: 0.05 <= p_cal < threshold
    # HIGH: threshold <= p_cal < 0.80
    # CRITICAL: p_cal >= 0.80
    RISK_LEVEL_LOW_MAX: float = 0.05
    RISK_LEVEL_CRITICAL_MIN: float = 0.80

    # Model Disagreement Investigation Priority Thresholds (configurable)
    DISAGREEMENT_HIGH_CONFIDENCE_THRESHOLD: float = float(
        os.getenv("DISAGREEMENT_HIGH_CONFIDENCE_THRESHOLD", "0.80")
    )
    DISAGREEMENT_MODERATE_CONFIDENCE_THRESHOLD: float = float(
        os.getenv("DISAGREEMENT_MODERATE_CONFIDENCE_THRESHOLD", "0.40")
    )
    DISAGREEMENT_NEAR_THRESHOLD_MARGIN: float = float(
        os.getenv("DISAGREEMENT_NEAR_THRESHOLD_MARGIN", "0.10")
    )

    # Registry of verified models
    AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
        "optimized_lightgbm_app": {
            "name": "Optimized LightGBM (Application-Only)",
            "tier": "Application Deployment Champion (PSP Client)",
            "model_file": "optimized_lightgbm_app.pkl",
            "calibrator_file": (
                "calibrator_optimized_lightgbm_application_only_platt.pkl"
            ),
            "feature_group": "application_only",
            "feature_count": 93,
            "threshold": 0.16,
            "description": (
                "LightGBM gradient-boosted tree trained on 93 "
                "client-accessible features (excludes central clearing "
                "house network flow telemetry). Calibrated with Platt Scaling."
            ),
            "requires_network_telemetry": False,
            "is_default": True,
        },
        "optimized_catboost_combined": {
            "name": "Optimized CatBoost (Combined)",
            "tier": "Central Research Champion (NPCI Clearing House)",
            "model_file": "optimized_catboost_combined.pkl",
            "calibrator_file": (
                "calibrator_optimized_catboost_combined_platt.pkl"
            ),
            "feature_group": "combined",
            "feature_count": 95,
            "threshold": 0.95,
            "description": (
                "CatBoost model trained on all 95 features including "
                "2 central clearing house telemetry features "
                "(receiver_inflow_to_outflow_ratio_24h, "
                "receiver_distinct_senders_last_24h)."
            ),
            "requires_network_telemetry": True,
            "is_default": False,
        },
        "optimized_xgboost_app": {
            "name": "Optimized XGBoost (Application-Only)",
            "tier": "Secondary Application Benchmark",
            "model_file": "optimized_xgboost_app.pkl",
            "calibrator_file": (
                "calibrator_optimized_xgboost_application_only_platt.pkl"
            ),
            "feature_group": "application_only",
            "feature_count": 93,
            "threshold": 0.08,
            "description": (
                "XGBoost classifier trained on 93 application features."
            ),
            "requires_network_telemetry": False,
            "is_default": False,
        },
        "optimized_catboost_app": {
            "name": "Optimized CatBoost (Application-Only)",
            "tier": "Secondary Application Benchmark",
            "model_file": "optimized_catboost_app.pkl",
            "calibrator_file": (
                "calibrator_optimized_catboost_application_only_platt.pkl"
            ),
            "feature_group": "application_only",
            "feature_count": 93,
            "threshold": 0.22,
            "description": (
                "CatBoost classifier trained on 93 application features."
            ),
            "requires_network_telemetry": False,
            "is_default": False,
        },
        "optimized_xgboost_combined": {
            "name": "Optimized XGBoost (Combined)",
            "tier": "Secondary Combined Benchmark",
            "model_file": "optimized_xgboost_combined.pkl",
            "calibrator_file": (
                "calibrator_optimized_xgboost_combined_platt.pkl"
            ),
            "feature_group": "combined",
            "feature_count": 95,
            "threshold": 0.94,
            "description": (
                "XGBoost classifier trained on 95 combined features."
            ),
            "requires_network_telemetry": True,
            "is_default": False,
        },
        "optimized_lightgbm_combined": {
            "name": "Optimized LightGBM (Combined)",
            "tier": "Secondary Combined Benchmark",
            "model_file": "optimized_lightgbm_combined.pkl",
            "calibrator_file": (
                "calibrator_optimized_lightgbm_combined_platt.pkl"
            ),
            "feature_group": "combined",
            "feature_count": 95,
            "threshold": 0.92,
            "description": (
                "LightGBM classifier trained on 95 combined features."
            ),
            "requires_network_telemetry": True,
            "is_default": False,
        },
    }

    def get_production_security_warnings(self) -> List[str]:
        """Inspects configuration settings for production deployment gaps."""

        warnings: List[str] = []

        if self.APP_ENV != "production":
            return warnings

        if not self.AUTH_COOKIE_SECURE:
            warnings.append(
                "AUTH_COOKIE_SECURE should be true in production (HTTPS)."
            )

        if not (self.SMTP_HOST.strip() and self.SMTP_FROM_EMAIL.strip()):
            warnings.append(
                "SMTP_HOST and SMTP_FROM_EMAIL are not configured "
                "for production emails."
            )

        if not self.FRONTEND_BASE_URL.lower().startswith("https://"):
            warnings.append(
                "FRONTEND_BASE_URL should use HTTPS in production."
            )

        if any(origin.startswith("http://") for origin in self.CORS_ORIGINS):
            warnings.append(
                "CORS_ORIGINS contains non-HTTPS origins in production."
            )

        if (
            "postgres:root@" in self.DATABASE_URL
            or "postgres:password@" in self.DATABASE_URL
        ):
            warnings.append(
                "DATABASE_URL appears to use a default local development password."
            )

        if (
            self.INTERNAL_SERVICE_API_KEY
            and len(self.INTERNAL_SERVICE_API_KEY.strip()) < 32
        ):
            warnings.append(
                "INTERNAL_SERVICE_API_KEY is shorter than recommended 32 characters."
            )

        if not self.DATABASE_URL:
            warnings.append("DATABASE_URL is not configured.")

        return warnings


settings = Settings()