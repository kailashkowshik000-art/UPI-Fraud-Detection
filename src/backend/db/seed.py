"""
db/seed.py — Database Seeding Utilities
=======================================
Initializes relational model registry entries matching Stage 6/7 frozen specifications.
"""

from sqlalchemy.orm import Session
from src.backend.core.config import settings
from src.backend.db.models.model_registry import ModelRegistryModel
from src.backend.core.logging_config import logger


def seed_model_registry(db: Session) -> int:
    """
    Seeds the model_registry database table from settings.AVAILABLE_MODELS.
    Idempotent: skips models that are already registered.
    """
    seeded_count = 0
    for model_id, meta in settings.AVAILABLE_MODELS.items():
        existing = db.query(ModelRegistryModel).filter_by(model_name=model_id).first()
        if not existing:
            m_type = "Oblivious_Trees" if "catboost" in model_id.lower() else "GBDT"
            entry = ModelRegistryModel(
                model_name=model_id,
                model_type=m_type,
                model_configuration=meta["feature_group"],
                feature_count=meta["feature_count"],
                operating_threshold=meta["threshold"],
                calibration_method="Platt Scaling (Logistic Regression)",
                is_active=True
            )
            db.add(entry)
            seeded_count += 1

    if seeded_count > 0:
        db.commit()
        logger.info(f"Seeded {seeded_count} model(s) into model_registry table.")

    return seeded_count
