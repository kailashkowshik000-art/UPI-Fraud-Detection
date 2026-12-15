"""
db/models/model_registry.py — Relational Model Registry Metadata Entity
======================================================================
Maintains registration and operational specifications of deployed machine learning models.
"""

from datetime import datetime, timezone
from sqlalchemy import BigInteger, String, Integer, Float, Boolean, DateTime
from sqlalchemy.orm import Mapped, mapped_column

from src.backend.db.base import Base


class ModelRegistryModel(Base):
    __tablename__ = "model_registry"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    model_type: Mapped[str] = mapped_column(String(32), nullable=False)
    model_configuration: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_count: Mapped[int] = mapped_column(Integer, nullable=False)
    operating_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    calibration_method: Mapped[str] = mapped_column(String(64), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )
