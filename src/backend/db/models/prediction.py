"""
db/models/prediction.py — Relational Prediction Entity
======================================================
Stores model inference history, raw margins, calibrated probabilities, and risk tiers.
"""

from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from sqlalchemy import BigInteger, String, Float, Integer, DateTime, ForeignKey, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.backend.db.base import Base


class PredictionModel(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("transactions.transaction_id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_configuration: Mapped[str] = mapped_column(String(32), nullable=False)
    raw_model_score: Mapped[float] = mapped_column(Float, nullable=False)
    calibrated_probability: Mapped[float] = mapped_column(Float, nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )
    inference_duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    owner_user_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    analysis_user_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    batch_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    workspace_id: Mapped[str] = mapped_column(String(64), default="private", nullable=False, index=True)
    explanation_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    # Relationships
    transaction: Mapped["TransactionModel"] = relationship(
        "TransactionModel",
        back_populates="predictions"
    )
    alerts: Mapped[List["FraudAlertModel"]] = relationship(
        "FraudAlertModel",
        back_populates="prediction",
        cascade="all, delete-orphan"
    )
