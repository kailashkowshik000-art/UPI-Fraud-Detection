"""
db/models/fraud_alert.py — Relational Fraud Alert Entity
========================================================
Manages suspicious transaction alerts, severity tiers, and investigative resolution lifecycle.
"""

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import BigInteger, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.backend.db.base import Base


class FraudAlertModel(Base):
    __tablename__ = "fraud_alerts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    transaction_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("transactions.transaction_id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    alert_level: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    alert_status: Mapped[str] = mapped_column(
        String(32),
        default="OPEN",
        nullable=False,
        index=True
    )  # OPEN, UNDER_REVIEW, RESOLVED, FALSE_POSITIVE
    alert_description: Mapped[str] = mapped_column(Text, nullable=False)
    owner_user_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    batch_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # Relationships
    transaction: Mapped["TransactionModel"] = relationship(
        "TransactionModel",
        back_populates="alerts"
    )
    prediction: Mapped["PredictionModel"] = relationship(
        "PredictionModel",
        back_populates="alerts"
    )
