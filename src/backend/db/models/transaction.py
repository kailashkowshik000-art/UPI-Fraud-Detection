"""
db/models/transaction.py — Relational Transaction Entity
========================================================
Stores submitted UPI transactions with essential financial and audit metadata.
"""

from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from sqlalchemy import BigInteger, String, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.backend.db.base import Base


class TransactionModel(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    transaction_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    transaction_amount: Mapped[float] = mapped_column(Float, nullable=False)
    sender_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    receiver_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    transaction_channel: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    transaction_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    sender_bank: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    receiver_bank: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    transaction_status: Mapped[str] = mapped_column(String(32), default="COMPLETED", nullable=False)
    owner_user_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    raw_feature_snapshot: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )

    # Relationships
    predictions: Mapped[List["PredictionModel"]] = relationship(
        "PredictionModel",
        back_populates="transaction",
        cascade="all, delete-orphan"
    )
    alerts: Mapped[List["FraudAlertModel"]] = relationship(
        "FraudAlertModel",
        back_populates="transaction",
        cascade="all, delete-orphan"
    )
