"""
db/models/disagreement_investigation.py — Model Disagreement Investigation Entities
=================================================================================
Stores persistent analyst investigations for transactions where LightGBM App-Only
and CatBoost Combined disagree (or both flag fraud), along with an immutable
audit history of status changes, priority updates, and analyst notes.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.backend.db.base import Base


class ModelDisagreementInvestigationModel(Base):
    __tablename__ = "model_disagreement_investigations"
    __table_args__ = (
        UniqueConstraint(
            "batch_id",
            "transaction_id",
            "owner_user_id",
            name="uq_disagreement_batch_txn_owner",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    investigation_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    transaction_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    batch_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    owner_user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    workspace_id: Mapped[str] = mapped_column(
        String(64), default="private", nullable=False, index=True
    )
    visibility: Mapped[str] = mapped_column(
        String(32), default="PRIVATE", nullable=False, index=True
    )

    # Model outputs
    lightgbm_probability: Mapped[float] = mapped_column(Float, nullable=False)
    lightgbm_prediction: Mapped[str] = mapped_column(String(16), nullable=False)
    lightgbm_threshold: Mapped[float] = mapped_column(Float, nullable=False)

    catboost_probability: Mapped[float] = mapped_column(Float, nullable=False)
    catboost_prediction: Mapped[str] = mapped_column(String(16), nullable=False)
    catboost_threshold: Mapped[float] = mapped_column(Float, nullable=False)

    probability_delta: Mapped[float] = mapped_column(Float, nullable=False)
    disagreement_category: Mapped[str] = mapped_column(
        String(32), nullable=False, index=True
    )  # LIGHTGBM_ONLY_FRAUD, CATBOOST_ONLY_FRAUD, BOTH_FRAUD

    investigation_priority: Mapped[str] = mapped_column(
        String(16), nullable=False, index=True
    )  # CRITICAL, HIGH, MEDIUM, LOW

    review_status: Mapped[str] = mapped_column(
        String(32), default="PENDING", nullable=False, index=True
    )  # PENDING, UNDER_REVIEW, CONFIRMED_FRAUD, FALSE_POSITIVE, INCONCLUSIVE

    analyst_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewer_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ground_truth_label: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    transaction_snapshot_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    history: Mapped[List["DisagreementAuditLogModel"]] = relationship(
        "DisagreementAuditLogModel",
        back_populates="investigation",
        cascade="all, delete-orphan",
        order_by="DisagreementAuditLogModel.id.desc()",
    )


class DisagreementAuditLogModel(Base):
    __tablename__ = "disagreement_investigation_history"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    investigation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("model_disagreement_investigations.investigation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    actor_user_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    actor_username: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    action_type: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    new_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    previous_priority: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    new_priority: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    investigation: Mapped["ModelDisagreementInvestigationModel"] = relationship(
        "ModelDisagreementInvestigationModel",
        back_populates="history",
    )
