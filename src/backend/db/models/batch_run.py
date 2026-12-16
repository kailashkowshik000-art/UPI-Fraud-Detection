"""
db/models/batch_run.py — Relational Batch Analysis Run Entity
============================================================
Tracks batch CSV uploads, workspace/visibility scope, feature mapping summaries,
and aggregated scoring metrics per authenticated user.
"""

from datetime import datetime, timezone
from typing import Optional, Dict, Any
from sqlalchemy import BigInteger, String, Integer, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import Mapped, mapped_column

from src.backend.db.base import Base


class BatchAnalysisRunModel(Base):
    __tablename__ = "batch_analysis_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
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
    )  # PRIVATE, SHARED_DEMO, SHARED
    filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    model_used: Mapped[str] = mapped_column(String(64), nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    valid_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    invalid_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fraud_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    genuine_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    high_risk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    critical_risk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processing_duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mapping_summary_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
