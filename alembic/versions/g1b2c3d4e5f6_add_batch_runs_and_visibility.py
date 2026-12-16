"""add_batch_runs_and_visibility

Revision ID: g1b2c3d4e5f6
Revises: f8a2b3c4d5e6
Create Date: 2026-12-15 12:00:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "g1b2c3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "f8a2b3c4d5e6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "batch_analysis_runs",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("batch_id", sa.String(length=64), nullable=False),
        sa.Column("owner_user_id", sa.BigInteger(), nullable=False),
        sa.Column("workspace_id", sa.String(length=64), server_default="private", nullable=False),
        sa.Column("visibility", sa.String(length=32), server_default="PRIVATE", nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=True),
        sa.Column("model_used", sa.String(length=64), nullable=False),
        sa.Column("total_rows", sa.Integer(), server_default="0", nullable=False),
        sa.Column("valid_rows", sa.Integer(), server_default="0", nullable=False),
        sa.Column("invalid_rows", sa.Integer(), server_default="0", nullable=False),
        sa.Column("fraud_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("genuine_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("high_risk_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("critical_risk_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("processing_duration_ms", sa.Float(), server_default="0", nullable=False),
        sa.Column("mapping_summary_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["owner_user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("batch_id"),
    )
    op.create_index(op.f("ix_batch_analysis_runs_batch_id"), "batch_analysis_runs", ["batch_id"], unique=True)
    op.create_index(op.f("ix_batch_analysis_runs_owner_user_id"), "batch_analysis_runs", ["owner_user_id"], unique=False)
    op.create_index(op.f("ix_batch_analysis_runs_workspace_id"), "batch_analysis_runs", ["workspace_id"], unique=False)
    op.create_index(op.f("ix_batch_analysis_runs_visibility"), "batch_analysis_runs", ["visibility"], unique=False)
    op.create_index(op.f("ix_batch_analysis_runs_created_at"), "batch_analysis_runs", ["created_at"], unique=False)

    op.add_column("transactions", sa.Column("batch_id", sa.String(length=64), nullable=True))
    op.add_column("transactions", sa.Column("workspace_id", sa.String(length=64), server_default="private", nullable=False))
    op.add_column("transactions", sa.Column("visibility", sa.String(length=32), server_default="PRIVATE", nullable=False))
    op.add_column("transactions", sa.Column("shared_with_user_ids", sa.JSON(), nullable=True))
    op.create_index(op.f("ix_transactions_batch_id"), "transactions", ["batch_id"], unique=False)
    op.create_index(op.f("ix_transactions_workspace_id"), "transactions", ["workspace_id"], unique=False)
    op.create_index(op.f("ix_transactions_visibility"), "transactions", ["visibility"], unique=False)

    op.add_column("predictions", sa.Column("analysis_user_id", sa.BigInteger(), nullable=True))
    op.add_column("predictions", sa.Column("batch_id", sa.String(length=64), nullable=True))
    op.add_column("predictions", sa.Column("workspace_id", sa.String(length=64), server_default="private", nullable=False))
    op.create_index(op.f("ix_predictions_analysis_user_id"), "predictions", ["analysis_user_id"], unique=False)
    op.create_index(op.f("ix_predictions_batch_id"), "predictions", ["batch_id"], unique=False)
    op.create_index(op.f("ix_predictions_workspace_id"), "predictions", ["workspace_id"], unique=False)
    op.create_foreign_key(
        "fk_predictions_analysis_user_id",
        "predictions",
        "users",
        ["analysis_user_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.add_column("fraud_alerts", sa.Column("batch_id", sa.String(length=64), nullable=True))
    op.create_index(op.f("ix_fraud_alerts_batch_id"), "fraud_alerts", ["batch_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_fraud_alerts_batch_id"), table_name="fraud_alerts")
    op.drop_column("fraud_alerts", "batch_id")

    op.drop_constraint("fk_predictions_analysis_user_id", "predictions", type_="foreignkey")
    op.drop_index(op.f("ix_predictions_workspace_id"), table_name="predictions")
    op.drop_index(op.f("ix_predictions_batch_id"), table_name="predictions")
    op.drop_index(op.f("ix_predictions_analysis_user_id"), table_name="predictions")
    op.drop_column("predictions", "workspace_id")
    op.drop_column("predictions", "batch_id")
    op.drop_column("predictions", "analysis_user_id")

    op.drop_index(op.f("ix_transactions_visibility"), table_name="transactions")
    op.drop_index(op.f("ix_transactions_workspace_id"), table_name="transactions")
    op.drop_index(op.f("ix_transactions_batch_id"), table_name="transactions")
    op.drop_column("transactions", "shared_with_user_ids")
    op.drop_column("transactions", "visibility")
    op.drop_column("transactions", "workspace_id")
    op.drop_column("transactions", "batch_id")

    op.drop_index(op.f("ix_batch_analysis_runs_created_at"), table_name="batch_analysis_runs")
    op.drop_index(op.f("ix_batch_analysis_runs_visibility"), table_name="batch_analysis_runs")
    op.drop_index(op.f("ix_batch_analysis_runs_workspace_id"), table_name="batch_analysis_runs")
    op.drop_index(op.f("ix_batch_analysis_runs_owner_user_id"), table_name="batch_analysis_runs")
    op.drop_index(op.f("ix_batch_analysis_runs_batch_id"), table_name="batch_analysis_runs")
    op.drop_table("batch_analysis_runs")
