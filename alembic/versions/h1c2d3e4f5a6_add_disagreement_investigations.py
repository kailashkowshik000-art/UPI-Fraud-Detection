"""add_disagreement_investigations

Revision ID: h1c2d3e4f5a6
Revises: g1b2c3d4e5f6
Create Date: 2026-12-16 11:35:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "h1c2d3e4f5a6"
down_revision: Union[str, Sequence[str], None] = "g1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "model_disagreement_investigations",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("investigation_id", sa.String(length=64), nullable=False),
        sa.Column("transaction_id", sa.String(length=64), nullable=False),
        sa.Column("batch_id", sa.String(length=64), nullable=False),
        sa.Column("owner_user_id", sa.BigInteger(), nullable=False),
        sa.Column("workspace_id", sa.String(length=64), server_default="private", nullable=False),
        sa.Column("visibility", sa.String(length=32), server_default="PRIVATE", nullable=False),
        sa.Column("lightgbm_probability", sa.Float(), nullable=False),
        sa.Column("lightgbm_prediction", sa.String(length=16), nullable=False),
        sa.Column("lightgbm_threshold", sa.Float(), nullable=False),
        sa.Column("catboost_probability", sa.Float(), nullable=False),
        sa.Column("catboost_prediction", sa.String(length=16), nullable=False),
        sa.Column("catboost_threshold", sa.Float(), nullable=False),
        sa.Column("probability_delta", sa.Float(), nullable=False),
        sa.Column("disagreement_category", sa.String(length=32), nullable=False),
        sa.Column("investigation_priority", sa.String(length=16), nullable=False),
        sa.Column("review_status", sa.String(length=32), server_default="PENDING", nullable=False),
        sa.Column("analyst_notes", sa.Text(), nullable=True),
        sa.Column("reviewer_id", sa.BigInteger(), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ground_truth_label", sa.Integer(), nullable=True),
        sa.Column("transaction_snapshot_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["owner_user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["reviewer_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("investigation_id"),
        sa.UniqueConstraint(
            "batch_id",
            "transaction_id",
            "owner_user_id",
            name="uq_disagreement_batch_txn_owner",
        ),
    )
    op.create_index(op.f("ix_model_disagreement_investigations_investigation_id"), "model_disagreement_investigations", ["investigation_id"], unique=True)
    op.create_index(op.f("ix_model_disagreement_investigations_transaction_id"), "model_disagreement_investigations", ["transaction_id"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_batch_id"), "model_disagreement_investigations", ["batch_id"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_owner_user_id"), "model_disagreement_investigations", ["owner_user_id"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_workspace_id"), "model_disagreement_investigations", ["workspace_id"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_visibility"), "model_disagreement_investigations", ["visibility"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_disagreement_category"), "model_disagreement_investigations", ["disagreement_category"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_investigation_priority"), "model_disagreement_investigations", ["investigation_priority"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_review_status"), "model_disagreement_investigations", ["review_status"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_reviewer_id"), "model_disagreement_investigations", ["reviewer_id"], unique=False)
    op.create_index(op.f("ix_model_disagreement_investigations_created_at"), "model_disagreement_investigations", ["created_at"], unique=False)

    op.create_table(
        "disagreement_investigation_history",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("investigation_id", sa.String(length=64), nullable=False),
        sa.Column("actor_user_id", sa.BigInteger(), nullable=True),
        sa.Column("actor_username", sa.String(length=64), nullable=True),
        sa.Column("action_type", sa.String(length=32), nullable=False),
        sa.Column("previous_status", sa.String(length=32), nullable=True),
        sa.Column("new_status", sa.String(length=32), nullable=True),
        sa.Column("previous_priority", sa.String(length=16), nullable=True),
        sa.Column("new_priority", sa.String(length=16), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["investigation_id"],
            ["model_disagreement_investigations.investigation_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["actor_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_disagreement_investigation_history_investigation_id"), "disagreement_investigation_history", ["investigation_id"], unique=False)
    op.create_index(op.f("ix_disagreement_investigation_history_created_at"), "disagreement_investigation_history", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_disagreement_investigation_history_created_at"), table_name="disagreement_investigation_history")
    op.drop_index(op.f("ix_disagreement_investigation_history_investigation_id"), table_name="disagreement_investigation_history")
    op.drop_table("disagreement_investigation_history")

    op.drop_index(op.f("ix_model_disagreement_investigations_created_at"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_reviewer_id"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_review_status"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_investigation_priority"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_disagreement_category"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_visibility"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_workspace_id"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_owner_user_id"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_batch_id"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_transaction_id"), table_name="model_disagreement_investigations")
    op.drop_index(op.f("ix_model_disagreement_investigations_investigation_id"), table_name="model_disagreement_investigations")
    op.drop_table("model_disagreement_investigations")
