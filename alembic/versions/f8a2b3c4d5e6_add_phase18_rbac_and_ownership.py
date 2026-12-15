"""add_phase18_rbac_and_ownership

Revision ID: f8a2b3c4d5e6
Revises: e7f9c2a4d1b3
Create Date: 2026-12-08 20:55:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "f8a2b3c4d5e6"
down_revision: Union[str, Sequence[str], None] = "e7f9c2a4d1b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(op.f("ix_users_role"), "users", ["role"], unique=False)
    op.create_check_constraint(
        "ck_users_role_valid",
        "users",
        "role IN ('admin', 'analyst', 'viewer')",
    )

    op.add_column("transactions", sa.Column("owner_user_id", sa.BigInteger(), nullable=True))
    op.create_index(op.f("ix_transactions_owner_user_id"), "transactions", ["owner_user_id"], unique=False)
    op.create_foreign_key(
        "fk_transactions_owner_user_id",
        "transactions",
        "users",
        ["owner_user_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.add_column("predictions", sa.Column("owner_user_id", sa.BigInteger(), nullable=True))
    op.create_index(op.f("ix_predictions_owner_user_id"), "predictions", ["owner_user_id"], unique=False)
    op.create_foreign_key(
        "fk_predictions_owner_user_id",
        "predictions",
        "users",
        ["owner_user_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.add_column("fraud_alerts", sa.Column("owner_user_id", sa.BigInteger(), nullable=True))
    op.create_index(op.f("ix_fraud_alerts_owner_user_id"), "fraud_alerts", ["owner_user_id"], unique=False)
    op.create_foreign_key(
        "fk_fraud_alerts_owner_user_id",
        "fraud_alerts",
        "users",
        ["owner_user_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint("fk_fraud_alerts_owner_user_id", "fraud_alerts", type_="foreignkey")
    op.drop_index(op.f("ix_fraud_alerts_owner_user_id"), table_name="fraud_alerts")
    op.drop_column("fraud_alerts", "owner_user_id")

    op.drop_constraint("fk_predictions_owner_user_id", "predictions", type_="foreignkey")
    op.drop_index(op.f("ix_predictions_owner_user_id"), table_name="predictions")
    op.drop_column("predictions", "owner_user_id")

    op.drop_constraint("fk_transactions_owner_user_id", "transactions", type_="foreignkey")
    op.drop_index(op.f("ix_transactions_owner_user_id"), table_name="transactions")
    op.drop_column("transactions", "owner_user_id")

    op.drop_constraint("ck_users_role_valid", "users", type_="check")
    op.drop_index(op.f("ix_users_role"), table_name="users")
