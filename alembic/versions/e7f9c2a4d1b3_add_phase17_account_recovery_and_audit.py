"""add_phase17_account_recovery_and_audit

Revision ID: e7f9c2a4d1b3
Revises: d4e8a1c3b7f2
Create Date: 2026-12-08 17:16:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "e7f9c2a4d1b3"
down_revision: Union[str, Sequence[str], None] = "d4e8a1c3b7f2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("role", sa.String(length=32), server_default=sa.text("'analyst'"), nullable=False),
    )
    op.add_column(
        "users",
        sa.Column("require_password_reset", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )

    op.create_table(
        "account_recovery_tokens",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("purpose", sa.String(length=32), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_account_recovery_tokens_expires_at"), "account_recovery_tokens", ["expires_at"], unique=False)
    op.create_index(op.f("ix_account_recovery_tokens_purpose"), "account_recovery_tokens", ["purpose"], unique=False)
    op.create_index(op.f("ix_account_recovery_tokens_token_hash"), "account_recovery_tokens", ["token_hash"], unique=True)
    op.create_index(op.f("ix_account_recovery_tokens_user_id"), "account_recovery_tokens", ["user_id"], unique=False)

    op.create_table(
        "account_recovery_requests",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=True),
        sa.Column("submitted_identifier", sa.String(length=255), nullable=False),
        sa.Column("contact_email", sa.String(length=255), nullable=True),
        sa.Column("request_type", sa.String(length=40), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=24), server_default=sa.text("'PENDING'"), nullable=False),
        sa.Column("reviewed_by_user_id", sa.BigInteger(), nullable=True),
        sa.Column("decision_notes", sa.Text(), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["reviewed_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_account_recovery_requests_request_type"), "account_recovery_requests", ["request_type"], unique=False)
    op.create_index(op.f("ix_account_recovery_requests_status"), "account_recovery_requests", ["status"], unique=False)
    op.create_index(op.f("ix_account_recovery_requests_user_id"), "account_recovery_requests", ["user_id"], unique=False)

    op.create_table(
        "auth_audit_logs",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=True),
        sa.Column("actor_user_id", sa.BigInteger(), nullable=True),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("outcome", sa.String(length=24), nullable=False),
        sa.Column("ip_address", sa.String(length=64), nullable=True),
        sa.Column("details_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["actor_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_auth_audit_logs_actor_user_id"), "auth_audit_logs", ["actor_user_id"], unique=False)
    op.create_index(op.f("ix_auth_audit_logs_created_at"), "auth_audit_logs", ["created_at"], unique=False)
    op.create_index(op.f("ix_auth_audit_logs_event_type"), "auth_audit_logs", ["event_type"], unique=False)
    op.create_index(op.f("ix_auth_audit_logs_user_id"), "auth_audit_logs", ["user_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_auth_audit_logs_user_id"), table_name="auth_audit_logs")
    op.drop_index(op.f("ix_auth_audit_logs_event_type"), table_name="auth_audit_logs")
    op.drop_index(op.f("ix_auth_audit_logs_created_at"), table_name="auth_audit_logs")
    op.drop_index(op.f("ix_auth_audit_logs_actor_user_id"), table_name="auth_audit_logs")
    op.drop_table("auth_audit_logs")

    op.drop_index(op.f("ix_account_recovery_requests_user_id"), table_name="account_recovery_requests")
    op.drop_index(op.f("ix_account_recovery_requests_status"), table_name="account_recovery_requests")
    op.drop_index(op.f("ix_account_recovery_requests_request_type"), table_name="account_recovery_requests")
    op.drop_table("account_recovery_requests")

    op.drop_index(op.f("ix_account_recovery_tokens_user_id"), table_name="account_recovery_tokens")
    op.drop_index(op.f("ix_account_recovery_tokens_token_hash"), table_name="account_recovery_tokens")
    op.drop_index(op.f("ix_account_recovery_tokens_purpose"), table_name="account_recovery_tokens")
    op.drop_index(op.f("ix_account_recovery_tokens_expires_at"), table_name="account_recovery_tokens")
    op.drop_table("account_recovery_tokens")

    op.drop_column("users", "require_password_reset")
    op.drop_column("users", "role")
