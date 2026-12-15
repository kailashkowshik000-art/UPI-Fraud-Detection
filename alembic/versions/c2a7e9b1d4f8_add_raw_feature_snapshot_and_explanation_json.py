"""add_raw_feature_snapshot_and_explanation_json

Revision ID: c2a7e9b1d4f8
Revises: b4fa422d39da
Create Date: 2026-12-07 21:22:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "c2a7e9b1d4f8"
down_revision: Union[str, Sequence[str], None] = "b4fa422d39da"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("transactions", sa.Column("raw_feature_snapshot", sa.JSON(), nullable=True))
    op.add_column("predictions", sa.Column("explanation_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "explanation_json")
    op.drop_column("transactions", "raw_feature_snapshot")
