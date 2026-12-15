"""create_initial_database_tables

Revision ID: b4fa422d39da
Revises: 
Create Date: 2026-11-15 21:10:56.980674

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b4fa422d39da'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Create transactions table
    op.create_table(
        'transactions',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('transaction_id', sa.String(length=64), nullable=False),
        sa.Column('transaction_timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('transaction_amount', sa.Float(), nullable=False),
        sa.Column('sender_id', sa.String(length=64), nullable=True),
        sa.Column('receiver_id', sa.String(length=64), nullable=True),
        sa.Column('transaction_channel', sa.String(length=32), nullable=True),
        sa.Column('transaction_type', sa.String(length=32), nullable=True),
        sa.Column('sender_bank', sa.String(length=32), nullable=True),
        sa.Column('receiver_bank', sa.String(length=32), nullable=True),
        sa.Column('transaction_status', sa.String(length=32), nullable=False, server_default='COMPLETED'),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('CURRENT_TIMESTAMP')),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('transaction_id')
    )
    op.create_index('ix_transactions_transaction_id', 'transactions', ['transaction_id'])
    op.create_index('ix_transactions_transaction_timestamp', 'transactions', ['transaction_timestamp'])
    op.create_index('ix_transactions_sender_id', 'transactions', ['sender_id'])
    op.create_index('ix_transactions_receiver_id', 'transactions', ['receiver_id'])
    op.create_index('ix_transactions_created_at', 'transactions', ['created_at'])

    # 2. Create predictions table
    op.create_table(
        'predictions',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('transaction_id', sa.String(length=64), nullable=False),
        sa.Column('model_name', sa.String(length=64), nullable=False),
        sa.Column('model_configuration', sa.String(length=32), nullable=False),
        sa.Column('raw_model_score', sa.Float(), nullable=False),
        sa.Column('calibrated_probability', sa.Float(), nullable=False),
        sa.Column('decision_threshold', sa.Float(), nullable=False),
        sa.Column('predicted_class', sa.Integer(), nullable=False),
        sa.Column('risk_level', sa.String(length=16), nullable=False),
        sa.Column('prediction_timestamp', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('CURRENT_TIMESTAMP')),
        sa.Column('inference_duration_ms', sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(['transaction_id'], ['transactions.transaction_id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_predictions_transaction_id', 'predictions', ['transaction_id'])
    op.create_index('ix_predictions_predicted_class', 'predictions', ['predicted_class'])
    op.create_index('ix_predictions_risk_level', 'predictions', ['risk_level'])
    op.create_index('ix_predictions_prediction_timestamp', 'predictions', ['prediction_timestamp'])

    # 3. Create fraud_alerts table
    op.create_table(
        'fraud_alerts',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('prediction_id', sa.BigInteger(), nullable=False),
        sa.Column('transaction_id', sa.String(length=64), nullable=False),
        sa.Column('alert_level', sa.String(length=16), nullable=False),
        sa.Column('alert_status', sa.String(length=32), nullable=False, server_default='OPEN'),
        sa.Column('alert_description', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('CURRENT_TIMESTAMP')),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('CURRENT_TIMESTAMP')),
        sa.ForeignKeyConstraint(['prediction_id'], ['predictions.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['transaction_id'], ['transactions.transaction_id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_fraud_alerts_prediction_id', 'fraud_alerts', ['prediction_id'])
    op.create_index('ix_fraud_alerts_transaction_id', 'fraud_alerts', ['transaction_id'])
    op.create_index('ix_fraud_alerts_alert_level', 'fraud_alerts', ['alert_level'])
    op.create_index('ix_fraud_alerts_alert_status', 'fraud_alerts', ['alert_status'])
    op.create_index('ix_fraud_alerts_created_at', 'fraud_alerts', ['created_at'])

    # 4. Create model_registry table
    op.create_table(
        'model_registry',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('model_name', sa.String(length=64), nullable=False),
        sa.Column('model_type', sa.String(length=32), nullable=False),
        sa.Column('model_configuration', sa.String(length=32), nullable=False),
        sa.Column('feature_count', sa.Integer(), nullable=False),
        sa.Column('operating_threshold', sa.Float(), nullable=False),
        sa.Column('calibration_method', sa.String(length=64), nullable=False),
        sa.Column('is_active', sa.Boolean(), nullable=False, server_default=sa.text('true')),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('CURRENT_TIMESTAMP')),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('model_name')
    )

    # 5. Create system_logs table
    op.create_table(
        'system_logs',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('event_type', sa.String(length=64), nullable=False),
        sa.Column('event_description', sa.Text(), nullable=False),
        sa.Column('severity', sa.String(length=16), nullable=False, server_default='INFO'),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('CURRENT_TIMESTAMP')),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_system_logs_event_type', 'system_logs', ['event_type'])
    op.create_index('ix_system_logs_severity', 'system_logs', ['severity'])
    op.create_index('ix_system_logs_created_at', 'system_logs', ['created_at'])


def downgrade() -> None:
    op.drop_table('system_logs')
    op.drop_table('model_registry')
    op.drop_table('fraud_alerts')
    op.drop_table('predictions')
    op.drop_table('transactions')
