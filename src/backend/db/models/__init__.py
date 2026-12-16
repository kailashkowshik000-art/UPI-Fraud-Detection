"""
db/models/__init__.py — Relational Models Export Module
======================================================
Exposes all ORM entity models for Alembic autogeneration and service imports.
"""

from src.backend.db.base import Base
from src.backend.db.models.transaction import TransactionModel
from src.backend.db.models.batch_run import BatchAnalysisRunModel
from src.backend.db.models.disagreement_investigation import (
    DisagreementAuditLogModel,
    ModelDisagreementInvestigationModel,
)
from src.backend.db.models.prediction import PredictionModel
from src.backend.db.models.fraud_alert import FraudAlertModel
from src.backend.db.models.model_registry import ModelRegistryModel
from src.backend.db.models.system_log import SystemLogModel
from src.backend.db.models.auth import (
    AccountRecoveryRequestModel,
    AccountRecoveryTokenModel,
    AuthAuditLogModel,
    EmailVerificationTokenModel,
    PasswordResetTokenModel,
    UserModel,
    UserSessionModel,
)

__all__ = [
    "Base",
    "TransactionModel",
    "BatchAnalysisRunModel",
    "ModelDisagreementInvestigationModel",
    "DisagreementAuditLogModel",
    "PredictionModel",
    "FraudAlertModel",
    "ModelRegistryModel",
    "SystemLogModel",
    "UserModel",
    "UserSessionModel",
    "PasswordResetTokenModel",
    "EmailVerificationTokenModel",
    "AccountRecoveryTokenModel",
    "AccountRecoveryRequestModel",
    "AuthAuditLogModel",
]
