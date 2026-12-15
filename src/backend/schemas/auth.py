"""
schemas/auth.py — Authentication Request & Response Validation Schemas
======================================================================
Strictly validates registration, login, recovery, verification, and password updates.
Never exposes password hashes or raw session tokens in serialized responses.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.backend.core.security import (
    EMAIL_REGEX,
    USERNAME_REGEX,
    validate_password_strength,
)


def _normalize_email(val: str) -> str:
    cleaned = val.strip().lower()
    if not EMAIL_REGEX.match(cleaned):
        raise ValueError("Please provide a valid email address.")
    return cleaned


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., max_length=255)
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)
    accept_terms: bool = Field(...)

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 2:
            raise ValueError("Full name must contain at least 2 characters.")
        return cleaned

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _normalize_email(v)

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not USERNAME_REGEX.match(cleaned):
            raise ValueError(
                "Username must be 3–32 characters and contain only letters, numbers, underscores, hyphens, or dots."
            )
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        issues = validate_password_strength(v)
        if issues:
            raise ValueError(" ".join(issues))
        return v

    @field_validator("accept_terms")
    @classmethod
    def validate_terms(cls, v: bool) -> bool:
        if not v:
            raise ValueError("You must accept the Terms and Conditions to create an account.")
        return v

    @model_validator(mode="after")
    def validate_match(self) -> "RegisterRequest":
        if self.password != self.confirm_password:
            raise ValueError("Password and confirmation password do not match.")
        return self


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=2, max_length=255, description="Email address or username")
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = False

    @field_validator("identifier")
    @classmethod
    def validate_identifier(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned:
            raise ValueError("Email address or username is required.")
        return cleaned


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., max_length=255)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _normalize_email(v)


class ResetPasswordRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_new_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("token")
    @classmethod
    def validate_token(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Reset token is required.")
        return cleaned

    @field_validator("new_password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        issues = validate_password_strength(v)
        if issues:
            raise ValueError(" ".join(issues))
        return v

    @model_validator(mode="after")
    def validate_match(self) -> "ResetPasswordRequest":
        if self.new_password != self.confirm_new_password:
            raise ValueError("New password and confirmation do not match.")
        return self


class VerifyEmailRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=256)

    @field_validator("token")
    @classmethod
    def validate_token(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Verification token is required.")
        return cleaned


class ResendVerificationRequest(BaseModel):
    email: Optional[str] = Field(None, max_length=255)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _normalize_email(v)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_new_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        issues = validate_password_strength(v)
        if issues:
            raise ValueError(" ".join(issues))
        return v

    @model_validator(mode="after")
    def validate_passwords(self) -> "ChangePasswordRequest":
        if self.new_password != self.confirm_new_password:
            raise ValueError("New password and confirmation do not match.")
        if self.current_password == self.new_password:
            raise ValueError("New password must be different from your current password.")
        return self


class UserPublic(BaseModel):
    id: int
    full_name: str
    username: str
    email: str
    role: str = "analyst"
    is_active: bool
    is_verified: bool
    require_password_reset: bool = False
    created_at: datetime
    updated_at: datetime
    last_login_at: Optional[datetime] = None


class DevelopmentPreviewNotice(BaseModel):
    mode: str = "development_only_smtp_not_configured"
    message: str
    verification_token: Optional[str] = None
    verification_url: Optional[str] = None
    reset_token: Optional[str] = None
    reset_url: Optional[str] = None
    recovery_token: Optional[str] = None
    recovery_url: Optional[str] = None


class AuthActionResponse(BaseModel):
    success: bool = True
    message: str
    user: Optional[UserPublic] = None
    smtp_configured: bool = False
    development_preview: Optional[DevelopmentPreviewNotice] = None


class ResetTokenValidationResponse(BaseModel):
    valid: bool
    message: str


class RecoverUsernameRequest(BaseModel):
    email: str = Field(..., max_length=255)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _normalize_email(v)


class LockedRecoveryRequest(BaseModel):
    email: str = Field(..., max_length=255)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _normalize_email(v)


class LockedRecoveryConfirmRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=256)

    @field_validator("token")
    @classmethod
    def validate_token(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Recovery token is required.")
        return cleaned


class SuspiciousRecoveryRequest(BaseModel):
    email: str = Field(..., max_length=255)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _normalize_email(v)


class SuspiciousRecoveryConfirmRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=256)
    require_password_reset: bool = True

    @field_validator("token")
    @classmethod
    def validate_token(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Recovery token is required.")
        return cleaned


class LostEmailRecoveryRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    contact_email: Optional[str] = Field(None, max_length=255)
    explanation: str = Field(..., min_length=10, max_length=1500)

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not USERNAME_REGEX.match(cleaned):
            raise ValueError("Please provide a valid username (3–32 alphanumeric/._- characters).")
        return cleaned

    @field_validator("contact_email")
    @classmethod
    def validate_contact_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _normalize_email(v)

    @field_validator("explanation")
    @classmethod
    def validate_explanation(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 10:
            raise ValueError("Please provide at least 10 characters explaining your issue.")
        return cleaned


class ReactivationRecoveryRequest(BaseModel):
    identifier: str = Field(..., min_length=3, max_length=255)
    contact_email: Optional[str] = Field(None, max_length=255)
    explanation: str = Field(..., min_length=10, max_length=1500)

    @field_validator("identifier")
    @classmethod
    def validate_identifier(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned:
            raise ValueError("Email or username is required.")
        return cleaned

    @field_validator("contact_email")
    @classmethod
    def validate_contact_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _normalize_email(v)

    @field_validator("explanation")
    @classmethod
    def validate_explanation(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 10:
            raise ValueError("Please provide at least 10 characters explaining your reactivation request.")
        return cleaned


class AdminRecoveryDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    decision_notes: str = Field(..., min_length=5, max_length=1000)
    new_email: Optional[str] = Field(None, max_length=255)

    @field_validator("new_email")
    @classmethod
    def validate_new_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _normalize_email(v)


class RecoveryRequestItem(BaseModel):
    id: int
    user_id: Optional[int] = None
    submitted_identifier: str
    contact_email: Optional[str] = None
    request_type: str
    reason: str
    status: str
    reviewed_by_user_id: Optional[int] = None
    decision_notes: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    created_at: datetime


class RecoveryRequestListResponse(BaseModel):
    total: int
    items: List[RecoveryRequestItem]


class AuditLogItem(BaseModel):
    id: int
    user_id: Optional[int] = None
    actor_user_id: Optional[int] = None
    event_type: str
    outcome: str
    ip_address: Optional[str] = None
    details_json: Optional[Dict[str, Any]] = None
    created_at: datetime


class AuditLogListResponse(BaseModel):
    total: int
    items: List[AuditLogItem]


class AdminUserStatusUpdateRequest(BaseModel):
    is_active: bool
    reason: Optional[str] = Field(None, max_length=500)


class AdminUserRoleUpdateRequest(BaseModel):
    role: Literal["admin", "analyst", "viewer"]
    reason: Optional[str] = Field(None, max_length=500)


class AdminUserListResponse(BaseModel):
    total: int
    items: List[UserPublic]
