"""
services/recovery_service.py — Phase 17 Account Recovery, Audit & Admin Review
=============================================================================
Handles:
  - Username recovery via verified email (never reveals usernames in HTTP response)
  - Locked account recovery with single-use expiring ownership verification tokens
  - Lost email access manual recovery requests (never auto-mutates email)
  - Disabled account reactivation requests (requires administrator approval)
  - Suspicious account access recovery & active session revocation
  - Protected administrator review queue & audit log queries
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.core.logging_config import logger
from src.backend.core.security import generate_opaque_token, hash_token
from src.backend.db.models.auth import (
    AccountRecoveryRequestModel,
    AccountRecoveryTokenModel,
    AuthAuditLogModel,
    EmailVerificationTokenModel,
    PasswordResetTokenModel,
    UserModel,
    UserSessionModel,
)
from src.backend.schemas.auth import (
    AdminRecoveryDecisionRequest,
    AuditLogItem,
    AuditLogListResponse,
    AuthActionResponse,
    LockedRecoveryConfirmRequest,
    LockedRecoveryRequest,
    LostEmailRecoveryRequest,
    ReactivationRecoveryRequest,
    RecoverUsernameRequest,
    RecoveryRequestItem,
    RecoveryRequestListResponse,
    SuspiciousRecoveryConfirmRequest,
    SuspiciousRecoveryRequest,
)
from src.backend.services.auth_service import (
    _to_utc,
    _user_to_public,
    rate_limiter,
    record_auth_audit,
)
from src.backend.services.email_service import email_delivery_service


class AccountRecoveryService:
    """Implements Phase 17 account recovery, suspicious-access response, and admin review."""

    def recover_username(
        self,
        db: Session,
        payload: RecoverUsernameRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="recover_username",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )

        user = (
            db.query(UserModel)
            .filter(func.lower(UserModel.email) == payload.email.lower())
            .first()
        )
        dev_preview = None

        if user and user.is_active and user.is_verified:
            dev_preview = email_delivery_service.send_username_recovery_email(
                to_email=user.email,
                full_name=user.full_name,
                username=user.username,
            )
            record_auth_audit(
                db,
                event_type="USERNAME_RECOVERY_SENT",
                outcome="SUCCESS",
                user_id=user.id,
                ip_address=client_ip,
            )
            db.commit()
            logger.info(f"Username recovery processed (user_id={user.id}).")
        else:
            record_auth_audit(
                db,
                event_type="USERNAME_RECOVERY_IGNORED",
                outcome="DENIED",
                user_id=user.id if user else None,
                ip_address=client_ip,
            )
            db.commit()

        return AuthActionResponse(
            success=True,
            message=(
                "If a verified account matches that email address, your username has been sent to your registered email."
            ),
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def _issue_recovery_token(
        self,
        db: Session,
        user: UserModel,
        purpose: str,
        client_ip: str,
    ):
        now = datetime.now(timezone.utc)
        db.query(AccountRecoveryTokenModel).filter(
            AccountRecoveryTokenModel.user_id == user.id,
            AccountRecoveryTokenModel.purpose == purpose,
            AccountRecoveryTokenModel.used_at.is_(None),
        ).update({"used_at": now})

        raw_token = generate_opaque_token(32)
        row = AccountRecoveryTokenModel(
            user_id=user.id,
            purpose=purpose,
            token_hash=hash_token(raw_token),
            expires_at=now + timedelta(minutes=settings.ACCOUNT_RECOVERY_TOKEN_EXPIRE_MINUTES),
            used_at=None,
            created_at=now,
        )
        db.add(row)
        record_auth_audit(
            db,
            event_type=f"{purpose}_REQUESTED",
            outcome="SUCCESS",
            user_id=user.id,
            ip_address=client_ip,
        )
        db.commit()

        return email_delivery_service.send_account_recovery_email(
            to_email=user.email,
            full_name=user.full_name,
            purpose=purpose,
            raw_token=raw_token,
        )

    def request_locked_recovery(
        self,
        db: Session,
        payload: LockedRecoveryRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="locked_recovery",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )

        user = (
            db.query(UserModel)
            .filter(func.lower(UserModel.email) == payload.email.lower())
            .first()
        )
        dev_preview = None
        now = datetime.now(timezone.utc)

        locked_until = _to_utc(user.locked_until) if user else None
        if user and user.is_active and locked_until and locked_until > now:
            dev_preview = self._issue_recovery_token(
                db=db,
                user=user,
                purpose="LOCKED_UNLOCK",
                client_ip=client_ip,
            )

        return AuthActionResponse(
            success=True,
            message=(
                "If that email belongs to a temporarily locked account, ownership verification steps have been sent."
            ),
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def confirm_locked_recovery(
        self,
        db: Session,
        payload: LockedRecoveryConfirmRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="confirm_locked_recovery",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )
        now = datetime.now(timezone.utc)
        tok = (
            db.query(AccountRecoveryTokenModel)
            .filter(
                AccountRecoveryTokenModel.token_hash == hash_token(payload.token),
                AccountRecoveryTokenModel.purpose == "LOCKED_UNLOCK",
            )
            .first()
        )
        if not tok or tok.used_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This unlock token is invalid or has already been used.",
            )
        exp = _to_utc(tok.expires_at)
        if exp is None or exp <= now:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This unlock token has expired. Please request a new recovery email.",
            )

        user = db.query(UserModel).filter(UserModel.id == tok.user_id).first()
        if not user or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to unlock this account.",
            )

        user.failed_login_attempts = 0
        user.locked_until = None
        user.updated_at = now
        tok.used_at = now
        record_auth_audit(
            db,
            event_type="LOCKED_ACCOUNT_UNLOCKED",
            outcome="SUCCESS",
            user_id=user.id,
            actor_user_id=user.id,
            ip_address=client_ip,
        )
        db.commit()

        email_delivery_service.send_security_notification_email(
            to_email=user.email,
            full_name=user.full_name,
            subject="Your account lock was cleared",
            headline="Account Unlocked After Verification",
            message_body="Your temporary account lockout has been cleared after email ownership verification.",
        )

        return AuthActionResponse(
            success=True,
            message="Account ownership verified and temporary lockout cleared. You can now sign in.",
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def request_suspicious_recovery(
        self,
        db: Session,
        payload: SuspiciousRecoveryRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="suspicious_recovery",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )

        user = (
            db.query(UserModel)
            .filter(func.lower(UserModel.email) == payload.email.lower())
            .first()
        )
        dev_preview = None
        if user and user.is_active:
            dev_preview = self._issue_recovery_token(
                db=db,
                user=user,
                purpose="SUSPICIOUS_REVOKE",
                client_ip=client_ip,
            )

        return AuthActionResponse(
            success=True,
            message=(
                "If an account matches that email, suspicious-access verification instructions have been sent."
            ),
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def confirm_suspicious_recovery(
        self,
        db: Session,
        payload: SuspiciousRecoveryConfirmRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="confirm_suspicious_recovery",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )
        now = datetime.now(timezone.utc)
        tok = (
            db.query(AccountRecoveryTokenModel)
            .filter(
                AccountRecoveryTokenModel.token_hash == hash_token(payload.token),
                AccountRecoveryTokenModel.purpose == "SUSPICIOUS_REVOKE",
            )
            .first()
        )
        if not tok or tok.used_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This security recovery token is invalid or has already been used.",
            )
        exp = _to_utc(tok.expires_at)
        if exp is None or exp <= now:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This security recovery token has expired. Please request a new one.",
            )

        user = db.query(UserModel).filter(UserModel.id == tok.user_id).first()
        if not user or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to process security recovery for this account.",
            )

        tok.used_at = now
        revoked_count = (
            db.query(UserSessionModel)
            .filter(UserSessionModel.user_id == user.id, UserSessionModel.revoked_at.is_(None))
            .update({"revoked_at": now})
        )

        dev_preview = None
        if payload.require_password_reset:
            user.require_password_reset = True
            db.query(PasswordResetTokenModel).filter(
                PasswordResetTokenModel.user_id == user.id,
                PasswordResetTokenModel.used_at.is_(None),
            ).update({"used_at": now})
            raw_reset = generate_opaque_token(32)
            db.add(
                PasswordResetTokenModel(
                    user_id=user.id,
                    token_hash=hash_token(raw_reset),
                    expires_at=now + timedelta(minutes=settings.PASSWORD_RESET_EXPIRE_MINUTES),
                    used_at=None,
                    created_at=now,
                )
            )
            dev_preview = email_delivery_service.send_password_reset_email(
                to_email=user.email,
                full_name=user.full_name,
                raw_token=raw_reset,
            )

        user.updated_at = now
        record_auth_audit(
            db,
            event_type="SUSPICIOUS_ACCESS_SESSIONS_REVOKED",
            outcome="SUCCESS",
            user_id=user.id,
            actor_user_id=user.id,
            ip_address=client_ip,
            details={
                "revoked_sessions": int(revoked_count),
                "require_password_reset": payload.require_password_reset,
            },
        )
        db.commit()

        email_delivery_service.send_security_notification_email(
            to_email=user.email,
            full_name=user.full_name,
            subject="All active sessions were revoked",
            headline="Security Lockdown Completed",
            message_body=(
                f"{int(revoked_count)} active session(s) were revoked after a suspicious-access report. "
                + (
                    "A password reset is required before signing in again."
                    if payload.require_password_reset
                    else ""
                )
            ),
        )

        return AuthActionResponse(
            success=True,
            message=(
                f"Revoked {int(revoked_count)} active session(s). "
                + (
                    "You must complete a password reset before signing in again."
                    if payload.require_password_reset
                    else "Please monitor your account activity closely."
                )
            ),
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def revoke_authenticated_sessions(
        self,
        db: Session,
        user: UserModel,
        client_ip: str,
    ) -> AuthActionResponse:
        now = datetime.now(timezone.utc)
        revoked_count = (
            db.query(UserSessionModel)
            .filter(UserSessionModel.user_id == user.id, UserSessionModel.revoked_at.is_(None))
            .update({"revoked_at": now})
        )
        record_auth_audit(
            db,
            event_type="USER_REVOKED_ALL_SESSIONS",
            outcome="SUCCESS",
            user_id=user.id,
            actor_user_id=user.id,
            ip_address=client_ip,
            details={"revoked_sessions": int(revoked_count)},
        )
        db.commit()

        email_delivery_service.send_security_notification_email(
            to_email=user.email,
            full_name=user.full_name,
            subject="All active sessions were signed out",
            headline="Active Sessions Revoked",
            message_body=f"All {int(revoked_count)} active sessions on your account were signed out.",
        )

        return AuthActionResponse(
            success=True,
            message=f"All active sessions ({int(revoked_count)}) have been revoked. Please sign in again.",
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def submit_lost_email_request(
        self,
        db: Session,
        payload: LostEmailRecoveryRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="lost_email_request",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )

        user = (
            db.query(UserModel)
            .filter(func.lower(UserModel.username) == payload.username.lower())
            .first()
        )
        now = datetime.now(timezone.utc)
        req_row = AccountRecoveryRequestModel(
            user_id=user.id if user else None,
            submitted_identifier=payload.username,
            contact_email=payload.contact_email,
            request_type="LOST_EMAIL",
            reason=payload.explanation,
            status="PENDING",
            created_at=now,
        )
        db.add(req_row)
        db.flush()

        record_auth_audit(
            db,
            event_type="LOST_EMAIL_RECOVERY_REQUESTED",
            outcome="SUCCESS",
            user_id=user.id if user else None,
            ip_address=client_ip,
            details={"request_id": req_row.id},
        )
        db.commit()

        return AuthActionResponse(
            success=True,
            message=(
                f"Your recovery request (Ref #{req_row.id}) has been logged for manual administrator verification. "
                "Your registered email will never be changed automatically without review."
            ),
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def submit_reactivation_request(
        self,
        db: Session,
        payload: ReactivationRecoveryRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="reactivation_request",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )

        user = (
            db.query(UserModel)
            .filter(
                (func.lower(UserModel.email) == payload.identifier)
                | (func.lower(UserModel.username) == payload.identifier)
            )
            .first()
        )
        now = datetime.now(timezone.utc)
        req_row = AccountRecoveryRequestModel(
            user_id=user.id if user else None,
            submitted_identifier=payload.identifier,
            contact_email=payload.contact_email,
            request_type="REACTIVATION",
            reason=payload.explanation,
            status="PENDING",
            created_at=now,
        )
        db.add(req_row)
        db.flush()

        record_auth_audit(
            db,
            event_type="ACCOUNT_REACTIVATION_REQUESTED",
            outcome="SUCCESS",
            user_id=user.id if user else None,
            ip_address=client_ip,
            details={"request_id": req_row.id},
        )
        db.commit()

        return AuthActionResponse(
            success=True,
            message=(
                f"Your reactivation request (Ref #{req_row.id}) has been submitted for administrator approval."
            ),
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def list_user_recovery_requests(
        self,
        db: Session,
        user: UserModel,
    ) -> RecoveryRequestListResponse:
        rows = (
            db.query(AccountRecoveryRequestModel)
            .filter(AccountRecoveryRequestModel.user_id == user.id)
            .order_by(AccountRecoveryRequestModel.id.desc())
            .limit(50)
            .all()
        )
        return RecoveryRequestListResponse(
            total=len(rows),
            items=[
                RecoveryRequestItem(
                    id=r.id,
                    user_id=r.user_id,
                    submitted_identifier=r.submitted_identifier,
                    contact_email=r.contact_email,
                    request_type=r.request_type,
                    reason=r.reason,
                    status=r.status,
                    reviewed_by_user_id=r.reviewed_by_user_id,
                    decision_notes=r.decision_notes,
                    reviewed_at=r.reviewed_at,
                    created_at=r.created_at,
                )
                for r in rows
            ],
        )

    def list_recovery_requests(
        self,
        db: Session,
        status_filter: Optional[str] = None,
        request_type: Optional[str] = None,
    ) -> RecoveryRequestListResponse:
        query = db.query(AccountRecoveryRequestModel)
        if status_filter:
            query = query.filter(AccountRecoveryRequestModel.status == status_filter.upper())
        if request_type:
            query = query.filter(AccountRecoveryRequestModel.request_type == request_type.upper())

        total = query.count()
        rows = query.order_by(AccountRecoveryRequestModel.id.desc()).limit(100).all()
        return RecoveryRequestListResponse(
            total=total,
            items=[
                RecoveryRequestItem(
                    id=r.id,
                    user_id=r.user_id,
                    submitted_identifier=r.submitted_identifier,
                    contact_email=r.contact_email,
                    request_type=r.request_type,
                    reason=r.reason,
                    status=r.status,
                    reviewed_by_user_id=r.reviewed_by_user_id,
                    decision_notes=r.decision_notes,
                    reviewed_at=r.reviewed_at,
                    created_at=r.created_at,
                )
                for r in rows
            ],
        )

    def decide_recovery_request(
        self,
        db: Session,
        request_id: int,
        admin_user: UserModel,
        payload: AdminRecoveryDecisionRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        req_row = (
            db.query(AccountRecoveryRequestModel)
            .filter(AccountRecoveryRequestModel.id == request_id)
            .first()
        )
        if not req_row:
            raise HTTPException(status_code=404, detail=f"Recovery request #{request_id} not found.")
        if req_row.status != "PENDING":
            raise HTTPException(
                status_code=409,
                detail=f"Recovery request #{request_id} has already been reviewed ({req_row.status}).",
            )

        now = datetime.now(timezone.utc)
        target_user: Optional[UserModel] = None
        if req_row.user_id is not None:
            target_user = db.query(UserModel).filter(UserModel.id == req_row.user_id).first()

        dev_preview = None
        if payload.decision == "APPROVED":
            if not target_user:
                raise HTTPException(
                    status_code=400,
                    detail="Cannot approve request because no matching account exists.",
                )

            if req_row.request_type == "LOST_EMAIL":
                if not payload.new_email:
                    raise HTTPException(
                        status_code=422,
                        detail="A verified new_email address is required when approving a Lost Email request.",
                    )
                email_taken = (
                    db.query(UserModel)
                    .filter(
                        func.lower(UserModel.email) == payload.new_email.lower(),
                        UserModel.id != target_user.id,
                    )
                    .first()
                )
                if email_taken:
                    raise HTTPException(status_code=409, detail="That new email address is already registered.")

                target_user.email = payload.new_email.lower()
                target_user.is_verified = False
                target_user.require_password_reset = True
                target_user.updated_at = now
                db.query(UserSessionModel).filter(
                    UserSessionModel.user_id == target_user.id,
                    UserSessionModel.revoked_at.is_(None),
                ).update({"revoked_at": now})

                raw_ver = generate_opaque_token(32)
                db.add(
                    EmailVerificationTokenModel(
                        user_id=target_user.id,
                        token_hash=hash_token(raw_ver),
                        expires_at=now + timedelta(hours=settings.EMAIL_VERIFICATION_EXPIRE_HOURS),
                        used_at=None,
                        created_at=now,
                    )
                )
                dev_preview = email_delivery_service.send_verification_email(
                    to_email=target_user.email,
                    full_name=target_user.full_name,
                    raw_token=raw_ver,
                )

            elif req_row.request_type == "REACTIVATION":
                target_user.is_active = True
                target_user.failed_login_attempts = 0
                target_user.locked_until = None
                target_user.updated_at = now
                email_delivery_service.send_security_notification_email(
                    to_email=target_user.email,
                    full_name=target_user.full_name,
                    subject="Your account has been reactivated",
                    headline="Account Reactivated",
                    message_body="Your UPI Fraud Intelligence account reactivation request was approved by an administrator.",
                )

        req_row.status = payload.decision
        req_row.reviewed_by_user_id = admin_user.id
        req_row.decision_notes = payload.decision_notes
        req_row.reviewed_at = now

        record_auth_audit(
            db,
            event_type=f"ADMIN_RECOVERY_{payload.decision}",
            outcome="SUCCESS",
            user_id=target_user.id if target_user else None,
            actor_user_id=admin_user.id,
            ip_address=client_ip,
            details={"request_id": req_row.id, "request_type": req_row.request_type},
        )
        db.commit()

        return AuthActionResponse(
            success=True,
            message=f"Recovery request #{req_row.id} marked {payload.decision}.",
            user=_user_to_public(target_user) if target_user else None,
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def list_audit_logs(self, db: Session, limit: int = 50) -> AuditLogListResponse:
        rows = (
            db.query(AuthAuditLogModel)
            .order_by(AuthAuditLogModel.id.desc())
            .limit(min(max(limit, 1), 200))
            .all()
        )
        return AuditLogListResponse(
            total=db.query(AuthAuditLogModel).count(),
            items=[
                AuditLogItem(
                    id=r.id,
                    user_id=r.user_id,
                    actor_user_id=r.actor_user_id,
                    event_type=r.event_type,
                    outcome=r.outcome,
                    ip_address=r.ip_address,
                    details_json=r.details_json,
                    created_at=r.created_at,
                )
                for r in rows
            ],
        )


recovery_service = AccountRecoveryService()
