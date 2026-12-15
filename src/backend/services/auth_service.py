"""
services/auth_service.py — PostgreSQL Authentication, Sessions, Lockout & Recovery
==================================================================================
Implements Argon2id password verification, server-managed stateful sessions,
account lockout, sliding-window rate limiting, email verification, and password
recovery with single-use expiring tokens.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Deque, Dict, Optional, Tuple

from fastapi import HTTPException, Response, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.core.logging_config import logger
from src.backend.core.security import (
    generate_opaque_token,
    hash_password,
    hash_token,
    needs_password_rehash,
    verify_password,
)
from src.backend.db.models.auth import (
    AuthAuditLogModel,
    EmailVerificationTokenModel,
    PasswordResetTokenModel,
    UserModel,
    UserSessionModel,
)
from src.backend.schemas.auth import (
    AuthActionResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    RegisterRequest,
    ResendVerificationRequest,
    ResetPasswordRequest,
    ResetTokenValidationResponse,
    UserPublic,
    VerifyEmailRequest,
)
from src.backend.services.email_service import email_delivery_service


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by (scope, client_ip)."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._buckets: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)

    def check(self, scope: str, client_key: str, max_requests: int, window_seconds: int) -> None:
        now_ts = datetime.now(timezone.utc).timestamp()
        cutoff = now_ts - window_seconds
        bucket_key = (scope, client_key or "unknown")

        with self._lock:
            if len(self._buckets) > 2000:
                stale_keys = [
                    k for k, q in self._buckets.items() if not q or q[-1] < cutoff
                ]
                for k in stale_keys:
                    del self._buckets[k]
            dq = self._buckets[bucket_key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= max_requests:
                retry_after = max(1, int(dq[0] + window_seconds - now_ts))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        f"Too many attempts. Please wait {retry_after} seconds before trying again."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )
            dq.append(now_ts)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def record_auth_audit(
    db: Session,
    event_type: str,
    outcome: str,
    user_id: Optional[int] = None,
    actor_user_id: Optional[int] = None,
    ip_address: Optional[str] = None,
    details: Optional[Dict[str, object]] = None,
) -> None:
    db.add(
        AuthAuditLogModel(
            user_id=user_id,
            actor_user_id=actor_user_id,
            event_type=event_type,
            outcome=outcome,
            ip_address=(ip_address or "")[:64] if ip_address else None,
            details_json=details,
        )
    )


def _user_to_public(user: UserModel) -> UserPublic:
    return UserPublic(
        id=user.id,
        full_name=user.full_name,
        username=user.username,
        email=user.email,
        role=user.role,
        is_active=user.is_active,
        is_verified=user.is_verified,
        require_password_reset=user.require_password_reset,
        created_at=user.created_at,
        updated_at=user.updated_at,
        last_login_at=user.last_login_at,
    )


def set_auth_cookies(
    response: Response,
    session_token: str,
    csrf_token: str,
    remember_me: bool,
) -> None:
    max_age = settings.SESSION_REMEMBER_DAYS * 86400 if remember_me else None
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        samesite="lax",
        secure=settings.AUTH_COOKIE_SECURE,
        path="/",
        max_age=max_age,
    )
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        samesite="lax",
        secure=settings.AUTH_COOKIE_SECURE,
        path="/",
        max_age=max_age,
    )


def clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(
        key=settings.SESSION_COOKIE_NAME,
        path="/",
        samesite="lax",
        secure=settings.AUTH_COOKIE_SECURE,
    )
    response.delete_cookie(
        key=settings.CSRF_COOKIE_NAME,
        path="/",
        samesite="lax",
        secure=settings.AUTH_COOKIE_SECURE,
    )


class AuthService:
    """Core authentication business logic backed by PostgreSQL."""

    def register(
        self,
        db: Session,
        payload: RegisterRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="register",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )

        existing_email = (
            db.query(UserModel)
            .filter(func.lower(UserModel.email) == payload.email.lower())
            .first()
        )
        if existing_email:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email address already exists.",
            )

        existing_username = (
            db.query(UserModel)
            .filter(func.lower(UserModel.username) == payload.username.lower())
            .first()
        )
        if existing_username:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This username is already taken. Please choose another.",
            )

        now = datetime.now(timezone.utc)
        user = UserModel(
            full_name=payload.full_name,
            username=payload.username,
            email=payload.email,
            password_hash=hash_password(payload.password),
            role="analyst",
            is_active=True,
            is_verified=False,
            failed_login_attempts=0,
            locked_until=None,
            created_at=now,
            updated_at=now,
        )
        db.add(user)
        db.flush()

        record_auth_audit(
            db,
            event_type="USER_REGISTERED",
            outcome="SUCCESS",
            user_id=user.id,
            actor_user_id=user.id,
            ip_address=client_ip,
            details={"role": "analyst"},
        )

        raw_verify_token = generate_opaque_token(32)
        ver_row = EmailVerificationTokenModel(
            user_id=user.id,
            token_hash=hash_token(raw_verify_token),
            expires_at=now + timedelta(hours=settings.EMAIL_VERIFICATION_EXPIRE_HOURS),
            used_at=None,
            created_at=now,
        )
        db.add(ver_row)
        db.commit()
        db.refresh(user)

        dev_preview = email_delivery_service.send_verification_email(
            to_email=user.email,
            full_name=user.full_name,
            raw_token=raw_verify_token,
        )

        logger.info(f"New user registered cleanly (user_id={user.id}).")
        return AuthActionResponse(
            success=True,
            message="Account created successfully. Please verify your email address.",
            user=_user_to_public(user),
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def login(
        self,
        db: Session,
        response: Response,
        payload: LoginRequest,
        client_ip: str,
        user_agent: Optional[str],
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="login",
            client_key=client_ip,
            max_requests=settings.AUTH_LOGIN_RATE_LIMIT_MAX,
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

        if not user:
            record_auth_audit(
                db,
                "LOGIN_FAILED",
                "DENIED",
                user_id=None,
                ip_address=client_ip,
                details={"reason": "invalid_credentials"},
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email/username or password.",
            )

        if not user.is_active:
            record_auth_audit(db, "LOGIN_BLOCKED_DISABLED", "DENIED", user_id=user.id, ip_address=client_ip)
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This account is currently disabled. Submit a reactivation request through Account Recovery.",
            )

        if user.require_password_reset:
            record_auth_audit(db, "LOGIN_BLOCKED_RESET_REQUIRED", "DENIED", user_id=user.id, ip_address=client_ip)
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="A password reset is required before signing in again. Please use Forgot Password or Account Recovery.",
            )

        locked_until = _to_utc(user.locked_until)
        if locked_until and locked_until > now:
            remaining_min = max(1, int((locked_until - now).total_seconds() // 60) + 1)
            record_auth_audit(db, "LOGIN_BLOCKED_LOCKED", "DENIED", user_id=user.id, ip_address=client_ip)
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail=(
                    f"Account temporarily locked due to repeated failed login attempts. "
                    f"Please try again in {remaining_min} minute(s) or recover via Account Recovery."
                ),
            )

        if not verify_password(payload.password, user.password_hash):
            user.failed_login_attempts += 1
            if user.failed_login_attempts >= settings.MAX_FAILED_LOGIN_ATTEMPTS:
                user.locked_until = now + timedelta(minutes=settings.ACCOUNT_LOCKOUT_MINUTES)
                record_auth_audit(
                    db,
                    "ACCOUNT_LOCKED",
                    "DENIED",
                    user_id=user.id,
                    ip_address=client_ip,
                    details={"failed_attempts": user.failed_login_attempts},
                )
                db.commit()
                logger.warning(f"Account locked after failed attempts (user_id={user.id}).")
                raise HTTPException(
                    status_code=status.HTTP_423_LOCKED,
                    detail=(
                        f"Account temporarily locked for {settings.ACCOUNT_LOCKOUT_MINUTES} minutes "
                        f"after repeated failed sign-in attempts."
                    ),
                )
            record_auth_audit(
                db,
                "LOGIN_FAILED",
                "DENIED",
                user_id=user.id,
                ip_address=client_ip,
                details={"reason": "invalid_credentials"},
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email/username or password.",
            )

        # Successful credential check: reset lockout counters and upgrade hash if needed
        user.failed_login_attempts = 0
        user.locked_until = None
        user.last_login_at = now
        if needs_password_rehash(user.password_hash):
            user.password_hash = hash_password(payload.password)

        raw_session_token = generate_opaque_token(32)
        raw_csrf_token = generate_opaque_token(24)
        ttl = (
            timedelta(days=settings.SESSION_REMEMBER_DAYS)
            if payload.remember_me
            else timedelta(hours=settings.SESSION_TTL_HOURS)
        )

        session_row = UserSessionModel(
            user_id=user.id,
            token_hash=hash_token(raw_session_token),
            csrf_token_hash=hash_token(raw_csrf_token),
            remember_me=payload.remember_me,
            expires_at=now + ttl,
            revoked_at=None,
            ip_address=(client_ip or "")[:64],
            user_agent=(user_agent or "")[:255],
            created_at=now,
            last_seen_at=now,
        )
        db.add(session_row)
        db.commit()
        db.refresh(user)

        set_auth_cookies(
            response=response,
            session_token=raw_session_token,
            csrf_token=raw_csrf_token,
            remember_me=payload.remember_me,
        )

        logger.info(f"User authenticated cleanly (user_id={user.id}).")
        return AuthActionResponse(
            success=True,
            message="Signed in successfully.",
            user=_user_to_public(user),
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def logout(
        self,
        db: Session,
        response: Response,
        raw_session_token: Optional[str],
    ) -> AuthActionResponse:
        now = datetime.now(timezone.utc)
        if raw_session_token:
            sess = (
                db.query(UserSessionModel)
                .filter(
                    UserSessionModel.token_hash == hash_token(raw_session_token),
                    UserSessionModel.revoked_at.is_(None),
                )
                .first()
            )
            if sess:
                sess.revoked_at = now
                db.commit()

        clear_auth_cookies(response)
        return AuthActionResponse(
            success=True,
            message="Signed out successfully.",
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def forgot_password(
        self,
        db: Session,
        payload: ForgotPasswordRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="forgot_password",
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

        if user and user.is_active:
            # Invalidate any older unused reset tokens for this user
            db.query(PasswordResetTokenModel).filter(
                PasswordResetTokenModel.user_id == user.id,
                PasswordResetTokenModel.used_at.is_(None),
            ).update({"used_at": now})

            raw_reset_token = generate_opaque_token(32)
            reset_row = PasswordResetTokenModel(
                user_id=user.id,
                token_hash=hash_token(raw_reset_token),
                expires_at=now + timedelta(minutes=settings.PASSWORD_RESET_EXPIRE_MINUTES),
                used_at=None,
                created_at=now,
            )
            db.add(reset_row)
            db.commit()

            dev_preview = email_delivery_service.send_password_reset_email(
                to_email=user.email,
                full_name=user.full_name,
                raw_token=raw_reset_token,
            )
            logger.info(f"Password reset token issued (user_id={user.id}).")

        return AuthActionResponse(
            success=True,
            message=(
                "If an account matches that email address, password recovery instructions have been sent."
            ),
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def validate_reset_token(
        self, db: Session, raw_token: str, client_ip: str = "unknown"
    ) -> ResetTokenValidationResponse:
        rate_limiter.check(
            scope="validate_reset_token",
            client_key=client_ip,
            max_requests=settings.AUTH_LOGIN_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )
        if not raw_token or len(raw_token.strip()) < 10:
            return ResetTokenValidationResponse(valid=False, message="Invalid or missing reset token.")

        now = datetime.now(timezone.utc)
        token_row = (
            db.query(PasswordResetTokenModel)
            .filter(PasswordResetTokenModel.token_hash == hash_token(raw_token.strip()))
            .first()
        )
        if not token_row or token_row.used_at is not None:
            return ResetTokenValidationResponse(
                valid=False,
                message="This password reset link is invalid or has already been used.",
            )
        exp = _to_utc(token_row.expires_at)
        if exp is None or exp <= now:
            return ResetTokenValidationResponse(
                valid=False,
                message="This password reset link has expired. Please request a new one.",
            )
        return ResetTokenValidationResponse(valid=True, message="Reset link verified.")

    def reset_password(
        self,
        db: Session,
        payload: ResetPasswordRequest,
        client_ip: str = "unknown",
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="reset_password",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )
        now = datetime.now(timezone.utc)
        token_row = (
            db.query(PasswordResetTokenModel)
            .filter(PasswordResetTokenModel.token_hash == hash_token(payload.token))
            .first()
        )

        if not token_row or token_row.used_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This password reset token is invalid or has already been used.",
            )

        exp = _to_utc(token_row.expires_at)
        if exp is None or exp <= now:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This password reset token has expired. Please request a new link.",
            )

        user = db.query(UserModel).filter(UserModel.id == token_row.user_id).first()
        if not user or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to reset password for this account.",
            )

        user.password_hash = hash_password(payload.new_password)
        user.failed_login_attempts = 0
        user.locked_until = None
        user.require_password_reset = False
        user.updated_at = now
        token_row.used_at = now

        # Revoke all active sessions after password reset
        db.query(UserSessionModel).filter(
            UserSessionModel.user_id == user.id,
            UserSessionModel.revoked_at.is_(None),
        ).update({"revoked_at": now})
        record_auth_audit(db, "PASSWORD_RESET", "SUCCESS", user_id=user.id, actor_user_id=user.id)

        db.commit()
        email_delivery_service.send_security_notification_email(
            to_email=user.email,
            full_name=user.full_name,
            subject="Your password was reset",
            headline="Password Reset Confirmation",
            message_body="Your UPI Fraud Intelligence password was reset and all previous active sessions were signed out.",
        )
        logger.info(f"Password reset completed and active sessions revoked (user_id={user.id}).")
        return AuthActionResponse(
            success=True,
            message="Your password has been updated. You can now sign in with your new password.",
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def verify_email(
        self,
        db: Session,
        payload: VerifyEmailRequest,
        client_ip: str = "unknown",
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="verify_email",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )
        now = datetime.now(timezone.utc)
        token_row = (
            db.query(EmailVerificationTokenModel)
            .filter(EmailVerificationTokenModel.token_hash == hash_token(payload.token))
            .first()
        )

        if not token_row or token_row.used_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This verification link is invalid or has already been used.",
            )

        exp = _to_utc(token_row.expires_at)
        if exp is None or exp <= now:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This verification link has expired. Please request a new verification email.",
            )

        user = db.query(UserModel).filter(UserModel.id == token_row.user_id).first()
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Account not found.",
            )

        user.is_verified = True
        user.updated_at = now
        token_row.used_at = now
        db.commit()
        db.refresh(user)

        logger.info(f"Email address verified (user_id={user.id}).")
        return AuthActionResponse(
            success=True,
            message="Your email address has been verified.",
            user=_user_to_public(user),
            smtp_configured=email_delivery_service.is_smtp_configured,
        )

    def resend_verification(
        self,
        db: Session,
        payload: ResendVerificationRequest,
        current_user: Optional[UserModel],
        client_ip: str,
    ) -> AuthActionResponse:
        rate_limiter.check(
            scope="resend_verification",
            client_key=client_ip,
            max_requests=settings.AUTH_SENSITIVE_RATE_LIMIT_MAX,
            window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )

        user = current_user
        if user is None and payload.email:
            user = (
                db.query(UserModel)
                .filter(func.lower(UserModel.email) == payload.email.lower())
                .first()
            )
        elif user is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Email address is required when not signed in.",
            )

        dev_preview = None
        now = datetime.now(timezone.utc)

        if user and user.is_active and not user.is_verified:
            db.query(EmailVerificationTokenModel).filter(
                EmailVerificationTokenModel.user_id == user.id,
                EmailVerificationTokenModel.used_at.is_(None),
            ).update({"used_at": now})

            raw_token = generate_opaque_token(32)
            ver_row = EmailVerificationTokenModel(
                user_id=user.id,
                token_hash=hash_token(raw_token),
                expires_at=now + timedelta(hours=settings.EMAIL_VERIFICATION_EXPIRE_HOURS),
                used_at=None,
                created_at=now,
            )
            db.add(ver_row)
            db.commit()

            dev_preview = email_delivery_service.send_verification_email(
                to_email=user.email,
                full_name=user.full_name,
                raw_token=raw_token,
            )
            logger.info(f"Verification email re-issued (user_id={user.id}).")

        if user and user.is_verified:
            return AuthActionResponse(
                success=True,
                message="Your email address is already verified.",
                user=_user_to_public(user),
                smtp_configured=email_delivery_service.is_smtp_configured,
            )

        return AuthActionResponse(
            success=True,
            message="If an unverified account matches that email, a new verification link has been sent.",
            smtp_configured=email_delivery_service.is_smtp_configured,
            development_preview=dev_preview,
        )

    def change_password(
        self,
        db: Session,
        user: UserModel,
        current_session: UserSessionModel,
        payload: ChangePasswordRequest,
    ) -> AuthActionResponse:
        if not verify_password(payload.current_password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is incorrect.",
            )

        now = datetime.now(timezone.utc)
        user.password_hash = hash_password(payload.new_password)
        user.updated_at = now

        # Revoke all OTHER sessions while keeping the caller's active session intact
        db.query(UserSessionModel).filter(
            UserSessionModel.user_id == user.id,
            UserSessionModel.id != current_session.id,
            UserSessionModel.revoked_at.is_(None),
        ).update({"revoked_at": now})
        record_auth_audit(db, "PASSWORD_CHANGED", "SUCCESS", user_id=user.id, actor_user_id=user.id)

        db.commit()
        db.refresh(user)
        email_delivery_service.send_security_notification_email(
            to_email=user.email,
            full_name=user.full_name,
            subject="Your password was updated",
            headline="Password Changed",
            message_body="Your account password was changed and any other active sessions were signed out.",
        )
        logger.info(f"Password changed by user (user_id={user.id}).")
        return AuthActionResponse(
            success=True,
            message="Password updated successfully.",
            user=_user_to_public(user),
            smtp_configured=email_delivery_service.is_smtp_configured,
        )


auth_service = AuthService()
