"""
middleware/auth.py — FastAPI Authentication, CSRF & Service Authorization Guards
================================================================================
Validates HttpOnly stateful user sessions against PostgreSQL `user_sessions`
plus paired CSRF double-submit verification for state-changing requests.
Supports an optional, explicitly env-configured `INTERNAL_SERVICE_API_KEY`
for narrowly scoped machine-to-machine integrations without bypassing auth.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.core.security import constant_time_equals, extract_client_ip, hash_token
from src.backend.db.dependencies import get_db
from src.backend.db.models.auth import AuthAuditLogModel, UserModel, UserSessionModel


_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
VALID_ROLES = ("admin", "analyst", "viewer")


def _record_denied_access(
    db: Session,
    user: Optional[UserModel],
    request: Request,
    event_type: str,
    required_roles: Tuple[str, ...],
    reason: str,
) -> None:
    db.add(
        AuthAuditLogModel(
            user_id=user.id if user else None,
            actor_user_id=user.id if user else None,
            event_type=event_type,
            outcome="DENIED",
            ip_address=extract_client_ip(request)[:64],
            details_json={
                "path": request.url.path,
                "method": request.method,
                "user_role": user.role if user else None,
                "required_roles": list(required_roles),
                "reason": reason,
            },
        )
    )
    db.commit()


@dataclass
class AuthenticatedContext:
    user: Optional[UserModel] = None
    session: Optional[UserSessionModel] = None
    is_service_principal: bool = False


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def resolve_optional_user_session(
    request: Request,
    db: Session,
    enforce_csrf: bool = True,
) -> Optional[tuple[UserModel, UserSessionModel]]:
    raw_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not raw_token:
        return None

    now = datetime.now(timezone.utc)
    sess = (
        db.query(UserSessionModel)
        .filter(UserSessionModel.token_hash == hash_token(raw_token))
        .first()
    )
    if not sess or sess.revoked_at is not None:
        return None

    expires_at = _to_utc(sess.expires_at)
    if expires_at is None or expires_at <= now:
        return None

    user = db.query(UserModel).filter(UserModel.id == sess.user_id).first()
    if not user or not user.is_active:
        return None

    if enforce_csrf and request.method.upper() not in _SAFE_METHODS:
        csrf_cookie = request.cookies.get(settings.CSRF_COOKIE_NAME)
        csrf_header = request.headers.get("X-CSRF-Token")
        if (
            not csrf_cookie
            or not csrf_header
            or not constant_time_equals(csrf_cookie, csrf_header)
            or not constant_time_equals(hash_token(csrf_header), sess.csrf_token_hash)
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing CSRF verification token.",
            )

    sess.last_seen_at = now
    db.commit()
    return user, sess


def require_authenticated_user(
    request: Request,
    db: Session = Depends(get_db),
) -> tuple[UserModel, UserSessionModel]:
    """Dependency requiring a valid human user session cookie (plus CSRF on writes)."""
    resolved = resolve_optional_user_session(request=request, db=db, enforce_csrf=True)
    if not resolved:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in to continue.",
        )
    return resolved


def require_authenticated_principal(
    request: Request,
    db: Session = Depends(get_db),
) -> AuthenticatedContext:
    """
    Dependency protecting all private backend API endpoints.
    Accepts either:
      1. A valid PostgreSQL-backed HttpOnly user session (+ CSRF on mutating calls), OR
      2. A valid explicitly configured machine-to-machine `X-Service-Key` header.
    """
    resolved = resolve_optional_user_session(request=request, db=db, enforce_csrf=True)
    if resolved:
        user, sess = resolved
        return AuthenticatedContext(user=user, session=sess, is_service_principal=False)

    configured_service_key = settings.INTERNAL_SERVICE_API_KEY.strip()
    supplied_service_key = request.headers.get("X-Service-Key", "").strip()
    if (
        len(configured_service_key) >= 16
        and supplied_service_key
        and constant_time_equals(supplied_service_key, configured_service_key)
    ):
        return AuthenticatedContext(is_service_principal=True)

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Please sign in to access this resource.",
    )


def require_roles(*allowed_roles: str) -> Callable:
    """Dependency factory requiring an authenticated user whose role is in `allowed_roles`."""
    normalized = tuple(r.lower() for r in allowed_roles)

    def _guard(
        request: Request,
        auth_pair: tuple[UserModel, UserSessionModel] = Depends(require_authenticated_user),
        db: Session = Depends(get_db),
    ) -> tuple[UserModel, UserSessionModel]:
        user, sess = auth_pair
        if (user.role or "").lower() not in normalized:
            _record_denied_access(
                db=db,
                user=user,
                request=request,
                event_type="ADMIN_ACCESS_DENIED" if normalized == ("admin",) else "ROLE_ACCESS_DENIED",
                required_roles=normalized,
                reason="insufficient_role",
            )
            detail = (
                "Administrator authorization is required for this action."
                if normalized == ("admin",)
                else "You do not have permission to perform this action."
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=detail,
            )
        return user, sess

    return _guard


def require_principal_roles(*allowed_roles: str) -> Callable:
    """
    Dependency factory requiring either a configured machine service principal or
    an authenticated user whose role is in `allowed_roles`.
    """
    normalized = tuple(r.lower() for r in allowed_roles)

    def _guard(
        request: Request,
        principal: AuthenticatedContext = Depends(require_authenticated_principal),
        db: Session = Depends(get_db),
    ) -> AuthenticatedContext:
        if principal.is_service_principal:
            return principal
        user = principal.user
        if user is None or (user.role or "").lower() not in normalized:
            _record_denied_access(
                db=db,
                user=user,
                request=request,
                event_type="ROLE_ACCESS_DENIED",
                required_roles=normalized,
                reason="insufficient_role",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Your account role does not permit this operation.",
            )
        return principal

    return _guard


require_admin_user = require_roles("admin")
require_analyst_or_admin = require_principal_roles("admin", "analyst")
require_viewer_or_above = require_principal_roles("admin", "analyst", "viewer")


def is_admin_principal(principal: AuthenticatedContext) -> bool:
    return bool(
        principal.is_service_principal
        or (principal.user is not None and (principal.user.role or "").lower() == "admin")
    )


def principal_owner_id(principal: AuthenticatedContext) -> Optional[int]:
    if principal.is_service_principal or principal.user is None:
        return None
    return principal.user.id
