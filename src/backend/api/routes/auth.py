"""
api/routes/auth.py — Authentication & Account Security Endpoints
================================================================
Provides registration, sign-in, sign-out, current-user inspection,
password recovery, email verification, and password changes under /api/v1/auth.
"""

from typing import Optional
from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.core.security import extract_client_ip
from src.backend.db.dependencies import get_db
from src.backend.db.models.auth import UserModel, UserSessionModel
from src.backend.middleware.auth import (
    require_admin_user,
    require_authenticated_user,
    resolve_optional_user_session,
)
from src.backend.schemas.auth import (
    AdminRecoveryDecisionRequest,
    AdminUserListResponse,
    AdminUserRoleUpdateRequest,
    AdminUserStatusUpdateRequest,
    AuditLogListResponse,
    AuthActionResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LockedRecoveryConfirmRequest,
    LockedRecoveryRequest,
    LoginRequest,
    LostEmailRecoveryRequest,
    ReactivationRecoveryRequest,
    RecoverUsernameRequest,
    RecoveryRequestListResponse,
    RegisterRequest,
    ResendVerificationRequest,
    ResetPasswordRequest,
    ResetTokenValidationResponse,
    SuspiciousRecoveryConfirmRequest,
    SuspiciousRecoveryRequest,
    UserPublic,
    VerifyEmailRequest,
)
from src.backend.services.admin_user_service import admin_user_service
from src.backend.services.auth_service import _user_to_public, auth_service
from src.backend.services.recovery_service import recovery_service

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _client_ip(request: Request) -> str:
    return extract_client_ip(request)


@router.post("/register", response_model=AuthActionResponse, status_code=201)
def register_account(
    payload: RegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Create a new user account with Argon2id hashing and email verification token."""
    return auth_service.register(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/login", response_model=AuthActionResponse)
def login_account(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Authenticate by email or username and set HttpOnly session + CSRF cookies."""
    return auth_service.login(
        db=db,
        response=response,
        payload=payload,
        client_ip=_client_ip(request),
        user_agent=request.headers.get("User-Agent"),
    )


@router.post("/logout", response_model=AuthActionResponse)
def logout_account(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Revoke server-side session token if valid and clear authentication cookies."""
    # Enforce CSRF if a valid session cookie is being revoked from browser
    resolved = resolve_optional_user_session(request=request, db=db, enforce_csrf=True)
    raw_token = request.cookies.get(settings.SESSION_COOKIE_NAME) if resolved else None
    return auth_service.logout(db=db, response=response, raw_session_token=raw_token)


@router.get("/me", response_model=UserPublic)
def get_current_user(
    auth_pair: tuple[UserModel, UserSessionModel] = Depends(require_authenticated_user),
) -> UserPublic:
    """Return authenticated user profile for session hydration."""
    user, _ = auth_pair
    return _user_to_public(user)


@router.post("/forgot-password", response_model=AuthActionResponse)
def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Initiate secure password recovery without revealing whether the email exists."""
    return auth_service.forgot_password(db=db, payload=payload, client_ip=_client_ip(request))


@router.get("/reset-password/validate", response_model=ResetTokenValidationResponse)
def validate_reset_password_token(
    request: Request,
    token: str = Query(..., min_length=1),
    db: Session = Depends(get_db),
) -> ResetTokenValidationResponse:
    """Validate whether a password reset token exists, is unused, and has not expired."""
    return auth_service.validate_reset_token(db=db, raw_token=token, client_ip=_client_ip(request))


@router.post("/reset-password", response_model=AuthActionResponse)
def reset_password(
    payload: ResetPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Verify single-use expiring reset token, update Argon2id password, and revoke sessions."""
    return auth_service.reset_password(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/verify-email", response_model=AuthActionResponse)
def verify_email(
    payload: VerifyEmailRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Verify email ownership using single-use expiring verification token."""
    return auth_service.verify_email(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/resend-verification", response_model=AuthActionResponse)
def resend_verification(
    payload: ResendVerificationRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Re-issue a fresh verification link for an unverified account."""
    resolved = resolve_optional_user_session(request=request, db=db, enforce_csrf=True)
    current_user = resolved[0] if resolved else None
    return auth_service.resend_verification(
        db=db,
        payload=payload,
        current_user=current_user,
        client_ip=_client_ip(request),
    )


@router.post("/change-password", response_model=AuthActionResponse)
def change_password(
    payload: ChangePasswordRequest,
    auth_pair: tuple[UserModel, UserSessionModel] = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Change password for signed-in user after verifying current password."""
    user, sess = auth_pair
    return auth_service.change_password(
        db=db,
        user=user,
        current_session=sess,
        payload=payload,
    )


@router.post("/recover-username", response_model=AuthActionResponse)
def recover_username(
    payload: RecoverUsernameRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Send username reminder to verified email address without enumeration."""
    return recovery_service.recover_username(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/recovery/locked/request", response_model=AuthActionResponse)
def request_locked_recovery(
    payload: LockedRecoveryRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Request an email ownership token to clear a temporary lockout."""
    return recovery_service.request_locked_recovery(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/recovery/locked/confirm", response_model=AuthActionResponse)
def confirm_locked_recovery(
    payload: LockedRecoveryConfirmRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Confirm ownership token and clear temporary account lockout."""
    return recovery_service.confirm_locked_recovery(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/recovery/suspicious/request", response_model=AuthActionResponse)
def request_suspicious_recovery(
    payload: SuspiciousRecoveryRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Request verification token to revoke all sessions due to suspicious activity."""
    return recovery_service.request_suspicious_recovery(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/recovery/suspicious/confirm", response_model=AuthActionResponse)
def confirm_suspicious_recovery(
    payload: SuspiciousRecoveryConfirmRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Revoke all active sessions after ownership confirmation and optionally enforce password reset."""
    return recovery_service.confirm_suspicious_recovery(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/revoke-sessions", response_model=AuthActionResponse)
def revoke_own_sessions(
    request: Request,
    response: Response,
    auth_pair: tuple[UserModel, UserSessionModel] = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Revoke all active sessions for the signed-in user and clear cookies."""
    user, _ = auth_pair
    res = recovery_service.revoke_authenticated_sessions(db=db, user=user, client_ip=_client_ip(request))
    from src.backend.services.auth_service import clear_auth_cookies
    clear_auth_cookies(response)
    return res


@router.post("/recovery/lost-email", response_model=AuthActionResponse, status_code=201)
def submit_lost_email_recovery(
    payload: LostEmailRecoveryRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Submit a manual recovery request when user has lost access to their registered email."""
    return recovery_service.submit_lost_email_request(db=db, payload=payload, client_ip=_client_ip(request))


@router.post("/recovery/reactivation", response_model=AuthActionResponse, status_code=201)
def submit_reactivation_recovery(
    payload: ReactivationRecoveryRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Submit a manual reactivation request for a disabled account."""
    return recovery_service.submit_reactivation_request(db=db, payload=payload, client_ip=_client_ip(request))


@router.get("/admin/recovery-requests", response_model=RecoveryRequestListResponse)
def admin_list_recovery_requests(
    status_filter: Optional[str] = Query(None),
    request_type: Optional[str] = Query(None),
    _: tuple[UserModel, UserSessionModel] = Depends(require_admin_user),
    db: Session = Depends(get_db),
) -> RecoveryRequestListResponse:
    """Administrator-only queue of manual lost-email and reactivation requests."""
    return recovery_service.list_recovery_requests(
        db=db,
        status_filter=status_filter,
        request_type=request_type,
    )


@router.post("/admin/recovery-requests/{request_id}/decision", response_model=AuthActionResponse)
def admin_decide_recovery_request(
    request_id: int,
    payload: AdminRecoveryDecisionRequest,
    request: Request,
    admin_pair: tuple[UserModel, UserSessionModel] = Depends(require_admin_user),
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Administrator-only approval or rejection of a manual recovery request."""
    admin_user, _ = admin_pair
    return recovery_service.decide_recovery_request(
        db=db,
        request_id=request_id,
        admin_user=admin_user,
        payload=payload,
        client_ip=_client_ip(request),
    )


@router.get("/recovery/my-requests", response_model=RecoveryRequestListResponse)
def list_my_recovery_requests(
    auth_pair: tuple[UserModel, UserSessionModel] = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
) -> RecoveryRequestListResponse:
    """Return manual recovery requests strictly owned by the signed-in user."""
    user, _ = auth_pair
    return recovery_service.list_user_recovery_requests(db=db, user=user)


@router.get("/admin/users", response_model=AdminUserListResponse)
def admin_list_users(
    search: Optional[str] = Query(None, max_length=120),
    role: Optional[str] = Query(None, max_length=32),
    status_filter: Optional[str] = Query(None, max_length=32),
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
    _: tuple[UserModel, UserSessionModel] = Depends(require_admin_user),
    db: Session = Depends(get_db),
) -> AdminUserListResponse:
    """Administrator-only searchable and filterable directory of application accounts."""
    return admin_user_service.list_users(
        db=db,
        search=search,
        role=role,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )


@router.patch("/admin/users/{user_id}/status", response_model=AuthActionResponse)
def admin_update_user_status(
    user_id: int,
    payload: AdminUserStatusUpdateRequest,
    request: Request,
    admin_pair: tuple[UserModel, UserSessionModel] = Depends(require_admin_user),
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Administrator-only activation or deactivation of an account (revokes active sessions on deactivation)."""
    admin_user, _ = admin_pair
    return admin_user_service.update_user_status(
        db=db,
        target_user_id=user_id,
        admin_user=admin_user,
        payload=payload,
        client_ip=_client_ip(request),
    )


@router.patch("/admin/users/{user_id}/role", response_model=AuthActionResponse)
def admin_update_user_role(
    user_id: int,
    payload: AdminUserRoleUpdateRequest,
    request: Request,
    admin_pair: tuple[UserModel, UserSessionModel] = Depends(require_admin_user),
    db: Session = Depends(get_db),
) -> AuthActionResponse:
    """Administrator-only role update across admin, analyst, and viewer."""
    admin_user, _ = admin_pair
    return admin_user_service.update_user_role(
        db=db,
        target_user_id=user_id,
        admin_user=admin_user,
        payload=payload,
        client_ip=_client_ip(request),
    )


@router.get("/admin/audit-logs", response_model=AuditLogListResponse)
def admin_list_audit_logs(
    limit: int = Query(50, ge=1, le=200),
    _: tuple[UserModel, UserSessionModel] = Depends(require_admin_user),
    db: Session = Depends(get_db),
) -> AuditLogListResponse:
    """Administrator-only view of authentication and recovery audit events."""
    return recovery_service.list_audit_logs(db=db, limit=limit)
