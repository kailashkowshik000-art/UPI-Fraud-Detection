"""
services/admin_user_service.py — Administrator User Governance & Role Management
================================================================================
Provides administrator-only user search/filtering, account activation/deactivation
(with immediate session revocation), and role reassignment with audit logging.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from src.backend.db.models.auth import UserModel, UserSessionModel
from src.backend.schemas.auth import (
    AdminUserListResponse,
    AdminUserRoleUpdateRequest,
    AdminUserStatusUpdateRequest,
    AuthActionResponse,
)
from src.backend.services.auth_service import _user_to_public, record_auth_audit


class AdminUserService:
    """Service layer for administrator user governance."""

    def list_users(
        self,
        db: Session,
        search: Optional[str] = None,
        role: Optional[str] = None,
        status_filter: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> AdminUserListResponse:
        query = db.query(UserModel)

        if search and search.strip():
            term = f"%{search.strip()}%"
            query = query.filter(
                or_(
                    UserModel.full_name.ilike(term),
                    UserModel.username.ilike(term),
                    UserModel.email.ilike(term),
                )
            )

        if role and role.strip():
            query = query.filter(func.lower(UserModel.role) == role.strip().lower())

        if status_filter and status_filter.strip():
            sf = status_filter.strip().lower()
            now = datetime.now(timezone.utc)
            if sf == "active":
                query = query.filter(UserModel.is_active.is_(True))
            elif sf in ("inactive", "disabled"):
                query = query.filter(UserModel.is_active.is_(False))
            elif sf == "verified":
                query = query.filter(UserModel.is_verified.is_(True))
            elif sf == "unverified":
                query = query.filter(UserModel.is_verified.is_(False))
            elif sf == "locked":
                query = query.filter(UserModel.locked_until.is_not(None), UserModel.locked_until > now)

        total = query.count()
        rows = (
            query.order_by(UserModel.id.asc())
            .offset(max(offset, 0))
            .limit(min(max(limit, 1), 200))
            .all()
        )
        return AdminUserListResponse(
            total=total,
            items=[_user_to_public(u) for u in rows],
        )

    def update_user_status(
        self,
        db: Session,
        target_user_id: int,
        admin_user: UserModel,
        payload: AdminUserStatusUpdateRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        target = db.query(UserModel).filter(UserModel.id == target_user_id).first()
        if not target:
            raise HTTPException(status_code=404, detail=f"User #{target_user_id} not found.")

        if target.id == admin_user.id and not payload.is_active:
            raise HTTPException(
                status_code=400,
                detail="Administrators cannot deactivate their own active account.",
            )

        if not payload.is_active and (target.role or "").lower() == "admin":
            other_active_admins = (
                db.query(UserModel)
                .filter(
                    UserModel.id != target.id,
                    func.lower(UserModel.role) == "admin",
                    UserModel.is_active.is_(True),
                )
                .count()
            )
            if other_active_admins == 0:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot deactivate the last active administrator account.",
                )

        now = datetime.now(timezone.utc)
        previous_active = bool(target.is_active)
        target.is_active = bool(payload.is_active)
        target.updated_at = now
        if payload.is_active:
            target.failed_login_attempts = 0
            target.locked_until = None
            revoked_sessions = 0
        else:
            revoked_sessions = (
                db.query(UserSessionModel)
                .filter(
                    UserSessionModel.user_id == target.id,
                    UserSessionModel.revoked_at.is_(None),
                )
                .update({"revoked_at": now})
            )

        record_auth_audit(
            db,
            event_type="ADMIN_USER_ACTIVATED" if payload.is_active else "ADMIN_USER_DEACTIVATED",
            outcome="SUCCESS",
            user_id=target.id,
            actor_user_id=admin_user.id,
            ip_address=client_ip,
            details={
                "previous_active": previous_active,
                "new_active": bool(payload.is_active),
                "revoked_sessions": int(revoked_sessions),
                "reason": payload.reason,
            },
        )
        db.commit()
        db.refresh(target)

        state_label = "activated" if payload.is_active else "deactivated"
        return AuthActionResponse(
            success=True,
            message=f"User @{target.username} has been {state_label}.",
            user=_user_to_public(target),
        )

    def update_user_role(
        self,
        db: Session,
        target_user_id: int,
        admin_user: UserModel,
        payload: AdminUserRoleUpdateRequest,
        client_ip: str,
    ) -> AuthActionResponse:
        target = db.query(UserModel).filter(UserModel.id == target_user_id).first()
        if not target:
            raise HTTPException(status_code=404, detail=f"User #{target_user_id} not found.")

        new_role = payload.role.lower()
        previous_role = (target.role or "analyst").lower()

        if target.id == admin_user.id and new_role != "admin":
            raise HTTPException(
                status_code=400,
                detail="Administrators cannot demote their own administrator role.",
            )

        if previous_role == "admin" and new_role != "admin":
            other_active_admins = (
                db.query(UserModel)
                .filter(
                    UserModel.id != target.id,
                    func.lower(UserModel.role) == "admin",
                    UserModel.is_active.is_(True),
                )
                .count()
            )
            if other_active_admins == 0:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot remove administrator role from the last active administrator.",
                )

        now = datetime.now(timezone.utc)
        target.role = new_role
        target.updated_at = now

        record_auth_audit(
            db,
            event_type="ADMIN_USER_ROLE_CHANGED",
            outcome="SUCCESS",
            user_id=target.id,
            actor_user_id=admin_user.id,
            ip_address=client_ip,
            details={
                "previous_role": previous_role,
                "new_role": new_role,
                "reason": payload.reason,
            },
        )
        db.commit()
        db.refresh(target)

        return AuthActionResponse(
            success=True,
            message=f"User @{target.username} role updated to {new_role}.",
            user=_user_to_public(target),
        )


admin_user_service = AdminUserService()
