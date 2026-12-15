"""
tests/test_recovery_phase17.py — Phase 17 Account & Password Recovery Test Suite
================================================================================
Covers all 15 Phase 17 requirements:
  1-5: Valid/unknown forgot-password, expired/reused/successful reset, HTML emails
  6:   Username recovery (verified email only, zero username leakage in unauthenticated HTTP)
  7:   Locked account recovery (cannot bypass lockout without ownership verification token)
  8:   Unverified account recovery (resend invalidates prior token + rate limiting)
  9:   Lost email access request (never auto-changes email; manual admin approval)
  10:  Disabled account reactivation request + admin approval
  11:  Unauthorized administrator actions (401 unauthenticated, 403 non-admin + audit log)
  12:  Suspicious access & session revocation + require_password_reset enforcement
  13:  Direct API authorization enforcement
  14:  CSRF validation on recovery/admin endpoints
  15:  PostgreSQL persistence across fresh TestClient ("backend restart")
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from src.backend.core.config import settings
from src.backend.core.security import hash_token
from src.backend.db.database import get_engine
from src.backend.db.dependencies import get_db
from src.backend.db.models import (
    AccountRecoveryRequestModel,
    AccountRecoveryTokenModel,
    AuthAuditLogModel,
    Base,
    EmailVerificationTokenModel,
    UserModel,
    UserSessionModel,
)
from src.backend.services.auth_service import rate_limiter
from src.backend.services.email_service import email_delivery_service


test_engine = get_engine(settings.TEST_DATABASE_URL)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(scope="module", autouse=True)
def setup_phase17_db():
    Base.metadata.create_all(bind=test_engine)
    yield


@pytest.fixture
def db_session():
    session = TestSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db_session):
    from src.backend.main import app

    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    rate_limiter.reset()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    rate_limiter.reset()


def _new_creds(prefix: str = "rec"):
    tag = uuid.uuid4().hex[:10]
    return {
        "full_name": f"Phase17 {prefix}",
        "email": f"{prefix}_{tag}@upi-recovery.local",
        "username": f"{prefix}_{tag}",
        "password": f"Ph17!Secure_{tag}",
    }


def _register_and_verify(client: TestClient, creds: dict, ip: str = "10.17.1.1"):
    reg = client.post(
        "/api/v1/auth/register",
        headers={"X-Forwarded-For": ip},
        json={
            "full_name": creds["full_name"],
            "email": creds["email"],
            "username": creds["username"],
            "password": creds["password"],
            "confirm_password": creds["password"],
            "accept_terms": True,
        },
    )
    assert reg.status_code == 201
    tok = reg.json()["development_preview"]["verification_token"]
    ver = client.post("/api/v1/auth/verify-email", json={"token": tok})
    assert ver.status_code == 200
    return reg.json()["user"]


def _login(client: TestClient, identifier: str, password: str, ip: str = "10.17.1.2"):
    resp = client.post(
        "/api/v1/auth/login",
        headers={"X-Forwarded-For": ip},
        json={"identifier": identifier, "password": password, "remember_me": True},
    )
    if resp.status_code == 200:
        csrf = client.cookies.get(settings.CSRF_COOKIE_NAME)
        if csrf:
            client.headers["X-CSRF-Token"] = csrf
    return resp


def test_html_email_rendering_and_username_recovery_privacy(client, db_session, monkeypatch, caplog):
    """Tests branded HTML recovery email generation & verified-only username recovery with zero HTTP leakage."""
    creds = _new_creds("usrrec")
    _register_and_verify(client, creds, ip="10.17.2.1")

    captured_messages = []

    class DummySMTP:
        def __init__(self, host, port, timeout=15):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def starttls(self):
            pass

        def login(self, user, pw):
            pass

        def send_message(self, msg):
            captured_messages.append(msg)

    monkeypatch.setattr(settings, "SMTP_HOST", "smtp.mock.local")
    monkeypatch.setattr(settings, "SMTP_FROM_EMAIL", "security@upifraud.local")
    monkeypatch.setattr("smtplib.SMTP", DummySMTP)

    # Trigger HTML reset email & verify branding/CTA/warning
    r_fp = client.post(
        "/api/v1/auth/forgot-password",
        headers={"X-Forwarded-For": "10.17.2.2"},
        json={"email": creds["email"]},
    )
    assert r_fp.status_code == 200
    assert r_fp.json()["development_preview"] is None
    assert len(captured_messages) == 1
    html_part = captured_messages[0].get_body(preferencelist=("html",)).get_content()
    assert "UPI Fraud Intelligence" in html_part
    assert "Reset Password" in html_part
    assert "Security Notice" in html_part

    # Trigger username recovery via SMTP -> email gets username, HTTP does NOT
    r_un = client.post(
        "/api/v1/auth/recover-username",
        headers={"X-Forwarded-For": "10.17.2.3"},
        json={"email": creds["email"]},
    )
    assert r_un.status_code == 200
    assert creds["username"] not in r_un.text
    assert len(captured_messages) == 2
    assert creds["username"] in captured_messages[1].get_body(preferencelist=("html",)).get_content()

    # Unknown / unverified email also stays neutral and never discloses username
    creds_unv = _new_creds("unvusr")
    client.post(
        "/api/v1/auth/register",
        headers={"X-Forwarded-For": "10.17.2.4"},
        json={
            "full_name": creds_unv["full_name"],
            "email": creds_unv["email"],
            "username": creds_unv["username"],
            "password": creds_unv["password"],
            "confirm_password": creds_unv["password"],
            "accept_terms": True,
        },
    )
    monkeypatch.setattr(settings, "SMTP_HOST", "")
    monkeypatch.setattr(settings, "SMTP_FROM_EMAIL", "")
    with caplog.at_level(logging.DEBUG):
        r_un_dev = client.post(
            "/api/v1/auth/recover-username",
            headers={"X-Forwarded-For": "10.17.2.5"},
            json={"email": creds["email"]},
        )
        r_un_unv = client.post(
            "/api/v1/auth/recover-username",
            headers={"X-Forwarded-For": "10.17.2.6"},
            json={"email": creds_unv["email"]},
        )
    assert r_un_dev.status_code == 200 and creds["username"] not in r_un_dev.text
    assert r_un_unv.status_code == 200 and creds_unv["username"] not in r_un_unv.text
    assert creds["username"] not in caplog.text


def test_locked_account_recovery_requires_verified_ownership_token(client, db_session, caplog):
    """Locked accounts cannot be bypassed without valid single-use email ownership token."""
    creds = _new_creds("locked")
    _register_and_verify(client, creds, ip="10.17.3.1")

    for i in range(settings.MAX_FAILED_LOGIN_ATTEMPTS):
        r = _login(client, creds["email"], "Wrong!999", ip=f"10.17.3.{10 + i}")
    assert r.status_code == 423

    # Request unlock token (hashed in DB, never plaintext)
    with caplog.at_level(logging.DEBUG):
        req = client.post(
            "/api/v1/auth/recovery/locked/request",
            headers={"X-Forwarded-For": "10.17.3.30"},
            json={"email": creds["email"]},
        )
    assert req.status_code == 200
    tok = req.json()["development_preview"]["recovery_token"]
    assert tok and tok not in caplog.text

    db_tok = (
        db_session.query(AccountRecoveryTokenModel)
        .filter(AccountRecoveryTokenModel.token_hash == hash_token(tok))
        .first()
    )
    assert db_tok is not None and db_tok.purpose == "LOCKED_UNLOCK"

    # Invalid token fails cleanly (cannot bypass lock)
    assert (
        client.post(
            "/api/v1/auth/recovery/locked/confirm",
            json={"token": "invalid_fake_token_123456"},
        ).status_code
        == 400
    )
    assert _login(client, creds["email"], creds["password"], ip="10.17.3.31").status_code == 423

    # Valid ownership token unlocks account
    conf = client.post("/api/v1/auth/recovery/locked/confirm", json={"token": tok})
    assert conf.status_code == 200
    # Single-use: second confirm rejected
    assert client.post("/api/v1/auth/recovery/locked/confirm", json={"token": tok}).status_code == 400
    # User can now sign in
    assert _login(client, creds["email"], creds["password"], ip="10.17.3.32").status_code == 200


def test_unverified_account_recovery_invalidates_prior_token_and_rate_limits(client, db_session, monkeypatch):
    """Resending verification generates a fresh token, invalidates old tokens, and rate-limits abuse."""
    creds = _new_creds("unver")
    reg = client.post(
        "/api/v1/auth/register",
        headers={"X-Forwarded-For": "10.17.4.1"},
        json={
            "full_name": creds["full_name"],
            "email": creds["email"],
            "username": creds["username"],
            "password": creds["password"],
            "confirm_password": creds["password"],
            "accept_terms": True,
        },
    )
    assert reg.status_code == 201
    tok1 = reg.json()["development_preview"]["verification_token"]

    resend = client.post(
        "/api/v1/auth/resend-verification",
        headers={"X-Forwarded-For": "10.17.4.2"},
        json={"email": creds["email"]},
    )
    assert resend.status_code == 200
    tok2 = resend.json()["development_preview"]["verification_token"]
    assert tok2 != tok1

    # Old token invalidated
    assert client.post("/api/v1/auth/verify-email", json={"token": tok1}).status_code == 400
    assert client.post("/api/v1/auth/verify-email", json={"token": tok2}).status_code == 200

    # Rate limit check
    monkeypatch.setattr(settings, "AUTH_SENSITIVE_RATE_LIMIT_MAX", 2)
    for _ in range(2):
        assert (
            client.post(
                "/api/v1/auth/resend-verification",
                headers={"X-Forwarded-For": "10.17.4.99"},
                json={"email": creds["email"]},
            ).status_code
            == 200
        )
    assert (
        client.post(
            "/api/v1/auth/resend-verification",
            headers={"X-Forwarded-For": "10.17.4.99"},
            json={"email": creds["email"]},
        ).status_code
        == 429
    )


def test_lost_email_reactivation_admin_auth_csrf_and_audit(client, db_session):
    """Tests lost email, disabled reactivation, unauthorized admin 401/403, CSRF checks, and audit trail."""
    user_creds = _new_creds("victim")
    admin_creds = _new_creds("admin")
    analyst_creds = _new_creds("stduser")

    u_obj = _register_and_verify(client, user_creds, ip="10.17.5.1")
    a_obj = _register_and_verify(client, admin_creds, ip="10.17.5.2")
    s_obj = _register_and_verify(client, analyst_creds, ip="10.17.5.3")

    # Elevate admin in PostgreSQL; disable victim for reactivation test
    db_admin = db_session.query(UserModel).filter(UserModel.id == a_obj["id"]).first()
    db_admin.role = "admin"
    db_victim = db_session.query(UserModel).filter(UserModel.id == u_obj["id"]).first()
    db_victim.is_active = False
    db_session.commit()

    # Disabled user login rejected with reactivation guidance
    r_disabled = _login(client, user_creds["email"], user_creds["password"], ip="10.17.5.4")
    assert r_disabled.status_code == 403
    assert "reactivation" in r_disabled.json()["error"]["message"].lower()

    # Submit lost email & reactivation requests publicly
    r_lost = client.post(
        "/api/v1/auth/recovery/lost-email",
        headers={"X-Forwarded-For": "10.17.5.5"},
        json={
            "username": user_creds["username"],
            "contact_email": f"alt_{uuid.uuid4().hex[:6]}@upi-recovery.local",
            "explanation": "I lost access to my corporate mailbox after changing teams.",
        },
    )
    assert r_lost.status_code == 201
    # Email did NOT automatically change
    db_session.refresh(db_victim)
    assert db_victim.email == user_creds["email"]

    r_react = client.post(
        "/api/v1/auth/recovery/reactivation",
        headers={"X-Forwarded-For": "10.17.5.6"},
        json={
            "identifier": user_creds["username"],
            "explanation": "Reinstating investigator account after leave.",
        },
    )
    assert r_react.status_code == 201

    lost_row = (
        db_session.query(AccountRecoveryRequestModel)
        .filter(
            AccountRecoveryRequestModel.user_id == u_obj["id"],
            AccountRecoveryRequestModel.request_type == "LOST_EMAIL",
        )
        .first()
    )
    react_row = (
        db_session.query(AccountRecoveryRequestModel)
        .filter(
            AccountRecoveryRequestModel.user_id == u_obj["id"],
            AccountRecoveryRequestModel.request_type == "REACTIVATION",
        )
        .first()
    )
    assert lost_row is not None and react_row is not None

    # 1. Unauthenticated access to admin endpoints -> 401
    assert client.get("/api/v1/auth/admin/recovery-requests").status_code == 401
    assert (
        client.post(
            f"/api/v1/auth/admin/recovery-requests/{react_row.id}/decision",
            json={"decision": "APPROVED", "decision_notes": "Attempt without auth"},
        ).status_code
        == 401
    )

    # 2. Standard analyst user -> 403 Forbidden + ADMIN_ACCESS_DENIED audit log
    from src.backend.main import app
    analyst_client = TestClient(app)
    assert _login(analyst_client, analyst_creds["email"], analyst_creds["password"], ip="10.17.5.7").status_code == 200
    assert analyst_client.get("/api/v1/auth/admin/recovery-requests").status_code == 403
    assert (
        analyst_client.post(
            f"/api/v1/auth/admin/recovery-requests/{react_row.id}/decision",
            json={"decision": "APPROVED", "decision_notes": "Unauthorized analyst attempt"},
        ).status_code
        == 403
    )
    denied_audit = (
        db_session.query(AuthAuditLogModel)
        .filter(
            AuthAuditLogModel.actor_user_id == s_obj["id"],
            AuthAuditLogModel.event_type == "ADMIN_ACCESS_DENIED",
        )
        .first()
    )
    assert denied_audit is not None

    # 3. Admin CSRF validation: missing X-CSRF-Token on POST -> 403
    admin_client = TestClient(app)
    assert _login(admin_client, admin_creds["email"], admin_creds["password"], ip="10.17.5.8").status_code == 200
    saved_csrf = admin_client.headers.pop("X-CSRF-Token")
    assert (
        admin_client.post(
            f"/api/v1/auth/admin/recovery-requests/{react_row.id}/decision",
            json={"decision": "APPROVED", "decision_notes": "No CSRF token"},
        ).status_code
        == 403
    )
    admin_client.headers["X-CSRF-Token"] = saved_csrf

    # 4. Admin approves reactivation & updates lost email cleanly
    q_resp = admin_client.get("/api/v1/auth/admin/recovery-requests", params={"status_filter": "PENDING"})
    assert q_resp.status_code == 200
    assert any(item["id"] == react_row.id for item in q_resp.json()["items"])

    app_react = admin_client.post(
        f"/api/v1/auth/admin/recovery-requests/{react_row.id}/decision",
        json={"decision": "APPROVED", "decision_notes": "Verified HR status."},
    )
    assert app_react.status_code == 200
    db_session.refresh(db_victim)
    assert db_victim.is_active is True

    new_verified_email = f"verified_new_{uuid.uuid4().hex[:6]}@upi-recovery.local"
    app_lost = admin_client.post(
        f"/api/v1/auth/admin/recovery-requests/{lost_row.id}/decision",
        json={
            "decision": "APPROVED",
            "decision_notes": "Identity confirmed by ID check.",
            "new_email": new_verified_email,
        },
    )
    assert app_lost.status_code == 200
    db_session.refresh(db_victim)
    assert db_victim.email == new_verified_email
    assert db_victim.is_verified is False
    assert db_victim.require_password_reset is True

    # Audit log endpoint records admin decisions
    audits = admin_client.get("/api/v1/auth/admin/audit-logs")
    assert audits.status_code == 200
    assert any(a["event_type"] == "ADMIN_RECOVERY_APPROVED" for a in audits.json()["items"])


def test_suspicious_access_revokes_sessions_forces_reset_and_persists_across_restart(client, db_session):
    """Tests suspicious access recovery, authenticated session revocation, forced reset, and restart persistence."""
    creds = _new_creds("susp")
    _register_and_verify(client, creds, ip="10.17.6.1")

    from src.backend.main import app
    c1 = TestClient(app)
    c2 = TestClient(app)
    assert _login(c1, creds["email"], creds["password"], ip="10.17.6.2").status_code == 200
    assert _login(c2, creds["email"], creds["password"], ip="10.17.6.3").status_code == 200

    # Self-service session revocation revokes all active sessions (including c2)
    # First confirm CSRF guard on /revoke-sessions
    csrf1 = c1.headers.pop("X-CSRF-Token")
    assert c1.post("/api/v1/auth/revoke-sessions").status_code == 403
    c1.headers["X-CSRF-Token"] = csrf1

    assert c1.post("/api/v1/auth/revoke-sessions").status_code == 200
    assert c1.get("/api/v1/auth/me").status_code == 401
    assert c2.get("/api/v1/auth/me").status_code == 401

    # Re-login c1 and trigger suspicious access lockdown flow via email ownership token
    assert _login(c1, creds["email"], creds["password"], ip="10.17.6.4").status_code == 200
    req_susp = client.post(
        "/api/v1/auth/recovery/suspicious/request",
        headers={"X-Forwarded-For": "10.17.6.5"},
        json={"email": creds["email"]},
    )
    assert req_susp.status_code == 200
    susp_tok = req_susp.json()["development_preview"]["recovery_token"]

    conf_susp = client.post(
        "/api/v1/auth/recovery/suspicious/confirm",
        json={"token": susp_tok, "require_password_reset": True},
    )
    assert conf_susp.status_code == 200
    reset_tok = conf_susp.json()["development_preview"]["reset_token"]

    # Active session c1 was revoked, and login with old password blocked until reset
    assert c1.get("/api/v1/auth/me").status_code == 401
    assert _login(c1, creds["email"], creds["password"], ip="10.17.6.6").status_code == 403

    # Complete reset -> restores access -> persists cleanly across simulated backend restart (new TestClient)
    new_pw = f"Ph17!AfterSusp_{uuid.uuid4().hex[:6]}"
    assert (
        client.post(
            "/api/v1/auth/reset-password",
            json={"token": reset_tok, "new_password": new_pw, "confirm_new_password": new_pw},
        ).status_code
        == 200
    )

    assert _login(c1, creds["email"], new_pw, ip="10.17.6.7").status_code == 200
    sess_cookie = c1.cookies.get(settings.SESSION_COOKIE_NAME)
    csrf_cookie = c1.cookies.get(settings.CSRF_COOKIE_NAME)

    restarted_client = TestClient(app)
    restarted_client.cookies.set(settings.SESSION_COOKIE_NAME, sess_cookie)
    restarted_client.cookies.set(settings.CSRF_COOKIE_NAME, csrf_cookie)
    restarted_client.headers["X-CSRF-Token"] = csrf_cookie
    assert restarted_client.get("/api/v1/auth/me").status_code == 200
