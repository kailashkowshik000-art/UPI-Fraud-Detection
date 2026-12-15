"""
tests/test_auth_stage16.py — Comprehensive Authentication & Security Test Suite
=============================================================================
Validates PostgreSQL user persistence, Argon2id hashing, duplicate rejection,
validation, email verification, session cookies, CSRF double-submit enforcement,
login rate limiting, account lockout, password recovery with expiring single-use
tokens, password change, logout session revocation, backend-restart persistence,
SMTP vs dev fallback rules, and private API 401 enforcement.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from src.backend.core.config import settings
from src.backend.core.security import hash_token, verify_password
from src.backend.db.database import get_engine
from src.backend.db.dependencies import get_db
from src.backend.db.models import (
    Base,
    EmailVerificationTokenModel,
    PasswordResetTokenModel,
    UserModel,
    UserSessionModel,
)
from src.backend.services.auth_service import rate_limiter


test_engine = get_engine(settings.TEST_DATABASE_URL)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(scope="module", autouse=True)
def setup_auth_test_db():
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


def _unique_creds():
    tag = uuid.uuid4().hex[:10]
    return {
        "full_name": f"Analyst {tag[:5]}",
        "email": f"analyst_{tag}@upi-security.local",
        "username": f"analyst_{tag}",
        "password": f"Secur3!Pass_{tag}",
    }


def _register_user(client: TestClient, creds: dict, ip: str = "10.10.1.1"):
    return client.post(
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


def _login_user(client: TestClient, identifier: str, password: str, remember_me: bool = False, ip: str = "10.10.1.2"):
    resp = client.post(
        "/api/v1/auth/login",
        headers={"X-Forwarded-For": ip},
        json={"identifier": identifier, "password": password, "remember_me": remember_me},
    )
    if resp.status_code == 200:
        csrf = client.cookies.get(settings.CSRF_COOKIE_NAME)
        if csrf:
            client.headers["X-CSRF-Token"] = csrf
    return resp


def test_direct_api_access_without_authentication_is_rejected(client):
    """Every private backend route must return 401 when called unauthenticated."""
    private_gets = [
        "/api/v1/auth/me",
        "/api/v1/models",
        "/api/v1/models/optimized_lightgbm_app",
        "/api/v1/transactions",
        "/api/v1/predictions",
        "/api/v1/alerts",
        "/api/v1/analytics/summary",
        "/api/v1/datasets",
        "/api/v1/supervised/datasets",
        "/api/v1/unsupervised/datasets",
    ]
    for path in private_gets:
        r = client.get(path)
        assert r.status_code == 401, f"Expected 401 on unauthenticated GET {path}, got {r.status_code}"

    private_posts = [
        ("/api/v1/predict", {"transaction": {}}),
        ("/api/v1/predict/batch", {"transactions": []}),
        ("/api/v1/explain", {"transaction": {}}),
        ("/api/v1/auth/change-password", {"current_password": "a", "new_password": "b", "confirm_new_password": "b"}),
    ]
    for path, body in private_posts:
        r = client.post(path, json=body)
        assert r.status_code == 401, f"Expected 401 on unauthenticated POST {path}, got {r.status_code}"

    # Health check remains public readiness endpoint
    h = client.get("/api/v1/health")
    assert h.status_code == 200


def test_registration_validation_and_duplicate_checks(client, db_session, caplog):
    """Validates registration, Argon2id hashing, non-logging of secrets, and duplicate rejections."""
    creds = _unique_creds()
    with caplog.at_level(logging.DEBUG):
        resp = _register_user(client, creds)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["success"] is True
    assert body["user"]["email"] == creds["email"].lower()
    assert body["user"]["is_verified"] is False
    assert "password_hash" not in body["user"]
    assert creds["password"] not in caplog.text

    # Verify PostgreSQL user record & Argon2id hash
    user = db_session.query(UserModel).filter(UserModel.email == creds["email"].lower()).first()
    assert user is not None
    assert user.password_hash != creds["password"]
    assert user.password_hash.startswith("$argon2id$")
    assert verify_password(creds["password"], user.password_hash) is True

    # Duplicate email rejection
    dup_email = _unique_creds()
    dup_email["email"] = creds["email"].upper()
    r_dup_email = _register_user(client, dup_email, ip="10.10.1.3")
    assert r_dup_email.status_code == 409
    assert "email" in r_dup_email.json()["error"]["message"].lower()

    # Duplicate username rejection
    dup_user = _unique_creds()
    dup_user["username"] = creds["username"].upper()
    r_dup_user = _register_user(client, dup_user, ip="10.10.1.4")
    assert r_dup_user.status_code == 409
    assert "username" in r_dup_user.json()["error"]["message"].lower()

    # Invalid email & weak password validation
    r_bad_email = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Bad User",
            "email": "not-an-email",
            "username": "bad_user_1",
            "password": "Str0ng!Password",
            "confirm_password": "Str0ng!Password",
            "accept_terms": True,
        },
    )
    assert r_bad_email.status_code == 422

    r_weak_pw = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Weak Pass",
            "email": f"weak_{uuid.uuid4().hex[:6]}@upi.local",
            "username": f"weak_{uuid.uuid4().hex[:6]}",
            "password": "password",
            "confirm_password": "password",
            "accept_terms": True,
        },
    )
    assert r_weak_pw.status_code == 422


def test_email_verification_and_resend(client, db_session):
    """Validates single-use email verification tokens and expired token rejection."""
    creds = _unique_creds()
    reg = _register_user(client, creds)
    assert reg.status_code == 201
    dev = reg.json()["development_preview"]
    assert dev is not None and dev["verification_token"]
    tok = dev["verification_token"]

    # Verify with valid token
    ver = client.post("/api/v1/auth/verify-email", json={"token": tok})
    assert ver.status_code == 200
    assert ver.json()["user"]["is_verified"] is True

    # Single-use: reusing token fails
    reuse = client.post("/api/v1/auth/verify-email", json={"token": tok})
    assert reuse.status_code == 400

    # Expired token fails cleanly
    creds2 = _unique_creds()
    reg2 = _register_user(client, creds2, ip="10.10.2.1")
    tok2 = reg2.json()["development_preview"]["verification_token"]
    row = (
        db_session.query(EmailVerificationTokenModel)
        .filter(EmailVerificationTokenModel.token_hash == hash_token(tok2))
        .first()
    )
    row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    db_session.commit()

    exp_resp = client.post("/api/v1/auth/verify-email", json={"token": tok2})
    assert exp_resp.status_code == 400
    assert "expired" in exp_resp.json()["error"]["message"].lower()

    # Resend generates new working token
    resend = client.post(
        "/api/v1/auth/resend-verification",
        headers={"X-Forwarded-For": "10.10.2.2"},
        json={"email": creds2["email"]},
    )
    assert resend.status_code == 200
    new_tok = resend.json()["development_preview"]["verification_token"]
    assert new_tok != tok2
    ver2 = client.post("/api/v1/auth/verify-email", json={"token": new_tok})
    assert ver2.status_code == 200
    assert ver2.json()["user"]["is_verified"] is True


def test_login_session_persistence_csrf_and_logout(client, db_session):
    """Tests email/username login, /auth/me hydration, CSRF protection, restart persistence, and logout."""
    creds = _unique_creds()
    assert _register_user(client, creds, ip="10.10.3.1").status_code == 201

    # Login by username
    login_resp = _login_user(client, creds["username"], creds["password"], remember_me=True, ip="10.10.3.2")
    assert login_resp.status_code == 200
    session_cookie = client.cookies.get(settings.SESSION_COOKIE_NAME)
    csrf_cookie = client.cookies.get(settings.CSRF_COOKIE_NAME)
    assert session_cookie and csrf_cookie

    # Raw session token never stored directly in DB
    db_sess = db_session.query(UserSessionModel).filter(
        UserSessionModel.token_hash == hash_token(session_cookie)
    ).first()
    assert db_sess is not None
    assert db_sess.token_hash != session_cookie
    assert db_sess.revoked_at is None

    # Protected endpoints succeed when authenticated
    me_resp = client.get("/api/v1/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == creds["email"]

    models_resp = client.get("/api/v1/models")
    assert models_resp.status_code == 200

    # CSRF check: cookie without X-CSRF-Token on POST must be rejected (403)
    from src.backend.main import app
    no_csrf_client = TestClient(app)
    no_csrf_client.cookies.set(settings.SESSION_COOKIE_NAME, session_cookie)
    no_csrf_client.cookies.set(settings.CSRF_COOKIE_NAME, csrf_cookie)
    csrf_fail = no_csrf_client.post("/api/v1/explain", json={"transaction": {}})
    assert csrf_fail.status_code == 403

    # Simulate backend restart: fresh TestClient(app) using persisted session cookie in PostgreSQL
    restarted_client = TestClient(app)
    restarted_client.cookies.set(settings.SESSION_COOKIE_NAME, session_cookie)
    restarted_client.cookies.set(settings.CSRF_COOKIE_NAME, csrf_cookie)
    restarted_client.headers["X-CSRF-Token"] = csrf_cookie
    assert restarted_client.get("/api/v1/auth/me").status_code == 200

    # Logout revokes DB session and clears access
    logout_resp = restarted_client.post("/api/v1/auth/logout")
    assert logout_resp.status_code == 200
    db_session.refresh(db_sess)
    assert db_sess.revoked_at is not None

    assert restarted_client.get("/api/v1/auth/me").status_code == 401
    assert restarted_client.get("/api/v1/models").status_code == 401


def test_wrong_password_lockout_and_rate_limiting(client, monkeypatch):
    """Tests incorrect password handling, 5-attempt account lockout, and login rate limiting."""
    creds = _unique_creds()
    assert _register_user(client, creds, ip="10.10.4.1").status_code == 201

    # 4 failed attempts -> 401
    for i in range(settings.MAX_FAILED_LOGIN_ATTEMPTS - 1):
        r = _login_user(client, creds["email"], "WrongPass!99", ip=f"10.10.4.{10 + i}")
        assert r.status_code == 401

    # 5th failed attempt -> 423 Locked
    r_lock = _login_user(client, creds["email"], "WrongPass!99", ip="10.10.4.20")
    assert r_lock.status_code == 423
    assert "locked" in r_lock.json()["error"]["message"].lower()

    # Even correct password rejected while locked
    r_during_lock = _login_user(client, creds["email"], creds["password"], ip="10.10.4.21")
    assert r_during_lock.status_code == 423

    # Rate limiting enforcement (same IP rapid burst)
    monkeypatch.setattr(settings, "AUTH_LOGIN_RATE_LIMIT_MAX", 3)
    burst_ip = "10.10.99.99"
    for _ in range(3):
        res = client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": burst_ip},
            json={"identifier": "nonexistent@upi.local", "password": "BadPassword!1"},
        )
        assert res.status_code == 401
    r_rate = client.post(
        "/api/v1/auth/login",
        headers={"X-Forwarded-For": burst_ip},
        json={"identifier": "nonexistent@upi.local", "password": "BadPassword!1"},
    )
    assert r_rate.status_code == 429
    assert "Retry-After" in r_rate.headers


def test_password_recovery_expiration_and_change_password(client, db_session):
    """Tests forgot-password, expired token rejection, reset-password, session revocation, and change-password."""
    creds = _unique_creds()
    assert _register_user(client, creds, ip="10.10.5.1").status_code == 201
    assert _login_user(client, creds["email"], creds["password"], ip="10.10.5.2").status_code == 200
    assert client.get("/api/v1/auth/me").status_code == 200

    # Forgot password (known & unknown email both return neutral 200)
    fp_unknown = client.post(
        "/api/v1/auth/forgot-password",
        headers={"X-Forwarded-For": "10.10.5.3"},
        json={"email": "nobody_unknown@upi.local"},
    )
    assert fp_unknown.status_code == 200
    assert fp_unknown.json()["development_preview"] is None

    fp = client.post(
        "/api/v1/auth/forgot-password",
        headers={"X-Forwarded-For": "10.10.5.4"},
        json={"email": creds["email"]},
    )
    assert fp.status_code == 200
    reset_tok = fp.json()["development_preview"]["reset_token"]
    assert reset_tok

    # Validate active reset token
    val_ok = client.get("/api/v1/auth/reset-password/validate", params={"token": reset_tok})
    assert val_ok.status_code == 200
    assert val_ok.json()["valid"] is True

    # Reset password -> succeeds and revokes prior session
    new_pw = "N3wStrong!Pass_987"
    rst = client.post(
        "/api/v1/auth/reset-password",
        json={"token": reset_tok, "new_password": new_pw, "confirm_new_password": new_pw},
    )
    assert rst.status_code == 200

    # Old session was revoked on password reset
    assert client.get("/api/v1/auth/me").status_code == 401

    # Single-use check: reusing token fails
    assert client.get("/api/v1/auth/reset-password/validate", params={"token": reset_tok}).json()["valid"] is False
    assert (
        client.post(
            "/api/v1/auth/reset-password",
            json={"token": reset_tok, "new_password": new_pw, "confirm_new_password": new_pw},
        ).status_code
        == 400
    )

    # Expired token test
    fp2 = client.post(
        "/api/v1/auth/forgot-password",
        headers={"X-Forwarded-For": "10.10.5.5"},
        json={"email": creds["email"]},
    )
    exp_tok = fp2.json()["development_preview"]["reset_token"]
    tok_row = (
        db_session.query(PasswordResetTokenModel)
        .filter(PasswordResetTokenModel.token_hash == hash_token(exp_tok))
        .first()
    )
    tok_row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    db_session.commit()
    assert client.get("/api/v1/auth/reset-password/validate", params={"token": exp_tok}).json()["valid"] is False
    assert (
        client.post(
            "/api/v1/auth/reset-password",
            json={"token": exp_tok, "new_password": new_pw, "confirm_new_password": new_pw},
        ).status_code
        == 400
    )

    # Old password fails, new password succeeds, and change-password updates hash cleanly
    assert _login_user(client, creds["email"], creds["password"], ip="10.10.5.6").status_code == 401
    assert _login_user(client, creds["email"], new_pw, ip="10.10.5.7").status_code == 200

    pw_final = "F1nalStrong!Pass_654"
    chg = client.post(
        "/api/v1/auth/change-password",
        json={
            "current_password": new_pw,
            "new_password": pw_final,
            "confirm_new_password": pw_final,
        },
    )
    assert chg.status_code == 200
    assert client.get("/api/v1/auth/me").status_code == 200


def test_production_never_exposes_dev_tokens_and_service_key_is_narrowly_scoped(client, monkeypatch):
    """Production mode without SMTP never exposes tokens; X-Service-Key only works when explicitly configured."""
    creds = _unique_creds()
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "SMTP_HOST", "")
    monkeypatch.setattr(settings, "SMTP_FROM_EMAIL", "")

    r_prod = _register_user(client, creds, ip="10.10.6.1")
    assert r_prod.status_code == 503
    assert "verification_token" not in r_prod.text

    # Unconfigured service key always fails 401
    monkeypatch.setattr(settings, "INTERNAL_SERVICE_API_KEY", "")
    assert client.get("/api/v1/models", headers={"X-Service-Key": "anything"}).status_code == 401

    # Explicitly configured service key works only on exact match
    monkeypatch.setattr(settings, "INTERNAL_SERVICE_API_KEY", "srv_test_explicit_key_8899")
    assert client.get("/api/v1/models", headers={"X-Service-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/models", headers={"X-Service-Key": "srv_test_explicit_key_8899"}).status_code == 200
