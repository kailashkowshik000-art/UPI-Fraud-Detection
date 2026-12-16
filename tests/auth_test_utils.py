"""
tests/auth_test_utils.py — Shared Authenticated Test Client Helpers
====================================================================
Registers and signs in a real test user against the isolated PostgreSQL test
database (`TEST_DATABASE_URL`) so existing ML, DB, and Stage 15 test suites
exercise real HttpOnly cookie + CSRF authentication without bypassing auth.
"""

from __future__ import annotations

import uuid
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from src.backend.core.config import settings
from src.backend.db.database import get_engine
from src.backend.db.models import Base
from src.backend.db.models.auth import UserModel
from src.backend.db.seed import seed_model_registry


test_engine = get_engine(settings.TEST_DATABASE_URL)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def ensure_test_schema() -> None:
    Base.metadata.create_all(bind=test_engine)
    with test_engine.begin() as conn:
        for ddl in (
            "ALTER TABLE transactions ADD COLUMN IF NOT EXISTS batch_id VARCHAR(64)",
            "ALTER TABLE transactions ADD COLUMN IF NOT EXISTS workspace_id VARCHAR(64) NOT NULL DEFAULT 'private'",
            "ALTER TABLE transactions ADD COLUMN IF NOT EXISTS visibility VARCHAR(32) NOT NULL DEFAULT 'PRIVATE'",
            "ALTER TABLE transactions ADD COLUMN IF NOT EXISTS shared_with_user_ids JSON",
            "ALTER TABLE predictions ADD COLUMN IF NOT EXISTS analysis_user_id BIGINT REFERENCES users(id) ON DELETE SET NULL",
            "ALTER TABLE predictions ADD COLUMN IF NOT EXISTS batch_id VARCHAR(64)",
            "ALTER TABLE predictions ADD COLUMN IF NOT EXISTS workspace_id VARCHAR(64) NOT NULL DEFAULT 'private'",
            "ALTER TABLE fraud_alerts ADD COLUMN IF NOT EXISTS batch_id VARCHAR(64)",
        ):
            conn.execute(text(ddl))
    with TestSessionLocal() as session:
        seed_model_registry(session)


def make_test_db_override():
    ensure_test_schema()

    def _override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    return _override_get_db


def authenticate_test_client(
    client: TestClient,
    role: str = "analyst",
    verified: bool = False,
) -> dict:
    """
    Register and sign in a dedicated test user on `client`, storing session
    cookies on the TestClient jar and binding `X-CSRF-Token` header for writes.
    """
    ensure_test_schema()
    suffix = uuid.uuid4().hex[:10]
    email = f"test_auth_{suffix}@upi-test.local"
    username = f"usr_{suffix}"
    password = f"Str0ng!Pass_{suffix}"
    test_ip = f"10.0.{(int(suffix[:2], 16) % 250) + 1}.{(int(suffix[2:4], 16) % 250) + 1}"

    client.headers["X-Forwarded-For"] = test_ip

    reg_resp = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": f"Automated Test {role.title()}",
            "email": email,
            "username": username,
            "password": password,
            "confirm_password": password,
            "accept_terms": True,
        },
    )
    assert reg_resp.status_code == 201, f"Test user registration failed: {reg_resp.text}"

    if role != "analyst" or verified:
        with TestSessionLocal() as db:
            row = db.query(UserModel).filter(UserModel.username == username).first()
            assert row is not None
            row.role = role
            if verified:
                row.is_verified = True
            db.commit()

    login_resp = client.post(
        "/api/v1/auth/login",
        json={
            "identifier": email,
            "password": password,
            "remember_me": True,
        },
    )
    assert login_resp.status_code == 200, f"Test user login failed: {login_resp.text}"

    csrf_token = client.cookies.get(settings.CSRF_COOKIE_NAME)
    assert csrf_token, "Expected CSRF cookie on login response."
    client.headers["X-CSRF-Token"] = csrf_token
    user_info = login_resp.json().get("user") or {}
    user_id = user_info.get("id")
    setattr(client, "test_user_id", user_id)
    return {
        "user_id": user_id,
        "email": email,
        "username": username,
        "password": password,
        "role": user_info.get("role", role),
    }
