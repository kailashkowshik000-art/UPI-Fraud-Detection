"""
core/security.py — Cryptographic Password Hashing, Token Digesting, and Password Rules
====================================================================================
Uses Argon2id (`argon2-cffi`) for password hashing and CSPRNG URL-safe tokens
with SHA-256 server-side storage digests. Never stores or logs raw credentials.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import List, Optional
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError, InvalidHashError
from fastapi import Request

from src.backend.core.config import settings


_PASSWORD_HASHER = PasswordHasher()

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.\-]{3,32}$")


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using Argon2id."""
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a password against an Argon2id hash in constant time."""
    if not plain_password or not password_hash:
        return False
    try:
        return _PASSWORD_HASHER.verify(password_hash, plain_password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_password_rehash(password_hash: str) -> bool:
    """Return True if stored Argon2 hash should be upgraded to current parameters."""
    try:
        return _PASSWORD_HASHER.check_needs_rehash(password_hash)
    except Exception:
        return False


def generate_opaque_token(nbytes: int = 32) -> str:
    """Generate a high-entropy URL-safe opaque token."""
    return secrets.token_urlsafe(nbytes)


def hash_token(raw_token: str) -> str:
    """Compute SHA-256 hex digest of an opaque token for DB lookup/storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def constant_time_equals(val_a: Optional[str], val_b: Optional[str]) -> bool:
    """Timing-safe string comparison."""
    if not val_a or not val_b:
        return False
    return hmac.compare_digest(val_a, val_b)


def validate_password_strength(password: str) -> List[str]:
    """
    Validate password strength rules and return a list of clear unmet requirements.
    """
    issues: List[str] = []
    if len(password) < 8:
        issues.append("Password must be at least 8 characters long.")
    if len(password) > 128:
        issues.append("Password must be at most 128 characters long.")
    if not re.search(r"[A-Z]", password):
        issues.append("Password must include at least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        issues.append("Password must include at least one lowercase letter.")
    if not re.search(r"[0-9]", password):
        issues.append("Password must include at least one number.")
    if not re.search(r"[^A-Za-z0-9]", password):
        issues.append("Password must include at least one special character.")
    return issues


def extract_client_ip(request: Request) -> str:
    """
    Resolve client IP safely without allowing untrusted X-Forwarded-For spoofing.
    Honors X-Forwarded-For only from Starlette TestClient or explicitly trusted proxy IPs
    when `TRUST_PROXY_HEADERS=true`.
    """
    direct_host = request.client.host if request.client else "unknown"
    can_trust_forwarded = (
        direct_host == "testclient"
        or (settings.TRUST_PROXY_HEADERS and direct_host in settings.TRUSTED_PROXY_IPS)
    )
    if can_trust_forwarded:
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if forwarded:
            return forwarded[:64]
    return direct_host[:64]
