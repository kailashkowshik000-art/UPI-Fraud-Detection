"""
cli/bootstrap_admin.py — Secure First-Administrator Bootstrap CLI
=================================================================
Provisions the initial platform Administrator account directly into PostgreSQL
using Argon2id hashing and secure credential input (env var, stdin, or getpass).

Security properties:
- Refuses plain command-line password flags so secrets never appear in `ps` history.
- Refuses execution if any account with `role='admin'` already exists.
- Never stores or prints plaintext credentials.
- Records both successful and blocked bootstrap attempts in `auth_audit_logs`.

Usage examples:
  python -m src.backend.cli.bootstrap_admin --full-name "Security Admin" --username secadmin --email admin@example.com
  ADMIN_PASSWORD="..." python -m src.backend.cli.bootstrap_admin --full-name "Security Admin" --username secadmin --email admin@example.com --password-env ADMIN_PASSWORD
  cat secret.txt | python -m src.backend.cli.bootstrap_admin --full-name "Security Admin" --username secadmin --email admin@example.com --password-stdin
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import os
import sys
from typing import Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.backend.core.config import settings
from src.backend.core.security import (
    EMAIL_REGEX,
    USERNAME_REGEX,
    hash_password,
    validate_password_strength,
)
from src.backend.db.database import get_engine
from src.backend.db.models.auth import UserModel
from src.backend.services.auth_service import record_auth_audit
from sqlalchemy.orm import sessionmaker


class AdminBootstrapError(Exception):
    """Raised when bootstrap validation or security policy prevents creation."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def _validate_admin_inputs(full_name: str, username: str, email: str, password: str) -> tuple[str, str, str]:
    cleaned_name = " ".join((full_name or "").strip().split())
    if len(cleaned_name) < 2 or len(cleaned_name) > 120:
        raise AdminBootstrapError("Full name must be between 2 and 120 characters.", exit_code=1)

    cleaned_username = (username or "").strip().lower()
    if not USERNAME_REGEX.match(cleaned_username):
        raise AdminBootstrapError(
            "Username must be 3-32 characters using letters, numbers, underscores, hyphens, or dots.",
            exit_code=1,
        )

    cleaned_email = (email or "").strip().lower()
    if not EMAIL_REGEX.match(cleaned_email) or len(cleaned_email) > 255:
        raise AdminBootstrapError("A valid email address is required.", exit_code=1)

    strength_issues = validate_password_strength(password or "")
    if strength_issues:
        raise AdminBootstrapError("Password policy violation: " + " ".join(strength_issues), exit_code=1)

    return cleaned_name, cleaned_username, cleaned_email


def bootstrap_first_admin(
    db: Session,
    *,
    full_name: str,
    username: str,
    email: str,
    password: str,
) -> UserModel:
    """
    Create the initial administrator account if none exists.
    Records `ADMIN_BOOTSTRAPPED` or `ADMIN_BOOTSTRAP_BLOCKED` in `auth_audit_logs`.
    """
    cleaned_name, cleaned_username, cleaned_email = _validate_admin_inputs(
        full_name, username, email, password
    )

    existing_admin = (
        db.query(UserModel)
        .filter(func.lower(UserModel.role) == "admin")
        .first()
    )
    if existing_admin is not None:
        record_auth_audit(
            db,
            event_type="ADMIN_BOOTSTRAP_BLOCKED",
            outcome="DENIED",
            user_id=existing_admin.id,
            actor_user_id=None,
            details={
                "reason": "admin_already_exists",
                "attempted_username": cleaned_username,
                "attempted_email": cleaned_email,
            },
        )
        db.commit()
        raise AdminBootstrapError(
            "Bootstrap blocked: an administrator account already exists. "
            "Use an existing administrator account to manage additional roles.",
            exit_code=2,
        )

    duplicate = (
        db.query(UserModel)
        .filter(
            (func.lower(UserModel.email) == cleaned_email)
            | (func.lower(UserModel.username) == cleaned_username)
        )
        .first()
    )
    if duplicate is not None:
        record_auth_audit(
            db,
            event_type="ADMIN_BOOTSTRAP_BLOCKED",
            outcome="DENIED",
            user_id=duplicate.id,
            actor_user_id=None,
            details={
                "reason": "duplicate_email_or_username",
                "attempted_username": cleaned_username,
                "attempted_email": cleaned_email,
            },
        )
        db.commit()
        raise AdminBootstrapError(
            "Bootstrap blocked: an account with that email or username already exists.",
            exit_code=2,
        )

    now = datetime.now(timezone.utc)
    admin_user = UserModel(
        full_name=cleaned_name,
        username=cleaned_username,
        email=cleaned_email,
        password_hash=hash_password(password),
        role="admin",
        is_active=True,
        is_verified=True,
        require_password_reset=False,
        failed_login_attempts=0,
        locked_until=None,
        created_at=now,
        updated_at=now,
    )
    db.add(admin_user)
    db.flush()

    record_auth_audit(
        db,
        event_type="ADMIN_BOOTSTRAPPED",
        outcome="SUCCESS",
        user_id=admin_user.id,
        actor_user_id=admin_user.id,
        details={
            "username": admin_user.username,
            "role": admin_user.role,
            "source": "cli_bootstrap",
        },
    )
    db.commit()
    db.refresh(admin_user)
    return admin_user


def _read_password_securely(args: argparse.Namespace) -> str:
    if args.password_env:
        val = os.getenv(args.password_env, "")
        if not val:
            raise AdminBootstrapError(
                f"Environment variable '{args.password_env}' is empty or unset.",
                exit_code=1,
            )
        return val.rstrip("\r\n")

    if args.password_stdin:
        if sys.stdin is None:
            raise AdminBootstrapError("Standard input stream is unavailable.", exit_code=1)
        val = sys.stdin.readline()
        if not val:
            raise AdminBootstrapError("No password received from stdin.", exit_code=1)
        return val.rstrip("\r\n")

    first = getpass.getpass("Admin password: ")
    confirm = getpass.getpass("Confirm admin password: ")
    if first != confirm:
        raise AdminBootstrapError("Passwords do not match.", exit_code=1)
    return first


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Provision the first administrator account securely via Argon2id.",
    )
    parser.add_argument("--full-name", default=os.getenv("ADMIN_FULL_NAME", ""), help="Administrator full name")
    parser.add_argument("--username", default=os.getenv("ADMIN_USERNAME", ""), help="Administrator username")
    parser.add_argument("--email", default=os.getenv("ADMIN_EMAIL", ""), help="Administrator email address")

    pw_group = parser.add_mutually_exclusive_group()
    pw_group.add_argument(
        "--password-env",
        metavar="VAR_NAME",
        help="Read password securely from the specified environment variable.",
    )
    pw_group.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read password securely from standard input (first line).",
    )
    parser.add_argument(
        "--use-test-db",
        action="store_true",
        help="Target TEST_DATABASE_URL (or BOOTSTRAP_DATABASE_URL env) instead of DATABASE_URL.",
    )

    args = parser.parse_args(argv)

    full_name = args.full_name or input("Admin full name: ").strip()
    username = args.username or input("Admin username: ").strip()
    email = args.email or input("Admin email: ").strip()

    try:
        password = _read_password_securely(args)
        target_url = os.getenv("BOOTSTRAP_DATABASE_URL") or (
            settings.TEST_DATABASE_URL if args.use_test_db else settings.DATABASE_URL
        )
        engine = get_engine(target_url)
        SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        with SessionFactory() as db:
            admin = bootstrap_first_admin(
                db,
                full_name=full_name,
                username=username,
                email=email,
                password=password,
            )
            print(
                f"Administrator bootstrapped successfully: id={admin.id}, username={admin.username}, role={admin.role}"
            )
        return 0
    except AdminBootstrapError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
