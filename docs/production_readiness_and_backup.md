# Production Readiness, Security Operations & Database Recovery Runbook

## 1. Environment & Secret Configuration

Before starting the backend in production (`APP_ENV=production`), configure environment variables via your secret manager or `.env` (never commit real secrets to source control):

- **`APP_ENV=production`**: Disables development token previews (`development_preview` is never populated) and defaults `AUTH_COOKIE_SECURE=true` and `ENABLE_API_DOCS=false`.
- **`SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD` / `SMTP_FROM_EMAIL` / `SMTP_USE_TLS`**: Required in production for verification, password reset, and account recovery emails.
- **`CORS_ORIGINS` & `FRONTEND_BASE_URL`**: Set strictly to your HTTPS origin(s), never `*`.
- **`TRUST_PROXY_HEADERS` & `TRUSTED_PROXY_IPS`**: Leave `TRUST_PROXY_HEADERS=false` unless FastAPI runs behind a trusted TLS reverse proxy (`127.0.0.1`, nginx, ALB), preventing `X-Forwarded-For` rate-limit spoofing.
- **`DATABASE_URL`**: Use dedicated least-privilege PostgreSQL credentials stored outside version control.
- **`INTERNAL_SERVICE_API_KEY`**: Leave empty if unused; if enabled, use >= 32 random bytes.

## 2. First Administrator Provisioning

Public `/api/v1/auth/register` always creates `analyst` accounts and rejects custom roles (`422`). Provision the first administrator via CLI using environment or masked input:

```bash
python -m src.backend.cli.bootstrap_admin \
  --full-name "Platform Security Admin" \
  --username secadmin \
  --email secadmin@example.com
```

Duplicate CLI bootstrap attempts are blocked (`exit code 2`) and audited as `ADMIN_BOOTSTRAP_BLOCKED` in `auth_audit_logs`.

## 3. PostgreSQL Connection Pooling & Migrations

- SQLAlchemy uses `pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`, and `pool_recycle=1800` in [database.py](../src/backend/db/database.py).
- Always run schema upgrades before deploying new application code:

```bash
python -m alembic upgrade head
python -m alembic current
```

## 4. Database Backup & Restore Procedures

### Create a consistent compressed custom-format backup

```bash
pg_dump --format=custom --no-owner --no-privileges \
  --dbname="$DATABASE_URL" \
  --file="backups/upi_fraud_$(date -u +%Y%m%d_%H%M%S).dump"
```

### Restore into a clean target PostgreSQL database

```bash
createdb upi_fraud_detection_restored
pg_restore --clean --if-exists --no-owner --no-privileges \
  --dbname="postgresql://postgres:<password>@localhost:5432/upi_fraud_detection_restored" \
  backups/upi_fraud_YYYYMMDD_HHMMSS.dump
python -m alembic current
```

### Verify post-restore integrity

1. Confirm row counts across `users`, `transactions`, `predictions`, `fraud_alerts`, and `auth_audit_logs`.
2. Confirm `owner_user_id` foreign keys and `ck_users_role_valid` constraints remain intact.
3. Hit `GET /api/v1/health` and verify `database_connected: true` and `models_loaded: 6`.
