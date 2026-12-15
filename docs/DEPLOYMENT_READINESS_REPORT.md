# Deployment Readiness Report

**Platform:** UPI Fraud Detection and Intelligence Platform  
**Assessment Date:** 2026-12-10  
**Verdict:** **NOT READY FOR PUBLIC INTERNET PRODUCTION** without completing infrastructure hardening and environment configuration below. Suitable for local academic demonstrations, offline grading, and controlled single-host staging.

---

## 1. Current Configuration & Blocker Audit

Direct inspection of `src/backend/core/config.py`, `src/backend/main.py`, `src/backend/db/database.py`, `src/backend/services/auth_service.py`, and non-secret `.env` posture confirmed the following deployment status:

| Control Area | Current Observed State | Production Requirement | Status |
| :--- | :--- | :--- | :--- |
| **`APP_ENV` & API Docs** | `APP_ENV=development`, `ENABLE_API_DOCS=True` | `APP_ENV=production`, `ENABLE_API_DOCS=false` (suppresses Swagger/ReDoc & dev token previews) | **BLOCKER** |
| **Database Credentials** | `DEFAULT_DB_PW_PRESENT=True` in `.env` | Rotate PostgreSQL credentials to strong secret-managed credentials (`postgres` least-privilege app role) | **BLOCKER** |
| **SMTP Email Relay** | `SMTP_CONFIGURED=False` (`SMTP_HOST=""`) | Provision TLS SMTP credentials (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, `SMTP_USE_TLS=true`) | **BLOCKER** |
| **HTTPS & Reverse Proxy** | `FRONTEND_BASE_URL=http://127.0.0.1:5173`, `CORS_ORIGINS` localhost HTTP only, `TRUST_PROXY_HEADERS=False` | Terminate TLS behind nginx / ALB, configure HTTPS origins in `CORS_ORIGINS` and `FRONTEND_BASE_URL`, enable `TRUST_PROXY_HEADERS=true` and strict `TRUSTED_PROXY_IPS` | **BLOCKER** |
| **Cookie Transport Security** | `AUTH_COOKIE_SECURE=False` | Enforce `AUTH_COOKIE_SECURE=true` (auto-defaults `true` when `APP_ENV=production` unless overridden) + HSTS (`Strict-Transport-Security`) | **BLOCKER** |
| **Distributed Rate Limiting** | Process-local `SlidingWindowRateLimiter` | Move login/recovery rate limiting to Redis or API-gateway WAF before running multiple workers/instances | **BLOCKER** |
| **Password & Token Security** | Argon2id (`argon2-cffi`), SHA-256 hashed session/reset/verification/recovery tokens, double-submit CSRF | Preserved and verified (`test_auth_stage16.py`, `test_recovery_phase17.py`) | **READY** |
| **Security Headers** | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/v1/auth*` | Verified active in HTTP responses | **READY** |
| **Upload & Traversal Guards** | `50 MB` streaming cap (`413`), Content-Type & extension check, NUL-byte scan, regex session/run ID validation | Verified (`test_security_reliability_phase19.py`) | **READY** |
| **PostgreSQL Pool & Migrations** | `pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`, Alembic head `f8a2b3c4d5e6` | Run `python -m alembic upgrade head` and configure scheduled `pg_dump` backups | **READY (Ops setup needed)** |
| **Async ML Lab Job Tracking** | In-process `ThreadPoolExecutor` `_jobs` dictionary (artifacts persisted on disk) | Migrate active job queue to Celery/Redis/RQ if multi-worker async lab jobs are needed | **LIMITATION** |

---

## 2. Production Hardening Checklist

Before exposing this application outside localhost:

1. **Provision Secret Environment Variables (Do Not Commit `.env`):**
   - Set `APP_ENV=production`, `DEBUG=False`, `ENABLE_API_DOCS=false`.
   - Set `AUTH_COOKIE_SECURE=true`.
   - Configure dedicated PostgreSQL connection strings (`DATABASE_URL`) with non-default passwords and TLS (`sslmode=require` if hosted).
   - Configure SMTP (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, `SMTP_USE_TLS=true`) so `development_preview` is never needed or returned.
   - Set `FRONTEND_BASE_URL` and `CORS_ORIGINS` strictly to your `https://` origin(s) — never `*`.
   - If using `INTERNAL_SERVICE_API_KEY`, supply >= 32 random characters; otherwise leave unset.
2. **Place Behind TLS Reverse Proxy:**
   - Terminate TLS 1.2+ at nginx, Caddy, or a cloud Load Balancer and forward `X-Forwarded-For` and `X-Forwarded-Proto`.
   - Set `TRUST_PROXY_HEADERS=true` and list exact proxy IPs in `TRUSTED_PROXY_IPS`.
3. **Bootstrap First Administrator Safely:**
   - Apply migrations: `python -m alembic upgrade head`.
   - Provision initial admin: `python -m src.backend.cli.bootstrap_admin --full-name "<Name>" --username <admin_user> --email <admin@domain>` (public `/api/v1/auth/register` strictly forces `analyst`).
4. **Scale & Persistence Hardening:**
   - Replace `SlidingWindowRateLimiter` with Redis-backed rate limiting when scaling beyond 1 Uvicorn worker.
   - Configure automated encrypted `pg_dump` backups and periodic restore drills per [production_readiness_and_backup.md](docs/production_readiness_and_backup.md).
   - Persist `results/workspace_sessions/` on durable shared storage if Dataset Studio / ML Lab runs are retained across container restarts.

---

## 3. Compliance & Accuracy Boundary Notice

All deployed Stage 6–14 ML models are trained exclusively on **synthetic UPI datasets**. They must **never** be represented as validated commercial banking fraud engines or connected to live NPCI/payment networks without independent institutional validation, legal compliance, and real transaction training data.
