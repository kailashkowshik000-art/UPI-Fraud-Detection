# Phase 20.6 – Final Integration Audit

**Platform:** UPI Fraud Detection and Intelligence Platform  
**Audit Date:** 2026-12-10  
**Scope:** Read-only full-project structural, integration, security, and readiness inventory prior to end-to-end QA, benchmarking, regression execution, and release documentation.

---

## 1. Completed Components Inventory

### 1.1 Backend (`src/backend/`)
- **Entrypoint & Security Middleware (`main.py`, `middleware/auth.py`, `middleware/error_handler.py`):** FastAPI application (`UPI Fraud Detection API` v1.0.0) with lifespan preloading of 6 frozen models & Platt calibrators, security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/v1/auth*`), strict `CORS_ORIGINS` allowlist with `allow_credentials=True`, HTTP-only cookie + double-submit `X-CSRF-Token` validation (`require_authenticated_user`, `require_authenticated_principal`), and optional `INTERNAL_SERVICE_API_KEY`.
- **API Routers (`src/backend/api/router.py`):**
  - Public: `/api/v1/health`, `/api/v1/auth/*` (registration, login, logout, password/username/account recovery, email verification).
  - Authenticated (`Depends(require_authenticated_principal)`): `/models`, `/predict`, `/predict/batch`, `/explain`, `/transactions`, `/predictions`, `/alerts`, `/analytics`, `/datasets`, `/supervised`, `/unsupervised`.
  - Admin-only (`Depends(require_admin_user)`): `/auth/admin/users`, `/auth/admin/users/{id}/status`, `/auth/admin/users/{id}/role`, `/auth/admin/recovery-requests`, `/auth/admin/recovery-requests/{id}/decision`, `/auth/admin/audit-logs`.
- **Services (`src/backend/services/`):** `auth_service.py`, `admin_user_service.py`, `recovery_service.py`, `email_service.py`, `dataset_service.py`, `prediction_service.py`, `batch_service.py`, `explanation_service.py`, `persistence_service.py`, `preprocessing_service.py`, `model_service.py`, `supervised_service.py`, `unsupervised_service.py`.
- **CLI & Bootstrap (`src/backend/cli/bootstrap_admin.py`):** Secure Argon2id first-administrator bootstrap CLI blocking duplicate admin creation and writing `auth_audit_logs`.

### 1.2 PostgreSQL Database & Migrations (`alembic/`, `src/backend/db/`)
- **Migrations (Head `f8a2b3c4d5e6`):**
  1. `b4fa422d39da` — Initial relational tables (`transactions`, `predictions`, `fraud_alerts`, `model_registry`, `system_logs`).
  2. `c2a7e9b1d4f8` — `raw_feature_snapshot` and `explanation_json` persistence columns.
  3. `d4e8a1c3b7f2` — Authentication tables (`users`, `user_sessions`, `password_reset_tokens`, `email_verification_tokens`).
  4. `e7f9c2a4d1b3` — Phase 17 recovery/audit tables (`account_recovery_tokens`, `account_recovery_requests`, `auth_audit_logs`, lockout & reset flags).
  5. `f8a2b3c4d5e6` — Phase 18 RBAC role column & `owner_user_id` multi-user data isolation foreign keys.
- **Connection Pooling (`src/backend/db/database.py`):** SQLAlchemy engine with `pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`, `pool_recycle=1800`.

### 1.3 Research ML Pipelines & Frozen Artifacts (`simulation/`, `src/`, `models/`, `results/`, `configs/`, `dataset/`)
- **Synthetic 2026 Research Corpus (`dataset/synthetic_2026/`):**
  - `raw/upi_synthetic_200k.csv` (`200,000` rows, `57` columns: `47` ML schema features + metadata/post-outcome quarantined fields).
  - Chronological processed splits: `train_original.csv` (`140,000` rows), `train_smotenc.csv`, `validation.csv` (`30,000` rows), `test.csv` (`30,000` rows), and independent holdout `stage8_independent/upi_synthetic_stage8_34k.csv` (`34,000` rows, `57` columns).
  - Frozen Stage 6/7/9 production models & calibrators loaded from `results/stage6/models/` (`optimized_lightgbm_app` threshold `0.16`, `optimized_catboost_combined` threshold `0.95`, plus secondary XGBoost/CatBoost/LightGBM variants) and `results/stage7/configurations/`.
- **Isolated Custom 80K/20K Pre-Authorization Pipeline (`dataset/custom_80k_20k/`, `src/custom_80k_20k/`, `models/custom_80k_20k/`):**
  - Strictly separated `38`-column pre-authorization schema (`upi_fraud_train_80k.csv` = `80,000` rows, `upi_fraud_demo_20k.csv` = `20,000` rows) with independent Tier 1 & Tier 2 CatBoost champions & Platt calibrators.
  - Note: `upi_demo_500_transactions.csv` is referenced in `SEALED_HOLDOUT_EXACT_NAMES` inside `src/ml_lab/supervised_lab.py` / `unsupervised_lab.py` as a blocked filename, but does not reside on disk in `dataset/`.
- **Isolated ML Labs (`src/ml_lab/`):**
  - `supervised_lab.py`: Trains Logistic Regression, Decision Tree, LightGBM, XGBoost, and CatBoost on eligible cleaned datasets; blocks sealed holdouts (`upi_fraud_demo_20k.csv`, `upi_synthetic_stage8_34k.csv`, `test.csv`, `validation.csv`) and quarantines post-outcome leakage fields (`Fraud_Type`, `Transaction_Status`, IDs, timestamps).
  - `unsupervised_lab.py`: Runs `local_outlier_factor`, `dbscan`, `pca_reconstruction`, and `one_class_svm` strictly label-free (`Fraud_Label` quarantined from feature matrices); omits `IsolationForest` due to Windows host Application Control block on `sklearn.ensemble._hist_gradient_boosting.histogram`.
  - `explanation_mapper.py`: Plain-English SHAP narrative translation built over exact TreeSHAP values and raw feature snapshots.

### 1.4 Frontend Application (`frontend/src/`)
- **Stack:** React `19.3.1`, TypeScript `~7.0.2`, Vite `8.3.6`, Tailwind CSS `v4.3.5`, React Router `7.18.5`, Axios `1.21.1`, Recharts `3.10.1`, Three.js `0.187.0` (`@react-three/fiber` / `@react-three/drei`), Lucide icons.
- **Pages (24 pages):** Public auth & recovery (`LoginPage`, `RegisterPage`, `ForgotPasswordPage`, `ResetPasswordPage`, `VerifyEmailPage`, `RecoverUsernamePage`, `AccountRecoveryPage`), Overview & Topology (`Dashboard`, `TransactionNetwork`), Transaction Intelligence (`Transactions`, `FraudDetection`, `BatchAnalysis`, `PaymentInstruments`), ML & Explainability (`DatasetManagement`, `SupervisedLab`, `UnsupervisedLab`, `ModelAnalytics`, `Explainability`), Financial Crime Operations (`Investigations`, `Alerts`), Governance (`AdminDashboardPage`, `SystemStatus`, `ProfilePage`, `UnauthorizedPage`).

---

## 2. Integration Dependencies

1. **PostgreSQL 16+ Server:** Required at `DATABASE_URL` (`upi_fraud_detection`) and `TEST_DATABASE_URL` (`upi_fraud_detection_test`) for auth sessions, users, audit logs, recovery requests, transactions, predictions, and alerts.
2. **File-System ML Artifacts:** Backend startup requires `results/stage6/models/`, `results/stage7/configurations/`, and `dataset/synthetic_2026/processed/{preprocessing_metadata.json,feature_mapping.json}`; ML labs & Dataset Studio write isolated sessions under `results/workspace_sessions/`.
3. **Vite Dev Proxy / Reverse Proxy (`withCredentials: true`):** Frontend relies on same-origin `/api/v1` proxy or CORS allowlist with `upi_session` HttpOnly cookie + `upi_csrf` cookie echoed via `X-CSRF-Token`.
4. **Optional SMTP Relay:** Transactional emails fall back to development preview payloads (`APP_ENV != production`) unless `SMTP_HOST` and `SMTP_FROM_EMAIL` are configured.

---

## 3. Known Limitations & Technical Debt

| Area | Observation | Impact |
| :--- | :--- | :--- |
| **Synthetic Training Data** | Both `synthetic_2026` (200K/34K) and `custom_80k_20k` (80K/20K) are synthetic simulations with zero real NPCI/banking logs. | Metrics demonstrate synthetic benchmark behavior, not real-world commercial fraud accuracy. |
| **In-Memory Rate Limiter** | `SlidingWindowRateLimiter` in `src/backend/services/auth_service.py` stores sliding windows in process memory. | Does not synchronize across multiple Uvicorn/Gunicorn workers or horizontally scaled containers without Redis/gateway rate limiting. |
| **In-Memory Async Lab Job Registry** | `SupervisedService._jobs` and `UnsupervisedService._jobs` track active background progress in memory (completed artifacts persist on disk). | Mid-run server restarts lose in-flight polling state for active lab jobs. |
| **Audit & User Query Buffer (`limit=200`)** | Admin Audit Log Viewer (`listAuditLogs(200)`) and User Directory (`limit=200`) filter over the loaded server buffer. | Deployments exceeding 200 accounts/logs require server-side offset pagination or filtered queries for deep history. |
| **Pre-Existing `oxlint` Warnings** | `28` warnings remain in unrelated frontend components (React Compiler hook/Fast Refresh hints), with `0` errors. | Does not break builds; zero warnings exist in Phase 20.5D admin files. |
| **Deprecated Legacy Tests** | `tests/test_phase4.py`, `test_phase6.py`, `test_phase7.py`, `test_phase8.py` expect `dataset/phase4_test.csv`, which was archived to `archive/legacy_datasets/phase4_test.csv`. | Excluded from active CI/regression runs; replaced by `test_backend.py`, `test_explanations_stage15.py`, and Stage 6–9 verification scripts in `simulation/`. |

---

## 4. Potential Regressions to Verify in Steps 2–9

1. Multi-user data isolation (`owner_user_id`) across predictions, alerts, datasets, supervised runs, unsupervised runs, and legacy `NULL`-owner rows.
2. Schema isolation between `synthetic_2026_47_features` (`93`/`95` engineered features), `custom_80k_20k_38_columns`, and generic CSVs.
3. Sealed holdout blocking (`upi_fraud_demo_20k.csv`, `upi_synthetic_stage8_34k.csv`, `test.csv`, `validation.csv`) and `Fraud_Label` exclusion in Unsupervised Lab.
4. Cross-page RBAC restrictions across `Admin`, `Analyst`, and `Viewer` roles in both direct API calls and React navigation.

---

## 5. Production Deployment Blockers (Current Runtime Inspection)

Verified directly from `src/backend/core/config.py` and `.env` (without exposing credential values):
1. `APP_ENV` is currently **`development`** (`ENABLE_API_DOCS=True`).
2. `DATABASE_URL` currently matches the local default credential pattern (`DEFAULT_DB_PW_PRESENT=True`).
3. **SMTP is unconfigured** (`SMTP_CONFIGURED=False`).
4. **HTTPS / Reverse Proxy TLS is unconfigured** (`FRONTEND_BASE_URL=http://127.0.0.1:5173`, `CORS_ORIGINS` contains HTTP localhost origins only, `TRUST_PROXY_HEADERS=False`).
5. `AUTH_COOKIE_SECURE` is currently **`False`** (HTTP local development mode).
6. In-memory rate limiting (`SlidingWindowRateLimiter`) requires shared Redis/API-gateway enforcement for multi-worker or multi-instance production deployments.
