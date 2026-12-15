# UPI Fraud Detection & Intelligence Platform — Final Project Documentation

**Project Scope:** Research-Grade Explainable Machine Learning & Financial Crime Intelligence Platform  
**Status:** Application-Complete for Academic Demonstration & Evaluation (Local Development Configuration)

---

## 1. System Architecture Overview

The platform is organized as a modular three-tier web architecture with isolated machine learning research and experimentation pipelines:

```text
+-----------------------------------------------------------------------------+
| React 19 + TypeScript + Vite Frontend (frontend/src/)                       |
| - AuthProvider + RoleGuard + CommandFilterProvider + ToastProvider          |
| - 24 Pages across Auth, Overview/3D Network, Scoring, ML Labs, Investigations |
|   & Governance (/admin)                                                     |
+--------------------------------------+--------------------------------------+
                                       | Axios /api/v1 + HttpOnly Cookie + X-CSRF-Token
                                       v
+-----------------------------------------------------------------------------+
| FastAPI Application Tier (src/backend/)                                     |
| - Security Headers, CORS Allowlist, Lifespan Frozen Model Registry (6 GBDTs)|
| - Auth, Recovery & RBAC Middleware (Admin / Analyst / Viewer + Service Key) |
| - Inference, Vectorized TreeSHAP + Plain-English Mapper, Dataset Studio,    |
|   Supervised Lab & Unsupervised Lab Engines                                 |
+-------------------+----------------------------------+----------------------+
                    | SQLAlchemy 2.0 (pool_size=10)    | File-System Isolation
                    v                                  v
+----------------------------------+  +---------------------------------------+
| PostgreSQL 16+ (Alembic f8a2...) |  | Research & Workspace Storage          |
| - users, user_sessions, tokens   |  | - results/stage6/models (Frozen)      |
| - auth_audit_logs, recovery reqs |  | - results/stage7/configurations       |
| - transactions, predictions,     |  | - models/custom_80k_20k (Tier 1/2)    |
|   fraud_alerts, model_registry   |  | - results/workspace_sessions (Studio) |
+----------------------------------+  +---------------------------------------+
```

---

## 2. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend UI** | React `19.3.1`, TypeScript `~7.0.2`, Vite `8.3.6`, Tailwind CSS `v4.3.5`, React Router `7.18.5` |
| **Visualizations & 3D** | Recharts `3.10.1`, Three.js `0.187.0` (`@react-three/fiber` `^9.8.2`, `@react-three/drei` `^10.7.9`), Lucide React |
| **HTTP & Lint** | Axios `1.21.1`, `oxlint` `^1.90.0` |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn, SQLAlchemy 2.0, Alembic, `python-dotenv` |
| **Security & Auth** | `argon2-cffi` (Argon2id), CSPRNG URL-safe tokens + SHA-256 DB digests, HttpOnly cookies + double-submit CSRF |
| **Database** | PostgreSQL (`psycopg` driver) |
| **Machine Learning** | `scikit-learn >= 1.3`, `lightgbm >= 4.0`, `xgboost >= 2.0`, `catboost >= 1.2`, `imbalanced-learn`, `optuna`, `shap >= 0.43`, `pandas`, `numpy`, `scipy`, `joblib` |
| **Testing** | `pytest` (`9.1.1`), FastAPI `TestClient`, Playwright / browser E2E verification |

---

## 3. Module Descriptions

### 3.1 Frontend Modules (`frontend/src/`)
- **Design System (`components/common/`, `index.css`):** Dark AML palette (`#071321` base, `#0B1B2B` sidebar, `#102438` panels, `#142B40` elevated panels, `#243C52` borders, `#00BFA5` teal, `#22B8CF` cyan, `#F0A44B` amber, `#EF5350` red, `#EAF0F5` / `#8FA3B8` text), `PageHeader`, `SectionCard`, `StatCard`, `DataTable`, `Pagination`, `ConfirmDialog`, `ToastProvider`, `Skeleton`, `Badge`, `EmptyState`, `ErrorBanner`.
- **Shell & Routing (`components/layout/AppLayout.tsx`, `navigationConfig.ts`, `App.tsx`):** Collapsible sidebar, route-aware breadcrumbs, dynamic `document.title`, mobile navigation drawer, and `RoleGuard` route protection.
- **Core Intelligence Pages:**
  - `Dashboard.tsx`: KPI telemetry, quick actions, embedded **3D UPI Transaction Network**, volume/trend charts, severity/channel breakdowns, recent transactions & alerts, embedded scoring, and Stage 8 benchmark cards.
  - `FraudDetection.tsx` & `TransactionScoringWorkspace.tsx`: Single transaction risk evaluation with preset attack scenarios (`F01` ATO, `F02` Phishing, etc.) and plain-English explanations.
  - `BatchAnalysis.tsx`: RFC 4180 CSV batch scoring (up to `1,000` rows per request) with vectorized SHAP reasons and CSV export.
  - `Explainability.tsx` & `HumanExplanationCard.tsx`: Plain-English fraud findings ("Why was this transaction flagged?", "What caught our attention?", "What should you do next?") paired with optional technical TreeSHAP waterfall / log-odds audit charts.
  - `DatasetManagement.tsx`: Schema detection (`synthetic_2026_47_features`, `custom_80k_20k_38_columns`, `generic_csv`), deterministic deduplication/cleaning, diff preview, and cleaned CSV download.
  - `SupervisedLab.tsx` & `UnsupervisedLab.tsx`: Isolated model training (`Logistic Regression`, `Decision Tree`, `LightGBM`, `XGBoost`, `CatBoost`) and label-free anomaly detection (`LOF`, `DBSCAN`, `PCA Reconstruction Error`, `One-Class SVM`).
  - `Investigations.tsx`, `IncidentDossier.tsx` & `Alerts.tsx`: Case triage, Sections A–E Incident Dossier (Overview, Risk Assessment, TreeSHAP Evidence, Related Entities, Investigation Timeline), grounded analyst recommendations, and status workflows.
  - `TransactionNetwork.tsx` & `TransactionNetworkPanel.tsx`: Shared interactive Three.js 3D WebGL / 2D fallback network graph with filtering, entity intelligence metrics, and edge inspection.
  - `AdminDashboardPage.tsx`: Overview feeds, confirmation-gated User Management (`AdminOverviewPanel`, `UserManagementPanel`), Recovery queue (`RecoveryManagementPanel`), and Audit Log viewer (`AuditLogViewerPanel`).

### 3.2 Backend Modules (`src/backend/`)
- `api/routes/`: `health.py`, `auth.py`, `model_info.py`, `prediction.py`, `batch.py`, `explanation.py`, `transactions.py`, `predictions_history.py`, `alerts.py`, `analytics.py`, `datasets.py`, `supervised.py`, `unsupervised.py`.
- `services/`: Business logic for inference (`prediction_service.py`, `batch_service.py`, `explanation_service.py`), data persistence (`persistence_service.py`), CSV cleaning (`dataset_service.py`), ML labs (`supervised_service.py`, `unsupervised_service.py`), auth & recovery (`auth_service.py`, `recovery_service.py`, `admin_user_service.py`, `email_service.py`).
- `core/`: `config.py` (settings, model registry), `model_loader.py` (frozen model + calibrator loader), `security.py` (Argon2id, token hashing, password rules, IP extraction), `logging_config.py`.
- `cli/bootstrap_admin.py`: Secure first-admin provisioning CLI.

---

## 4. Datasets & ML Methodology (Synthetic vs. Real-World Boundary)

1. **Research Corpus (`dataset/synthetic_2026/`):**
   - `upi_synthetic_200k.csv`: `200,000` synthetic transactions across 180 simulated days (`57` raw columns -> `47` causal/application/network ML features + quarantined post-outcome/ID metadata; `2.0%` controlled fraud prevalence across scenarios `F01`–`F08`, `500` each).
   - Chronological splits: `train_original.csv` (`140,000`), `validation.csv` (`30,000`), `test.csv` (`30,000`), plus independent holdout `upi_synthetic_stage8_34k.csv` (`34,000` rows).
   - **6 Frozen Models (`results/stage6/models/` & `results/stage7/configurations/`):** LightGBM, XGBoost, CatBoost in both **Application-Only (`93` features)** and **Combined Clearing-House (`95` features)** variants, Platt-calibrated (`p_cal`) with cost-optimized decision thresholds (Champion PSP default `optimized_lightgbm_app` threshold `0.16`; Combined CatBoost champion threshold `0.95`).
2. **Custom 80K/20K Pre-Auth Pipeline (`dataset/custom_80k_20k/`):**
   - Strictly isolated `38`-column pre-authorization schema (`upi_fraud_train_80k.csv`: `80,000` rows; `upi_fraud_demo_20k.csv`: `20,000` rows sealed holdout) with separate Tier 1 (`112` engineered features) & Tier 2 (`115` engineered features) CatBoost champions in `models/custom_80k_20k/`.
3. **Methodology Classification:** All datasets and metrics represent **synthetic simulation evaluations**. They do **not** reflect live NPCI/bank production distributions and must not be cited as real-world banking accuracy.

---

## 5. TreeSHAP Explainability & Human Translation

- Explanations use `shap.TreeExplainer` in raw log-odds margin space, strictly preserving **additivity**:
  $$\text{base\_value} + \sum_{i} \phi_i = f(x)_{\text{raw\_margin}}$$
  (verified `< 1e-4` error in Stage 9 tests and `< 1e-3` in Phase 20.6 E2E QA).
- Calibrated fraud probability (`p_cal`) is computed via Platt Scaling and displayed separately from raw log-odds SHAP contributions (`ϕ`), never converting SHAP log-odds into percentages.
- `HumanExplanationCard.tsx` and `src/ml_lab/explanation_mapper.py` translate verified top risk drivers and trust anchors into plain English grounded in actual unscaled values (`raw_feature_snapshot`). Legacy rows lacking authentic snapshots return explicit `SNAPSHOT_UNAVAILABLE` handling rather than fabricated narratives.

---

## 6. Database Schema & Migrations

Managed in PostgreSQL via 5 Alembic migrations through head `f8a2b3c4d5e6`:
- **Operational & ML Tables:** `transactions` (including `raw_feature_snapshot`, `owner_user_id`), `predictions` (`explanation_json`, `owner_user_id`), `fraud_alerts` (`OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`, `owner_user_id`), `model_registry`, `system_logs`.
- **Auth & Governance Tables:** `users` (`role`, `is_active`, `is_verified`, `require_password_reset`, `failed_login_attempts`, `locked_until`), `user_sessions`, `password_reset_tokens`, `email_verification_tokens`, `account_recovery_tokens`, `account_recovery_requests`, `auth_audit_logs`.

---

## 7. Authentication, RBAC & Multi-User Isolation

- **Sessions & Passwords:** Argon2id hashing, opaque random tokens stored strictly as SHA-256 hashes, `HttpOnly` SameSite cookies (`upi_session`), paired double-submit CSRF cookie/header (`upi_csrf` / `X-CSRF-Token`), brute-force lockout (`5` failures -> `15` min), and sliding-window rate limits.
- **Role Enforcement (FastAPI + React `RoleGuard`):**
  - `admin`: Global analytics, user role/status management, recovery request decisions, audit log viewer, plus all investigation & ML workflows.
  - `analyst`: Owns their submitted transactions, predictions, fraud alerts, Dataset Studio sessions, and Supervised/Unsupervised ML Lab runs.
  - `viewer`: Strictly read-only across permitted dashboards, transactions, investigations, alerts, and network; `403` on all scoring, dataset, lab training, triage mutation, and admin endpoints.
- **Legacy NULL-Owner Isolation:** Pre-Phase 18 records (`owner_user_id IS NULL`) are hidden from ordinary `analyst` and `viewer` accounts (`403` on direct ID lookup) while remaining auditable by `admin`.

---

## 8. Verification Summary & Known Limitations

- **Active Backend Tests:** `99 / 99` passed (`48.78s` across 13 suites) + Stage 6–9 checks (`43 / 43` passed) + 17-step E2E QA & cross-user isolation passed. (`4` legacy `tests/test_phase4..8.py` scripts depend on archived `dataset/phase4_test.csv` and are separated as deprecated.)
- **Frontend:** `npx tsc -b`, `oxlint` (`0` errors), `vite build` passed; live multi-role browser QA across all 11 modules at `1440x900`, `1024x768`, and `390x844` passed (`0` console errors, `0` failed requests on permitted routes).
- **Known Limitations & Deployment Blockers:** Synthetic data only; single-process in-memory rate limiter (`SlidingWindowRateLimiter`); in-memory async lab job tracker; client-side filtering over `200`-row admin audit/user buffers; and development `.env` configuration (`APP_ENV=development`, unconfigured SMTP, HTTP localhost CORS, `AUTH_COOKIE_SECURE=False`, default local DB password pattern). See [DEPLOYMENT_READINESS_REPORT.md](docs/DEPLOYMENT_READINESS_REPORT.md) for remediation steps.
