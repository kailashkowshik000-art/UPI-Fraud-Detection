# UPI Fraud Detection and Intelligence Platform

An end-to-end financial fraud intelligence and Anti-Money Laundering (AML) platform combining machine learning fraud scoring, TreeSHAP explainability, interactive 3D transaction network visualization, dataset curation, supervised/unsupervised ML experimentation, role-based access control (RBAC), and PostgreSQL persistence.

---

## 1. Key Features

- **Real-Time & Batch Fraud Scoring**: Score individual UPI transactions or upload CSV batches via FastAPI using frozen production models (`optimized_lightgbm_app` default, `optimized_catboost_combined`).
- **Human-Readable & Technical SHAP Explainability**: Plain-English fraud explanations ("Why was this transaction flagged?", "What caught our attention?", "What should you do next?") alongside additive TreeSHAP log-odds feature attributions.
- **Interactive 3D UPI Transaction Network**: Three.js / React Three Fiber topology visualizing Sender, Receiver, and Merchant nodes, directed transaction edges, entity-level risk aggregation, and a 2D fallback mode—integrated into both the main Dashboard and standalone `/network` workspace.
- **Dataset Studio**: Upload, schema-detect (`synthetic_2026` 47-feature, `custom_80k_20k` 38-column, or generic CSV), inspect, clean, preview, and download cleaned CSV datasets with strict pipeline isolation.
- **Supervised & Unsupervised ML Labs**: Train and compare supervised classifiers (`PR-AUC`, `ROC-AUC`, precision, recall, F1, confusion matrix) and run label-free anomaly detection (Local Outlier Factor, DBSCAN, PCA Reconstruction Error, One-Class SVM) with sealed holdout protections.
- **Investigations & Fraud Alerts**: Triage fraud alerts, inspect structured Incident Dossiers with authentic persisted feature snapshots (`SNAPSHOT_UNAVAILABLE` handling when legacy snapshots are absent), and track investigation status.
- **Authentication, Recovery & RBAC**: Argon2id password hashing, HttpOnly cookie sessions, CSRF protection, email verification, password/username/account recovery flows, and multi-user data isolation across `Admin`, `Analyst`, and `Viewer` roles.
- **Administration Console**: Admin-only user management, role updates, account activation/deactivation, recovery request review, and security audit log viewer.

---

## 2. System Architecture

```text
+-------------------------------------------------------------------+
| React 19 + TypeScript + Vite + Tailwind CSS v4 Frontend           |
| - Dashboard & 3D Transaction Network (Three.js / R3F)             |
| - Fraud Detection, Batch Analysis, Explainability                 |
| - Dataset Studio, Supervised & Unsupervised ML Labs               |
| - Investigations, Fraud Alerts, Admin Console, Auth & Recovery    |
+---------------------------------+---------------------------------+
                                  | HTTPS / JSON (HttpOnly Cookies + CSRF)
+---------------------------------v---------------------------------+
| FastAPI + Pydantic v2 + SQLAlchemy 2.0 + Alembic Backend          |
| - Auth, Recovery, RBAC & Multi-User Isolation Middleware          |
| - Prediction & TreeSHAP Explanation Service                       |
| - Dataset Studio & ML Lab Services                                |
| - Investigation, Alert & Transaction Graph APIs                   |
+----------------+--------------------------------+-----------------+
                 |                                |
+----------------v----------------+  +------------v-----------------+
| PostgreSQL 18 (psycopg + Alembic)|  | Frozen ML Artifacts & Data   |
| - users, user_sessions          |  | - models/                    |
| - transactions, predictions     |  | - results/stage6/models/     |
| - fraud_alerts, investigations  |  | - dataset/synthetic_2026/    |
| - auth_audit_logs, recovery_req |  | - dataset/custom_80k_20k/    |
+---------------------------------+  +------------------------------+
```

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.11+ (verified 3.14.4), FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0, Alembic (`head`: `f8a2b3c4d5e6`), `psycopg`, `argon2-cffi` |
| **Machine Learning** | LightGBM, XGBoost, CatBoost, scikit-learn, imbalanced-learn, Optuna, SHAP |
| **Frontend** | React `19.3.1`, TypeScript `~7.0.2`, Vite `8.3.6`, Tailwind CSS `v4.3.5`, React Router `7.18.5`, Axios `1.21.1`, Recharts `3.10.1`, Three.js `0.187.0` (`@react-three/fiber` `^9.8.2`, `@react-three/drei` `^10.7.9`), `oxlint` `^1.90.0` |
| **Database** | PostgreSQL (verified PostgreSQL 18) with Alembic migrations |
| **Testing** | Pytest (backend, database, RBAC, security, ML APIs) and TypeScript / Vite build checks |

---

## 4. Repository Structure

```text
UPI-Fraud-Detection/
├── alembic/                    # PostgreSQL schema migrations (5 revisions, head f8a2b3c4d5e6)
├── dataset/
│   ├── synthetic_2026/         # Synthetic 200K dataset metadata & processed JSON configs (large CSVs git-ignored)
│   └── custom_80k_20k/         # Custom 38-column 80K/20K pipeline & 20K demo CSV
├── docs/                       # Architecture, Phase 15–20.6 QA, security, and UI/UX reports
├── frontend/                   # React + Vite + TypeScript + Tailwind CSS v4 AML UI
├── models/                     # Frozen production ML model artifacts
├── reports/                    # Stage evaluation figures and analysis reports
├── results/
│   ├── stage6/models/          # Stage 6 benchmark & optimized production models
│   └── stage7/configurations/  # Tuned threshold & model configurations
├── simulation/                 # Synthetic data generation & preprocessing simulation scripts
├── src/
│   ├── backend/                # FastAPI routers, services, core config, security, RBAC & DB models
│   └── custom_80k_20k/         # Custom 80K/20K Tier 1 & Tier 2 training/evaluation modules
├── tests/                      # Active pytest suites & regression fixtures
├── .env.example                # Safe environment variable template
├── CONTRIBUTING.md             # Contributor setup, security & verification rules
└── requirements.txt            # Python dependencies
```

---

## 5. Datasets & Schema Isolation

The platform enforces strict separation between dataset schemas and operational PostgreSQL records:

| Dataset / Source | Size / Rows | Schema / Features | Git Status |
| :--- | :--- | :--- | :--- |
| **`synthetic_2026`** | 200,000 raw rows (`140k`/`30k`/`30k` splits + `34,000` Stage 8 holdout), 2.0% fraud (`49:1`) | 57 columns / 47 ML features | Large raw/train CSVs (`>50 MB`) are git-ignored; metadata JSONs & test fixtures (`tests/fixtures/`) are tracked |
| **`custom_80k_20k`** | 80,000 train + 20,000 sealed demo | 38 raw columns; Tier 1 (`112` features) & Tier 2 (`115` features) | `upi_fraud_demo_20k.csv` (`4.58 MB`) tracked |
| **Operational PostgreSQL** | Dynamic user-owned records | Transactions, predictions, fraud alerts, investigations | Persisted in PostgreSQL per authenticated owner (`owner_user_id`) |

---

## 6. Frozen Production ML Models

| Model Key | Role | Feature Count | Decision Threshold |
| :--- | :--- | :--- | :--- |
| `optimized_lightgbm_app` | Default production model (app-only telemetry) | 93 features | `0.16` |
| `optimized_catboost_combined` | Combined feature production model | 95 features | `0.95` |

Additional Stage 6 XGBoost, CatBoost, and LightGBM app/combined benchmarks are preserved in `results/stage6/models/`. Production thresholds and TreeSHAP calculations remain frozen.

---

## 7. Security, Authentication & RBAC

- **Authentication**: Argon2id password hashing, HttpOnly session cookies, CSRF token enforcement (`X-CSRF-Token`), login rate limiting, temporary account lockout, and session revocation on logout/password reset.
- **Account Recovery**: Single-use hashed reset/verification tokens, username recovery without unauthenticated enumeration, and admin-reviewed lost-email/reactivation workflows recorded in `auth_audit_logs`.
- **RBAC Roles**:
  - `Admin`: User management, role assignment, recovery approvals, audit logs, and platform analytics.
  - `Analyst`: Single/batch prediction, Dataset Studio, Supervised & Unsupervised ML labs, investigations, and alerts scoped to their own records.
  - `Viewer`: Read-only access to permitted dashboards and reports.
- **Multi-User Isolation**: Private resources (`transactions`, `predictions`, `fraud_alerts`, `investigations`, dataset sessions, ML runs) filter strictly by `owner_user_id`; legacy `NULL`-owner records are hidden from ordinary analysts.

---

## 8. Local Setup & Installation

### Prerequisites
- Python 3.11+ (verified on Python 3.14.4)
- Node.js 20+ and npm
- PostgreSQL 16+ (verified on PostgreSQL 18)

### 1. Clone and Configure Environment
```powershell
git clone <YOUR_REPOSITORY_URL>
Set-Location UPI-Fraud-Detection
Copy-Item .env.example .env
```
Update `.env` with your local PostgreSQL connection string (`DATABASE_URL`), `AUTH_SECRET_KEY`, and optional SMTP settings. Never commit `.env`.

### 2. Backend & Database Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
```

### 3. Bootstrap Initial Administrator
Provision the first admin account securely via CLI (public admin registration is disabled):
```powershell
python -m src.backend.cli bootstrap-admin
```

### 4. Start Backend & Frontend
Backend (Terminal 1):
```powershell
uvicorn src.backend.main:app --reload --port 8000
```
Frontend (Terminal 2):
```powershell
Set-Location frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 9. Environment Variables

Configure these in `.env` (backend) and `frontend/.env` (optional frontend override):

| Variable | Scope | Description |
| :--- | :--- | :--- |
| `DATABASE_URL` | Backend | PostgreSQL connection URL (e.g., `postgresql+psycopg://postgres:<PASSWORD>@localhost:5432/upi_fraud_db`) |
| `APP_ENV` | Backend | Runtime environment (`development` or `production`) |
| `AUTH_SECRET_KEY` | Backend | Secret key for signing/session security |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL` | Backend | Optional SMTP configuration for verification & recovery emails |
| `CORS_ORIGINS` | Backend | Comma-separated allowed frontend origins |
| `VITE_API_BASE_URL` | Frontend | Optional API base URL (defaults to `/api/v1` via Vite proxy or `http://localhost:8000/api/v1`) |

---

## 10. Key API Endpoints

- **Health**: `GET /api/v1/health`
- **Authentication & Recovery**: `/api/v1/auth/register`, `/login`, `/logout`, `/me`, `/forgot-password`, `/reset-password`, `/verify-email`, `/resend-verification`, `/change-password`, `/recover-username`, `/account-recovery`
- **Prediction & Explainability**: `POST /api/v1/predict`, `POST /api/v1/predict/batch`, `GET /api/v1/analytics/shap/{transaction_id}`
- **Analytics & Network**: `/api/v1/analytics/overview`, `/api/v1/analytics/network`
- **Investigations & Alerts**: `/api/v1/investigations`, `/api/v1/alerts`
- **Dataset Studio & ML Labs**: `/api/v1/datasets/*`, `/api/v1/supervised/*`, `/api/v1/unsupervised/*`
- **Administration**: `/api/v1/admin/users`, `/api/v1/admin/recovery-requests`, `/api/v1/admin/audit-logs`

---

## 11. Verification & Test Results

Verified prior to GitHub release preparation:

- **Python Bytecode Compilation** (`python -m compileall -q src tests simulation alembic`): **Passed** (0 errors; 2 non-fatal `SyntaxWarning` escape sequences in `simulation/generate_full_dataset.py`).
- **Backend Automated Test Suites** (13 active pytest suites): **99 passed, 0 failed** (26 deprecation/SHAP warnings) in `78.98s`.
- **Frontend TypeScript Check** (`npx tsc -b`): **Passed** (0 errors).
- **Frontend Production Build** (`npm run build` / Vite): **Passed** (`3156 modules transformed`, built in `5.33s`).
- **Frontend Linter** (`npm run lint` / `oxlint`): Blocked in local Windows environment by Windows Application Control policy on `oxlint.win32-x64-msvc.node`. Run `npm run lint` in an unrestricted CI/dev environment before merging.

---

## 12. Known Limitations & Notes

- **Large Synthetic Datasets**: Raw/resampled `synthetic_2026` CSVs (`>50 MB`, up to `88.52 MB`) are excluded from Git via `.gitignore` to keep the repository lightweight. Use the simulation pipeline or test fixtures in `tests/fixtures/` for reproduction.
- **Legacy Evaluation Scripts**: Four legacy Stage 4–8 evaluation scripts reference `dataset/phase4_test.csv`, which is not bundled in the repository.
- **Academic & Demonstration Disclaimer**: This platform is built for academic research, technical demonstrations, and portfolio showcasing. Synthetic and demonstration dataset metrics do not represent live banking production fraud rates, and AI risk flags require human analyst verification before taking financial or legal action.

---

## 13. Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, security/hygiene rules, ML preservation guidelines, and pull request verification steps.

---

## 14. License

No `LICENSE` file has been committed yet so the repository owner can select the preferred license prior to publication (for example, **MIT** for permissive open-source use or **Apache-2.0** for explicit patent-grant protection). Add a `LICENSE` file at the repository root before making the repository public.
