# Contributing to UPI Fraud Detection & Intelligence Platform

Thank you for your interest in contributing to the **UPI Fraud Detection and Intelligence Platform**. Please review the project rules and quality gates below before opening a pull request.

## 1. Local Development Setup

### Prerequisites
- **Python 3.11+** (verified on Python 3.14)
- **Node.js 20+** and **npm**
- **PostgreSQL 16+** (verified on PostgreSQL 18)

### Backend Setup
1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and configure your local `DATABASE_URL` and secrets:
   ```powershell
   Copy-Item .env.example .env
   ```
4. Run database migrations:
   ```powershell
   alembic upgrade head
   ```
5. Start the API server:
   ```powershell
   uvicorn src.backend.main:app --reload --port 8000
   ```

### Frontend Setup
1. Navigate to `frontend/` and install packages:
   ```powershell
   Set-Location frontend
   npm install
   ```
2. Copy `frontend/.env.example` to `frontend/.env` if overriding the API base URL.
3. Start the Vite dev server:
   ```powershell
   npm run dev
   ```

## 2. Security & Hygiene Rules

- **Never commit secrets**: Do not commit `.env`, database passwords, SMTP credentials, `AUTH_SECRET_KEY`, API keys, or private certificates.
- **No machine-specific paths or PII**: Do not commit absolute local paths (e.g., `<USER_HOME>\Projects\...`) or personal email addresses in code, tests, or documentation.
- **No large raw datasets**: Files over 50 MB should be reviewed carefully; files over 100 MB must never be committed to Git. Keep raw synthetic datasets (`upi_synthetic_200k.csv`, `train_original.csv`, `train_smotenc.csv`) out of version control.

## 3. ML & Data Integrity Rules

Unless a change explicitly targets model retraining or schema migration:
- **Preserve frozen production artifacts** in `models/` and `results/stage6/models/`.
- **Preserve decision thresholds** (`0.16` for `optimized_lightgbm_app`, `0.95` for `optimized_catboost_combined`) and TreeSHAP additivity.
- **Maintain schema isolation**: Keep the original 47-feature `synthetic_2026` pipeline, the custom 38-column `80k_20k` pipeline, and generic Dataset Studio CSV cleaning separate.
- **Never leak labels**: `Fraud_Label` must never enter unsupervised feature matrices or sealed holdout sets.

## 4. Verification Before Opening a Pull Request

Run the backend compilation and test suite:
```powershell
python -m compileall -q src tests simulation alembic
pytest tests/test_backend.py tests/test_database.py tests/test_integration_e2e.py tests/test_explanations_stage15.py tests/test_auth_stage16.py tests/test_recovery_phase17.py tests/test_rbac_isolation_phase18.py tests/test_security_reliability_phase19.py tests/test_datasets_stage15.py tests/test_supervised_lab_stage15.py tests/test_unsupervised_lab_stage15.py tests/test_stage1_architecture.py tests/test_stage2_generators.py
```

Run frontend typecheck, lint, and production build:
```powershell
Set-Location frontend
npx tsc -b
npm run lint
npm run build
```

## 5. Pull Request Guidelines

1. Branch from `main` using a descriptive name (`feat/...`, `fix/...`, `docs/...`).
2. Keep pull requests focused and atomic.
3. Include test coverage for backend API, RBAC, or UI changes.
4. Update relevant documentation in `docs/` or `README.md` when behavior changes.
