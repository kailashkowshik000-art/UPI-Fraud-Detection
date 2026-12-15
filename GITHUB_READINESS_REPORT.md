# GitHub Readiness Audit Report

**Project:** UPI Fraud Detection and Intelligence Platform  
**Audit Date:** 2026-12-15  
**Scope:** Full-repository structural, security, `.gitignore`, large-file, and documentation audit prior to applying safe cleanup fixes.

---

## 1. Project Structure & Technology Stack

- **Backend (`src/backend/`, `alembic/`):** Python 3.11+ (verified on 3.14), FastAPI, Pydantic v2, Uvicorn, SQLAlchemy 2.0, Alembic (head `f8a2b3c4d5e6`), PostgreSQL (`psycopg`), Argon2id (`argon2-cffi`), TreeSHAP + Platt calibration.
- **Frontend (`frontend/`):** React 19.3.1, TypeScript, Vite 8.3.6, Tailwind CSS 4.3.5, React Router 7.18.5, Axios, Recharts 3.10.1, Three.js 0.187.0 (`@react-three/fiber`, `@react-three/drei`), `oxlint`.
- **ML & Simulation Pipelines (`src/`, `src/custom_80k_20k/`, `src/ml_lab/`, `simulation/`, `models/`, `results/`):** LightGBM, XGBoost, CatBoost, scikit-learn, imbalanced-learn, Optuna, SHAP.
- **Test Suites (`tests/`, `simulation/`):** 13 active backend pytest suites (`99` test cases), Stage 6–9 verification scripts (`43` checks), plus 4 deprecated legacy Phase 4–8 test scripts targeting archived `dataset/phase4_test.csv`.

---

## 2. Existing Features

1. **Core Fraud Scoring & Explainability:** Single (`/api/v1/predict`) and vectorized batch (`/api/v1/predict/batch`, up to 1,000 rows) scoring using 6 frozen Stage 6/7 models (`optimized_lightgbm_app` default, `optimized_catboost_combined`, plus XGBoost/CatBoost/LightGBM variants) with Platt scaling and TreeSHAP plain-English + technical log-odds explanations.
2. **Dataset Studio & ML Labs:** Automated schema detection (`synthetic_2026_47_features`, `custom_80k_20k_38_columns`, `generic_csv`), CSV cleaning, isolated Supervised Learning Lab (`Logistic Regression`, `Decision Tree`, `LightGBM`, `XGBoost`, `CatBoost`), and label-free Unsupervised Anomaly Lab (`LOF`, `DBSCAN`, `PCA Reconstruction Error`, `One-Class SVM`).
3. **Investigations, Alerts & 3D Network:** PostgreSQL-persisted transactions, fraud alerts, Incident Dossier (Sections A–E), and interactive Three.js 3D UPI Transaction Network with 2D fallback.
4. **Authentication, Recovery & RBAC:** Argon2id password hashing, HttpOnly stateful sessions + double-submit CSRF, email verification, password/username/locked/lost-email/reactivation recovery, 3-tier RBAC (`admin`, `analyst`, `viewer`), multi-user `owner_user_id` isolation, and Admin Governance Console.

---

## 3. Critical & Security Issues Identified

| Severity | Finding | Location | Recommended Fix |
| :---: | :--- | :--- | :--- |
| **High** | Stray Markdown fence ```` ```gitignore ```` on line 1 of `.gitignore` | `.gitignore:1` | Remove line 1 and add missing build/backup/coverage ignore rules (`build/`, `backups/`, `*.dump`, `*.egg-info/`). |
| **Info** | `DATABASE_URL` warning check references `postgres:<YOUR_POSTGRES_PASSWORD>@` literal | `src/backend/core/config.py:304-305` | Safe security-warning guard (no hardcoded fallback password; `.env` supplies runtime DB URLs). |
| **Medium** | Example `postgres:<YOUR_POSTGRES_PASSWORD>@` credentials in Stage 11 docs | `docs/stage11_database_architecture.md`, `docs/stage11_setup_guide.md`, `results/stage11/reports/stage11_initial_repository_audit.md` | Replace with `<YOUR_POSTGRES_PASSWORD>` / `CHANGE_ME_STRONG_PASSWORD` placeholders. |
| **Medium** | Personal name & ~280 absolute Windows paths (`<USER_HOME>\...`, `file:///<USER_HOME>/...`) in docs, reports, and UI placeholder | `frontend/src/components/auth/RegisterForm.tsx:147`, `DATASET_AUTHENTICITY_AUDIT.md`, `docs/*.md`, `reports/*.md`, `results/**/reports/*.md`, `dataset/**/audit/*.md`, `simulation/*.py` | Replace UI placeholder with generic name; sanitize all local machine paths in docs/reports/comments to relative paths. |
| **Low** | No AWS, Firebase, JWT, or RSA/SSH private keys found; `.env` is ignored and untracked | Verified via `git check-ignore -v .env` and repo-wide regex scan | Rotate local development DB password before any production use (`.env` stays excluded). |

---

## 4. Large Files & Redistribution Audit

| File | Size | Git Status | Source / Redistribution | Action |
| :--- | ---: | :--- | :--- | :--- |
| `dataset/synthetic_2026/processed/train_smotenc.csv` | `88.52 MB` | **Ignored** | Local synthetic generator (`seed=42`) | Keep ignored (`> 50 MB`, reproducible locally). |
| `dataset/synthetic_2026/raw/upi_synthetic_200k.csv` | `70.13 MB` | **Ignored** | Local synthetic generator | Keep ignored (`> 50 MB`). |
| `dataset/synthetic_2026/processed/train_original.csv` | `68.61 MB` | **Ignored** | Local synthetic generator | Keep ignored (`> 50 MB`). |
| `tests/fixtures/phase4_train_smotenc.csv` | `28.09 MB` | **Staged (`A`)** | Synthetic legacy fixture (`< 50 MB`) | Safe for Git (`< 50 MB`), or optional Git LFS if preferred. |
| `tests/fixtures/phase4_train_orig.csv` | `19.51 MB` | **Staged (`A`)** | Synthetic legacy fixture (`< 50 MB`) | Safe for Git (`< 50 MB`). |
| `dataset/custom_80k_20k/raw/upi_fraud_train_80k.csv` | `18.31 MB` | **Ignored** | Local synthetic corpus | Keep ignored. |
| `dataset/custom_80k_20k/raw/upi_fraud_demo_20k.csv` | `4.58 MB` | **Staged (`A`)** | Local synthetic holdout (`< 5 MB`) | Safe for Git. |
| `results/workspace_sessions/*` | `18.39 MB`, `18.31 MB` | **Ignored** | Runtime Workspace Studio uploads | Keep ignored. |

- **Files > 100 MB:** `0`.
- **Files > 50 MB staged:** `0` (all 3 files `> 50 MB` are properly git-ignored).

---

## 5. Missing Documentation & Cleanup Needed

1. **`README.md`:** Needs full update covering Phases 1–20.6 (auth/RBAC, Dataset Studio, ML Labs, 3D Network, Admin Console, Setup, Tests, Limitations, Academic Disclaimer, License placeholder).
2. **`CONTRIBUTING.md`:** Missing — create contributor workflow, coding standards, and PR/test guidelines.
3. **`LICENSE`:** Missing — recommend **MIT License** (or Apache-2.0) for recruiter/portfolio visibility and leave final selection to repository owner.
