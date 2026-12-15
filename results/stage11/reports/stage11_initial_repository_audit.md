# Stage 11: Initial Repository and Architecture Audit Report
## Pre-Implementation Audit for PostgreSQL Database Integration

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 11 — PostgreSQL Database Integration  
**Phase:** 11.1 — Repository Inspection & Architecture Baseline  
**Date of Audit:** November 15, 2026  
**Auditor:** Machine Learning Systems Engineering Team  

---

## 1. Executive Summary

Prior to introducing relational database persistence into the fraud detection platform, an independent technical audit of the existing codebase, environment, and Stage 10 FastAPI backend was conducted.

### Key Audit Findings:
1. **Core ML Artifacts Untouched & Stable:** All serialized models from Stage 6 (`optimized_lightgbm_app.pkl`, `optimized_catboost_combined.pkl`, etc.), calibrators from Stage 7 (`calibrator_optimized_*_platt.pkl`), and SHAP datasets from Stage 9 are intact, frozen, and verified.
2. **FastAPI Backend Operational:** Stage 10 delivered a modular backend under `src/backend/` with 15 passing automated tests (`tests/test_backend.py`).
3. **Database Environment Ready:**
   - Python environment contains `SQLAlchemy 2.0.52`, `Alembic 1.20.1`, and freshly installed `psycopg 3.3.9` (`psycopg-binary 3.3.9`).
   - A local **PostgreSQL 18.6** instance (`postgresql-x64-18`) is active and running on `localhost:5432`.
   - Dedicated development database `upi_fraud_detection` and isolated test database `upi_fraud_detection_test` were created successfully.
4. **Clean Extension Path:** Currently, no database engine, ORM models, or migration scripts exist in `src/backend/`. A dedicated `src/backend/db/` package will be introduced without duplicating or destabilizing existing inference services.

---

## 2. Existing FastAPI Backend Architecture Inspection

### 2.1. Module & Directory Hierarchy
The existing backend code is structured under `src/backend/`:
```
src/backend/
├── main.py                     # FastAPI application factory & lifespan manager
├── core/
│   ├── config.py               # Pydantic Settings & model metadata registry
│   ├── logging_config.py       # Rotating log handler & console logging
│   └── model_loader.py         # Thread-safe in-memory model & explainer registry
├── schemas/
│   ├── transaction.py          # TransactionPayload (47 raw ML features + 5 audit metadata)
│   ├── prediction.py           # Single/Batch prediction request & response schemas
│   └── explanation.py          # SHAP attribution request & response schemas
├── services/
│   ├── preprocessing_service.py# RobustScaler scaling, one-hot dummy encoding, telemetry check
│   ├── prediction_service.py   # Margin calculation, Platt calibration, threshold comparator
│   ├── batch_service.py        # Vectorized batch prediction & summary aggregator
│   ├── explanation_service.py  # Local TreeExplainer attribution decomposition
│   └── model_service.py        # Model registry discovery & metadata introspection
├── middleware/
│   └── error_handler.py        # Sanitized HTTP, validation, and global error handlers
└── api/
    ├── router.py               # Root /api/v1 router
    └── routes/
        ├── health.py           # GET /api/v1/health
        ├── model_info.py       # GET /api/v1/models & /models/{id}
        ├── prediction.py       # POST /api/v1/predict
        ├── batch.py            # POST /api/v1/predict/batch
        └── explanation.py      # POST /api/v1/explain
```

### 2.2. Existing API Routes
- `GET /`: Service metadata landing page.
- `GET /api/v1/health`: In-memory model status and service health.
- `GET /api/v1/models`: Model registry specifications and threshold catalog.
- `GET /api/v1/models/{model_id}`: Individual model specifications.
- `POST /api/v1/predict`: Single transaction fraud inference.
- `POST /api/v1/predict/batch`: Bounded batch fraud inference ($\le 1000$).
- `POST /api/v1/explain`: Local SHAP feature attribution.

---

## 3. Pydantic Schemas & Data Model Analysis

### 3.1. Incoming Transaction Payload (`TransactionPayload`)
The incoming transaction payload in `src/backend/schemas/transaction.py` defines 47 raw features + 5 metadata tracking attributes:
- **Audit Metadata (5 fields):** `transaction_id` (string), `timestamp` (ISO string), `sender_id` (string), `receiver_id` (string), `device_id` (string).
- **Core Financial & Operational:** `amount` (float), `sender_balance_before` (float), `balance_utilization_ratio` (float), `transaction_type` (str), `channel` (str), `merchant_category` (str), `sender_bank` (str), `receiver_bank` (str).
- **Temporal & Velocity:** `step` (int), `hour_of_day` (int), `day_of_week` (int), `txn_count_last_10m`, `txn_amount_sum_last_10m`, `txn_count_last_1h`, `txn_amount_sum_last_1h`, `txn_count_last_24h`, `txn_amount_sum_last_24h`.
- **Behavioral & Device:** `sender_account_age_days`, `receiver_age_days`, `sender_historical_txn_count`, `sender_historical_avg_amount`, `sender_historical_std_amount`, `sender_historical_max_amount`, `ip_reputation_score`, `geo_distance_from_home_km`, `geo_distance_from_last_txn_km`, `speed_from_last_txn_kmh`, `device_distinct_users_count`.
- **Binary Indicators (11 markers):** `is_weekend`, `receiver_is_merchant`, `is_interbank`, `is_device_rooted`, `is_emulator`, `device_app_version_outdated`, `is_vpn_or_proxy`, `is_unusual_location`, `is_first_interaction_with_receiver`, `is_nocturnal_transaction`, `is_new_device_for_user`.
- **Central Telemetry (2 fields, optional for app, required for combined):** `receiver_distinct_senders_last_24h`, `receiver_inflow_to_outflow_ratio_24h`.

*Architectural Recommendation for `transactions` Table:*  
Storing all 47 raw features in the primary relational table is redundant and violates database normalization, as 35+ features are ephemeral derived velocity windows. The `transactions` table should store the core audit attributes:
- `id` (BigInteger PK, autoincrement)
- `transaction_id` (String(64), unique, indexed)
- `transaction_timestamp` (DateTime with timezone)
- `transaction_amount` (Numeric(12, 2))
- `sender_id` (String(64), indexed)
- `receiver_id` (String(64), indexed)
- `transaction_channel` (String(32))
- `transaction_type` (String(32))
- `sender_bank` (String(32))
- `receiver_bank` (String(32))
- `transaction_status` (String(32), default 'COMPLETED')
- `created_at` (DateTime with timezone)

### 3.2. Existing Prediction Response (`SinglePredictionResponse`)
The prediction service returns:
- `transaction_id`: Optional[str]
- `model_id`: str (e.g. `optimized_lightgbm_app`)
- `model_name`: str
- `feature_group`: str (`application_only` or `combined`)
- `features_used_count`: int (93 or 95)
- `raw_margin_score`: float ($f(x)$)
- `raw_probability`: float ($p_{\text{raw}}$)
- `calibrated_probability`: float ($\hat{p}_{\text{cal}}$)
- `operating_threshold`: float ($t^* = 0.16$ or $0.95$)
- `predicted_class`: int (0 or 1)
- `predicted_label`: str (`GENUINE` or `FRAUD`)
- `risk_level`: str (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)
- `inference_time_ms`: float

*Architectural Recommendation for `predictions` Table:*
Directly maps to the output coordinates:
- `id` (BigInteger PK)
- `transaction_id` (String(64), FK to transactions.transaction_id, indexed)
- `model_name` (String(64))
- `model_configuration` (String(32), e.g. 'application_only' / 'combined')
- `raw_model_score` (Float)
- `calibrated_probability` (Float)
- `decision_threshold` (Float)
- `predicted_class` (Integer, indexed)
- `risk_level` (String(16), indexed)
- `prediction_timestamp` (DateTime with timezone, indexed)
- `inference_duration_ms` (Float)

---

## 4. Environment and Configuration Analysis

In `src/backend/core/config.py`:
- `Settings` class is based on `pydantic.BaseModel`.
- We will integrate `DATABASE_URL` with a sensible default:
  `DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:<YOUR_POSTGRES_PASSWORD>@localhost:5432/upi_fraud_detection")`
- We will create `.env.example` documenting the variable.
- We will ensure `.env` is listed in `.gitignore`.

---

## 5. Audit Conclusion & Phase 11 Roadmap

The repository is in a pristine state. The integration will proceed across the remaining phases:
- **Phase 11.2:** Database Architecture & Table Models.
- **Phase 11.3:** Database Connection & Session Lifecycle.
- **Phase 11.4:** Alembic Migrations & Indexing.
- **Phase 11.5:** Prediction History Persistence Integration.
- **Phase 11.6:** Fraud Alert Management.
- **Phase 11.7:** Database API Endpoints (`/transactions`, `/predictions`, `/alerts`, `/analytics/summary`).
- **Phase 11.8:** Comprehensive Integration Testing (`tests/test_database.py`).
- **Phase 11.9:** Final Documentation & Milestone Report.
