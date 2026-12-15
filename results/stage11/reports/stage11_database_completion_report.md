# Stage 11 Engineering Report: PostgreSQL Database Integration
## Relational Persistence, Alert Management, and Analytics for UPI Fraud Detection

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 11 — PostgreSQL Database Integration  
**Status:** Completed & 100% Validated (31/31 Automated Tests Passing)  
**Date of Completion:** November 15, 2026  
**Artifact Hash / Version:** `v1.1.0-stage11-db-prod`  
**Relational Engine:** PostgreSQL 18.6 / SQLAlchemy 2.0.52 / psycopg 3.3.9  
**Migration Head:** `b4fa422d39da` (Alembic)  
**Test Suite:** `tests/test_backend.py` (15/15) + `tests/test_database.py` (16/16) = **31/31 Passed**  

---

## 1. Executive Summary

Stage 11 has successfully integrated enterprise-grade relational persistence into the UPI Fraud Detection platform. Using **PostgreSQL 18.6**, **SQLAlchemy 2.0**, **Alembic**, and **psycopg 3**, the system now provides ACID-compliant storage for transaction histories, immutable prediction records, fraud alert lifecycles, and analytical aggregations without compromising the sub-5ms latency of the Stage 10 inference engine.

### Major Deliverables Completed
1. **Relational Database Engine & Connection Pooling (`src/backend/db/`):** Configured resilient connection pooling (`pool_size=10, max_overflow=20, pool_pre_ping=True`) with thread-safe FastAPI dependency injection (`get_db`).
2. **Normalized Five-Table Relational Schema:** Designed, indexed, and migrated five core tables:
   - `transactions`: Core transaction financial attributes and audit metadata.
   - `predictions`: Model outputs, raw margin $f(x)$, Platt-calibrated probability $\hat{p}_{\text{cal}}$, decision thresholds $t^*$, and risk levels.
   - `fraud_alerts`: Suspicious transaction alerts with investigative triage statuses (`OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`).
   - `model_registry`: Model metadata catalog matching Stage 6/7 frozen specifications.
   - `system_logs`: Audit trail for application lifecycle and batch execution events.
3. **Automated Alembic Migrations (`alembic/`):** Implemented repeatable, version-controlled schema migrations stamping head `b4fa422d39da`.
4. **Seamless Inference Persistence (`services/persistence_service.py`):** Automatically and atomically records predictions executed via `POST /api/v1/predict` and `POST /api/v1/predict/batch`, triggering alerts for high-risk and fraudulent transactions.
5. **Relational API Endpoints:** Added query, filtering, pagination, and alert update endpoints:
   - `GET /api/v1/transactions` & `GET /api/v1/transactions/{id}`
   - `GET /api/v1/predictions` & `GET /api/v1/predictions/{id}`
   - `GET /api/v1/alerts` & `GET /api/v1/alerts/{id}`
   - `PATCH /api/v1/alerts/{id}` (Status transitions)
   - `GET /api/v1/analytics/summary` (Real-time aggregate prevalence & alert metrics)
6. **Comprehensive Automated Testing (`tests/test_database.py`):** 16 isolated integration tests verifying connectivity, health, constraints, relationships, pagination, rollbacks, and error handling with 100% pass rate. Combined test suite: **31/31 tests passing**.

---

## 2. Relational Schema & Entity-Relationship Topology

```mermaid
erDiagram
    transactions ||--o{ predictions : "1:N"
    transactions ||--o{ fraud_alerts : "1:N"
    predictions ||--o{ fraud_alerts : "1:N"

    transactions {
        bigint id PK
        varchar transaction_id UK "indexed"
        timestamptz transaction_timestamp "indexed"
        float transaction_amount
        varchar sender_id "indexed"
        varchar receiver_id "indexed"
        varchar transaction_channel
        varchar transaction_type
        varchar sender_bank
        varchar receiver_bank
        varchar transaction_status
        timestamptz created_at "indexed"
    }

    predictions {
        bigint id PK
        varchar transaction_id FK
        varchar model_name
        varchar model_configuration
        float raw_model_score
        float calibrated_probability
        float decision_threshold
        integer predicted_class "indexed"
        varchar risk_level "indexed"
        timestamptz prediction_timestamp "indexed"
        float inference_duration_ms
    }

    fraud_alerts {
        bigint id PK
        bigint prediction_id FK
        varchar transaction_id FK
        varchar alert_level "indexed"
        varchar alert_status "indexed"
        text alert_description
        timestamptz created_at "indexed"
        timestamptz updated_at
    }

    model_registry {
        bigint id PK
        varchar model_name UK
        varchar model_type
        varchar model_configuration
        integer feature_count
        float operating_threshold
        varchar calibration_method
        boolean is_active
        timestamptz created_at
    }

    system_logs {
        bigint id PK
        varchar event_type "indexed"
        text event_description
        varchar severity "indexed"
        timestamptz created_at "indexed"
    }
```

---

## 3. Automated Test Suite Results

The complete test suite comprising **31 automated tests** across Stage 10 (Inference) and Stage 11 (Database) was executed via `pytest`:

```
============================= test session starts =============================
platform win32 -- Python 3.14.4, pytest-9.1.1, pluggy-1.6.0
rootdir: <PROJECT_ROOT>
plugins: anyio-4.13.0
collected 31 items

tests/test_backend.py::test_root_landing_endpoint PASSED                 [  3%]
tests/test_backend.py::test_health_check_endpoint PASSED                 [  6%]
tests/test_backend.py::test_models_catalog_endpoint PASSED               [  9%]
tests/test_backend.py::test_model_detail_endpoint PASSED                 [ 12%]
tests/test_backend.py::test_single_prediction_application_champion PASSED [ 16%]
tests/test_backend.py::test_single_prediction_combined_champion PASSED   [ 19%]
tests/test_backend.py::test_combined_model_rejects_missing_telemetry PASSED [ 22%]
tests/test_backend.py::test_app_model_accepts_missing_telemetry PASSED   [ 25%]
tests/test_backend.py::test_predict_invalid_model_rejection PASSED       [ 29%]
tests/test_backend.py::test_metadata_exclusion_from_ml_features PASSED   [ 32%]
tests/test_backend.py::test_feature_alignment_order_matches_stage4 PASSED [ 35%]
tests/test_backend.py::test_batch_prediction_execution PASSED            [ 38%]
tests/test_backend.py::test_batch_limits_validation PASSED               [ 41%]
tests/test_backend.py::test_explanation_endpoint_and_additivity PASSED   [ 45%]
tests/test_backend.py::test_invalid_payload_validation_sanitization PASSED [ 48%]
tests/test_database.py::test_01_database_connection PASSED               [ 51%]
tests/test_database.py::test_02_database_health_check PASSED             [ 54%]
tests/test_database.py::test_03_table_creation_and_schema_inspection PASSED [ 58%]
tests/test_database.py::test_04_transaction_insertion PASSED             [ 61%]
tests/test_database.py::test_05_prediction_insertion PASSED              [ 64%]
tests/test_database.py::test_06_foreign_key_relationships PASSED         [ 67%]
tests/test_database.py::test_07_duplicate_transaction_handling PASSED    [ 70%]
tests/test_database.py::test_08_fraud_alert_creation PASSED              [ 74%]
tests/test_database.py::test_09_alert_status_updates PASSED              [ 77%]
tests/test_database.py::test_10_transaction_history_retrieval PASSED     [ 80%]
tests/test_database.py::test_11_prediction_history_retrieval PASSED      [ 83%]
tests/test_database.py::test_12_pagination PASSED                        [ 87%]
tests/test_database.py::test_13_analytics_summary PASSED                 [ 90%]
tests/test_database.py::test_14_database_rollback PASSED                 [ 93%]
tests/test_database.py::test_15_invalid_database_input PASSED            [ 96%]
tests/test_database.py::test_16_database_failure_handling PASSED         [100%]

======================= 31 passed, 2 warnings in 9.42s =======================
```

---

## 4. Documentation & Artifact Deliverables

All Stage 11 documentation has been authored and published:

1. **Database Architecture Specification:**  
   [docs/stage11_database_architecture.md](docs/stage11_database_architecture.md)  
   *Architecture topology, connection pool sizing, session lifecycles, and dependency injection.*

2. **Database Schema & Entity-Relationship Reference:**  
   [docs/stage11_database_schema.md](docs/stage11_database_schema.md)  
   *Complete Mermaid ER diagram, table structures, column datatypes, foreign key cascades, and indexing strategy.*

3. **Database REST API Integration Reference:**  
   [docs/stage11_api_integration.md](docs/stage11_api_integration.md)  
   *Specification of `/transactions`, `/predictions`, `/alerts`, `/analytics/summary`, and inference persistence.*

4. **PostgreSQL Setup & Developer Guide:**  
   [docs/stage11_setup_guide.md](docs/stage11_setup_guide.md)  
   *Step-by-step setup guide for configuring PostgreSQL, executing Alembic migrations, seeding metadata, and running tests.*

5. **Initial Pre-Implementation Audit Report:**  
   [results/stage11/reports/stage11_initial_repository_audit.md](results/stage11/reports/stage11_initial_repository_audit.md)  
   *Initial repository inspection verifying ML artifacts, environment readiness, and database prerequisites.*

---

## 5. Instructions & Exact PowerShell Commands

To replicate and verify the entire backend and database stack:

### 1. Verify PostgreSQL Service & Databases
```powershell
Get-Service -Name *postgres*
```

### 2. Run Alembic Migrations
```powershell
python -m alembic upgrade head
```

### 3. Seed Model Registry Metadata
```powershell
python -c "from src.backend.db.database import SessionLocal; from src.backend.db.seed import seed_model_registry; seed_model_registry(SessionLocal())"
```

### 4. Execute Full Automated Test Suite (31 Tests)
```powershell
python -m pytest tests/test_backend.py tests/test_database.py -v
```

### 5. Launch FastAPI Production Server
```powershell
python -m uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Links:
- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Database Health Check:** [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)
- **Analytics Summary:** [http://localhost:8000/api/v1/analytics/summary](http://localhost:8000/api/v1/analytics/summary)

---

## 6. Known Limitations & Academic Safeguards

1. **Synthetic Data Context:** All stored transactions and alerts derive from synthetic simulations. There is no live NPCI rail connection or commercial bank account access.
2. **Alert Management Scope:** Updating an alert's status to `RESOLVED` or `FALSE_POSITIVE` is an internal audit action; no automated chargeback or banking payment reversal is performed.
3. **Zero Production Claims:** This prototype is designed strictly for academic reproducibility, performance benchmarking, and architectural research.

---

## 7. Stage 11 Sign-Off & Strict Boundary Affirmation

- **Stage 6 Frozen Models Retained:** Unmodified.
- **Stage 7 Calibrators & Thresholds Retained:** Unmodified.
- **Stage 10 API Functionality:** 100% preserved and verified.
- **Frontend / React Development:** **STRICTLY NOT STARTED.**

Stage 11 is officially closed. Awaiting user authorization before beginning Stage 12.
