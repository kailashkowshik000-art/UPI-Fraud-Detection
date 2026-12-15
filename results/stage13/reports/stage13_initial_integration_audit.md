# Stage 13: Initial Integration and System Audit Report

## Project
**Fraud Detection in UPI Transactions Using Machine Learning**

**Milestone:** Phase 13.1 — Full Repository and API Contract Audit  
**Date:** November 15, 2026  
**Auditor:** Independent Integration Engineering Agent  

---

## 1. Executive Summary

A comprehensive architectural and integration audit was conducted across the entire code repository, encompassing the React 19 frontend, FastAPI ASGI backend, PostgreSQL 18 database, machine learning inference pipelines, and SHAP explainability runtimes.

The audit verified that all core sub-systems are syntactically sound, type-aligned, and functionally connected. Prior stage milestones (Stage 1 through Stage 12) have established solid foundations:
- **31 / 31** automated backend and database tests are actively passing.
- **8 / 8** frontend pages compile cleanly via Vite and Tailwind CSS v4.
- **6 / 6** machine learning models and Platt probability calibrators are loaded and frozen in memory.
- **5 / 5** PostgreSQL relational tables are actively managed with SQLAlchemy 2.0 and Alembic.

This audit establishes the baseline for the Stage 13 end-to-end integration validation, documents verified API contracts, and identifies optimization targets (such as route-based code splitting to address the 855 KB JavaScript bundle).

---

## 2. Sub-System Architectural Audit

### 2.1 Frontend Architecture (`frontend/src/`)
- **Framework & Toolchain:** React 19 (`19.3.1`), TypeScript (`~5.7.2`), Vite (`8.3.8`), Tailwind CSS v4 (`4.3.5`), Lucide React (`^1.16.0`), and Recharts (`^2.15.1`).
- **Routing Structure:** React Router v7 configured in `App.tsx` with 8 distinct routes:
  1. `/` $\rightarrow$ `Dashboard.tsx`
  2. `/detect` $\rightarrow$ `FraudDetection.tsx`
  3. `/batch` $\rightarrow$ `BatchAnalysis.tsx`
  4. `/transactions` $\rightarrow$ `Transactions.tsx`
  5. `/alerts` $\rightarrow$ `Alerts.tsx`
  6. `/explain` $\rightarrow$ `Explainability.tsx`
  7. `/models` $\rightarrow$ `ModelAnalytics.tsx`
  8. `/status` $\rightarrow$ `SystemStatus.tsx`
- **State Management:** Local React component state with zero external global store boilerplate. Page-to-page state handoffs (such as transaction payload transfer from `/detect` or `/transactions` to `/explain`) are performed via React Router `location.state`.
- **Bundle Observation:** Currently bundled as a single monolithic chunk (`855.74 kB` raw / `246.92 kB` gzip) due to static page imports in `App.tsx`. Phase 13.8 will implement route-based code splitting (`React.lazy` and `Suspense`).

### 2.2 Backend API Architecture (`src/backend/`)
- **Framework:** FastAPI with Uvicorn ASGI server running on `http://0.0.0.0:8000`.
- **API Versioning:** All functional routes are prefixed with `/api/v1` via `src/backend/api/router.py`.
- **Cross-Origin Resource Sharing (CORS):** Open CORS policy (`allow_origins=["*"]`) enabled in `main.py`, allowing unrestricted local frontend connectivity from `http://localhost:5173`.
- **Error Handling:** Standardized exception handlers catch `StarletteHTTPException`, Pydantic `RequestValidationError`, and unexpected 500 exceptions, returning structured JSON payloads (`error_type`, `detail`, `timestamp`).

### 2.3 PostgreSQL Database Architecture (`src/backend/db/`)
- **Relational Engine:** PostgreSQL 18 on `localhost:5432`.
- **Driver & ORM:** `psycopg 3` native binary driver with `SQLAlchemy 2.0` declarative models.
- **Relational Tables:**
  1. `transactions`: Stores raw transaction metadata, amounts, banks, and channels.
  2. `predictions`: Stores model scoring results, raw margin scores, Platt-calibrated probabilities, operating thresholds, and classification labels.
  3. `fraud_alerts`: Stores triage incidents generated when calibrated probability exceeds decision thresholds or reaches `HIGH`/`CRITICAL` risk tiers.
  4. `model_registry`: Stores frozen model metadata, PR-AUC, ROC-AUC, feature dimensions, and champion designations.
  5. `system_logs`: Stores system lifecycle events and batch execution audit trails.
- **Cascade & Integrity:** Foreign-key cascade rules ensure that deleting or archiving transactions maintains referential integrity across linked predictions and alerts.

### 2.4 Machine Learning Inference & Calibration
- **Model Registry:** Preloads all 6 Stage 6 model checkpoints into memory during FastAPI startup:
  - `optimized_lightgbm_app` (Application Champion: 93 features, $t^* = 0.1600$)
  - `optimized_catboost_combined` (Combined Champion: 95 features, $t^* = 0.9500$)
  - `optimized_xgboost_app` (93 features, $t^* = 0.2800$)
  - `optimized_catboost_app` (93 features, $t^* = 0.2200$)
  - `optimized_lightgbm_combined` (95 features, $t^* = 0.8800$)
  - `optimized_xgboost_combined` (95 features, $t^* = 0.9100$)
- **Preprocessing Pipeline:** `PreprocessingService` enforces strict feature alignment, categorical one-hot encoding, and RobustScaler median/IQR scaling matching Stage 4 artifacts.
- **Network Telemetry Validation:** Enforces that central clearing-house telemetry (`receiver_inflow_to_outflow_ratio_24h` and `receiver_distinct_senders_last_24h`) must be explicitly present when scoring with Combined models, returning HTTP 422 if omitted.
- **Probability Calibration:** Platt scaling calibrators ($p_{\text{cal}} = \sigma(w \cdot f(x) + b)$) are evaluated on the raw model margin score $f(x)$.

### 2.5 Explainable AI (TreeSHAP) Runtimes
- **Explainer Architecture:** Local explanations computed using `shap.TreeExplainer` instantiated on frozen tree ensembles.
- **Mathematical Space:** Efficiency holds in raw model margin log-odds space:
  $$f(x) = \phi_0 + \sum_{j=1}^{M} \phi_j$$
- **Additivity Verification:** The service verifies that the sum of local feature attributions plus the expected base value equals the model's raw margin score within numerical tolerance ($|f(x) - (\phi_0 + \sum \phi_j)| < 10^{-4}$).

---

## 3. Frontend-to-Backend Contract Mapping Audit

A systematic audit was conducted between frontend Axios service definitions (`frontend/src/services/`) and FastAPI route signatures (`src/backend/api/routes/`):

| Frontend Service Call | HTTP Method & Backend Path | Expected Payload / Params | Backend Response Schema | Audit Status |
| :--- | :--- | :--- | :--- | :--- |
| `predictionService.predictSingle` | `POST /api/v1/predict` | `SinglePredictionRequest` (`transaction`, `model_id`) | `SinglePredictionResponse` | **VERIFIED MATCH** |
| `predictionService.predictBatch` | `POST /api/v1/predict/batch` | `BatchPredictionRequest` (`transactions[]`, `model_id`) | `BatchPredictionResponse` | **VERIFIED MATCH** |
| `predictionService.getExplanation` | `POST /api/v1/explain` | `ExplanationRequest` (`transaction`, `model_id`, `top_n`) | `ExplanationResponse` | **VERIFIED MATCH** |
| `transactionService.listTransactions` | `GET /api/v1/transactions` | Query params: `limit`, `offset`, `sender_id`, `min_amount`, `max_amount` | `TransactionListResponse` | **VERIFIED MATCH** |
| `transactionService.getTransactionDetail`| `GET /api/v1/transactions/{id}` | Path param: `transaction_id` (string) | `TransactionDetailResponse` | **VERIFIED MATCH** |
| `alertService.listAlerts` | `GET /api/v1/alerts` | Query params: `limit`, `offset`, `alert_status`, `alert_level` | `AlertListResponse` | **VERIFIED MATCH** |
| `alertService.getAlertDetail` | `GET /api/v1/alerts/{id}` | Path param: `alert_id` (integer) | `AlertResponseItem` | **VERIFIED MATCH** |
| `alertService.updateAlertStatus` | `PATCH /api/v1/alerts/{id}` | Path param: `alert_id`, Body: `AlertStatusUpdate` (`alert_status`, `notes`) | `AlertResponseItem` | **VERIFIED MATCH** |
| `modelService.listModels` | `GET /api/v1/models` | None | `ModelListResponse` | **VERIFIED MATCH** |
| `modelService.getModelDetail` | `GET /api/v1/models/{id}` | Path param: `model_id` (string) | `ModelInfoItem` | **VERIFIED MATCH** |
| `analyticsService.getAnalyticsSummary` | `GET /api/v1/analytics/summary` | None | `AnalyticsSummaryResponse` | **VERIFIED MATCH** |
| `analyticsService.getHealth` | `GET /api/v1/health` | None | `HealthResponse` | **VERIFIED MATCH** |

---

## 4. Environment & Test Suite Verification

### 4.1 Environment Configuration
- **Backend:** `src/backend/core/config.py` specifies defaults:
  - `DATABASE_URL`: `postgresql+psycopg://postgres:admin@localhost:5432/upi_fraud_detection`
  - `TEST_DATABASE_URL`: `postgresql+psycopg://postgres:admin@localhost:5432/upi_fraud_detection_test`
  - `API_V1_PREFIX`: `/api/v1`
- **Frontend:** `frontend/.env` specifies:
  - `VITE_API_BASE_URL`: `http://localhost:8000/api/v1`

### 4.2 Existing Automated Test Suites
- **`tests/test_backend.py` (15 Tests):**
  - Model loading, single prediction, threshold comparison, Platt probability calibration, risk level categorization, batch vectorization, clearing-house telemetry rejection, and TreeSHAP margin additivity.
- **`tests/test_database.py` (16 Tests):**
  - Database connectivity, table schemas, transaction insertion, prediction insertion, foreign key cascades, duplicate handling, alert creation, alert triage status transitions, pagination, filtering, and database rollback handling.
- **Combined Test Execution:**
  - Total: 31 passed, 0 failed in 12.94s.

---

## 5. Identified Integration Targets for Stage 13

1. **Frontend Code Splitting (Phase 13.8):**
   - Refactor `App.tsx` from static imports to dynamic imports (`React.lazy()` and `Suspense`) to split the 855 KB bundle into route-level chunks, optimizing initial page load speed.
2. **End-to-End Test Suite Creation (Phase 13.9):**
   - Author `tests/test_integration_e2e.py` validating the entire loop: Frontend HTTP Request $\rightarrow$ FastAPI Endpoint $\rightarrow$ Machine Learning Inference $\rightarrow$ PostgreSQL Persistence $\rightarrow$ FastAPI Serialization $\rightarrow$ Client Response.
3. **Telemetry Validation Verification (Phase 13.3):**
   - Confirm that attempting Combined CatBoost inference without `receiver_inflow_to_outflow_ratio_24h` and `receiver_distinct_senders_last_24h` returns an explicit HTTP 422 error and renders the appropriate error banner on the frontend.
4. **Batch CSV Robustness (Phase 13.4):**
   - Confirm that batch inference gracefully handles malformed CSVs, empty rows, and caps execution at 1,000 transactions without data corruption.

---

## 6. Audit Conclusion

The repository is in a clean, consistent, and fully operational state. No breaking architectural defects or field mismatches exist between the frontend and backend. 

Phase 13.1 audit is officially complete. Authorization to proceed with contract verification and workflow execution is confirmed.
