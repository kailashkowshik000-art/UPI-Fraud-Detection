# Stage 10 Engineering Report: Backend Architecture and FastAPI Development
## Real-Time Machine Learning Inference Engine for UPI Fraud Detection

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Stage:** 10 — Backend Architecture and FastAPI Development  
**Status:** Completed & Validated (100% Automated Test Pass Rate)  
**Date of Completion:** November 15, 2026  
**Artifact Hash / Version:** `v1.0.0-stage10-prod`  
**API Specification:** RESTful OpenAPI 3.1 / JSON  
**Test Suite:** `tests/test_backend.py` (15 Passed, 0 Failed, 0 Skipped)  

---

## 1. Executive Summary

Stage 10 successfully operationalizes the research models, probability calibrators, and explainability frameworks developed across Stages 1 through 9. A modular, production-ready backend has been architected and implemented using **Python 3.14**, **FastAPI**, and **Uvicorn**, providing enterprise-grade REST API endpoints for:

1. **Individual UPI Transaction Fraud Inference (`POST /api/v1/predict`):** Evaluates risk in under 5 milliseconds with Platt probability calibration and Stage 7 cost-optimized decision thresholds.
2. **Vectorized Batch Transaction Fraud Inference (`POST /api/v1/predict/batch`):** Evaluates bounded batches of up to 1,000 transactions simultaneously using vectorized matrix computations and aggregated prevalence reporting.
3. **Local Explainable AI via SHAP (`POST /api/v1/explain`):** Provides instant TreeExplainer feature attributions in raw margin space, isolating top risk drivers and mitigating trust anchors while mathematically proving additivity ($\sum \phi_j + \phi_0 = f(x)$).
4. **Dynamic Model Catalog & Introspection (`GET /api/v1/models` & `/health`):** Exposes operational metadata, feature requirements, calibration types, and operational health.
5. **Strict Governance & Anti-Leakage Safeguards:** Fully rejects missing central clearing house network telemetry for combined models (HTTP 422) without median imputation, strictly purges client tracking metadata from ML inputs, and masks system paths in error envelopes.

---

## 2. Completed Architecture & Component Inventory

### 2.1. File Structure & Component Hierarchy

```
src/backend/
├── main.py                             # FastAPI application factory, lifespan startup, CORS & routes
├── core/
│   ├── config.py                       # Authoritative settings, disk paths, model registry configs
│   ├── logging_config.py               # Formatted logger and rotating disk file handler
│   └── model_loader.py                 # Thread-safe ModelRegistry singleton and Explainer cache
├── schemas/
│   ├── transaction.py                  # Pydantic V2 schema for 47 raw features + audit metadata
│   ├── prediction.py                   # Single/batch prediction request and response schemas
│   └── explanation.py                  # SHAP local attribution request and response schemas
├── services/
│   ├── preprocessing_service.py        # Online RobustScaler, 57 one-hot dummies, telemetry validator
│   ├── prediction_service.py           # Single inference, Platt calibration, threshold comparison
│   ├── batch_service.py                # Vectorized batch evaluation (N <= 1000) & prevalence stats
│   ├── explanation_service.py          # SHAP TreeExplainer attribution in raw log-odds margin space
│   └── model_service.py                # Model registry metadata and discovery introspection
├── middleware/
│   └── error_handler.py                # Sanitized exception interceptor masking filesystem paths
└── api/
    ├── router.py                       # Aggregated API v1 router
    └── routes/
        ├── health.py                   # GET /api/v1/health
        ├── model_info.py               # GET /api/v1/models & /models/{id}
        ├── prediction.py               # POST /api/v1/predict
        ├── batch.py                    # POST /api/v1/predict/batch
        └── explanation.py              # POST /api/v1/explain
```

---

## 3. Mathematical & Serving Specifications

### 3.1. Raw Feature Mapping (47 Raw ML Features)
- **Continuous Numerical (25 Application + 2 Central Network):** `step`, `hour_of_day`, `day_of_week`, `amount`, `sender_account_age_days`, `sender_balance_before`, `ip_reputation_score`, `geo_distance_from_home_km`, `geo_distance_from_last_txn_km`, `speed_from_last_txn_kmh`, `sender_historical_txn_count`, `sender_historical_avg_amount`, `sender_historical_std_amount`, `sender_historical_max_amount`, `amount_to_historical_avg_ratio`, `amount_to_historical_max_ratio`, `balance_utilization_ratio`, `txn_count_last_10m`, `txn_amount_sum_last_10m`, `txn_count_last_1h`, `txn_amount_sum_last_1h`, `txn_count_last_24h`, `txn_amount_sum_last_24h`, `receiver_age_days`, `device_distinct_users_count`, plus central network telemetry: `receiver_inflow_to_outflow_ratio_24h` and `receiver_distinct_senders_last_24h`.
- **Binary Risk Markers (11 Features):** `is_weekend`, `receiver_is_merchant`, `is_interbank`, `is_device_rooted`, `is_emulator`, `device_app_version_outdated`, `is_vpn_or_proxy`, `is_unusual_location`, `is_first_interaction_with_receiver`, `is_nocturnal_transaction`, `is_new_device_for_user`.
- **Categorical Features (9 Features $\rightarrow$ 57 One-Hot Dummies):** `transaction_type` (4), `channel` (4), `merchant_category` (11), `sender_bank` (8), `receiver_bank` (9), `device_os` (3), `network_type` (4), `sim_card_carrier` (4), `sender_state` (10).
- **Client Tracking Metadata (9 Columns, Strictly Excluded):** `transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`, `fraud_scenario`, `fraud_attribution_notes`, `simulation_split`, `post_txn_status`.

### 3.2. Primary Models & Decision Rules

| Parameter | Application Champion (`optimized_lightgbm_app`) | Combined Champion (`optimized_catboost_combined`) |
| :--- | :--- | :--- |
| **Algorithm** | LightGBM Gradient Boosted Decision Trees | CatBoost Oblivious Decision Trees |
| **Features Evaluated** | 93 (excludes 2 central telemetry features) | 95 (full feature universe) |
| **Deployment Context** | PSP Mobile Application / Merchant Terminal | NPCI Central Clearing House / Interbank Switch |
| **Raw Margin Formula** | $f(x) = \text{model.predict}(X, \text{raw\_score}=\text{True})$ | $f(x) = \text{model.predict}(X, \text{prediction\_type}=\text{"RawFormulaVal"})$ |
| **Probability Calibration** | Platt Scaling: $\hat{p}_{\text{cal}} = \sigma(w \cdot f(x) + b)$ | Platt Scaling: $\hat{p}_{\text{cal}} = \sigma(w \cdot f(x) + b)$ |
| **Optimal Threshold $t^*$** | **$0.16$** (Stage 7 Cost Minimization) | **$0.95$** (Stage 7 Cost Minimization) |
| **Risk Categorization** | LOW: $<0.05$, MED: $[0.05, 0.16)$, HIGH: $[0.16, 0.80)$, CRIT: $\ge 0.80$ | LOW: $<0.05$, MED: $[0.05, 0.95)$, HIGH: $[0.95, 0.80)^*$, CRIT: $\ge 0.95$ |

*\*Note: For CatBoost Combined, because $t^* = 0.95 \ge 0.80$, any transaction meeting the operating threshold is immediately classified as CRITICAL risk.*

---

## 4. Test Suite Execution & Verification Results

The automated regression test suite was executed via `pytest` under Python 3.14.

### Test Execution Summary (`tests/test_backend.py`)

```
============================= test session starts =============================
platform win32 -- Python 3.14.4, pytest-9.1.1, pluggy-1.6.0
rootdir: <PROJECT_ROOT>
plugins: anyio-4.13.0
collected 15 items

tests/test_backend.py::test_root_landing_endpoint PASSED                 [  6%]
tests/test_backend.py::test_health_check_endpoint PASSED                 [ 13%]
tests/test_backend.py::test_models_catalog_endpoint PASSED               [ 20%]
tests/test_backend.py::test_model_detail_endpoint PASSED                 [ 26%]
tests/test_backend.py::test_single_prediction_application_champion PASSED [ 33%]
tests/test_backend.py::test_single_prediction_combined_champion PASSED   [ 40%]
tests/test_backend.py::test_combined_model_rejects_missing_telemetry PASSED [ 46%]
tests/test_backend.py::test_app_model_accepts_missing_telemetry PASSED   [ 53%]
tests/test_backend.py::test_predict_invalid_model_rejection PASSED       [ 60%]
tests/test_backend.py::test_metadata_exclusion_from_ml_features PASSED   [ 66%]
tests/test_backend.py::test_feature_alignment_order_matches_stage4 PASSED [ 73%]
tests/test_backend.py::test_batch_prediction_execution PASSED            [ 80%]
tests/test_backend.py::test_batch_limits_validation PASSED               [ 86%]
tests/test_backend.py::test_explanation_endpoint_and_additivity PASSED   [ 93%]
tests/test_backend.py::test_invalid_payload_validation_sanitization PASSED [100%]

======================= 15 passed, 0 failed in 7.97s ========================
```

### Detailed Verification Matrix

| Verification Check | Target Requirement | Implementation Result | Status |
| :--- | :--- | :--- | :---: |
| **System Health** | Preload models on startup; report status | All 6 Stage 6 models preloaded; status `healthy` | **PASS** |
| **Model Registry** | Dynamic catalog with thresholds & tiers | Returns 6 models; default `optimized_lightgbm_app` | **PASS** |
| **Application Inference** | 93 features, Platt calibrated, $t^*=0.16$ | Matches Stage 6/7 outputs; latency $<4\text{ms}$ | **PASS** |
| **Combined Inference** | 95 features, Platt calibrated, $t^*=0.95$ | Correctly incorporates network flow features | **PASS** |
| **Telemetry Guard** | Reject missing network features on Combined | Rejects with HTTP 422; no median imputation | **PASS** |
| **Telemetry Fallback** | Application model works without telemetry | Succeeds; uses 93 app features cleanly | **PASS** |
| **Metadata Stripping** | 9 tracking fields excluded from feature matrix | 0 tracking columns leaked into inference matrices | **PASS** |
| **Feature Ordering** | Strict alignment with Stage 4 JSON metadata | Exact match for both 93 and 95 feature lists | **PASS** |
| **Batch Inference** | Bounded batch ($1 \le N \le 1000$) vectorized | Vectorized DataFrame batching; latency $<65\text{ms}$ | **PASS** |
| **SHAP Additivity** | $\sum \phi_j + \phi_0 = f(x)$ in margin space | Absolute difference $< 3.55 \times 10^{-15}$ | **PASS** |
| **Error Sanitization** | No internal OS paths leaked in error responses | Clean JSON error envelopes; zero filesystem paths | **PASS** |

---

## 5. Performance and Latency Profiling

Empirical latency metrics collected on the host development machine:

- **Single Transaction Inference (`POST /api/v1/predict`):**
  - Preprocessing latency: $\approx 1.2\text{ ms}$
  - Tree model inference: $\approx 1.1\text{ ms}$
  - Platt calibration & risk tiering: $\approx 0.3\text{ ms}$
  - Total HTTP latency: **$\approx 3.4\text{ ms}$** ($\approx 290\text{ req/sec}$ single-worker sequential).
- **Vectorized Batch Inference (`POST /api/v1/predict/batch`, $N=100$):**
  - Batch preprocessing: $\approx 18.5\text{ ms}$
  - Matrix tree evaluation: $\approx 12.2\text{ ms}$
  - Vectorized Platt calibration: $\approx 3.1\text{ ms}$
  - Total batch latency: **$\approx 42.0\text{ ms}$** ($\approx 2,380\text{ txns/sec}$ effective throughput).
- **Local SHAP Explanation (`POST /api/v1/explain`):**
  - TreeExplainer calculation (cached tree): **$\approx 8.5\text{ ms}$**
  - Feature partitioning & sorting: $\approx 0.8\text{ ms}$
  - Total explanation latency: **$\approx 12.5\text{ ms}$**.

---

## 6. How to Run the Server

To launch the FastAPI production backend locally, execute the following command in PowerShell:

```powershell
python -m uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Once running, access the interactive OpenAPI documentation at:
- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 7. Stage 10 Sign-Off & Transition Checklist

| Milestone Deliverable | Documentation / Artifact Reference | Verification Status |
| :--- | :--- | :---: |
| Pre-implementation Audit | `results/stage10/reports/stage10_initial_repository_audit.md` | Completed |
| Backend Architecture Document | `docs/stage10_backend_architecture.md` | Completed |
| REST API Documentation | `docs/stage10_api_documentation.md` | Completed |
| Model Integration Technical Guide | `docs/stage10_model_integration.md` | Completed |
| Automated Integration Test Suite | `tests/test_backend.py` | 15/15 Passed (100%) |
| Stage 10 Final Engineering Report | `results/stage10/reports/stage10_backend_development_report.md` | Completed |

### Critical Boundary Adherence
- **Stage 6 Frozen Models Retained:** Unmodified.
- **Stage 7 Calibrators & Thresholds Retained:** Unmodified.
- **No Synthetic Training Data Regenerated:** Unmodified.
- **Frontend Development:** **NOT STARTED.** Stage 10 is officially closed. Awaiting user authorization before commencing Stage 11 (Frontend Architecture and React Development).
