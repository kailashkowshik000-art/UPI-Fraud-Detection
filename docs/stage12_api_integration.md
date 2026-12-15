# Stage 12: API Integration & Service Architecture

## Project
**Fraud Detection in UPI Transactions Using Machine Learning**

---

## 1. Overview & Base Configuration

The frontend interacts with the FastAPI backend through a centralized Axios client configured in `frontend/src/services/api.ts`.

- **Base URL:** Defined via Vite environment variable `VITE_API_BASE_URL` (defaulting to `http://localhost:8000/api/v1`).
- **Timeout:** 30,000 ms to accommodate large batch inference and TreeSHAP calculations.
- **Headers:** `Content-Type: application/json`.
- **CORS:** Backend is configured with `allow_origins=["*"]`, `allow_methods=["*"]`, and `allow_headers=["*"]`.

---

## 2. Service-to-Endpoint Mapping Matrix

| Service File | Method | HTTP Method | FastAPI Endpoint | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `predictionService.ts` | `predictSingle` | `POST` | `/predict` | Scores a single transaction with Platt calibration and persistence. |
| `predictionService.ts` | `predictBatch` | `POST` | `/predict/batch` | Vectorized batch inference for up to 1,000 transactions. |
| `predictionService.ts` | `getExplanation` | `POST` | `/explain` | Decomposes local predictions into TreeSHAP margin attributions. |
| `transactionService.ts`| `listTransactions`| `GET` | `/transactions` | Retrieves paginated transaction records from PostgreSQL. |
| `transactionService.ts`| `getTransactionDetail`| `GET` | `/transactions/{id}` | Fetches linked transaction, predictions, and alerts. |
| `alertService.ts` | `listAlerts` | `GET` | `/alerts` | Triage queue of flagged fraud incidents with status filters. |
| `alertService.ts` | `getAlertDetail` | `GET` | `/alerts/{id}` | Inspects a single incident record. |
| `alertService.ts` | `updateAlertStatus`| `PATCH` | `/alerts/{id}` | Updates incident status (`OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`). |
| `modelService.ts` | `listModels` | `GET` | `/models` | Retrieves metadata, thresholds, and champions from registry. |
| `modelService.ts` | `getModelDetail` | `GET` | `/models/{id}` | Retrieves detailed schema and metrics for a specific model. |
| `analyticsService.ts` | `getAnalyticsSummary`| `GET` | `/analytics/summary` | Aggregated KPI stats (prevalence, total scored, open alerts). |
| `analyticsService.ts` | `getHealth` | `GET` | `/health` | Microservice uptime, DB connection, and model loading state. |

---

## 3. Request & Response Payload Contracts

### 3.1 Single Prediction (`POST /api/v1/predict`)
```json
// Request
{
  "transaction": {
    "step": 142,
    "amount": 87500.0,
    "hour_of_day": 3,
    "day_of_week": 6,
    "channel": "P2P",
    "transaction_type": "COLLECT_REQUEST",
    "is_weekend": 1,
    "sender_state": "Karnataka",
    "device_app_version_outdated": 1,
    "is_device_rooted": 0,
    "is_vpn_or_proxy": 1,
    "sender_account_age_days": 180,
    "sender_balance_before": 92000.0,
    "ip_reputation_score": 0.12,
    "receiver_inflow_to_outflow_ratio_24h": 14.8,
    "receiver_distinct_senders_last_24h": 28
  },
  "model_id": "optimized_lightgbm_app"
}

// Response
{
  "transaction_id": "TXN_SIM_A1B2C3D4",
  "model_id": "optimized_lightgbm_app",
  "model_name": "LightGBM Application Champion",
  "feature_group": "application_only",
  "features_used_count": 93,
  "raw_margin_score": 2.4512,
  "raw_probability": 0.9207,
  "calibrated_probability": 0.8845,
  "operating_threshold": 0.1600,
  "predicted_class": 1,
  "predicted_label": "FRAUD",
  "risk_level": "CRITICAL",
  "inference_time_ms": 1.28,
  "disclaimer": "Academic research prototype evaluated on synthetic UPI data."
}
```

### 3.2 TreeSHAP Local Explanation (`POST /api/v1/explain`)
```json
// Request
{
  "transaction": { ... },
  "model_id": "optimized_lightgbm_app",
  "top_n": 5
}

// Response
{
  "model_id": "optimized_lightgbm_app",
  "base_value": -4.6051,
  "raw_margin_score": 2.4512,
  "calibrated_probability": 0.8845,
  "operating_threshold": 0.1600,
  "predicted_label": "FRAUD",
  "top_positive_risk_contributors": [
    {
      "feature_name": "amount_to_historical_avg_ratio",
      "feature_value": 20.83,
      "shap_attribution": 1.842,
      "direction": "INCREASES_FRAUD_RISK"
    }
  ],
  "top_negative_risk_contributors": [
    {
      "feature_name": "sender_account_age_days",
      "feature_value": 180,
      "shap_attribution": -0.421,
      "direction": "DECREASES_FRAUD_RISK"
    }
  ],
  "output_space": "margin_log_odds",
  "explanation_note": "Additive efficiency f(x) = phi0 + sum phi_i holds strictly in margin space."
}
```

### 3.3 Alert Triage Status Update (`PATCH /api/v1/alerts/{id}`)
```json
// Request
{
  "alert_status": "RESOLVED",
  "notes": "Confirmed synthetic mule burst pattern; account frozen in test sandbox."
}

// Response
{
  "id": 4,
  "prediction_id": 12,
  "transaction_id": "TXN_SIM_87500",
  "alert_level": "CRITICAL",
  "alert_status": "RESOLVED",
  "alert_description": "Critical fraud risk detected (calibrated prob: 88.45%)",
  "created_at": "2026-11-15T21:10:00Z",
  "updated_at": "2026-11-15T21:40:00Z"
}
```

---

## 4. Defensive Error Handling

The central Axios client in `frontend/src/services/api.ts` intercepts network responses:
- **HTTP 422 Unprocessable Entity:** Formats validation field error messages into readable strings.
- **HTTP 404 Not Found:** Informs view components to render the `EmptyState` placeholder.
- **HTTP 500 / Server Offline:** Catches connection refused errors, triggering the top-level `ErrorBanner` while retaining cached UI state so analysts never experience blank-screen crashes.
