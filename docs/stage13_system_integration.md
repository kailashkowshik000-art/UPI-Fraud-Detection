# Stage 13: Full System Integration Architecture

## Project
**Fraud Detection in UPI Transactions Using Machine Learning**

---

## 1. System Integration Overview

Stage 13 establishes the verified operational link between all sub-systems developed across Stages 1 through 12. The complete system operates as a unified, decoupled, three-tier architecture:

```
+---------------------------------------------------------------------------------------+
|                                    PRESENTATION TIER                                   |
|                        React 19 + TypeScript + Vite + Tailwind CSS v4                  |
|                                                                                       |
|  [Dashboard]   [FraudDetection]   [BatchAnalysis]   [Transactions]   [Alerts]         |
|  [Explainability]   [ModelAnalytics]   [SystemStatus]                                  |
|                                                                                       |
|  - Route-Based Code Splitting: React.lazy() & Suspense                                |
|  - Optimized Production Bundle: 335 kB main chunk + modular view chunks               |
+-------------------------------------------+-------------------------------------------+
                                            |
                                            | HTTP REST / JSON (Port 8000)
                                            | CORS Enabled / Strict Pydantic Contracts
                                            v
+---------------------------------------------------------------------------------------+
|                                   APPLICATION TIER                                     |
|                              FastAPI ASGI Microservice                                 |
|                                                                                       |
|  - API Router (/api/v1): health, models, predict, batch, explain, txns, alerts, etc.  |
|  - Model Loader & Registry: 6 preloaded GBDT models + Platt Calibrators + RobustScaler|
|  - Preprocessing Service: 47 raw features -> 93/95 scaled feature matrix              |
|  - Prediction Service: Raw log-odds f(x) -> Platt calibrated probability p_cal        |
|  - Local TreeSHAP Explainer: Exact margin additivity f(x) = phi_0 + sum(phi_j)        |
+---------------------+-------------------------------------------+---------------------+
                      |                                           |
                      | SQLAlchemy 2.0 / psycopg 3                | Memory Buffer
                      v                                           v
+---------------------------------------------+   +-------------------------------------+
|                DATA TIER                    |   |           MODEL STORAGE             |
|          PostgreSQL 18 Database             |   |        Frozen Disk Checkpoints      |
|                                             |   |                                     |
|  - transactions (raw attributes & balances) |   |  - LightGBM App Champion (t*=0.1600)|
|  - predictions (scores, thresholds, classes)|   |  - CatBoost Combined (t*=0.9500)    |
|  - fraud_alerts (incidents & audit notes)   |   |  - XGBoost & Benchmarked Variants   |
|  - model_registry (metadata & benchmarks)   |   |  - Fitted Platt Calibrator Objects  |
|  - system_logs (system audit history)       |   |  - Stage 4 RobustScaler Dicts       |
+---------------------------------------------+   +-------------------------------------+
```

---

## 2. Component Integration Matrix

| Integration Point | Sender Component | Receiver Component | Protocol / Interface | Data Contract | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Int-01: Single Scoring** | `FraudDetection.tsx` | `POST /api/v1/predict` | HTTP POST | `SinglePredictionRequest` $\rightarrow$ `SinglePredictionResponse` | **VERIFIED (Passed)** |
| **Int-02: Batch Scoring** | `BatchAnalysis.tsx` | `POST /api/v1/predict/batch` | HTTP POST | `BatchPredictionRequest` $\rightarrow$ `BatchPredictionResponse` | **VERIFIED (Passed)** |
| **Int-03: Local SHAP** | `Explainability.tsx` | `POST /api/v1/explain` | HTTP POST | `ExplanationRequest` $\rightarrow$ `ExplanationResponse` | **VERIFIED (Passed)** |
| **Int-04: Txn Monitoring**| `Transactions.tsx` | `GET /api/v1/transactions` | HTTP GET | Query params $\rightarrow$ `TransactionListResponse` | **VERIFIED (Passed)** |
| **Int-05: Txn Detail** | `Transactions.tsx` | `GET /api/v1/transactions/{id}`| HTTP GET | Path param $\rightarrow$ `TransactionDetailResponse` | **VERIFIED (Passed)** |
| **Int-06: Alert Queue** | `Alerts.tsx` | `GET /api/v1/alerts` | HTTP GET | Query params $\rightarrow$ `AlertListResponse` | **VERIFIED (Passed)** |
| **Int-07: Alert Triage** | `Alerts.tsx` | `PATCH /api/v1/alerts/{id}` | HTTP PATCH | `AlertStatusUpdate` $\rightarrow$ `AlertResponseItem` | **VERIFIED (Passed)** |
| **Int-08: Model Catalog**| `ModelAnalytics.tsx` | `GET /api/v1/models` | HTTP GET | None $\rightarrow$ `ModelListResponse` | **VERIFIED (Passed)** |
| **Int-09: Dashboard KPIs**| `Dashboard.tsx` | `GET /api/v1/analytics/summary`| HTTP GET | None $\rightarrow$ `AnalyticsSummaryResponse` | **VERIFIED (Passed)** |
| **Int-10: Health Check** | `SystemStatus.tsx` | `GET /api/v1/health` | HTTP GET | None $\rightarrow$ `HealthResponse` | **VERIFIED (Passed)** |
| **Int-11: DB Persistence**| `prediction_service` | PostgreSQL Database | SQLAlchemy 2.0 | Insert `transactions`, `predictions`, `fraud_alerts` | **VERIFIED (Passed)** |

---

## 3. Data Flow & Transformation Pipelines

### 3.1 Online Real-Time Transaction Flow
```
User Input Form (47 features)
  │
  ▼ [Axios JSON POST]
FastAPI /predict Endpoint
  │
  ▼ [Pydantic Validation]
TransactionPayload (enforces ranges, types, categoricals)
  │
  ▼ [PreprocessingService]
Feature Engineering & Scaling:
  - 47 raw attributes -> 93 features (App) or 95 features (Combined)
  - RobustScaler medians & IQRs applied to numericals
  - Categorical variables one-hot encoded and aligned
  │
  ▼ [GBDT Model Evaluation]
Raw Margin Score: f(x) (unbounded log-odds)
  │
  ▼ [Platt Probability Calibration]
Calibrated Probability: p_cal = sigmoid(A * f(x) + B)
  │
  ▼ [Decision Threshold Comparison]
If p_cal >= t* (0.1600 for App; 0.9500 for Combined):
  - predicted_class = 1 (FRAUD)
  - risk_level = 'HIGH' or 'CRITICAL'
  - Automated Alert generated in `fraud_alerts`
Else:
  - predicted_class = 0 (GENUINE)
  - risk_level = 'LOW' or 'MEDIUM'
  │
  ▼ [PersistenceService]
Atomic insert into PostgreSQL `transactions` and `predictions`
  │
  ▼ [JSON Response]
Client receives SinglePredictionResponse (< 15 ms latency)
```

### 3.2 TreeSHAP Local Explainability Flow
```
Client Explain Request (Payload + Model ID + top_n)
  │
  ▼ [FastAPI /explain]
Retrieve pre-computed shap.TreeExplainer for selected model
  │
  ▼ [Local Tree Traversal]
Compute exact Shapley attributions in raw margin space:
  - Expected base value: phi_0
  - Feature attributions: phi_1, phi_2, ..., phi_M
  │
  ▼ [Additivity Efficiency Verification]
Verify numerical tolerance: |f(x) - (phi_0 + sum(phi_j))| < 1e-4
  │
  ▼ [Ranking & Categorization]
Sort attributions into:
  - top_positive_risk_contributors (phi_j > 0, pushes toward Fraud)
  - top_negative_risk_contributors (phi_j < 0, trust anchors pushing toward Genuine)
  │
  ▼ [JSON Response]
Rendered in horizontal waterfall chart on Frontend
```

---

## 4. Architectural Boundaries and Defenses

1. **Strict Metadata Exclusion:**
   - Tracking attributes (`transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`) are stripped before feature scaling and are never fed into ML decision trees.
2. **Central Telemetry Isolation:**
   - Attempting to evaluate `optimized_catboost_combined` without `receiver_inflow_to_outflow_ratio_24h` or `receiver_distinct_senders_last_24h` is immediately rejected with HTTP 422 before model invocation.
3. **Database Fault Isolation:**
   - All tests execute against an isolated test database (`upi_fraud_detection_test`). Development and evaluation records remain completely decoupled.
