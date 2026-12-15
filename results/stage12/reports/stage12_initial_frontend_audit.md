# Stage 12: Initial Frontend Audit and Interface Contract Baseline
## Pre-Implementation Audit for React & Vite Frontend Architecture

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 12 — React Frontend Architecture and Development  
**Phase:** 12.1 — Repository Inspection & API Interface Audit  
**Date of Audit:** November 15, 2026  
**Auditor:** Frontend Systems Architecture Team  

---

## 1. Executive Summary

Prior to initiating React frontend development, an exhaustive audit of the repository, backend service, database models, and REST contracts was performed.

### Key Audit Findings:
1. **Frontend Directory Status:** No existing `frontend/` directory was detected. The frontend will be initialized from scratch as a standalone, modular React 19 + TypeScript + Vite project under `frontend/`.
2. **Runtime Environment:**
   - **Node.js:** `v24.18.0` (Active LTS / Modern JavaScript runtime).
   - **npm:** `11.16.0`.
   - **Backend API:** FastAPI running on `http://localhost:8000/api/v1`.
3. **CORS Policy:** FastAPI in `src/backend/main.py` is configured with `CORSMiddleware` using `allow_origins=["*"]`, `allow_methods=["*"]`, and `allow_headers=["*"]`, permitting seamless cross-origin communication from Vite development servers (`http://localhost:5173`).
4. **Backend Contracts Verified:** All 14 API endpoints required by the user interface are active, tested (31/31 backend/database automated tests passing), and strictly typed via Pydantic V2 schemas.

---

## 2. API Endpoint Inventory and Schema Mapping

The frontend interface contracts are mapped directly to existing FastAPI endpoints:

| Endpoint | HTTP Method | Frontend Consumer Page / Component | Backend Schema Reference |
| :--- | :---: | :--- | :--- |
| `/health` | `GET` | Global Header, System Status (`SystemStatus.tsx`) | `HealthResponse` |
| `/models` | `GET` | Model Analytics (`ModelAnalytics.tsx`), Forms | `ModelListResponse` |
| `/models/{id}` | `GET` | Model Analytics Detail Modal | `ModelInfoItem` |
| `/predict` | `POST` | Single Fraud Detection (`FraudDetection.tsx`) | Req: `SinglePredictionRequest`, Res: `SinglePredictionResponse` |
| `/predict/batch` | `POST` | Batch CSV Analysis (`BatchAnalysis.tsx`) | Req: `BatchPredictionRequest`, Res: `BatchPredictionResponse` |
| `/explain` | `POST` | Explainable AI (`Explainability.tsx`) | Req: `ExplanationRequest`, Res: `ExplanationResponse` |
| `/transactions` | `GET` | Transaction Monitoring (`Transactions.tsx`), Dashboard | `TransactionListResponse` |
| `/transactions/{id}` | `GET` | Transaction Detail Modal | `TransactionDetailResponse` |
| `/predictions` | `GET` | Prediction History Table | `PredictionListResponse` |
| `/predictions/{id}` | `GET` | Prediction Detail Inspector | `PredictionResponseItem` |
| `/alerts` | `GET` | Alert Management (`Alerts.tsx`), Dashboard | `AlertListResponse` |
| `/alerts/{id}` | `GET` | Alert Detail Drawer | `AlertResponseItem` |
| `/alerts/{id}` | `PATCH` | Alert Status Transition Dialog | Req: `AlertStatusUpdate`, Res: `AlertResponseItem` |
| `/analytics/summary` | `GET` | Executive Dashboard (`Dashboard.tsx`) | `AnalyticsSummaryResponse` |

---

## 3. Core Interface Models & Data Contracts

### 3.1. Single Transaction Payload (`TransactionPayload`)
The fraud detection form must collect or pre-populate the 47 raw features required by the backend:
- **Numerical (27):** `step`, `hour_of_day`, `day_of_week`, `amount`, `sender_account_age_days`, `sender_balance_before`, `ip_reputation_score`, `geo_distance_from_home_km`, `geo_distance_from_last_txn_km`, `speed_from_last_txn_kmh`, `sender_historical_txn_count`, `sender_historical_avg_amount`, `sender_historical_std_amount`, `sender_historical_max_amount`, `amount_to_historical_avg_ratio`, `amount_to_historical_max_ratio`, `balance_utilization_ratio`, `txn_count_last_10m`, `txn_amount_sum_last_10m`, `txn_count_last_1h`, `txn_amount_sum_last_1h`, `txn_count_last_24h`, `txn_amount_sum_last_24h`, `receiver_age_days`, `device_distinct_users_count`, plus central network telemetry: `receiver_inflow_to_outflow_ratio_24h` and `receiver_distinct_senders_last_24h`.
- **Binary Markers (11):** `is_weekend`, `receiver_is_merchant`, `is_interbank`, `is_device_rooted`, `is_emulator`, `device_app_version_outdated`, `is_vpn_or_proxy`, `is_unusual_location`, `is_first_interaction_with_receiver`, `is_nocturnal_transaction`, `is_new_device_for_user`.
- **Categorical (9):** `transaction_type`, `channel`, `merchant_category`, `sender_bank`, `receiver_bank`, `device_os`, `network_type`, `sim_card_carrier`, `sender_state`.
- **Tracking Metadata (Optional):** `transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`.

### 3.2. Prediction Response Contract (`SinglePredictionResponse`)
Outputs returned from `/api/v1/predict`:
- `raw_margin_score`: Float ($f(x)$)
- `raw_probability`: Float ($p_{\text{raw}}$)
- `calibrated_probability`: Float ($\hat{p}_{\text{cal}}$)
- `operating_threshold`: Float ($t^* = 0.16$ or $0.95$)
- `predicted_class`: Integer (0 or 1)
- `predicted_label`: String (`GENUINE` or `FRAUD`)
- `risk_level`: String (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)
- `inference_time_ms`: Float

### 3.3. SHAP Explanation Contract (`ExplanationResponse`)
Outputs returned from `/api/v1/explain`:
- `base_value`: Float ($\phi_0$)
- `raw_margin_score`: Float ($f(x)$)
- `top_positive_risk_contributors`: List of `{ feature_name, feature_value, shap_attribution, direction }`
- `top_negative_risk_contributors`: List of `{ feature_name, feature_value, shap_attribution, direction }`
- `all_feature_attributions`: Dict mapping feature name to float attribution.
- Educational note on raw margin space vs probability.

---

## 4. Architectural Boundaries and Rules

1. **Strictly No Mock Endpoints:** The frontend will consume live FastAPI endpoints exclusively. When database tables are empty, appropriate empty-state components (`No transactions recorded yet`, `No active fraud alerts`) will be displayed.
2. **Zero Inventions of Live Banking:** All disclaimers and UI footers will make clear that the dashboard visualizes an academic AI research prototype trained on synthetic attack simulations.
3. **Central Telemetry Visibility:** For the Combined CatBoost champion, the UI will clearly indicate when central clearing house telemetry is required and provide pre-set simulation scenarios (e.g. Rapid Mule Funnel vs Benign P2P).
