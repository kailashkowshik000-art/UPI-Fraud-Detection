# Stage 10: REST API Reference Documentation
## UPI Fraud Detection Machine Learning Service

**Service Base URL:** `http://localhost:8000`  
**API Prefix:** `/api/v1`  
**OpenAPI Specification:** `http://localhost:8000/openapi.json`  
**Interactive Swagger UI:** `http://localhost:8000/docs`  
**ReDoc Documentation:** `http://localhost:8000/redoc`  

---

## 1. Overview & Headers

All prediction, calibration, and explainability endpoints consume and produce JSON formatted data.

### Standard Request Headers
```http
Content-Type: application/json
Accept: application/json
```

### Standard Error Response Envelope
When any client error (4xx) or server error (500) occurs, the API returns a structured, sanitized error payload:

```json
{
  "success": false,
  "error": {
    "status_code": 422,
    "message": "Combined clearing house models require central network telemetry: ['receiver_inflow_to_outflow_ratio_24h', 'receiver_distinct_senders_last_24h'].",
    "type": "HTTPException",
    "details": []
  }
}
```

---

## 2. API Endpoints Reference

### 2.1. System & Health

#### `GET /`
Returns top-level service metadata, documentation links, and research disclaimers.

- **Response `200 OK`**:
```json
{
  "project": "UPI Fraud Detection API",
  "version": "1.0.0",
  "status": "online",
  "api_documentation": "/docs",
  "disclaimer": "Academic Research Prototype: All predictions, probability calibrations, and SHAP explanations are computed using synthetic UPI transaction models trained on simulated attack archetypes. This system does not connect to real banking infrastructure or NPCI networks, and does not represent validated commercial banking performance."
}
```

---

#### `GET /api/v1/health`
Monitors system operational status and checks whether models are loaded into memory.

- **Response `200 OK`**:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "models_loaded": 6,
  "loaded_model_ids": [
    "optimized_lightgbm_app",
    "optimized_catboost_combined",
    "optimized_xgboost_app",
    "optimized_catboost_app",
    "optimized_xgboost_combined",
    "optimized_lightgbm_combined"
  ],
  "disclaimer": "Academic Research Prototype: ..."
}
```

---

### 2.2. Model Registry & Discovery

#### `GET /api/v1/models`
Returns the full catalog of registered models, feature requirements, operating thresholds, and tiers.

- **Response `200 OK`**:
```json
{
  "total_models_available": 6,
  "default_model": "optimized_lightgbm_app",
  "models": [
    {
      "model_id": "optimized_lightgbm_app",
      "name": "Optimized LightGBM (Application-Only)",
      "tier": "Application Deployment Champion (PSP Client)",
      "feature_group": "application_only",
      "feature_count": 93,
      "operating_threshold": 0.16,
      "calibrator": "Platt Scaling (Logistic Regression)",
      "requires_network_telemetry": false,
      "is_default": true,
      "description": "LightGBM gradient-boosted tree trained on 93 client-accessible features (excludes central clearing house network flow telemetry). Calibrated with Platt Scaling."
    },
    {
      "model_id": "optimized_catboost_combined",
      "name": "Optimized CatBoost (Combined)",
      "tier": "Central Research Champion (NPCI Clearing House)",
      "feature_group": "combined",
      "feature_count": 95,
      "operating_threshold": 0.95,
      "calibrator": "Platt Scaling (Logistic Regression)",
      "requires_network_telemetry": true,
      "is_default": false,
      "description": "CatBoost model trained on all 95 features including 2 central clearing house telemetry features (receiver_inflow_to_outflow_ratio_24h, receiver_distinct_senders_last_24h)."
    }
  ],
  "disclaimer": "Academic Research Prototype: ..."
}
```

---

#### `GET /api/v1/models/{model_id}`
Retrieves configuration for a specific model ID.

- **Path Parameter:** `model_id` (string, e.g., `optimized_lightgbm_app`)
- **Response `200 OK`**: Returns individual `ModelInfoItem`.
- **Response `404 Not Found`**: Returned if `model_id` does not exist in registry.

---

### 2.3. Single Transaction Fraud Prediction

#### `POST /api/v1/predict`
Evaluates an individual UPI transaction payload, returning raw margin $f(x)$, uncalibrated probability $p_{\text{raw}}$, Platt-calibrated probability $\hat{p}_{\text{cal}}$, binary decision $\hat{y}$, and operational risk level.

- **Request Body:**
```json
{
  "transaction": {
    "transaction_id": "TXN_SAMPLE_001",
    "timestamp": "2026-11-15T14:30:00Z",
    "sender_id": "SENDER_9921",
    "receiver_id": "REC_4401",
    "device_id": "DEV_8820",
    "step": 1500,
    "hour_of_day": 14,
    "day_of_week": 2,
    "amount": 2500.0,
    "sender_account_age_days": 420.0,
    "sender_balance_before": 15000.0,
    "ip_reputation_score": 0.05,
    "geo_distance_from_home_km": 3.2,
    "geo_distance_from_last_txn_km": 1.5,
    "speed_from_last_txn_kmh": 0.75,
    "sender_historical_txn_count": 85.0,
    "sender_historical_avg_amount": 2200.0,
    "sender_historical_std_amount": 750.0,
    "sender_historical_max_amount": 10000.0,
    "amount_to_historical_avg_ratio": 1.136,
    "amount_to_historical_max_ratio": 0.25,
    "balance_utilization_ratio": 0.1667,
    "txn_count_last_10m": 0.0,
    "txn_amount_sum_last_10m": 0.0,
    "txn_count_last_1h": 1.0,
    "txn_amount_sum_last_1h": 2500.0,
    "txn_count_last_24h": 4.0,
    "txn_amount_sum_last_24h": 6800.0,
    "receiver_age_days": 180.0,
    "device_distinct_users_count": 1.0,
    "receiver_distinct_senders_last_24h": 3.0,
    "receiver_inflow_to_outflow_ratio_24h": 0.85,
    "is_weekend": 0,
    "receiver_is_merchant": 1,
    "is_interbank": 1,
    "is_device_rooted": 0,
    "is_emulator": 0,
    "device_app_version_outdated": 0,
    "is_vpn_or_proxy": 0,
    "is_unusual_location": 0,
    "is_first_interaction_with_receiver": 0,
    "is_nocturnal_transaction": 0,
    "is_new_device_for_user": 0,
    "transaction_type": "PAYMENT",
    "channel": "QR_CODE",
    "merchant_category": "GROCERY",
    "sender_bank": "HDFC",
    "receiver_bank": "ICICI",
    "device_os": "ANDROID",
    "network_type": "4G",
    "sim_card_carrier": "AIRTEL",
    "sender_state": "MAHARASHTRA"
  },
  "model_id": "optimized_lightgbm_app"
}
```

- **Response `200 OK`**:
```json
{
  "transaction_id": "TXN_SAMPLE_001",
  "model_id": "optimized_lightgbm_app",
  "model_name": "Optimized LightGBM (Application-Only)",
  "feature_group": "application_only",
  "features_used_count": 93,
  "raw_margin_score": -8.448043,
  "raw_probability": 0.000214,
  "calibrated_probability": 0.000002,
  "operating_threshold": 0.16,
  "predicted_class": 0,
  "predicted_label": "GENUINE",
  "risk_level": "LOW",
  "inference_time_ms": 3.452,
  "disclaimer": "Academic Research Prototype: ..."
}
```

- **Conditional Rejection `422 Unprocessable Content`**:
If `model_id="optimized_catboost_combined"` is called without central telemetry:
```json
{
  "success": false,
  "error": {
    "status_code": 422,
    "message": "Combined clearing house models require central network telemetry: ['receiver_inflow_to_outflow_ratio_24h', 'receiver_distinct_senders_last_24h']. In client application environments (PSP), select an Application-Only model (e.g. 'optimized_lightgbm_app') or provide verified clearing house telemetry.",
    "type": "HTTPException"
  }
}
```

---

### 2.4. Batch Transaction Fraud Prediction

#### `POST /api/v1/predict/batch`
Processes up to 1,000 transactions in a single vectorized pass.

- **Request Body:**
```json
{
  "transactions": [
    { /* TransactionPayload 1 */ },
    { /* TransactionPayload 2 */ }
  ],
  "model_id": "optimized_lightgbm_app"
}
```

- **Response `200 OK`**:
```json
{
  "model_id": "optimized_lightgbm_app",
  "summary": {
    "total_transactions": 2,
    "predicted_fraud_count": 0,
    "predicted_genuine_count": 2,
    "fraud_prevalence_pct": 0.0,
    "average_calibrated_probability": 0.000002,
    "high_or_critical_risk_count": 0,
    "operating_threshold": 0.16
  },
  "predictions": [
    {
      "transaction_id": "TXN_001",
      "model_id": "optimized_lightgbm_app",
      "calibrated_probability": 0.000002,
      "predicted_class": 0,
      "predicted_label": "GENUINE",
      "risk_level": "LOW"
    },
    {
      "transaction_id": "TXN_002",
      "model_id": "optimized_lightgbm_app",
      "calibrated_probability": 0.000002,
      "predicted_class": 0,
      "predicted_label": "GENUINE",
      "risk_level": "LOW"
    }
  ],
  "total_batch_latency_ms": 14.821,
  "disclaimer": "Academic Research Prototype: ..."
}
```

---

### 2.5. Local SHAP Prediction Explanation

#### `POST /api/v1/explain`
Decomposes an individual transaction's raw decision margin using `TreeExplainer`.

- **Request Body:**
```json
{
  "transaction": { /* TransactionPayload */ },
  "model_id": "optimized_lightgbm_app",
  "top_n": 3
}
```

- **Response `200 OK`**:
```json
{
  "transaction_id": "TXN_SAMPLE_001",
  "model_id": "optimized_lightgbm_app",
  "model_name": "Optimized LightGBM (Application-Only)",
  "feature_group": "application_only",
  "feature_count": 93,
  "base_value": -10.182839,
  "raw_margin_score": -8.448043,
  "calibrated_probability": 0.000002,
  "operating_threshold": 0.16,
  "predicted_label": "GENUINE",
  "top_positive_risk_contributors": [
    {
      "feature_name": "geo_distance_from_last_txn_km",
      "feature_value": -0.3843,
      "shap_attribution": 1.775008,
      "direction": "INCREASES_FRAUD_RISK"
    },
    {
      "feature_name": "txn_amount_sum_last_1h",
      "feature_value": 2499.0,
      "shap_attribution": 0.541201,
      "direction": "INCREASES_FRAUD_RISK"
    }
  ],
  "top_negative_risk_contributors": [
    {
      "feature_name": "channel_QR_CODE",
      "feature_value": 1,
      "shap_attribution": -0.860186,
      "direction": "DECREASES_FRAUD_RISK"
    },
    {
      "feature_name": "receiver_is_merchant",
      "feature_value": 1,
      "shap_attribution": -0.451022,
      "direction": "DECREASES_FRAUD_RISK"
    }
  ],
  "all_feature_attributions": {
    "step": -0.0125,
    "amount": 0.0432,
    "geo_distance_from_last_txn_km": 1.775008,
    "channel_QR_CODE": -0.860186
  },
  "output_space": "Raw Model Log-Odds Margin Space (f(x))",
  "explanation_note": "SHAP values quantify additive shifts in the model's raw log-odds margin f(x). Due to the non-linear sigmoid transformation of Platt calibration, SHAP values cannot be interpreted directly as linear percentage-point changes in calibrated probability.",
  "disclaimer": "Academic Research Prototype: ..."
}
```

---

## 3. Client Implementation Examples

### 3.1. Python Client Example

```python
import requests

BASE_URL = "http://localhost:8000/api/v1"

# 1. Check health
health_res = requests.get(f"{BASE_URL}/health")
print("Health Status:", health_res.json()["status"])

# 2. Run Single Prediction
payload = {
    "transaction": {
        "step": 1500, "hour_of_day": 14, "day_of_week": 2, "amount": 2500.0,
        "sender_account_age_days": 420.0, "sender_balance_before": 15000.0,
        "ip_reputation_score": 0.05, "geo_distance_from_home_km": 3.2,
        "geo_distance_from_last_txn_km": 1.5, "speed_from_last_txn_kmh": 0.75,
        "sender_historical_txn_count": 85.0, "sender_historical_avg_amount": 2200.0,
        "sender_historical_std_amount": 750.0, "sender_historical_max_amount": 10000.0,
        "amount_to_historical_avg_ratio": 1.136, "amount_to_historical_max_ratio": 0.25,
        "balance_utilization_ratio": 0.1667, "txn_count_last_10m": 0.0,
        "txn_amount_sum_last_10m": 0.0, "txn_count_last_1h": 1.0,
        "txn_amount_sum_last_1h": 2500.0, "txn_count_last_24h": 4.0,
        "txn_amount_sum_last_24h": 6800.0, "receiver_age_days": 180.0,
        "device_distinct_users_count": 1.0, "is_weekend": 0, "receiver_is_merchant": 1,
        "is_interbank": 1, "is_device_rooted": 0, "is_emulator": 0,
        "device_app_version_outdated": 0, "is_vpn_or_proxy": 0,
        "is_unusual_location": 0, "is_first_interaction_with_receiver": 0,
        "is_nocturnal_transaction": 0, "is_new_device_for_user": 0,
        "transaction_type": "PAYMENT", "channel": "QR_CODE",
        "merchant_category": "GROCERY", "sender_bank": "HDFC",
        "receiver_bank": "ICICI", "device_os": "ANDROID",
        "network_type": "4G", "sim_card_carrier": "AIRTEL",
        "sender_state": "MAHARASHTRA"
    },
    "model_id": "optimized_lightgbm_app"
}

pred_res = requests.post(f"{BASE_URL}/predict", json=payload)
data = pred_res.json()
print(f"Decision: {data['predicted_label']} (Calibrated Risk: {data['calibrated_probability']:.6f})")

# 3. Get Local SHAP Explanation
explain_res = requests.post(f"{BASE_URL}/explain", json=payload)
exp_data = explain_res.json()
print("Top Positive Risk Factor:", exp_data["top_positive_risk_contributors"][0]["feature_name"])
```

### 3.2. cURL Command Line Example

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {
      "step": 1500, "hour_of_day": 14, "day_of_week": 2, "amount": 2500.0,
      "sender_account_age_days": 420.0, "sender_balance_before": 15000.0,
      "ip_reputation_score": 0.05, "geo_distance_from_home_km": 3.2,
      "geo_distance_from_last_txn_km": 1.5, "speed_from_last_txn_kmh": 0.75,
      "sender_historical_txn_count": 85.0, "sender_historical_avg_amount": 2200.0,
      "sender_historical_std_amount": 750.0, "sender_historical_max_amount": 10000.0,
      "amount_to_historical_avg_ratio": 1.136, "amount_to_historical_max_ratio": 0.25,
      "balance_utilization_ratio": 0.1667, "txn_count_last_10m": 0.0,
      "txn_amount_sum_last_10m": 0.0, "txn_count_last_1h": 1.0,
      "txn_amount_sum_last_1h": 2500.0, "txn_count_last_24h": 4.0,
      "txn_amount_sum_last_24h": 6800.0, "receiver_age_days": 180.0,
      "device_distinct_users_count": 1.0, "is_weekend": 0, "receiver_is_merchant": 1,
      "is_interbank": 1, "is_device_rooted": 0, "is_emulator": 0,
      "device_app_version_outdated": 0, "is_vpn_or_proxy": 0,
      "is_unusual_location": 0, "is_first_interaction_with_receiver": 0,
      "is_nocturnal_transaction": 0, "is_new_device_for_user": 0,
      "transaction_type": "PAYMENT", "channel": "QR_CODE",
      "merchant_category": "GROCERY", "sender_bank": "HDFC",
      "receiver_bank": "ICICI", "device_os": "ANDROID",
      "network_type": "4G", "sim_card_carrier": "AIRTEL",
      "sender_state": "MAHARASHTRA"
    },
    "model_id": "optimized_lightgbm_app"
  }'
```
