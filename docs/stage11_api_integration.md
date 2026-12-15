# Stage 11: REST API Database Integration Reference
## Relational History, Alert Management, and Analytics API Endpoints

**API Prefix:** `/api/v1`  
**Base URL:** `http://localhost:8000/api/v1`  
**Swagger UI:** `http://localhost:8000/docs`  

---

## 1. Relational Persistence Integration in Inference

### 1.1. `POST /api/v1/predict` (Enhanced with Persistence)
When a single prediction is evaluated, the endpoint now automatically and atomically records:
1. `TransactionModel`: Enters transaction metadata.
2. `PredictionModel`: Records raw margin, calibrated probability, threshold, and risk tier.
3. `FraudAlertModel`: Automatically created with status `OPEN` if $\hat{p}_{\text{cal}} \ge t^*$ or risk is `HIGH`/`CRITICAL`.
4. `SystemLogModel`: Records evaluation event.

Response schema and latency remain identical to Stage 10 ($\approx 3.4\text{ ms}$).

### 1.2. `POST /api/v1/predict/batch` (Enhanced with Bulk Persistence)
When a batch of transactions ($\le 1,000$) is evaluated, the records are inserted via bulk database operations within a single database transaction, generating batch audit events.

---

## 2. New Relational Query Endpoints

### 2.1. Transaction History

#### `GET /api/v1/transactions`
Retrieves paginated transaction records.

- **Query Parameters:**
  - `limit` (int, default: 50, max: 100)
  - `offset` (int, default: 0)
  - `sender_id` (string, optional)
  - `receiver_id` (string, optional)
  - `transaction_status` (string, optional)
  - `min_amount` (float, optional)
  - `max_amount` (float, optional)

- **Response `200 OK`**:
```json
{
  "total": 1250,
  "limit": 50,
  "offset": 0,
  "transactions": [
    {
      "id": 1,
      "transaction_id": "TXN_SAMPLE_001",
      "transaction_timestamp": "2026-11-15T14:30:00Z",
      "transaction_amount": 2500.0,
      "sender_id": "SENDER_9921",
      "receiver_id": "REC_4401",
      "transaction_channel": "QR_CODE",
      "transaction_type": "PAYMENT",
      "sender_bank": "HDFC",
      "receiver_bank": "ICICI",
      "transaction_status": "COMPLETED",
      "created_at": "2026-11-15T15:20:00Z"
    }
  ]
}
```

---

#### `GET /api/v1/transactions/{transaction_id}`
Retrieves an individual transaction along with its prediction history and associated fraud alerts.

- **Path Parameter:** `transaction_id` (string)
- **Response `200 OK`**:
```json
{
  "transaction": {
    "id": 1,
    "transaction_id": "TXN_SAMPLE_001",
    "transaction_timestamp": "2026-11-15T14:30:00Z",
    "transaction_amount": 2500.0,
    "sender_id": "SENDER_9921",
    "receiver_id": "REC_4401",
    "transaction_channel": "QR_CODE",
    "transaction_type": "PAYMENT",
    "sender_bank": "HDFC",
    "receiver_bank": "ICICI",
    "transaction_status": "COMPLETED",
    "created_at": "2026-11-15T15:20:00Z"
  },
  "predictions": [
    {
      "id": 1,
      "transaction_id": "TXN_SAMPLE_001",
      "model_name": "optimized_lightgbm_app",
      "model_configuration": "application_only",
      "raw_model_score": -8.448043,
      "calibrated_probability": 0.000002,
      "decision_threshold": 0.16,
      "predicted_class": 0,
      "risk_level": "LOW",
      "prediction_timestamp": "2026-11-15T15:20:01Z",
      "inference_duration_ms": 3.452
    }
  ],
  "alerts": []
}
```

---

### 2.2. Prediction History

#### `GET /api/v1/predictions`
Retrieves paginated historical predictions with multi-attribute filtering.

- **Query Parameters:**
  - `limit` (int, default: 50, max: 100)
  - `offset` (int, default: 0)
  - `model_name` (string, optional)
  - `predicted_class` (int, 0 or 1, optional)
  - `risk_level` (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`, optional)
  - `start_date` (ISO datetime, optional)
  - `end_date` (ISO datetime, optional)

---

#### `GET /api/v1/predictions/{prediction_id}`
Retrieves a specific prediction record by integer ID.

---

### 2.3. Fraud Alert Management

#### `GET /api/v1/alerts`
Retrieves paginated fraud alerts.

- **Query Parameters:**
  - `limit` (int, default: 50, max: 100)
  - `offset` (int, default: 0)
  - `alert_status` (`OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`, optional)
  - `alert_level` (`HIGH`, `CRITICAL`, optional)

---

#### `GET /api/v1/alerts/{alert_id}`
Retrieves an individual alert record.

---

#### `PATCH /api/v1/alerts/{alert_id}`
Updates the investigative triage status of a fraud alert.

- **Request Body:**
```json
{
  "alert_status": "RESOLVED",
  "notes": "Verified by fraud desk: confirmed legitimate user purchase."
}
```

- **Valid Status Values:** `OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`.
- **Response `200 OK`**: Returns updated `AlertResponseItem`.

---

### 2.4. System Analytics Summary

#### `GET /api/v1/analytics/summary`
Returns database-backed aggregated metrics.

- **Response `200 OK`**:
```json
{
  "total_transactions_analyzed": 1500,
  "total_predictions": 1500,
  "predicted_fraud_count": 31,
  "predicted_genuine_count": 1469,
  "fraud_prediction_percentage": 2.0667,
  "open_alerts": 12,
  "resolved_alerts": 19,
  "high_risk_transactions": 31,
  "disclaimer": "Academic Research Prototype: All predictions, probability calibrations, and SHAP explanations are computed using synthetic UPI transaction models trained on simulated attack archetypes. This system does not connect to real banking infrastructure or NPCI networks, and does not represent validated commercial banking performance."
}
```

---

## 3. Python Client Code Snippets

```python
import requests

BASE_URL = "http://localhost:8000/api/v1"

# 1. Fetch system analytics
analytics = requests.get(f"{BASE_URL}/analytics/summary").json()
print(f"Total Transactions: {analytics['total_transactions_analyzed']}")
print(f"Fraud Prediction Rate: {analytics['fraud_prediction_percentage']:.2f}%")
print(f"Open Alerts: {analytics['open_alerts']}")

# 2. Query open alerts
alerts = requests.get(f"{BASE_URL}/alerts", params={"alert_status": "OPEN", "limit": 5}).json()
for a in alerts["alerts"]:
    print(f"Alert #{a['id']} (Txn: {a['transaction_id']}) -> Level: {a['alert_level']}")

# 3. Update alert status
if alerts["alerts"]:
    alert_id = alerts["alerts"][0]["id"]
    update_res = requests.patch(
        f"{BASE_URL}/alerts/{alert_id}",
        json={"alert_status": "UNDER_REVIEW", "notes": "Investigator analyzing account velocity"}
    )
    print("Updated Status:", update_res.json()["alert_status"])
```
