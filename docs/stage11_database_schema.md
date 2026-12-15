# Stage 11: Database Schema Specification
## Relational Tables, Data Types, Constraints, and Entity-Relationship Topology

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Stage:** 11 — PostgreSQL Database Integration  
**Schema Version:** `b4fa422d39da` (Alembic Initial Migration)  

---

## 1. Entity-Relationship Diagram (ERD)

```mermaid
erDiagram
    transactions ||--o{ predictions : "has"
    transactions ||--o{ fraud_alerts : "triggers"
    predictions ||--o{ fraud_alerts : "generates"

    transactions {
        bigint id PK "autoincrement"
        varchar transaction_id UK "unique, indexed"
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
        bigint id PK "autoincrement"
        varchar transaction_id FK "references transactions(transaction_id)"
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
        bigint id PK "autoincrement"
        bigint prediction_id FK "references predictions(id)"
        varchar transaction_id FK "references transactions(transaction_id)"
        varchar alert_level "indexed"
        varchar alert_status "indexed"
        text alert_description
        timestamptz created_at "indexed"
        timestamptz updated_at
    }

    model_registry {
        bigint id PK "autoincrement"
        varchar model_name UK "unique"
        varchar model_type
        varchar model_configuration
        integer feature_count
        float operating_threshold
        varchar calibration_method
        boolean is_active
        timestamptz created_at
    }

    system_logs {
        bigint id PK "autoincrement"
        varchar event_type "indexed"
        text event_description
        varchar severity "indexed"
        timestamptz created_at "indexed"
    }
```

---

## 2. Table Specifications

### 2.1. `transactions` Table
Stores business and audit metadata for submitted UPI transactions.

| Column Name | Data Type | Nullable | Constraints & Defaults | Description |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `BigInteger` | No | Primary Key, Autoincrement | Internal surrogate key |
| `transaction_id` | `String(64)` | No | Unique, Indexed | Client tracking transaction ID |
| `transaction_timestamp` | `DateTime(tz)` | No | Indexed | Timestamp of transaction initiation |
| `transaction_amount` | `Float` | No | - | Transaction amount in INR |
| `sender_id` | `String(64)` | Yes | Indexed | Masked sender account ID |
| `receiver_id` | `String(64)` | Yes | Indexed | Masked receiver account ID |
| `transaction_channel` | `String(32)` | Yes | - | `APP_PAY`, `QR_CODE`, `INTENT`, etc. |
| `transaction_type` | `String(32)` | Yes | - | `PAYMENT`, `TRANSFER`, `DEBIT`, etc. |
| `sender_bank` | `String(32)` | Yes | - | Sender bank (`HDFC`, `SBI`, etc.) |
| `receiver_bank` | `String(32)` | Yes | - | Receiver bank (`ICICI`, `AXIS`, etc.) |
| `transaction_status` | `String(32)` | No | Default: `'COMPLETED'` | Status (`COMPLETED`, `PENDING`) |
| `created_at` | `DateTime(tz)` | No | Default: `CURRENT_TIMESTAMP` | Server ingestion timestamp |

**Normalization Note:** The 47 raw ML features include 27 continuous variables, many of which represent fleeting velocity windows (`txn_count_last_10m`, `txn_amount_sum_last_1h`). Persisting these derived velocity snapshots in the primary transactions table would cause extreme table bloat and violate relational normalization.

---

### 2.2. `predictions` Table
Stores immutable model inference records, calibration coordinates, and decision outcomes.

| Column Name | Data Type | Nullable | Constraints & Defaults | Description |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `BigInteger` | No | Primary Key, Autoincrement | Internal prediction ID |
| `transaction_id` | `String(64)` | No | FK $\rightarrow$ `transactions(transaction_id)` | Foreign key reference |
| `model_name` | `String(64)` | No | - | Identifier (e.g. `optimized_lightgbm_app`) |
| `model_configuration` | `String(32)` | No | - | `application_only` or `combined` |
| `raw_model_score` | `Float` | No | - | Raw decision margin $f(x)$ |
| `calibrated_probability` | `Float` | No | - | Platt-calibrated probability $\hat{p}_{\text{cal}}$ |
| `decision_threshold` | `Float` | No | - | Cost threshold $t^*$ ($0.16$ or $0.95$) |
| `predicted_class` | `Integer` | No | Indexed | Binary decision ($1=\text{FRAUD}, 0=\text{GENUINE}$) |
| `risk_level` | `String(16)` | No | Indexed | `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` |
| `prediction_timestamp` | `DateTime(tz)` | No | Indexed, Default: `NOW()` | Timestamp of inference evaluation |
| `inference_duration_ms` | `Float` | No | - | Measured prediction latency in ms |

---

### 2.3. `fraud_alerts` Table
Manages suspicious transaction alerts and investigative triage.

| Column Name | Data Type | Nullable | Constraints & Defaults | Description |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `BigInteger` | No | Primary Key, Autoincrement | Internal alert ID |
| `prediction_id` | `BigInteger` | No | FK $\rightarrow$ `predictions(id)` | Foreign key reference |
| `transaction_id` | `String(64)` | No | FK $\rightarrow$ `transactions(transaction_id)` | Foreign key reference |
| `alert_level` | `String(16)` | No | Indexed | `HIGH` or `CRITICAL` |
| `alert_status` | `String(32)` | No | Indexed, Default: `'OPEN'` | `OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE` |
| `alert_description` | `Text` | No | - | Detailed description of risk trigger |
| `created_at` | `DateTime(tz)` | No | Indexed, Default: `NOW()` | Alert generation timestamp |
| `updated_at` | `DateTime(tz)` | No | Default: `NOW()` | Status transition timestamp |

---

### 2.4. `model_registry` Table
Catalogs deployed model specifications matching Stage 6/7 frozen hyperparameters and calibrators.

| Column Name | Data Type | Nullable | Constraints | Description |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `BigInteger` | No | Primary Key | Internal registry ID |
| `model_name` | `String(64)` | No | Unique | e.g. `optimized_lightgbm_app` |
| `model_type` | `String(32)` | No | - | `GBDT` or `Oblivious_Trees` |
| `model_configuration` | `String(32)` | No | - | `application_only` or `combined` |
| `feature_count` | `Integer` | No | - | 93 or 95 |
| `operating_threshold` | `Float` | No | - | Stage 7 cost threshold $t^*$ |
| `calibration_method` | `String(64)` | No | - | Platt Scaling (Logistic Regression) |
| `is_active` | `Boolean` | No | Default: `True` | Whether model is active |
| `created_at` | `DateTime(tz)` | No | Default: `NOW()` | Registration timestamp |

---

### 2.5. `system_logs` Table
Audit trail recording application events and batch executions.

| Column Name | Data Type | Nullable | Constraints | Description |
| :--- | :--- | :---: | :--- | :--- |
| `id` | `BigInteger` | No | Primary Key | Internal log ID |
| `event_type` | `String(64)` | No | Indexed | e.g. `TRANSACTION_EVALUATED`, `BATCH_EVALUATED` |
| `event_description` | `Text` | No | - | Sanitized event narrative |
| `severity` | `String(16)` | No | Indexed | `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `created_at` | `DateTime(tz)` | No | Indexed | Event timestamp |

---

## 3. Indexing Strategy & Performance Rationale

1. **`transaction_id` B-Tree Index:** Present on both `transactions` and `predictions` to enable $O(\log N)$ joins when fetching transaction history.
2. **`predicted_class` & `risk_level` Indexes:** Enables sub-millisecond filtering on fraud prevalence queries without full table scans.
3. **`alert_status` Index:** Powers real-time dashboard queue views (`alert_status='OPEN'`).
4. **`created_at` & `prediction_timestamp` Indexes:** Enables rapid date-range slicing for compliance reporting and analytical aggregations.
