# Dashboard Zero Data – Database Diagnostic Report

**Platform:** UPI Fraud Detection and Intelligence Platform  
**Diagnostic Date:** 2026-12-10  
**Mode:** Strictly Read-Only Database, Configuration, and API Inspection (Zero records modified, inserted, deleted, or migrated)

---

## Executive Verdict

The Dashboard and 3D Transaction Network displaying zeros (`Total Transactions: 0`, `Open Fraud Alerts: 0`, `Network Entities: 0`) for the currently logged-in Analyst (`analyst_demo_uid3`, `user_id = 3`) is **NOT a database outage, misconfigured test database, or SQL bug**.

It is **Phase 18/19 multi-user RBAC data isolation and legacy `NULL`-owner quarantine working strictly as designed**:
- The live backend is connected to `upi_fraud_detection`, which holds **`107` transactions**, **`300` predictions**, and **`64` fraud alerts**.
- However, **`97 / 107` transactions** (`290 / 300` predictions, `56 / 64` alerts) are pre-Phase 18 legacy records with `owner_user_id IS NULL`, **`9`** belong to `p20analyst` (`user_id = 9`), and **`1`** belongs to `p19a_215850` (`user_id = 7`).
- The active Analyst session (`analyst_demo_uid3`, `user_id = 3`) owns **`0` transactions**, **`0` predictions**, and **`0` fraud alerts**. Because Analyst queries filter strictly by `owner_user_id == 3`, all aggregates return `0`.

---

## 1. Active Database Identification & Comparison

Inspected directly from `src/backend/core/config.py`, `src/backend/db/database.py`, and live `GET http://127.0.0.1:8000/api/v1/health`:

| Property | Active Runtime Database (`DATABASE_URL`) | Phase 20.6 QA Test Database (`TEST_DATABASE_URL`) |
| :--- | :--- | :--- |
| **`APP_ENV`** | `development` | `development` |
| **Driver / Host / Port** | `postgresql+psycopg` · `localhost:5432` | `postgresql+psycopg` · `localhost:5432` |
| **Database Name** | `upi_fraud_detection` | `upi_fraud_detection_test` |
| **Same Database?** | **No (`SAME_DB = False`)** — isolated databases | Isolated QA database |
| **Live API Health (`/api/v1/health`)** | HTTP `200`, `database_connected: true`, `models_loaded: 6` | — |
| **Live DB Row Counts** | `users`: `10`, `transactions`: `107`, `predictions`: `300`, `fraud_alerts`: `64`, `user_sessions`: `51` | `users`: `609`, `transactions`: `1,471`, `predictions`: `1,541`, `fraud_alerts`: `171`, `user_sessions`: `536` |

> The active application points to the expected local development PostgreSQL database (`upi_fraud_detection`), not the test database.

---

## 2. Actual PostgreSQL Record Counts (`upi_fraud_detection`)

### 2.1 Transactions (`107` Total)
| `owner_user_id` | Account (`username` / `role`) | `transaction_status` | Count |
| :---: | :--- | :--- | ---: |
| `NULL` | Legacy Unowned (pre-Phase 18) | `COMPLETED` | **97** |
| `9` | `p20analyst` (`analyst`) | `COMPLETED` | **9** |
| `7` | `p19a_215850` (`analyst`) | `COMPLETED` | **1** |
| **`3`** | **`analyst_demo_uid3` (`analyst` — Active Session)** | — | **0** |

### 2.2 Predictions (`300` Total)
| `owner_user_id` | Account (`username`) | `predicted_class` | `risk_level` | Count |
| :---: | :--- | :---: | :--- | ---: |
| `NULL` | Legacy Unowned | `0` | `LOW` | **234** |
| `NULL` | Legacy Unowned | `1` | `CRITICAL` | **56** |
| `9` | `p20analyst` | `1` | `CRITICAL` | **7** |
| `9` | `p20analyst` | `0` | `LOW` | **2** |
| `7` | `p19a_215850` | `1` | `CRITICAL` | **1** |
| **`3`** | **`analyst_demo_uid3`** | — | — | **0** |

### 2.3 Fraud Alerts (`64` Total)
| `owner_user_id` | Account (`username`) | `alert_level` | `alert_status` | Count |
| :---: | :--- | :--- | :--- | ---: |
| `NULL` | Legacy Unowned | `CRITICAL` | `OPEN` | **48** |
| `NULL` | Legacy Unowned | `CRITICAL` | `RESOLVED` | **8** |
| `9` | `p20analyst` | `CRITICAL` | `OPEN` | **7** |
| `7` | `p19a_215850` | `CRITICAL` | `OPEN` | **1** |
| **`3`** | **`analyst_demo_uid3`** | — | — | **0** |

---

## 3. Current Analyst Ownership Verification

Read-only inspection of active non-revoked `user_sessions` (`revoked_at IS NULL AND expires_at > NOW()`) identified the currently active browser Analyst session:

- **User ID:** `3`
- **Username:** `analyst_demo_uid3`
- **Role:** `analyst`
- **Account Status:** `is_active = True`, `is_verified = False` (created `2026-12-08 14:32:01+05:30`, `last_login_at = 2026-12-10 21:32:09+05:30`, `last_seen_at = 2026-12-10 22:59:07+05:30`).
- *(Note: User `9` `p20analyst` also holds an automated verification session from `22:55:17+05:30` and owns `9` records.)*

**Root-Cause Checklist Evaluation (Step 3):**
1. *Does the database contain no transactions?* **No** — `107` transactions exist.
2. *Do transactions exist belonging to another user?* **Yes** — `10` transactions belong to `p20analyst` (`9`) and `p19a_215850` (`1`).
3. *Do transactions exist with `NULL` `owner_user_id`?* **Yes** — `97` legacy transactions have `owner_user_id IS NULL`.
4. *Are predictions missing for transactions?* **No** — `300` predictions exist (`9` for `p20analyst`, `290` for `NULL`, `1` for `p19a_215850`).
5. *Do graph queries exclude existing predictions?* **Only cross-user and `NULL`-owner rows**, per Phase 18/19 isolation.
6. *Is the app connected to a different database?* **No** — connected to `upi_fraud_detection`.

---

## 4. Admin vs. Analyst Visibility Comparison

Verified directly against live endpoints (`http://127.0.0.1:8000`) and SQL for `analyst_demo_uid3` (`user_id = 3`):

| Metric / Endpoint | Admin (`p18admin`, `id=5`) | Test Analyst (`p20analyst`, `id=9`) | Current Analyst (`analyst_demo_uid3`, `id=3`) |
| :--- | ---: | ---: | ---: |
| `total_transactions_analyzed` (`/analytics/summary`) | **107** | **9** | **0** |
| `total_predictions` (`/analytics/summary`) | **300** | **9** | **0** |
| `predicted_fraud_count` | **64** | **7** | **0** |
| `predicted_genuine_count` | **236** | **2** | **0** |
| `open_alerts` | **56** | **7** | **0** |
| `resolved_alerts` | **8** | **0** | **0** |
| `/api/v1/transactions` (`total`) | **107** | **9** | **0** |
| `/api/v1/predictions` (`total`) | **300** | **9** | **0** |
| `/api/v1/alerts` (`total`) | **64** | **7** | **0** |

This confirms that Admin sees all `107` operational records (including the `97` unowned legacy rows and other users' rows), whereas `analyst_demo_uid3` (`user_id = 3`) receives `0` solely due to having zero owned records.

---

## 5. Dashboard, Graph & Ingestion Query Analysis

### 5.1 Dashboard & Network Queries (`analytics.py`, `transactions.py`, `alerts.py`, `Dashboard.tsx`)
- **`GET /api/v1/analytics/summary`** (`src/backend/api/routes/analytics.py:35-47`):
  - For `analyst` (`scope_to_owner = True`), filters `TransactionModel.owner_user_id == owner_id`, `PredictionModel.owner_user_id == owner_id`, and `FraudAlertModel.owner_user_id == owner_id`.
  - For `admin` and read-only `viewer` aggregate summary (`scope_to_owner = False`), queries across all rows.
- **`GET /api/v1/transactions`** (`src/backend/api/routes/transactions.py:45-52`):
  - For non-admins, applies `.filter(TransactionModel.owner_user_id.is_not(None), TransactionModel.owner_user_id == owner_id)`.
- **`GET /api/v1/predictions`** (`src/backend/api/routes/predictions_history.py:45-60`):
  - For non-admins, applies `.filter(PredictionModel.owner_user_id.is_not(None), PredictionModel.owner_user_id == owner_id)` alongside optional `start_date` / `end_date` timestamp bounds (`prediction_timestamp >= start_date`, `<= end_date`).
- **`GET /api/v1/alerts`** (`src/backend/api/routes/alerts.py:43-50`):
  - For non-admins, applies `.filter(FraudAlertModel.owner_user_id.is_not(None), FraudAlertModel.owner_user_id == owner_id)`.
- **3D Transaction Network (`Dashboard.tsx:107-115` & `TransactionNetworkContainer.tsx:836-837`):**
  - Calls `listTransactions({ limit: 100 })` and `listRecentPredictionsPaged(500, { start_date, end_date })`. When `liveGraph.nodes.length === 0`, displays: `"No transaction records exist in PostgreSQL for your permitted scope."`

### 5.2 Data Ingestion Workflow (`dataset_service.py` vs. `prediction.py` / `batch.py`)
1. **Dataset Studio (`/api/v1/datasets/upload`):** `DatasetService._ingest_and_clean_dir` validates, cleans, and persists `raw.csv`, `cleaned.csv`, and `audit.json` **only inside disk session folders** (`results/workspace_sessions/datasets/<session_id>/`). Uploading or cleaning a CSV in Dataset Studio does **not** score transactions or insert rows into PostgreSQL `transactions`, `predictions`, or `fraud_alerts`.
2. **Single Prediction (`POST /api/v1/predict`) & Batch Prediction (`POST /api/v1/predict/batch`):**
   - Execute frozen model inference (`prediction_service.predict_single` / `batch_service.predict_batch`).
   - Persist atomically via `persistence_service.persist_single_prediction` / `persist_batch_predictions` into PostgreSQL `transactions`, `predictions`, and (when `predicted_class == 1` or `risk_level in ("HIGH", "CRITICAL")`) `fraud_alerts`, stamping `owner_user_id = principal_owner_id(principal)` (`3` for `analyst_demo_uid3`).

---

## 6. Root Cause Summary

1. **Primary Cause:** Logged-in Analyst `analyst_demo_uid3` (`user_id = 3`) has **never submitted single or batch fraud predictions under `user_id = 3`**, so `transactions`, `predictions`, and `fraud_alerts` hold **`0` rows owned by `user_id = 3`**.
2. **Enforced Isolation:** Phase 18/19 security policies prohibit ordinary Analysts from viewing the `97` legacy `owner_user_id IS NULL` records or other Analysts' (`p20analyst`, `p19a_215850`) transactions.
3. **Dataset Studio Expectation Gap:** Using Dataset Studio uploads/cleaning creates temporary workspace CSV sessions rather than operational PostgreSQL transaction telemetry.

---

## 7. Recommended Safe Correction & Steps to Populate Demonstration Data

**Security Rule:** Do **not** disable RBAC filters or expose `owner_user_id IS NULL` legacy records to ordinary Analysts.

To populate operational telemetry safely for `analyst_demo_uid3` (`user_id = 3`) without violating multi-user isolation:

### Option A — Populate Live Records Directly as Logged-In Analyst (Recommended)
1. *(Optional account housekeeping)* Complete email verification for `analyst_demo_uid3` (`is_verified` is currently `False`) if demonstrating verified account status.
2. **Score Individual Transactions (`/predict` or Dashboard Embedded Workspace):**
   - Load presets (e.g., `Genuine P2P`, `ATO Attack (F01)`, `Phishing Collect (F02)`) and click **Score Transaction & Persist**.
   - Each evaluation inserts a row into `transactions`, `predictions`, and (for flagged risks) `fraud_alerts` with `owner_user_id = 3`.
3. **Score a Batch CSV (`/batch`):**
   - Download the batch CSV template on `/batch` (or upload a schema-compatible batch CSV of 5–25 mixed genuine and high-risk synthetic transactions) and run **Execute Batch Prediction**.
   - Refresh `/dashboard` or `/network`: KPI cards, charts, alerts, and the **3D UPI Transaction Network** will populate immediately for `analyst_demo_uid3`.

### Option B — Demonstrate Existing Pre-Populated Accounts
- **Analyst view with existing data:** Sign in as `p20analyst` (currently owns `9` scored transactions, `7` fraud / `2` genuine predictions, `7` open alerts, `12` graph entities).
- **Administrator global view:** Sign in as `p18admin` (`107` total transactions, `300` predictions, `64` alerts, `100` network edges).
