# Stage 13: System Boundaries and Known Limitations

## Project
**Fraud Detection in UPI Transactions Using Machine Learning**

---

## 1. Academic & Synthetic Data Scope

### 1.1 Synthetic Data Provenance
- All machine learning models, probability calibrators, and decision thresholds developed in this project were trained, calibrated, and evaluated strictly on **synthetically generated UPI transaction datasets** (spanning Days 1 to 210, with 14 engineered fraud topologies).
- The dataset models realistic Indian payment network patterns (temporal cyclicality, device switching, account tenure, velocity bursts, and mule accounts), but does **not** contain real-world consumer banking records or proprietary financial data.

### 1.2 Non-Production Prototype Classification
- This platform is an **academic research prototype** designed to investigate machine learning methodology, threshold optimization, probability calibration, and explainability under severe class imbalance (1:130 prevalence).
- It must **not** be deployed into real-world payment gateways or banking production switches without prior retraining and clinical validation on authenticated, empirical payment data.

---

## 2. Telemetry and Institutional Deployment Boundaries

### 2.1 Central Network Telemetry Dependencies
- The **Combined Champion (`optimized_catboost_combined`)** relies on central clearing-house telemetry:
  1. `receiver_inflow_to_outflow_ratio_24h` (rapid liquidation indicator)
  2. `receiver_distinct_senders_last_24h` (mule fan-in degree)
- **Deployment Constraint:** In real-world payment architecture, these cross-institutional payee signals are only visible to the central clearing-house (NPCI / RBI) or the payee's acquiring bank. Standard consumer-facing UPI apps (Google Pay, PhonePe, Paytm) do not have visibility into the payee's account turnover.
- **Application Champion Alternative:** For client-side application deployments, the **Application Champion (`optimized_lightgbm_app`)** must be used. It operates strictly on payer-side application telemetry without requiring central switch access.

---

## 3. Computational and Scaling Boundaries

### 3.1 Single-Node Architecture
- The current implementation operates as a local monolithic microservice (FastAPI on Uvicorn + local PostgreSQL 18).
- High-availability distributed configurations (e.g. horizontal pod autoscaling, Redis caching, Kafka message ingestion, or database read-replicas) are out of scope for this academic phase.

### 3.2 Synchronous TreeSHAP Latency
- TreeSHAP local explanations are computed synchronously using `shap.TreeExplainer` on the CPU.
- While individual transaction explanation executes in under 40 ms, executing TreeSHAP over massive batches ($> 1,000$ transactions) concurrently would cause thread contention and increased latency. Batch explainability should be executed via asynchronous background workers in future iterations.

### 3.3 Batch Size Hard Limit
- The `/predict/batch` endpoint strictly enforces a maximum limit of **1,000 transactions per HTTP request**. Batches exceeding 1,000 records are rejected with HTTP 422 to prevent worker process memory exhaustion.

---

## 4. Security and Development Assumptions

- **Local Network Assumptions:** Development settings use open CORS (`allow_origins=["*"]`) and default PostgreSQL ports (`5432`) without SSL certificates. In any future containerized or hosted staging environment, CORS must be restricted to authenticated domains, and database connections must enforce TLS/SSL encryption.
- **Analyst Authentication:** The current incident triage queue records reviewer names via form inputs. Production deployments would require integration with corporate Single Sign-On (SSO / OAuth2 / OIDC) and Role-Based Access Control (RBAC).
