# Stage 10: Backend Architecture Documentation
## Real-Time Machine Learning Inference Engine for UPI Fraud Detection

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Stage:** 10 — Backend Architecture and FastAPI Development  
**Status:** Complete & Fully Validated  
**API Version:** `v1.0.0`  
**Base Route:** `/api/v1`  
**Execution Environment:** Python 3.14 / FastAPI / Uvicorn  

---

## 1. Executive Summary & Design Philosophy

The Stage 10 backend provides a modular, production-oriented inference server designed to serve frozen machine learning models trained and calibrated in Stages 6, 7, and 9. It bridges academic research and high-performance financial engineering by offering:

1. **Deterministic Online Preprocessing:** Replicates Stage 4 `RobustScaler` continuous scaling and one-hot dummy encoding using frozen empirical medians, IQRs, and category levels.
2. **Strict Boundary Segregation:** Separates client application environments (PSP / Payment Service Providers) from central clearing house environments (NPCI / Central Switching Network).
3. **Platt Probability Calibration:** Maps raw decision margins $f(x)$ through sigmoid logistic regression calibrators fitted on cross-validation distributions to output calibrated probabilities $\hat{p}_{\text{cal}} \in [0, 1]$.
4. **Stage 7 Decision Rule Enforcement:** Applies empirical cost-optimized thresholds ($t^* = 0.16$ for Application Champion; $t^* = 0.95$ for Combined Champion) minimizing total financial losses ($FN \times \text{Loss} + FP \times \text{Investigation Cost}$).
5. **Real-Time Local Explainability:** Uses cached TreeExplainers in raw margin space to compute additive Shapley values $\sum_{j=1}^M \phi_j + \phi_0 = f(x)$ with sub-10ms response times.
6. **Zero-Leakage Guarantee:** Systematically strips audit metadata (`transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`, etc.) prior to feature vector construction.

---

## 2. System Topology & Architecture

The architecture follows layered modular principles where transport, schema validation, domain processing, and machine learning inference are strictly separated.

```mermaid
flowchart TD
    Client["Client / PSP Application / API Consumer"] -->|HTTP REST Payload| Mware["Middleware & Security Layer\n(CORS, Error Sanitization, Path Masking)"]
    Mware --> FastRouter["FastAPI Application Router\n(/api/v1)"]

    subgraph Endpoints ["REST API Endpoints"]
        EP_Health["GET /health"]
        EP_Models["GET /models & /models/{id}"]
        EP_Predict["POST /predict"]
        EP_Batch["POST /predict/batch"]
        EP_Explain["POST /explain"]
    end

    FastRouter --> EP_Health
    FastRouter --> EP_Models
    FastRouter --> EP_Predict
    FastRouter --> EP_Batch
    FastRouter --> EP_Explain

    subgraph ServiceLayer ["Service Orchestration Layer"]
        PrepServ["PreprocessingService\n- Drops audit metadata\n- Enforces telemetry rules\n- RobustScaler normalization\n- One-hot category expansion"]
        PredServ["PredictionService\n- Computes raw margin f(x)\n- Evaluates Platt calibrator\n- Evaluates Stage 7 threshold\n- Assigns risk tiers"]
        BatchServ["BatchService\n- Vectorized DataFrame inference\n- Aggregated prevalence metrics\n- Bounded batch limits (N <= 1000)"]
        ExplServ["ExplanationService\n- TreeExplainer SHAP attributions\n- Additive margin decomposition\n- Top positive/negative risk drivers"]
        ModServ["ModelService\n- Metadata discovery\n- Feature group introspection"]
    end

    EP_Predict --> PredServ
    EP_Batch --> BatchServ
    EP_Explain --> ExplServ
    EP_Models --> ModServ

    PredServ --> PrepServ
    BatchServ --> PrepServ
    ExplServ --> PrepServ

    subgraph StorageRegistry ["In-Memory Model Registry (Singleton)"]
        MR_Models["Stage 6 Frozen Models\n(LightGBM, CatBoost, XGBoost)"]
        MR_Calibrators["Stage 7 Platt Calibrators\n(Logistic Regression)"]
        MR_Explainers["Cached TreeExplainers\n(SHAP)"]
        MR_Metadata["Preprocessing Metadata\n(Medians, IQRs, Dummies)"]
    end

    PrepServ -.->|Scalers & Mappings| MR_Metadata
    PredServ -.->|Predict & Calibrate| MR_Models
    PredServ -.->|Platt Sigmoid| MR_Calibrators
    ExplServ -.->|Margin Attribution| MR_Explainers
```

---

## 3. Directory and Package Layout

The implementation lives under `src/backend/` and follows standard Python package hierarchy:

```
src/backend/
├── __init__.py
├── main.py                     # FastAPI application factory, lifespan startup, CORS & routes
├── core/
│   ├── __init__.py
│   ├── config.py               # Pydantic Settings, authoritative disk paths, model registry configs
│   ├── logging_config.py       # Rotating log handler and formatted stream logger
│   └── model_loader.py         # ModelRegistry singleton, artifact preloading, explainer caching
├── schemas/
│   ├── __init__.py
│   ├── transaction.py          # Strict Pydantic V2 schema for 47 raw features + audit metadata
│   ├── prediction.py           # Request/response schemas for single/batch inference and catalog
│   └── explanation.py          # Request/response schemas for SHAP feature attributions
├── services/
│   ├── __init__.py
│   ├── preprocessing_service.py# Online RobustScaler, one-hot dummy encoder, telemetry validator
│   ├── prediction_service.py   # Single inference, Platt calibration, threshold comparator
│   ├── batch_service.py        # Vectorized batch evaluation (N <= 1000) and prevalence aggregator
│   ├── explanation_service.py  # Local SHAP attribution in raw log-odds margin space
│   └── model_service.py        # Model registry metadata and discovery introspection
├── middleware/
│   ├── __init__.py
│   └── error_handler.py        # Exception interceptor masking filesystem paths & stack traces
└── api/
    ├── __init__.py
    ├── router.py               # Aggregator mounting sub-routers under /api/v1
    └── routes/
        ├── __init__.py
        ├── health.py           # GET /api/v1/health
        ├── model_info.py       # GET /api/v1/models and GET /api/v1/models/{model_id}
        ├── prediction.py       # POST /api/v1/predict
        ├── batch.py            # POST /api/v1/predict/batch
        └── explanation.py      # POST /api/v1/explain
```

---

## 4. Key Component Responsibilities

### 4.1. Core Configuration (`core/config.py`)
- Defines immutable runtime settings using Pydantic.
- Centralizes absolute filesystem paths to `results/stage6/models`, `results/stage7/configurations`, `dataset/synthetic_2026/processed`, and `results/stage9/shap_values`.
- Maintains the authoritative registry of available models:
  - `optimized_lightgbm_app`: 93 features, $t^* = 0.16$, Default Application Champion.
  - `optimized_catboost_combined`: 95 features, $t^* = 0.95$, Central Clearing House Champion.
  - `optimized_xgboost_app`: 93 features, $t^* = 0.08$, Secondary Application Benchmark.
  - Secondary models: `optimized_catboost_app`, `optimized_xgboost_combined`, `optimized_lightgbm_combined`.
- Encapsulates risk tiers and mandatory academic synthetic disclaimers.

### 4.2. Model Registry & Lifespan Preloader (`core/model_loader.py`)
- Employs a thread-safe Singleton pattern (`ModelRegistry`).
- During FastAPI boot (`@asynccontextmanager lifespan`), preloads all 6 pickled models, 6 Platt calibrators, and preprocessing metadata into RAM.
- Caches `shap.TreeExplainer` instances per model on demand (`feature_perturbation="tree_path_dependent"`) so that subsequent explanation queries avoid tree compilation overhead.

### 4.3. Preprocessing Service (`services/preprocessing_service.py`)
- **Metadata Stripping:** Proactively drops 9 non-ML columns (`transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`, `fraud_scenario`, `fraud_attribution_notes`, `simulation_split`, `post_txn_status`).
- **Telemetry Validation:** Enforces strict conditional checks. When a `combined` model is queried, it asserts presence of:
  - `receiver_inflow_to_outflow_ratio_24h`
  - `receiver_distinct_senders_last_24h`  
  If either is `None`, raises HTTP 422 immediately. Median imputation is strictly prohibited.
- **RobustScaler Scaling:** Scales 25 application numericals (and 2 network numericals if combined) via:
  $$x_{\text{scaled}} = \frac{x - \text{median}_{\text{train}}}{\text{IQR}_{\text{train}}}$$
- **One-Hot Dummy Encoding:** Generates 57 dummy indicators based on Stage 4 categorical mappings. Unseen or absent levels receive 0.
- **Feature Vector Alignment:** Slices and reorders columns to guarantee exact match with frozen feature vectors (`feature_names_app.json` [93] or `feature_names_combined.json` [95]).

### 4.4. Prediction Service (`services/prediction_service.py`)
- Extracts raw log-odds margin $f(x)$:
  - LightGBM: `model.predict(X, raw_score=True)`
  - CatBoost: `model.predict(X, prediction_type="RawFormulaVal")`
  - XGBoost: `model.predict(X, output_margin=True)`
- Calculates uncalibrated probability $p_{\text{raw}} = \frac{1}{1 + e^{-f(x)}}$.
- Evaluates Platt calibrator:
  $$\hat{p}_{\text{cal}} = \frac{1}{1 + e^{-(w \cdot f(x) + b)}}$$
- Evaluates cost-optimal decision rule:
  $$\hat{y} = \begin{cases} 1 \quad (\text{FRAUD}) & \text{if } \hat{p}_{\text{cal}} \ge t^* \\ 0 \quad (\text{GENUINE}) & \text{if } \hat{p}_{\text{cal}} < t^* \end{cases}$$
- Assigns standardized operational risk levels:
  - `LOW`: $\hat{p}_{\text{cal}} < 0.05$
  - `MEDIUM`: $0.05 \le \hat{p}_{\text{cal}} < t^*$
  - `HIGH`: $t^* \le \hat{p}_{\text{cal}} < 0.80$
  - `CRITICAL`: $\hat{p}_{\text{cal}} \ge 0.80$

### 4.5. Batch Prediction Service (`services/batch_service.py`)
- Ingests arrays of up to 1,000 transaction payloads in a single HTTP request.
- Performs vectorized preprocessing, feeding the entire batch as an $(N, F)$ matrix into the model and calibrator in one pass.
- Returns comprehensive batch summaries: total evaluated, predicted fraud count, predicted genuine count, empirical fraud prevalence percentage, mean calibrated risk, and high/critical risk count.

### 4.6. Explanation Service (`services/explanation_service.py`)
- Employs TreeExplainer to decompose the model's raw decision margin:
  $$f(x) = \phi_0 + \sum_{j=1}^M \phi_j$$
- Partitions attributions into:
  - `top_positive_risk_contributors`: features pushing the score toward fraud ($\phi_j > 0$).
  - `top_negative_risk_contributors`: features mitigating risk / anchor of trust ($\phi_j < 0$).
- Discloses that SHAP values exist in raw log-odds space $f(x)$, explicitly clarifying the non-linear relationship with calibrated probability $\hat{p}_{\text{cal}}$.

### 4.7. Error Sanitization Middleware (`middleware/error_handler.py`)
- Standardizes all API error responses into `{ "success": false, "error": { "status_code": int, "message": str, "type": str, "details": list } }`.
- Intercepts uncaught Python exceptions, logging tracebacks to disk while serving clean generic 500 envelopes to clients. This prevents host operating system paths, file structure, or library internals from leaking to external callers.

---

## 5. Security Boundaries & Leakage Prevention

1. **Isolation from Host Infrastructure:** The API operates as a stateless web tier. Database connections, raw credential storage, or direct host access are disallowed.
2. **Audit Metadata Shielding:** The system guarantees that metadata columns (`transaction_id`, `sender_id`, `receiver_id`, `device_id`, `timestamp`) never enter the feature matrix. Unit tests confirm their absence with 100% pass rate.
3. **Imputation Prohibition:** Network telemetry features are never synthetically fabricated or imputed with default values in production endpoints. If network features are missing, requests targeting combined models are rejected with HTTP 422.

---

## 6. Academic Disclaimer

> **ACADEMIC RESEARCH PROTOTYPE DISCLAIMER**  
> All model artifacts, probability calibrators, and explainability routines integrated into this backend were developed and trained exclusively on synthetic UPI transaction data simulating predefined academic fraud archetypes. This system is not connected to NPCI production rails, Reserve Bank of India payment switches, or commercial banking APIs. It is intended purely for scientific evaluation, technical validation, and reproducible research.
