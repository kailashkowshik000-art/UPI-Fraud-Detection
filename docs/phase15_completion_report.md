# Phase 15 Completion & System Validation Report

**Project:** UPI Fraud Detection Using Machine Learning  
**Phase:** Phase 15 (Steps 1–5) — Dataset Studio, Human-Readable SHAP Explanations, Supervised Learning Lab, Unsupervised Learning Lab & End-to-End Integration  
**Date:** December 7, 2026  
**Workspace:** `UPI-Fraud-Detection`

---

## 1. System Architecture Overview

Phase 15 extends the production FastAPI + PostgreSQL 18 + React/Vite AML Command Centre with four integrated, strictly boundary-enforced intelligence modules while leaving frozen Stage 4–14 research artifacts and live production inference endpoints intact:

- **Backend API Layer (`src/backend/`)**: Modular FastAPI routers under `/api/v1` backed by SQLAlchemy ORM models, Alembic migrations, in-memory `ModelRegistry` (6 frozen Stage 6/7 production models + calibrators), and isolated `ThreadPoolExecutor` workers for experimental ML Labs.
- **ML Lab & Explanation Layer (`src/ml_lab/`)**:
  - `explanation_mapper.py`: Deterministic mapper pairing exact raw log-odds TreeSHAP vectors with unscaled `TransactionPayload` telemetry.
  - `supervised_lab.py`: Isolated leakage-checked binary classification engine for experimental model training and comparison.
  - `unsupervised_lab.py`: Isolated zero-label outlier detection engine with 2D PCA projection, score distributions, and per-row deviation explainability.
- **Isolated Workspace Storage (`results/workspace_sessions/`)**:
  - `datasets/<session_id>/` — Raw CSV snapshots, human-readable cleaned CSV exports, and `audit.json` metadata.
  - `supervised_runs/<run_id>/` — Experimental `.pkl` preprocessors/models and `run_record.json` results.
  - `unsupervised_runs/<run_id>/` — Experimental preprocessors, `run_record.json`, and scored `anomaly_results.csv` exports.
- **Frontend Layer (`frontend/src/`)**: React 19 + TypeScript + Tailwind dark AML command-centre UI (`/datasets`, `/predict`, `/batch`, `/explain`, `/investigations`, `/alerts`, `/supervised`, `/unsupervised`) integrated across desktop and mobile navigation (`AppLayout.tsx`).

---

## 2. Dataset Studio (Step 1)

- **Purpose**: Safe ingestion, cleaning audit, raw-vs-cleaned side-by-side preview, schema readiness classification, and CSV download without altering original data semantics or fabricating missing amounts/IDs/labels.
- **Key Capabilities**:
  - CSV upload (50 MB guard) into isolated session workspaces (`DatasetService`).
  - Exact 100%-duplicate row deduplication (conflicting IDs flagged rather than silently dropped), whitespace/null normalization, timestamp standardization & chronological checks.
  - Schema fingerprinting (`synthetic_2026_47_features`, `custom_80k_20k_38_columns`, `generic_csv`) and binary target validation (`VALID_BINARY_SUPERVISED`, `INVALID_OR_UNUSABLE`, `NONE_DETECTED`).
  - Direct handoff buttons from Dataset Studio to **Supervised Lab** (`/supervised?dataset_ref=session:...`) when a valid binary target is detected and **Unsupervised Lab** (`/unsupervised?dataset_ref=session:...`) for any cleaned dataset.

---

## 3. Human-Readable SHAP Explainability & Investigation Actions (Step 2)

- **Purpose**: Translate exact additive margin-space TreeSHAP attributions ($f(x) = \phi_0 + \sum \phi_j$) into plain-English explanations grounded in unscaled telemetry alongside deterministic analyst actions.
- **Key Capabilities**:
  - **Single & Explain Endpoints (`/predict`, `/explain`)**: Map one-hot and scaled numeric TreeSHAP drivers back to unscaled raw values (`₹` amounts, transaction velocity counts, receiver tenure, VPN/device flags) via `HumanExplanationCard.tsx`.
  - **Vectorized Batch SHAP (`/predict/batch`)**: Runs a single vectorized TreeSHAP pass across batches, populating `Primary SHAP Reason` and expandable `Why Flagged?` drawers in `BatchAnalysis.tsx`.
  - **Authentic Snapshot Persistence**: Saves `transactions.raw_feature_snapshot` and `predictions.explanation_json` in PostgreSQL so `/transactions/{transaction_id}/explain` recomputes authentic SHAP without silent preset substitution. Legacy pre-Step-2 transactions display explicit `SNAPSHOT_UNAVAILABLE` notices instead of fabricated feature explanations.
  - **Triage Integration**: Embedded directly in `FraudDetection.tsx`, `BatchAnalysis.tsx`, `Explainability.tsx`, `Investigations.tsx`, and the `Alerts.tsx` incident triage modal.
  - **Windows Host TreeSHAP Fallback**: When `import shap` fails due to a host Application Control DLL block on `sklearn.ensemble._hist_gradient_boosting.histogram`, `ModelRegistry.get_explainer` falls back cleanly to LightGBM (`pred_contrib=True`), CatBoost (`type="ShapValues"`), and XGBoost (`pred_contribs=True`) built-in C++ `tree_path_dependent` TreeSHAP engines.

---

## 4. Supervised Learning Lab (Step 3)

- **Purpose**: Allow students and reviewers to train, compare, and inspect supervised binary fraud classifiers on Dataset Studio cleaned sessions or the curated `builtin:custom_80k_train` corpus inside an isolated non-production workspace.
- **Key Capabilities**:
  - Interactive inspection of **Input Features (`X`)** vs. **Target Label (`y`)** vs. **Quarantined Leakage/ID Columns**, plus class imbalance metrics (Genuine count, Fraud count, prevalence %, imbalance ratio).
  - Configurable chronological or stratified random splits (`70/30`, `75/25`, `80/20`), sample row caps, train-only `RobustScaler` or `StandardScaler`, balanced class weights vs. unweighted baseline, decision threshold slider, and random seed.
  - Side-by-side comparison table (`PR-AUC`, `ROC-AUC`, `F1-Score`, `Precision`, `Recall`, `TP / FP / FN`, training time), grouped Recharts metric bars, toggleable **Precision-Recall** and **ROC** comparison curves, per-model **Confusion Matrices (`TN`, `FP`, `FN`, `TP`)**, top learned feature importances, and plain-English evaluation summaries emphasizing PR-AUC under class imbalance.

---

## 5. Unsupervised Learning Lab (Step 4)

- **Purpose**: Discover statistically unusual transactions on unlabelled or labelled datasets without exposing any fraud label during fitting, clearly distinguishing **anomaly detection** from **supervised classification** and **confirmed fraud** (*an anomaly is not automatically fraud*).
- **Key Capabilities**:
  - Supports unlabelled and labelled Dataset Studio cleaned sessions plus `builtin:custom_80k_train`.
  - Inspects column roles, types, missing counts, unique values, and numeric mean/std.
  - Normalizes detector outputs onto a `0–100` anomaly severity scale alongside raw scores (explicitly distinct from fraud probabilities).
  - Visualizes **Anomaly Score Distribution** (stacked Normal vs. Anomaly histogram) and **2D PCA Projection** (`PC1` vs. `PC2` scatter plot).
  - Filterable (`Anomalies Only`, `All Inspected Rows`, `Normal Only`), searchable, and sortable transaction table with per-row **Individual Transaction Inspection** showing median/IQR scale deviations and categorical rarity frequencies.
  - CSV export (`anomaly_results.csv`) containing scored rows and anomaly reasons without leaking target labels.

---

## 6. Algorithms and Their Purposes

### Production Research Champions (Frozen Stage 6/7 — Read-Only)
- **Optimized LightGBM (Application-Only, 93 features, threshold `0.16`)**: Default client-side PSP scoring engine calibrated with Platt scaling.
- **Optimized CatBoost (Combined, 95 features, threshold `0.95`)**: Central clearing-house model including 24-hour receiver inflow/outflow network telemetry.
- **Benchmark Production Models**: `optimized_xgboost_app`, `optimized_catboost_app`, `optimized_xgboost_combined`, `optimized_lightgbm_combined`.

### Experimental Supervised Lab Models (`src/ml_lab/supervised_lab.py`)
1. `logistic_regression` (**Logistic Regression**): L2-regularized linear probability baseline for sanity checks against non-linear trees.
2. `decision_tree` (**Decision Tree Classifier**): Depth-constrained (`max_depth=8`, `min_samples_leaf=20`) single interpretable tree.
3. `lightgbm` (**LightGBM Classifier**): Leaf-wise histogram GBDT optimized for tabular fraud signals.
4. `xgboost` (**XGBoost Classifier**): Depth-wise regularized gradient boosting using `scale_pos_weight`.
5. `catboost` (**CatBoost Classifier**): Oblivious symmetric tree boosting suited to mixed numeric and categorical features.

### Experimental Unsupervised Lab Detectors (`src/ml_lab/unsupervised_lab.py`)
1. `local_outlier_factor` (**Local Outlier Factor — LOF**): Neighborhood density comparison detecting locally isolated transactions relative to `k` neighbors.
2. `dbscan` (**DBSCAN Density Clustering**): Spatial density clustering flagging noise points (`label == -1`) using adaptive `(1 - contamination)` k-NN distance `eps` calibration.
3. `pca_reconstruction` (**PCA Reconstruction Error**): Orthogonal subspace projection MSE flagging records that break normal linear feature correlations.
4. `one_class_svm` (**One-Class SVM, RBF Kernel**): Non-linear boundary estimator scoring observations outside typical feature support.
*(Note: `sklearn.ensemble.IsolationForest` is omitted on this host because importing `sklearn.ensemble` triggers Windows Application Control blocking on `sklearn.ensemble._hist_gradient_boosting.histogram`.)*

---

## 7. Data Leakage & Security Safeguards

- **Sealed Holdouts Blocked**: Both Supervised and Unsupervised Labs strictly exclude and reject `upi_fraud_demo_20k.csv`, `upi_synthetic_stage8_34k.csv`, `test.csv`, `validation.csv`, and `upi_demo_500_transactions.csv` by filename and token match (`HTTP 400`).
- **Hard Feature Quarantine**: Post-outcome/audit fields (`Fraud_Type`, `Transaction_Status`, `fraud_scenario`, `fraud_attribution_notes`, `simulation_split`, `post_txn_status`, `index`), identifiers (`Transaction_ID`, `Sender_ID`, `Receiver_ID`, `Device_ID`, `IP_Address`), and raw timestamp/date strings are excluded from `X` and rejected (`HTTP 400`) if requested explicitly.
- **Zero-Label Unsupervised Invariance**: `Fraud_Label` / `is_fraud` candidates are quarantined from all unsupervised preprocessing and fitting; optional post-hoc overlap diagnostics run strictly after scoring completes and never appear in exported CSVs.
- **Train-Only Preprocessing**: Inside Supervised Lab, `SimpleImputer`, `RobustScaler`/`StandardScaler`, and `OneHotEncoder` (`ColumnTransformer`) are fit strictly on `X_train` before transforming `X_test`.
- **Credential & Payment Instrument Privacy**: Zero PINs, CVVs, OTPs, or secrets are stored or logged anywhere in the backend/frontend or exported workspace files.

---

## 8. Phase 15 API Endpoints

| Module | Method & Path | Purpose |
|---|---|---|
| Dataset Studio | `GET /api/v1/datasets` | List uploaded cleaned workspace sessions |
| Dataset Studio | `POST /api/v1/datasets/upload` | Ingest CSV, clean, audit, and classify schema |
| Dataset Studio | `GET /api/v1/datasets/{session_id}` | Retrieve dataset audit summary |
| Dataset Studio | `GET /api/v1/datasets/{session_id}/preview` | Paginated raw vs. cleaned preview (`all` / `modified_only` / `flagged_only`) |
| Dataset Studio | `GET /api/v1/datasets/{session_id}/download` | Download cleaned human-readable CSV |
| SHAP Explainability | `GET /api/v1/transactions/{transaction_id}/explain` | Recompute authentic SHAP from `raw_feature_snapshot` (404 `SNAPSHOT_UNAVAILABLE` if legacy) |
| Supervised Lab | `GET /api/v1/supervised/datasets` | Catalog safe training datasets & 5 algorithms |
| Supervised Lab | `GET /api/v1/supervised/datasets/inspect` | Inspect features (`X`), binary target (`y`), class counts & quarantine |
| Supervised Lab | `POST /api/v1/supervised/train` | Validate leakage guards & launch background training |
| Supervised Lab | `GET /api/v1/supervised/runs` | List experimental supervised runs |
| Supervised Lab | `GET /api/v1/supervised/runs/{run_id}` | Poll training progress & fetch metrics, curves, confusion matrices |
| Unsupervised Lab | `GET /api/v1/unsupervised/datasets` | Catalog safe datasets (unlabelled & labelled) & 4 detectors |
| Unsupervised Lab | `GET /api/v1/unsupervised/datasets/inspect` | Inspect feature stats, nulls, & zero-label quarantine |
| Unsupervised Lab | `POST /api/v1/unsupervised/analyze` | Validate zero-label quarantine & launch background anomaly run |
| Unsupervised Lab | `GET /api/v1/unsupervised/runs` | List experimental unsupervised runs |
| Unsupervised Lab | `GET /api/v1/unsupervised/runs/{run_id}` | Poll progress & fetch scores, histogram, 2D PCA scatter, deviations |
| Unsupervised Lab | `GET /api/v1/unsupervised/runs/{run_id}/export` | Export scored anomaly CSV without target leakage |

---

## 9. Database Changes

- **Alembic Revision**: `c2a7e9b1d4f8_add_raw_feature_snapshot_and_explanation_json.py` (descends from `b4fa422d39da`), applied and verified on both `upi_fraud_detection` and `upi_fraud_detection_test`:
  - Added nullable JSON column `transactions.raw_feature_snapshot` to preserve authentic 47-feature inference payloads.
  - Added nullable JSON column `predictions.explanation_json` to store human-readable SHAP driver summaries and recommended actions alongside predictions.

---

## 10. Verification & Testing Summary

- **Combined Pytest Regression (`test_unsupervised_lab_stage15.py`, `test_supervised_lab_stage15.py`, `test_explanations_stage15.py`, `test_datasets_stage15.py`, `test_backend.py`, `test_database.py`, `test_integration_e2e.py`)**: **59 passed, 0 failed, 0 skipped** in 18.27s.
- **Stage 1 Architecture Suite (`test_stage1_architecture.py`)**: 5 passed, 1 pre-existing doc-wording failure (`test_documentation_consistency` checking Stage 1 `docs/dataset_architecture.md`, unrelated to Phase 15).
- **Frontend Production Build & Lint (`npm run build && npm run lint`)**: **0 TypeScript/Vite build errors** (built in 4.03s) and **0 `oxlint` errors** (38 warnings).
- **End-to-End Browser Verification (`http://127.0.0.1:5173`)**:
  - Verified all 4 workflows live (`/datasets` upload/preview/handoff, `/supervised` 5-model training & PR/ROC legend spacing, `/unsupervised` LOF + 2D PCA/histogram SVG plots at `522×288px` + CSV export, `/predict` -> `/investigations` -> `/alerts` authentic SHAP + legacy snapshot-unavailable handling).
  - Verified `/batch` table fits within its container at `1440×900` (`1139.20px <= 1144.80px`), clean Unicode formulas on `/explain` & `/alerts`, and mobile (`390×844`) navigation drawer links (`0` console errors, `0` HTTP `>= 400` failures).
- **Frozen Artifact Integrity**: Audited **228** files across `results/stage4..9`, `dataset/synthetic_2026`, `dataset/custom_80k_20k`, `models/custom_80k_20k`, and `results/custom_80k_20k` — `0` files modified during Phase 15.

---

## 11. Known Limitations

1. **Host Application Control Restrictions**: `sklearn.ensemble` (affecting `RandomForestClassifier`, `GradientBoostingClassifier`, and `IsolationForest`) is blocked on this Windows Python 3.14 environment due to an unsigned DLL policy on `sklearn/ensemble/_hist_gradient_boosting/histogram.cp314-win_amd64.pyd`. TreeSHAP seamlessly uses LightGBM/CatBoost/XGBoost C++ engines, and Supervised/Unsupervised Labs use compatible verified libraries.
2. **In-Memory Background Job Queue**: Experimental training and anomaly runs execute via `ThreadPoolExecutor` in FastAPI memory; while completed runs persist to `run_record.json` on disk, restarting FastAPI mid-run drops in-progress polling status.
3. **Distance/Kernel Row Caps**: Unsupervised detectors (`LOF`, `DBSCAN`, `One-Class SVM`) cap interactive analysis rows (up to `8,000` in UI / `15,000` in API) to maintain responsive browser latency on CPU.
4. **Legacy Pre-Step-2 Database Rows**: Historical transactions scored prior to Alembic migration `c2a7e9b1d4f8` have `raw_feature_snapshot = NULL` and intentionally surface an unavailability message rather than fabricating SHAP drivers.

---

## 12. Research vs. Experimental Model Distinction

- **Frozen Production Research Models (`results/stage6/models/`, `results/stage7/configurations/`, `/api/v1/models`)**: Authoritative 6 models evaluated in Stages 4–14 with calibrated Platt probabilities and operational thresholds (`t* = 0.16` LightGBM App, `t* = 0.95` CatBoost Combined). Used by `/predict`, `/predict/batch`, `/explain`, Alerts, and Investigations.
- **Experimental Lab Models (`results/workspace_sessions/supervised_runs/`, `results/workspace_sessions/unsupervised_runs/`)**: Marked `experimental_only: true`, `production_registered: false`. Strictly isolated for interactive teaching, leakage-safe experimentation, and anomaly exploration — never promoted into `/api/v1/models` or production inference routes without separate validation and approval.
