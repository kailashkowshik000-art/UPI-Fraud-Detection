# STAGE 10 INITIAL REPOSITORY INSPECTION AND ARTIFACT AUDIT REPORT

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 10 — Backend Architecture and FastAPI Development  
**Document:** Initial Repository Inspection & Pre-Implementation Audit  
**Execution Date:** 2026-11-15  
**Status:** COMPLETE — All Artifacts Verified & Cataloged  

---

## 1. PURPOSE & AUDIT SCOPE

In accordance with Section 2 of the Stage 10 instructions, this initial audit inspects the complete existing project repository to locate, verify, and catalog all pre-existing trained model artifacts, probability calibrators, decision threshold configurations, feature dictionaries, and preprocessing metadata prior to constructing the backend architecture.

### Core Non-Duplication Principle
To ensure scientific consistency and prevent technical debt, the backend must strictly reuse existing verified assets:
- **No retraining of models.**
- **No recreation of scaling parameters or encoders.**
- **No modification of decision thresholds or calibration functions.**
- **No duplication of feature ordering definitions.**

---

## 2. INVENTORY OF PRECEDING ARTIFACTS

### 2.1 Stage 6 Frozen Trained Model Artifacts
All six optimized gradient-boosted tree models reside in `results/stage6/models/`. Their file sizes and SHA-256 integrity checksums were audited directly from disk:

| Model Configuration | File Path | File Size | SHA-256 Checksum (Prefix) | Feature Count | Verified Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Optimized LightGBM (App-Only)** *(Primary App Champion)* | `results/stage6/models/optimized_lightgbm_app.pkl` | 574,124 bytes | `40F57218102A4866` | 93 features | **INTACT** |
| **Optimized CatBoost (Combined)** *(Primary Research Champion)* | `results/stage6/models/optimized_catboost_combined.pkl` | 94,851 bytes | `524DBC97783BBFA6` | 95 features | **INTACT** |
| **Optimized XGBoost (App-Only)** | `results/stage6/models/optimized_xgboost_app.pkl` | 650,614 bytes | `D83C560CA2BA3AE5` | 93 features | **INTACT** |
| **Optimized CatBoost (App-Only)** | `results/stage6/models/optimized_catboost_app.pkl` | 94,781 bytes | `AD2A9EE14D99D89B` | 93 features | **INTACT** |
| **Optimized XGBoost (Combined)** | `results/stage6/models/optimized_xgboost_combined.pkl` | 331,170 bytes | `ECDA9124B14382E9` | 95 features | **INTACT** |
| **Optimized LightGBM (Combined)** | `results/stage6/models/optimized_lightgbm_combined.pkl` | 258,246 bytes | `D804C2B60C0DF07A` | 95 features | **INTACT** |
| **Champion Model Alias** | `results/stage6/models/champion_model.pkl` | 94,851 bytes | `524DBC97783BBFA6` | 95 features | **INTACT** |

*Accompanying Metadata Artifacts:*
- `results/stage6/models/feature_names_app.json` (93 features, SHA-256: `2E70B603AC2599EC`)
- `results/stage6/models/feature_names_combined.json` (95 features, SHA-256: `A6007081390A3EF2`)
- `results/stage6/models/champion_model_metadata.json` (2,601 bytes)

---

### 2.2 Stage 7 Decision Configurations & Probability Calibrators
All calibrators and threshold configurations reside in `results/stage7/configurations/`:

**Table 2: Calibrators & Threshold Configurations Inventory**
| Configuration / Calibrator Artifact | File Path | Parameters / Settings | Operational Threshold ($t^*$) | Effective Margin Cutoff ($f^*$) |
| :--- | :--- | :--- | :---: | :---: |
| **LightGBM App Champion Platt Calibrator** | `calibrator_optimized_lightgbm_application_only_platt.pkl` | $w = 1.210086$, $b = -2.828765$ | **0.16** | **+0.9673** |
| **CatBoost Combined Champion Platt Calibrator**| `calibrator_optimized_catboost_combined_platt.pkl` | $w = 1.269859$, $b = -2.851888$ | **0.95** | **+4.5645** |
| **App Champion Threshold Config** | `champion_application_threshold_config.json` | Min financial cost ($C_{FN}=1000, C_{FP}=20$) | **0.16** | +0.9673 |
| **Combined Champion Threshold Config** | `champion_combined_threshold_config.json` | Min financial cost ($C_{FN}=1000, C_{FP}=20$) | **0.95** | +4.5645 |
| **Secondary Platt Calibrators** | `calibrator_optimized_xgboost_application_only_platt.pkl` | Logistic Regression (1D) | 0.08 | — |
| | `calibrator_optimized_catboost_application_only_platt.pkl` | Logistic Regression (1D) | 0.22 | — |
| | `calibrator_optimized_xgboost_combined_platt.pkl` | Logistic Regression (1D) | 0.94 | — |
| | `calibrator_optimized_lightgbm_combined_platt.pkl` | Logistic Regression (1D) | 0.92 | — |
| **Isotonic Calibrator Alternatives** | `calibrator_optimized_*_isotonic.pkl` (6 files) | Isotonic Regression | — | — |

---

### 2.3 Preprocessing & Encoders Inventory
The frozen Stage 4 transformation artifacts reside in `dataset/synthetic_2026/processed/`:

1. **`preprocessing_metadata.json` (7,338 bytes):**
   - **`scaling`:** Contains `center_medians` and `scale_iqrs` for all 26 continuous numerical features fit using `RobustScaler` on the training split.
   - **`ordered_encoded_features`:** Exactly 95 ordered column headers defining the ground-truth feature space of the Combined models.
2. **`feature_mapping.json` (5,456 bytes):**
   - **`binary_features` (11 features):** `is_new_device_for_user`, `is_unusual_location`, `is_nocturnal_transaction`, `is_weekend`, `is_salary_cycle`, `is_holiday_season`, `is_repeat_receiver`, `receiver_is_merchant`, `sender_is_kyc_verified`, `is_emulator`, `is_vpn_or_proxy`.
   - **`categorical_mappings` (9 columns $\rightarrow$ 58 one-hot dummies):**
     - `transaction_type` (4 dummies): `COLLECT_REQUEST`, `DEBIT`, `PAYMENT`, `TRANSFER`.
     - `channel` (4 dummies): `APP_PAY`, `COLLECT_MANDATE`, `INTENT`, `QR_CODE`.
     - `merchant_category` (11 dummies): `DINING`, `EDUCATION`, `ENTERTAINMENT`, `FINANCIAL_SERVICES`, `GAMING`, `GROCERY`, `HEALTH`, `P2P_TRANSFER`, `SHOPPING`, `TRAVEL`, `UTILITIES`.
     - `sender_bank` (8 dummies): `AXIS`, `BOB`, `HDFC`, `ICICI`, `INDUSIND`, `KOTAK`, `PNB`, `SBI`.
     - `receiver_bank` (9 dummies): `AXIS`, `BOB`, `HDFC`, `ICICI`, `INDUSIND`, `KOTAK`, `PNB`, `SBI`, `YES_BANK`.
     - `device_os` (3 dummies): `ANDROID`, `IOS`, `WEB`.
     - `network_type` (4 dummies): `3G`, `4G`, `5G`, `WIFI`.
     - `sim_card_carrier` (4 dummies): `AIRTEL`, `BSNL`, `JIO`, `VI`.
     - `sender_state` (10 dummies): `ANDHRA_PRADESH`, `DELHI`, `GUJARAT`, `KARNATAKA`, `MAHARASHTRA`, `RAJASTHAN`, `TAMIL_NADU`, `TELANGANA`, `UTTAR_PRADESH`, `WEST_BENGAL`.
3. **Excluded Audit Metadata Columns (9 columns):**
   - `transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`, `fraud_scenario`, `fraud_attribution_notes`, `simulation_split`, `post_txn_status`.

---

### 2.4 Stage 9 SHAP Explainability Artifacts
The explainability assets reside in `results/stage9/`:
- **Compressed Arrays (`results/stage9/shap_values/`):** 6 `.npz` files storing calculated cohort SHAP values.
- **Global Feature Metrics (`results/stage9/metrics/`):** `top20_features_app_champion.csv`, `top20_features_combined_champion.csv`, `global_feature_importance.csv`.
- **Explanation Utilities:** `simulation/run_stage9_shap_explainability.py` establishes the exact TreeExplainer instantiation protocol and additivity validation.

---

## 3. REUSABLE CODE MODULES & ARCHITECTURAL MAPPING

To maintain consistency with Stages 4–9, the backend services will reuse the proven data processing algorithms:

```
[Raw Client Payload] (JSON)
       │
       ▼
[schemas/transaction.py] ──> Strict Pydantic V2 Type & Range Validation
       │
       ▼
[services/preprocessing_service.py]
       ├─> Extracts & validates required numerical, binary, and categorical inputs
       ├─> Rejects payload if network telemetry missing when Combined model is requested
       ├─> Scales 26 numerical columns with frozen RobustScaler medians & IQRs
       ├─> Formats 11 binary columns (0/1 integers)
       ├─> Expands 9 categoricals into 58 frozen one-hot dummy columns
       └─> Orders features into exactly 93 (App) or 95 (Combined) columns
       │
       ▼
[services/prediction_service.py]
       ├─> Selects model from core/model_loader.py registry
       ├─> Executes predict_proba / predict (output_margin)
       ├─> Computes raw log-odds margin f(x) and raw probability p_raw
       ├─> Evaluates Platt Scaler: p_cal = σ(w · f(x) + b)
       ├─> Compares p_cal with operating threshold t* (0.16 or 0.95)
       └─> Maps score to risk category (LOW, MEDIUM, HIGH, CRITICAL)
       │
       ▼
[services/explanation_service.py] (Optional via /api/v1/explain)
       ├─> Evaluates TreeExplainer on preprocessed feature vector
       ├─> Computes local Shapley values in raw margin space f(x)
       ├─> Identifies top positive risk drivers and top negative trust anchors
       └─> Returns structured JSON explanation
```

---

## 4. AUDIT FINDINGS & IMPLEMENTATION CONSTRAINTS

1. **Model & Feature Set Integrity:**  
   All six Stage 6 models load successfully into memory without error. The feature names match `feature_names_app.json` (93) and `feature_names_combined.json` (95).
2. **Missing Feature Protocol:**  
   In compliance with Section 4 instructions, if a client requests the `Combined` model but omits `receiver_inflow_to_outflow_ratio_24h` or `receiver_distinct_senders_last_24h`, the backend **must explicitly reject the request with HTTP 422 Unprocessable Entity**. The system will NEVER substitute default or median values.
3. **Audit Metadata Strict Barrier:**  
   Any metadata fields provided by the caller (such as `transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`) are accepted strictly for tracking and correlation, and are completely filtered out before the feature vector enters the scaling pipeline.
4. **Zero Artifact Duplication:**  
   The backend will load models, metadata, and scalers directly from their authoritative project paths (`results/stage6/models/`, `results/stage7/configurations/`, `dataset/synthetic_2026/processed/`).

---

## 5. CONCLUSION

The repository inspection is complete and approved. The existing assets are 100% intact, mathematically verified, and fully prepared for backend integration. We proceed immediately to constructing the FastAPI backend structure.
