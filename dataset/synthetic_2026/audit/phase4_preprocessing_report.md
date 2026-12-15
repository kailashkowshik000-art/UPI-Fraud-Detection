# Stage 4: Preprocessing and Temporal Split Execution Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 4 — Preprocessing, Chronological Partitioning & Leakage-Free Dataset Preparation  
**Status:** ALL GATES PASSED (100% REPRODUCIBLE)  

---

## 1. Executive Summary

Stage 4 preprocessing has completed on the 200,000-transaction research-grade synthetic UPI dataset (`dataset/synthetic_2026/raw/upi_synthetic_200k.csv`). 

All operations adhered strictly to the non-leakage, out-of-time evaluation protocol:
1. **Quarantine Enforcement:** Exactly 9 metadata columns (`transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`, `fraud_scenario`, `fraud_attribution_notes`, `simulation_split`, `post_txn_status`) and the target column (`is_fraud`) were completely excluded from feature engineering.
2. **Chronological Splitting:** A non-overlapping 70:15:15 partition was enforced without future-data bleed, preserving the continuity of user and entity behavioral states across boundaries.
3. **Strict In-Sample Scaler Fitting:** `RobustScaler` was fit strictly on the 140,000-record training set and applied via transformation to validation and test sets.
4. **Deterministic One-Hot Encoding:** All 9 categorical features were encoded into 57 dummy variables based on training mappings, expanding the 47 raw ML features into 95 fully numeric/binary features.
5. **Dual Training Paradigms:**
   - **Approach A (Resampling):** `SMOTENC` applied strictly to training data, generating 38,349 synthetic fraud transactions to achieve a 30% minority prevalence (3.33:1 imbalance) under uniform loss weighting (`scale_pos_weight = 1.0`).
   - **Approach B (Cost-Sensitive):** Natural 49:1 imbalance preserved with exact class weights (`scale_pos_weight = 48.8575`).
6. **Untouched Validation & Test Partitions:** Resampling was never applied to validation or test datasets, preserving their natural 2.0% empirical fraud prevalence.

---

## 2. Partition & Preprocessed Dataset Registry

| Dataset Artifact | Role / Learning Regime | Total Rows | Genuine (0) | Fraud (1) | Fraud % | Total Columns | File Location |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`train_original.csv`** | Approach B: Natural Imbalance (Cost-Sensitive) | **140,000** | 137,192 | 2,808 | 2.006% | 96 | `dataset/synthetic_2026/processed/train_original.csv` |
| **`train_smotenc.csv`** | Approach A: SMOTENC Resampled (30% Ratio) | **178,349** | 137,192 | 41,157 | 23.077% | 96 | `dataset/synthetic_2026/processed/train_smotenc.csv` |
| **`validation.csv`** | Hyperparameter Tuning & Threshold Optimization | **30,000** | 29,398 | 602 | 2.007% | 96 | `dataset/synthetic_2026/processed/validation.csv` |
| **`test.csv`** | Final Frozen Out-of-Time Generalization | **30,000** | 29,410 | 590 | 1.967% | 96 | `dataset/synthetic_2026/processed/test.csv` |

*Note: Total columns = 95 encoded features + 1 target (`is_fraud`) = 96 columns. Zero metadata columns exist in processed CSV files.*

---

## 3. Feature Composition Breakdown

- **Total Raw ML Input Features:** 47
  - Continuous / Count Numerical: 27
  - Discrete Binary Flags: 11
  - Discrete Categorical: 9
- **Total Processed Features:** 95
  - Scaled Numerical (`RobustScaler`): 27
  - Binary Indicators (`(0, 1)`): 11
  - One-Hot Categorical Dummies (`(0, 1)`): 57
- **Target Variable:** 1 (`is_fraud`)
- **Quarantined Metadata Columns:** 9 (0 present in processed datasets)

---

## 4. Cost-Sensitive Class Weighting (Approach B)

For models trained on the original imbalanced distribution (`train_original.csv`), the exact mathematically balanced class weights and positive scaling parameters are:
- `scale_pos_weight` (LightGBM / XGBoost): **48.8575**
- Class 0 (Genuine) Weight: **0.51023**
- Class 1 (Fraudulent) Weight: **24.92877**

---

## 5. Artifact Directory Manifest

- **Processed Datasets:**
  - [`train_original.csv`](dataset/synthetic_2026/processed/train_original.csv)
  - [`train_smotenc.csv`](dataset/synthetic_2026/processed/train_smotenc.csv)
  - [`validation.csv`](dataset/synthetic_2026/processed/validation.csv)
  - [`test.csv`](dataset/synthetic_2026/processed/test.csv)
  - [`preprocessing_metadata.json`](dataset/synthetic_2026/processed/preprocessing_metadata.json)
  - [`feature_mapping.json`](dataset/synthetic_2026/processed/feature_mapping.json)
- **Audit Reports:**
  - [`phase4_preprocessing_report.md`](dataset/synthetic_2026/audit/phase4_preprocessing_report.md)
  - [`phase4_feature_quality.csv`](dataset/synthetic_2026/audit/phase4_feature_quality.csv)
  - [`phase4_split_statistics.csv`](dataset/synthetic_2026/audit/phase4_split_statistics.csv)
  - [`phase4_leakage_audit.md`](dataset/synthetic_2026/audit/phase4_leakage_audit.md)
