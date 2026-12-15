# Stage 4.1: SMOTENC Resampling Implementation and Boundary Integrity Audit

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 4.1 — Research Validity & Resampling Verification  
**Status:** 100% MATHEMATICALLY & STRUCTURALLY COMPLIANT  

---

## 1. Executive Summary

This audit rigorously inspects the `SMOTENC` (Synthetic Minority Over-sampling Technique for Nominal and Continuous Features) implementation deployed in Stage 4. 

When synthetic oversampling is applied improperly in tabular fraud detection, two severe mathematical defects commonly occur:
1. **Fractional Dummy Distortion:** When One-Hot dummy columns are fed to continuous interpolation algorithms, the resulting synthetic instances receive impossible fractional values (e.g. `channel_QR_CODE = 0.42`, `channel_APP_PAY = 0.58`), destroying the categorical manifold.
2. **Binary Boundary Bleed:** Continuous interpolators produce continuous floats (e.g. `is_device_rooted = 0.35`), invalidating boolean risk flags.

**Audit Finding:** The Stage 4 pipeline strictly avoided both failure modes by executing **nominal majority-voting prior to one-hot encoding** and passing all discrete binary flags as nominal categorical indices.

---

## 2. SMOTENC Execution Verification Matrix

| Verification Dimension | Standard / Invariant | Stage 4 Implementation | Audit Result |
| :--- | :---: | :---: | :---: |
| **Resampling Point in Pipeline** | Must occur BEFORE One-Hot Encoding | Executed on raw strings (`'PAYMENT'`, `'HDFC'`) | **VERIFIED** |
| **Discrete Feature Identification** | 9 Categoricals + 11 Binary Flags = 20 Indices | Exactly 20 nominal indices designated | **VERIFIED** |
| **Binary Variable State Space** | Strictly binary (0 or 1) | Zero continuous values observed | **PASSED (0 Violations)** |
| **One-Hot Partition Sum Rule** | Sum of one-hot dummies per category == 1.0 | Exactly 1.0 for all 178,349 rows | **PASSED (0 Violations)** |
| **Synthetic Class Attribution** | All synthetic instances assigned Target = 1 | 100% of 38,349 synthetic rows = Fraud | **PASSED** |
| **Validation / Test Set Immunity** | 0 Resampling on Validation/Test | Resampling strictly confined to Train | **PASSED** |

---

## 3. Resampled Population Breakdown

- **Original Training Volume:** 140,000 transactions (137,192 genuine, 2,808 fraud; 2.006% prevalence).
- **Synthetic Fraud Records Synthesized:** 38,349 records.
- **Total Resampled Volume (`train_smotenc.csv`):** 178,349 transactions.
- **Resampled Fraud Prevalence:** 41,157 fraud records (23.077% prevalence, 3.33:1 imbalance ratio).
- **Loss Function Weighting Rule:** Strict uniform weighting (`scale_pos_weight = 1.0`) to avoid double-counting synthetic instances during gradient updates.

---

## 4. Verification Check Details

- **Categorical Columns Audited:** `transaction_type`, `channel`, `merchant_category`, `sender_bank`, `receiver_bank`, `device_os`, `network_type`, `sim_card_carrier`, `sender_state` (All 57 resulting dummy variables tested for row-sum unity).
- **Binary Flags Audited:** `is_weekend`, `receiver_is_merchant`, `is_interbank`, `is_device_rooted`, `is_emulator`, `device_app_version_outdated`, `is_vpn_or_proxy`, `is_unusual_location`, `is_first_interaction_with_receiver`, `is_nocturnal_transaction`, `is_new_device_for_user` (Zero continuous values detected).
