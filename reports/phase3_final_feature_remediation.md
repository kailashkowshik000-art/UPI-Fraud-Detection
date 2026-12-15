# Phase 3 Final Feature Remediation & Verification Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Phase 3 Feature Remediation & Real-Time Pre-Authorization Certification  
**Document:** `reports/phase3_final_feature_remediation.md`  
**Date:** November 2026  
**Status:** Successfully Remediated & Fully Verified — Awaiting User Confirmation for Phase 4  

---

## 1. Executive Summary & Objective

The primary objective of this project is to build an operational, leak-free machine learning system capable of detecting fraudulent Unified Payments Interface (UPI) transactions **BEFORE or AT the exact moment of payment authorization**.

Following the technical audit of transaction-time feature availability, this remediation completely restructures the feature engineering pipeline:
1. **Eliminated all 4 post-transaction settlement features** (`balance_change_org`, `balance_change_dest`, `amount_balance_diff`, `account_drained`), which required post-execution ledger states and introduced artificial target leakage.
2. **Excluded recipient balance (`oldbalanceDest`)** from the primary feature set, reflecting real-world interbank UPI banking privacy and isolation.
3. **Engineered 3 safe pre-authorization features** (`amount_to_avg_ratio`, `hour_of_day`, `is_new_sender`) computed strictly from data available before or at authorization.
4. **Maintained strict temporal causality** via chronological train/validation/test partitioning (70/15/15) and causal expanding-window sender behavioral metrics.
5. **Regenerated and verified all processed datasets** across two mutually exclusive training regimes (Approach A: SMOTENC; Approach B: Cost-Sensitive Class Weights).

The original raw dataset (`dataset/upi_transactions.csv`) remains completely unmodified and preserved.

---

## 2. Excluded Features (Post-Transaction & Interbank-Blind)

The following five features have been completely removed from the primary feature pipeline:

| Feature Name | Primary Source Columns | Why Excluded | Operational & Mathematical Justification |
| :--- | :--- | :--- | :--- |
| ❌ **`balance_change_org`** | `oldbalanceOrg`, `newbalanceOrig` | Post-transaction ledger leakage | Requires `newbalanceOrig` (settled sender balance). In synthetic generation, `newbalanceOrig` was artificially forced to `0.00` for 100% of frauds (1,300/1,300), creating an artificial $+0.6450$ leakage shortcut unavailable at authorization. |
| ❌ **`balance_change_dest`** | `oldbalanceDest`, `newbalanceDest` | Post-transaction settlement leakage | Requires `newbalanceDest`. In real-time UPI, the beneficiary account credit occurs asynchronously downstream after authorization. |
| ❌ **`amount_balance_diff`** | `amount`, `oldbalanceOrg`, `newbalanceOrig` | Post-transaction accounting discrepancy | $\text{amount} - (\text{oldbalanceOrg} - \text{newbalanceOrig})$. Directly captures the synthetic data generator's balance-wiping signature ($< 0$ for 100% of frauds). |
| ❌ **`account_drained`** | `newbalanceOrig` | Post-transaction balance wipe | $\mathbb{I}(\text{newbalanceOrig} == 0)$. Testing confirmed that for 100% of frauds, $\text{amount} < \text{oldbalanceOrg}$; the draining occurred purely post-transaction due to simulator overwrite. |
| ❌ **`oldbalanceDest`** | `oldbalanceDest` | Interbank UPI visibility barrier | In interbank UPI transfers (e.g., HDFC sender to SBI recipient), the sender's bank core banking system cannot legally or technically query the recipient's balance prior to authorization. |

---

## 3. Newly Engineered Pre-Authorization Features

To replace the removed features and capture non-linear behavioral risk before authorization, three safe features were engineered:

### 1. `amount_to_avg_ratio` (Behavioral Deviation Ratio)
- **Mathematical Formula:**
  $$\text{amount\_to\_avg\_ratio} = \frac{\text{amount}}{\text{avg\_amount\_sender} + 1.0}$$
- **Availability Window:** Category 1 (Sender historical baseline) & Category 2 (Current request amount).
- **Banking Rationale:** Measures how many times larger the current payment request is compared to the sender's historical spending profile. Sudden spikes (e.g., 50x baseline) strongly indicate account takeover (ATO) or unauthorized coercion.
- **Observed Statistics:** Overall mean across stream = 221.53; strictly non-negative; zero future leakage.

### 2. `hour_of_day` (Diurnal Cyclical Feature)
- **Mathematical Formula:**
  $$\text{hour\_of\_day} = \text{step} \pmod{24}$$
- **Availability Window:** Category 2 (Available at transaction authorization from timestamp).
- **Banking Rationale:** Maps the hourly offset to cyclical 24-hour daily rhythms (values $0 \dots 23$). Fraud velocity frequently peaks during non-business hours (e.g., 1:00 AM – 4:00 AM) when victims are asleep and monitoring is delayed.

### 3. `is_new_sender` (Cold-Start Sender Indicator)
- **Mathematical Formula:**
  $$\text{is\_new\_sender} = \begin{cases} 1 & \text{if } \text{txn\_count\_sender} == 0 \\ 0 & \text{otherwise} \end{cases}$$
- **Availability Window:** Category 1 (Historical activity lookup).
- **Banking Rationale:** First-time transacting accounts lack historical spending baselines. Flagging new senders allows risk engines to apply specialized threshold logic for cold-start profiles.
- **Observed Statistics:** Exactly 5,000 transactions (5.00% of stream) correspond to first-time sender appearances.

---

## 4. Final Primary Pre-Authorization Feature Set (14 Features)

The sanitized, certified pre-authorization feature matrix contains **14 features** plus the binary target `isFraud`:

| # | Feature Name | Data Type | Scaling Status | Availability Window | Operational Role in UPI Risk Decisioning |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **`step`** | Continuous | Scaled (RobustScaler) | Category 2 (At Auth) | Temporal offset from simulation origin (hours $1 \dots 743$). |
| 2 | **`amount`** | Continuous | Scaled (RobustScaler) | Category 2 (At Auth) | Transaction amount in INR requested in payment payload. |
| 3 | **`oldbalanceOrg`** | Continuous | Scaled (RobustScaler) | Category 2 (At Auth) | Sender available balance retrieved from Core Banking System. |
| 4 | **`txn_count_sender`** | Continuous | Scaled (RobustScaler) | Category 1 (Before Auth) | Number of prior transactions executed by sender (`cumcount`). |
| 5 | **`avg_amount_sender`** | Continuous | Scaled (RobustScaler) | Category 1 (Before Auth) | Prior expanding average transaction amount of sender. |
| 6 | **`balance_ratio_org`** | Continuous | Scaled (RobustScaler) | Category 2 (At Auth) | Ratio of amount to starting balance ($\frac{\text{amount}}{\text{oldbalanceOrg} + 1}$). |
| 7 | **`amount_to_avg_ratio`** | Continuous | Scaled (RobustScaler) | Category 1 & 2 (At Auth) | Spike ratio comparing requested amount to historical average. |
| 8 | **`hour_of_day`** | Continuous | Scaled (RobustScaler) | Category 2 (At Auth) | Diurnal hour ($0 \dots 23$) from $\text{step} \pmod{24}$. |
| 9 | **`is_new_sender`** | Binary (0/1) | **Unscaled** | Category 1 (Before Auth) | Cold-start indicator for accounts with zero prior history. |
| 10 | **`type_CASH_IN`** | Binary (0/1) | **Unscaled** | Category 2 (At Auth) | One-hot encoded transaction category indicator. |
| 11 | **`type_CASH_OUT`** | Binary (0/1) | **Unscaled** | Category 2 (At Auth) | One-hot encoded transaction category indicator. |
| 12 | **`type_DEBIT`** | Binary (0/1) | **Unscaled** | Category 2 (At Auth) | One-hot encoded transaction category indicator. |
| 13 | **`type_PAYMENT`** | Binary (0/1) | **Unscaled** | Category 2 (At Auth) | One-hot encoded transaction category indicator. |
| 14 | **`type_TRANSFER`** | Binary (0/1) | **Unscaled** | Category 2 (At Auth) | One-hot encoded transaction category indicator. |
| — | **`isFraud`** | Binary (0/1) | **Target Variable** | Post-Execution Label | Supervised ground-truth fraud label ($0 = \text{Genuine}, 1 = \text{Fraud}$). |

---

## 5. Experimental Configuration: Conditional `oldbalanceDest`

In accordance with requirement 2, the pipeline defines and documents an **experimental feature configuration** for scenarios where centralized switch-level visibility (NPCI) is assumed:

- **Primary Pipeline (Default):** `oldbalanceDest` is excluded. Models represent an **issuing bank risk engine** (e.g., HDFC, SBI) which evaluates risk without visibility into external beneficiary bank ledgers.
- **Conditional Configuration (`include_oldbalanceDest`):**
  - *Context:* Central clearing house / NPCI switch architecture or closed-loop wallet (e.g., internal Paytm-to-Paytm transfer) where both payer and payee ledgers reside within the same domain.
  - *Status:* Formally registered in `models/preprocessing_meta.pkl` under `experimental_configurations`.

---

## 6. Chronological Dataset Partitions & Training Regimes

### Chronological Splitting (70% Train / 15% Validation / 15% Test)
Transactions are sorted strictly chronologically by `['step', 'transaction_id']`:

| Partition | Total Records | Step Window | Fraud Records (1) | Genuine Records (0) | Natural Fraud Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 70,000 | Step 1 – 520 | 935 | 69,065 | 1.336% |
| **Validation** | 15,000 | Step 520 – 631 | 188 | 14,812 | 1.253% |
| **Test** | 15,000 | Step 631 – 743 | 177 | 14,823 | 1.180% |
| **Full Dataset** | **100,000** | **Step 1 – 743** | **1,300** | **98,700** | **1.300%** |

### Two Mutually Exclusive Training Regimes

#### Approach A: SMOTENC Resampling (`processed_train_smotenc.csv`)
- **Total Records:** 89,784 records (69,065 genuine, 20,719 fraud).
- **Synthetic Fraud Records:** 19,784 synthetic minority samples generated.
- **Imbalance Ratio:** 3.33 : 1 (minority brought to exactly 30% of majority).
- **Categorical Handling:** `type` and `is_new_sender` resampled using nominal majority voting.
- **Weighting Rule:** **Uniform weights strictly (`scale_pos_weight = 1.0`)**. Combining resampling with class weights is strictly prohibited to prevent double-counting.

#### Approach B: Cost-Sensitive Learning on Natural Imbalance (`processed_train_orig.csv`)
- **Total Records:** 70,000 records (69,065 genuine, 935 fraud).
- **Imbalance Ratio:** 73.87 : 1 (authentic real-world distribution).
- **Weighting Parameters:**
  - `scale_pos_weight` (for XGBoost / LightGBM): **73.8663**
  - Balanced `class_weights` (for CatBoost / Scikit-Learn):
    - Class 0 (Genuine): **0.5068**
    - Class 1 (Fraud): **37.4332**

#### Validation and Test Sets (`processed_val.csv`, `processed_test.csv`)
- Strictly preserve authentic imbalanced distributions (1.253% and 1.180%).
- **Zero resampling applied.**
- Transformed using `RobustScaler` fitted strictly on historical training data.

---

## 7. Exhaustive Verification Test Results

All verification tests executed inside `step9_run_verification_tests()` passed with 100% compliance:

```
======================================================================
  STEP 9: Exhaustive Verification Tests (Temporal & Integrity Proofs)
======================================================================
  [Test 1] Executing mathematical proof of zero future-information leakage...
  [PASS] Test 1: Future perturbation has ZERO effect on prior txn_count (Orig: 2, Perturbed: 2)
  [PASS] Test 1: Future perturbation has ZERO effect on prior avg_amount (Orig: 1001.345, Perturbed: 1001.345)
  [PASS] Test 1: Future perturbation has ZERO effect on prior amount_to_avg_ratio (Orig: 0.6445, Perturbed: 0.6445)
  [PASS] Test 1: Future perturbation has ZERO effect on prior is_new_sender (Orig: 0, Perturbed: 0)
  [PASS] Test 2: No excluded features present in Train SMOTENC (Found: [])
  [PASS] Test 2: No excluded features present in Train Orig (Found: [])
  [PASS] Test 2: No excluded features present in Validation (Found: [])
  [PASS] Test 2: No excluded features present in Test (Found: [])
  [PASS] Test 3: 100% of SMOTENC records have sum(type_*) == 1 exactly
  [PASS] Test 4: Column 'type_CASH_IN' is strictly binary (0 or 1) across all partitions
  [PASS] Test 4: Column 'type_CASH_OUT' is strictly binary (0 or 1) across all partitions
  [PASS] Test 4: Column 'type_DEBIT' is strictly binary (0 or 1) across all partitions
  [PASS] Test 4: Column 'type_PAYMENT' is strictly binary (0 or 1) across all partitions
  [PASS] Test 4: Column 'type_TRANSFER' is strictly binary (0 or 1) across all partitions
  [PASS] Test 4: Column 'is_new_sender' is strictly binary (0 or 1) across all partitions
  [PASS] Test 5: Zero NaNs and Infs in Train SMOTENC (NaNs: 0, Infs: 0)
  [PASS] Test 5: Zero NaNs and Infs in Train Orig (NaNs: 0, Infs: 0)
  [PASS] Test 5: Zero NaNs and Infs in Validation (NaNs: 0, Infs: 0)
  [PASS] Test 5: Zero NaNs and Infs in Test (NaNs: 0, Infs: 0)
  [PASS] Test 6: Validation set has exact natural size (15,000 records, 188 fraud)
  [PASS] Test 6: Test set has exact natural size (15,000 records, 177 fraud)
  [PASS] Test 7: Approach A scale_pos_weight is strictly 1.0 (no double-counting)
  [PASS] Test 7: Approach B scale_pos_weight is cost-sensitive (73.8663)
  [PASS] Test 8: Original dataset unchanged (100,000 rows x 11 cols)
```

---

## 8. Summary of Saved Artifacts

1. **Preprocessed Datasets (`dataset/`):**
   - [`dataset/processed_train_smotenc.csv`](dataset/processed_train_smotenc.csv) (89,784 rows × 15 cols)
   - [`dataset/processed_train_orig.csv`](dataset/processed_train_orig.csv) (70,000 rows × 15 cols)
   - [`dataset/processed_val.csv`](dataset/processed_val.csv) (15,000 rows × 15 cols)
   - [`dataset/processed_test.csv`](dataset/processed_test.csv) (15,000 rows × 15 cols)
2. **Model Transformers & Metadata (`models/`):**
   - `models/scaler.pkl` (Fitted RobustScaler on 8 continuous features)
   - `models/preprocessing_meta.pkl` (Complete pipeline metadata, feature lists, weights, and experimental specs)
3. **Execution Reports (`reports/`):**
   - [`reports/phase2_preprocessing.txt`](reports/phase2_preprocessing.txt)
   - [`reports/phase3_final_feature_remediation.md`](reports/phase3_final_feature_remediation.md)

---

## 9. Current Status & Next Phase

- **Raw Dataset Integrity:** The original raw dataset (`dataset/upi_transactions.csv`) remains pristine and unmodified.
- **Leakage Integrity:** All 4 post-settlement features and the interbank-blind recipient balance are 100% eliminated from the primary feature pipeline.
- **Model Training / Phase 4 Status:** **No models have been trained, and Phase 4 has not been started.**

**The preprocessing pipeline is now certified leak-free and fully prepared for Phase 4: Anomaly Detection & User Behaviour Profiling (Robust Z-Score with MAD & SVD).**
