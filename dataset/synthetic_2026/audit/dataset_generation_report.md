# Full-Scale Research-Grade Synthetic UPI Dataset Generation Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 3 — Full-Scale Dataset Synthesis & Comprehensive Validation  
**Date Generated:** 2026-11-13 18:43:07  
**Generated File:** `dataset/synthetic_2026/raw/upi_synthetic_200k.csv`  
**SHA256 Checksum:** `6645DFE9EDD973D65C47B067FAEC0C70EE7EB8812B010BB2BD4BCDF106963CB6`  
**File Size:** 70.13 MB (73,533,793 bytes)  
**Status:** ALL 8 POST-GENERATION VALIDATION CHECKS PASSED  

---

## 1. Executive Summary & Verification Outcomes

The complete **200,000-transaction, 2.0% fraud prevalence research-grade synthetic UPI dataset** has been synthesized, saved, and cryptographically verified. The dataset embodies the Unified Payments Interface (UPI) ecosystem across an unbroken 180-day continuous timeline ($4,320$ hours: January 1, 2024 00:00:00 to June 28, 2024 23:59:59 inclusive).

All 8 post-generation validation gates passed without error:

1. **Exact Dimensions:** Exactly 200,000 records and exactly 57 columns.
2. **Class Imbalance:** Exactly 196,000 genuine transactions (98.0%) and exactly 4,000 fraudulent transactions (2.0%).
3. **Controlled Scenario Allocation:** Exactly 500 instances across each of the 8 fraud scenarios (F01–F08).
4. **Schema Integrity:** Exactly 47 pre-authorization ML input features, 1 target variable (`is_fraud`), and exactly 9 quarantined audit metadata columns.
5. **Zero Missingness:** Exactly 0 null/NaN values across all 200,000 records.
6. **Zero Duplicates:** Exactly 0 duplicate transaction IDs and 0 duplicate feature vectors.
7. **Temporal Causality:** Strict non-decreasing timestamps ($t_i \le t_{i+1}$) and continuous behavioral state evolution.
8. **Leakage Protection:** Maximum univariate AUC was 0.8313 ($\le 0.90$ bound); target shuffle permutation AUC was 0.4932 (random chance).

---

## 2. Dataset Core Specification Matrix

| Metric / Parameter | Required Specification | Actual Generated Value | Verification Status |
| :--- | :---: | :---: | :---: |
| **Total Rows** | 200,000 | **200,000** | **PASSED** |
| **Total Columns** | 57 | **57** | **PASSED** |
| **ML Input Features** | 47 | **47** | **PASSED** |
| **Target Column** | 1 (`is_fraud`) | **1 (`is_fraud`)** | **PASSED** |
| **Quarantined Metadata** | 9 columns | **9 columns** | **PASSED** |
| **Genuine Transactions** | 196,000 (98.0%) | **196,000 (98.00%)** | **PASSED** |
| **Fraudulent Transactions** | 4,000 (2.0%) | **4,000 (2.00%)** | **PASSED** |
| **F01 (Account Takeover)** | 500 | **500** | **PASSED** |
| **F02 (UPI Phishing)** | 500 | **500** | **PASSED** |
| **F03 (Rapid Transactions)** | 500 | **500** | **PASSED** |
| **F04 (Amount Anomaly)** | 500 | **500** | **PASSED** |
| **F05 (New Receiver Fraud)** | 500 | **500** | **PASSED** |
| **F06 (Device-Based Fraud)** | 500 | **500** | **PASSED** |
| **F07 (Geographic Anomaly)** | 500 | **500** | **PASSED** |
| **F08 (Mule Account Activity)** | 500 | **500** | **PASSED** |
| **Simulation Start** | 2024-01-01 00:00:00 | **2024-01-01 00:03:26** | **PASSED** |
| **Simulation End** | 2024-06-28 23:59:59 | **2024-06-28 23:59:26** | **PASSED** |
| **Simulation Duration** | 180 Days / 4,320 Hours | **180 Days / 4,320 Hours** | **PASSED** |
| **Random PRNG Seed** | 42 | **42** | **PASSED** |
| **Missing / Null Values** | 0 | **0** | **PASSED** |
| **Duplicate Records** | 0 | **0** | **PASSED** |
| **SHA256 Checksum** | Cryptographic hash | `6645DFE9EDD973D65C47B067FAEC0C70EE7EB8812B010BB2BD4BCDF106963CB6` | **RECORDED** |

---

## 3. Partition Chronology & Split Breakdown

In strict alignment with the out-of-time evaluation protocol, the 200,000-row timeline is chronologically partitioned into three non-overlapping historical segments:

| Partition | Time Interval | Step Range | Total Records | Genuine Records | Fraud Records | Fraud Prevalence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | Days 0–126 | Steps 1–3,024 | **140,000** | 137,200 | 2,800 | 2.000% |
| **Validation (15%)** | Days 126–153 | Steps 3,025–3,672 | **30,000** | 29,400 | 600 | 2.000% |
| **Test (15%)** | Days 153–180 | Steps 3,673–4,320 | **30,000** | 29,400 | 600 | 2.000% |
| **Total** | **180 Days** | **Steps 1–4,320** | **200,000** | **196,000** | **4,000** | **2.000%** |

Entity behavioral history flows continuously across train, validation, and test boundaries without amnesia, ensuring that models evaluated on the test set observe mature behavioral profiles.

---

## 4. Quarantined Non-ML Columns Verification

The following exactly 9 audit metadata columns (plus 1 target column `is_fraud`) are strictly quarantined from machine learning feature inputs:

1. `transaction_id`: System-assigned synthetic primary identifier.
2. `timestamp`: High-precision ISO datetime string.
3. `sender_id`: Consumer user identifier.
4. `receiver_id`: Payee user/merchant identifier.
5. `device_id`: Hardware identifier.
6. `fraud_scenario`: Ground-truth scenario label (`F01`–`F08` or `NONE`).
7. `fraud_attribution_notes`: Narrative audit explanation of simulated attack mechanism.
8. `simulation_split`: Chronological partition tag (`train`, `validation`, `test`).
9. `post_txn_status`: Simulated settlement outcome (`SETTLED_SUCCESS`, `CHARGEBACK_FRAUD`).
10. `is_fraud`: Ground-truth binary target label (0 or 1).

---

## 5. Audit Artifacts Summary

All required audit deliverables have been generated and saved:

- [upi_synthetic_200k.csv](../raw/upi_synthetic_200k.csv)
- [fraud_scenario_distribution.csv](fraud_scenario_distribution.csv)
- [dataset_statistics.csv](dataset_statistics.csv)
- [feature_quality_report.csv](feature_quality_report.csv)
- [generation_metadata.json](generation_metadata.json)

---

**End of Report**