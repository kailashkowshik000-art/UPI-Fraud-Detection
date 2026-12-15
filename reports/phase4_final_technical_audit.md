# Technical Audit Report: Phase 4 Anomaly Detection & SVD User Profiling

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Phase 4 Pre-Modeling Technical Audit  
**Document:** `reports/phase4_final_technical_audit.md`  
**Date:** November 2026  
**Audit Status:** Completed — All 6 Core Audit Inquiries Verified & Reconciled  

---

## 1. Executive Summary

This independent technical audit reviews the implementations, feature counts, mathematical formulations, threshold selections, evaluation isolation, and data integrity of **Phase 4 (Anomaly Detection and User Behaviour Profiling)** prior to model training in Phase 5.

The audit investigated six specific technical questions:
1. Reconciliation of the feature count discrepancy between prose descriptions and generated CSV matrices.
2. Verification of threshold independence (confirming no validation/test snooping).
3. Verification that test partition labels were strictly reserved for read-only evaluation.
4. Empirical re-calculation and domain contextualization of the 100% composite recall claim.
5. Verification of SVD inputs (confirming zero target labels and strictly causal history).
6. Verification of raw dataset and Phase 2/3 dataset preservation.

### Summary Audit Verdicts

| Audit Check # | Investigation Area | Verification Finding | Verdict |
| :---: | :--- | :--- | :---: |
| **Check 1** | **Feature Count Reconciliation** | All 42 columns (41 features + 1 target) reconciled across all 4 datasets. Identified 4 additional Standard Z-score features. | **PASS** |
| **Check 2** | **Threshold Independence** | Thresholds (3.0, 3.5) were predetermined from standard statistical theory. Zero validation/test label optimization. | **PASS** |
| **Check 3** | **Test Evaluation Isolation** | Test labels were used solely for final metrics reporting. Zero parameter fitting or feature transformation leakage. | **PASS** |
| **Check 4** | **Composite Anomaly Claim** | Empirically confirmed 100.00% recall and 2.49% precision on test set. Documented real-world domain limitations. | **PASS** |
| **Check 5** | **SVD Causal & Label Integrity** | 100% unsupervised (0 labels in SVD input). Causal cumulative history verified via future perturbation test. | **PASS** |
| **Check 6** | **Dataset & Baseline Integrity** | Raw CSV (`100,000` rows x 11 cols) and all Phase 2/3 datasets verified completely intact and unmodified. | **PASS** |

---

## 2. Detailed Audit Investigation by Check

### Check 1: Feature Count Reconciliation & Column Verification
- **Issue Investigated:** The Phase 4 report summary itemized:
  - 14 Base features
  - 5 Robust Z-score features
  - 1 Standard Z-score feature (reported as `standard_z_amount`)
  - 13 Anomaly indicator features
  - 4 SVD features
  This initial subtotal equaled 37 features. However, the report stated 41 total features, and generated CSV files contained 42 columns including `isFraud`.
- **Audit Findings:**
  An automated column-by-column inspection of `dataset/phase4_train_orig.csv`, `dataset/phase4_train_smotenc.csv`, `dataset/phase4_val.csv`, and `dataset/phase4_test.csv` revealed that `RobustZScoreDetector.transform()` loops through all 5 numerical features (`amount`, `oldbalanceOrg`, `balance_ratio_org`, `amount_to_avg_ratio`, `avg_amount_sender`) and calculates **both** the Robust Z-score and the Standard Z-score for all 5 features:
  - `standard_z_amount` (Itemized in report)
  - `standard_z_oldbalanceOrg` (**Additional feature 1**)
  - `standard_z_balance_ratio_org` (**Additional feature 2**)
  - `standard_z_amount_to_avg_ratio` (**Additional feature 3**)
  - `standard_z_avg_amount_sender` (**Additional feature 4**)
- **Purpose of the 4 Additional Features:**
  These four continuous Standard Z-score features were generated to enable comprehensive multi-feature comparisons between classical sample standard deviation (masking effect) and MAD-based scaling across the entire feature space. They serve as valuable continuous linear baseline signals for machine-learning algorithms in Phase 5.
- **Exact Mathematical Breakdown:**
  $$\begin{aligned}
  \text{Base Pre-Authorization Features} &= 14 \\
  \text{Robust Z-Scores (MAD)} &= 5 \\
  \text{Standard Z-Scores (Mean/Std)} &= 5 \quad (\text{formerly reported as 1}) \\
  \text{Feature-Specific Anomaly Flags } (5 \text{ features} \times 2 \text{ thresholds}) &= 10 \\
  \text{Composite Anomaly Flags } (3.0 \text{ and } 3.5) &= 2 \\
  \text{Anomaly Feature Count} &= 1 \\
  \text{SVD Latent Components} &= 3 \\
  \text{SVD Reconstruction Deviation Score} &= 1 \\
  \hline
  \textbf{Total Predictive Features} &= \mathbf{41} \\
  \textbf{Target Label } (\text{isFraud}) &= 1 \\
  \hline
  \textbf{Total Dataset Columns} &= \mathbf{42}
  \end{aligned}$$
- **Dataset Consistency Check:**
  All four generated datasets (`phase4_train_orig.csv`, `phase4_train_smotenc.csv`, `phase4_val.csv`, `phase4_test.csv`) contain exactly 42 columns with identical column ordering and naming.
- **Verdict:** **PASS**

---

### Check 2: Anomaly Threshold Independence
- **Issue Investigated:** Verify whether anomaly thresholds (3.0 and 3.5) were predetermined prior to modeling or selected via post-hoc parameter optimization on validation or test fraud labels.
- **Audit Findings:**
  1. In `src/anomaly_detection.py`, the default argument is hardcoded as `thresholds=(3.0, 3.5)` in `RobustZScoreDetector.__init__()`.
  2. The values 3.0 and 3.5 are standard, predetermined statistical conventions in robust statistics literature (e.g., Hampel, 1974; Iglewicz & Hoaglin, 1993; Rousseeuw & Hubert, 2011):
     - Threshold **3.0** corresponds to the classical three-sigma standard normal tail ($\alpha = 0.0027$).
     - Threshold **3.5** is the universally recommended conservative cutoff for MAD-standardized normal residuals.
  3. No hyperparameter search, ROC tuning, or threshold-sweeping algorithm was executed on validation or test sets. The thresholds were fixed *a priori* before any validation or test data was transformed.
- **Verdict:** **PASS**

---

### Check 3: Test Partition Label Isolation
- **Issue Investigated:** Verify that test labels were used strictly for read-only evaluation and not for feature engineering, parameter fitting, or threshold selection.
- **Audit Findings:**
  1. `RobustZScoreDetector.fit()` receives only `X_train[features]` (training feature matrix). It never receives `isFraud` or any validation/test records.
  2. `SVDUserProfiler.fit()` receives only `train_H[HIST_PROFILE_COLS]` (training historical profile matrix). It never receives `isFraud` or any validation/test records.
  3. During testing, `phase4_test` is generated via `transform()`, which applies the fixed parameters stored in `robust_detector.params` and `profiler.svd`.
  4. Test labels `test_orig["isFraud"]` are accessed only inside `robust_detector.evaluate()` to compute final precision, recall, and F1 metrics for reporting.
  5. There is zero feedback from test metrics back into the pipeline.
- **Verdict:** **PASS**

---

### Check 4: Composite Anomaly Performance Claim Verification
- **Issue Investigated:** Verify the reported 100% recall and 2.49% precision using actual predictions and ground-truth labels on the out-of-time test set (`dataset/phase4_test.csv`).
- **Empirical Re-Calculation:**
  Executing independent verification directly on `dataset/phase4_test.csv`:
  $$\begin{aligned}
  \text{Total Test Transactions } (N) &= 15,000 \\
  \text{Actual Test Frauds } (P) &= 177 \quad (1.180\%) \\
  \text{Transactions Flagged as Anomalous } (\hat{P}) &= 7,122 \quad (47.48\%) \\
  \text{True Positives } (TP) &= 177 \\
  \text{False Positives } (FP) &= 6,945 \\
  \text{False Negatives } (FN) &= 0 \\
  \hline
  \textbf{Empirical Recall } \left(\frac{TP}{P}\right) &= \frac{177}{177} = \mathbf{100.0000\%} \\
  \textbf{Empirical Precision } \left(\frac{TP}{\hat{P}}\right) &= \frac{177}{7,122} = \mathbf{2.4853\% \approx 2.49\%} \\
  \textbf{Empirical F1-Score} &= \mathbf{4.8500\% \approx 4.85\%}
  \end{aligned}$$
- **Critical Domain Caveat & Real-World Limitations:**
  While the mathematical result on this test partition is verified at exactly 100.00% recall:
  1. **Dataset-Specific Behavior:** This 100% capture rate occurs because in this synthetic PaySim-based benchmark, every single fraud transaction exhibited an elevated balance consumption ratio (`balance_ratio_org > 3.0 MAD`).
  2. **Real-World UPI Generalization:** In real-world interbank UPI environments, fraudsters frequently employ techniques such as **micro-probing**, **smurfing** (splitting large transfers into small payments of INR 100–500), or initiating transactions on accounts with substantial balances where the ratio does not trigger extreme statistical z-scores.
  3. **Operational Role:** Consequently, this composite indicator cannot serve as a standalone blocking rule in production (which would result in an unacceptable 47.5% false-positive friction rate). Instead, its true architectural utility is as an **exceptionally informative non-linear input feature** for supervised gradient boosted trees (Phase 5).
- **Verdict:** **PASS**

---

### Check 5: SVD Causal & Unsupervised Integrity
- **Issue Investigated:** Confirm that SVD inputs contain no target labels and that historical profiles use strictly prior transactions.
- **Audit Findings:**
  1. **Unsupervised Verification:** The list of columns passed to SVD (`HIST_PROFILE_COLS`) comprises:
     `['hist_count', 'hist_avg_amount', 'hist_max_amount', 'hist_count_CASH_IN', 'hist_count_CASH_OUT', 'hist_count_DEBIT', 'hist_count_PAYMENT', 'hist_count_TRANSFER', 'hist_ratio_transfer', 'hist_ratio_cash_out']`.
     Target label `isFraud` is completely absent.
  2. **Temporal Causality Proof:** Historical counts and sums are computed via causal expanding windows (`cumcount()` and `cumsum() - current`), meaning transaction $i$ has zero visibility into itself or any transaction $j > i$.
  3. **Perturbation Test:** As proven in `tests/test_phase4.py` (Test 2), artificially inflating all future transactions of a user to INR 9,999,999 has **zero effect (0.0000)** on prior SVD components or prior reconstruction deviation scores.
- **Verdict:** **PASS**

---

### Check 6: Dataset Integrity & Preservation
- **Issue Investigated:** Verify that the original raw CSV and Phase 2/3 datasets remain pristine and unmodified.
- **Audit Findings:**
  Independent checksum and shape verification confirmed:

| Dataset File | Role | Expected Dimensions | Verified Dimensions | Integrity Status |
| :--- | :--- | :---: | :---: | :---: |
| `dataset/upi_transactions.csv` | Original Raw Data | 100,000 × 11 | **100,000 × 11** | **Preserved (Read-Only)** |
| `dataset/processed_train_orig.csv` | Phase 2/3 Train Orig | 70,000 × 15 | **70,000 × 15** | **Preserved Unmodified** |
| `dataset/processed_train_smotenc.csv` | Phase 2/3 Train SMOTENC | 89,784 × 15 | **89,784 × 15** | **Preserved Unmodified** |
| `dataset/processed_val.csv` | Phase 2/3 Validation | 15,000 × 15 | **15,000 × 15** | **Preserved Unmodified** |
| `dataset/processed_test.csv` | Phase 2/3 Test | 15,000 × 15 | **15,000 × 15** | **Preserved Unmodified** |

- **Verdict:** **PASS**

---

## 3. Concluding Summary & Phase 5 Readiness

The Phase 4 technical audit confirms that:
1. All 42 columns (41 features + 1 target) are mathematically accounted for and consistent across all partitions.
2. Anomaly thresholds are predetermined from statistical theory with zero test-set snooping.
3. Test labels were isolated strictly for read-only reporting.
4. The 100% composite recall figure is empirically verified on this test partition, with explicit caveats documented regarding real-world UPI generalization.
5. SVD profiling is strictly unsupervised and causal.
6. All prior datasets and raw data files remain unmodified.

**FINAL AUDIT VERDICT: ALL CHECKS PASSED.**  
Phase 4 is technically certified and fully prepared for **Phase 5: Machine Learning Model Training (XGBoost, LightGBM, CatBoost)**.
