# Phase 3 Exploratory Data Analysis (EDA) — Technical Quality Audit Report

**Date of Audit:** November 2026  
**Auditor:** Senior Machine Learning Engineer / Quality Assurance  
**Target Deliverables:** `src/eda.py`, `reports/phase3_eda_report.md`, and `reports/figures/*.png`  
**Datasets Audited:** `dataset/upi_transactions.csv`, `dataset/processed_train_orig.csv`, `dataset/processed_val.csv`, `dataset/processed_test.csv`

---

## 1. Audit Scope & Verification Checkpoints

This audit evaluates the empirical validity, methodological integrity, and reporting accuracy of the Phase 3 Exploratory Data Analysis against the 9 audit criteria and the specific post-transaction balance feature rule.

---

### Checkpoint 1: Numerical Analysis Values — Original vs. RobustScaler-Transformed

- **Investigation:**
  - Audited `task2_numerical_feature_analysis()` in `src/eda.py` and Section 3 of `reports/phase3_eda_report.md`.
  - Audited `task5_fraud_pattern_analysis()` in `src/eda.py` and Section 6 of `reports/phase3_eda_report.md`.
- **Finding:**
  - **Task 2 / Section 3:** Operates on `dataset/processed_train_orig.csv`, which contains **RobustScaler-transformed values**. Consequently, medians are centered around $0.00$ (representing the training median) and spreads are expressed in **Interquartile Range (IQR) units**. For example, `amount` median is $0.00$, genuine median is $-0.01$, and fraud median is $+32.86$ IQRs above the median.
  - **Task 5 / Section 6:** Explicitly accesses `dataset/upi_transactions.csv` to calculate and report **unscaled raw currency values (INR)**:
    - Genuine transactions: Median = **INR 821.05** | Mean = **INR 3,154.44**
    - Fraudulent transactions: Median = **INR 66,114.72** | Mean = **INR 127,156.24**
    - Disparity: Fraud is **80.5x higher** at the median.
- **Assessment:** **Passed (with Operational Note)**. The two scales serve distinct purposes: Task 2 evaluates feature variance in the standardized modeling feature space, while Task 5 provides real-world financial interpretation.

---

### Checkpoint 2: Correlation Matrix Calculation Correctness

- **Investigation:**
  - Recomputed Pearson correlation coefficients independently using `scipy.stats` and NumPy across all 16 features and `isFraud`.
- **Finding:**
  - Recomputed vs. Reported Correlation with `isFraud`:
    - `balance_change_org`: Independent $= +0.645020$ | Reported $= +0.6450$ (Exact match)
    - `amount`: Independent $= +0.615828$ | Reported $= +0.6158$ (Exact match)
    - `balance_change_dest`: Independent $= +0.531947$ | Reported $= +0.5319$ (Exact match)
    - `amount_balance_diff`: Independent $= -0.455758$ | Reported $= -0.4558$ (Exact match)
    - `account_drained`: Independent $= +0.259902$ | Reported $= +0.2599$ (Exact match)
  - Collinear pairs ($|r| \ge 0.70$):
    - `amount` $\leftrightarrow$ `balance_change_org`: $r = +0.9615$ (Accounting conservation)
    - `amount` $\leftrightarrow$ `balance_change_dest`: $r = +0.8641$
    - `step` $\leftrightarrow$ `txn_count_sender`: $r = +0.8334$ (Cumulative expanding count over time)
    - `balance_change_org` $\leftrightarrow$ `balance_change_dest`: $r = +0.8310$
- **Assessment:** **Passed**. All correlation coefficients are numerically exact and correctly formatted.

---

### Checkpoint 3: Target Leakage Investigation

- **Investigation:**
  - Audited whether any feature provides a trivial shortcut that perfectly correlates with or encodes `isFraud`.
  - Checked correlation thresholds: No feature has $|r| > 0.65$ with `isFraud`.
  - Audited `account_drained` ($r = +0.2599$):
    - Out of 70,000 training transactions, 11,685 transactions have `account_drained == 1` (16.69%).
    - Among these 11,685 drained transactions, 935 are fraud (8.00%) and 10,750 are genuine (92.00%).
    - Because 92% of account-drained transactions are legitimate user spending, `account_drained` does NOT leak the target; it serves as an informative prior risk indicator.
- **Assessment:** **Passed**. No target leakage exists in the feature set.

---

### Checkpoint 4: Accuracy of Fraud and Genuine Transaction Comparisons

- **Investigation:**
  - Compared descriptive metrics between genuine and fraud populations against the raw ground truth:
    - Raw Genuine Transactions: $98,700$ records ($98.7000\%$)
    - Raw Fraudulent Transactions: $1,300$ records ($1.3000\%$)
    - Training Partition Genuine: $69,065$ records ($98.6643\%$)
    - Training Partition Fraud: $935$ records ($1.3357\%$)
  - Verified monetary calculations:
    - Genuine median = ₹821.05; Fraud median = ₹66,114.72. Ratio: $66,114.72 / 821.05 = 80.525\times$.
- **Assessment:** **Passed**. All cross-class metrics are empirically exact.

---

### Checkpoint 5: Investigation of Fraud Percentage Variance Across Partitions

- **Observation:**
  - Train (70,000 rows): $935$ fraud ($1.3357\%$)
  - Validation (15,000 rows): $188$ fraud ($1.2533\%$)
  - Test (15,000 rows): $177$ fraud ($1.1800\%$)
- **Investigation:**
  - Checked whether this variance is due to an extraction flaw, or exists naturally in the raw dataset.
  - Sliced the chronologically sorted raw dataset (`upi_transactions.csv` sorted by `step` and `transaction_id`):
    - Slice 1 (indices $0$ to $69,999$, Steps 1–520): $935$ fraud ($1.3357\%$)
    - Slice 2 (indices $70,000$ to $84,999$, Steps 520–631): $188$ fraud ($1.2533\%$)
    - Slice 3 (indices $85,000$ to $99,999$, Steps 631–743): $177$ fraud ($1.1800\%$)
- **Root Cause Determination:**
  - The slight decrease in fraud rate ($1.34\% \rightarrow 1.25\% \rightarrow 1.18\%$) is **100% authentic natural variation present in the raw data stream over the 31-day period**.
  - In Phase 2, we deliberately adopted a **Chronological Split** (partitioning strictly by time without shuffling).
  - Shuffling would artificially enforce identical $1.3000\%$ fraud rates across all splits, but would reintroduce temporal leakage.
  - The chronological split correctly preserves the natural time-series dynamics of the fraud stream.
- **Assessment:** **Passed**. The variation is an authentic property of chronological evaluation, not a pipeline bug.

---

### Checkpoint 6: Verification of Outlier Preservation (Zero Truncation)

- **Investigation:**
  - Verified row counts across raw and processed datasets:
    - `upi_transactions.csv`: $100,000$ rows
    - `processed_train_orig.csv`: $70,000$ rows
    - `processed_val.csv`: $15,000$ rows
    - `processed_test.csv`: $15,000$ rows
    - Total Processed Rows: $70,000 + 15,000 + 15,000 = 100,000$ rows.
  - Confirmed that neither `src/preprocessing.py` nor `src/eda.py` drop, clip, or filter any outlier rows from the modeling partitions.
  - The EDA report explicitly enforces: *"Outliers must NOT be removed from financial fraud datasets. High-value outliers represent the precise high-consequence incidents our system is engineered to capture."*
- **Assessment:** **Passed**. Exactly 100% of samples and outliers are preserved.

---

### Checkpoint 7: Chronological Ordering in Temporal Analysis

- **Investigation:**
  - Audited `task6_temporal_analysis()` in `src/eda.py`:
    - Recombined partitions sequentially: `Train` (Steps 1–520) $\rightarrow$ `Validation` (Steps 520–631) $\rightarrow$ `Test` (Steps 631–743).
    - Grouped daily activity via `day_bin = step // 24` chronologically across all 31 days.
    - Added boundary lines at day 21 (step 520) and day 26 (step 631).
    - Verified that no aggregation step in Task 6 leaks information backwards in time.
- **Assessment:** **Passed**. Temporal structure and partition boundaries are strictly respected.

---

### Checkpoint 8: Graphical Representation Accuracy

- **Audit of Generated Charts in `reports/figures/`:**
  1. `01_class_imbalance.png`: Exactly matches $98,700$ genuine ($98.70\%$) and $1,300$ fraud ($1.30\%$).
  2. `02_numerical_distributions.png`: Accurately displays KDE density plots trimmed to 1st–99th percentiles to avoid extreme tail compression.
  3. `03_numerical_boxplots.png`: Shows exact medians, IQRs, and yellow mean points for genuine vs. fraud across all 9 numerical features.
  4. `04_categorical_fraud_rates.png`: Correctly shows `CASH_OUT` ($3.48\%$), `TRANSFER` ($1.53\%$), `DEBIT` ($1.26\%$), `CASH_IN` ($1.21\%$), and `PAYMENT` ($0.29\%$).
  5. `05_correlation_heatmap.png`: Correctly maps the $17 \times 17$ correlation matrix with upper triangle masked.
  6. `06_feature_correlations_target.png`: Correctly orders features from $+0.645$ (`balance_change_org`) down to $-0.456$ (`amount_balance_diff`).
  7. `07_fraud_patterns.png`: Crosstab and violin distributions match computed numbers.
  8. `08_temporal_analysis.png`: Timeline correctly maps volume across days, and 24-hour diurnal cycle reflects transaction activity.
  9. `09_partition_stability.png`: Compares Train, Validation, and Test distributions for core features.
- **Assessment:** **Passed**. All 9 charts faithfully represent the underlying data.

---

### Checkpoint 9: Audit of Report Conclusions & Interpretations

- **Review of `reports/phase3_eda_report.md`:**
  - Conclusion: *"Outliers should not be removed"* $\rightarrow$ **Supported** (91.2% of frauds are in the upper IQR outlier tail of amount).
  - Conclusion: *"Accuracy is a misleading metric under 75.9:1 imbalance"* $\rightarrow$ **Supported** (A dummy classifier predicting all genuine gets 98.7% accuracy).
  - Conclusion: *"Fraud preferentially exploits CASH_OUT and TRANSFER"* $\rightarrow$ **Supported** (Combined they account for 76.7% of all fraud incidents).
  - Conclusion: *"Robust Z-Score via MAD is recommended for Phase 4"* $\rightarrow$ **Supported** (Gaussian Z-score is biased by skewness > 14).
- **Assessment:** **Passed**. All conclusions are empirically derived and methodologically sound.

---

### CRITICAL RULE CHECK: Verification of Post-Transaction Balance Features

- **Rule:** *Verify that post-transaction balance features removed during Phase 2 have NOT accidentally re-entered the modeling feature set.*
- **Inspection:**
  - Audited column headers in:
    - `dataset/processed_train_orig.csv`
    - `dataset/processed_train_smotenc.csv`
    - `dataset/processed_val.csv`
    - `dataset/processed_test.csv`
- **Result:**

| Column Name | Status in Processed Datasets | Verification |
|---|:---:|:---:|
| `newbalanceOrig` | **ABSENT** | ✅ Not in any modeling dataset |
| `newbalanceDest` | **ABSENT** | ✅ Not in any modeling dataset |
| `transaction_id` | **ABSENT** | ✅ Dropped |
| `nameOrig` | **ABSENT** | ✅ Dropped |
| `nameDest` | **ABSENT** | ✅ Dropped |

- **Confirmation:** The modeling dataset contains strictly the 16 engineered, leakage-safe features plus the target `isFraud`. The raw post-transaction balance columns did **not** re-enter the modeling pipeline.
- **Assessment:** **Passed**.

---

## 2. Audit Findings Classification Summary

| # | Checkpoint | Classification | Details |
|:---:|---|:---:|---|
| **1** | Numerical Analysis Scale Clarity | **Warning (Resolved)** | Section 3 presents RobustScaler units (centered at 0.0), while Section 6 presents raw INR currency (₹821 vs ₹66,115). Both are valid but must remain clearly distinguished. |
| **2** | Correlation Matrix Correctness | **Passed** | 100% exact numerical match with independent calculation. |
| **3** | Target Leakage Check | **Passed** | Max correlation with target is +0.6450; no trivial target encoding exists. |
| **4** | Cross-Class Comparison Accuracy | **Passed** | Verified against raw counts (98,700 genuine vs 1,300 fraud; 80.5x median amount disparity). |
| **5** | Partition Fraud Rate Variance | **Passed** | Confirmed authentic to chronological sorting (1.34% $\rightarrow$ 1.25% $\rightarrow$ 1.18% in raw stream). |
| **6** | Outlier Preservation | **Passed** | Exactly 100,000 rows preserved across splits; zero outliers truncated. |
| **7** | Temporal Causality in EDA | **Passed** | Monotonically ordered along steps 1–743; boundary markers strictly respected. |
| **8** | Graphical Accuracy | **Passed** | All 9 visualizations accurately depict the underlying dataset distributions. |
| **9** | Report Interpretation Integrity | **Passed** | All conclusions are strictly backed by statistical data. |
| **10** | **Post-Transaction Column Exclusion** | **Passed** | `newbalanceOrig` and `newbalanceDest` are completely absent from all modeling datasets. |

---

## 3. Final Overall Quality Audit Verdict

### **OVERALL STATUS: PASSED (9 Passed, 1 Informational Warning, 0 Failed)**

The Phase 3 Exploratory Data Analysis is statistically sound, leakage-free, and fully compliant with project guidelines. The datasets and reports are verified and ready for Phase 4.
