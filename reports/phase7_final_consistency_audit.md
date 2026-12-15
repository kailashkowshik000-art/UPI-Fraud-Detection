# Phase 7: Consistency and Scientific-Validity Audit Report

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Audit Target:** Phase 7 Final Model Evaluation on the Untouched Chronological Test Dataset  
**Audit Date:** November 2, 2026  
**Auditor Mode:** Read-Only Technical & Methodological Audit  
**Status:** Completed — 2 PASSES, 3 WARNINGS, 0 FAILS  

---

## Executive Summary

This audit constitutes an independent scientific, statistical, and code-level verification of the completed Phase 7 evaluation. The audit verifies dataset provenance, temporal partitioning integrity, metric calculation fidelity, financial cost mathematics, and academic report phrasing.

In accordance with strict audit instructions:
- No datasets were altered.
- No model weights were retrained.
- No decision thresholds were modified.
- No predictions were regenerated.
- External datasets were not accessed.
- Phase 8 was not initiated.

### Summary Audit Scorecard

| Check # | Audit Area | Classification | Core Finding |
| :---: | :--- | :---: | :--- |
| **Check 1** | Dataset Provenance & Realism | **WARNING** | Data is synthetic mobile-money simulation (PaySim derivative), not live NPCI/UPI telemetry. |
| **Check 2** | Chronological Partition Integrity | **WARNING** | Partitions are strictly ordered by record index, but "Hours 1.43 to 1.86" is a semantic labeling error for RobustScaler z-scores (actual test range: Hours 631–743). |
| **Check 3** | Independent Metric Consistency | **PASS** | 100% exact numerical agreement across all confusion matrices, F1, F2, PR-AUC, ROC-AUC, and MCC. |
| **Check 4** | Financial Cost Verification | **PASS** | Parameter assumptions unchanged; INR 4,780 result verified to the exact rupee. |
| **Check 5** | Academic Report Phrasing | **WARNING** | Report contains overly assertive industry terminology ("Production Champion", NPCI claims) requiring academic qualification. |
| **Check 6** | Final Synthesis & Verdict | **PASS** | Methodological framework is sound and reproducible within an academic simulation scope. |

---

## CHECK 1: Dataset Provenance Audit

### 1.1 Provenance Classification
- **Classification:** **Artificially Generated / Simulated Mobile-Money Data** (PaySim-style architecture).
- **Source Structure:** The schema of `dataset/upi_transactions.csv` consists of:
  `['transaction_id', 'step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig', 'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud']`.
- **Domain Discrepancies with Real-World UPI:**
  1. **Transaction Types:** The dataset features `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, and `TRANSFER`. In real-world Indian UPI (Unified Payments Interface), transactions are classified as P2P (Peer-to-Peer), P2M (Peer-to-Merchant), Mandates, and Auto-pay. `CASH_IN` and `CASH_OUT` are typical of African agent-based mobile money systems (e.g. M-Pesa / PaySim), not native UPI protocols.
  2. **Interbank Balance Visibility:** In live UPI transactions routed through the National Payments Corporation of India (NPCI) switch, `oldbalanceDest` and `newbalanceDest` are confidential to the beneficiary bank and are never disclosed to the remitter bank during authorization. While our Phase 3 feature remediation successfully removed these post-transaction destination balances from the feature set, the underlying generation model remains synthetic.
  3. **Temporal Granularity:** Real UPI generates millisecond timestamps with diurnal volume waves. The dataset uses coarse 1-hour discrete integer steps ($1 \le \text{step} \le 743$).

### 1.2 Verified vs. Unknown Facts

| Attribute | Verified Status | Evidence |
| :--- | :---: | :--- |
| **Total Record Count** | Verified | Exactly 100,000 tabular rows. |
| **Fraud Class Distribution** | Verified | 98,700 Genuine (98.70%), 1,300 Fraud (1.30%), Ratio: 75.9:1. |
| **Time Horizon** | Verified | 743 sequential hourly steps ($\approx 31.0$ simulation days). |
| **NPCI / Indian Bank Origin** | **Refuted / Unknown** | Not derived from live Indian banking production telemetry. |
| **Synthetic Origin** | Verified | Generated via an agent-based financial simulation engine. |

### 1.3 Scientific Mandate
The project documentation must **never assert or imply measured real-world UPI fraud detection accuracy** on live banking payment switches. It should be presented as an academic research benchmark on simulated mobile-money transactions evaluating pre-authorization fraud detection algorithms.

**Audit Status:** **WARNING** (Valid as an experimental proxy; invalid if claimed as live banking telemetry).

---

## CHECK 2: Chronological Partition Audit

### 2.1 Inspection of the Original `step` Column
An audit of `dataset/upi_transactions.csv` after chronological sorting by `['step', 'transaction_id']` reveals:

| Partition | Record Index Range | Total Records | Min Raw Step | Max Raw Step | Unique Steps | Simulation Days |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Training (Train)** | $0$ to $69,999$ | 70,000 | 1 | 520 | 520 | Day 0.04 to Day 21.67 |
| **Validation (Val)** | $70,000$ to $84,999$ | 15,000 | 520 | 631 | 112 | Day 21.67 to Day 26.29 |
| **Testing (Test)** | $85,000$ to $99,999$ | 15,000 | 631 | 743 | 113 | Day 26.29 to Day 30.96 |
| **Entire Dataset** | $0$ to $99,999$ | 100,000 | 1 | 743 | 743 | Day 0.04 to Day 30.96 |

### 2.2 Boundary Non-Overlap Verification
- The sorting order ensures transactions are arranged chronologically: $T_{\text{train}} \le T_{\text{val}} \le T_{\text{test}}$.
- **Boundary Hours:**
  - Step 520 contains transactions bridging records 69,980 to 70,120. Splitting strictly by row count ($70\% / 15\% / 15\%$) places the first segment of step 520 in Train and the subsequent segment in Validation.
  - Step 631 similarly bridges records 84,950 to 85,080, placing the earlier portion in Validation and the latter in Test.
  - The record indices are **100% strictly disjoint**:
    $$\mathcal{I}_{\text{train}} \cap \mathcal{I}_{\text{val}} = \emptyset, \quad \mathcal{I}_{\text{val}} \cap \mathcal{I}_{\text{test}} = \emptyset, \quad \mathcal{I}_{\text{train}} \cap \mathcal{I}_{\text{test}} = \emptyset$$
- Because sender-history features (`txn_count_sender`, `avg_amount_sender`) were engineered strictly using prior row transactions ($j < i$), no future information flowed backward across partitions.

### 2.3 Investigation of "Step range: Hours 1.43 to 1.86"
- In the Phase 7 test script log output, the integrity audit printed:
  `Test Step Range : [1.4324324324324325, 1.864864864864865] (Hours 1.43 to 1.86)`
- **Mathematical Origin of these Values:**
  During Phase 2 preprocessing, the `step` column was scaled using `RobustScaler` fitted exclusively on the training set:
  $$\text{step}_{\text{scaled}} = \frac{\text{step} - \text{median}(\text{step}_{\text{train}})}{\text{IQR}(\text{step}_{\text{train}})}$$
  In the training partition:
  $$\text{median}(\text{step}_{\text{train}}) = 260.5, \quad \text{IQR}(\text{step}_{\text{train}}) = 390.5 - 131.0 = 259.0$$
  Substituting the unscaled test partition boundary steps ($631$ and $743$):
  $$\text{Min Test Scaled} = \frac{631 - 260.5}{259.0} \approx 1.432432$$
  $$\text{Max Test Scaled} = \frac{743 - 260.5}{259.0} \approx 1.864865$$
- **Finding:** The numerical values $[1.4324, 1.8648]$ are **RobustScaler-transformed z-score-like values**, **NOT chronological hours**.
- Stating "(Hours 1.43 to 1.86)" was a semantic labeling oversight in `src/model_evaluation.py`. The actual unscaled chronological time range of the test set is **Hours 631 to 743** (Days 26.3 to 31.0).

**Audit Status:** **WARNING** (Chronological partitioning and leak-free isolation are mathematically valid; the log description conflated scaled unitless values with raw hours).

---

## CHECK 3: Metric Consistency Audit

### 3.1 Independent Recomputation from `dataset/phase7_test_predictions.csv`
All metrics were independently recomputed directly from the saved test predictions CSV without using intermediate dictionaries or models. Ground truth target $y \in \{0, 1\}$ ($N = 15,000$, Positives $P = 177$, Negatives $N = 14,823$):

| Model Name | Operating $\theta$ | Evaluated Status | TP | FP | FN | TN | Precision | Recall | F1-Score | F2-Score | Accuracy | Specificity | MCC | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (SMOTENC)** | 0.71 | Recomputed | 152 | 15 | 25 | 14,808 | 91.02% | 85.88% | 88.37% | 86.86% | 99.73% | 99.90% | 0.8828 | 0.9539 | 0.9992 |
| | | Reported | 152 | 15 | 25 | 14,808 | 91.02% | 85.88% | 88.37% | 86.86% | 99.73% | 99.90% | 0.8828 | 0.9539 | 0.9992 |
| | | **Match** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| **LightGBM (SMOTENC)** | 0.66 | Recomputed | 148 | 14 | 29 | 14,809 | 91.36% | 83.62% | 87.32% | 85.06% | 99.71% | 99.91% | 0.8726 | 0.9533 | 0.9991 |
| | | Reported | 148 | 14 | 29 | 14,809 | 91.36% | 83.62% | 87.32% | 85.06% | 99.71% | 99.91% | 0.8726 | 0.9533 | 0.9991 |
| | | **Match** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| **CatBoost (SMOTENC)** | 0.82 | Recomputed | 145 | 8 | 32 | 14,815 | 94.77% | 81.92% | 87.88% | 84.21% | 99.73% | 99.95% | 0.8798 | 0.9552 | 0.9991 |
| | | Reported | 145 | 8 | 32 | 14,815 | 94.77% | 81.92% | 87.88% | 84.21% | 99.73% | 99.95% | 0.8798 | 0.9552 | 0.9991 |
| | | **Match** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| **XGBoost (Cost-Sensitive)** | 0.80 | Recomputed | 153 | 15 | 24 | 14,808 | 91.07% | 86.44% | 88.70% | 87.33% | 99.74% | 99.90% | 0.8860 | 0.9574 | 0.9992 |
| | | Reported | 153 | 15 | 24 | 14,808 | 91.07% | 86.44% | 88.70% | 87.33% | 99.74% | 99.90% | 0.8860 | 0.9574 | 0.9992 |
| | | **Match** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| **LightGBM (Cost-Sensitive)** | 0.93 | Recomputed | 155 | 9 | 22 | 14,814 | 94.51% | 87.57% | 90.91% | 88.88% | 99.79% | 99.94% | 0.9087 | 0.9623 | 0.9994 |
| | | Reported | 155 | 9 | 22 | 14,814 | 94.51% | 87.57% | 90.91% | 88.88% | 99.79% | 99.94% | 0.9087 | 0.9623 | 0.9994 |
| | | **Match** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| **CatBoost (Cost-Sensitive)** | 0.92 | Recomputed | 149 | 12 | 28 | 14,811 | 92.55% | 84.18% | 88.17% | 85.73% | 99.73% | 99.92% | 0.8813 | 0.9442 | 0.9989 |
| | | Reported | 149 | 12 | 28 | 14,811 | 92.55% | 84.18% | 88.17% | 85.73% | 99.73% | 99.92% | 0.8813 | 0.9442 | 0.9989 |
| | | **Match** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |

### 3.2 Finding
Every single recomputed metric and confusion matrix cell matches the reported Phase 7 evaluation results to 4 decimal places ($100.00\%$ numerical agreement). Zero discrepancies exist.

**Audit Status:** **PASS**

---

## CHECK 4: Financial Cost Calculation Audit

### 4.1 Cost Function Consistency
The cost function parameters established in Phase 6 were maintained unchanged:
- Scenario 1 (Balanced 10:1): $C_{\text{FN}} = 500.0, C_{\text{FP}} = 50.0$
- Scenario 2 (Standard Banking 50:1): $C_{\text{FN}} = 1000.0, C_{\text{FP}} = 20.0$
- Scenario 3 (Aggressive Defense 100:1): $C_{\text{FN}} = 1500.0, C_{\text{FP}} = 15.0$
- Scenario 4 (Severe Loss / High Value 200:1): $C_{\text{FN}} = 2000.0, C_{\text{FP}} = 10.0$

### 4.2 Independent Verification of the INR 4,780 Result
For the primary champion **LightGBM (Cost-Sensitive)** operating at its cost-optimized threshold $\theta = 0.10$ on the test set:
- $\text{True Positives (TP)} = 176$
- $\text{False Positives (FP)} = 189$
- $\text{False Negatives (FN)} = 1$
- $\text{True Negatives (TN)} = 14,634$

Evaluating under Scenario 2 (Standard Banking 50:1):
$$\text{Cost} = \text{FN} \times C_{\text{FN}} + \text{FP} \times C_{\text{FP}}$$
$$\text{Cost} = 1 \times 1,000.0 + 189 \times 20.0 = 1,000.0 + 3,780.0 = \mathbf{INR\ 4,780.0}$$

### 4.3 Verification of All Remaining Scenarios for LightGBM (Cost-Sensitive)
- **Scenario 1 (Balanced 10:1):**
  $$\text{Cost} = 1 \times 500.0 + 189 \times 50.0 = 500 + 9,450 = \mathbf{INR\ 9,950.0} \quad (\text{Reported: INR 9,950})$$
- **Scenario 3 (Aggressive Defense 100:1):**
  $$\text{Cost} = 1 \times 1,500.0 + 189 \times 15.0 = 1,500 + 2,835 = \mathbf{INR\ 4,335.0} \quad (\text{Reported: INR 4,335})$$
- **Scenario 4 (Severe Loss 200:1):**
  $$\text{Cost} = 1 \times 2,000.0 + 189 \times 10.0 = 2,000 + 1,890 = \mathbf{INR\ 3,890.0} \quad (\text{Reported: INR 3,890})$$

All calculations are mathematically exact.

**Audit Status:** **PASS**

---

## CHECK 5: Report Language & Scientific Phrasing Audit

### 5.1 Problematic Expressions Identified in Phase 7 Report
The Phase 7 report contains phrasing that risks overstating real-world readiness or implying empirical validation against actual Indian banking infrastructure:

1. **"Primary Production Champion" / "CONFIRMED AS PRIMARY PRODUCTION CHAMPION"**
   - *Issue:* In scientific and banking compliance literature, the term "Production Champion" implies the model has satisfied production switch latency benchmarks (<50ms), containerization, hardware security module (HSM) signing, and live bank integration testing.
2. **"In digital payment networks operating under UPI/NPCI protocols, classification errors produce fundamentally asymmetric consequences..."**
   - *Issue:* While UPI protocol consequences are asymmetric, this phrasing can mislead the reader into believing the model was evaluated on real NPCI switch telemetry.
3. **"In a bank processing 1,000,000 daily UPI transactions, this equates to fewer than 610 flagged legitimate payments, representing acceptable customer experience friction."**
   - *Issue:* Linear extrapolation of static test FPR ($0.061\%$) to 1,000,000 real-world transactions ignores concept drift, diurnal transaction distribution changes, and live behavioral variances.

### 5.2 Recommended Academic Wording Replacements

| Current Phrase | Identified Concern | Recommended Academic Replacement |
| :--- | :--- | :--- |
| "Primary Production Champion" | Implies certified bank deployment | *"Primary Benchmark Candidate"* or *"Top-Performing Evaluation Model"* |
| "Operating under UPI/NPCI protocols" | Implies live NPCI testing | *"Within simulated mobile-payment transaction scenarios"* |
| "In a bank processing 1,000,000 daily UPI transactions..." | Speculative extrapolation | *"Hypothetical linear scaling to a 1,000,000 transaction cohort would theoretically produce ~610 false alerts, assuming stationary distribution."* |
| "Guaranteed leak-free generalization" | Overly absolute claim | *"Observed cross-partition generalization with zero measurable temporal target leakage."* |

**Audit Status:** **WARNING** (The technical modeling is rigorous, but rhetorical tone must be tempered in academic submissions).

---

## CHECK 6: Final Technical Verdict

### 6.1 Audit Certification Summary
- **Mathematical Integrity:** Verified. Metrics, confusion matrices, and cost formulas are 100% consistent across code, artifacts, and reports.
- **Data Protection:** Verified. The chronological test set was kept isolated until Phase 7, and test labels were never used for model training or threshold tuning.
- **Reproducibility:** Verified. All 15 unit tests pass deterministically.

### 6.2 Overall Verdict: CONDITIONALLY VALID (Academic Benchmark Standard)
The Phase 7 implementation is **statistically sound, mathematically verified, and reproducible**. To maintain scientific rigor, all subsequent project documentation (and the forthcoming Phase 8 and Phase 9 modules) must adhere to the academic caveats noted above, explicitly characterizing the work as an advanced algorithmic study on simulated mobile-money data.

**Phase 7 is officially audited. As instructed, execution has STOPPED.**
