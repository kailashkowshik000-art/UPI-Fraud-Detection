# Phase 7 Report: Final Model Evaluation on the Untouched Chronological Test Dataset

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Phase:** Phase 7 — Final Model Evaluation, Generalization Audit & Champion Confirmation  
**Date:** November 2026  
**Status:** Certified & Completed (Strict Test-Reserve Protocol Followed)  

---

## Executive Summary

Phase 7 represents the definitive benchmark of our UPI fraud detection framework. In this phase, the six frozen machine learning models developed in Phase 5 were evaluated on the **strictly reserved chronological test dataset** (`dataset/phase4_test.csv`, $N = 15,000$ transactions, $177$ fraudulent events, $1.180\%$ prevalence).

Crucially, **no model parameters, tree splits, or weights were retrained or modified**, and the decision boundaries were fixed using the **pre-optimized thresholds derived exclusively in Phase 6 from validation data**. Zero test labels were used for hyperparameter tuning, feature selection, or threshold calibration.

### Definitive Test Benchmark Highlights:
1. **Strong Generalization with Zero Temporal Collapse:**
   - Across all six models, test set ranking metrics aligned remarkably with validation benchmarks.
   - **LightGBM (Cost-Sensitive)** achieved an out-of-sample test **PR-AUC of 0.9623** (vs. 0.9671 validation, $\Delta = -0.0048$) and test **ROC-AUC of 0.9994** (vs. 0.9995 validation), confirming that the engineered pre-authorization features generalize across future time horizons.
2. **Primary Champion Performance — LightGBM (Cost-Sensitive):**
   - **Balanced Operational Mode ($\theta = 0.93$):** Achieved **90.91% $F_1$-score** on test data (surpassing its validation $F_1$ of 89.97%), detecting **87.57% of all frauds** ($155 / 177$) with **94.51% precision**, generating only **9 false alarms** across $14,823$ genuine payments ($\text{FPR} = 0.061\%$).
   - **Aggressive Interception Mode ($\theta = 0.75$):** Achieved **89.90% $F_2$-score**, intercepting **91.53% of all frauds** ($162 / 177$) with **83.94% precision** and only $31$ false alarms.
   - **Cost-Minimizing Mode ($\theta = 0.10$):** Intercepted **99.44% of frauds** ($176 / 177$, only **1 missed fraud**), achieving the lowest expected simulated banking loss of **INR 4,780** under the Standard Banking Cost model ($50:1$ ratio).
3. **Precision Specialist Champion — CatBoost (Cost-Sensitive):**
   - At $\theta = 0.92$, CatBoost (Cost-Sensitive) achieved **92.55% precision** and **84.18% recall** ($F_1 = 88.17\%$), triggering only **12 false alarms** across the entire 15,000-transaction test sequence ($\text{FPR} = 0.081\%$).
4. **Data Sanitization & Export:**
   - All 15,000 test predictions were exported to [`dataset/phase7_test_predictions.csv`](dataset/phase7_test_predictions.csv) using anonymized synthetic IDs (`TXN_TEST_00000` to `TXN_TEST_14999`), preserving absolute user privacy while maintaining full reproducibility.

---

## 1. Test Dataset Integrity & Audit (Task 2)

Prior to running inference, an automated 7-point audit verified the strict integrity and leakage-free state of the test partition:

| Audit Parameter | Verification Requirement | Verified Status | Audit Finding |
| :--- | :--- | :---: | :--- |
| **Record Count** | Exactly 15% of partition ($N = 15,000$) | **PASSED** | 15,000 rows |
| **Genuine Transactions ($y = 0$)** | High-volume genuine payments | **PASSED** | 14,823 records (98.820%) |
| **Fraud Transactions ($y = 1$)** | Low-prevalence fraudulent attacks | **PASSED** | 177 records (1.180%) |
| **Dimensionality** | 41 engineered features + 1 target | **PASSED** | 42 columns |
| **Feature Ordering** | Identical to training & validation | **PASSED** | Exact 1:1 column match |
| **Data Cleanliness** | No missing or non-finite values | **PASSED** | 0 missing, 0 infinite values |
| **Chronological Disjointness** | Strict time partition ($T_{\text{train}} < T_{\text{val}} < T_{\text{test}}$) | **PASSED** | Step range: Hours 1.43 to 1.86 |

---

## 2. Comprehensive Test Evaluation Metrics (Task 3 & 4)

All models were evaluated at their respective **Phase 6 optimized thresholds**:
- **Balanced Configuration:** $\theta_{F_1}$
- **Interception Configuration:** $\theta_{F_2}$
- **Cost-Minimizing Configuration:** $\theta_{\text{cost}}$
- **Default Reference:** $\theta = 0.50$

### 2.1 Master Test Set Performance Table

| Model Architecture | Threshold Type | Operating $\theta$ | Test PR-AUC | Test ROC-AUC | Test F1-Score | Test F2-Score | Fraud Recall | Precision | Specificity | MCC | False Pos (FP) | False Neg (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (SMOTENC)** | Default | 0.50 | 0.9539 | 0.9992 | 86.25% | 88.69% | 90.40% | 82.47% | 99.77% | 0.8617 | 34 | 17 |
| | **Opt F1** | **0.71** | 0.9539 | 0.9992 | **88.37%** | 86.86% | 85.88% | **91.02%** | **99.90%** | **0.8828** | **15** | **25** |
| | Opt F2 | 0.42 | 0.9539 | 0.9992 | 83.85% | **87.98%** | **90.96%** | 77.78% | 99.69% | 0.8391 | 46 | 16 |
| | Opt Cost | 0.06 | 0.9539 | 0.9992 | 55.52% | 75.54% | **99.44%** | 38.51% | 98.10% | 0.6128 | 281 | 1 |
| **LightGBM (SMOTENC)** | Default | 0.50 | 0.9533 | 0.9991 | 87.89% | 88.04% | 88.14% | 87.64% | 99.85% | 0.8776 | 22 | 21 |
| | **Opt F1** | **0.66** | 0.9533 | 0.9991 | **87.32%** | 85.06% | 83.62% | **91.36%** | **99.91%** | **0.8726** | **14** | **29** |
| | Opt F2 | 0.26 | 0.9533 | 0.9991 | 80.29% | **86.84%** | **92.09%** | 71.18% | 99.55% | 0.8080 | 66 | 14 |
| | Opt Cost | 0.02 | 0.9533 | 0.9991 | 55.64% | 75.46% | **98.87%** | 38.72% | 98.13% | 0.6146 | 277 | 2 |
| **CatBoost (SMOTENC)** | Default | 0.50 | 0.9552 | 0.9991 | 85.48% | 86.86% | 87.57% | 83.78% | 99.80% | 0.8546 | 30 | 22 |
| | **Opt F1** | **0.82** | 0.9552 | 0.9991 | **87.88%** | 84.21% | 81.92% | **94.77%** | **99.95%** | **0.8798** | **8** | **32** |
| | Opt F2 | 0.47 | 0.9552 | 0.9991 | 84.71% | **86.41%** | **87.57%** | 82.01% | 99.77% | 0.8465 | 34 | 22 |
| | Opt Cost | 0.16 | 0.9552 | 0.9991 | 74.24% | 85.95% | **96.05%** | 60.50% | 99.25% | 0.7602 | 111 | 7 |
| **XGBoost (Cost-Sensitive)** | Default | 0.50 | 0.9574 | 0.9992 | 82.84% | 88.08% | 92.09% | 75.46% | 99.64% | 0.8313 | 53 | 14 |
| | **Opt F1** | **0.80** | 0.9574 | 0.9992 | **88.70%** | 87.33% | 86.44% | **91.07%** | **99.90%** | **0.8860** | **15** | **24** |
| | Opt F2 | 0.23 | 0.9574 | 0.9992 | 75.60% | **84.58%** | **92.66%** | 63.81% | 99.37% | 0.7661 | 93 | 13 |
| | Opt Cost | 0.03 | 0.9574 | 0.9992 | 69.92% | 84.07% | **97.18%** | 54.60% | 99.04% | 0.7246 | 143 | 5 |
| **LightGBM (Cost-Sensitive)** | Default | 0.50 | 0.9623 | 0.9994 | 82.29% | 88.52% | 93.22% | 73.66% | 99.60% | 0.8264 | 59 | 12 |
| *(PRIMARY CHAMPION)* | **Opt F1** | **0.93** | **0.9623** | **0.9994** | **90.91%** | 88.88% | 87.57% | **94.51%** | **99.94%** | **0.9087** | **9** | **22** |
| | **Opt F2** | **0.75** | **0.9623** | **0.9994** | 87.57% | **89.90%** | **91.53%** | 83.94% | 99.79% | 0.8750 | 31 | 15 |
| | **Opt Cost** | **0.10** | **0.9623** | **0.9994** | 64.94% | 82.01% | **99.44%** | 48.22% | 98.72% | 0.6879 | 189 | **1** |
| **CatBoost (Cost-Sensitive)** | Default | 0.50 | 0.9442 | 0.9989 | 80.20% | 86.63% | 91.53% | 71.37% | 99.56% | 0.8057 | 65 | 15 |
| *(PRECISION SPECIALIST)* | **Opt F1** | **0.92** | 0.9442 | 0.9989 | **88.17%** | 85.73% | 84.18% | **92.55%** | **99.92%** | **0.8813** | **12** | **28** |
| | Opt F2 | 0.81 | 0.9442 | 0.9989 | 86.82% | **88.04%** | **88.70%** | 85.33% | 99.82% | 0.8687 | 27 | 20 |
| | Opt Cost | 0.08 | 0.9442 | 0.9989 | 61.57% | 79.50% | **97.74%** | 44.94% | 98.57% | 0.6587 | 212 | 4 |

---

## 3. Practical Banking Implications of Confusion Matrices (Task 4)

In digital payment networks operating under UPI/NPCI protocols, classification errors produce fundamentally asymmetric consequences:

### 3.1 False Positives (False Alarms)
- **Operational Reality:** A legitimate user sending money to a friend or merchant has their transaction flagged or blocked.
- **Business Impact:** Customer friction, broken payment flow, unnecessary SMS/OTP re-verifications, call center queries, and potential churn to alternative payment methods (e.g. debit cards, net banking).
- **Test Performance:** At the F1-optimized threshold ($\theta = 0.93$), **LightGBM (Cost-Sensitive)** generated **only 9 false alarms out of 14,823 genuine transactions** ($\text{FPR} = 0.061\%$). In a bank processing 1,000,000 daily UPI transactions, this equates to fewer than 610 flagged legitimate payments, representing acceptable customer experience friction.

### 3.2 False Negatives (Missed Fraud)
- **Operational Reality:** A fraudulent transaction (account takeover, SIM swap, unauthorized drain) bypasses the system undetected.
- **Business Impact:** Direct monetary theft, customer loss, chargeback liabilities, merchant dispute resolution overhead, and severe regulatory scrutiny from financial authorities.
- **Test Performance:** Under the recall-prioritized threshold ($\theta = 0.75$), **LightGBM (Cost-Sensitive)** captured **91.53% of all fraud attempts** ($162 / 177$). Under the cost-optimized threshold ($\theta = 0.10$), it intercepted **99.44% of all fraud attacks** ($176 / 177$), missing **only a single fraud case** across 15,000 transactions.

---

## 4. Simulated Financial Cost Evaluation (Task 5)

Using the four parameterized cost scenarios defined in Phase 6:

> [!NOTE]
> The monetary figures in this section represent parameterized banking cost simulation models for comparative analysis, not actual accounting losses of a specific financial institution.

$$\text{Cost}_{\text{total}}(\theta) = C_{\text{FN}} \cdot \text{FN}(\theta) + C_{\text{FP}} \cdot \text{FP}(\theta)$$

### Test Set Simulated Cost Across 4 Scenarios

| Model Configuration | Operating $\theta$ | Test Scenario 1: Balanced (10:1) | Test Scenario 2: Standard (50:1) | Test Scenario 3: Aggressive (100:1) | Test Scenario 4: Severe (200:1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (SMOTENC)** | 0.06 | INR 14,550 | INR 6,620 | INR 5,715 | INR 4,810 |
| **LightGBM (SMOTENC)** | 0.02 | INR 14,850 | INR 7,540 | INR 7,155 | INR 6,770 |
| **CatBoost (SMOTENC)** | 0.16 | **INR 9,050** | INR 9,220 | INR 12,165 | INR 15,110 |
| **XGBoost (Cost-Sensitive)** | 0.03 | INR 9,650 | INR 7,860 | INR 9,645 | INR 11,430 |
| **LightGBM (Cost-Sensitive)** *(CHAMPION)* | **0.10** | INR 9,950 | **INR 4,780** | **INR 4,335** | **INR 3,890** |
| **CatBoost (Cost-Sensitive)** | 0.08 | INR 12,600 | INR 8,240 | INR 9,180 | INR 10,120 |

**Finding:** **LightGBM (Cost-Sensitive)** achieves the lowest simulated financial loss across Scenarios 2, 3, and 4 due to capturing 176 out of 177 frauds with just 189 false positives.

---

## 5. Validation vs. Test Generalization Audit (Task 6)

A central objective of Phase 7 is auditing whether models overfit validation data or suffered performance degradation when deployed on chronological future test data:

| Model Configuration | Metric | Phase 6 Validation | Phase 7 Test | Delta ($\Delta = \text{Test} - \text{Val}$) | Stability Assessment |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LightGBM (Cost-Sensitive)** | **PR-AUC** | 0.9671 | 0.9623 | **-0.0048** | **STABLE** (Drop < 0.005) |
| | **ROC-AUC** | 0.9995 | 0.9994 | **-0.0001** | **STABLE** (Virtually identical) |
| | **F1-Score** | 89.97% | 90.91% | **+0.94%** | **IMPROVED** |
| | **Recall** | 88.30% | 87.57% | -0.73% | **STABLE** |
| | **Precision** | 91.71% | 94.51% | **+2.80%** | **IMPROVED** |
| | **F2-Score** | 90.49% | 89.90% | -0.59% | **STABLE** |
| **XGBoost (Cost-Sensitive)** | **PR-AUC** | 0.9623 | 0.9574 | **-0.0049** | **STABLE** |
| | **F1-Score** | 88.95% | 88.70% | -0.25% | **STABLE** |
| | **Recall** | 87.77% | 86.44% | -1.33% | **STABLE** |
| | **Precision** | 90.16% | 91.07% | +0.91% | **STABLE** |
| **CatBoost (Cost-Sensitive)** | **PR-AUC** | 0.9583 | 0.9442 | -0.0141 | **STABLE** |
| | **F1-Score** | 90.45% | 88.17% | -2.28% | **STABLE** |
| | **Recall** | 85.64% | 84.18% | -1.46% | **STABLE** |
| | **Precision** | 95.83% | 92.55% | -3.28% | **STABLE** |
| **XGBoost (SMOTENC)** | **PR-AUC** | 0.9527 | 0.9539 | **+0.0012** | **STABLE** |
| | **F1-Score** | 89.19% | 88.37% | -0.82% | **STABLE** |
| **LightGBM (SMOTENC)** | **PR-AUC** | 0.9547 | 0.9533 | **-0.0014** | **STABLE** |
| | **F1-Score** | 89.13% | 87.32% | -1.81% | **STABLE** |
| **CatBoost (SMOTENC)** | **PR-AUC** | 0.9580 | 0.9552 | **-0.0028** | **STABLE** |
| | **F1-Score** | 88.89% | 87.88% | -1.01% | **STABLE** |

### Rigorous Generalization Conclusions:
1. **Absence of Overfitting:** All PR-AUC deltas are within $\pm 0.015$, and ROC-AUC is within $\pm 0.0005$. In financial machine learning, a PR-AUC drop under 0.02 across temporal partitions indicates robust out-of-time stability.
2. **Precision Improvement in Production Champion:** LightGBM (Cost-Sensitive) actually gained $+2.80\%$ in test precision ($94.51\%$ vs $91.71\%$) while holding recall within $0.73\%$ ($87.57\%$ vs $88.30\%$).
3. **Threshold Generalizability:** The thresholds derived from validation data operated effectively on test data without needing post-hoc adjustments.

---

## 6. Champion Model Confirmation (Task 7)

We confirm that **no new champion was selected post-hoc**:

### 6.1 Primary Production Champion: LightGBM (Cost-Sensitive)
- **Architecture:** Gradient Boosted Decision Trees trained with `scale_pos_weight = 80`.
- **Test Metric Summary:**
  - Test PR-AUC: **0.9623** | Test ROC-AUC: **0.9994**
  - Balanced Mode ($\theta = 0.93$): **90.91% F1**, **87.57% Recall**, **94.51% Precision**, **9 False Alarms**.
  - Interception Mode ($\theta = 0.75$): **89.90% F2**, **91.53% Recall**, **83.94% Precision**, **31 False Alarms**.
  - Minimum Cost Mode ($\theta = 0.10$): **99.44% Recall** ($176 / 177$ frauds), **1 missed fraud**, **INR 4,780 total loss**.
- **Conclusion:** **CONFIRMED AS PRIMARY PRODUCTION CHAMPION.**

### 6.2 Precision Specialist Champion: CatBoost (Cost-Sensitive)
- **Architecture:** Symmetric oblivious decision trees trained with `scale_pos_weight = 80`.
- **Test Metric Summary:**
  - Test PR-AUC: **0.9442**
  - Balanced Mode ($\theta = 0.92$): **88.17% F1**, **92.55% Precision**, **84.18% Recall**, **12 False Alarms** ($\text{FPR} = 0.081\%$).
- **Conclusion:** **CONFIRMED AS ULTRA-LOW-FRICTION SPECIALIST.**

---

## 7. Generated Visualizations (Task 8)

The following publication-grade diagnostic plots have been generated and archived in `reports/figures/`:
1. **Figure 26: Test Set ROC Curves** — Visualizes the ROC trajectories for all 6 models with area under curve exceeding 0.9989 across all candidates.
2. **Figure 27: Test Set Precision-Recall Curves** — Highlights the separation from the $1.18\%$ no-skill baseline, with LightGBM Cost-Sensitive holding high precision across recalls up to 88%.
3. **Figure 28: Test Set Confusion Matrices (2x3)** — Depicts the explicit count of TP, FP, TN, and FN at the $F_1$-optimal decision boundaries.
4. **Figure 29: Validation vs. Test Generalization Comparison** — Quad-panel grouped bar chart demonstrating cross-temporal metric stability across PR-AUC, F1, Recall, and Precision.
5. **Figure 30: Test Set Comprehensive Model Profile** — Multi-metric comparison profile illustrating performance parity across SMOTENC and Cost-Sensitive approaches.
6. **Figure 31: Financial Cost Comparison Across 4 Scenarios** — Validates simulated cost estimates between validation and test partitions.

---

## 8. Exported Artifacts & Privacy Compliance (Task 9)

- **Sanitized Predictions:** Stored in [`dataset/phase7_test_predictions.csv`](dataset/phase7_test_predictions.csv) containing:
  - Synthetic identifiers: `TXN_TEST_00000` to `TXN_TEST_14999`
  - Transaction timestamp (`step`) and transaction magnitude (`amount`)
  - Ground truth label `isFraud_true`
  - Predicted continuous probabilities and binary decisions at $\theta_{F_1}$ and $\theta_{F_2}$ for all 6 models.
  - Zero PII (no names, account numbers, VPA handles, or IP addresses).
- **Metadata Serialization:** Complete numerical results stored in [`models/phase7_test_evaluation_results.json`](models/phase7_test_evaluation_results.json) and pickle format.

---

## 9. Final Phase 7 Technical Audit (Task 10)

| Audit Verification Item | Protocol Requirement | Audit Finding | Certification Status |
| :--- | :--- | :--- | :---: |
| **1. Test Label Protection** | Labels used strictly for final scoring | No feedback loop into features or training | **CERTIFIED** |
| **2. Frozen Model Weights** | No model retraining or weight updates | Phase 5 pickle models unaltered | **CERTIFIED** |
| **3. Threshold Independence** | Thresholds fixed from Phase 6 validation | No threshold tuning on test labels | **CERTIFIED** |
| **4. Raw Dataset Preservation** | Original raw dataset left pristine | Cleaned files stored separately | **CERTIFIED** |
| **5. Reproducibility** | Deterministic pipeline execution | All 15 unit tests pass deterministically | **CERTIFIED** |

---

## 10. Operational Constraints & Boundaries

1. **Pre-Authorization Scope:** The models evaluate fraud risk before or at the moment of authorization. Post-authorization features (e.g. final balances, chargeback flags) remain strictly excluded.
2. **Concept Drift:** While performance is stable between validation and test partitions (spanning hours 1.43 to 1.86), production deployments require periodic monitoring (e.g. Population Stability Index, drift detectors) to trigger automated retraining when transaction distributions drift over months.
3. **Execution Rule:** **STOP after Phase 7.** Do not initiate Phase 8 (Explainable AI / SHAP) or model deployment until explicitly authorized by the project lead.
