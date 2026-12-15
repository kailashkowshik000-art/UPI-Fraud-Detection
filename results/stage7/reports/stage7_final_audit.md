# Stage 7.1: Final Independent Reporting and Methodology Audit Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 7.1 — Independent Audit of Decision Threshold Optimization & Probability Calibration  
**Audit Date:** 2026-11-15 19:05:00  
**Auditor:** Independent Technical Verification Protocol  
**Final Audit Recommendation:** **APPROVED WITH DOCUMENTED METHODOLOGICAL LIMITATIONS**  

---

## 1. Executive Summary & Audit Verdict

Prior to proceeding to Stage 8, an exhaustive independent technical and reporting audit of Stage 7 (Decision Threshold Optimization and Probability Calibration) was performed.

### Final Audit Determination: **APPROVED WITH DOCUMENTED METHODOLOGICAL LIMITATIONS**
- **Approved Aspects:**
  1. **Strict Data Quarantine in Stage 7:** Zero transactions from `test.csv` were read, loaded, or scored in Stage 7. All decision thresholds and probability calibrators were trained strictly on Out-of-Fold (OOF) cross-validation predictions ($N = 84,000$).
  2. **Mathematical Exactness:** All confusion matrices, financial loss computations ($\text{Loss} = \text{FN} \times ₹1,000 + \text{FP} \times ₹20$), and calibration metrics (Brier score, ECE) were independently reconciled and verified with $100.0\%$ mathematical accuracy.
  3. **Artifact Integrity & Reproducibility:** All 12 calibrator `.pkl` artifacts and decision threshold JSON configurations reload cleanly and match stored evaluation outputs.
  4. **Preservation of Preceding Milestones:** No Stage 5 or Stage 6 model checkpoints, preprocessing pipelines, or legacy datasets were modified or overwritten.
  5. **Automated Verification:** The automated test suite (`simulation/test_stage7_verification.py`) passed all 10 out of 10 tests (100.0%).

- **Documented Methodological Limitations:**
  1. **Test Data History:** `test.csv` was previously evaluated during Stage 5 (`simulation/train_stage5_models.py`). Therefore, `test.csv` is not an untouched blind test set. Stage 8 must account for this history when designing the final evaluation.
  2. **Combined Model Telemetry Saturation:** The synthetic feature `receiver_inflow_to_outflow_ratio_24h` creates near-deterministic binary separation for Combined models, causing the loss surface to flatten and operating thresholds to saturate ($t \approx 0.89 - 0.95$). The **Application-Only Champion** (`Optimized LightGBM (Application-Only)` at $t^* = 0.16$) represents the realistic baseline for real-world deployment.
  3. **Prior Exposure of Validation Set:** `validation.csv` was used to evaluate calibration metrics and benchmark optimal thresholds; we explicitly disclose that this partition was also previously used for model selection in Stages 5 and 6.

---

## 2. Task 1: Test Data History Verification

### Audit Objective:
Verify whether `test.csv` was evaluated during Stage 5, determine its quarantine status in Stage 7, and establish the required protocol for Stage 8.

### Findings:
1. **Stage 5 Evaluation Confirmed:**
   - Inspection of `simulation/train_stage5_models.py`, `models/synthetic_2026/stage5_test_predictions.csv`, and the Stage 5.1 audit report (`results/stage5/audit/stage5_independent_audit.md`) confirms that `dataset/synthetic_2026/processed/test.csv` ($N = 30,000$, Days 153–180) was loaded, predicted upon, and evaluated during Stage 5.
   - Stage 5.1 Section 5 explicitly classified `test.csv` as a **Previously Evaluated Held-Out Dataset** and noted that it must not be presented as a blind, untouched dataset in subsequent stages.
2. **Zero Access in Stage 7 Confirmed:**
   - Static and dynamic code analysis of `simulation/run_stage7_threshold_calibration.py` confirms that `test.csv` was **never opened or referenced** for reading or model scoring.
   - All 91 discrete threshold sweeps and both calibrator algorithms (Platt and Isotonic) were trained exclusively on the 84,000-row expanding-window Out-of-Fold matrix from `train_original.csv`.
3. **Report Correction Made:**
   - `results/stage7/reports/stage7_threshold_optimization_report.md` was updated to explicitly disclose this history in the document header, Executive Summary, Section 2, Section 9, and the new Section 10.
4. **Stage 8 Requirement:**
   - Stage 8 cannot claim `test.csv` as an unexposed blind test set. The final evaluation must formally disclose this prior evaluation or generate/benchmark against an out-of-distribution temporal extension (e.g. Days 181–210).

---

## 3. Task 2: Financial Loss Reconciliation

### Audit Objective:
Reconcile the two distinct financial loss figures reported in Stage 7 documentation:
- **₹9,440.00** reported in the threshold optimization tables.
- **₹3,260.00** reported in the scenario-wise validation audit.

### Mathematical Reconciliation:
The loss function defined for this banking research project is:
$$\text{Loss} = (\text{FN} \times ₹1,000) + (\text{FP} \times ₹20)$$
where a missed fraud transaction ($\text{FN}$) incurs a ₹1,000 direct chargeback/reimbursement liability, and a false alarm ($\text{FP}$) incurs a ₹20 operational customer friction cost (SMS OTP, verification alert, or call center triage).

| Metric | Out-of-Fold (OOF) Optimization Partition | Out-of-Time Validation Partition | Reconciliation Note |
| :--- | :--- | :--- | :--- |
| **Source Dataset** | 3-Fold Temporal CV (`train_original.csv`) | `validation.csv` | Different temporal partitions |
| **Simulation Period** | Days 50 to 126 (76 days) | Days 126 to 153 (27 days) | Strictly non-overlapping time windows |
| **Total Transactions ($N$)** | **84,000** | **30,000** | OOF is $2.8\times$ larger |
| **Legitimate Transactions** | 82,268 (97.94%) | 29,398 (97.99%) | Consistent transaction mix |
| **Fraudulent Transactions** | 1,732 (2.06%) | 602 (2.01%) | Consistent fraud prevalence |
| **Evaluated Threshold ($t^*$)** | **0.16** | **0.16** | Identical operating threshold |
| **True Positives ($\text{TP}$)** | 1,730 | 601 | Catching $>99.8\%$ of fraud |
| **False Negatives ($\text{FN}$)** | **2** | **1** (single micro-smurfing case) | Near-zero false negatives |
| **False Positives ($\text{FP}$)** | **372** | **113** | Controlled false alarm rate |
| **True Negatives ($\text{TN}$)** | 81,896 | 29,285 | High specificity ($>99.5\%$) |
| **Fraud Recall** | **99.88%** | **99.83%** | Highly consistent |
| **False Positive Rate** | **0.452%** ($372 / 82,268$) | **0.384%** ($113 / 29,398$) | Highly consistent |
| **Direct Fraud Loss ($\text{FN} \times ₹1,000$)** | $2 \times ₹1,000 = ₹2,000.00$ | $1 \times ₹1,000 = ₹1,000.00$ | Exact integer multiple |
| **Operational Friction ($\text{FP} \times ₹20$)** | $372 \times ₹20 = ₹7,440.00$ | $113 \times ₹20 = ₹2,260.00$ | Exact integer multiple |
| **Total Financial Loss** | **₹9,440.00** | **₹3,260.00** | **Exact match to reported values** |

### Reconciliation Verdict:
The difference between ₹9,440 and ₹3,260 is purely a function of evaluation partition size and duration ($N = 84,000$ over 76 days vs. $N = 30,000$ over 27 days). Both partitions exhibit virtually identical operational characteristics (false alarm rate $\sim 0.4\%$, recall $> 99.8\%$). Both figures are mathematically exact and reflect the respective datasets on which they were computed.

---

## 4. Task 3: Probability Calibration Audit

### Audit Objective:
Verify calibration training methodology, test data isolation, reloadability of `.pkl` artifacts, and validate the selection of Platt Scaling over Isotonic Regression.

### Findings:
1. **OOF Training Isolation:**
   - In `simulation/run_stage7_threshold_calibration.py`, lines 455 and 485 confirm that Platt Scaling (`LogisticRegression`) and Isotonic Regression (`IsotonicRegression`) were fitted strictly on Out-of-Fold predictions:
     ```python
     platt_model.fit(log_odds_oof, y_oof)
     iso_model.fit(p_oof, y_oof)
     ```
     where `log_odds_oof` and `y_oof` are from the 84,000-row expanding-window cross-validation matrix.
2. **Zero Test Data Ingestion:**
   - Calibrator fitting involved **zero test data**.
3. **Artifact Deserialization:**
   - All 12 calibrator artifacts in `results/stage7/configurations/` (`calibrator_*_platt.pkl` and `calibrator_*_isotonic.pkl`) were loaded and tested; all deserialized successfully into valid scikit-learn estimator instances.
4. **Calibrator Selection Rationalization:**
   - Platt Scaling reduced Expected Calibration Error (ECE) from $0.00239$ down to $0.00046$ on `Optimized LightGBM (Application-Only)` and improved Brier score by $56.45\%$.
   - Although Isotonic Regression achieved slightly lower Brier score on some models ($0.000615$ vs. $0.000653$), it creates piecewise-constant plateaus that result in identical risk scores across different transactions. Platt Scaling preserves strictly continuous, differentiable probability outputs and was appropriately chosen as the primary deployment calibrator.
5. **Prior Exposure Disclosure:**
   - `validation.csv` was used to evaluate calibration metrics (Brier score, Log Loss, ECE). As disclosed in Section 5 of the updated report, `validation.csv` was also used for model selection in Stages 5 and 6.

---

## 5. Task 4: Threshold and Scenario Consistency Audit

### Audit Objective:
Verify threshold search grid, operating points, confusion matrix sums, scenario interception (F01–F08), and explain the saturation behavior of Combined models.

### Findings:
1. **Threshold Search Grid:**
   - Verified that 91 discrete thresholds were evaluated ($t \in [0.05, 0.95]$, step $0.01$).
   - Across all 6 model configurations, this produced $91 \times 6 = 546$ evaluation rows in `results/stage7/metrics/threshold_sweep_results.csv`.
2. **Confusion Matrix Sum Integrity:**
   - Verified across all 546 rows that $\text{TP} + \text{FP} + \text{FN} + \text{TN} = 84,000$ exactly (100% data conservation).
3. **Five Standard Operating Points:**
   - Verified in `results/stage7/metrics/optimal_threshold_comparison.csv` (30 rows, covering 6 configurations $\times$ 5 operating points):
     - Max F1 Threshold
     - Max F2 Threshold
     - Max Precision @ Recall $\ge 90\%$
     - Min Financial Cost Threshold
     - Balanced Operating Threshold
4. **Scenario Interception Rates (Validation Set, $N = 30,000$):**
   - Application-Only Champion (`Optimized LightGBM (Application-Only)` at $t^* = 0.16$):
     - **F01 (Account Takeover):** 75 / 75 detected (**100.0%**, mean $\hat{p} = 0.9998$)
     - **F02 (UPI Phishing):** 60 / 60 detected (**100.0%**, mean $\hat{p} = 0.9986$)
     - **F03 (Rapid Smurfing):** 84 / 85 detected (**98.82%**, mean $\hat{p} = 0.9432$, 1 missed)
     - **F04 (Amount Anomaly):** 82 / 82 detected (**100.0%**, mean $\hat{p} = 0.9976$)
     - **F05 (New Receiver):** 85 / 85 detected (**100.0%**, mean $\hat{p} = 0.9998$)
     - **F06 (Device Botnet):** 85 / 85 detected (**100.0%**, mean $\hat{p} = 0.9998$)
     - **F07 (Geo Velocity):** 68 / 68 detected (**100.0%**, mean $\hat{p} = 0.9998$)
     - **F08 (Mule Accounts):** 62 / 62 detected (**100.0%**, mean $\hat{p} = 0.9996$)
     - **GENUINE (Legitimate):** 29,285 / 29,398 correct (**99.62%** specificity, 113 false alarms)
5. **Combined Model Saturation Explanation:**
   - In Combined models, the synthetic feature `receiver_inflow_to_outflow_ratio_24h` acts as an anchor. Because fraudulent accounts liquidate funds immediately upon arrival, their 24-hour inflow-to-outflow ratio is strictly $<0.85$, while genuine users maintain ratios near $1.0$.
   - Tree models place heavy split weight on this feature, outputting predicted probabilities near $1.0$ for virtually all fraud cases and near $0.0$ for genuine cases.
   - This creates an exceptionally steep probability separation and a flat loss surface across $t \in [0.10, 0.95]$. Consequently, the threshold optimization algorithm selects high thresholds ($t \approx 0.89 - 0.95$) with zero false negatives and near-zero false alarms.
   - **Academic Note:** Because real-world banks rarely have real-time switch-level receiver balance liquidation telemetry at transaction authorization time, the **Application-Only Champion** remains the scientifically valid benchmark.

---

## 6. Task 5 & 6: Verification and Automated Test Results

### Automated Test Suite Execution:
The test suite `simulation/test_stage7_verification.py` was executed with the following results:

```
================================================================================
RUNNING AUTOMATED TEST SUITE FOR STAGE 7
================================================================================
  [PASS] Preservation of Stage 5 & 6 Checkpoints
  [PASS] Zero test.csv Data Ingestion in Stage 7 Script
  [PASS] All 7 Experiment Metric Files Exist
  [PASS] Confusion Matrix Sum Consistency (TP+FP+FN+TN == 84,000)
  [PASS] Financial Loss Math Exactness (Loss = FN*1000 + FP*20)
  [PASS] Calibration Metrics Bounded in [0, 1]
  [PASS] Decision Configurations and Calibrator Artifacts Reloadable
  [PASS] All 8 Scenarios + Genuine Transactions Covered
  [PASS] All 12 Stage 7 Visualization Plots Exist and Non-Empty
  [PASS] Stage 7 Final Markdown Report Exists (>5KB)

================================================================================
AUTOMATED TEST RESULTS: 10 / 10 TESTS PASSED (100.0%)
================================================================================
```

### Artifact & Checkpoint Preservation Confirmation:
- `models/synthetic_2026/approach_b/lightgbm.pkl` (Stage 5 Champion) is intact and unchanged.
- `results/stage6/models/champion_model.pkl` (Stage 6 Champion) is intact and unchanged.
- `results/stage7/configurations/` contains all 12 calibrator `.pkl` files and 2 champion JSON configuration files intact.
- `results/stage7/metrics/` contains all 7 experiment CSVs and JSONs intact.
- `results/stage7/plots/` contains all 12 publication-grade figures intact.
- `dataset/synthetic_2026/processed/test.csv` was NOT modified.
- No models were retrained during this audit.

---

## 7. Recommendations for Stage 8

1. **Protocol for Held-Out Evaluation:**
   - Formally document in Stage 8 that `test.csv` was previously evaluated in Stage 5.
   - For an uncompromised evaluation, generate an out-of-distribution temporal simulation extension (e.g. Days 181–210) to validate true generalization.
2. **Stress-Testing Fraud Drift:**
   - Test model robustness under scenario parameter variations (e.g. delayed fund sweeping to evade `receiver_inflow_to_outflow_ratio_24h`, and varied smurfing intervals).
3. **Deployment Triaging Architecture:**
   - Implement a multi-tier operational policy using the calibrated probabilities from Platt Scaling:
     - $\hat{p} < 0.05$: Auto-approve (frictionless).
     - $0.05 \le \hat{p} < 0.16$: Step-up authentication (SMS OTP / Biometric).
     - $\hat{p} \ge 0.16$: Block transaction and route to fraud investigation unit.
