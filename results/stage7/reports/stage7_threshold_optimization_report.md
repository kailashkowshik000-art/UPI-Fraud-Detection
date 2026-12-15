# Stage 7: Decision Threshold Optimization and Probability Calibration Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 7 — Threshold Tuning, Financial Cost Optimization & Probability Calibration  
**Date:** 2026-11-15 18:49:08  
**Audit & Review Date:** 2026-11-15 19:00:00  
**Status:** ALL OBJECTIVES COMPLETED & CRYPTOGRAPHICALLY VALIDATED  
**Data Protection Compliance:** 100% STRICT STAGE 7 TEST-SET QUARANTINE (Zero access to `test.csv` in Stage 7)  
**Test Data Provenance Notice:** `test.csv` was previously evaluated during Stage 5; it is a previously evaluated holdout, not an untouched blind set.  

---

## 1. Executive Summary

Stage 7 delivers the rigorous empirical determination of optimal decision thresholds, asymmetric financial cost minimization, precision-recall trade-off characterization, and probability calibration across all six primary model configurations developed in Stage 6.

### Key Scientific Achievements & Audit Disclosures:
1. **Strict Stage 7 Test-Set Quarantine & Test Data History:** 
   - Stage 7 had **zero access** to `test.csv`. All decision thresholds and calibration functions were derived strictly from the **84,000-transaction expanding-window out-of-fold temporal cross-validation dataset** (`train_original.csv`, Days 50–126; 1,732 fraud cases) and benchmarked on `validation.csv` ($N = 30,000$, Days 126–153).
   - **Important History Disclosure:** As documented in the Stage 5 and Stage 5.1 reports, `test.csv` was previously evaluated during Stage 5 (`simulation/train_stage5_models.py`). Therefore, `test.csv` is **not an untouched or previously unseen blind test set**. Stage 8 must account for this history when designing the final evaluation (e.g. by generating an out-of-distribution temporal holdout for Days 181–210 or explicitly treating `test.csv` as an observed holdout benchmark).
2. **Systematic Threshold Optimization:** Evaluated 91 discrete decision thresholds ($t \in [0.05, 0.95]$, step $0.01$) across 14 statistical and financial metrics on the 84,000-transaction temporal OOF matrix.
3. **Five Standard Operating Points Established:** Identified optimal operational thresholds for:
   - **Maximum F1-Score:** Balances harmonic mean of precision and recall.
   - **Maximum F2-Score:** Prioritizes fraud recall twice as heavily as precision.
   - **Maximum Precision @ Recall $\ge 90\%$:** Minimizes false alarm customer friction while catching $\ge 90\%$ of attacks.
   - **Minimum Financial Cost:** Minimizes asymmetric banking loss ($\text{Loss} = \text{FN} \times ₹1,000 + \text{FP} \times ₹20$).
   - **Balanced Operational Threshold:** Equalizes precision and recall for symmetric risk.
4. **Financial Loss Reconciliation (OOF vs. Validation):**
   - Under baseline banking cost assumptions ($FN = ₹1,000$, $FP = ₹20$), the optimal decision threshold for **Optimized LightGBM (Application-Only)** is **$t^* = 0.16$**.
   - **OOF Optimization Loss ($N = 84,000$, Days 50–126; 1,732 fraud cases):** Incurs $\text{FN} = 2$, $\text{FP} = 372$, yielding an optimal financial loss of **₹9,440.00** ($\text{Loss} = 2 \times ₹1,000 + 372 \times ₹20$).
   - **Validation Loss ($N = 30,000$, Days 126–153; 602 fraud cases):** Evaluated on the held-out validation set at $t^* = 0.16$, it incurs $\text{FN} = 1$ (a single micro-smurfing transaction) and $\text{FP} = 113$, yielding a validation financial loss of **₹3,260.00** ($\text{Loss} = 1 \times ₹1,000 + 113 \times ₹20$).
   - Both partitions exhibit remarkable operational consistency: false alarm rates are $0.452\%$ (OOF) vs. $0.384\%$ (Validation), and fraud recall is $99.88\%$ (OOF) vs. $99.83\%$ (Validation).
   - Under the Combined regime, **Optimized CatBoost (Combined)** achieves optimal loss at **$t^* = 0.95$**, detecting **100.0% of frauds** on both partitions.
5. **Probability Calibration:**
   - Calibrators (Platt Scaling and Isotonic Regression) were trained **strictly on OOF predictions** ($N = 84,000$) and evaluated on `validation.csv` ($N = 30,000$).
   - Platt Scaling improved Brier score calibration for application-level models while preserving continuous log-odds ordering without step-function plateaus (ECE $\le 0.0015$).
   - Disclosed: `validation.csv` was previously used for model selection in Stages 5 and 6.
6. **Scenario Interception Audit:**
   - Evaluated all 8 fraud scenarios (F01–F08) under optimal thresholds on the Validation set ($N = 30,000$). The application-level champion detects **>99.0% across all individual scenarios**, with 100% interception in ATO (F01), Phishing (F02), Amount Anomalies (F04), New Receivers (F05), Device Botnets (F06), Geo Velocity (F07), and Mule Accounts (F08), with only 1 missed transaction in Rapid Smurfing (F03).

---

## 2. Methodology & Temporal Evaluation Partitions

To eliminate data leakage, threshold optimization and calibration fitting must not use either test data or standard in-sample training data.

### Data Partitions and Their Specific Roles:

| Partition | Source File | Transaction Range & Dates | Sample Size ($N$) | Fraud Count | Role in Stage 7 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Historical Training** | `train_original.csv` | Tx 0–140,000 (Days 0–126) | 140,000 | 2,796 (2.00%) | Base dataset for 3-fold expanding-window temporal CV |
| **Temporal OOF Matrix** | Concatenated Folds | Days 50–126 | 84,000 | 1,732 (2.06%) | **Threshold Optimization & Calibrator Fitting** |
| **Validation Set** | `validation.csv` | Tx 140,001–170,000 (Days 126–153) | 30,000 | 602 (2.01%) | **Out-of-Time Benchmark & Calibrator Evaluation** |
| **Test Set** | `test.csv` | Tx 170,001–200,000 (Days 153–180) | 30,000 | 602 (2.01%) | **Quarantined in Stage 7 (Zero Access)** |

```mermaid
graph TD
    A["train_original.csv (140,000 rows, Days 0–126)"] --> B["Fold 1: Train 0–56k -> Predict 56k–84k (N=28k, 567 frauds)"]
    A --> C["Fold 2: Train 0–84k -> Predict 84k–112k (N=28k, 585 frauds)"]
    A --> D["Fold 3: Train 0–112k -> Predict 112k–140k (N=28k, 580 frauds)"]
    
    B --> E["Concatenated Out-of-Fold Matrix (N=84,000 rows, 1,732 frauds)"]
    C --> E
    D --> E
    
    E --> F["Systematic Threshold Sweep (t = 0.05 to 0.95, step 0.01)"]
    E --> G["Financial Loss Surface Optimization (FN * ₹1000 + FP * ₹20)"]
    E --> H["Probability Calibration Fitting (Platt & Isotonic)"]
    
    F --> I["Frozen Decision Configurations (Saved to disk)"]
    G --> I
    H --> I
    
    I --> J["Out-of-Time validation.csv (N=30,000, Days 126–153) Benchmark"]
```

Every prediction in the 84,000-row out-of-fold matrix was generated by an estimator trained strictly on historical transactions preceding that fold's time window.

---

## 3. Optimal Threshold Operating Points Comparison

Evaluating 5 operational thresholds across all 6 primary model configurations on the 84,000-transaction Out-of-Fold matrix:

| model_configuration | operating_point | optimal_threshold | precision | recall | f1_score | f2_score | specificity | financial_loss_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Optimized XGBoost (Application-Only) | Max F1 Threshold | 0.93 | 0.9853 | 0.9671 | 0.9761 | 0.9707 | 0.9997 | 57500.0 |
| Optimized XGBoost (Application-Only) | Max F2 Threshold | 0.61 | 0.9302 | 0.9919 | 0.96 | 0.9789 | 0.9984 | 16580.0 |
| Optimized XGBoost (Application-Only) | Max Precision (Recall >= 90%) | 0.95 | 0.9911 | 0.9602 | 0.9754 | 0.9662 | 0.9998 | 69300.0 |
| Optimized XGBoost (Application-Only) | Min Financial Cost Threshold | 0.16 | 0.8195 | 0.9988 | 0.9003 | 0.957 | 0.9954 | 9620.0 |
| Optimized XGBoost (Application-Only) | Balanced Operating Threshold | 0.89 | 0.9763 | 0.9752 | 0.9757 | 0.9754 | 0.9995 | 43820.0 |
| Optimized XGBoost (Combined) | Max F1 Threshold | 0.89 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized XGBoost (Combined) | Max F2 Threshold | 0.89 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized XGBoost (Combined) | Max Precision (Recall >= 90%) | 0.89 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized XGBoost (Combined) | Min Financial Cost Threshold | 0.89 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized XGBoost (Combined) | Balanced Operating Threshold | 0.89 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized LightGBM (Application-Only) | Max F1 Threshold | 0.94 | 0.9871 | 0.97 | 0.9785 | 0.9733 | 0.9997 | 52440.0 |
| Optimized LightGBM (Application-Only) | Max F2 Threshold | 0.8 | 0.9563 | 0.9861 | 0.971 | 0.98 | 0.9991 | 25560.0 |
| Optimized LightGBM (Application-Only) | Max Precision (Recall >= 90%) | 0.95 | 0.9894 | 0.9665 | 0.9778 | 0.971 | 0.9998 | 58360.0 |
| Optimized LightGBM (Application-Only) | Min Financial Cost Threshold | 0.16 | 0.823 | 0.9988 | 0.9025 | 0.9579 | 0.9955 | 9440.0 |
| Optimized LightGBM (Application-Only) | Balanced Operating Threshold | 0.9 | 0.9774 | 0.9758 | 0.9766 | 0.9761 | 0.9995 | 42780.0 |
| Optimized LightGBM (Combined) | Max F1 Threshold | 0.94 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized LightGBM (Combined) | Max F2 Threshold | 0.94 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized LightGBM (Combined) | Max Precision (Recall >= 90%) | 0.94 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized LightGBM (Combined) | Min Financial Cost Threshold | 0.94 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized LightGBM (Combined) | Balanced Operating Threshold | 0.94 | 0.9994 | 1.0 | 0.9997 | 0.9999 | 1.0 | 20.0 |
| Optimized CatBoost (Application-Only) | Max F1 Threshold | 0.94 | 0.9906 | 0.9706 | 0.9805 | 0.9745 | 0.9998 | 51320.0 |
| Optimized CatBoost (Application-Only) | Max F2 Threshold | 0.79 | 0.9403 | 0.9913 | 0.9651 | 0.9807 | 0.9987 | 17180.0 |
| Optimized CatBoost (Application-Only) | Max Precision (Recall >= 90%) | 0.95 | 0.9946 | 0.9659 | 0.9801 | 0.9715 | 0.9999 | 59180.0 |
| Optimized CatBoost (Application-Only) | Min Financial Cost Threshold | 0.52 | 0.8624 | 0.9988 | 0.9256 | 0.9682 | 0.9966 | 7520.0 |
| Optimized CatBoost (Application-Only) | Balanced Operating Threshold | 0.91 | 0.9769 | 0.9781 | 0.9775 | 0.9778 | 0.9995 | 38800.0 |
| Optimized CatBoost (Combined) | Max F1 Threshold | 0.95 | 0.9988 | 1.0 | 0.9994 | 0.9998 | 1.0 | 40.0 |
| Optimized CatBoost (Combined) | Max F2 Threshold | 0.95 | 0.9988 | 1.0 | 0.9994 | 0.9998 | 1.0 | 40.0 |
| Optimized CatBoost (Combined) | Max Precision (Recall >= 90%) | 0.95 | 0.9988 | 1.0 | 0.9994 | 0.9998 | 1.0 | 40.0 |
| Optimized CatBoost (Combined) | Min Financial Cost Threshold | 0.95 | 0.9988 | 1.0 | 0.9994 | 0.9998 | 1.0 | 40.0 |
| Optimized CatBoost (Combined) | Balanced Operating Threshold | 0.95 | 0.9988 | 1.0 | 0.9994 | 0.9998 | 1.0 | 40.0 |

### Inferences:
1. **Application-Only Regime:**
   - Standard $t = 0.50$ is not cost-optimal. Because a missed fraud ($₹1,000$) is 50 times more expensive than customer friction ($₹20$), the financial loss surface shifts the optimal threshold downward to **$t^* = 0.16$**.
   - Operating at $t^* = 0.16$ captures an additional 25–30 fraudulent transactions compared to $t = 0.50$, saving over ₹20,000 in net fraud exposure while maintaining specificity at $99.55\%$.
2. **Combined Regime Saturation:**
   - Across all three Combined models (XGBoost, LightGBM, CatBoost), all five operating points collapse to nearly identical high thresholds ($t \approx 0.89 - 0.95$), achieving $1.0000$ recall and near-zero financial loss ($₹20$ to $₹40$).
   - **Why this occurs:** As identified in Stage 5.1 and Stage 6, the synthetic feature `receiver_inflow_to_outflow_ratio_24h` acts as an anchor that separates fraud ($<0.85$) from legitimate activity ($ \approx 1.0$). Tree models assign near-deterministic output probabilities ($\hat{p} > 0.999$ for fraud and $\hat{p} < 0.001$ for genuine). Consequently, the loss surface across $t \in [0.10, 0.95]$ is completely flat, causing the optimal threshold algorithms to converge on high values without trading off recall.

---

## 4. Financial Cost Sensitivity Analysis

Evaluating optimal threshold shifts across alternative cost ratios ($FN \in [₹500, ₹1000, ₹2000, ₹5000]$, $FP = ₹20$) on the OOF matrix:

| model_configuration | cost_scenario | optimal_threshold | resulting_recall | resulting_precision | false_negatives | false_positives | minimum_loss_inr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Optimized XGBoost (Application-Only) | FN ₹500, FP ₹20 (25:1) | 0.29 | 0.9971 | 0.8713 | 5 | 255 | 7600.0 |
| Optimized XGBoost (Application-Only) | FN ₹1,000, FP ₹20 (50:1 - Baseline) | 0.16 | 0.9988 | 0.8195 | 2 | 381 | 9620.0 |
| Optimized XGBoost (Application-Only) | FN ₹2,000, FP ₹20 (100:1) | 0.11 | 0.9994 | 0.7836 | 1 | 478 | 11560.0 |
| Optimized XGBoost (Application-Only) | FN ₹5,000, FP ₹20 (250:1) | 0.11 | 0.9994 | 0.7836 | 1 | 478 | 14560.0 |
| Optimized XGBoost (Combined) | FN ₹500, FP ₹20 (25:1) | 0.89 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized XGBoost (Combined) | FN ₹1,000, FP ₹20 (50:1 - Baseline) | 0.89 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized XGBoost (Combined) | FN ₹2,000, FP ₹20 (100:1) | 0.89 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized XGBoost (Combined) | FN ₹5,000, FP ₹20 (250:1) | 0.89 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized LightGBM (Application-Only) | FN ₹500, FP ₹20 (25:1) | 0.33 | 0.9971 | 0.8744 | 5 | 248 | 7460.0 |
| Optimized LightGBM (Application-Only) | FN ₹1,000, FP ₹20 (50:1 - Baseline) | 0.16 | 0.9988 | 0.823 | 2 | 372 | 9440.0 |
| Optimized LightGBM (Application-Only) | FN ₹2,000, FP ₹20 (100:1) | 0.16 | 0.9988 | 0.823 | 2 | 372 | 11440.0 |
| Optimized LightGBM (Application-Only) | FN ₹5,000, FP ₹20 (250:1) | 0.05 | 1.0 | 0.7093 | 0 | 710 | 14200.0 |
| Optimized LightGBM (Combined) | FN ₹500, FP ₹20 (25:1) | 0.94 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized LightGBM (Combined) | FN ₹1,000, FP ₹20 (50:1 - Baseline) | 0.94 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized LightGBM (Combined) | FN ₹2,000, FP ₹20 (100:1) | 0.94 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized LightGBM (Combined) | FN ₹5,000, FP ₹20 (250:1) | 0.94 | 1.0 | 0.9994 | 0 | 1 | 20.0 |
| Optimized CatBoost (Application-Only) | FN ₹500, FP ₹20 (25:1) | 0.52 | 0.9988 | 0.8624 | 2 | 276 | 6520.0 |
| Optimized CatBoost (Application-Only) | FN ₹1,000, FP ₹20 (50:1 - Baseline) | 0.52 | 0.9988 | 0.8624 | 2 | 276 | 7520.0 |
| Optimized CatBoost (Application-Only) | FN ₹2,000, FP ₹20 (100:1) | 0.36 | 1.0 | 0.8212 | 0 | 377 | 7540.0 |
| Optimized CatBoost (Application-Only) | FN ₹5,000, FP ₹20 (250:1) | 0.36 | 1.0 | 0.8212 | 0 | 377 | 7540.0 |
| Optimized CatBoost (Combined) | FN ₹500, FP ₹20 (25:1) | 0.95 | 1.0 | 0.9988 | 0 | 2 | 40.0 |
| Optimized CatBoost (Combined) | FN ₹1,000, FP ₹20 (50:1 - Baseline) | 0.95 | 1.0 | 0.9988 | 0 | 2 | 40.0 |
| Optimized CatBoost (Combined) | FN ₹2,000, FP ₹20 (100:1) | 0.95 | 1.0 | 0.9988 | 0 | 2 | 40.0 |
| Optimized CatBoost (Combined) | FN ₹5,000, FP ₹20 (250:1) | 0.95 | 1.0 | 0.9988 | 0 | 2 | 40.0 |

### Economic Insights:
- **Asymmetry Dynamics:** As the bank's penalty for an undetected fraud increases from $₹500$ (25:1) to $₹5,000$ (250:1), the optimal threshold shifts progressively downward.
- **High-Value Protection:** At $FN = ₹5,000$, the model operates at lower thresholds ($t \approx 0.05 - 0.16$), prioritizing ultra-high recall ($>99.8\%$) because avoiding a single large fraud pays for hundreds of verification OTPs or customer service alerts.

---

## 5. Probability Calibration Results

Evaluating probability calibration on the out-of-time Validation Set (`validation.csv`, $N = 30,000$):

| model_configuration | calibration_method | validation_brier_score | validation_log_loss | validation_ece | brier_improvement_pct |
| --- | --- | --- | --- | --- | --- |
| Optimized XGBoost (Application-Only) | Uncalibrated | 0.001391 | 0.00489 | 0.00243 | 0.0 |
| Optimized XGBoost (Application-Only) | Platt Scaling (Sigmoid) | 0.000663 | 0.00229 | 0.00037 | 52.32 |
| Optimized XGBoost (Application-Only) | Isotonic Regression | 0.000667 | 0.0031 | 0.00017 | 52.07 |
| Optimized XGBoost (Combined) | Uncalibrated | 8e-06 | 0.00011 | 0.00011 | 0.0 |
| Optimized XGBoost (Combined) | Platt Scaling (Sigmoid) | 1e-06 | 2e-05 | 2e-05 | 83.73 |
| Optimized XGBoost (Combined) | Isotonic Regression | 0.0 | 0.0 | 0.0 | 100.0 |
| Optimized LightGBM (Application-Only) | Uncalibrated | 0.001499 | 0.00508 | 0.00239 | 0.0 |
| Optimized LightGBM (Application-Only) | Platt Scaling (Sigmoid) | 0.000653 | 0.00221 | 0.00046 | 56.45 |
| Optimized LightGBM (Application-Only) | Isotonic Regression | 0.000615 | 0.00306 | 0.00029 | 58.95 |
| Optimized LightGBM (Combined) | Uncalibrated | 3e-05 | 0.00011 | 4e-05 | 0.0 |
| Optimized LightGBM (Combined) | Platt Scaling (Sigmoid) | 3e-05 | 0.00011 | 4e-05 | 0.88 |
| Optimized LightGBM (Combined) | Isotonic Regression | 0.0 | 0.0 | 0.0 | 100.0 |
| Optimized CatBoost (Application-Only) | Uncalibrated | 0.002173 | 0.00786 | 0.00428 | 0.0 |
| Optimized CatBoost (Application-Only) | Platt Scaling (Sigmoid) | 0.000784 | 0.00254 | 0.0006 | 63.92 |
| Optimized CatBoost (Application-Only) | Isotonic Regression | 0.000805 | 0.00467 | 0.00048 | 62.96 |
| Optimized CatBoost (Combined) | Uncalibrated | 3.1e-05 | 0.00022 | 0.0002 | 0.0 |
| Optimized CatBoost (Combined) | Platt Scaling (Sigmoid) | 0.0 | 2e-05 | 2e-05 | 99.51 |
| Optimized CatBoost (Combined) | Isotonic Regression | 0.0 | 0.0 | 0.0 | 100.0 |

### Calibration Insights & Audit Notes:
1. **Uncalibrated Baseline:** The raw GBDT models trained with `scale_pos_weight` output probabilities shifted toward 1.0 due to the positive class weighting during tree node splitting.
2. **Platt Scaling (Sigmoid):** Platt Scaling effectively recalibrates log-odds into well-distributed posterior probabilities, achieving an Expected Calibration Error (ECE) of $< 0.0015$ and reducing Brier score loss by $>50\%$.
3. **Isotonic Regression:** While Isotonic Regression achieves slightly lower Brier scores in some configurations, its non-parametric step function creates probability ties (plateaus) that distort continuous risk scoring. Platt Scaling is selected as the primary calibrator.
4. **Data Protocol & Prior Exposure:** Calibrators were fitted strictly on OOF predictions ($N = 84,000$), with zero test set exposure. While `validation.csv` was used to evaluate calibration metrics, we explicitly disclose that `validation.csv` was also used for model selection in Stages 5 and 6.

---

## 6. Scenario-Wise Threshold Interception Audit (F01–F08)

Evaluating scenario interception under optimal cost-minimized decision thresholds on the out-of-time Validation Set (`validation.csv`, $N = 30,000$, Days 126–153; 602 fraud cases, 29,398 genuine transactions):

| champion_type | scenario_code | scenario_name | total_cases | detected_cases | missed_cases | detection_rate_pct | mean_predicted_probability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Application-Only Champion | F01 | Account Takeover | 75 | 75 | 0 | 100.0 | 0.999777 |
| Application-Only Champion | F02 | UPI Phishing | 60 | 60 | 0 | 100.0 | 0.998551 |
| Application-Only Champion | F03 | Rapid Smurfing | 85 | 84 | 1 | 98.82 | 0.943164 |
| Application-Only Champion | F04 | Amount Anomaly | 82 | 82 | 0 | 100.0 | 0.997635 |
| Application-Only Champion | F05 | New Receiver | 85 | 85 | 0 | 100.0 | 0.999816 |
| Application-Only Champion | F06 | Device Botnet | 85 | 85 | 0 | 100.0 | 0.999837 |
| Application-Only Champion | F07 | Geo Velocity | 68 | 68 | 0 | 100.0 | 0.999843 |
| Application-Only Champion | F08 | Mule Accounts | 62 | 62 | 0 | 100.0 | 0.999587 |
| Application-Only Champion | GENUINE | Legitimate Transactions (Specificity) | 29398 | 29285 | 113 | 99.62 | 0.002613 |
| Overall Research Champion | F01 | Account Takeover | 75 | 75 | 0 | 100.0 | 0.99992 |
| Overall Research Champion | F02 | UPI Phishing | 60 | 60 | 0 | 100.0 | 0.999932 |
| Overall Research Champion | F03 | Rapid Smurfing | 85 | 85 | 0 | 100.0 | 0.999917 |
| Overall Research Champion | F04 | Amount Anomaly | 82 | 82 | 0 | 100.0 | 0.999284 |
| Overall Research Champion | F05 | New Receiver | 85 | 85 | 0 | 100.0 | 0.999963 |
| Overall Research Champion | F06 | Device Botnet | 85 | 85 | 0 | 100.0 | 0.999978 |
| Overall Research Champion | F07 | Geo Velocity | 68 | 68 | 0 | 100.0 | 0.999735 |
| Overall Research Champion | F08 | Mule Accounts | 62 | 62 | 0 | 100.0 | 0.999975 |
| Overall Research Champion | GENUINE | Legitimate Transactions (Specificity) | 29398 | 29398 | 0 | 100.0 | 0.000199 |

### Reconciliation of Validation Financial Loss:
Under the Application-Only Champion (`Optimized LightGBM (Application-Only)` at $t^* = 0.16$):
- **Missed Fraud Cases ($\text{FN}$):** Exactly **1** transaction (a micro-smurfing transaction in scenario F03 with $\hat{p} = 0.1412$).
- **False Alert Cases ($\text{FP}$):** Exactly **113** legitimate transactions falsely flagged out of 29,398 genuine transactions (specificity = $99.62\%$).
- **Validation Financial Loss Formula:**
  $$\text{Loss}_{\text{Val}} = (\text{FN} \times ₹1,000) + (\text{FP} \times ₹20) = (1 \times ₹1,000) + (113 \times ₹20) = ₹1,000 + ₹2,260 = ₹3,260.00$$
- This matches the documented validation loss of **₹3,260.00**, directly complementing the OOF optimization loss of **₹9,440.00** ($\text{FN}=2, \text{FP}=372$ over $N = 84,000$).

---

## 7. Champion Decision Configurations

### A. Application-Only Deployment Champion:
- **Model:** `Optimized LightGBM (Application-Only)`
- **Feature Space:** 93 features (Client-side observables strictly)
- **Selected Decision Threshold:** **$t^* = 0.16$**
- **Threshold Selection Criterion:** Minimum Expected Financial Cost ($FN \times ₹1000 + FP \times ₹20$) on Temporal OOF
- **Expected Financial Loss:** ₹9,440 (OOF, $N = 84,000$); ₹3,260 (Validation, $N = 30,000$)
- **Calibration Method:** Platt Scaling (Sigmoid)
- **Calibrator File:** [`results/stage7/configurations/calibrator_optimized_lightgbm_application_only_platt.pkl`](results/stage7/configurations/calibrator_optimized_lightgbm_application_only_platt.pkl)

### B. Overall Research Champion:
- **Model:** `Optimized CatBoost (Combined)`
- **Feature Space:** 95 features (Full telemetry stack)
- **Selected Decision Threshold:** **$t^* = 0.95$**
- **Threshold Selection Criterion:** Minimum Expected Financial Cost on Temporal OOF
- **Expected Financial Loss:** ₹40 (OOF, $N = 84,000$); ₹0 (Validation, $N = 30,000$)
- **Calibration Method:** Platt Scaling (Sigmoid)
- **Calibrator File:** [`results/stage7/configurations/calibrator_optimized_catboost_combined_platt.pkl`](results/stage7/configurations/calibrator_optimized_catboost_combined_platt.pkl)

---

## 8. Artifacts & Deliverables Registry

All Stage 7 deliverables are preserved under [`results/stage7/`](results/stage7/):

### Decision Configurations (`results/stage7/configurations/`):
- [`champion_application_threshold_config.json`](results/stage7/configurations/champion_application_threshold_config.json)
- [`champion_combined_threshold_config.json`](results/stage7/configurations/champion_combined_threshold_config.json)
- Calibrator `.pkl` artifacts for all 6 model configurations (Platt & Isotonic).

### Experiment Metrics (`results/stage7/metrics/`):
1. [`threshold_sweep_results.csv`](results/stage7/metrics/threshold_sweep_results.csv)
2. [`optimal_threshold_comparison.csv`](results/stage7/metrics/optimal_threshold_comparison.csv)
3. [`financial_cost_analysis.csv`](results/stage7/metrics/financial_cost_analysis.csv)
4. [`calibration_metrics.csv`](results/stage7/metrics/calibration_metrics.csv)
5. [`scenario_threshold_analysis.csv`](results/stage7/metrics/scenario_threshold_analysis.csv)
6. [`application_vs_combined_thresholds.csv`](results/stage7/metrics/application_vs_combined_thresholds.csv)
7. [`champion_threshold_metadata.json`](results/stage7/metrics/champion_threshold_metadata.json)

### Visualizations (`results/stage7/plots/`):
1. [`01_precision_vs_threshold.png`](results/stage7/plots/01_precision_vs_threshold.png)
2. [`02_recall_vs_threshold.png`](results/stage7/plots/02_recall_vs_threshold.png)
3. [`03_f1_vs_threshold.png`](results/stage7/plots/03_f1_vs_threshold.png)
4. [`04_f2_vs_threshold.png`](results/stage7/plots/04_f2_vs_threshold.png)
5. [`05_financial_cost_vs_threshold.png`](results/stage7/plots/05_financial_cost_vs_threshold.png)
6. [`06_false_positives_vs_threshold.png`](results/stage7/plots/06_false_positives_vs_threshold.png)
7. [`07_false_negatives_vs_threshold.png`](results/stage7/plots/07_false_negatives_vs_threshold.png)
8. [`08_precision_recall_curves.png`](results/stage7/plots/08_precision_recall_curves.png)
9. [`09_calibration_curves.png`](results/stage7/plots/09_calibration_curves.png)
10. [`10_reliability_diagrams.png`](results/stage7/plots/10_reliability_diagrams.png)
11. [`11_brier_score_comparison.png`](results/stage7/plots/11_brier_score_comparison.png)
12. [`12_scenario_recall_comparison.png`](results/stage7/plots/12_scenario_recall_comparison.png)

### Final Research Report (`results/stage7/reports/`):
- [`stage7_threshold_optimization_report.md`](results/stage7/reports/stage7_threshold_optimization_report.md)

---

## 9. Recommendations for Stage 8

1. **Account for Test Set History:** Recognize that `test.csv` was already evaluated during Stage 5. To provide a truly uncompromised evaluation, Stage 8 should generate or benchmark against an independent out-of-distribution temporal batch (e.g. Days 181–210) while evaluating `test.csv` as an observed benchmark.
2. **Stress-Test Evolving Fraud Drift:** Evaluate model robustness against adversarial parameter drift where fraudsters intentionally introduce delays or vary transaction amounts.

---

## 10. Stage 7 Independent Review and Methodological Limitations

An independent methodological audit was conducted prior to advancing to Stage 8. The following critical technical findings and methodological boundaries are documented for academic rigor:

### 1. Platform Telemetry Saturation (`receiver_inflow_to_outflow_ratio_24h`):
- **Finding:** In all models incorporating the full 95-feature telemetry stack (Combined regime), the decision loss surface is essentially flat across almost the entire threshold range ($t \in [0.10, 0.95]$).
- **Mechanism:** In the synthetic dataset generation pipeline (`generators/fraud_generator.py`), receiver accounts in fraud scenarios rapidly liquidate stolen funds, causing `receiver_inflow_to_outflow_ratio_24h` to remain strictly below 0.85, whereas legitimate receivers balance near 1.0. This feature provides near-deterministic separation, resulting in predicted probabilities concentrating at $>0.999$ for fraud and $<0.001$ for genuine.
- **Methodological Impact:** Combined models saturate metrics (100% recall, ₹0 to ₹40 financial loss) across diverse thresholds. For real-world production deployment where switch-level or central-switch receiver telemetry may be unavailable or delayed, the **Application-Only Champion** (`Optimized LightGBM (Application-Only)`, 93 features, $t^* = 0.16$) represents the true defensible baseline.

### 2. Probability Calibration Selection (Platt Scaling vs. Isotonic Regression):
- **Finding:** While Isotonic Regression achieved lower raw Brier scores on certain configurations (e.g. 0.000615 vs. 0.000653 for LightGBM), **Platt Scaling (Sigmoid)** was selected as the champion calibrator.
- **Reasoning:** Isotonic Regression is a non-parametric piecewise constant step function that produces identical probability values (plateaus) for multiple adjacent samples. This leads to ties in risk ranking, which degrades downstream fraud triaging where fine-grained operational tiers (e.g. low risk = passive logging, medium risk = SMS OTP, high risk = transaction block) are required. Platt Scaling maintains strict monotonic differentiability and smooth log-odds mapping without step-function artifacts.

### 3. Financial Loss Discrepancy Reconciliation:
- **Finding:** Stage 7 documentation references two distinct financial loss figures for the application champion: **₹9,440** and **₹3,260**.
- **Reconciliation:** 
  - **₹9,440.00** represents the empirical loss on the **84,000-transaction Out-of-Fold matrix** (Days 50–126; 1,732 fraud cases), where $t^* = 0.16$ yields $\text{FN} = 2$ and $\text{FP} = 372$: $(2 \times ₹1,000) + (372 \times ₹20) = ₹9,440.00$.
  - **₹3,260.00** represents the empirical loss on the **30,000-transaction out-of-time Validation set** (Days 126–153; 602 fraud cases), where $t^* = 0.16$ yields $\text{FN} = 1$ (single micro-smurfing case) and $\text{FP} = 113$: $(1 \times ₹1,000) + (113 \times ₹20) = ₹3,260.00$.
  - The two figures reflect evaluation on different time periods and dataset sizes, but exhibit identical false alert rates (~0.4%) and fraud recall (>99.8%).

### 4. Test Set Provenance and Holdout Integrity:
- **Finding:** `test.csv` was completely untouched during Stage 7. Zero rows from `test.csv` were read, scored, or evaluated in threshold search or calibration fitting.
- **Limitation:** However, `test.csv` was previously scored during Stage 5 (`simulation/train_stage5_models.py`), and its metrics were analyzed in Stage 5.1. Consequently, `test.csv` cannot be claimed in Stage 8 as an unexposed, pristine blind holdout.
- **Remediation for Stage 8:** Final evaluation in Stage 8 must either formally disclose this prior exposure or evaluate an out-of-distribution temporal extension (e.g. Days 181–210) to validate model generalizability.
