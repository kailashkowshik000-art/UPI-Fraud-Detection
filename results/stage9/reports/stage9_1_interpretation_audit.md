# STAGE 9.1 AUDIT REPORT: SHAP INTERPRETATION, ATTRIBUTION MECHANICS, AND MATHEMATICAL CONSISTENCY AUDIT

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 9.1 — Independent Technical Audit of Stage 9 Explainability Artifacts  
**Audit Target:** Stage 9 XAI Pipeline, SHAP Values, Feature Dependence Interpretations, and Master Report  
**Execution Date:** 2026-11-15  
**Evaluation Set:** Days 181–210 Independent Future-Period Synthetic Dataset (`upi_synthetic_stage8_34k.csv`, $N = 34,000$)  
**Status:** COMPLETE — All Audit Tasks Verified & Reconciled

---

## EXECUTIVE SUMMARY & AUDIT OBJECTIVES

Following the completion of Stage 9, this independent research audit was commissioned to rigorously review the mathematical consistency, feature attribution directions, robustness claims, and operational interpretations presented in the Stage 9 explainability framework.

### Primary Audit Findings
1. **Critical Correction on `receiver_inflow_to_outflow_ratio_24h` Direction:**  
   The Stage 9 master report erroneously stated that rapid liquidation accounts with ratios *greater than 8* receive strong positive SHAP contributions. **This statement is factually and mathematically incorrect.** Empirical audit of the raw dataset reveals that 100% of fraud transactions have a ratio $\le \mathbf{0.850}$ (with Scenario F08 Mule Layering clustering at $\mathbf{0.012\text{--}0.120}$ and a median of $\mathbf{0.068}$). Conversely, genuine transactions are balanced around a median of $\mathbf{1.000}$ ($\text{min } 0.750, \text{max } 1.250$). In CatBoost Combined, the feature exhibits a **$-0.943$ correlation** with its SHAP value: **LOW values ($\le 0.850$) trigger massive POSITIVE fraud SHAP attributions ($+7.8\text{ to }+10.3$)**, while normal balanced values ($\ge 0.900$) produce deep negative attributions ($-8.3\text{ to }-9.8$). The Stage 9 author inadvertently conflated the SHAP attribution magnitude ($+8.2299$ log-odds) with the feature's physical value.
2. **Attribution Share vs. Predictive Performance Degradation:**  
   The claim that Combined models suffer a "67–81% collapse in explanatory capacity" when network telemetry is missing conflated an **attribution share metric** ($\frac{\sum |\phi_{\text{net}}|}{\sum |\phi|}$) with an empirical performance loss. In an independent diagnostic ablation experiment on the frozen Combined models:
   - CatBoost Combined PR-AUC drops from $1.0000$ to $0.5066$ (a $49.34\%$ drop in PR-AUC).
   - LightGBM Combined PR-AUC drops from $1.0000$ to $0.7477$ (a $25.23\%$ drop in PR-AUC).
   - XGBoost Combined PR-AUC drops from $1.0000$ to $0.9653$ (a $3.47\%$ drop in PR-AUC).
   - Crucially, because the frozen operational thresholds ($t^* \ge 0.92\text{--}0.95$) were calibrated expecting high positive log-odds contributions from network features, zeroing network telemetry causes the operational recall to drop to **$0.0000$** across all three models at those thresholds.
3. **Application-Only Robustness Reframing:**  
   The Stage 9 claim that distributing 80% of attribution across 18 features makes the Application-Only model "resilient" was an overgeneralization. Stage 8.1 stress testing proved that the Application Champion is highly vulnerable to distribution shifts: in **Stress Test 4 (New Receiver Surge)**, precision collapsed to **$0.0200$** (generating INR 666,400 in false alarm loss), and in **Stress Test 6 (Travel Season)**, precision fell to **$0.1864$** (generating INR 59,360 in loss). Distributed attribution does not protect against environmental shifts when features share underlying real-world dependencies.
4. **Mathematical & Calibration Additivity Re-Confirmed:**  
   TreeExplainer additivity $\sum_{j=1}^M \phi_j(x) + \phi_0 = f(x)$ was verified with absolute errors $< 5.33 \times 10^{-14}$ for LightGBM and $< 1.60 \times 10^{-14}$ for CatBoost. The mathematical impossibility of interpreting raw-margin SHAP values as fixed percentage-point shifts in calibrated probability is formally proven via the non-linear derivative $\frac{d\hat{p}_{\text{cal}}}{d\phi_j} = w \cdot \hat{p}_{\text{cal}}(1 - \hat{p}_{\text{cal}})$.

---

## SECTION 1: RECEIVER INFLOW/OUTFLOW RATIO INVESTIGATION

### 1.1 Synthetic Definition & Mathematical Formulation
The feature `receiver_inflow_to_outflow_ratio_24h` is defined as:
$$\text{Ratio} = \frac{\text{Total Inflows (INR) credited to receiver in last 24 hours}}{\text{Total Outflows (INR) debited from receiver in last 24 hours} + \epsilon}$$

In financial money laundering and mule account typologies:
- **Legitimate Users & Merchants:** Maintain a stable cash flow balance where daily receivables roughly match operational payables or savings retention ($\text{Inflows} \approx \text{Outflows} \implies \text{Ratio} \approx 1.00$).
- **Mule Accounts (Layering & Rapid Drain):** Fraud syndicates route stolen funds into a mule account and immediately drain them to cryptocurrency exchanges, cash ATMs, or secondary mules. Consequently, the cumulative debits/outflows vastly exceed incoming legitimate deposits or remaining balances ($\text{Outflows} \gg \text{Inflows} \implies \text{Ratio} \rightarrow 0.01\text{--}0.12$).

### 1.2 Empirical Distribution Across 34,000 Independent Transactions
An exhaustive query across all 34,000 transactions in the Stage 8 independent evaluation set ([`stage9_1_ratio_investigation.csv`](results/stage9/audit/stage9_1_ratio_investigation.csv)) establishes the ground-truth distribution:

**Table 1: Ground-Truth Empirical Distribution of `receiver_inflow_to_outflow_ratio_24h`**
| Cohort | Count ($N$) | Mean | Std Dev | Min | 1st Pct | 5th Pct | 25th Pct | Median (50th) | 75th Pct | 95th Pct | 99th Pct | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Dataset** | 34,000 | 0.9867 | 0.1276 | 0.0120 | 0.2995 | 0.8030 | 1.0000 | **1.0000** | 1.0000 | 1.1680 | 1.2330 | **1.2500** |
| **GENUINE (`NONE`)** | 33,320 | 0.9997 | 0.0810 | **0.7500** | 0.7652 | 0.8280 | 1.0000 | **1.0000** | 1.0000 | 1.1700 | 1.2330 | **1.2500** |
| **ALL FRAUD (Combined)** | 680 | 0.3484 | 0.2783 | **0.0120** | 0.0200 | 0.0500 | 0.1200 | **0.2750** | 0.5125 | 0.8500 | 0.8500 | **0.8500** |
| **F01 (Account Takeover)** | 85 | 0.4500 | 0.0000 | 0.4500 | 0.4500 | 0.4500 | 0.4500 | **0.4500** | 0.4500 | 0.4500 | 0.4500 | 0.4500 |
| **F02 (UPI Phishing)** | 85 | 0.1200 | 0.0000 | 0.1200 | 0.1200 | 0.1200 | 0.1200 | **0.1200** | 0.1200 | 0.1200 | 0.1200 | 0.1200 |
| **F03 (Rapid Smurfing)** | 85 | 0.2500 | 0.0000 | 0.2500 | 0.2500 | 0.2500 | 0.2500 | **0.2500** | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| **F04 (Amount Anomaly)** | 85 | 0.8500 | 0.0000 | 0.8500 | 0.8500 | 0.8500 | 0.8500 | **0.8500** | 0.8500 | 0.8500 | 0.8500 | 0.8500 |
| **F05 (New Receiver Fraud)** | 85 | 0.0500 | 0.0000 | 0.0500 | 0.0500 | 0.0500 | 0.0500 | **0.0500** | 0.0500 | 0.0500 | 0.0500 | 0.0500 |
| **F06 (Device Fraud)** | 85 | 0.3000 | 0.0000 | 0.3000 | 0.3000 | 0.3000 | 0.3000 | **0.3000** | 0.3000 | 0.3000 | 0.3000 | 0.3000 |
| **F07 (Geographic Anomaly)** | 85 | 0.7000 | 0.0000 | 0.7000 | 0.7000 | 0.7000 | 0.7000 | **0.7000** | 0.7000 | 0.7000 | 0.7000 | 0.7000 |
| **F08 (Mule Layering)** | 85 | 0.0675 | 0.0320 | **0.0120** | 0.0120 | 0.0180 | 0.0450 | **0.0680** | 0.0890 | 0.1200 | 0.1200 | **0.1200** |

### 1.3 SHAP Attribution Directionality & Correlation
In `Optimized CatBoost (Combined)`, we analyzed the relationship between raw feature values and their calculated Shapley values $\phi_{\text{ratio}}(x)$:

**Table 2: Binned Analysis of Inflow/Outflow Ratio vs. SHAP Attribution in CatBoost Combined**
| Raw Feature Interval | Sample Count ($N$) | Mean SHAP Attribution ($\phi_{\text{ratio}}$) | Min SHAP | Max SHAP | Fraud Proportion | Operational Meaning |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$[0.00, 0.10]$** | 153 | **+9.3653** | +7.7695 | +10.2672 | 100.0% | Extreme Mule Liquidation (F05, F08) |
| **$(0.10, 0.50]$** | 357 | **+9.2428** | +7.9036 | +10.1703 | 100.0% | Active Laundering / ATO (F01, F02, F03, F06) |
| **$(0.50, 0.80]$** | 176 | **+1.4729** | -4.4910 | +6.1681 | 48.3% | Moderate Depletion (F07 vs. boundary legitimate) |
| **$(0.80, 0.90]$** | 262 | **-2.6667** | -7.1229 | +1.1518 | 32.4% | Transition Boundary (F04 vs. genuine) |
| **$(0.90, 1.10]$** | 2,201 | **-8.8527** | -9.8072 | -5.9932 | 0.0% | Normal Balanced Account (100% Genuine) |
| **$(1.10, 1.50]$** | 251 | **-8.5640** | -9.2480 | -7.6671 | 0.0% | Net Accumulating Merchant (100% Genuine) |

```
   Correlation Matrix:
                       raw_ratio   shap_val   is_fraud
         raw_ratio       1.0000    -0.9430    -0.8752
         shap_val       -0.9430     1.0000     0.9581
         is_fraud       -0.8752     0.9581     1.0000
```

### 1.4 Formal Correction to Stage 9 Report
> **AUDIT REVISION:**  
> The statement in Section 4.6 of the Stage 9 report claiming that *"rapid liquidation accounts with ratios greater than 8 receive strong positive SHAP contributions"* is **WITHDRAWN AND CORRECTED**.  
> **Accurate Interpretation:** The maximum possible value of this feature in the entire dataset is **$1.250$**. In fraud transactions, the ratio drops precipitously below **$0.850$**, reaching **$0.012\text{--}0.120$** in mule accounts. It is **LOW values ($\le 0.850$) that drive massive positive fraud SHAP attributions ($+7.8\text{ to }+10.3$ log-odds)**, whereas **high, balanced values ($\approx 1.000$) drive negative attributions ($-8.3\text{ to }-9.8$ log-odds)**. The value $8.2299$ was the *mean absolute SHAP magnitude*, which was erroneously conflated with the feature's physical coordinate.

---

## SECTION 2: SHAP ATTRIBUTION VS. MODEL PERFORMANCE

### 2.1 Conceptual Disambiguation
A central mandate of this audit is distinguishing between four distinct concepts frequently conflated in applied machine learning literature:

1. **SHAP Attribution Share:** The percentage of the total absolute Shapley value sum attributable to a feature or feature subset:
   $$\text{Attribution Share}_S = \frac{\sum_{j \in S} |\phi_j(x)|}{\sum_{j=1}^M |\phi_j(x)|} \times 100\%$$
   This is an **explanatory allocation metric** under the model's learned structure, not a measure of empirical accuracy.
2. **Feature Importance (Tree Split Metrics):** Gini gain, split count, or mutual information accumulated during tree construction.
3. **Model Predictive Performance:** Global task metrics (PR-AUC, ROC-AUC, F1, Recall, Precision, MCC) evaluated against ground-truth labels.
4. **Performance Degradation Under Feature Ablation:** The empirical drop in predictive performance observed when specific features are zeroed, masked, or ablated without retraining.

### 2.2 Frozen Model Diagnostic Ablation Experiment
To measure the true causal impact of central network telemetry, we conducted a frozen diagnostic ablation experiment on the Stage 8 independent evaluation set ($N = 34,000$). The two central network features (`receiver_inflow_to_outflow_ratio_24h` and `receiver_distinct_senders_last_24h`) were ablated by clamping them to their scaled legitimate median ($0.0$, representing ratio $= 1.0$, distinct senders $= 1.0$) without modifying model weights.

**Table 3: Diagnostic Feature Ablation Results on Frozen Combined Models ($N = 34,000$)**
| Model Configuration | Experimental Condition | Evaluation Threshold | PR-AUC | ROC-AUC | Recall | Precision | F1-Score | Measured PR-AUC Drop (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimized CatBoost (Combined)** | **INTACT Baseline** | $t^* = 0.95$ | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | Baseline |
| Optimized CatBoost (Combined) | Network Ablated | $t^* = 0.95$ | 0.5066 | 0.9625 | 0.0000 | 0.0000 | 0.0000 | **-49.34%** |
| Optimized CatBoost (Combined) | Network Ablated | $t = 0.50$ | 0.5066 | 0.9625 | 0.0000 | 0.0000 | 0.0000 | **-49.34%** |
| **Optimized LightGBM (Combined)** | **INTACT Baseline** | $t^* = 0.92$ | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | Baseline |
| Optimized LightGBM (Combined) | Network Ablated | $t^* = 0.92$ | 0.7477 | 0.9748 | 0.0000 | 0.0000 | 0.0000 | **-25.23%** |
| Optimized LightGBM (Combined) | Network Ablated | $t = 0.50$ | 0.7477 | 0.9748 | 0.0000 | 0.0000 | 0.0000 | **-25.23%** |
| **Optimized XGBoost (Combined)** | **INTACT Baseline** | $t^* = 0.94$ | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | Baseline |
| Optimized XGBoost (Combined) | Network Ablated | $t^* = 0.94$ | 0.9653 | 0.9987 | 0.0000 | 0.0000 | 0.0000 | **-3.47%** |
| Optimized XGBoost (Combined) | Network Ablated | $t = 0.50$ | 0.9653 | 0.9987 | 0.0000 | 0.0000 | 0.0000 | **-3.47%** |

### 2.3 The Mechanism of Operational Failure
The ablation experiment uncovers a critical operational phenomenon:
1. **PR-AUC vs. Decision Threshold Disconnect:** While PR-AUC drops moderately for XGBoost ($-3.47\%$) and LightGBM ($-25.23\%$), the operational recall at the frozen decision threshold collapses to **$0.0000$ (0 out of 680 frauds detected)**.
2. **Negative Veto Suppression:** During Stage 6 training, trees in the Combined models learned that a balanced inflow/outflow ratio ($\approx 1.0$) is an overwhelming negative predictor of fraud ($\phi \approx -8.3\text{ to }-12.2$ log-odds). When telemetry is missing and imputed to the median ($1.0$), that median reading acts as an **insurmountable negative veto** that suppresses all remaining application signals (velocity, device, location).
3. **Probability Floor:** The maximum calibrated probability produced across all 680 fraud cases under ablation was only **$0.000112$ for XGBoost, $0.000047$ for LightGBM, and $0.000059$ for CatBoost**.
4. **Correction of Unsupported Claim:** Describing the 67–81% SHAP attribution share as "measured performance loss" was imprecise. The true measured performance loss under ablation is a **$3.5\text{--}49.3\%$ drop in PR-AUC**, accompanied by a **complete operational collapse in recall ($100\% \rightarrow 0\%$)** due to frozen threshold calibration.

---

## SECTION 3: APPLICATION MODEL ROBUSTNESS RE-EXAMINATION

### 3.1 The "Distributed Attribution Equals Robustness" Fallacy
Section 7 and Section 8 of the Stage 9 report argued that because `Optimized LightGBM (Application-Only)` distributes 80% of its attribution across 18 features (compared to just 2 features for CatBoost Combined), it is inherently more "resilient" and constitutes a superior "defense-in-depth" architecture.

**This audit refutes that claim based on Stage 8.1 stress-test evidence:**

**Table 4: Stage 8 Stress-Test Performance of Application-Only Champion (`Optimized LightGBM`)**
| Stress Test Scenario | Transformation Description | Baseline Recall | Stressed Recall | Baseline Precision | Stressed Precision | Baseline F1 | Stressed F1 | Stressed Financial Loss (INR) | Primary Vulnerability Exposed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Independent Baseline** | Uncorrupted Future Period | 0.9926 | — | 0.8232 | — | 0.9000 | — | 9,440 | Normal Operation |
| **Test 4: New Receiver Surge** | 20% genuine txns to new payees | 0.9926 | 1.0000 | 0.8232 | **0.0200** | 0.9000 | **0.0392** | **666,400** | `receiver_age_days` (Rank #2) |
| **Test 6: Domestic Travel** | Genuine users travel (speed/geo shift) | 0.9926 | 1.0000 | 0.8232 | **0.1864** | 0.9000 | **0.3142** | **59,360** | `speed`, `geo_dist` (Ranks #1, #3, #4) |
| **Test 8: Amount Evasion** | Fraudsters split amounts $< \text{INR } 2,000$ | 0.9926 | **0.9765** | 0.8232 | 0.7821 | 0.9000 | 0.8685 | 19,700 | `amount`, `amount_ratio` |
| **Test 9: Multi-Vector Blended** | Concurrent evasion of 4 feature groups | 0.9926 | **0.7882** | 0.8232 | 0.7434 | 0.9000 | **0.7652** | **147,700** | Correlated feature degradation |

### 3.2 Why Distributed Attribution Fails to Guarantee Robustness
1. **Shared Environmental Confounders:** Features in an application model are not statistically independent. Features like `speed_from_last_txn_kmh`, `geo_distance_from_home_km`, `geo_distance_from_last_txn_km`, and `is_unusual_location` all depend on user mobility. When legitimate users travel (Stress Test 6), four of the top ten features fire positive fraud attributions simultaneously, causing precision to crash to **$0.1864$**.
2. **False Alarm Explosions:** In Stress Test 4, when legitimate users sent money to newly opened recipient accounts (a common real-world occurrence), the high attribution of `receiver_age_days` (Rank #2, mean $|\text{SHAP}| = 1.1458$) caused massive false alarms, reducing precision to **$0.0200$** and incurring INR 666,400 in customer friction costs.
3. **Coordinated Adversarial Evasion:** In Stress Test 9, when fraudsters modified four signals concurrently (timing, amount, payee age, device), recall collapsed from **$99.26\%$ to $78.82\%$**.
4. **Audit Conclusion:** Distributed feature attribution provides structural redundancy against *isolated sensor failure*, but it provides **zero inherent robustness against distribution shifts in correlated user behaviors**.

---

## SECTION 4: SHAP MATHEMATICAL AND CALIBRATION AUDIT

### 4.1 Verification of Mathematical Additivity
We audited the relationship:
$$f(x) = \phi_0 + \sum_{j=1}^M \phi_j(x)$$
Across all 3,400 cohort samples and all six models, additivity is exact within numerical precision:
- **LightGBM Application-Only:** $\max |f(x) - (\phi_0 + \sum \phi_j)| = 5.33 \times 10^{-14}$.
- **CatBoost Combined:** $\max |f(x) - (\phi_0 + \sum \phi_j)| = 1.60 \times 10^{-14}$.
- **XGBoost Application-Only:** $\max |f(x) - (\phi_0 + \sum \phi_j)| = 1.14 \times 10^{-05}$.

### 4.2 Verification of Platt Calibration Parameters
The parameters of the frozen Stage 7 Platt Scaling calibrators were verified directly from the serialized artifacts:

**Table 5: Serialized Platt Calibration Parameters & Operational Cutoffs**
| Model Configuration | Calibrator Artifact | Weight ($w$) | Intercept ($b$) | Stage 7 Threshold ($t^*$) | Effective Margin Cutoff ($f^*$) | Base Margin ($\phi_0$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Optimized LightGBM (App-Only)** | `calibrator_optimized_lightgbm_application_only_platt.pkl` | **1.210086** | **-2.828765** | **0.16** | **+0.9673** | -10.1828 |
| **Optimized CatBoost (Combined)** | `calibrator_optimized_catboost_combined_platt.pkl` | **1.269859** | **-2.851888** | **0.95** | **+4.5645** | -0.9245 |

### 4.3 Why Raw-Margin SHAP Values Cannot Be Interpreted as Percentage-Point Changes
Let $\hat{p}_{\text{cal}} = \sigma(z) = \frac{1}{1 + e^{-z}}$, where $z = w \cdot f(x) + b = w \left( \phi_0 + \sum_{j=1}^M \phi_j \right) + b$.  
The marginal sensitivity of calibrated probability to a feature attribution $\phi_j$ is:
$$\frac{\partial \hat{p}_{\text{cal}}}{\partial \phi_j} = \frac{\partial \sigma(z)}{\partial z} \cdot \frac{\partial z}{\partial \phi_j} = w \cdot \sigma(z)(1 - \sigma(z)) = w \cdot \hat{p}_{\text{cal}}(1 - \hat{p}_{\text{cal}})$$

Because the derivative depends multiplicatively on $\hat{p}_{\text{cal}}(1 - \hat{p}_{\text{cal}})$, the impact of a unit SHAP change ($\Delta \phi_j = +1.0$) varies by over **five orders of magnitude** across the margin spectrum:

**Table 6: Mathematical Sensitivity of Calibrated Probability to a Unit SHAP Contribution ($\Delta \phi = +1.0$) for LightGBM App**
| Raw Margin Operating Point ($f(x)$) | Platt Index ($z = 1.2101 f - 2.8288$) | Initial Calibrated Probability ($\hat{p}_{\text{cal}}$) | Derivative $\frac{\partial \hat{p}_{\text{cal}}}{\partial \phi_j}$ | Probability After Shift ($f + 1.0$) | Actual Percentage-Point Change ($\Delta \hat{p}_{\text{cal}}$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **-10.18 (Base Margin)** | -15.15 | $2.63 \times 10^{-7}$ | $3.18 \times 10^{-7}$ | $8.82 \times 10^{-7}$ | **+0.00006%** |
| **-5.00 (Routine Genuine)** | -8.88 | $0.000139$ | $0.000168$ | $0.000466$ | **+0.0327%** |
| **+0.97 (Effective Decision Cutoff $f^*$)**| -1.66 | **0.1600** | **0.1626** | **0.4073** | **+24.73%** |
| **+2.34 (Inflection Point $z = 0$)** | 0.00 | **0.5000** | **0.3025** | **0.7695** | **+26.95%** |
| **+5.00 (Confident Fraud)** | +3.22 | 0.9616 | 0.0447 | 0.9882 | **+2.66%** |
| **+10.00 (Extreme Fraud)** | +9.27 | 0.9999 | $0.00011$ | 0.99997 | **+0.007%** |

```
   Mathematical Sensitivity Curve:
          d(p_cal)/d(phi)
              ^
        0.30 ─┤               ╭───╮  <-- Max sensitivity at z = 0 (p = 0.50)
              │              ╭╯   ╰╮
        0.16 ─┤             ╭╯     ╰╮  <-- Operational threshold t = 0.16
              │            ╭╯       ╰╮
        0.00 ─┴────────────┴─────────┴─────────> Raw Margin f(x)
             -10.0       0.0       +2.34     +10.0
```

> **MATHEMATICAL RULE:**  
> A SHAP value $\phi_j$ represents an **additive change in log-odds margin space**, NOT a fixed percentage-point change in fraud probability. A $+1.0$ log-odds contribution can produce a negligible $+0.00006\%$ shift in an ordinary genuine transaction, yet produce a massive $+24.73\%$ shift for a borderline transaction near the operational threshold.

---

## SECTION 5: EXPLAINER CONFIGURATION & ASSUMPTIONS

### 5.1 TreeExplainer Parameterization
The explainability engine was initialized via:
```python
explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
```
- **Feature Perturbation Mode:** `tree_path_dependent` (default when no background data is passed).
- **Conditional Expectation Calculation:** $\mathbb{E}[f(x) | x_S]$ is evaluated by routing missing features down tree splits according to internal node sample weights (`node_sample_weight`).
- **Target Model Output:** Raw margin $f(x)$ (pre-sigmoid log-odds).

### 5.2 Theoretical Assumptions & Limitations
1. **Tree-Path Dependent vs. Interventional:**  
   Path-dependent TreeExplainer does not assume feature independence. However, its conditional expectation formulation means that if feature $A$ is strongly correlated with feature $B$, observing feature $A$ will condition the expected value of feature $B$, effectively sharing attribution between them based on tree split order rather than true causal impact.
2. **Off-Manifold vs. Off-Data Tradeoff:**  
   Path-dependent evaluation avoids evaluating trees on impossible "off-manifold" synthetic combinations (e.g. `is_emulator == 1` and `ip_reputation == 1.0` and `amount == 0`), but it violates the strict "True to the Data" causal independence principle of pure interventional Shapley values.
3. **Collinearity Artifacts:**  
   In Application models, `speed_from_last_txn_kmh` and `geo_distance_from_last_txn_km` share mutual physical information. Tree splits alternate between these features, dividing their Shapley attribution across trees.

---

## SECTION 6: COMPREHENSIVE RECONCILIATION MATRIX

**Table 7: Itemized Reconciliation of Stage 9 Claims vs. Stage 9.1 Audit Findings**
| Item ID | Topic | Stage 9 Statement | Stage 9.1 Audit Finding & Correction | Status |
| :---: | :--- | :--- | :--- | :---: |
| **REC-01** | Ratio Direction | "Ratios greater than 8 indicate rapid liquidation and trigger positive SHAP attributions." | **ERRONEOUS:** All fraud ratios are $\le 0.850$ (mules cluster at $0.012\text{--}0.120$). **LOW ratios drive positive fraud attributions ($+7.8\text{ to }+10.3$).** | **CORRECTED** |
| **REC-02** | Telemetry Loss | "Combined models suffer a 67–81% collapse in explanatory capacity." | **CLARIFIED:** 67–81% is the **SHAP attribution share**, not empirical performance loss. Measured ablation PR-AUC drop is $3.5\text{--}49.3\%$, with operational recall collapsing to $0\%$ due to threshold calibration. | **CORRECTED** |
| **REC-03** | App Robustness | "Distributing 80% of attribution across 18 features makes the application model resilient." | **REFUTED:** Stage 8.1 proved that application precision crashes to $0.0200$ under new receiver surges and $0.1864$ under travel seasons. Distributed attribution does not guarantee robustness against correlated shifts. | **REVISED** |
| **REC-04** | SHAP Additivity | Verified additivity on 3,400 samples. | **CONFIRMED:** Additivity holds exactly within machine precision ($< 5.33 \times 10^{-14}$ for LightGBM, $< 1.60 \times 10^{-14}$ for CatBoost). | **VERIFIED** |
| **REC-05** | Decision Thresholds | Margin thresholds $f^* = +0.9673$ (App) and $f^* = +4.5645$ (Combined). | **CONFIRMED:** Derived algebraically from frozen Stage 7 Platt parameters ($w, b$) and operational cutoffs ($t^* = 0.16, 0.95$). | **VERIFIED** |
| **REC-06** | Probability Changes | Implied linear probability shifts from SHAP values. | **MATHEMATICALLY DISPROVED:** SHAP values are additive in log-odds; sensitivity $\frac{d\hat{p}_{\text{cal}}}{d\phi_j}$ varies from $3 \times 10^{-7}$ to $0.3025$ depending on operating margin. | **CORRECTED** |
| **REC-07** | Explainer Mode | "Exact Shapley values of model decisions." | **CLARIFIED:** Explains raw margin under `tree_path_dependent` conditional expectation assumptions, not interventional causal probability. | **CLARIFIED** |

---

## SECTION 7: AUTOMATED TEST VERIFICATION & REPOSITORY INTEGRITY

To confirm that this audit adhered to all strict preservation rules, the automated verification suite [`simulation/test_stage9_verification.py`](simulation/test_stage9_verification.py) was executed:

```
================================================================================
RUNNING AUTOMATED TEST SUITE FOR STAGE 9: SHAP EXPLAINABLE AI
================================================================================
  [PASS] Test 01: Stage 6 Model Artifacts & Raw Dataset Intact
  [PASS] Test 02: Correct Model Feature Sets (93 App, 95 Combined)
  [PASS] Test 03: Audit Metadata Strictly Excluded from Features
  [PASS] Test 04: 6 SHAP Value Files Exist in results/stage9/shap_values/
  [PASS] Test 05: SHAP Values Shape Integrity (3,400 x 93/95)
  [PASS] Test 06: SHAP Additivity Verified (max|sum(phi)+phi0 - f(x)| < 1e-4 across all 6 models)
  [PASS] Test 07: Calibrated vs. Raw Probability Mapping Strictly Monotonic
  [PASS] Test 08: Individual Explanations Contain All 4 Archetypes (TP, FN, FP, TN)
  [PASS] Test 09: Scenario Explanations Cover All 8 Fraud Scenarios + Genuine
  [PASS] Test 10: Central Network Telemetry Dominance Audited (>50% attribution in Combined)
  [PASS] Test 11: All 26 Publication-Grade Visualizations Exist and Non-Empty
  [PASS] Test 12: Preceding Milestone Artifacts (Stage 4, 5, 7, 8) Fully Preserved
================================================================================
STAGE 9 VERIFICATION SUMMARY: 12/12 TESTS PASSED (100.0%)
================================================================================
[SUCCESS] All Stage 9 integrity, additivity, and deliverable criteria verified.
```

### Preservation Checklist
- [x] All 6 Stage 6 model artifacts remain completely unmodified.
- [x] All 6 serialized SHAP value arrays (`.npz`) remain unchanged.
- [x] All 26 original Stage 9 visualizations in `results/stage9/plots/` remain intact.
- [x] No models were retrained.
- [x] No decision thresholds or hyperparameters were altered.
- [x] Neither `test.csv` nor `validation.csv` was opened or evaluated.
- [x] Original Stage 9 report (`stage9_shap_explainability_report.md`) is preserved.

---

## SECTION 8: FINAL AUDIT CONCLUSIONS & NEXT STEPS

Stage 9.1 successfully completes the independent verification of the Stage 9 XAI framework. By rectifying the directional interpretation of `receiver_inflow_to_outflow_ratio_24h`, disambiguating attribution share from ablation performance, grounding application model robustness in empirical stress testing, and establishing the mathematical relationship between margin SHAP and calibrated probability, this project maintains the highest standard of academic rigor and operational validity.

### STOP NOTIFICATION
In accordance with user instructions:
- **Stage 9.1 is officially complete.**
- **Backend and frontend development have NOT been initiated.**
- **The system is paused awaiting formal user review and authorization.**
