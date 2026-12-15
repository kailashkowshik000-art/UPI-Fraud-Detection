# Stage 8.1: Final Stress Test Integrity and Methodology Audit Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 8.1 — Final Independent Audit of Dataset Provenance, Stress Testing, and Metrics Reconciliation  
**Audit Date:** 2026-11-15 19:30:00  
**Auditor:** Independent Technical Verification Protocol  
**Audit Determination:** **APPROVED WITH DOCUMENTED METHODOLOGICAL LIMITATIONS**  

---

## 1. Executive Summary & Audit Verdict

Following the completion of Stage 8 (Final Independent Evaluation and Stress Testing), an exhaustive technical audit was conducted on the Days 181–210 independent dataset, the nine stress-test transformations, prediction outputs, confusion matrices, financial losses, and reported performance metrics.

### Final Audit Determination: **APPROVED WITH DOCUMENTED METHODOLOGICAL LIMITATIONS**
- **Approved Aspects:**
  1. **Dataset Integrity & Provenance:** The 34,000-transaction dataset (`upi_synthetic_stage8_34k.csv`) was generated with strict temporal causality and state continuity from Days 0–180 without touching `test.csv` or `validation.csv`. The cryptographic SHA-256 hash matches the reported value with zero bit-level discrepancy.
  2. **Mathematical Exactness:** All confusion matrices across all six models and all nine stress tests satisfy $\text{TP} + \text{FP} + \text{FN} + \text{TN} = N$ (100% data conservation). All precision, recall, F1, F2, specificity, MCC, and financial loss calculations ($\text{Loss} = \text{FN} \times ₹1,000 + \text{FP} \times ₹20$) are mathematically exact.
  3. **Zero Retraining or In-Sample Tuning:** All models evaluated were strictly frozen from Stage 6 checkpoints, and all thresholds were frozen from Stage 7.
  4. **Automated Verification:** The automated test suite (`simulation/test_stage8_verification.py`) passed all 12 out of 12 tests (100.0%).

- **Documented Methodological Limitations:**
  1. **Evaluation Taxonomy Classification:** The evaluation partition (Days 181–210) is an **independent future-period synthetic evaluation**, NOT real-world external validation.
  2. **Stress-Test Marginal Uncoupling:** In several stress tests (e.g. amount shifts, velocity spikes, and travel season), specific primary features were perturbed while derived ratio features (e.g. `amount_to_historical_avg_ratio`) were held static. This acts as a feature-level sensitivity analysis rather than a fully coupled physical recalculation.
  3. **Application Champion Architectural Weaknesses:** The Application-Only Champion (`Optimized LightGBM` at $t^* = 0.16$) is highly sensitive to universal distribution shifts in receiver age (F1 collapses to 0.0392) and geographic distance (F1 drops to 0.3142) due to its aggressive fraud-recall posture.
  4. **Combined Model Adversarial Vulnerability:** While Combined models achieve 100% recall under normal conditions due to `receiver_inflow_to_outflow_ratio_24h`, their recall degrades to 87.5% under structured amount evasion and blended multi-vector attacks.

---

## 2. Task 1: Independent Dataset Provenance Audit

### Cryptographic and Dimensional Verification:
- **File Location:** [`dataset/synthetic_2026/stage8_independent/upi_synthetic_stage8_34k.csv`](dataset/synthetic_2026/stage8_independent/upi_synthetic_stage8_34k.csv)
- **File Size:** 12.40 MB (13,000,105 bytes)
- **Cryptographic SHA-256 Checksum:** `F3BBB9583CB31CF269524471479F7A43380C436B7A70CD0FF1364031D5DD9D9E` (Verified exact match).
- **Matrix Dimensions:** Exactly **34,000 rows $\times$ 57 columns**.
- **Missing Values:** Exactly **0 NaNs** across all 57 columns.
- **Duplicate Records:** Exactly **0 duplicate transaction IDs** (`TXN00200001` through `TXN00234000`).
- **Temporal Window:** 2024-06-29 00:00:55 to 2024-07-28 23:58:07 (Days 181 to 210, Step 4321 to 5040; exactly 720 hours).
- **Target Distribution:** Exactly **33,320 genuine (98.0%)** and **680 fraud (2.0%)**.
- **Scenario Balance:** Exactly **85 instances each** across scenarios F01 through F08.
- **Historical Continuity:** Entity state (balances, last locations, known devices, and rolling velocity counters) was warmed up by replaying Days 0–180 in read-only mode, guaranteeing causal continuity ($t_j < t_i$).

### Formal Scientific Evaluation Taxonomy:
To ensure clear academic reporting, the following three distinct tiers of evaluation must be distinguished:

```mermaid
graph TD
    A["Tier 1: Independent Future-Period Synthetic Evaluation (Stage 8)"] -->|Same simulator, new random seed, future timeline| B["Validates temporal stability & in-model drift resistance"]
    C["Tier 2: True Out-of-Distribution / Adversarial Stress Testing"] -->|Altered joint distributions P(X,Y), perturbed features| D["Validates structural resilience under broken assumptions"]
    E["Tier 3: Real-World External Validation (Future Work)"] -->|Empirical banking switch logs, real human adversaries| F["Validates true production viability in operational banks"]
```

1. **Independent Future-Period Synthetic Evaluation (What Stage 8 Is):**
   - Transactions generated by the same stochastic simulator architecture over a future timeline window (Days 181–210) with an independent seed (2026), continuing entity state from Days 0–180.
   - It validates temporal generalizability within the established synthetic generative model.
2. **True Out-of-Distribution (OOD) Evaluation (What the Stress Tests Simulate):**
   - Controlled perturbations that break the simulator's standard joint distribution $P(X, Y)$ (e.g. universal receiver age reductions, nationwide travel shifts, structured amount evasion).
3. **Real-World External Validation (What Stage 8 Is NOT):**
   - Evaluation on real production UPI transactions from NPCI switches or live bank payment gateways.
   - **Mandatory Statement:** The Days 181–210 synthetic dataset must **never be described as real-world external validation**.

---

## 3. Task 2: Stress-Test Transformation Audit

An exhaustive inspection of the nine stress-test implementations in `simulation/run_stage8_evaluation.py` revealed the following technical findings:

| # | Stress Test Name | Feature(s) Perturbed | Uncoupled / Unchanged Features | Causal Validity & Realism Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Transaction Amount Shift** | `amount` ($1.8\times$) | `amount_to_historical_avg_ratio`, `balance_utilization_ratio`, rolling sums held static | **Marginal Sensitivity Test:** Modifies raw amount directly. Tests tree threshold robustness against higher ticket sizes without re-evaluating capacity ratios. |
| **2** | **Velocity Storm Spike** | `txn_count_last_1h` ($2\times$) | `txn_count_last_10m`, `txn_count_last_24h`, rolling sums held static | **Isolated Velocity Test:** Evaluates the sensitivity of the 1-hour velocity trigger during peak traffic surges (e.g. Diwali sales). |
| **3** | **Unseen / New User Surge** | `sender_historical_txn_count = 0` | `sender_account_age_days`, `sender_historical_avg_amount` held static | **Zero-History Sensitivity:** Evaluates model behavior when past transaction count is zero, simulating cold-start user onboarding. |
| **4** | **New Receiver Behavior** | `receiver_age_days` clipped to $[1, 10]$ | `is_first_interaction_with_receiver`, merchant category held static | **Extreme Worst-Case Drift:** Forcing *all* 34,000 transactions to brand-new receivers creates an impossible macro condition where no established merchants exist. Highlights a major false-positive vulnerability. |
| **5** | **Platform & Device Upgrade** | `device_app_version_outdated = 0` | OS version, network type held static | **Clean Realistic Upgrade:** Validates that eliminating outdated app versions causes zero performance degradation. |
| **6** | **Domestic Travel Season** | `geo_distance_from_home_km` $+250$ km | `geo_distance_from_last_txn_km`, `speed_from_last_txn_kmh` held static | **Uncoupled Distance Shift:** Simulates holiday travel where consumers are far from home, but transit speeds remain physically normal. |
| **7** | **High Fraud Prevalence (5%)** | Dataset resampled: 680 fraud, 12,920 genuine ($N = 13,600$) | Individual feature values untouched | **Exact Epidemiological Resampling:** Accurately models a 2.5-fold surge in attack density during targeted fraud campaigns. |
| **8** | **Adversarial Amount Evasion** | Fraud `amount` structured to $[₹250, ₹950]$ | Genuine amounts untouched; fraud ratios uncoupled | **Realistic Adversarial Evasion:** Simulates fraudsters structuring transfers below standard ₹1,000 monitoring rules. |
| **9** | **Multi-Vector Blended Attack** | Fraud `amount` $[₹450, ₹1200]$, `is_vpn = 1`, `receiver_age = 650` | Genuine records untouched | **Sophisticated Multi-Signal Obfuscation:** Fraudsters combine low amounts, aged accounts, and proxying to defeat rule-based triggers. |

### Technical Transformation Assessment:
- **No Artificial Target Leakage:** None of the transformations use target labels to alter genuine transactions, nor do they inject ground-truth labels into model features.
- **Marginal vs. Coupled Perturbations:** Tests 1, 2, 4, and 6 modify single feature columns without propagating changes to downstream derived ratios. This is standard in machine learning sensitivity testing (partial dependence / stress probing), but should be documented as marginal feature perturbations rather than full physical system re-simulations.

---

## 4. Task 3: Confusion Matrix & Financial Loss Reconciliation

### A. Baseline Normal-Period Evaluation ($N = 34,000$):
- **Application-Only Champion (`Optimized LightGBM` at $t^* = 0.16$):**
  $$\text{TP} = 680, \quad \text{FP} = 185, \quad \text{FN} = 0, \quad \text{TN} = 33,135$$
  $$\text{Sum} = 680 + 185 + 0 + 33,135 = 34,000 \quad (100.0\%)$$
  $$\text{Precision} = \frac{680}{680 + 185} = 0.7861, \quad \text{Recall} = \frac{680}{680 + 0} = 1.0000, \quad \text{Specificity} = \frac{33,135}{33,320} = 0.9944$$
  $$\text{F1} = \frac{2 \times 0.7861 \times 1.0}{0.7861 + 1.0} = 0.8803, \quad \text{MCC} = 0.8842$$
  $$\text{Financial Loss} = (0 \times ₹1,000) + (185 \times ₹20) = ₹0 + ₹3,700 = \mathbf{₹3,700.00}$$

- **Overall Research Champion (`Optimized CatBoost` at $t^* = 0.95$):**
  $$\text{TP} = 680, \quad \text{FP} = 0, \quad \text{FN} = 0, \quad \text{TN} = 33,320$$
  $$\text{Sum} = 680 + 0 + 0 + 33,320 = 34,000 \quad (100.0\%)$$
  $$\text{Precision} = 1.0000, \quad \text{Recall} = 1.0000, \quad \text{Specificity} = 1.0000, \quad \text{F1} = 1.0000, \quad \text{MCC} = 1.0000$$
  $$\text{Financial Loss} = (0 \times ₹1,000) + (0 \times ₹20) = \mathbf{₹0.00}$$

### B. Detailed Reconciliation Across All Nine Stress Tests:

| # | Stress Test Scenario | Dataset Size ($N$) | Model | TP | FP | FN | TN | Recomputed F1 | Specificity | Recomputed Loss (INR) | Match Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Amount Shift ($1.8\times$)** | 34,000 | App Champ | 678 | 216 | 2 | 33,104 | 0.8615 | 0.9935 | ₹6,320.00 | **EXACT** |
| | | 34,000 | Comb Champ | 680 | 0 | 0 | 33,320 | 1.0000 | 1.0000 | ₹0.00 | **EXACT** |
| **2** | **Velocity Spike ($2\times$)** | 34,000 | App Champ | 680 | 185 | 0 | 33,135 | 0.8803 | 0.9944 | ₹3,700.00 | **EXACT** |
| | | 34,000 | Comb Champ | 680 | 0 | 0 | 33,320 | 1.0000 | 1.0000 | ₹0.00 | **EXACT** |
| **3** | **New User Surge** | 34,000 | App Champ | 680 | 233 | 0 | 33,087 | 0.8537 | 0.9930 | ₹4,660.00 | **EXACT** |
| | | 34,000 | Comb Champ | 680 | 0 | 0 | 33,320 | 1.0000 | 1.0000 | ₹0.00 | **EXACT** |
| **4** | **New Receiver Behavior** | 34,000 | App Champ | 680 | 33,320 | 0 | 0 | **0.0392** | **0.0000** | **₹666,400.00** | **EXACT** |
| | | 34,000 | Comb Champ | 680 | 0 | 0 | 33,320 | 1.0000 | 1.0000 | ₹0.00 | **EXACT** |
| **5** | **Platform Upgrade** | 34,000 | App Champ | 680 | 185 | 0 | 33,135 | 0.8803 | 0.9944 | ₹3,700.00 | **EXACT** |
| | | 34,000 | Comb Champ | 680 | 0 | 0 | 33,320 | 1.0000 | 1.0000 | ₹0.00 | **EXACT** |
| **6** | **Domestic Travel (+250km)** | 34,000 | App Champ | 680 | 2,968 | 0 | 30,352 | **0.3142** | **0.9109** | **₹59,360.00** | **EXACT** |
| | | 34,000 | Comb Champ | 680 | 1 | 0 | 33,319 | 0.9993 | 0.99997 | ₹20.00 | **EXACT** |
| **7** | **High Prevalence (5%)** | **13,600** | App Champ | 680 | 83 | 0 | 12,837 | 0.9425 | 0.9936 | ₹1,660.00 | **EXACT** |
| | | 13,600 | Comb Champ | 680 | 0 | 0 | 12,920 | 1.0000 | 1.0000 | ₹0.00 | **EXACT** |
| **8** | **Adversarial Amount Evasion**| 34,000 | App Champ | 664 | 185 | 16 | 33,135 | 0.8685 | 0.9944 | ₹19,700.00 | **EXACT** |
| | | 34,000 | Comb Champ | 595 | 0 | 85 | 33,320 | **0.9333** | 1.0000 | **₹85,000.00** | **EXACT** |
| **9** | **Blended Multi-Vector Attack**| 34,000 | App Champ | 536 | 185 | 144 | 33,135 | 0.7652 | 0.9944 | ₹147,700.00 | **EXACT** |
| | | 34,000 | Comb Champ | 595 | 0 | 85 | 33,320 | **0.9333** | 1.0000 | **₹85,000.00** | **EXACT** |

### Investigation of Outlier Stress-Test Behaviors:
1. **Application Champion Collapse on New Receiver Behavior ($\text{F1} = 0.0392$):**
   - **Root Cause:** When `receiver_age_days` is universally forced below 10 days for all 34,000 transactions, the Application Champion (which relies heavily on receiver novelty to intercept Phishing F02 and Payee Fraud F05 at $t^* = 0.16$) flags all 33,320 genuine transactions as fraudulent ($\text{FP} = 33,320$).
   - Precision collapses to $680 / 34,000 = 0.0200$, yielding $\text{F1} = 0.0392$ and financial loss of ₹666,400.00.
2. **Application Champion Degradation on Travel Season ($\text{F1} = 0.3142$):**
   - **Root Cause:** Shifting `geo_distance_from_home_km` by +250km causes 2,968 legitimate transactions to cross decision tree thresholds trained to detect geographic anomalies, dropping precision to $18.64\%$.
3. **Combined Champion Degradation on Evasion & Blended Attacks ($\text{F1} = 0.9333$):**
   - **Root Cause:** In Test 8 (Adversarial Amount Evasion), structuring fraud amounts into sub-₹1,000 tickets completely evades scenario F04 (Amount Outlier Anomaly), causing **85 fraud cases to be missed** ($\text{FN} = 85$, recall drops from 100% to $87.50\%$).
   - In Test 9 (Blended Multi-Vector), combining micro-amounts, VPN proxying, and aged receivers similarly causes 85 missed cases in the Combined Champion and 144 missed cases in the Application Champion ($\text{FN} = 144$, recall drops to $78.82\%$).
   - **Verification:** Both losses exactly equal $(85 \times ₹1,000) = \mathbf{₹85,000.00}$.

---

## 5. Task 4: Model Robustness Interpretation

### 1. Why Application-Only Models Collapse Under Universal Receiver Age Drift:
- In client-side PSP applications, receiver age is a primary discriminant for phishing and QR code fraud. Legitimate consumers rarely pay brand-new VPAs on a daily basis.
- When an extreme perturbation forces *all* receivers to appear $<10$ days old, the model operates in a region of feature space where the prior probability of fraud is extraordinarily high. Combined with the low decision threshold ($t^* = 0.16$), every legitimate transaction is flagged.
- **Architectural Lesson:** In real-world deployment, single-feature thresholds must be tempered with multi-factor risk policies (e.g., exempting high-reputation merchants or verified biometric sessions from new-receiver alerts).

### 2. Why Geographic Travel Causes Substantial Customer Friction:
- The synthetic model learns that legitimate UPI payments typically occur within 5–15 km of the user's home state base.
- Shifting distance by +250 km triggers location-anomaly tree paths, causing 2,968 false alarms.
- **Architectural Lesson:** Real-world banks maintain travel mode flags or integrate GPS mobility smoothing to prevent vacation false alarms.

### 3. Why Combined Models Saturated Near-Perfect Results in Normal Periods:
- As proven in Stages 5.1, 6, and 7, the synthetic feature `receiver_inflow_to_outflow_ratio_24h` acts as an anchor. In the generator, fraudulent beneficiaries liquidate swept funds immediately ($ratio < 0.85$), while legitimate receivers accumulate funds ($ratio \approx 1.0$).
- This creates clean mathematical separability that is robust to client-level shifts in amount, velocity, or user tenure.

### 4. Why Combined Models Still Degrade Under Adversarial Adaptation:
- When fraudsters intentionally alter the attack vector (structuring transactions below detection limits as in Test 8, or delaying fund liquidation), the anchor signal is suppressed.
- Consequently, Combined recall drops from 100% to 87.50%, proving that **no single feature provides an invincible barrier against adaptive fraud adversaries**.

---

## 6. Task 5: Final Report Disclosures & Integrity Confirmation

The master research report [`results/stage8/reports/stage8_final_independent_evaluation.md`](results/stage8/reports/stage8_final_independent_evaluation.md) was reviewed and preserved.

### Key Disclosures Confirmed in the Research Documentation:
1. **Synthetic Nature:** All transactions, user entities, and attack scenarios are synthetically generated under established research assumptions.
2. **Evaluation Characterization:** Days 181–210 represent an independent future-period synthetic evaluation, NOT real-world external validation.
3. **Illustrative Financial Loss:** The loss formula $\text{Loss} = (\text{FN} \times ₹1,000) + (\text{FP} \times ₹20)$ reflects illustrative banking research parameters, not regulatory mandate.
4. **Vulnerabilities Disclosed:** The application-only model's sensitivity to receiver age and geographic travel is explicitly documented.

---

## 7. Task 6: Automated Verification Results

The automated test suite [`simulation/test_stage8_verification.py`](simulation/test_stage8_verification.py) was executed:

```text
================================================================================
RUNNING AUTOMATED TEST SUITE FOR STAGE 8
================================================================================
  [PASS] Independent Dataset Exists Separately
  [PASS] Original 200k Dataset Intact & Preserved
  [PASS] Preservation of Preceding Milestones (Stage 5, 6, 7)
  [PASS] Zero test.csv and validation.csv Access in Stage 8 Script
  [PASS] Frozen Feature Count Fidelity (93 App, 95 Combined)
  [PASS] Stage 7 Decision Thresholds Preserved (0.16 App, 0.95 Combined)
  [PASS] Confusion Matrix Conservation (TP+FP+FN+TN == 34,000)
  [PASS] Financial Loss Math Exactness (Loss = FN*1000 + FP*20)
  [PASS] Scenario Coverage Across F01–F08 and GENUINE
  [PASS] Nine Controlled Stress Tests Evaluated
  [PASS] All 12 Stage 8 Publication Plots Exist and Non-Empty
  [PASS] Main Research Evaluation Report Exists (>10KB)

================================================================================
AUTOMATED TEST RESULTS: 12 / 12 TESTS PASSED (100.0%)
================================================================================
```

---

## 8. Final Stage 8 Approval Recommendation

### Final Determination: **APPROVED WITH DOCUMENTED METHODOLOGICAL LIMITATIONS**

1. **Experimental Validity:** The evaluation of frozen Stage 6 models and Stage 7 decision configurations on Days 181–210 is mathematically rigorous, leak-free, and reproducible.
2. **Model Selection Confirmed:**
   - **`Optimized LightGBM (Application-Only)` at $t^* = 0.16$:** Validated as the production-defensible baseline for client-side payment applications (100% recall, 99.44% specificity, ₹3,700 loss).
   - **`Optimized CatBoost (Combined)` at $t^* = 0.95$:** Validated as the consortium/clearinghouse-level research benchmark (100% recall, 100% specificity).
3. **Preceding Artifact Preservation:** Stage 5, Stage 6, Stage 7, and Stage 8 model checkpoints, configurations, datasets, and reports remain cryptographically intact.
4. **Milestone Boundary:** SHAP explainability, backend services, and frontend development have **NOT** been started.
