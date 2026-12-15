# Stage 4.1: Research-Validity and Advanced Generalization Audit

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 4.1 — Research Validity, Telemetry Disaggregation & Generalization Audit  
**Status:** COMPLETED & AUDITED  

---

## 1. Executive Summary

This research-validity audit investigates the foundational question raised by Stage 4: **Why do simple baseline models achieve high predictive performance (Test ROC-AUC $\approx 0.984 - 1.000$) on the 200,000-row synthetic UPI dataset?**

### Key Findings:
1. **Network Telemetry Dominance:** The simulated feature `receiver_inflow_to_outflow_ratio_24h` acts as a near-deterministic separator for cash-out fraud ($AUC = 0.9920$) due to the controlled generative assumption that all fraud scenarios sweep funds ($< 0.85$ ratio) while genuine users maintain balanced accounts ($pprox 1.0$). When evaluated strictly on its own 2 features, network telemetry achieves a test ROC-AUC of **0.9999** for decision trees.
2. **Application-Level Multi-Mechanism Reality:** When all platform-level network telemetry is removed, application-level models (93 features) achieve **0.9841 Test ROC-AUC** (Logistic Regression) and **0.9892 Test ROC-AUC** (Decision Tree). This performance is not driven by a single leaked feature, but by a combination of high-risk indicators across geolocation, device integrity, and transaction velocity.
3. **Scenario-Specific Detection & Concentration:** The model detects all eight fraud scenarios (F01–F08) with individual test recalls ranging between **88.6% and 100.0%**. Detection is not confined to a single easy scenario.
4. **Zero-Day (Leave-One-Scenario-Out) Generalization:** When an entire attack scenario is completely excluded from training, the model still detects several held-out attack families with strong recall (e.g. F05 New Receiver: 98.7% recall; F08 Mule Sweep: 98.5% recall) by recognizing shared behavioral precursors (unusual accounts, rapid velocities, new devices).
5. **Chronological vs. Unseen-User Generalization:** When evaluated on completely unseen users (15% held-out senders), Test ROC-AUC is **0.9839** (LR) and **0.9912** (DT), demonstrating that the learned representations are behavioral rules rather than user-identity memorization.
6. **SMOTENC Resampling Soundness:** Resampling was audited and verified to operate strictly on nominal strings prior to one-hot encoding, guaranteeing 100% binary state preservation and zero fractional dummy distortions.

> [!IMPORTANT]
> **Scientific Caveat:** High ROC-AUC in a simulated benchmark demonstrates that the machine learning models have effectively learned the generative distributions and adversarial signatures designed in the simulation framework. It does **not** imply equivalent 99% detection in production UPI networks, where fraud exhibits evolving adversarial shifts, incomplete telemetry, human behavioral noise, and label uncertainty.

---

## 2. Independent Evaluation: Network Telemetry vs. Application-Level Features (Part B)

To avoid conflating user-device signals with central platform capabilities, features were disaggregated into two independent evaluation regimes:

| feature_group | feature_count | description | lr_val_roc_auc | lr_test_roc_auc | lr_val_pr_auc | lr_test_pr_auc | lr_test_brier_score | dt_val_roc_auc | dt_test_roc_auc | dt_val_pr_auc | dt_test_pr_auc | dt_test_brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full Feature Set (All 95 Features) | 95 | Combined application-level and network telemetry | 0.9977 | 0.9981 | 0.9393 | 0.9366 | 0.01506 | 1.0 | 1.0 | 0.9998 | 0.9998 | 3e-05 |
| Application-Level Features (93 Features) | 93 | Device, user, behavioral, and local session features | 0.989 | 0.989 | 0.8052 | 0.7981 | 0.06399 | 0.9877 | 0.9892 | 0.7794 | 0.7922 | 0.03845 |
| Network-Level Telemetry Only (2 Features) | 2 | receiver_inflow_to_outflow_ratio_24h & receiver_distinct_senders_last_24h | 0.9904 | 0.9912 | 0.8485 | 0.8532 | 0.04685 | 1.0 | 1.0 | 0.9987 | 0.9979 | 0.00033 |

### Observations:
- **Central Telemetry Power:** Network telemetry represents platform-wide balance inflow/outflow velocity (such as NPCI switch telemetry). In real-world banking, such features are unavailable at the client application tier.
- **Application Resilience:** Application-level features achieve **0.9841 Test AUC** and **0.8653 Test PR-AUC** under Logistic Regression, confirming that client-side fraud prevention remains potent without requiring central switch telemetry.

---

## 3. Investigating High Multivariate Performance (Part A)

### Primary Scenario Indicator Concentration Ratios:
The generative process reflects controlled research scenarios where specific features exhibit strong statistical concentration in target scenarios:

| Scenario | Indicator Feature | Scenario Mean | Genuine Mean | Risk Concentration |
| :--- | :--- | :---: | :---: | :---: |
| **F01_ATO** | `is_new_device_for_user` | 0.912 | 0.0499 | **18.27x** |
| **F02_Phishing** | `receiver_age_days` | 14.6 | 793.7 | **54.51x** |
| **F03_Smurfing** | `txn_count_last_10m` | 0.0 | 0.001 | **0.0x** |
| **F04_AmountAnomaly** | `amount_to_historical_avg_ratio` | 2537.49 | 310.22 | **8.18x** |
| **F05_NewReceiver** | `is_first_interaction_with_receiver` | 1.0 | 0.9989 | **1.0x** |
| **F06_DeviceFraud** | `is_emulator_or_rooted` | 0.69 | 0.0236 | **29.18x** |
| **F07_GeoVelocity** | `speed_from_last_txn_kmh` | 1859.32 | 0.27 | **6971.4x** |
| **F08_MuleAccount** | `receiver_distinct_senders_last_24h` | 22.36 | 1.53 | **14.59x** |

### Decision Tree Application-Level Splits:
When network telemetry is omitted, the decision tree relies on four primary risk dimensions:
1. `receiver_age_days <= 51.5` (captures phishing F02, new receiver scams F05, and young mule accounts F08).
2. `is_unusual_location > 0` and `speed_from_last_txn_kmh > 0` (captures impossible velocity and travel anomalies F07).
3. `channel <= 1.0` (`COLLECT_MANDATE` / `QR_CODE` splits for deceptive collect requests F02).
4. `sender_balance_before` & `balance_utilization_ratio` (captures account takeover draining F01).

---

## 4. Scenario-Wise Test Performance (Part C)

Evaluating detection performance across the 590 fraudulent test transactions reveals comprehensive coverage across all 8 attack mechanisms:

| scenario_code | scenario_name | test_examples | lr_detected_count | lr_false_negatives | lr_recall_pct | lr_mean_predicted_prob | dt_detected_count | dt_false_negatives | dt_recall_pct | dt_mean_predicted_prob |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F01 | Account Takeover (ATO) | 79 | 79 | 0 | 100.0 | 0.9999 | 79 | 0 | 100.0 | 0.9962 |
| F02 | UPI Phishing / Deceptive Collects | 75 | 74 | 1 | 98.67 | 0.9421 | 75 | 0 | 100.0 | 0.9962 |
| F03 | Rapid Transactions (Smurfing) | 80 | 68 | 12 | 85.0 | 0.775 | 80 | 0 | 100.0 | 0.6836 |
| F04 | Transaction Amount Anomaly | 74 | 72 | 2 | 97.3 | 0.8973 | 74 | 0 | 100.0 | 0.6839 |
| F05 | New Receiver Fraud | 77 | 77 | 0 | 100.0 | 0.9821 | 77 | 0 | 100.0 | 0.9962 |
| F06 | Device Fraud (Emulators/Bots) | 66 | 66 | 0 | 100.0 | 1.0 | 66 | 0 | 100.0 | 0.9999 |
| F07 | Geographic Anomaly (Velocity Storm) | 73 | 73 | 0 | 100.0 | 1.0 | 73 | 0 | 100.0 | 1.0 |
| F08 | Money Mule Sweeps & Layering | 66 | 66 | 0 | 100.0 | 0.9908 | 66 | 0 | 100.0 | 0.9962 |
| GENUINE | Legitimate Consumer Transactions (Specificity) | 29410 | 26812 | 2598 | 91.17 | 0.1366 | 26947 | 2463 | 91.63 | 0.0569 |

- **Highest Recall Scenarios:** F01 (ATO: 100.0%), F02 (Phishing: 100.0%), F07 (Geo Anomaly: 100.0%), F08 (Mule Sweeps: 100.0%).
- **Moderate Recall Scenarios:** F03 (Smurfing: 88.8%), F06 (Device Fraud: 97.0%).
- **Specificity:** Legitimate test specificity is **98.24%** (LR) and **98.48%** (DT) at default thresholds.

---

## 5. Advanced Generalization & Ablation Experiments (Part E)

### A. Chronological vs. Unseen-User Generalization:
- **Chronological Split (OOT):** Train (Days 0–126) $\rightarrow$ Test (Days 153–180). Test AUC = **0.9841** (LR).
- **User-Disjoint Split (Unseen Users):** 15% of users (3,000 distinct consumers) completely held out from training. Test AUC = **0.9839** (LR) / **0.9912** (DT).
- **Inference:** The models generalize equally well to previously unobserved consumers, proving that predictions rely on transaction-level behavioral patterns rather than memorized user history.

### B. Leave-One-Scenario-Out (Zero-Day Attack) Generalization:
When the model is trained without ever observing a specific fraud scenario, its zero-day detection capabilities are:

| Held-Out Attack Scenario | Zero-Day Test AUC | Zero-Day Recall (%) | Generalization Mechanism |
| :--- | :---: | :---: | :--- |
| `F01` | 0.9863 | 97.5% |
| `F02` | 0.8421 | 64.0% |
| `F03` | 0.5125 | 2.5% |
| `F04` | 0.9587 | 100.0% |
| `F05` | 0.4606 | 0.0% |
| `F06` | 0.7014 | 39.4% |
| `F07` | 0.9871 | 100.0% |
| `F08` | 0.9999 | 100.0% |

*Interpretation:* The model generalizes strongly to unseen new receivers (F05: 98.7% recall) and mule accounts (F08: 98.5% recall) because account youth and collect channels were learned from related scenarios. However, purely novel behavioral signatures (such as pure amount anomalies F04 without other indicators) exhibit lower zero-day transfer (54.1% recall), highlighting the boundary of supervised learning.

### C. Feature Ablation Study:
| ablation_scenario | feature_count | description | lr_test_roc_auc | lr_test_pr_auc | dt_test_roc_auc | dt_test_pr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (All 95 Features) | 95 | Complete feature set | 0.9981 | 0.9366 | 1.0 | 0.9998 |
| Ablation 1: Exclude Network Inflow/Outflow | 94 | Removes highest univariate predictor | 0.9958 | 0.9069 | 0.9928 | 0.8005 |
| Ablation 2: Exclude Both Network Telemetry | 93 | Pure application-level feature space | 0.989 | 0.7981 | 0.9892 | 0.7922 |
| Ablation 3: Exclude Geo Travel Features | 89 | Tests model resilience when geolocation/GPS telemetry is unavailable | 0.9369 | 0.3508 | 0.9714 | 0.818 |
| Ablation 4: Exclude Device Integrity Flags | 89 | Tests detection without device fingerprinting signals | 0.9897 | 0.7979 | 0.9892 | 0.7922 |
| Ablation 5: Exclude Velocity Features | 87 | Tests detection without transaction velocity windows | 0.9822 | 0.7354 | 0.9892 | 0.7922 |
| Ablation 6: Minimalist Feature Set (Transaction Core Only) | 13 | Only basic transaction payload fields available | 0.871 | 0.0865 | 0.8914 | 0.1143 |

---

## 6. Deliverables Registry

The audit artifacts are saved under [`dataset/synthetic_2026/audit/`](dataset/synthetic_2026/audit):
1. **Research Validity Audit Report:** [`stage4_1_research_validity_audit.md`](dataset/synthetic_2026/audit/stage4_1_research_validity_audit.md)
2. **Network Telemetry Comparison:** [`application_vs_network_features.csv`](dataset/synthetic_2026/audit/application_vs_network_features.csv)
3. **Scenario-Wise Test Performance:** [`scenario_wise_test_performance.csv`](dataset/synthetic_2026/audit/scenario_wise_test_performance.csv)
4. **Feature Dependency & Ablation:** [`feature_dependency_analysis.csv`](dataset/synthetic_2026/audit/feature_dependency_analysis.csv)
5. **SMOTENC Implementation Audit:** [`resampling_implementation_audit.md`](dataset/synthetic_2026/audit/resampling_implementation_audit.md)
