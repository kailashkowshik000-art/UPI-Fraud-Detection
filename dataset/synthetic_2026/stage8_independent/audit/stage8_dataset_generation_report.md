# Stage 8: Independent Dataset Generation Report (Days 181–210)

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 8 — Final Independent Evaluation and Stress Testing  
**Dataset Artifact:** `dataset/synthetic_2026/stage8_independent/upi_synthetic_stage8_34k.csv`  
**Generation Timestamp:** 2026-11-15 19:13:46  
**Random Seed:** 2026  
**Cryptographic SHA256 Checksum:** `F3BBB9583CB31CF269524471479F7A43380C436B7A70CD0FF1364031D5DD9D9E`  

---

## 1. Dataset Specifications & Integrity Summary

| Attribute | Specification | Actual Value | Verification Status |
| :--- | :--- | :--- | :--- |
| **Total Transactions** | 30,000–40,000 | **34,000** | PASS |
| **Total Columns** | Approved 57-column schema | **57** | PASS |
| **Genuine Transactions** | Exactly 98.0% | **33,320 (98.0%)** | PASS |
| **Fraudulent Transactions** | Exactly 2.0% | **680 (2.0%)** | PASS |
| **Scenarios Covered** | F01 through F08 | **8 Scenarios** | PASS |
| **Scenario Allocation** | Exactly equal distribution | **85 per scenario** | PASS |
| **Simulation Window** | Days 181 to 210 | **2024-06-29 00:00:23 to 2024-07-28 23:59:12** | PASS |
| **Timeline Hours** | 4320.0 to 5040.0 hours | **Step 4321 to 5040** | PASS |
| **Missing Values** | 0 NaNs | **0** | PASS |
| **Duplicate IDs** | 0 duplicates | **0** | PASS |
| **ID Range** | `TXN00200001` to `TXN00234000` | **Sequential unique** | PASS |
| **Simulation Split** | `stage8_independent` | **100% of rows** | PASS |

---

## 2. Fraud Scenario Distribution

| Scenario Code | Scenario Name | Target Count | Actual Count | Share of Total Fraud |
| :--- | :--- | :--- | :--- | :--- |
| **F01** | Account Takeover (ATO) | 85 | 85 | 12.5% |
| **F02** | UPI Phishing & Fake Collect | 85 | 85 | 12.5% |
| **F03** | Rapid Smurfing & Velocity Storm | 85 | 85 | 12.5% |
| **F04** | Amount Outlier Anomaly | 85 | 85 | 12.5% |
| **F05** | New Receiver & Payee Fraud | 85 | 85 | 12.5% |
| **F06** | Device Botnet & Emulator Farm | 85 | 85 | 12.5% |
| **F07** | Geographic Velocity Anomaly | 85 | 85 | 12.5% |
| **F08** | Mule Account Layering & Sweep | 85 | 85 | 12.5% |
| **Total Fraud** | All Adversarial Scenarios | 680 | 680 | 100.0% |

---

## 3. Causal Historical Integrity

1. **Entity State Continuity:** All 20,000 user accounts and 5,000 merchant accounts were initialized with the exact demographic and behavioral distributions established in Stage 2.
2. **Expanding-Window Warmup:** The `StatefulBehavioralFeatureEngine` was pre-populated by replaying historical transactions from Days 0–180 in strictly read-only mode without altering the original raw dataset.
3. **Continuous Velocities:** Rolling counters and amounts for 10-minute, 1-hour, and 24-hour windows smoothly transitioned from Day 180 into Day 181.
4. **Zero Future Information:** All pre-authorization features were computed strictly prior to updating entity states ($t_j < t_i$).
