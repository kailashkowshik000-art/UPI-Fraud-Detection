# Research-Grade Synthetic UPI Transaction Dataset Architecture

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 1 — Architecture and Feature Specification  
**Version:** 2.1 (Research-Grade Simulation Framework)  
**Document:** `docs/dataset_architecture.md`  
**Date:** November 2026  
**Status:** Architecture Specification — Fully Reconciled with Stage 1 Review  

---

## 1. Executive Overview & System Objectives

The objective of Stage 1 is to design a **statistically authentic, leakage-free, research-grade synthetic dataset** that models the Unified Payments Interface (UPI) ecosystem operated by the National Payments Corporation of India (NPCI). 

Our previous Phase 0 audit (`reports/PHASE0_NEW_DATASET_VALIDATION.md`) and provenance audit (`DATASET_AUTHENTICITY_AUDIT.md`) established that off-the-shelf public datasets either lack essential pre-authorization identifiers (no `user_id`, no balance signals, zero predictive signal with `ROC-AUC ≈ 0.50`) or suffer from simplistic generator artifacts (such as forced balance zeroing or narrow amount intervals).

This new architecture resolves every historical shortcoming by implementing:
1. **Realistic Entity Graphs:** Stateful, persistent user agents ($N = 20,000$), registered merchants ($M = 5,000$), hardware devices, and bank accounts.
2. **Latent Fraud Generative Process:** Fraud scenarios (F01–F08) simulated via realistic multi-dimensional behavioral anomalies and stochastic latent vectors rather than crude, deterministic threshold rules.
3. **Controlled Simulation Scenario Allocation:** Exactly 500 instances per fraud scenario ($8 \times 500 = 4,000$ frauds), intentionally balanced as an experimental benchmark design rather than reflecting unequal real-world prevalence.
4. **Rigorous Temporal Causality & Boundary Continuity:** All rolling velocities, expanding averages, and behavioral baselines are computed strictly over prior transactions ($t_j < t_i$), with entity history flowing continuously across train, validation, and test partitions without artificial boundary resets.
5. **Strict Pre-Authorization Enforcement:** Every feature designated for machine learning represents information strictly accessible to the Remitter PSP / Issuing Bank at the exact millisecond the transaction authorization request is evaluated.
6. **Dual Telemetry Taxonomy:** Clearly distinguishes *Application-Level Telemetry* (locally observed by remitter app/issuer bank) from *Simulated Network-Level Risk Telemetry* (modeled central switch / NPCI consortium risk signals).
7. **Expanded Multi-Dimensional Leakage Defense:** Replaces reliance on univariate AUC alone with mutual information analysis, Cramér's $V$, target-shuffle permutation testing, multivariate baseline leak checks, and duplicate detection.

---

## 2. Dataset Core Configuration Parameters

| Parameter | Specification | Scientific / Operational Rationale |
| :--- | :---: | :--- |
| **Total Transactions ($N$)** | **200,000** | Provides high statistical power for cross-validation while maintaining computational feasibility for gradient-boosted trees and SHAP explainability. |
| **Genuine Transactions ($N_g$)** | **196,000** | Exactly 98.0% of the population, reflecting high-volume everyday legitimate consumer activity. |
| **Fraudulent Transactions ($N_f$)** | **4,000** | Exactly 2.0% of the population (imbalance ratio 49:1), modeling a realistic high-risk payments environment without severe label collapse. |
| **Fraud Prevalence Rate** | **2.000%** | Controlled benchmark target across 8 balanced scenario families (500 instances per scenario). |
| **Scenario Allocation Model** | **Equal Allocation (500/scenario)** | **Controlled Simulation Assumption:** Equal allocation ($8 \times 500 = 4,000$) is chosen for experimental ML benchmarking to guarantee equal statistical support for scenario-level recall/F1 evaluation; it does **not** reflect real-world Indian UPI fraud distributions (where phishing and ATO exhibit substantially higher real-world frequency than organized mule rings). |
| **Simulation Timeframe** | **Exactly 180 Days (4,320 Hours)** | **January 1, 2024 00:00:00 to June 28, 2024 23:59:59 inclusive.** In leap year 2024: Jan (31) + Feb (29) + Mar (31) + Apr (30) + May (31) + Jun (28) = exactly 180 days = exactly 4,320 hours. |
| **Simulated Consumers / Users** | **20,000** | Average density of ~9.8 transactions per user over 180 days, with heavy-tailed Pareto activity distribution ($1$ to $>150$ txns). |
| **Simulated Merchants** | **5,000** | Diverse distribution across 10 retail/commercial categories with realistic ticket sizes and operating hours. |
| **PRNG Seed** | **42** | Deterministic NumPy / Python state ensuring 100% byte-for-byte reproducibility across runs. |
| **Target Variable** | `is_fraud` | Binary classification label ($0$ = Genuine, $1$ = Fraud). |
| **Partitioning Strategy** | **Chronological 70 : 15 : 15** | Strictly out-of-time evaluation: Train ($140,000$), Validation ($30,000$), Test ($30,000$). |

---

## 3. Entity-Relationship & Relational State Model

The simulation framework operates as a discrete-event, multi-agent simulator maintaining internal state for all participating financial entities.

```mermaid
erDiagram
    USER ||--o{ BANK_ACCOUNT : owns
    USER ||--o{ DEVICE : uses
    USER ||--o{ TRANSACTION : initiates
    MERCHANT ||--o{ BANK_ACCOUNT : owns
    MERCHANT ||--o{ TRANSACTION : receives
    BANK_ACCOUNT ||--o{ TRANSACTION : debited_credited
    DEVICE ||--o{ TRANSACTION : originates_from
    IP_NETWORK ||--o{ TRANSACTION : routes_through

    USER {
        string user_id PK
        string full_name
        string home_state
        float home_lat
        float home_lon
        string primary_bank
        int account_age_days
        float baseline_avg_amount
        float baseline_txn_frequency
        string risk_tier
    }

    MERCHANT {
        string merchant_id PK
        string business_name
        string merchant_category
        string operating_state
        float typical_ticket_size
        boolean is_verified
        int registration_age_days
    }

    DEVICE {
        string device_id PK
        string os_type
        boolean is_rooted
        boolean is_emulator
        string app_version
        int distinct_users_count
    }

    TRANSACTION {
        string transaction_id PK
        datetime timestamp
        int step_hour
        float amount
        string transaction_type
        string channel
        int is_fraud
        string fraud_scenario
    }
```

### Entity State Tracking & Continuous History
- **Consumers ($N = 20,000$):** Each user possesses an assigned home geographic coordinate (state, latitude, longitude), primary issuing bank, baseline income/spending distribution, and account tenure.
- **Merchants ($M = 5,000$):** Each merchant belongs to an established industry category (e.g., Grocery, Electronics, Utilities, Gaming/Crypto) with realistic price distribution parameters.
- **Hardware Devices:** Users typically execute transactions from 1 primary device, with a 15% probability of secondary device usage. Device switching and jailbreak/emulator attributes are dynamically tracked.
- **Continuous Historical State (No Partition Boundary Resets):** Entity profiles ($\mathbf{s}_u(t)$) evolve along the unbroken 180-day timeline. When transaction $i$ arrives during the Validation period (Days 126–153) or Test period (Days 153–180), its rolling history incorporates all previous transactions of user $u$ occurring strictly prior ($t_j < t_i$), including those from the Training period. User histories are **never reset or wiped at partition boundaries**, accurately reflecting live production serving where models evaluate transactions for customers with existing account tenure.

---

## 4. Telemetry Visibility Taxonomy: Application-Level vs. Network-Level

To maintain architectural fidelity with the real-world Indian UPI payments network, pre-authorization features are categorized by their originating telemetry tier:

```mermaid
flowchart TD
    subgraph Tier1 ["1. Application-Level Telemetry (Locally Observed by Issuer / Remitter PSP)"]
        direction TB
        T1_1["Transaction Payload: amount, channel, transaction_type"]
        T1_2["Client Device Telemetry: device_os, is_device_rooted, is_emulator, app_version"]
        T1_3["Network Telemetry: network_type, is_vpn_or_proxy, ip_reputation_score, carrier"]
        T1_4["Geographic Telemetry: sender_state, geo_distance_from_home_km, speed_from_last_txn"]
        T1_5["Issuer Account Ledger: sender_balance_before, sender_account_age_days, sender_bank"]
        T1_6["Local Sender History: sender_historical_avg_amount, txn_count_last_10m/1h/24h"]
    end

    subgraph Tier2 ["2. Simulated Network-Level Risk Telemetry (Central Switch / NPCI Shared Intelligence)"]
        direction TB
        T2_1["receiver_distinct_senders_last_24h: Global distinct consumer fan-in across all remitter banks"]
        T2_2["receiver_inflow_to_outflow_ratio_24h: Global 24h fund retention / pass-through turnover velocity"]
        T2_3["receiver_age_days: Central UPI directory registration tenure"]
    end

    subgraph DecisionEngine ["3. Pre-Authorization ML Fraud Decision Engine"]
        E1["Combines Local Application Signals + Central Switch Intelligence at Millisecond Authorization"]
    end

    Tier1 --> DecisionEngine
    Tier2 --> DecisionEngine
```

1. **Application-Level Telemetry:** Data points directly captured by the remitter's mobile banking / PSP application SDK (e.g., Google Pay, PhonePe, Paytm, BHIM) and the remitter's core banking system (CBS). This includes device hardware fingerprints, local network bearer, IP threat intelligence, user balance, and the sender's own transaction velocity.
2. **Simulated Network-Level Risk Telemetry:** Data points that an individual remitter bank cannot observe on its own ledger because they involve interbank activity at the beneficiary side. In our research framework, features like `receiver_distinct_senders_last_24h` and `receiver_inflow_to_outflow_ratio_24h` model real-time risk scores provided by a central clearing switch (such as NPCI's central fraud analytics engine or interbank consortium intelligence) returned to the remitter bank during the pre-authorization message exchange.

---

## 5. Pre-Authorization Architecture & Information Boundary

To prevent target leakage and ensure practical real-world deployability, the feature space is strictly partitioned based on the **Transaction Authorization Life Cycle**:

```mermaid
flowchart TD
    subgraph PreAuth ["1. Pre-Authorization Boundary (ML Feature Space - 47 Features)"]
        direction TB
        A1["Transaction Payload: Amount, Channel, Txn Type, Step, Hour, Dow, Weekend"]
        A2["Sender Context: Balance Before, Account Age, Bank, Interbank Flag"]
        A3["Device Telemetry: OS, Rooted, Emulator, Outdated App"]
        A4["Network Telemetry: IP Risk, VPN/Proxy, Network Bearer, Carrier"]
        A5["Geographic Telemetry: Distance to Home, Speed from Last Txn, Unusual Location"]
        A6["Causal Historical Profiles: Expanding Avg/Std/Max, Prior Count, Ratios"]
        A7["Rolling Velocity: Counts & Sums (10m, 1h, 24h)"]
        A8["Counterparty & Switch Telemetry: First-time Beneficiary, Receiver Age, Mule Signals"]
    end

    subgraph AuthEngine ["2. Real-Time ML Fraud Decision Engine"]
        direction TB
        M1["Feature Standardization & Encoders (Fit strictly on Train)"]
        M2["LightGBM / XGBoost / CatBoost Classifiers"]
        M3["Cost-Sensitive Decision Threshold Tuning"]
    end

    subgraph PostAuth ["3. Post-Authorization / Settlement (STRICTLY EXCLUDED FROM ML)"]
        direction TB
        P1["Post-Txn Balances: sender_balance_after, receiver_balance_after"]
        P2["Transaction Status: SUCCESS, FAILED, INSUFFICIENT_FUNDS"]
        P3["Bank Auth Codes & Clearing Latency"]
        P4["Chargeback Logs & Victim Fraud Complaints"]
        P5["Target Label: is_fraud"]
        P6["Audit Metadata: fraud_scenario, fraud_attribution_notes, simulation_split"]
    end

    PreAuth --> AuthEngine
    AuthEngine -->|Approve / Step-Up / Decline| PostAuth
```

> [!IMPORTANT]
> **Strict Pre-Authorization Rule:** Any information that depends on transaction execution, bank switch clearance, recipient confirmation, or post-hoc victim reporting is **quarantined from the ML feature set**.

---

## 6. Architectural Breakdown of Feature Categories

The dataset features are organized into 10 structured functional categories spanning 57 columns (47 ML input features + 1 target + 9 identifier/audit/metadata attributes):

| Feature Category | Count | Telemetry Tier | Primary Operational Objective |
| :--- | :---: | :---: | :--- |
| **1. Transaction Information** | 7 | Application | Core transaction mechanics: amount, timestamp, step, and calendar signals. |
| **2. Sender & Receiver Context** | 6 | Application | Directional payment topology: payment type, channel, and merchant category. |
| **3. Account Information** | 5 | Application / CBS | Financial liquidity and banking institutions: starting balance, tenure, and interbank routing. |
| **4. Device Telemetry** | 5 | Application / SDK | Hardware integrity: OS, emulator detection, root/jailbreak, and app freshness. |
| **5. Network Information** | 4 | Application / Network | Cyber-threat signals: IP reputation, VPN/proxy flags, carrier, and bearer. |
| **6. Geographic Information** | 5 | Application / Geo | Spatial displacement: distance from home, distance from last transaction, and velocity ($\text{km/h}$). |
| **7. Historical Behaviour (Causal)** | 7 | Application / CBS | Causal expanding user baseline amount, ratios, and balance consumption. |
| **8. Velocity Features (Rolling Windows)** | 6 | Application / CBS | High-frequency burst detection across 10-minute, 1-hour, and 24-hour causal windows. |
| **9. Risk Indicators & Counterparty** | 7 | App + Central Switch | Relational anomalies, central switch mule indicators, and nocturnal timing. |
| **10. Target & Simulation Audit** | 5 | Simulation / Audit | Ground truth (`is_fraud`), scenario attribution (`fraud_scenario`), split tags, and post-auth logs. |
| **Total Columns** | **57** | **Hybrid** | **47 ML Input Features, 1 Target Variable, 9 Non-ML / Audit Columns.** |

---

## 7. End-to-End Simulation Pipeline Architecture

The simulation engine executes via a deterministic 7-stage pipeline:

```mermaid
flowchart LR
    S1["Stage 1: Entity Graph Initialization (20k Users, 5k Merchants)"] --> S2["Stage 2: Master Timeline & Arrival Process (180 Days / 4,320h)"]
    S2 --> S3["Stage 3: Genuine Stream Generation (196k Transactions)"]
    S3 --> S4["Stage 4: Latent Fraud Injection (4k Trans across F01-F08)"]
    S4 --> S5["Stage 5: Causal Stateful Feature Engine (Continuous History)"]
    S5 --> S6["Stage 6: Chronological 70:15:15 Partitioning Gate"]
    S6 --> S7["Stage 7: Multi-Dimensional Leakage & Validation Suite"]
```

1. **Stage 1 (Entity Initialization):** Generate static user demographics, device assignments, and merchant profiles using seed `42`.
2. **Stage 2 (Temporal Timeline):** Compute non-homogeneous Poisson arrival rates $\lambda(t)$ modeling diurnal patterns and salary cycles over exactly 180 days ($4,320$ hours, Jan 1 to Jun 28, 2024).
3. **Stage 3 (Genuine Stream):** Generate 196,000 legitimate consumer and merchant transactions reflecting lognormal spending distributions.
4. **Stage 4 (Latent Fraud Injection):** Inject 4,000 targeted fraud transactions across scenarios F01–F08 (500 each), simulating account takeovers, phishing, rapid bursts, and mule transfers.
5. **Stage 5 (Causal Feature Engine):** Sort the unified transaction stream by `timestamp` and compute rolling velocity and expanding-window user baselines continuously across all 180 days without partition boundary resets.
6. **Stage 6 (Chronological Partitioning):** Apply out-of-time cutoffs (Day 0–126 Train, Day 126–153 Val, Day 153–180 Test).
7. **Stage 7 (Multi-Dimensional Validation Audit):** Execute automated mathematical proofs of zero lookahead leakage, mutual information checks, target-shuffle permutation tests, multivariate baseline checks, and duplicate detection.
