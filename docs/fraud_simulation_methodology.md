# Fraud Simulation Methodology (`docs/fraud_simulation_methodology.md`)

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 1 — Architecture and Feature Specification  
**Version:** 2.1 (Research-Grade Simulation Framework)  
**Document:** `docs/fraud_simulation_methodology.md`  
**Date:** November 2026  
**Status:** Methodological Specification Complete — 8 Scenarios × 500 Instances = 4,000 Total Frauds

---

## 1. Latent Generative Process Philosophy & Anti-Triviality Principles

### 1.1 The Failure Mode of Naive Synthetic Datasets
In naive synthetic fraud benchmarks (including early PaySim derivatives and simple rule-based generators), fraud is often created by hardcoded deterministic rules such as:
$$\text{is\_fraud} = 1 \iff \text{amount} > 50000 \land \text{newbalance} = 0$$
When classifiers are trained on such datasets, decision trees easily learn trivial threshold splits ($\text{amount} \ge 50000$), yielding artificial $99.9\%$ recall that instantly collapses when deployed against real-world adversarial fraud.

### 1.2 Our Research-Grade Latent Simulation Framework
In this framework, **fraud labels are generated through an agent-based latent simulation process**, not deterministic feature thresholds:
1. **Multi-Faceted Stochastic Perturbation:** Each fraud scenario represents an underlying operational attack vector that perturbs a *combination* of behavioral, spatial, network, and device dimensions drawn from continuous probability distributions.
2. **Intentional Feature Overlap:**
   - **Low-Value & Daytime Frauds:** Fraud is *not* exclusively high-value or nocturnal. Micro-phishing, smurfing, and account testing occur with modest amounts (INR 100 to INR 2,500) during normal business hours.
   - **Camouflaged Payees:** Fraudsters often direct funds through common merchant categories (Gaming, Grocery, Gift cards) to blend with legitimate commerce.
3. **Genuine False-Positive Traps:** Legitimate users routinely exhibit "suspicious-looking" characteristics:
   - Buying a new smartphone or tablet (`is_new_device_for_user = 1`).
   - Logging into home banking through a privacy VPN (`is_vpn_or_proxy = 1`).
   - Making an emergency hospital or wedding jewelry purchase ($10\times$ baseline average).
   - Sending money to a new landlord or contractor (`is_first_interaction_with_receiver = 1`).

---

## 2. Fraud Scenario Taxonomy & Sample Allocation Matrix

### 2.1 Balanced Scenario Allocation (500 Instances Each)

To ensure balanced representation across attack families, the exactly **4,000 fraudulent transactions** are distributed evenly across 8 core scenarios (500 transactions each):

| Scenario Code | Scenario Name | Primary Attack Vector | Target Sample Count | Train (70%) | Val (15%) | Test (15%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **F01** | **Account Takeover (ATO)** | Credential stuffing, SIM swap, session hijack | 500 | 350 | 75 | 75 |
| **F02** | **UPI Phishing / Social Engineering** | Deceptive collect calls, fake QR codes | 500 | 350 | 75 | 75 |
| **F03** | **Rapid Transactions (Smurfing)** | High-frequency burst testing & rapid draining | 500 | 350 | 75 | 75 |
| **F04** | **Transaction Amount Anomaly** | Sudden out-of-profile spike relative to user baseline | 500 | 350 | 75 | 75 |
| **F05** | **New Receiver Fraud** | High-value exfiltration to freshly registered VPA | 500 | 350 | 75 | 75 |
| **F06** | **Device-Based Fraud** | Automated emulator farms, rooted bot scripts | 500 | 350 | 75 | 75 |
| **F07** | **Geographic Anomaly** | Impossible travel transit velocity, foreign routing | 500 | 350 | 75 | 75 |
| **F08** | **Mule Account Activity** | Rapid layering, high fan-in with immediate outflow | 500 | 350 | 75 | 75 |
| **Total** | **8 Distinct Scenarios** | **Balanced Adversarial Portfolio** | **4,000** | **2,800** | **600** | **600** |

### 2.2 Integration into the Master Population (200,000 Transactions)

The 4,000 simulated fraud records are integrated into the full **200,000 total transaction dataset** alongside **196,000 genuine transactions** (strictly 2.0% fraud prevalence). Every record is generated across the full **57-column feature architecture** (47 ML input features, 1 target variable `is_fraud`, and 9 quarantined non-ML audit metadata attributes).


> [!IMPORTANT]
> **Controlled Simulation Assumption Notice:**
> The equal distribution of exactly 500 transactions per scenario across F01–F08 is an **explicit, controlled experimental simulation assumption**. 
> - **Scientific Rationale:** Equal representation ensures that when Phase 5–8 models are evaluated on test data, each distinct fraud typology possesses equal statistical sample size ($n_{\text{test}} = 75$ per scenario), preventing low-frequency attack families from suffering high-variance metric collapse during scenario-specific recall, precision, and financial loss evaluations.
> - **Real-World Qualification:** This equal allocation does **not** reflect real-world Indian UPI fraud prevalence. In live banking environments, social engineering (UPI phishing, collect request deception) and account takeovers represent the vast majority of consumer complaints (~65–75% of incidents), whereas automated device emulator attacks and organized multi-tier mule rings represent a smaller fraction of raw event volume.

---

## 3. Continuous Chronological History Across Splits

All fraud events are injected into the unified 180-day master timeline ($4,320$ hours: January 1, 2024 to June 28, 2024 inclusive) alongside genuine transactions.
- **Unbroken Entity History:** When an account takeover (F01) or amount anomaly (F04) occurs against a victim in the Validation partition (Days 126–153) or Test partition (Days 153–180), the user's historical features (`sender_historical_avg_amount`, `sender_historical_max_amount`, `sender_historical_txn_count`) reflect their **unbroken genuine history** accumulated throughout the preceding months.
- **No Boundary Resets:** The simulator **never resets user or entity history at partition boundaries**. This ensures that models evaluated on test data face realistic anomaly detection conditions where users possess mature baselines.

---

## 4. Detailed Fraud Scenario Specifications

---

### Scenario F01: Account Takeover (ATO)
- **Attack Vector Description:** A fraudster gains unauthorized access to a victim's UPI account via SIM-swap, compromised UPI PIN, or mobile malware session hijacking. The attacker logs in from an unrecognized device, often during the night, changes behavioral patterns, and rapidly pushes funds to accomplice accounts.
- **Victim & Accomplice Profile:** Victims are drawn at random from mature users ($> 60$ days tenure) with healthy positive balances. Accomplices are unverified consumer VPAs or unregulated gaming/crypto merchant handles.
- **Probabilistic Simulation Rules:**
  - `is_new_device_for_user`: Set to $1$ with probability $p = 0.92$.
  - `device_id`: Sampled from attacker device pool; `device_distinct_users_count` elevated ($\sim \text{Poisson}(\lambda=4)$).
  - `is_nocturnal_transaction`: Shifted to night hours ($23:00$–$04:30$) with $p = 0.65$.
  - `amount`: Drawn from lognormal distribution scaled to user's liquidity: $\text{amount} \sim \text{Uniform}(0.40, 0.90) \times \text{sender\_balance\_before}$.
  - `channel`: Predominantly `"APP_PAY"` ($p = 0.85$).
  - `is_first_interaction_with_receiver`: Set to $1$ ($p = 0.98$).
- **Realistic Overlap with Genuine Transactions:**
  - In $8\%$ of F01 cases, the attacker compromises the victim's existing laptop/web-portal session (`is_new_device_for_user = 0`), mimicking familiar hardware.
  - In $35\%$ of F01 cases, the transaction occurs during daytime hours to blend in with work-hour volumes.
  - Genuine overlap: A legitimate user upgrading to a new iPhone during the evening and transferring rent to their landlord displays an identical hardware and first-interaction signature.

---

### Scenario F02: UPI Phishing / Deceptive Collect Requests
- **Attack Vector Description:** Social engineering scam where fraudsters pose as buyers on classifieds portals (e.g., OLX) or lottery administrators. The victim is sent a UPI "Collect Request" and tricked into entering their UPI PIN under the belief that entering the PIN is required to *receive* funds.
- **Victim & Accomplice Profile:** Victims span all age demographics. Beneficiaries are disguised mule accounts or temporary QR merchants.
- **Probabilistic Simulation Rules:**
  - `transaction_type`: Strictly `"COLLECT_REQUEST"` or `"P2M"`.
  - `channel`: Strictly `"COLLECT_MANDATE"` ($p = 0.80$) or `"QR_CODE"` ($p = 0.20$).
  - `device_id`: Matches the victim's *legitimate* primary device (`is_new_device_for_user = 0`, `is_device_rooted = 0`), because the victim physically enters their own PIN!
  - `network_type` & `sender_state`: Completely authentic and indistinguishable from victim's home baseline.
  - `amount`: Small to moderate amounts designed not to trigger consumer suspicion: $\text{amount} \sim \text{Lognormal}(\mu=8.2, \sigma=0.6)$ (typically INR 1,500 to INR 12,000).
  - `receiver_age_days`: Beneficiary accounts are young ($< 30$ days, $\mu = 8$).
  - `is_first_interaction_with_receiver`: Strictly $1$.
- **Realistic Overlap with Genuine Transactions:**
  - The device, IP, and location signals look **100% genuine** because the legitimate user authorized the prompt on their own phone.
  - Genuine overlap: A user approving a genuine utility bill collect request, cab fare request, or paying a new street vendor via QR code.

---

### Scenario F03: Rapid Transactions (Velocity Storm / Smurfing)
- **Attack Vector Description:** Fraudsters execute multiple transactions in rapid-fire succession (within minutes or seconds) to systematically drain bank accounts or card limits before security alerts can reach the user or bank operations can intervene.
- **Victim & Accomplice Profile:** Compromised consumer accounts routed to multiple pre-arranged mule accounts or gift card aggregators.
- **Probabilistic Simulation Rules:**
  - `txn_count_last_10m`: Elevated to $3$–$8$ transactions.
  - `txn_count_last_1h`: Elevated to $5$–$15$ transactions.
  - `amount`: Structured into medium-sized slices (INR 2,000 to INR 9,500) to stay beneath bank single-transaction SMS threshold limits.
  - `receiver_id`: Often cycles through $2$–$4$ distinct new recipients within the burst.
  - `balance_utilization_ratio`: Cumulative utilization approaches $> 0.90$ across the burst sequence.
- **Realistic Overlap with Genuine Transactions:**
  - Genuine overlap: High-speed legitimate consumer behavior during festival flash sales (e-commerce checkout retries), group restaurant bill splitting among friends, or booking multiple train/flight tickets for a family group.

---

### Scenario F04: Transaction Amount Anomaly
- **Attack Vector Description:** An uncharacteristically large financial transfer that sharply deviates from the consumer's established baseline spending habits.
- **Victim & Accomplice Profile:** Modest-spending users (students, retirees, low-frequency transactors) whose accounts are tapped for high-value fraud.
- **Probabilistic Simulation Rules:**
  - `amount_to_historical_avg_ratio`: Extreme relative spike ($6.0\times$ to $25.0\times$ user's causal expanding average).
  - `amount_to_historical_max_ratio`: Values ranging from $2.0\times$ to $8.0\times$ historical maximum.
  - `balance_utilization_ratio`: Consumes $75\%$ to $98\%$ of total available account balance.
  - Absolute Amount Variety: Importantly, for a low-income user with average spend of INR 150, a fraud amount can be INR 3,500; for an affluent user, it can be INR 85,000. **The anomaly is relative to the user, not just absolute magnitude.**
- **Realistic Overlap with Genuine Transactions:**
  - Genuine overlap: Annual insurance premium payments, festival jewelry purchases, buying a new television, or paying college semester tuition fees.

---

### Scenario F05: New Receiver Fraud (First-Time Beneficiary Exfiltration)
- **Attack Vector Description:** Immediate high-value fund transfer to a beneficiary with whom the remitter has zero prior interaction history, where the beneficiary account was created very recently.
- **Victim & Accomplice Profile:** Normal users transferring to freshly created mule accounts.
- **Probabilistic Simulation Rules:**
  - `is_first_interaction_with_receiver`: Strictly $1$.
  - `receiver_age_days`: Account created within $1$ to $14$ days ($\text{Exponential}(\lambda=0.25)$).
  - `receiver_is_merchant`: $0$ ($p = 0.85$, personal mule VPA) or $1$ ($p = 0.15$, unvetted shell merchant).
  - `merchant_category`: Often `"PEER_TRANSFER"` or `"GAMING_CRYPTO"`.
  - `amount`: Typically $> 3.5\times$ sender's historical average.
- **Realistic Overlap with Genuine Transactions:**
  - Genuine overlap: Legitimate users paying an advance to a new house painter, paying a newly enrolled child's tutor, or sending emergency funds to an acquaintance who just activated UPI.

---

### Scenario F06: Device-Based Fraud (Emulators & Rooted Bot Farms)
- **Attack Vector Description:** Automated or semi-automated attacks launched from cloud emulators, rooted Android hardware, or device farms running automated scripts to drain stolen credentials.
- **Victim & Accomplice Profile:** Stolen credential batches injected into emulator farms.
- **Probabilistic Simulation Rules:**
  - `is_emulator`: Set to $1$ with $p = 0.48$.
  - `is_device_rooted`: Set to $1$ with $p = 0.42$.
  - `device_app_version_outdated`: Elevated ($p = 0.35$).
  - `device_distinct_users_count`: High device sharing ($\text{Poisson}(\lambda=7)$, range $4$ to $25$ users per device).
  - `device_os`: Dominated by `"ANDROID"` ($p = 0.90$) and `"WEB"` ($p = 0.10$).
- **Realistic Overlap with Genuine Transactions:**
  - In $25\%$ of F06 attacks, fraudsters use clean, unrooted physical budget smartphones to bypass basic device integrity checks.
  - Genuine overlap: Software engineers, Android developers, and tech enthusiasts who legitimately root their personal devices or test apps on emulators.

---

### Scenario F07: Geographic Anomaly (Impossible Travel Velocity)
- **Attack Vector Description:** Transactions initiated from geographic locations inconsistent with the user's home state or physically impossible relative to their previous transaction timestamp.
- **Victim & Accomplice Profile:** Users whose credentials or session tokens are accessed remotely by out-of-state or international cyber-crime syndicates.
- **Probabilistic Simulation Rules:**
  - `geo_distance_from_home_km`: Large displacement ($> 800 \text{ km}$, e.g., Kerala user transacting from Delhi).
  - `speed_from_last_txn_kmh`: Physically impossible velocity ($> 750 \text{ km/h}$, reaching $1,200$–$3,500 \text{ km/h}$ when transactions occur within 30 minutes across distant states).
  - `is_vpn_or_proxy`: Elevated ($p = 0.52$).
  - `ip_reputation_score`: Drawn from high-risk distribution $\text{Beta}(\alpha=5.0, \beta=2.0)$.
  - `is_unusual_location`: Strictly $1$.
- **Realistic Overlap with Genuine Transactions:**
  - Genuine overlap: Users traveling via commercial domestic flights (e.g., morning transaction in Mumbai airport, followed 2.5 hours later by a transaction in Bengaluru airport, exhibiting legitimate travel speeds of $500$–$700 \text{ km/h}$), or privacy-conscious users routing through corporate VPNs.

---

### Scenario F08: Money Mule Account Activity (Rapid Layering & Funneling)
- **Attack Vector Description:** Mule accounts operating as intermediate layer nodes in organized laundering networks. Multiple distinct victims deposit funds, which are immediately funneled out in quick succession to external accounts.
- **Victim & Accomplice Profile:** College students or low-income individuals recruited as mules, receiving funds from unfamiliar senders.
- **Probabilistic Simulation Rules:**
  - `receiver_distinct_senders_last_24h`: Abnormally high for an individual recipient ($12$ to $80$ distinct senders within 24 hours).
  - `receiver_inflow_to_outflow_ratio_24h`: Extremely low retention ratio ($\le 0.15$), indicating funds are immediately withdrawn or forwarded.
  - `receiver_age_days`: Low to medium tenure ($5$ to $45$ days).
  - `channel`: P2P or Collect Mandates.
- **Realistic Overlap with Genuine Transactions:**
  - Genuine overlap: A college student organizing a batch trip collecting money from 35 classmates, or a small neighborhood grocer whose account receives micro-payments from 70 different shoppers daily.

---

## 5. Explicit Quarantine of Simulation Audit Metadata

To preserve scientific validity:
- **`fraud_scenario`** (e.g., `"F01_ACCOUNT_TAKEOVER"`, `"F08_MULE_ACCOUNT"`) and **`fraud_attribution_notes`** are **strictly quarantined as non-ML simulation audit fields**.
- They are output in the raw CSV for post-hoc forensic inspection, but are completely barred from preprocessing, feature engineering, and model training.
- No feature shall be computed from, or conditioned on, the scenario tags.

---

## 6. Realistic Camouflage and Edge Cases

To prevent the model from exploiting artificial shortcuts, the simulation explicitly injects specific camouflage controls:

```mermaid
flowchart TD
    subgraph FraudDist ["Fraud Camouflage (4,000 Total)"]
        F1["30% of Fraud (1,200) occurs during standard business hours (10:00 - 18:00)"]
        F2["25% of Fraud (1,000) has amounts < INR 2,000 (Low-value camouflaged fraud)"]
        F3["15% of Fraud (600) occurs from familiar/home locations using legitimate channels"]
        F4["20% of Fraud (800) uses clean, unrooted devices on standard 4G/5G mobile carriers"]
    end

    subgraph GenuineDist ["Genuine False-Positive Traps (196,000 Total)"]
        G1["5% of Genuine (~9,800) involves new devices (phone upgrades/family tablets)"]
        G2["3% of Genuine (~5,880) uses VPN or proxy connections"]
        G3["4% of Genuine (~7,840) involves high amounts (> 5x historical average)"]
        G4["8% of Genuine (~15,680) occurs during nocturnal hours (23:00 - 05:00)"]
    end
```

By ensuring that **not all fraud looks suspicious** and **not all suspicious transactions are fraud**, machine learning models (XGBoost, LightGBM, CatBoost) must learn rich, multi-feature non-linear interactions rather than relying on trivial univariate thresholds.
