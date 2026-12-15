# Data Generation Mathematical Assumptions (`docs/data_generation_assumptions.md`)

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 1 — Architecture and Feature Specification  
**Version:** 2.1 (Research-Grade Simulation Framework)  
**Document:** `docs/data_generation_assumptions.md`  
**Date:** November 2026  
**Status:** Mathematical Assumptions Complete — Stochastic Process Formulations

---

## 1. Temporal Arrival Process & Intensity Modeling

### 1.1 Non-Homogeneous Poisson Process (NHPP)
Transaction arrivals are modeled as an NHPP with time-varying intensity function $\lambda(t)$ over the exact 180-day continuous timeline ($t \in [0, 4320 \text{ hours}]$):

$$\lambda(t) = \bar{\lambda} \cdot f_{\text{diurnal}}(h(t)) \cdot f_{\text{dow}}(d(t)) \cdot f_{\text{payday}}(m(t))$$

Where:
- $\bar{\lambda} = \frac{200,000}{4,320} \approx 46.296 \text{ transactions/hour}$ is the mean global arrival intensity.
- $h(t) \in [0, 23]$ is the hour of the day.
- $d(t) \in [0, 6]$ is the day of the week.
- $m(t) \in [1, 31]$ is the calendar day of the month.

### 1.2 Exact Simulation Timeframe & Leap-Year Arithmetic
The simulation spans exactly **180 calendar days** ($4,320$ integer hours):
$$\text{Start: } \text{2024-01-01 00:00:00 IST} \quad \longrightarrow \quad \text{End: } \text{2024-06-28 23:59:59 IST (Inclusive)}$$

**Leap-Year 2024 Monthly Day Count Verification:**
$$\begin{aligned}
\text{January 2024} &= 31 \text{ days} \\
\text{February 2024 (Leap Year)} &= 29 \text{ days} \\
\text{March 2024} &= 31 \text{ days} \\
\text{April 2024} &= 30 \text{ days} \\
\text{May 2024} &= 31 \text{ days} \\
\text{June 2024 (up to June 28 inclusive)} &= 28 \text{ days} \\
\hline
\mathbf{Total\ Simulation\ Days} &= \mathbf{31 + 29 + 31 + 30 + 31 + 28 = 180\ Days} \\
\mathbf{Total\ Simulation\ Hours} &= \mathbf{180 \times 24 = 4,320\ Hours}
\end{aligned}$$

### 1.3 Diurnal Hourly Modulation $f_{\text{diurnal}}(h)$
Human spending follows circadian rhythms with two prominent daily peaks (lunchtime peak at 13:00 IST and evening shopping/dining peak at 20:00 IST):

$$f_{\text{diurnal}}(h) = c_0 + w_1 \exp\left(-\frac{(h - 13)^2}{2\sigma_1^2}\right) + w_2 \exp\left(-\frac{(h - 20)^2}{2\sigma_2^2}\right)$$

| Hour Interval | Phase | Normalized Hourly Rate ($\lambda_h / \bar{\lambda}$) | Behavior |
| :---: | :---: | :---: | :--- |
| **00:00 – 05:00** | Night / Dormant | $0.10$ – $0.25$ | Rare emergency transfers, automated utility debits, nocturnal fraud. |
| **06:00 – 09:00** | Morning Commute | $0.60$ – $0.90$ | Transport, breakfast, morning grocery payments. |
| **10:00 – 14:00** | Midday / Lunch Peak | $1.20$ – $1.45$ | Lunch dining, e-commerce, office peer transfers. |
| **15:00 – 17:00** | Afternoon Work | $0.90$ – $1.10$ | Routine retail and corporate payments. |
| **18:00 – 22:00** | Evening Peak | $1.40$ – $1.75$ | Prime shopping, family dining, cinema, fuel, high volume. |
| **22:00 – 23:59** | Late Evening | $0.70$ – $0.40$ | Winding down, late food deliveries. |

### 1.4 Weekly Day-of-Week Modulation $f_{\text{dow}}(d)$
- **Monday – Thursday:** Baseline commercial activity ($f_{\text{dow}} = 0.95$).
- **Friday:** Pre-weekend leisure uptick ($f_{\text{dow}} = 1.05$).
- **Saturday – Sunday:** Heavy weekend retail, dining, and peer social activity ($f_{\text{dow}} = 1.15$).

### 1.5 Monthly Salary & Bill-Pay Cycle $f_{\text{payday}}(m)$
In the Indian banking ecosystem, formal salaries and monthly rent/bills occur between the 1st and 5th of each month:
$$f_{\text{payday}}(m) = \begin{cases} 1.30 & \text{if } m \in \{1, 2, 3, 4, 5\} \\ 1.00 & \text{if } m \in \{6, \dots, 25\} \\ 0.85 & \text{if } m \in \{26, \dots, 31\} \text{ (End-of-month budget tightening)} \end{cases}$$

---

## 2. Continuous Causal History State Vector Across Partitions

To reflect real-world production deployment, entity state vectors evolve continuously along the unbroken 180-day timeline.

### 2.1 State Vector Definition
For each user $u$, the simulation engine maintains a causal state tuple at any continuous time $t$:
$$\mathbf{s}_u(t) = \Big\langle N_u(t), \; \bar{A}_u(t), \; \sigma_u(t), \; A^{\max}_u(t), \; B_u(t), \; \mathcal{D}_u(t), \; \mathcal{R}_u(t) \Big\rangle$$
Where:
- $N_u(t) = \sum_{j: t_j < t} 1$: Cumulative prior transaction count.
- $\bar{A}_u(t) = \frac{1}{N_u(t)} \sum_{j: t_j < t} \text{amount}_{u,j}$: Causal expanding mean amount.
- $\sigma_u(t) = \sqrt{\frac{1}{N_u(t)-1} \sum_{j: t_j < t} (\text{amount}_{u,j} - \bar{A}_u(t))^2}$: Causal sample standard deviation.
- $A^{\max}_u(t) = \max_{j: t_j < t} \text{amount}_{u,j}$: Causal expanding maximum amount.
- $B_u(t)$: Real-time available ledger balance.
- $\mathcal{D}_u(t) = \{device_{u,j} : t_j < t\}$: Set of historically observed device identifiers.
- $\mathcal{R}_u(t) = \{receiver_{u,j} : t_j < t\}$: Set of historically observed recipient identifiers.

### 2.2 Invariance Across Partition Boundaries (No Boundary Resets)
The 70:15:15 chronological split partitions the 200,000 transactions by time:
- **Train Window:** Day $0.00$ to Day $126.00$ (Hour $0$ to Hour $3024$, Records $1$ to $140,000$).
- **Validation Window:** Day $126.01$ to Day $153.00$ (Hour $3025$ to Hour $3672$, Records $140,001$ to $170,000$).
- **Test Window:** Day $153.01$ to Day $180.00$ (Hour $3673$ to Hour $4320$, Records $170,001$ to $200,000$).

> [!IMPORTANT]
> **No Boundary Amnesia:** At the transition from Train to Validation (Day 126) and Validation to Test (Day 153), **user state vectors $\mathbf{s}_u(t)$ are strictly preserved and continuous**. A user who completed 18 legitimate transactions during Train will have $N_u(t) = 18$ and an established $\bar{A}_u(t)$ on their first transaction in Validation. This eliminates artificial "cold-start" spikes at boundary lines while strictly preserving causality ($\text{history} < t_i$).

---

## 3. Transaction Amount Distribution (Lognormal Mixture)

Legitimate transaction amounts in UPI exhibit strong right-skewness and multimodality across retail micro-payments, peer splits, and major merchant transactions. Amount $X$ is generated from a **3-component Lognormal Mixture Model**:

$$p(X) = \sum_{k=1}^3 \pi_k \cdot \frac{1}{X \sigma_k \sqrt{2\pi}} \exp\left(-\frac{(\ln X - \mu_k)^2}{2\sigma_k^2}\right)$$

| Component | Share ($\pi_k$) | Log-Mean ($\mu_k$) | Log-Scale ($\sigma_k$) | Median (INR) | Typical Range (INR) | Typical Use Cases |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Micro / Daily Retail** | $0.55$ | $4.60$ | $0.75$ | ₹$99$ | ₹$15$ – ₹$450$ | Tea stalls, street food, bus/metro transit, bread/milk. |
| **Medium Commercial** | $0.35$ | $6.90$ | $0.85$ | ₹$992$ | ₹$350$ – ₹$4,500$ | Grocery marts, pharmacy, family dining, clothing. |
| **High Value / Transfers** | $0.10$ | $8.85$ | $0.95$ | ₹$6,974$ | ₹$3,000$ – ₹$85,000$ | Rent, consumer electronics, jewelry, college fees. |

### Statutory UPI Cap Constraint
In accordance with NPCI regulations, standard UPI transactions are constrained by an absolute statutory ceiling of ₹$100,000$ per transaction:
$$X_{\text{bounded}} = \min(X, 100000.00)$$

---

## 4. User Activity Heterogeneity & Pareto Density

Real-world consumer payments follow a power-law Pareto distribution: a minority of power users generate a significant portion of transactions.

### User Frequency Assignment
For each consumer $u \in \{1, \dots, 20000\}$, transaction frequency weight $w_u$ is sampled from a **Pareto Distribution**:
$$w_u \sim \text{Pareto}(\alpha = 2.1), \quad \text{normalized such that } \sum_{u=1}^{20000} N_u = 200,000$$

- **Casual / Inactive Users (Bottom 40%):** 1 to 4 transactions over 6 months (low baseline confidence, high cold-start prevalence).
- **Regular Users (Middle 45%):** 5 to 20 transactions over 6 months (solid rolling baseline).
- **Power Users (Top 15%):** 21 to 140+ transactions over 6 months (rich behavioral profiles, high velocity).

---

## 5. Telemetry Architecture: Application-Level vs. Simulated Network-Level

### 5.1 Application-Level Telemetry
Features directly observed by the Remitter PSP app SDK and Issuer Bank CBS:
- **Device & Client SDK:** `device_os`, `is_device_rooted`, `is_emulator`, `device_app_version_outdated`.
- **Network / Transport:** `network_type`, `is_vpn_or_proxy`, `ip_reputation_score`, `sim_card_carrier`.
- **Account Ledger:** `sender_balance_before`, `sender_account_age_days`, `sender_bank`.
- **Local History & Velocity:** All expanding averages and rolling window counts ($10\text{m}, 1\text{h}, 24\text{h}$) of the sender.

### 5.2 Simulated Network-Level Risk Telemetry
In an interbank payment architecture, the remitter bank has zero direct access to the beneficiary's private account ledger at another bank. However, the central clearing switch (NPCI) processes all interbank legs and maintains global network state.
- **`receiver_distinct_senders_last_24h`:** Simulates an interbank fan-in counter computed by the central switch across all issuing banks:
  $$F_r(t_i) = \Big| \big\{ \text{sender}_k : t_i - 24\text{h} \le t_k < t_i \land \text{receiver}_k = r \big\} \Big|$$
- **`receiver_inflow_to_outflow_ratio_24h`:** Simulates a central switch pass-through ratio modeling money laundering / rapid mule layering:
  $$R_r(t_i) = \frac{\sum_{k: \text{inflow}} \text{amount}_k}{\sum_{k: \text{outflow}} \text{amount}_k + 1.0}$$
  These two features are generated from the global master event stream, accurately representing centralized risk scores returned to the remitter bank in the pre-authorization message response (and supporting rapid mule layering detection in Scenario F08 across the controlled F01–F08 benchmark suite).

---

## 6. Financial Liquidity & Dynamic Balance Engine

Each consumer begins the simulation with an initial endowment $B_0 \sim \text{Lognormal}(\mu = 10.2, \sigma = 1.1)$ (median $\approx ₹27,000$, range $₹1,500$ to $₹350,000$).

### Causal Ledger Update Equation
For transaction $i$ of user $u$ occurring at time $t_i$:
$$B_{u}(t_i) = B_{u}(t_{i-1}) + \sum_{k} \text{Credit}_{u,k} - \text{Amount}_i$$

- **Salary Deposits:** Monthly credit injected between Day 1 and 3: $\text{Salary}_u \sim \text{Lognormal}(\mu = 10.5, \sigma = 0.8)$.
- **Account Draining in Fraud:** Fraudulent takeovers (F01) and anomalies (F04) deliberately target $\text{Amount}_i \in [0.75 \cdot B_u(t_i), 0.98 \cdot B_u(t_i)]$, consuming near-total liquidity without violating ledger feasibility.

---

## 7. Spatial Geography & Haversine Distance Mechanics

India's geographical space is modeled using actual latitude/longitude centroids for 10 major digital-payment states:

| State Code | Representative City | Latitude (°N) | Longitude (°E) | Digital Txn Weight |
| :--- | :--- | :---: | :---: | :---: |
| **MAHARASHTRA** | Mumbai / Pune | $19.0760$ | $72.8777$ | $0.18$ |
| **DELHI** | New Delhi | $28.6139$ | $77.2090$ | $0.14$ |
| **KARNATAKA** | Bengaluru | $12.9716$ | $77.5946$ | $0.14$ |
| **TAMIL_NADU** | Chennai | $13.0827$ | $80.2707$ | $0.11$ |
| **TELANGANA** | Hyderabad | $17.3850$ | $78.4867$ | $0.09$ |
| **GUJARAT** | Ahmedabad | $23.0225$ | $72.5714$ | $0.09$ |
| **UTTAR_PRADESH** | Lucknow / Noida | $26.8467$ | $80.9462$ | $0.09$ |
| **WEST_BENGAL** | Kolkata | $22.5726$ | $88.3639$ | $0.06$ |
| **RAJASTHAN** | Jaipur | $26.9124$ | $75.7873$ | $0.05$ |
| **ANDHRA_PRADESH** | Visakhapatnam | $17.6868$ | $83.2185$ | $0.05$ |

### Haversine Distance Formula
Given coordinates $(\phi_1, \lambda_1)$ and $(\phi_2, \lambda_2)$ in radians and Earth radius $R = 6,371 \text{ km}$:
$$d = 2R \arcsin \left(\sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos \phi_1 \cos \phi_2 \sin^2\left(\frac{\Delta \lambda}{2}\right)}\right)$$

### Physical Transit Velocity
Between consecutive transactions $i-1$ and $i$ of the same user:
$$v_{\text{transit}} = \frac{d(coord_{i-1}, coord_i)}{\max(\Delta t_{\text{hours}}, 0.0167)}$$

- **Legitimate Local Transit:** $v \le 80 \text{ km/h}$ (car, bus, local train).
- **Legitimate Domestic Flight:** $v \in [450, 750] \text{ km/h}$ with $\Delta t \ge 2.0 \text{ hours}$.
- **Impossible Velocity Anomaly (F07):** $v > 850 \text{ km/h}$ (e.g., $1,800 \text{ km}$ across states within 45 minutes $\rightarrow v = 2,400 \text{ km/h}$).

---

## 8. Feature Space Dimensionality & Quarantined Attributes

The mathematical formulation produces exactly **57 columns** per record:
- **47 Machine Learning Input Features:** All pre-authorization observable features (45 application-level + 2 simulated network-level risk telemetry features).
- **1 Target Variable:** `is_fraud` (0 = Genuine, 1 = Fraud).
- **9 Quarantined Non-ML Audit Metadata Attributes:** `transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`, `fraud_scenario`, `fraud_attribution_notes`, `simulation_split`, and `post_txn_status`.

