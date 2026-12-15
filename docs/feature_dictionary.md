# Comprehensive Feature Dictionary (`docs/feature_dictionary.md`)

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 1 — Architecture and Feature Specification  
**Version:** 2.1 (Research-Grade Simulation Framework)  
**Document:** `docs/feature_dictionary.md`  
**Date:** November 2026  
**Status:** Feature Specification Complete — 57 columns (47 ML Inputs, 1 Target, 9 Non-ML/Audit)

---

## 1. Feature Space Overview & Telemetry Framework

### 1.1 Summary Matrix by Category

| Feature Category | Total Columns | Telemetry Tier | Pre-Auth Available? | Allowed as ML Input? | Primary Analytical Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Transaction Information** | 7 | Application | 7 Yes / 0 No | **5 Yes** / 2 No (IDs/Timestamp) | Core transaction characteristics (value, hour, day, step). |
| **2. Sender & Receiver Context** | 6 | Application | 6 Yes / 0 No | **4 Yes** / 2 No (Entity IDs) | Payment flow, initiating channel, merchant sector. |
| **3. Account Information** | 5 | Application / CBS | 5 Yes / 0 No | **5 Yes** / 0 No | Liquidity, tenure, and interbank routing topology. |
| **4. Device Telemetry** | 5 | Application / SDK | 5 Yes / 0 No | **4 Yes** / 1 No (Device ID) | Hardware integrity, emulator, root/jailbreak indicators. |
| **5. Network Information** | 4 | Application / Net | 4 Yes / 0 No | **4 Yes** / 0 No | Cyber-threat signals, VPN/proxy, IP risk score. |
| **6. Geographic Information** | 5 | Application / Geo | 5 Yes / 0 No | **5 Yes** / 0 No | Spatial displacement, distance to home, velocity ($\text{km/h}$). |
| **7. Historical Behaviour** | 7 | Application / CBS | 7 Yes / 0 No | **7 Yes** / 0 No | Causal expanding user baseline amount, ratios, and count. |
| **8. Velocity Features** | 6 | Application / CBS | 6 Yes / 0 No | **6 Yes** / 0 No | Rolling time-window transaction counts and amount sums. |
| **9. Risk Indicators** | 7 | App + Central Switch | 7 Yes / 0 No | **7 Yes** / 0 No | Relational anomalies, central switch mule indicators, nocturnal. |
| **10. Target & Audit Info** | 5 | Simulation / Audit | 0 Yes / 5 No | **0 Yes** / 5 Excluded | Ground truth label, fraud scenario, post-auth outcome. |
| **Total** | **57** | **Hybrid Architecture** | **52 Yes / 5 No** | **47 ML Inputs / 10 Non-ML** | **Full 360° Real-Time Pre-Authorization Signal Set** |

### 1.2 Telemetry Tier Distinction: Application-Level vs. Simulated Network-Level
In an actual interbank UPI payment flow, an individual remitter bank's mobile application and Core Banking System (CBS) possess complete visibility into the sender's own device, IP, balance, and prior transactions. However, an issuing bank does **not** possess private visibility into a beneficiary's interbank account ledger at another financial institution.

To preserve strict domain authenticity:
- **Application-Level Telemetry (45 ML Features):** Telemetry directly observable by the remitter's mobile application SDK (e.g., device OS, jailbreak status, IP reputation, carrier, transaction amount, sender balance) and the remitter bank's historical transaction log for that specific user.
- **Simulated Network-Level Risk Telemetry (2 ML Features):** `receiver_distinct_senders_last_24h` and `receiver_inflow_to_outflow_ratio_24h`. These features model real-time, aggregated risk telemetry provided by a **central clearing switch (such as NPCI's central fraud monitoring system or an interbank risk intelligence consortium)** returned to the remitter bank during the pre-authorization protocol exchange. They simulate macro-network awareness of mule accounts and rapid money funnels without requiring the remitter bank to access raw interbank private ledgers.

### 1.3 Continuous Causal History Rule (No Partition Boundary Resets)
All features in **Category 7 (Historical Behaviour)** and **Category 8 (Velocity Features)** are generated continuously along the unbroken 180-day timeline ($4,320$ hours, January 1, 2024 to June 28, 2024 inclusive). **User histories are never reset at the Train/Validation or Validation/Test boundaries.** When evaluating a transaction occurring on Day 130 (Validation) or Day 160 (Test), the user's expanding average, prior transaction count, and rolling velocities causally incorporate all legitimate transactions completed strictly prior ($t_j < t_i$), exactly as in live banking production.

---

## 2. Category 1: Transaction Information

### 2.1 `transaction_id`
- **Telemetry Tier:** Application-Level Telemetry (System Generated).
- **Data Type:** `string` (Alphanumeric).
- **Description:** Unique system transaction tracking identifier formatted as `TXN` followed by a zero-padded 8-digit sequence number.
- **Example Values:** `"TXN00000001"`, `"TXN00142850"`, `"TXN00200000"`.
- **Generation Methodology:** Sequential counter incremented deterministically from $1$ to $200,000$ after chronological event sorting.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **No** (High-cardinality unique primary key; dropped to prevent tree overfitting).

### 2.2 `timestamp`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `datetime` (ISO 8601 string: `YYYY-MM-DD HH:MM:SS`).
- **Description:** Wall-clock timestamp when the transaction authorization request hit the Remitter Payment Service Provider (PSP).
- **Example Values:** `"2024-01-01 08:14:22"`, `"2024-03-15 14:32:05"`, `"2024-06-28 23:55:10"`.
- **Generation Methodology:** Non-homogeneous Poisson arrival process across 180 simulation days ($4,320$ hours) spanning `2024-01-01 00:00:00` to `2024-06-28 23:59:59` inclusive.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **No** (Direct timestamps cause temporal memorization; decomposed into relative cyclical features below).

### 2.3 `step`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` ($0 \le \text{step} \le 4319$).
- **Description:** Elapsed integer simulation hour since epoch start ($t_0 = \text{2024-01-01 00:00:00}$).
- **Example Values:** `0`, `142`, `1845`, `4319`.
- **Generation Methodology:** $\text{step} = \lfloor (\text{timestamp} - t_0) / 3600 \rfloor$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Continuous longitudinal trend baseline; scaled via RobustScaler fit strictly on training set).

### 2.4 `hour_of_day`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` ($0$ to $23$).
- **Description:** Hour of the day when transaction was initiated in Indian Standard Time (IST).
- **Example Values:** `0`, `9`, `14`, `21`, `23`.
- **Generation Methodology:** Extracted directly from `timestamp.dt.hour`.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Diurnal behavioral baseline).

### 2.5 `day_of_week`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` ($0$ to $6$, where $0$ = Monday, $6$ = Sunday).
- **Description:** Day of the week on which the transaction occurred.
- **Example Values:** `0` (Monday), `4` (Friday), `5` (Saturday), `6` (Sunday).
- **Generation Methodology:** Extracted directly from `timestamp.dt.dayofweek`.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Weekly seasonal cycle).

### 2.6 `is_weekend`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary indicator denoting whether transaction occurred on a weekend (Saturday or Sunday).
- **Example Values:** `0` (Weekday), `1` (Weekend).
- **Generation Methodology:** $1$ if `day_of_week` $\in \{5, 6\}$, else $0$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Consumer spending lifestyle shift indicator).

### 2.7 `amount`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Monetary transaction value requested for debit.
- **Example Values:** `45.00`, `250.50`, `1499.00`, `12500.00`, `85000.00`.
- **Generation Methodology:** Sampled from mixture of lognormal distributions parameterized by user income tier and merchant category, with occasional rapid smurfing and high-value fraud injections.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Core financial predictor).

---

## 3. Category 2: Sender & Receiver Context

### 3.1 `sender_id`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `string` (Alphanumeric).
- **Description:** Unique identifier of the initiating consumer account.
- **Example Values:** `"U00001"`, `"U07452"`, `"U20000"`.
- **Generation Methodology:** Sampled from population of 20,000 synthetic consumer profiles.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **No** (High cardinality categorical; used strictly for stateful causal aggregation).

### 3.2 `receiver_id`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `string` (Alphanumeric).
- **Description:** Unique identifier of the beneficiary entity (consumer or merchant).
- **Example Values:** `"U04512"` (Peer user), `"M01205"` (Merchant).
- **Generation Methodology:** Assigned based on transaction topology (P2P vs P2M).
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **No** (High cardinality; used for counterparty feature calculation).

### 3.3 `transaction_type`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `string` (Categorical).
- **Description:** UPI payment modality protocol.
- **Example Values:** `"P2P"` (Peer to Peer), `"P2M"` (Peer to Merchant), `"BILL_PAYMENT"`, `"COLLECT_REQUEST"`.
- **Generation Methodology:** Categorical sampling based on realistic market shares: P2P (~45%), P2M (~40%), Bill Payment (~10%), Collect (~5%).
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 3.4 `channel`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `string` (Categorical).
- **Description:** UPI interface mechanism used to trigger authorization.
- **Example Values:** `"APP_PAY"` (Native PSP App), `"QR_CODE"` (Dynamic/Static QR scan), `"INTENT"` (Merchant deep-link), `"COLLECT_MANDATE"` (Beneficiary pull request).
- **Generation Methodology:** Assigned based on transaction type and merchant integration mode.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 3.5 `merchant_category`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `string` (Categorical).
- **Description:** Merchant Category Code (MCC) grouping describing recipient's commercial sector.
- **Example Values:** `"GROCERY"`, `"FOOD_DINING"`, `"SHOPPING"`, `"FUEL"`, `"UTILITIES"`, `"TRAVEL"`, `"ELECTRONICS"`, `"GAMING_CRYPTO"`, `"HEALTHCARE"`, `"PEER_TRANSFER"`.
- **Generation Methodology:** Deterministically assigned from merchant profile for P2M; set to `"PEER_TRANSFER"` for all P2P transactions.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 3.6 `receiver_is_merchant`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary indicator confirming whether counterparty is a verified commercial merchant ($1$) or an individual ($0$).
- **Example Values:** `0` (Consumer peer), `1` (Registered Merchant).
- **Generation Methodology:** $1$ if `receiver_id` starts with `"M"`, else $0$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Clear topological risk signal).

---

## 4. Category 3: Account Information

### 4.1 `sender_account_age_days`
- **Telemetry Tier:** Application-Level Telemetry (Issuer CBS).
- **Data Type:** `integer`.
- **Description:** Number of calendar days elapsed since sender enrolled their UPI VPA with the issuing bank.
- **Example Values:** `3`, `45`, `365`, `1240`.
- **Generation Methodology:** $t_{\text{current}} - t_{\text{onboarding}}$, where onboarding dates are sampled uniformly between 10 and 1,500 days prior to simulation start.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Mule and synthetic identity detector).

### 4.2 `sender_bank`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `string` (Categorical).
- **Description:** Remitter's underlying bank holding the debited savings/current account.
- **Example Values:** `"SBI"`, `"HDFC"`, `"ICICI"`, `"AXIS"`, `"PNB"`, `"KOTAK"`, `"YES_BANK"`, `"INDUSIND"`.
- **Generation Methodology:** Sampled according to Indian retail banking deposit market shares.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 4.3 `receiver_bank`
- **Telemetry Tier:** Application-Level Telemetry (Interbank Directory).
- **Data Type:** `string` (Categorical).
- **Description:** Beneficiary acquiring bank routing the credited funds.
- **Example Values:** `"SBI"`, `"HDFC"`, `"ICICI"`, `"AXIS"`, `"PNB"`, `"KOTAK"`, `"YES_BANK"`, `"INDUSIND"`.
- **Generation Methodology:** Sampled according to recipient bank assignment in entity graph.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 4.4 `is_interbank`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary flag indicating whether payment crosses distinct financial institutions ($1$) or is intrabank on-us ($0$).
- **Example Values:** `0` (e.g., HDFC to HDFC), `1` (e.g., SBI to ICICI).
- **Generation Methodology:** $1$ if `sender_bank != receiver_bank`, else $0$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Interbank routing complexity signal).

### 4.5 `sender_balance_before`
- **Telemetry Tier:** Application-Level Telemetry (Issuer CBS).
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Sender's available ledger balance immediately prior to processing the debit request.
- **Example Values:** `1420.50`, `8500.00`, `45230.10`, `180450.00`.
- **Generation Methodology:** Stateful balance ledger tracking cumulative credits and debits per user starting from a lognormal endowment ($\mu = 10.0, \sigma = 1.2$).
- **Available Before Authorization:** Yes (Known immediately to Remitter Bank CBS).
- **Allowed as ML Input:** **Yes** (Primary liquidity indicator).

---

## 5. Category 4: Device Telemetry

### 5.1 `device_id`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK).
- **Data Type:** `string` (Hardware Hash).
- **Description:** Pseudonymous alphanumeric hash representing the mobile device hardware fingerprint.
- **Example Values:** `"DEV_9F2A18C3"`, `"DEV_4B71E09A"`.
- **Generation Methodology:** Assigned to user profile with 85% fidelity to primary device, 15% secondary device switching.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **No** (High cardinality identifier; decomposed into device velocity and risk flags).

### 5.2 `device_os`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK).
- **Data Type:** `string` (Categorical).
- **Description:** Operating system of the client mobile device.
- **Example Values:** `"ANDROID"`, `"IOS"`, `"WEB"`.
- **Generation Methodology:** Indian smartphone market distribution: Android (~80%), iOS (~17%), Web/Browser (~3%).
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 5.3 `is_device_rooted`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK).
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Hardware integrity signal indicating whether device has superuser root permissions or iOS jailbreak enabled.
- **Example Values:** `0` (Secure/Standard), `1` (Rooted/Jailbroken).
- **Generation Methodology:** Baseline 1.5% in genuine users (developers/power users); elevated to 35% in automated device fraud (F06).
- **Available Before Authorization:** Yes (Reported in UPI client app initialization handshake).
- **Allowed as ML Input:** **Yes** (Cybersecurity risk factor).

### 5.4 `is_emulator`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK).
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary indicator flagging execution within a software emulator (e.g., Bluestacks, QEMU, Android Studio AVD).
- **Example Values:** `0` (Physical phone), `1` (Virtual emulator).
- **Generation Methodology:** Near-zero (0.1%) in genuine population; prevalent (40%) in scripted fraud attacks.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Bot / headless attack detection).

### 5.5 `device_app_version_outdated`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK).
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary indicator flagging that the UPI client application is $> 3$ major releases behind current security patch.
- **Example Values:** `0` (Current patch), `1` (Outdated app build).
- **Generation Methodology:** Sampled with 8% probability in genuine users; 30% in account takeover/mule scenarios.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Vulnerability indicator).

---

## 6. Category 5: Network Information

### 6.1 `network_type`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK).
- **Data Type:** `string` (Categorical).
- **Description:** Telecommunications data bearer actively carrying the transaction packet.
- **Example Values:** `"4G"`, `"5G"`, `"WIFI"`, `"3G"`.
- **Generation Methodology:** Categorical distribution: 4G (55%), 5G (30%), WiFi (12%), 3G (3%).
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 6.2 `is_vpn_or_proxy`
- **Telemetry Tier:** Application-Level Telemetry (Gateway / IP Intelligence).
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary flag indicating that the initiating IP belongs to a commercial VPN, Tor exit node, or hosting datacenter.
- **Example Values:** `0` (Standard residential/cellular IP), `1` (VPN/Proxy/Datacenter).
- **Generation Methodology:** Baseline 2.0% in genuine tech-savvy users; elevated to 45% in geographic anomaly (F07) and ATO (F01).
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Network masking detection).

### 6.3 `ip_reputation_score`
- **Telemetry Tier:** Application-Level Telemetry (Gateway / IP Threat Intel).
- **Data Type:** `float` (Continuous range: $0.0$ to $1.0$, where $1.0$ is highest threat).
- **Description:** Normalized threat intelligence score calculated from IP blacklist history and abusive subnet activity.
- **Example Values:** `0.02`, `0.15`, `0.48`, `0.89`.
- **Generation Methodology:** Beta distribution $\text{Beta}(\alpha=1.2, \beta=8.0)$ for genuine (skewed toward 0.0); $\text{Beta}(\alpha=6.0, \beta=2.0)$ for fraud.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Continuous risk feature).

### 6.4 `sim_card_carrier`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK).
- **Data Type:** `string` (Categorical).
- **Description:** Cellular network provider associated with the user's bound mobile phone number.
- **Example Values:** `"JIO"`, `"AIRTEL"`, `"VI"`, `"BSNL"`, `"OTHER"`.
- **Generation Methodology:** Market shares: Jio (44%), Airtel (36%), Vi (14%), BSNL (5%), Other (1%).
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

---

## 7. Category 6: Geographic Information

### 7.1 `sender_state`
- **Telemetry Tier:** Application-Level Telemetry (GeoIP / GPS).
- **Data Type:** `string` (Categorical).
- **Description:** Indian state/union territory where payment was initiated.
- **Example Values:** `"MAHARASHTRA"`, `"DELHI"`, `"KARNATAKA"`, `"TAMIL_NADU"`, `"UTTAR_PRADESH"`, `"GUJARAT"`, `"WEST_BENGAL"`, `"TELANGANA"`, `"RAJASTHAN"`, `"ANDHRA_PRADESH"`, `"OTHER"`.
- **Generation Methodology:** Spatial distribution based on state GDP and digital payment adoption.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (One-hot encoded).

### 7.2 `geo_distance_from_home_km`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Kilometers, rounded to 2 decimal places).
- **Description:** Haversine great-circle distance between transaction coordinates and user's registered home cluster.
- **Example Values:** `1.45`, `8.20`, `35.60`, `450.25`, `1820.00`.
- **Generation Methodology:** Haversine formula on latitude/longitude coordinates; genuine users exhibit exponential decay around home cluster ($\mu = 12 \text{ km}$), with 5% domestic travel.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Spatial displacement signal).

### 7.3 `geo_distance_from_last_txn_km`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Kilometers, rounded to 2 decimal places).
- **Description:** Haversine distance between current transaction and the sender's immediately preceding transaction.
- **Example Values:** `0.00`, `3.50`, `18.20`, `850.40`.
- **Generation Methodology:** Causal lookback to $(lat_{i-1}, lon_{i-1})$ for the same `sender_id`. For first transactions, defaults to $0.0$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Locational velocity tracking).

### 7.4 `speed_from_last_txn_kmh`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Kilometers per hour, rounded to 1 decimal place).
- **Description:** Implied physical transit velocity between consecutive transactions: $\text{distance} / \Delta t$.
- **Example Values:** `0.0`, `15.4`, `65.2`, `450.0`, `1250.0`.
- **Generation Methodology:** $\text{geo\_distance\_from\_last\_txn\_km} / \max(\Delta t_{\text{hours}}, 0.0167)$ (capped at 1 minute resolution). Speeds $> 800 \text{ km/h}$ indicate impossible physical velocity (teleportation/credential sharing).
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (High-precision geographic anomaly signal).

### 7.5 `is_unusual_location`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Flag set to $1$ if current geohash falls outside user's top 3 historically visited geohash centroids.
- **Example Values:** `0` (Frequent home/work zone), `1` (Unfamiliar location).
- **Generation Methodology:** Evaluated causal-chronologically against user's prior coordinate cluster history.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Out-of-pattern location indicator).

---

## 8. Category 7: Historical Behaviour (Causal Sender Profiles)

All features in this category are calculated strictly from transactions occurring **strictly prior to the current transaction** ($t_j < t_i$) and flow continuously across partition boundaries without artificial resets.

### 8.1 `sender_historical_txn_count`
- **Telemetry Tier:** Application-Level Telemetry (Issuer CBS Ledger).
- **Data Type:** `integer`.
- **Description:** Cumulative count of transactions completed by this sender prior to the current authorization request.
- **Example Values:** `0` (First-time user), `1`, `14`, `89`.
- **Generation Methodology:** `df.groupby("sender_id").cumcount()` after chronological sorting across the unbroken timeline.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Sender profile maturity).

### 8.2 `sender_historical_avg_amount`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Causal expanding mean amount of all prior transactions by this sender.
- **Example Values:** `0.00` (First transaction), `350.40`, `1825.50`.
- **Generation Methodology:** `grouped["amount"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.0)`.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (User spending baseline).

### 8.3 `sender_historical_std_amount`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Causal standard deviation of prior transaction amounts for this sender.
- **Example Values:** `0.00`, `145.20`, `1250.80`.
- **Generation Methodology:** `grouped["amount"].transform(lambda s: s.shift(1).expanding().std()).fillna(0.0)`.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Spending volatility baseline).

### 8.4 `sender_historical_max_amount`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Highest single transaction amount previously executed by this sender.
- **Example Values:** `0.00`, `1500.00`, `25000.00`.
- **Generation Methodology:** `grouped["amount"].transform(lambda s: s.shift(1).expanding().max()).fillna(0.0)`.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Historical ceiling indicator).

### 8.5 `amount_to_historical_avg_ratio`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Ratio, rounded to 4 decimal places).
- **Description:** Current transaction value relative to user's historical average: $\text{amount} / (\text{sender\_historical\_avg\_amount} + 1.0)$.
- **Example Values:** `0.8540`, `1.0250`, `4.8500`, `18.5200`.
- **Generation Methodology:** Direct quotient with $+1.0$ denominator regularization for new accounts.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Relative ticket size anomaly).

### 8.6 `amount_to_historical_max_ratio`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Ratio, rounded to 4 decimal places).
- **Description:** Current transaction value relative to user's prior maximum: $\text{amount} / (\text{sender\_historical\_max\_amount} + 1.0)$.
- **Example Values:** `0.3500`, `0.9500`, `1.4500`, `3.8000`.
- **Generation Methodology:** Direct quotient with $+1.0$ regularization. Values $> 1.0$ mark unprecedented high-value transactions.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Breakout transaction detector).

### 8.7 `balance_utilization_ratio`
- **Telemetry Tier:** Application-Level Telemetry (Issuer CBS).
- **Data Type:** `float` (Ratio, rounded to 4 decimal places).
- **Description:** Fraction of available balance consumed by this debit: $\text{amount} / (\text{sender\_balance\_before} + 1.0)$.
- **Example Values:** `0.0245`, `0.1500`, `0.8500`, `0.9995`.
- **Generation Methodology:** Direct pre-auth calculation. High values ($\approx 1.0$) indicate aggressive account draining.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Account drainage indicator).

---

## 9. Category 8: Velocity Features (Causal Rolling Time Windows)

High-frequency fraud patterns (such as F03 Rapid Smurfing and F01 Account Takeover) execute multiple payments in rapid bursts. All windows are evaluated backwards from current $t_i$: $[t_i - \Delta t, t_i)$.

### 9.1 `txn_count_last_10m`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer`.
- **Description:** Number of successful transactions initiated by the sender within the preceding 10 minutes.
- **Example Values:** `0`, `1`, `3`, `7`.
- **Generation Methodology:** Rolling time index lookup over causal sender event buffer.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Burst rate detector).

### 9.2 `txn_amount_sum_last_10m`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Total cumulative rupees debited from sender within the preceding 10 minutes.
- **Example Values:** `0.00`, `450.00`, `14500.00`.
- **Generation Methodology:** Rolling sum over $[t_i - 10\text{m}, t_i)$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Rapid capital flight detector).

### 9.3 `txn_count_last_1h`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer`.
- **Description:** Number of transactions initiated by the sender within the preceding 60 minutes.
- **Example Values:** `0`, `1`, `4`, `12`.
- **Generation Methodology:** Rolling time index lookup over $[t_i - 1\text{h}, t_i)$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Hourly velocity spike).

### 9.4 `txn_amount_sum_last_1h`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Total cumulative rupees debited from sender within the preceding 60 minutes.
- **Example Values:** `0.00`, `1250.00`, `48000.00`.
- **Generation Methodology:** Rolling sum over $[t_i - 1\text{h}, t_i)$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Hourly velocity volume).

### 9.5 `txn_count_last_24h`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer`.
- **Description:** Number of transactions initiated by the sender within the preceding 24 hours.
- **Example Values:** `1`, `3`, `8`, `25`.
- **Generation Methodology:** Rolling time index lookup over $[t_i - 24\text{h}, t_i)$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Daily quota exhaustion tracking).

### 9.6 `txn_amount_sum_last_24h`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `float` (Rounded to 2 decimal places, INR).
- **Description:** Total cumulative rupees debited from sender within the preceding 24 hours.
- **Example Values:** `150.00`, `2450.00`, `95000.00`.
- **Generation Methodology:** Rolling sum over $[t_i - 24\text{h}, t_i)$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Daily cumulative velocity).

---

## 10. Category 9: Risk Indicators & Counterparty Relationships

### 10.1 `is_first_interaction_with_receiver`
- **Telemetry Tier:** Application-Level Telemetry (Remitter Graph).
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary indicator set to $1$ if sender has never transferred money to this specific `receiver_id` prior to this transaction.
- **Example Values:** `0` (Repeat merchant/friend), `1` (New recipient).
- **Generation Methodology:** Dynamic state lookup in sender counterparty contact graph.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Counterparty relationship novelty).

### 10.2 `receiver_age_days`
- **Telemetry Tier:** Simulated Network-Level Risk Telemetry (Central Switch Directory).
- **Data Type:** `integer`.
- **Description:** Number of days elapsed since the recipient VPA account was first registered in the central UPI network directory.
- **Example Values:** `1`, `14`, `120`, `750`.
- **Generation Methodology:** Looked up from global recipient registry at time $t_i$.
- **Available Before Authorization:** Yes (Interbank directory query returns account age metadata).
- **Allowed as ML Input:** **Yes** (Fresh mule account detector).

### 10.3 `receiver_distinct_senders_last_24h`
- **Telemetry Tier:** **Simulated Network-Level Risk Telemetry (Central Switch / NPCI Interbank Intelligence).**
- **Data Type:** `integer`.
- **Description:** Number of unique distinct consumers across all remitter banks who sent funds to this recipient within the preceding 24 hours.
- **Operational Justification:** An individual issuing bank cannot see transfers made to this beneficiary from customer accounts at other banks. This feature models a platform-wide risk score calculated by the central clearing switch and returned to the issuer during pre-authorization.
- **Example Values:** `1` (Standard peer), `8` (Small shop), `85` (Mule funnel / Large merchant).
- **Generation Methodology:** Causal rolling set cardinality on recipient incoming network ledger.
- **Available Before Authorization:** Yes (Available via central NPCI switch directory).
- **Allowed as ML Input:** **Yes** (Mule funneling fan-in detector).

### 10.4 `receiver_inflow_to_outflow_ratio_24h`
- **Telemetry Tier:** **Simulated Network-Level Risk Telemetry (Central Switch / NPCI Interbank Intelligence).**
- **Data Type:** `float` (Ratio, rounded to 4 decimal places).
- **Description:** Ratio of total incoming funds to outgoing funds for this recipient across the entire banking network over the past 24 hours: $\text{inflow} / (\text{outflow} + 1.0)$.
- **Operational Justification:** Models central clearing switch detection of rapid money pass-through (layering). In mule operations, money deposited by victims is withdrawn or forwarded within minutes, driving the ratio close to zero.
- **Example Values:** `0.0520` (Rapid pass-through / Layering), `1.0250` (Balanced), `25.4000` (Accumulating merchant).
- **Generation Methodology:** Evaluated causal-chronologically from recipient's 24h network-wide clearing log.
- **Available Before Authorization:** Yes (Returned as a consortium risk score).
- **Allowed as ML Input:** **Yes** (Money mule layering signature).

### 10.5 `is_nocturnal_transaction`
- **Telemetry Tier:** Application-Level Telemetry.
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary indicator flagging payments executed during sleeping hours ($23:00$ to $05:00$ IST).
- **Example Values:** `0` (Daytime/Evening), `1` (Nocturnal).
- **Generation Methodology:** $1$ if `hour_of_day` $\in [23, 0, 1, 2, 3, 4]$, else $0$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Off-hours anomaly signal).

### 10.6 `is_new_device_for_user`
- **Telemetry Tier:** Application-Level Telemetry (Client SDK / Auth Server).
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Binary indicator set to $1$ if current `device_id` has never been seen in the historical transaction log for this `sender_id`.
- **Example Values:** `0` (Known device), `1` (New device).
- **Generation Methodology:** Stateful lookup against user's past device set: $device_i \notin \mathcal{D}_{\text{user}}(t < t_i)$.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Account takeover hardware indicator).

### 10.7 `device_distinct_users_count`
- **Telemetry Tier:** Application-Level Telemetry (Auth Server Hardware Index).
- **Data Type:** `integer`.
- **Description:** Total number of distinct user accounts accessed from this exact mobile device fingerprint over the past 7 days.
- **Example Values:** `1` (Standard single-user phone), `2` (Shared family device), `9` (Fraud bot farm device).
- **Generation Methodology:** Rolling 7-day distinct user count per `device_id`.
- **Available Before Authorization:** Yes.
- **Allowed as ML Input:** **Yes** (Fraud ring / device farm detector).

---

## 11. Category 10: Target & Simulation Audit Information (STRICTLY EXCLUDED FROM ML)

> [!CAUTION]
> Every feature in this category is **quarantined from the ML input feature matrix**. They exist solely for training supervision, scenario evaluation, and audit governance.

### 11.1 `is_fraud`
- **Data Type:** `integer` (Binary: $0$ or $1$).
- **Description:** Ground-truth classification target label. $0$ = Genuine transaction, $1$ = Fraudulent transaction.
- **Example Values:** `0`, `1`.
- **Generation Methodology:** Assigned by latent simulation engine based on stochastic execution of fraud scenarios F01–F08.
- **Available Before Authorization:** No (Ground-truth audit).
- **Allowed as ML Input:** **No (Target Variable — Prediction Goal)**.

### 11.2 `fraud_scenario`
- **Data Type:** `string` (Categorical Audit Tag).
- **Description:** Specific fraud taxonomy scenario responsible for generating this record.
- **Example Values:** `"NONE"` (Genuine), `"F01_ACCOUNT_TAKEOVER"`, `"F02_UPI_PHISHING"`, `"F03_RAPID_SMURFING"`, `"F04_AMOUNT_ANOMALY"`, `"F05_NEW_RECEIVER_FRAUD"`, `"F06_DEVICE_FRAUD"`, `"F07_GEOGRAPHIC_ANOMALY"`, `"F08_MULE_ACCOUNT"`.
- **Generation Methodology:** Generated by scenario injector for auditability.
- **Quarantine Guarantee:** Excluded programmatically in preprocessing pipeline (`drop_cols`). Must never be encoded or fed into training.
- **Available Before Authorization:** No.
- **Allowed as ML Input:** **No (Target Leakage / Audit Metadata)**.

### 11.3 `fraud_attribution_notes`
- **Data Type:** `string` (Text).
- **Description:** Human-readable forensic summary documenting the simulated anomaly characteristics.
- **Example Values:** `"Legitimate grocery purchase"`, `"F01: New device DEV_8F + nocturnal 02:45 + 14.5x avg amount"`, `"F07: Transit speed 980 km/h from Mumbai to Delhi in 45m"`.
- **Generation Methodology:** Formatted log string compiled by scenario simulator.
- **Quarantine Guarantee:** Excluded programmatically in preprocessing pipeline (`drop_cols`).
- **Available Before Authorization:** No.
- **Allowed as ML Input:** **No (Audit Metadata)**.

### 11.4 `simulation_split`
- **Data Type:** `string` (Categorical).
- **Description:** Assigned chronological partition for model training, tuning, and generalization assessment.
- **Example Values:** `"TRAIN"` (Days 0–126), `"VAL"` (Days 126–153), `"TEST"` (Days 153–180).
- **Generation Methodology:** Deterministically assigned based on transaction timestamp relative to the 70:15:15 chronological boundaries.
- **Available Before Authorization:** No.
- **Allowed as ML Input:** **No (Dataset Split Metadata)**.

### 11.5 `post_txn_status`
- **Data Type:** `string` (Categorical).
- **Description:** Final settlement status resulting from payment switch execution.
- **Example Values:** `"AUTHORIZED_CLEARED"`, `"DECLINED_INSUFFICIENT_FUNDS"`, `"BLOCKED_BANK_SECURITY"`.
- **Generation Methodology:** Determined by banking switch execution logic after authorization decision.
- **Available Before Authorization:** No (Post-transaction event).
- **Allowed as ML Input:** **No (Post-Transaction Leakage)**.
