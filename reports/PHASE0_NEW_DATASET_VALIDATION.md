# PHASE 0: New Dataset Validation and Authenticity Audit

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Evaluated Dataset:** [`dataset/external/upi_transactions_2024_raw.csv`](dataset/external/upi_transactions_2024_raw.csv) (`250,000` records × `17` columns)  
**Evaluated External Repository:** [`dataset/external/upi-transaction-forensics-main/`](dataset/external/upi-transaction-forensics-main/README.md)  
**Existing Project Dataset (Baseline Reference):** `dataset/upi_transactions.csv` (`100,000` synthetic records × `11` columns)  
**Audit Date:** November 12, 2026  
**Audit Mode:** Strictly Read-Only Validation (no existing datasets, scripts, models, thresholds, or previous phase reports were modified)

---

## 1. Executive Summary

> [!CAUTION]
> **FINAL VERDICT — CATEGORY C: NOT SUITABLE FOR THIS PROJECT.**
>
> Although [`dataset/external/upi_transactions_2024_raw.csv`](dataset/external/upi_transactions_2024_raw.csv) is technically clean (`0` nulls, `0` duplicates, `250,000` unique IDs) and adopts realistic Indian UPI terminology (`P2P`, `P2M`, Indian banks, Indian states), forensic statistical testing proves two disqualifying defects:
> 1. **Zero Learnable Fraud Signal (`ROC-AUC ≈ 0.50`):** The `fraud_flag` target (`480` frauds, `0.1920%`) appears independently/randomly assigned across all dimensions. Univariate hypothesis tests (`amount (INR)` Mann–Whitney $U$ $p = 0.9911$, KS $p = 0.4842$, univariate ROC-AUC $= 0.49985$; category/bank/device/network/state/hour $\chi^2$ $p \in [0.12, 0.97]$) and five baseline classifiers (`LogisticRegression`, `RandomForest`, `LightGBM`, `XGBoost`, `CatBoost`) all score at random chance (**Test ROC-AUC `0.4607`–`0.5030`**).
> 2. **Severe Structural Incompatibility with Our 41-Feature Pipeline (`33 / 41` Features Uncomputable):** The dataset contains **no sender/user identifier** and **no account balance columns** (`oldbalanceOrg`), making all causal sender-history profiling, `balance_ratio_org`, 4 of 5 Phase 4 Robust/Standard Z-score features, and all Phase 4 `SVDUserProfiler` features impossible to compute.

Even secondary usage for **Exploratory Data Analysis (Category B)** is strictly limited to UI/schema prototyping because the dataset's marginal distributions, domain cross-tabs (`P2P` with retail `merchant_category`; `P2M`/`Bill Payment`/`Recharge` with `receiver_age_group`), and missing leap-day (`2024-12-31`) expose it as a **synthetic independent-column generator**, not real NPCI/UPI telemetry.

---

## 2. Task 1: Dataset Integrity & Statistics

### 2.1 File & Structural Overview

- **SHA-256 Hash (`dataset/external/upi_transactions_2024_raw.csv`):** `8e46a45fd12c3e9e75a7cf1ac73604bdd9b2bd72859e3374d0153256ac4c89b6` (`29,811,789` bytes)
- **Match with Repository Raw Copy:** Byte-for-byte identical (`Exact byte match: True`) to `dataset/external/upi-transaction-forensics-main/data/upi_transactions_2024_raw.csv`.
- **Dimensions:** **`250,000` rows × `17` columns**
- **Missing Values:** `0` nulls across all 17 columns (`0` unparseable timestamps)
- **Duplicate Rows:** `0` exact duplicate rows (`0` duplicates even when excluding `transaction id`; `2` coincident `(timestamp, amount (INR))` pairs)
- **Duplicate Transaction IDs:** `0` (`250,000` unique IDs strictly ordered `TXN0000000001` through `TXN0000250000`)
- **Timestamp & Date Range:**
  - **Minimum:** `2024-01-01 00:05:10`
  - **Maximum:** `2024-12-30 23:55:40`
  - **Unique Calendar Dates:** `365` days (**`2024-12-31` is missing** in leap year 2024)
  - **Chronological Row Ordering:** **Not sorted** in raw CSV (`is_monotonic_increasing = False`; Spearman correlation between sequential ID number and timestamp $\rho = 0.00017, p = 0.9321$).

### 2.2 Class Distribution

| Class | Label (`fraud_flag`) | Count | Share (%) | Imbalance Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Genuine** | `0` | `249,520` | `99.8080%` | `519.83 : 1` |
| **Fraud** | `1` | `480` | `0.1920%` | `1` |
| **Total** | — | **`250,000`** | **`100.0000%`** | — |

### 2.3 Schema, Data Types & Categorical Cardinality

| # | Column Name | Dtype | Nulls | Unique Count | Observed Values / Summary Range |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `transaction id` | `str` | `0` | `250,000` | Sequential `TXN0000000001` – `TXN0000250000` |
| 2 | `timestamp` | `str` | `0` | — | `2024-01-01 00:05:10` – `2024-12-30 23:55:40` |
| 3 | `transaction type` | `str` | `0` | `4` | `Bill Payment`, `P2M`, `P2P`, `Recharge` |
| 4 | `merchant_category` | `str` | `0` | `10` | `Education`, `Entertainment`, `Food`, `Fuel`, `Grocery`, `Healthcare`, `Other`, `Shopping`, `Transport`, `Utilities` |
| 5 | `amount (INR)` | `int64` | `0` | — | Min `10`, Q1 `288`, Median `629`, Mean `1,311.76`, Q3 `1,596`, Max `42,099` (`0` rows $\le 0$) |
| 6 | `transaction_status` | `str` | `0` | `2` | `FAILED`, `SUCCESS` |
| 7 | `sender_age_group` | `str` | `0` | `5` | `18-25`, `26-35`, `36-45`, `46-55`, `56+` |
| 8 | `receiver_age_group` | `str` | `0` | `5` | `18-25`, `26-35`, `36-45`, `46-55`, `56+` |
| 9 | `sender_state` | `str` | `0` | `10` | `Andhra Pradesh`, `Delhi`, `Gujarat`, `Karnataka`, `Maharashtra`, `Rajasthan`, `Tamil Nadu`, `Telangana`, `Uttar Pradesh`, `West Bengal` |
| 10 | `sender_bank` | `str` | `0` | `8` | `Axis`, `HDFC`, `ICICI`, `IndusInd`, `Kotak`, `PNB`, `SBI`, `Yes Bank` |
| 11 | `receiver_bank` | `str` | `0` | `8` | `Axis`, `HDFC`, `ICICI`, `IndusInd`, `Kotak`, `PNB`, `SBI`, `Yes Bank` |
| 12 | `device_type` | `str` | `0` | `3` | `Android`, `Web`, `iOS` |
| 13 | `network_type` | `str` | `0` | `4` | `3G`, `4G`, `5G`, `WiFi` |
| 14 | `fraud_flag` | `int64` | `0` | `2` | `0`, `1` |
| 15 | `hour_of_day` | `int64` | `0` | `24` | `0` – `23` (100% derived from `timestamp`) |
| 16 | `day_of_week` | `str` | `0` | `7` | `Monday` – `Sunday` (100% derived from `timestamp`) |
| 17 | `is_weekend` | `int64` | `0` | `2` | `0`, `1` (100% derived from `timestamp`) |

---

## 3. Task 2: Source Authenticity & Repository Findings

### 3.1 Verified Local Repository Findings vs. Unverified Claims

| Provenance Question | Evidence & Verification Status | Source |
| :--- | :--- | :--- |
| **Original Dataset Source** | Attributed by the repository to a public Kaggle dataset (`upi_transactions_2024.csv`). Web search corroborates the schema and `250k` rows match Kaggle's popular *"UPI Transactions 2024 Dataset"*. | [`README.md`](dataset/external/upi-transaction-forensics-main/README.md#L3-L4), [`data_loader.py`](dataset/external/upi-transaction-forensics-main/data_loader.py#L3) |
| **Original Download URL** | **Not recorded anywhere in local files.** Zero `http`/`https` URLs, Kaggle slugs, or GitHub URLs appear in [`upi-transaction-forensics-main/`](dataset/external/upi-transaction-forensics-main/README.md); exact GitHub repo slug `"upi-transaction-forensics"` returned no public match via web search (likely local/private archive). | Full inspection of all 11 repo source files + web search |
| **Dataset-Generation Scripts** | **No raw CSV generator script exists in the external repo.** Only downstream pipeline scripts exist (`data_loader.py`, `data_cleaner.py`, `feature_engineer.py`, `fraud_model.py`, `segment_clustering.py`, `simulator.py`, `main.py`, `dashboard.py`) plus pre-built intermediate CSVs in `data/`. | [`config.py`](dataset/external/upi-transaction-forensics-main/config.py), [`main.py`](dataset/external/upi-transaction-forensics-main/main.py) |
| **Repository Documentation Contradiction** | **Verified internal self-contradiction:** Top headers claim a *"real 250,000-row Kaggle UPI transactions dataset"* with *"genuine fraud_flag ground truth"* (`config.py` L3–5, `fraud_model.py` L3–4, `dashboard.py` L46), **yet [`README.md`](dataset/external/upi-transaction-forensics-main/README.md#L44-L58) and [`dashboard.py`](dataset/external/upi-transaction-forensics-main/dashboard.py#L96-L107) explicitly contradict this**, disclosing ROC-AUC $\approx 0.5$ and noting the label behaves like randomly assigned synthetic Kaggle fraud. | [`README.md`](dataset/external/upi-transaction-forensics-main/README.md#L44-L58), [`dashboard.py`](dataset/external/upi-transaction-forensics-main/dashboard.py#L96-L107) |

### 3.2 Forensic Proof That the Data Is Synthetic (Not Genuine UPI Telemetry)

1. **Exact Hardcoded Round Marginal Probabilities Across Every Column:**
   Across `250,000` rows, empirical shares snap tightly to textbook preset simulation weights:
   - `transaction type`: `P2P = 44.98%` (`45%`), `P2M = 35.06%` (`35%`), `Bill Payment = 14.95%` (`15%`), `Recharge = 5.01%` (`5%`).
   - `merchant_category`: `20%, 15%, 12%, 10%, 10%, 9%, 8%, 8%, 5%, 3%` (within $\pm 0.07\%$).
   - `transaction_status`: `SUCCESS = 95.05%` (`95%`), `FAILED = 4.95%` (`5%`).
   - `sender_age_group` and `receiver_age_group`: **Identical** preset weights `[25%, 35%, 25%, 10%, 5%]` (`18-25` to `56+`).
   - `sender_bank` and `receiver_bank`: **Identical** preset weights (`SBI 25%, HDFC 15%, ICICI 12%, Axis 10%, IndusInd 10%, PNB 10%, Yes Bank 10%, Kotak 8%`).
   - `sender_state`: `[15%, 12%, 12%, 10%, 10%, 9%, 8%, 8%, 8%, 8%]`.
   - `device_type`: `Android 75.11%`, `iOS 19.85%`, `Web 5.04%` (`75/20/5`).
   - `network_type`: `4G 59.93%`, `5G 25.03%`, `WiFi 10.05%`, `3G 4.99%` (`60/25/10/5`).

2. **UPI Domain Contradictions & Column Independence:**
   - **All `112,445` `P2P` transactions carry retail merchant categories** (including `10,047` P2P `Utilities`, `9,137` P2P `Entertainment`, `3,469` P2P `Education`).
   - **All `137,555` `P2M`, `Bill Payment`, and `Recharge` transactions carry human `receiver_age_group` brackets** (`26-35` is `34.96%` of Bill Payments and `35.10%` of P2M, identical to P2P's `35.20%`)—corporations/utilities/billers do not have personal age brackets.
   - Pairwise contingency tests confirm independent column generation:
     - `transaction type` vs `merchant_category`: $\chi^2 = 35.38, \text{dof} = 27, p = 0.1295$
     - `sender_age_group` vs `receiver_age_group`: $\chi^2 = 10.01, \text{dof} = 16, p = 0.8660$
     - `device_type` vs `network_type`: $\chi^2 = 5.15, \text{dof} = 6, p = 0.5241$
     - `transaction type` vs `sender_bank`: $\chi^2 = 14.28, \text{dof} = 21, p = 0.8573$

3. **2024 Leap-Year Generator Off-By-One Bug:**
   `2024` was a leap year (`366` days), yet the dataset covers exactly **`365` dates** (`2024-01-01` to `2024-12-30`), completely **missing `2024-12-31`**—characteristic of a synthetic generator adding `randint(0, 365)` days from `2024-01-01`.

4. **Fraud Label Assignment:**
   Consistent with the external repo's own [`README.md` L50–53](dataset/external/upi-transaction-forensics-main/README.md#L50-L53), `fraud_flag` was generated via **unconditional Bernoulli sampling (~`0.2%`, observed `480 / 250,000 = 0.1920%`) independent of features** rather than real fraud cases or rule-based fraud mechanisms.

---

## 4. Task 3: Fraud Label (`fraud_flag`) Analysis

Every available dimension was statistically tested against `fraud_flag`. Across all categories and continuous ranges, fraud rates fluctuate tightly around the global base rate of `0.1920%` consistent with pure sampling variance.

### 4.1 Statistical Hypothesis Summary Across All Features

| Dimension | Test Used | Statistic | $p$-value | Observed Fraud Rate Range (%) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`transaction type`** | $\chi^2$ (`dof=3`) | `2.3238` | `0.5080` | `0.1832%` (`P2P`) – `0.2395%` (`Recharge`) | Flat / No signal |
| **`merchant_category`** | $\chi^2$ (`dof=9`) | `3.9734` | `0.9132` | `0.1477%` (`Utilities`) – `0.2139%` (`Transport`) | Flat / No signal |
| **`transaction_status`** | $\chi^2$ (`dof=1`) | `0.2270` | `0.6338` | `0.1697%` (`FAILED`) vs `0.1932%` (`SUCCESS`) | Flat / No signal |
| **`sender_state`** | $\chi^2$ (`dof=9`) | `7.7645` | `0.5580` | `0.1577%` (`TN`) – `0.2319%` (`Karnataka`) | Flat / No signal |
| **`sender_bank`** | $\chi^2$ (`dof=7`) | `9.2029` | `0.2384` | `0.1609%` (`Yes Bank`) – `0.2496%` (`Kotak`) | Flat / No signal |
| **`receiver_bank`** | $\chi^2$ (`dof=7`) | `1.8214` | `0.9691` | `0.1641%` (`Axis`) – `0.2073%` (`IndusInd`) | Flat / No signal |
| **`same_bank` (derived)** | $\chi^2$ (`dof=1`) | `0.6537` | `0.4188` | `0.1735%` (same) vs `0.1952%` (diff) | Flat / No signal |
| **`device_type`** | $\chi^2$ (`dof=2`) | `0.4565` | `0.7959` | `0.1814%` (`iOS`) – `0.2062%` (`Web`) | Flat / No signal |
| **`network_type`** | $\chi^2$ (`dof=3`) | `2.7288` | `0.4353` | `0.1838%` (`5G`) – `0.2347%` (`WiFi`) | Flat / No signal |
| **`sender_age_group`** | $\chi^2$ (`dof=4`) | `11.0953` | `0.0255`* | `0.1248%` (`46-55`) – `0.2294%` (`18-25`) | Noise (*Bonferroni $p = 0.408$ across 16 tests) |
| **`receiver_age_group`** | $\chi^2$ (`dof=4`) | `7.3523` | `0.1184` | `0.1434%` (`56+`) – `0.2296%` (`46-55`) | Flat / No signal |
| **`hour_of_day`** | $\chi^2$ (`dof=23`) | `15.8950` | `0.8597` | `0.0574%` (`05h`) – `0.3044%` (`03h`) | Flat / No signal |
| **`day_of_week`** | $\chi^2$ (`dof=6`) | `3.6450` | `0.7246` | `0.1632%` (`Tue`) – `0.2101%` (`Wed`) | Flat / No signal |
| **`is_weekend`** | $\chi^2$ (`dof=1`) | `0.3134` | `0.5756` | `0.1886%` (`0`) vs `0.2005%` (`1`) | Flat / No signal |
| **`month`** | $\chi^2$ (`dof=11`) | `12.5035` | `0.3270` | `0.1454%` (`Jun`) – `0.2452%` (`Jul`) | Flat / No signal |
| **`amount (INR)` (continuous)** | Mann–Whitney $U$ / KS | `KS=0.0379` | `0.9911` / `0.4842` | Median `618.5` (Fraud) vs `629.0` (Genuine) | Univariate AUC $= 0.49985$ |
| **`amount (INR)` (deciles)** | $\chi^2$ (`dof=9`) | `11.9886` | `0.2140` | `0.1560%` (D9) – `0.2520%` (D10) | Flat / No signal |
| **`txn_num` (`transaction id`)** | Univariate ROC-AUC | — | — | ROC-AUC $= 0.50781$ | Uninformative |

### 4.2 Detailed Breakdowns by Key Dimensions

- **Transaction Type:** `P2P` (`112,445` rows, `206` fraud, `0.1832%`), `P2M` (`87,660`, `167`, `0.1905%`), `Bill Payment` (`37,368`, `77`, `0.2061%`), `Recharge` (`12,527`, `30`, `0.2395%`).
- **Sender Bank:** `SBI` (`62,693`, `109`, `0.1739%`), `HDFC` (`37,485`, `62`, `0.1654%`), `ICICI` (`29,769`, `66`, `0.2217%`), `IndusInd` (`25,173`, `52`, `0.2066%`), `Axis` (`25,042`, `49`, `0.1957%`), `PNB` (`24,946`, `52`, `0.2085%`), `Yes Bank` (`24,860`, `40`, `0.1609%`), `Kotak` (`20,032`, `50`, `0.2496%`).
- **Device & Network:** `Android` (`187,777`, `364`, `0.1938%`), `iOS` (`49,613`, `90`, `0.1814%`), `Web` (`12,610`, `26`, `0.2062%`); `4G` (`149,813`, `282`, `0.1882%`), `5G` (`62,582`, `115`, `0.1838%`), `WiFi` (`25,134`, `59`, `0.2347%`), `3G` (`12,471`, `24`, `0.1924%`).
- **Transaction Amount:** Fraud amounts (`mean = INR 1,499.23`, `std = 2,240.71`, `min = 28`, `Q1 = 260`, `median = 618.5`, `Q3 = 1,673.5`, `max = 17,718`) vs. Genuine amounts (`mean = INR 1,311.40`, `std = 1,847.21`, `min = 10`, `Q1 = 288`, `median = 629.0`, `Q3 = 1,596`, `max = 42,099`). Fraud transactions actually have a slightly *lower* median (`618.5` vs `629.0`) and essentially identical rank distribution ($p = 0.9911$).
- **Empirical Non-Linear & Interaction Check (Read-Only):** To verify that no hidden non-linear interactions exist, five classifiers were evaluated in memory on `upi_transactions_2024_raw.csv` (using all non-ID pre-auth predictors + `month`):
  - **5-Fold Stratified CV `LogisticRegression`:** `ROC-AUC = 0.5032 ± 0.0154`, `PR-AUC = 0.00202` (vs. `0.00192` random baseline)
  - **5-Fold Stratified CV `RandomForestClassifier` (`max_depth=10`):** `ROC-AUC = 0.4779 ± 0.0127`, `PR-AUC = 0.00191`
  - **Chronological 70/15/15 `LightGBM` (`325` train / `88` val / `67` test frauds):** `Val ROC-AUC = 0.5046 (PR-AUC = 0.00258)`, `Test ROC-AUC = 0.5020 (PR-AUC = 0.00198)`
  - **Chronological 70/15/15 `XGBoost`:** `Val ROC-AUC = 0.4408 (PR-AUC = 0.00205)`, `Test ROC-AUC = 0.5030 (PR-AUC = 0.00184)`
  - **Chronological 70/15/15 `CatBoost`:** `Val ROC-AUC = 0.5079 (PR-AUC = 0.00272)`, `Test ROC-AUC = 0.4607 (PR-AUC = 0.00156)`

  **Conclusion:** Zero features directly or indirectly reveal `fraud_flag`. There is no learnable decision boundary.

---

## 5. Task 4: Data Leakage & Pre-Authorization Audit

| Leakage Category | Findings in Raw CSV (`upi_transactions_2024_raw.csv`) | Findings in External Repo ([`upi-transaction-forensics-main/`](dataset/external/upi-transaction-forensics-main/feature_engineer.py)) |
| :--- | :--- | :--- |
| **1. Direct Target Leakage** | None present among raw columns. | **YES — Severe:** [`feature_engineer.py`](dataset/external/upi-transaction-forensics-main/feature_engineer.py#L28-L32) generates **`daily_fraud_rate = ("fraud_flag", "mean")`** inside `upi_transactions_featured.csv` (using future + test labels from that calendar date; unused in `fraud_model.py`, but present in saved feature file). |
| **2. Post-Transaction Features** | **`transaction_status` (`SUCCESS` / `FAILED`)** — outcome only known after PSP/bank clearing completes. | [`data_cleaner.py`](dataset/external/upi-transaction-forensics-main/data_cleaner.py#L45) derives **`is_failed`** from `status == "FAILED"`, also post-transaction. |
| **3. Label-Derived Features** | None in raw CSV. | `daily_fraud_rate` (mean of `fraud_flag` grouped by date). |
| **4. Unavailable Before Authorization** | `transaction_status` (post-auth); **`receiver_age_group`** (beneficiary KYC PII typically shielded across interbank NPCI routing prior to settlement, and nonsensical for merchants/billers). `sender_age_group` is conditionally available only at the issuer bank/TPAP. | `is_failed`, `daily_txn_count` (full-day total unknown mid-day before transaction completion), `daily_fraud_rate`. |
| **5. Duplicate / Redundant Features** | **`hour_of_day`**, **`day_of_week`**, **`is_weekend`** are 100% deterministic transforms of `timestamp` (`100%` exact match verified). | Same redundant date extractions plus `date_only` and `month` stored alongside `timestamp`. |
| **6. Train–Test Leakage Risks** | Raw file rows are **unsorted by timestamp** (`Spearman rho = 0.00017`). Splitting without sorting leaks future months into training and past months into testing. | [`fraud_model.py`](dataset/external/upi-transaction-forensics-main/fraud_model.py#L47-L49) uses random `train_test_split(..., stratify=y)` instead of chronological partitioning, leaking temporal regime across splits. |

**Mandatory Exclusions (if this schema were ever used for modeling):** Exclude `transaction_status`, `is_failed`, `daily_fraud_rate`, lookahead full-day `daily_txn_count`, `transaction id`, redundant unparsed `timestamp` duplicates, and conditionally `receiver_age_group` for strict interbank pre-authorization modeling.

---

## 6. Task 5: Compatibility With Existing 41-Feature ML Pipeline

Our existing pipeline ([`src/preprocessing.py`](src/preprocessing.py), [`src/anomaly_detection.py`](src/anomaly_detection.py)) engineers **41 predictive features**: 14 base pre-authorization features + 23 Phase 4 Z-score/flag features + 4 Phase 4 SVD user-profiling features.

### 6.1 Feature-by-Feature Compatibility Mapping (`41` Existing Features)

| Category | Existing Pipeline Features (`41` Total) | Status in New Dataset | Compatibility Assessment |
| :--- | :--- | :---: | :--- |
| **Transaction Amount** | `amount` (`1`) | **Directly Reusable** | Maps cleanly to `amount (INR)`. |
| **Temporal & Type Encoding** | `step`, `hour_of_day`, `type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, `type_TRANSFER` (`7`) | **Requires Modification** | Sort by `timestamp`, derive elapsed `step`, reuse `hour_of_day`, and replace PaySim `type_*` with `P2P`, `P2M`, `Bill Payment`, `Recharge` (+ new categoricals: `merchant_category`, `sender_state`, `sender_bank`, `receiver_bank`, `device_type`, `network_type`, `sender_age_group`). |
| **Account Balance Features** | `oldbalanceOrg`, `balance_ratio_org` (`2`) | **Cannot Be Calculated** | **No balance columns exist** in the 250k CSV. |
| **Causal Sender History** | `txn_count_sender`, `avg_amount_sender`, `amount_to_avg_ratio`, `is_new_sender` (`4`) | **Cannot Be Calculated** | **No `sender_id` / `user_id` column exists.** Per-user history is impossible. |
| **Z-Scores & Anomaly Flags** | `standard_z_*` (`5`), `robust_z_*` (`5`), `is_anomaly_*_30/35` (`10`), `is_anomaly_composite_30/35` (`2`), `anomaly_score_count` (`1`) — (`23` total) | **Partially Compatible (`4` usable / `19` lost/degenerate)** | Only `amount (INR)` exists among the 5 profiled features (`standard_z_amount`, `robust_z_amount`, `is_anomaly_amount_30/35`). The remaining `16` features on `oldbalanceOrg`, `balance_ratio_org`, `amount_to_avg_ratio`, `avg_amount_sender` fail, and `3` composite/count columns collapse to degenerate copies of `amount` flags. |
| **SVD User Profiling** | `svd_comp_1`, `svd_comp_2`, `svd_comp_3`, `svd_deviation_score` (`4`) | **Cannot Be Calculated** | `SVDUserProfiler` requires causal per-user `HIST_PROFILE_COLS` (`groupby("nameOrig")`), which cannot be built without user IDs. |

### 6.2 Methodological Applicability Questions

1. **Are historical sender features possible?** **No.** Individual user identifiers do not exist. Grouping by coarse `(sender_state, sender_age_group)` cohorts creates ~50 demographic buckets rather than individual fraud/spend trajectories.
2. **Is Z-score anomaly detection applicable?** **Minimally & Ineffectively.** It can run only on `amount (INR)`, where frauds (`median 618.5`) and non-frauds (`median 629.0`, $p = 0.9911$) share nearly identical distributions; MAD/Z-score outliers would capture noise rather than fraud.
3. **Is SVD profiling applicable?** **No.** Without `sender_id`, user-level latent behavioral profiling in [`src/anomaly_detection.py`](src/anomaly_detection.py#L278-L367) cannot be constructed.
4. **Is SMOTENC appropriate?** **No.** With `519.83 : 1` imbalance (`480` positives) and **pure noise labels**, `SMOTENC` cannot synthesize meaningful minority manifolds—it only duplicates random noise points across high-cardinality one-hot neighborhoods, inflating false positives without improving PR-AUC or ROC-AUC.
5. **Can XGBoost, LightGBM, and CatBoost be trained meaningfully?** **No.** Empirical chronological runs confirm near-0.50 ROC-AUC (`LightGBM = 0.5020`, `XGBoost = 0.5030`, `CatBoost = 0.4607`) and baseline PR-AUC (`0.0016`–`0.0020` vs `0.00192` random chance). Training models on label noise yields zero real or experimental predictive validity.

---

## 7. Key Limitations Summary

1. **Zero Predictive Fraud Signal:** `fraud_flag` is statistically independent of every transaction, demographic, spatial, bank, device, network, amount, and temporal feature.
2. **Missing Entity & Financial State Identifiers:** Lacks sender/receiver account IDs and balances—essential pillars for transaction-level fraud detection and user anomaly profiling.
3. **Synthetic Domain & Calendar Artifacts:** `P2P` tagged with merchant categories, merchants/billers tagged with `receiver_age_group`, textbook round marginal weights, and `2024-12-31` omitted.
4. **Unsorted File Ordering & External Repo Leakage:** Unsorted timestamps in raw CSV and post-hoc `daily_fraud_rate` leakage in the companion repo's `feature_engineer.py`.

---

## 8. Final Recommendation

| Option | Classification | Fit for Project | Decision |
| :---: | :--- | :---: | :---: |
| **A** | Suitable for primary ML experimentation | **Incompatible & Non-Learnable** | **REJECTED** |
| **B** | Suitable only for exploratory data analysis | *Synthetic marginals only; misleading for real UPI fraud/consumer EDA* | **NOT RECOMMENDED** |
| **C** | **Not suitable for this project** | **Zero fraud signal (`ROC-AUC ≈ 0.50`) + `33 / 41` pipeline features missing** | **SELECTED** |

### Recommended Verdict: **Category C — Not suitable for this project.**

**Action Required:** Retain the current completed Phases 1–8 benchmark as an offline academic simulation study (with the synthetic provenance caveats already documented in `DATASET_AUTHENTICITY_AUDIT.md`), **do not migrate the ML pipeline to `dataset/external/upi_transactions_2024_raw.csv`**, and do not begin Phase 1 or retrain models on this 250k file. Only consider replacing `dataset/upi_transactions.csv` if a future dataset provides **(a)** real or mechanistically structured fraud labels with verified predictive signal, **(b)** anonymized sender/receiver identifiers for behavioral history, and **(c)** pre-transaction account/velocity telemetry.

*Status: Audit complete. Awaiting user decision/approval before taking any further action.*
