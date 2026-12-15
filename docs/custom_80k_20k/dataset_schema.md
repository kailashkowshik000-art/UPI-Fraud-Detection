# Custom 80k / 20k Dataset Schema (`custom_80k_20k`)

**Config Source:** `configs/custom_80k_20k_config.json`  
**Raw Datasets:**
- Training file: `dataset/custom_80k_20k/raw/upi_fraud_train_80k.csv` (`80,000` rows × `38` columns; `76,000` genuine, `4,000` fraud, `5.00%` prevalence)
- Demonstration holdout file: `dataset/custom_80k_20k/raw/upi_fraud_demo_20k.csv` (`20,000` rows × `38` columns; `19,000` genuine, `1,000` fraud, `5.00%` prevalence)

This schema is strictly isolated from the existing 47-feature `synthetic_2026` pipeline (`configs/dataset_config.json`) and must never be merged or coerced into it.

---

## 1. Summary by Column Role (All 38 Raw Columns)

| Role Classification | Count | Columns | Entered in ML Matrix? |
|---|---:|---|---|
| **Target** | 1 | `Fraud_Label` | No (Prediction target `y`) |
| **Audit Metadata (Quarantined)** | 1 | `Fraud_Type` | **Never** (100% post-hoc fraud sub-label) |
| **Post-Transaction Outcome (Excluded)** | 1 | `Transaction_Status` | **Never** (Post-settlement outcome, not pre-auth) |
| **Identifiers / PII (Excluded)** | 5 | `Transaction_ID`, `Sender_ID`, `Receiver_ID`, `Device_ID`, `IP_Address` | **Never** (High-cardinality entity IDs / PII) |
| **Temporal Source (Transformed Only)** | 2 | `Transaction_Timestamp`, `Transaction_Date` | Raw excluded; `Transaction_Timestamp` derives causal calendar features & sorting |
| **Pre-Auth Numerical (Tier 1)** | 11 | `Transaction_Amount_INR`, `Failed_PIN_Attempts`, `Account_Age_Days`, `Previous_Transaction_Count`, `Average_Transaction_Amount_INR`, `Last_Transaction_Gap_Minutes`, `Transactions_Last_1_Hour`, `Transactions_Last_24_Hours`, `Amount_Deviation`, `Transaction_Velocity`, `Distance_From_Previous_Transaction_KM` | Yes (`RobustScaler`) |
| **Pre-Auth Binary (Tier 1)** | 5 | `Is_New_Location`, `Is_New_Device`, `Is_VPN_Used`, `Is_New_Beneficiary`, `Unusual_Transaction_Time` | Yes (Passthrough `0`/`1`) |
| **Pre-Auth Categorical (Tier 1)** | 9 | `Transaction_Type`, `Sender_State`, `Sender_City`, `Receiver_State`, `Receiver_City`, `Device_Type`, `OS_Type`, `Authentication_Method`, `Transaction_Channel` | Yes (`OneHotEncoder`) |
| **Receiver Intelligence (Tier 2 Only)** | 3 | `Receiver_Transaction_Count`, `Receiver_Unique_Senders`, `High_Risk_Receiver` | Optional Tier 2 ablation only |
| **Total Raw Columns** | **38** | — | **25 Tier 1 raw / 28 Tier 2 raw** |

---

## 2. Complete 38-Column Specification

All null counts across 37 of 38 columns are `0` in both splits (`Fraud_Type` is null exclusively on genuine transactions: `76,000` in Train, `19,000` in Demo).

| # | Column Name | Dtype | Unique (Train / Demo) | Range / Categories Observed (Train Baseline) | Role & Handling |
|---:|---|---|---:|---|---|
| 1 | `Transaction_ID` | `str` | `80,000` / `20,000` | Pattern e.g. `UPI000000002` (0 overlap between Train/Demo) | **Identifier** — Excluded |
| 2 | `Transaction_Timestamp` | `str` | `79,981` / `20,000` | `2026-01-01 16:20:00` to `2026-03-31 23:59:23` | **Temporal Source** — Sort key; derives `hour_of_day`, `day_of_week`, `is_weekend` |
| 3 | `Sender_ID` | `str` | `11,972` / `9,765` | Pattern e.g. `USR01830` | **Identifier** — Excluded (`GroupKFold` / entity stress checks) |
| 4 | `Receiver_ID` | `str` | `16,497` / `10,929` | Pattern e.g. `BEN16918` | **Identifier** — Excluded |
| 5 | `Transaction_Amount_INR` | `float64` | `70,144` / `19,122` | Min `21.70`, Median `1020.34`, Max `74858.38` | **Numerical Pre-Auth (Tier 1)** |
| 6 | `Transaction_Type` | `str` | `4` / `4` | `Bill Payment`, `P2M`, `P2P`, `Recharge` | **Categorical Pre-Auth (Tier 1)** |
| 7 | `Transaction_Status` | `str` | `3` / `3` | `Failed`, `Pending`, `Success` | **Post-Transaction Outcome** — **Excluded (Leakage Risk)** |
| 8 | `Sender_State` | `str` | `10` / `10` | 10 Indian states | **Categorical Pre-Auth (Tier 1)** |
| 9 | `Sender_City` | `str` | `28` / `28` | 28 cities (0 unseen in Demo) | **Categorical Pre-Auth (Tier 1)** |
| 10 | `Receiver_State` | `str` | `10` / `10` | 10 Indian states | **Categorical Pre-Auth (Tier 1)** |
| 11 | `Receiver_City` | `str` | `28` / `28` | 28 cities (0 unseen in Demo) | **Categorical Pre-Auth (Tier 1)** |
| 12 | `IP_Address` | `str` | `79,828` / `19,988` | Private-range IPv4 strings e.g. `10.120.10.14` | **Identifier / PII** — Excluded |
| 13 | `Is_New_Location` | `int64` | `2` / `2` | Binary `0` / `1` | **Binary Pre-Auth (Tier 1)** |
| 14 | `Device_ID` | `str` | `9,733` / `7,516` | Pattern e.g. `DEV12532` | **Identifier / PII** — Excluded |
| 15 | `Device_Type` | `str` | `3` / `3` | `Android`, `Web`, `iOS` | **Categorical Pre-Auth (Tier 1)** |
| 16 | `OS_Type` | `str` | `3` / `3` | `Android`, `Web`, `iOS` | **Categorical Pre-Auth (Tier 1)** |
| 17 | `Is_New_Device` | `int64` | `2` / `2` | Binary `0` / `1` | **Binary Pre-Auth (Tier 1)** |
| 18 | `Is_VPN_Used` | `int64` | `2` / `2` | Binary `0` / `1` | **Binary Pre-Auth (Tier 1)** |
| 19 | `Authentication_Method` | `str` | `3` / `3` | `Biometric`, `Device PIN`, `UPI PIN` *(note: 0 fraud on `Device PIN`)* | **Categorical Pre-Auth (Tier 1)** *(synthetic quirk documented)* |
| 20 | `Failed_PIN_Attempts` | `int64` | `5` / `5` | Min `0`, Median `0`, Max `4` | **Numerical Pre-Auth (Tier 1)** |
| 21 | `Account_Age_Days` | `int64` | `3,471` / `3,372` | Min `30`, Median `1799`, Max `3649` | **Numerical Pre-Auth (Tier 1)** |
| 22 | `Previous_Transaction_Count` | `int64` | `20` / `20` | Min `0`, Median `4`, Max `19` | **Numerical Pre-Auth (Tier 1)** |
| 23 | `Average_Transaction_Amount_INR` | `float64` | — | Min `40.00`, Median `904.16`, Max `15000.00` | **Numerical Pre-Auth (Tier 1)** |
| 24 | `Last_Transaction_Gap_Minutes` | `float64` | — | Min `0.02`, Median `9999.00`, Max `116637.28`; `9999.0` sentinel on `9,622` Train / `2,372` Demo rows (`Previous_Transaction_Count == 0`) | **Numerical Pre-Auth (Tier 1)** + derives `is_first_sender_txn` |
| 25 | `Transactions_Last_1_Hour` | `int64` | `5` / `4` | Min `0`, Median `0`, Max `4` (Train) | **Numerical Pre-Auth (Tier 1)** |
| 26 | `Transactions_Last_24_Hours` | `int64` | `5` / `4` | Min `0`, Median `0`, Max `4` (Train) | **Numerical Pre-Auth (Tier 1)** |
| 27 | `Is_New_Beneficiary` | `int64` | `2` / `2` | Binary `0` / `1` | **Binary Pre-Auth (Tier 1)** |
| 28 | `Amount_Deviation` | `float64` | — | Min `0.00`, Median `0.38`, Max `847.48` | **Numerical Pre-Auth (Tier 1)** |
| 29 | `Transaction_Velocity` | `float64` | — | Min `0.00`, Median `0.00`, Max `3.00` | **Numerical Pre-Auth (Tier 1)** |
| 30 | `Distance_From_Previous_Transaction_KM` | `float64` | — | Min `0.00`, Median `0.00`, Max `2356.87` | **Numerical Pre-Auth (Tier 1)** |
| 31 | `Unusual_Transaction_Time` | `int64` | `2` / `2` | Binary `0` / `1` | **Binary Pre-Auth (Tier 1)** |
| 32 | `Receiver_Transaction_Count` | `int64` | — | Min `0`, Median `3`, Max `33` | **Receiver Intel (Tier 2 Only)** |
| 33 | `Receiver_Unique_Senders` | `int64` | — | Min `0`, Median `2`, Max `15` | **Receiver Intel (Tier 2 Only)** |
| 34 | `High_Risk_Receiver` | `int64` | `2` / `2` | Binary `0` / `1` (`100%` of `Suspicious Beneficiary` rows have `1`) | **Receiver Intel (Tier 2 Only)** — Excluded from Tier 1 |
| 35 | `Transaction_Channel` | `str` | `3` / `3` | `Bank App`, `Mobile App`, `Web Portal` | **Categorical Pre-Auth (Tier 1)** |
| 36 | `Fraud_Label` | `int64` | `2` / `2` | `0` (95.00%), `1` (5.00%) | **Target (`y`)** |
| 37 | `Fraud_Type` | `str` | `5` / `5` | `Account Takeover`, `Phishing / Social Engineering`, `Rapid Transaction / Mule Activity`, `Impersonation`, `Suspicious Beneficiary` (null if `Fraud_Label==0`) | **Audit Metadata (Quarantined)** — Never in `X` |
| 38 | `Transaction_Date` | `str` | `90` / `90` | `2026-01-01` through `2026-03-31` | **Temporal Source** — Partitioning key; excluded from `X` |

---

## 3. Derived Causal Features (Added at Preprocessing Time)

| Derived Feature | Type | Exact Formula | Causality Guarantee |
|---|---|---|---|
| `hour_of_day` | `int64` | `pd.to_datetime(Transaction_Timestamp).dt.hour` | Strictly intra-row |
| `day_of_week` | `int64` | `pd.to_datetime(Transaction_Timestamp).dt.dayofweek` | Strictly intra-row |
| `is_weekend` | `int64` | `(day_of_week >= 5).astype(int64)` | Strictly intra-row |
| `is_first_sender_txn` | `int64` | `np.isclose(Last_Transaction_Gap_Minutes, 9999.0).astype(int64)` | Replaces synthetic sentinel bias while preserving exact first-transaction state |
