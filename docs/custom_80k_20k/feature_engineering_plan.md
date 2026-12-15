# Feature Engineering & Preprocessing Plan (`custom_80k_20k`)

**Config Reference:** `configs/custom_80k_20k_config.json`  
**Implementation Module:** `src/custom_80k_20k/preprocessing.py`

---

## 1. Design Principles

1. **Zero Disturbance to Existing Project:** No code, transformer, scaler, or artifact from the 47-feature `synthetic_2026` pipeline (`configs/dataset_config.json`) is reused or modified.
2. **Strict Causality:** All historical fields present in the dataset (`Previous_Transaction_Count`, `Average_Transaction_Amount_INR`, `Last_Transaction_Gap_Minutes`, `Transactions_Last_1_Hour`, `Transactions_Last_24_Hours`, `Amount_Deviation`, `Transaction_Velocity`, `Distance_From_Previous_Transaction_KM`) were verified to follow a causal per-sender timeline. Preprocessing only extracts intra-row calendar features and sentinel flags—it never computes future-looking aggregates or cross-split statistics.
3. **Fit Isolation:** Scalers and encoders are fit exclusively on training partitions extracted from `upi_fraud_train_80k.csv`. `upi_fraud_demo_20k.csv` is transformed strictly via `.transform()` and is never seen during `.fit()`, hyperparameter tuning, or calibration.

---

## 2. Quarantined & Excluded Columns

Before feature transformation, `CustomFeaturePipeline` enforces an assertion blocking any of the following 10 raw columns from entering the model matrix `X`:

- **Target (1):** `Fraud_Label`
- **Audit Metadata (1):** `Fraud_Type` — 100% post-hoc fraud subtype label (null solely when `Fraud_Label == 0`).
- **Post-Transaction Settlement Outcome (1):** `Transaction_Status` (`Failed`, `Pending`, `Success`) — unavailable at pre-authorization inference time (`Failed` exhibits `10.64%` fraud rate in Train vs `4.85%` for `Success`).
- **High-Cardinality Identifiers / PII (5):** `Transaction_ID`, `Sender_ID`, `Receiver_ID`, `Device_ID`, `IP_Address` — zero overlap (`Transaction_ID`) or identity leakage (`Sender_ID` overlaps `99.79%` of Demo rows; memorizing sender IDs would inflate apparent metrics).
- **Raw Temporal Strings (2):** `Transaction_Timestamp`, `Transaction_Date` — used only for chronological sorting/splitting and causal calendar feature extraction.

---

## 3. Causal Feature Derivations

Implemented in `derive_causal_features()` (`src/custom_80k_20k/preprocessing.py`):

1. **Calendar Components from `Transaction_Timestamp`:**
   - `hour_of_day` (`int64`, `0–23`): Captures diurnal transaction patterns alongside the raw `Unusual_Transaction_Time` binary indicator.
   - `day_of_week` (`int64`, `0–6`): Monday (`0`) through Sunday (`6`).
   - `is_weekend` (`int64`, `0`/`1`): `1` when `day_of_week >= 5`.

2. **First-Transaction Sentinel Handling (`Last_Transaction_Gap_Minutes == 9999.0`):**
   - Audit confirmed `Last_Transaction_Gap_Minutes == 9999.0` occurs on exactly `9,622` Train rows and `2,372` Demo rows, matching `Previous_Transaction_Count == 0` row-for-row.
   - Left raw, `9999.0` distorts distance/ratio scaling (`RobustScaler`) relative to short inter-transaction gaps (min `0.02` min, max `116637.28` min).
   - **Transformation:**
     - Create explicit binary flag `is_first_sender_txn = 1` when `Last_Transaction_Gap_Minutes == 9999.0`, else `0`.
     - Replace the synthetic `9999.0` sentinel in `Last_Transaction_Gap_Minutes` with `0.0` before scaling.

---

## 4. Two-Tier Feature Ablation Design

Because `High_Risk_Receiver` is a static per-`Receiver_ID` attribute (0 of 16,918 receivers change flag state across all 100K rows) and equals `1` on `100.0%` (`465/465` Train, `112/112` Demo) of `Suspicious Beneficiary` frauds, we define two explicit feature tiers in `configs/custom_80k_20k_config.json`:

| Tier Name | Included Feature Groups | Raw Input Cols (after derivation) | Transformed Output Dims | Purpose |
|---|---|---:|---:|---|
| `tier1_app_behavioral` | `numerical_pre_auth` (11) + `hour_of_day`, `day_of_week` (2) + `binary_pre_auth` (5) + `is_weekend`, `is_first_sender_txn` (2) + `categorical_pre_auth` (9) | **29** (13 num, 7 bin, 9 cat) | **112** | **Primary realistic pre-auth model**: evaluates pure behavioral/device/contextual fraud signal without relying on pre-labeled receiver watchlists. |
| `tier2_with_receiver_intel` | All Tier 1 features + `Receiver_Transaction_Count`, `Receiver_Unique_Senders`, `High_Risk_Receiver` (3) | **32** (15 num, 8 bin, 9 cat) | **115** | **Ablation / watchlist-augmented benchmark**: quantifies incremental lift when central receiver intelligence is available at scoring time. |

---

## 5. Scaling & Encoding Pipeline

`CustomFeaturePipeline` builds an `sklearn.compose.ColumnTransformer`:

- **Numerical (`13` in Tier 1 / `15` in Tier 2):** `RobustScaler()` (uses median and IQR, resilient to heavy-tailed `Transaction_Amount_INR` up to `₹74,858.38`, `Amount_Deviation` up to `847.48`, and `Distance_From_Previous_Transaction_KM` up to `2356.87`).
- **Binary (`7` in Tier 1 / `8` in Tier 2):** `passthrough` (`0`/`1` integers preserved directly).
- **Categorical (`9` in both tiers):** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` covering `Transaction_Type` (4), `Sender_State` (10), `Sender_City` (28), `Receiver_State` (10), `Receiver_City` (28), `Device_Type` (3), `OS_Type` (3), `Authentication_Method` (3), `Transaction_Channel` (3). Total OHE columns: `4+10+28+10+28+3+3+3+3 = 92`.
  - Check: `13 + 7 + 92 = 112` (Tier 1); `15 + 8 + 92 = 115` (Tier 2).

---

## 6. Observed Split Characteristics & Synthetic Quirks to Monitor

1. **Chronological Cold-Start Shift:** In the `60d / 15d / 15d` chronological split inside `upi_fraud_train_80k.csv`:
   - `train_60d` (`2026-01-01`–`2026-03-01`, `53,197` rows) contains `9,583` (`18.01%`) `is_first_sender_txn` rows.
   - `val_15d` (`2026-03-02`–`2026-03-16`, `13,328` rows) contains `33` (`0.25%`) first-txn rows.
   - `internal_test_15d` (`2026-03-17`–`2026-03-31`, `13,475` rows) contains `6` (`0.04%`) first-txn rows.
   - Meanwhile, `upi_fraud_demo_20k.csv` spans all 90 days and contains `2,372` (`11.86%`) first-txn rows. Therefore, combining **chronological validation** with **`StratifiedGroupKFold(groups=Sender_ID)`** cross-validation ensures models perform reliably on both repeat users and first-transaction cold-start users.
2. **Deterministic `Device PIN` Quirk:** `Authentication_Method == "Device PIN"` has `0` fraudulent transactions out of `3,816` Train rows and `0` out of `948` Demo rows. Models must not be interpreted as discovering a real-world security rule; feature importance and error analysis must explicitly note this generator constraint.
