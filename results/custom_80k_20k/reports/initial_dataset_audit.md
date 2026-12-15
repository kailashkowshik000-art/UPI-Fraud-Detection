# Initial Dataset Audit & Separate Pipeline Architecture Report (`custom_80k_20k`)

**Status:** Audit & Isolated Pipeline Architecture Complete (**No models trained yet — awaiting approval**)  
**Datasets Audited:**
- `dataset/custom_80k_20k/raw/upi_fraud_train_80k.csv` (`80,000` rows × `38` columns)
- `dataset/custom_80k_20k/raw/upi_fraud_demo_20k.csv` (`20,000` rows × `38` columns)

**Repository Protection Verified:** All existing Stage 4–9 artifacts (`configs/dataset_config.json`, `dataset/synthetic_2026/`, `models/synthetic_2026/`, `results/stage5`–`stage13/`) and Stage 10–12 FastAPI/PostgreSQL backend components (`src/backend/core/model_loader.py`, `src/backend/db/models/`) remain untouched.

---

## 1. Dataset Quality Report

| Check | `upi_fraud_train_80k.csv` | `upi_fraud_demo_20k.csv` | Assessment |
|---|---:|---:|---|
| Row count | `80,000` | `20,000` | Exact 80/20 split of 100K pool |
| Column count | `38` | `38` | Identical schema & ordering |
| Target distribution (`Fraud_Label`) | `76,000` genuine / `4,000` fraud (`5.00%`) | `19,000` genuine / `1,000` fraud (`5.00%`) | Exact stratified 5.00% fraud rate |
| Exact duplicate rows | `0` | `0` | Clean |
| Duplicate `Transaction_ID` | `0` (`80,000` unique) | `0` (`20,000` unique) | Clean; `0` cross-file ID collisions |
| Missing values (37 non-audit cols) | `0` | `0` | Complete records across all 37 cols |
| Missing values in `Fraud_Type` | `76,000` (genuine rows only) | `19,000` (genuine rows only) | `100%` populated when `Fraud_Label == 1` |
| Timestamp coverage | `2026-01-01 16:20:01` – `2026-03-31 23:59:03` | `2026-01-01 16:20:00` – `2026-03-31 23:59:23` | Monotonic; identical 90-day span (`817`–`970` txns/day in Train) |
| Unseen `Sender_City` / `Receiver_City` in Demo | — | `0` unseen cities (`28/28` match) | Complete categorical coverage |
| Sentinel values | `Last_Transaction_Gap_Minutes == 9999.0` on `9,622` rows | `Last_Transaction_Gap_Minutes == 9999.0` on `2,372` rows | Exact 1:1 correspondence with `Previous_Transaction_Count == 0` |

### Fraud Scenario Distribution (`Fraud_Type`)

| Fraud Scenario | Train Count | Train % of Fraud | Demo Count | Demo % of Fraud |
|---|---:|---:|---:|---:|
| `Account Takeover` | `1,085` | `27.13%` | `263` | `26.30%` |
| `Phishing / Social Engineering` | `979` | `24.48%` | `264` | `26.40%` |
| `Rapid Transaction / Mule Activity` | `856` | `21.40%` | `194` | `19.40%` |
| `Impersonation` | `615` | `15.38%` | `167` | `16.70%` |
| `Suspicious Beneficiary` | `465` | `11.63%` | `112` | `11.20%` |
| **Total Fraudulent** | **`4,000`** | **`100.00%`** | **`1,000`** | **`100.00%`** |

---

## 2. Complete Feature Classification (38 Raw Columns + 4 Derived Causal Features)

Full column-by-column inventory is maintained in `docs/custom_80k_20k/dataset_schema.md` and enforced in `configs/custom_80k_20k_config.json`.

- **Target (1):** `Fraud_Label`
- **Audit Metadata — Quarantined (1):** `Fraud_Type`
- **Post-Transaction Outcome — Excluded (1):** `Transaction_Status`
- **Identifiers / PII — Excluded (5):** `Transaction_ID`, `Sender_ID`, `Receiver_ID`, `Device_ID`, `IP_Address`
- **Temporal Source — Sort/Derive Only (2):** `Transaction_Timestamp`, `Transaction_Date`
- **Tier 1 Pre-Auth Numerical (11 raw + 2 derived = 13):**
  `Transaction_Amount_INR`, `Failed_PIN_Attempts`, `Account_Age_Days`, `Previous_Transaction_Count`, `Average_Transaction_Amount_INR`, `Last_Transaction_Gap_Minutes` *(9999.0 sentinel mapped to 0.0)*, `Transactions_Last_1_Hour`, `Transactions_Last_24_Hours`, `Amount_Deviation`, `Transaction_Velocity`, `Distance_From_Previous_Transaction_KM`, plus derived `hour_of_day`, `day_of_week`.
- **Tier 1 Pre-Auth Binary (5 raw + 2 derived = 7):**
  `Is_New_Location`, `Is_New_Device`, `Is_VPN_Used`, `Is_New_Beneficiary`, `Unusual_Transaction_Time`, plus derived `is_weekend`, `is_first_sender_txn`.
- **Tier 1 Pre-Auth Categorical (9 raw -> 92 OHE columns):**
  `Transaction_Type` (4), `Sender_State` (10), `Sender_City` (28), `Receiver_State` (10), `Receiver_City` (28), `Device_Type` (3), `OS_Type` (3), `Authentication_Method` (3), `Transaction_Channel` (3).
- **Tier 2 Receiver Intelligence — Ablation Only (3):**
  `Receiver_Transaction_Count`, `Receiver_Unique_Senders`, `High_Risk_Receiver`.

**Verified Transformed Matrix Dimensions** (from `src/custom_80k_20k/preprocessing.py` dry-run):
- **Tier 1 (`tier1_app_behavioral`):** `112` dense float columns (`0` NaNs, `0` infinities, `0` quarantined columns).
- **Tier 2 (`tier2_with_receiver_intel`):** `115` dense float columns (`0` NaNs, `0` infinities, `0` quarantined columns).

---

## 3. Target Leakage & Generator Artifact Investigation

1. **`Fraud_Type` (Direct Target Leak — Quarantined):**
   Non-null **exclusively** when `Fraud_Label == 1` (`4,000` Train, `1,000` Demo) and null on all `95,000` genuine rows. Must never enter `X`.
2. **`Transaction_Status` (Post-Authorization Outcome — Excluded):**
   Reflects settlement outcome (`Failed`, `Pending`, `Success`) after authorization. In Train, `Failed` transactions have a `10.64%` (`232/2,180`) fraud rate vs `3.94%` (`31/786`) for `Pending` and `4.85%` (`3,737/77,034`) for `Success` (and `54/539` `Failed` frauds in Demo). Excluded because pre-authorization scoring occurs before settlement status exists.
3. **`High_Risk_Receiver` (Static Watchlist Flag — Separated into Tier 2 Ablation):**
   - `High_Risk_Receiver` is invariant per `Receiver_ID` across the full 100K dataset (`0` of `16,918` unique receivers change state over time).
   - Overall Train fraud rate is `15.96%` (`604/3,785`) when `High_Risk_Receiver == 1` vs `4.46%` (`3,396/76,215`) when `0` (`sym_AUC = 0.5546`, Pearson `r = +0.1120`).
   - **Critical catch:** `100.0%` of `Fraud_Type == "Suspicious Beneficiary"` rows (`465/465` Train, `112/112` Demo) carry `High_Risk_Receiver == 1`. Simultaneously, `2,516` of the `3,213` combined 100K transactions involving `High_Risk_Receiver == 1` to beneficiary-flagged accounts are genuine (`697` fraud), so it is a one-sided prerequisite rule rather than a 1:1 label copy. To avoid masking behavioral weaknesses behind static list lookups, **Tier 1 excludes all receiver intelligence**, while **Tier 2 benchmarks incremental lift**.
4. **`Authentication_Method == "Device PIN"` (Deterministic Synthetic Rule):**
   Contains `0` frauds out of `3,816` Train rows (`0.00%`) and `0` frauds out of `948` Demo rows (`0.00%`), whereas `100%` of `Account Takeover` (`1,085`) and `Suspicious Beneficiary` (`465`) rows use `UPI PIN`. Models trained on this data will naturally assign ~0 risk to `Device PIN`; explainability and audit reports must flag this as a synthetic rule rather than operational truth.
5. **High-Signal Causal Pre-Auth Features Verified Valid:**
   - `Amount_Deviation` (`sym_AUC = 0.9446`, `r = +0.4873`, `MI = 0.1411`) matches `|Transaction_Amount_INR - Average_Transaction_Amount_INR| / Average_Transaction_Amount_INR` within `0.039`, and `Average_Transaction_Amount_INR` updates strictly causally from prior transactions (baseline prior on `Previous_Transaction_Count == 0`).
   - `Transaction_Amount_INR` (`sym_AUC = 0.9403`, `r = +0.5756`, `MI = 0.1011`).
   - `Failed_PIN_Attempts` (`sym_AUC = 0.8205`, `r = +0.5691`), `Is_New_Beneficiary` (`0.6940`; `8.63%` vs `1.26%`), `Is_New_Location` (`0.6753`; `22.50%` vs `3.16%`), `Distance_From_Previous_Transaction_KM` (`0.6531`), `Is_New_Device` (`0.6247`; `29.05%` vs `3.75%`, `100%` on `Account Takeover`), and `Is_VPN_Used` (`0.5967`; `31.79%` vs `4.05%`).
6. **`Last_Transaction_Gap_Minutes` Sentinel (`9999.0`):**
   Verified identical row-for-row to `Previous_Transaction_Count == 0` (`9,622` Train / `2,372` Demo). Converted cleanly via `is_first_sender_txn` + sentinel clipping to `0.0`.

---

## 4. Train / Demo Identity & Temporal Overlap Analysis

| Dimension | Train Unique | Demo Unique | Demo Overlap in Train | Key Implication |
|---|---:|---:|---|---|
| `Transaction_Date` | `90` | `90` | `90/90` (`2026-01-01` – `2026-03-31`) | Identical calendar horizon; monthly fraud steady at `4.87%`–`5.10%` |
| `Transaction_ID` | `80,000` | `20,000` | `0` (`0.00%`) | Strict transaction-level separation |
| `Sender_ID` | `11,972` | `9,765` | `9,743/9,765` (`99.77%` uniq; **`99.79%` of Demo rows**) | Unseen-sender Demo subset is only `42` rows (`7.14%` fraud vs `5.00%` seen) |
| `Receiver_ID` | `16,497` | `10,929` | `10,508/10,929` (`96.15%` uniq; `97.29%` of rows) | Shared receiver graph across splits |
| `Device_ID` | `9,733` | `7,516` | `7,138/7,516` (`94.97%` uniq; `98.04%` of rows) | Shared device footprint |
| `IP_Address` | `79,828` | `19,988` | `78/19,988` (`0.39%` uniq) | Dynamically sampled per transaction |

**Root Cause Evidence (Unified 100K Timeline Split Randomly/Stratified 80/20):**  
Tracing sender `USR00962` across both files shows a `demo` transaction at `2026-02-26 23:00:12` with `Previous_Transaction_Count = 10`, followed `4.57` minutes later by a `train` transaction at `2026-02-26 23:04:46` with `Previous_Transaction_Count = 11`. Consequently, `upi_fraud_demo_20k.csv` measures **in-distribution generalization on unseen transactions from the same 90-day ecosystem**, not future temporal drift or cold-start unseen entities.

---

## 5. Recommended Training Strategy

1. **Strict Holdout Discipline:** Never use `upi_fraud_demo_20k.csv` during training, scaler/OHE fitting, hyperparameter search, or probability calibration.
2. **Primary Chronological Split Inside `upi_fraud_train_80k.csv` (`60d / 15d / 15d`):**
   - `train_60d` (`2026-01-01` – `2026-03-01`): `53,197` rows (`2,663` fraud, `5.0059%`)
   - `val_15d` (`2026-03-02` – `2026-03-16`): `13,328` rows (`657` fraud, `4.9295%`)
   - `internal_test_15d` (`2026-03-17` – `2026-03-31`): `13,475` rows (`680` fraud, `5.0464%`)
3. **Complementary Entity-Grouped Stress Validation (`StratifiedGroupKFold`, `groups=Sender_ID`):**
   Dry-run validation showed `train_60d` contains `9,583` (`18.01%`) `is_first_sender_txn` rows, whereas `val_15d` (`33`, `0.25%`) and `internal_test_15d` (`6`, `0.04%`) contain very few first-time senders while `demo_20k` contains `2,372` (`11.86%`). Adding 5-fold `StratifiedGroupKFold(groups=Sender_ID)` inside `train_80k` prevents overfitting to repeat-user regimes and verifies cold-start generalization before freezing final artifacts.
4. **Tier 1 vs Tier 2 Dual Runs:** Train candidate model families first on `tier1_app_behavioral` (`112` features) as the primary pre-auth model, then benchmark `tier2_with_receiver_intel` (`115` features) as a documented ablation.

---

## 6. Recommended Evaluation Strategy

1. **Primary Discrimination Metrics (5% Imbalanced Regime):**
   - **PR-AUC** (primary selection metric — sensitive to precision under 1:19 class ratio)
   - **ROC-AUC** (secondary ranking comparison)
   - **Recall @ Fixed Operational FPR** (`1%` and `2%` false-positive rate caps) and **Precision @ Top-K% Alert Queue**
2. **Calibration & Cost-Sensitive Thresholding:**
   - **Brier Score** and **Expected Calibration Error (ECE)** on `val_15d` before applying Platt / Isotonic calibration.
   - Decision threshold selected strictly on `val_15d` optimizing bank/UPI operational cost (FN vs FP review cost tradeoff), then locked before evaluating `internal_test_15d` and `demo_20k`.
3. **Diagnostic & Per-Scenario Audits:**
   - Recall and precision breakdown across all **5 `Fraud_Type` categories** (`Account Takeover`, `Phishing / Social Engineering`, `Rapid Transaction / Mule Activity`, `Impersonation`, `Suspicious Beneficiary`).
   - Explicit error-slice check on `is_first_sender_txn == 1` vs `0` and `Authentication_Method` slices.
4. **Demo Holdout Execution:** Evaluate the frozen pipeline + threshold in a single clean pass on `upi_fraud_demo_20k.csv` (`20,000` rows, `1,000` fraud).

---

## 7. Proposed Isolated Model Pipeline Architecture

```text
configs/
  custom_80k_20k_config.json          # Isolated 38-col schema, causal rules, tiers & paths
docs/custom_80k_20k/
  dataset_schema.md                   # Exact 38-col + 4-derived reference
  feature_engineering_plan.md         # Causal derivations, sentinel handling, Tier 1/2 spec
src/custom_80k_20k/
  __init__.py
  config.py                           # CustomDatasetConfig loader & schema verifier
  preprocessing.py                    # derive_causal_features, chronological_split, CustomFeaturePipeline
dataset/custom_80k_20k/
  raw/                                # Untouched input CSVs (80k train, 20k demo)
  processed/                          # Reserved for future train/val/internal_test artifacts
  audit/
    split_and_feature_summary.json    # Verified dry-run split counts & feature dimensions
models/custom_80k_20k/                # Isolated folder for future trained models & preprocessors
results/custom_80k_20k/
  reports/
    initial_dataset_audit.md          # This audit & architecture report
  metrics/                            # Reserved for future CV, val, internal_test & demo metrics
  plots/                              # Reserved for PR/ROC/calibration/SHAP plots
```

**Candidate Models for Next Phase (Pending Approval):**
1. **Baseline:** Class-weighted Logistic Regression (sanity benchmark for linear separability & `Amount_Deviation` dominance).
2. **Primary GBDT Candidates:** LightGBM, CatBoost, and XGBoost trained with early stopping on `val_15d` PR-AUC, plus calibrated probabilities and SHAP interpretability—keeping `src/backend` untouched unless explicit backend dual-registry integration is requested later.
