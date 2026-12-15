# Stage 13 — Pre-Training Validation, Model Training & Internal Validation Report

**Pipeline:** `custom_80k_20k`  
**Random Seed:** `42`  
**Demo Holdout Status:** **SEALED** (`upi_fraud_demo_20k.csv` was checked strictly at raw CSV header level during Step 1 index validation and **NOT accessed** during training, resampling, tuning, calibration, threshold optimization, or internal evaluation).

---

## 1. Pre-Training Validation Summary

### 1.1 CSV Index & Schema Verification
Verified via raw CSV header inspection (`dataset/custom_80k_20k/audit/stage13_pretraining_checks.json`):
- `upi_fraud_train_80k.csv`: `38` columns (`train_matches_expected_exactly: true`), `0` exported index columns (`index` or `Unnamed: 0` absent).
- `upi_fraud_demo_20k.csv`: `38` columns (`demo_matches_expected_exactly: true`), `0` exported index columns.
- Column 1–5 verified: `Transaction_ID`, `Transaction_Timestamp`, `Sender_ID`, `Receiver_ID`, `Transaction_Amount_INR`.

### 1.2 Feature & Causality Checks on `upi_fraud_train_80k.csv`
- **Quarantined / Excluded (10 raw columns):** `Fraud_Label` (target), `Fraud_Type` (100% post-hoc fraud subtype label), `Transaction_Status` (post-settlement outcome), `Transaction_ID`, `Sender_ID`, `Receiver_ID`, `Device_ID`, `IP_Address`, `Transaction_Timestamp`, `Transaction_Date`.
- **Receiver Feature Causality Check:** Across all `80,000` training rows sorted by `(Transaction_Timestamp, Transaction_ID)`:
  - `Receiver_Transaction_Count` monotonic decreases per `Receiver_ID`: **`0`**
  - `Receiver_Unique_Senders` monotonic decreases per `Receiver_ID`: **`0`**
  - Static-count multi-transaction receivers: **`0`** (varying: `14,389`)
  - Sender `Previous_Transaction_Count` monotonic decreases: **`0`**
  - Confirmed strictly causal (cumulative historical counters, not future aggregates).
- **Sentinel Handling:** `Last_Transaction_Gap_Minutes == 9999.0` converted to explicit binary flag `is_first_sender_txn` (`1`/`0`) and replaced with `0.0` before `RobustScaler` fitting.
- **Tier Separation Preserved:**
  - `tier1_app_behavioral`: `112` dense features (`13` numerical, `7` binary, `92` OHE from `9` categoricals). Excludes all receiver intelligence (`High_Risk_Receiver`, `Receiver_Transaction_Count`, `Receiver_Unique_Senders`).
  - `tier2_with_receiver_intel`: `115` dense features (`15` numerical, `8` binary, `92` OHE). Adds receiver intelligence strictly as an ablation benchmark.

### 1.3 Temporal Split Integrity (`upi_fraud_train_80k.csv`)
- **`train_60d`** (`2026-01-01` – `2026-03-01`): `53,197` rows (`2,663` fraud, `5.0059%`)
- **`val_15d`** (`2026-03-02` – `2026-03-16`): `13,328` rows (`657` fraud, `4.9295%`) — primary selection, threshold tuning, and Platt calibration partition
- **`internal_test_15d`** (`2026-03-17` – `2026-03-31`): `13,475` rows (`680` fraud, `5.0464%`) — untouched internal future evaluation partition

---

## 2. Chronological Validation & Internal Test Comparison (All 20 Runs)

All scalers, encoders, and `SMOTENC(sampling_strategy=0.5, random_state=42)` resamplers were fitted **strictly on `train_60d`** (`53,197` rows; `75,801` rows after SMOTENC with `25,267` minority samples). F1-optimal thresholds (`val_thr_f1`) were selected **strictly on `val_15d`** and locked before scoring `internal_test_15d`.

### 2.1 Tier 1 (`tier1_app_behavioral` — 112 Features)

| Model | Strategy | `val_15d` PR-AUC | `val_15d` ROC-AUC | Locked Thr | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 | Test R@1%FPR | Test Conf. Matrix (TN / FP / FN / TP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CatBoost** *(Champion)* | Cost-Sensitive | **0.9410** | **0.9924** | 0.8431 | **0.9305** | 0.9895 | 0.9121 | 0.8235 | 0.8655 | **0.8779** | 12,741 / 54 / 120 / 560 |
| **CatBoost** | SMOTENC | 0.9388 | 0.9915 | 0.5426 | 0.9282 | 0.9889 | 0.9337 | 0.8074 | 0.8659 | 0.8750 | 12,756 / 39 / 131 / 549 |
| **Random Forest** | Cost-Sensitive | 0.9359 | 0.9921 | 0.6085 | 0.9278 | **0.9895** | 0.9154 | 0.8118 | 0.8605 | 0.8662 | 12,744 / 51 / 128 / 552 |
| **XGBoost** | Cost-Sensitive | 0.9359 | 0.9906 | 0.8668 | 0.9258 | 0.9887 | **0.9462** | 0.8015 | **0.8678** | 0.8676 | 12,764 / 31 / 135 / 545 |
| **LightGBM** | SMOTENC | 0.9343 | 0.9909 | 0.4743 | 0.9238 | 0.9876 | 0.9109 | 0.8118 | 0.8585 | 0.8676 | 12,741 / 54 / 128 / 552 |
| **XGBoost** | SMOTENC | 0.9338 | 0.9911 | 0.4831 | 0.9250 | 0.9880 | 0.9019 | **0.8250** | 0.8618 | 0.8691 | 12,734 / 61 / 119 / 561 |
| **LightGBM** | Cost-Sensitive | 0.9330 | 0.9890 | 0.8190 | 0.9223 | 0.9869 | 0.9458 | 0.7956 | 0.8642 | 0.8721 | 12,764 / 31 / 139 / 541 |
| **Logistic Regression** | Cost-Sensitive | 0.9307 | 0.9907 | 0.9341 | 0.9201 | 0.9882 | 0.9064 | 0.8118 | 0.8565 | 0.8559 | 12,738 / 57 / 128 / 552 |
| **Random Forest** | SMOTENC | 0.9278 | 0.9904 | 0.5165 | 0.9193 | 0.9867 | 0.9047 | 0.7956 | 0.8466 | 0.8618 | 12,738 / 57 / 139 / 541 |
| **Logistic Regression** | SMOTENC | 0.9035 | 0.9827 | 0.9311 | 0.8965 | 0.9803 | 0.9521 | 0.7603 | 0.8455 | 0.8191 | 12,769 / 26 / 163 / 517 |

### 2.2 Tier 2 (`tier2_with_receiver_intel` — 115 Features)

| Model | Strategy | `val_15d` PR-AUC | `val_15d` ROC-AUC | Locked Thr | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 | Test R@1%FPR | Test Conf. Matrix (TN / FP / FN / TP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CatBoost** *(Val Champion)* | SMOTENC | **0.9478** | 0.9925 | 0.5650 | 0.9374 | 0.9910 | 0.9088 | 0.8353 | 0.8705 | 0.8706 | 12,738 / 57 / 112 / 568 |
| **CatBoost** *(Best Test)* | Cost-Sensitive | 0.9474 | **0.9930** | 0.8666 | **0.9413** | 0.9913 | 0.9342 | 0.8353 | 0.8820 | **0.8882** | 12,755 / 40 / 112 / 568 |
| **XGBoost** | Cost-Sensitive | 0.9455 | 0.9923 | 0.8307 | 0.9379 | 0.9912 | 0.9363 | 0.8221 | 0.8755 | **0.8882** | 12,757 / 38 / 121 / 559 |
| **LightGBM** | SMOTENC | 0.9452 | 0.9923 | 0.7422 | 0.9354 | 0.9909 | **0.9517** | 0.8118 | 0.8762 | 0.8676 | 12,767 / 28 / 128 / 552 |
| **XGBoost** | SMOTENC | 0.9441 | 0.9925 | 0.5304 | 0.9387 | 0.9912 | 0.9111 | **0.8588** | **0.8842** | 0.8838 | 12,738 / 57 / 96 / 584 |
| **LightGBM** | Cost-Sensitive | 0.9425 | 0.9916 | 0.8095 | 0.9336 | 0.9903 | 0.9289 | 0.8265 | 0.8747 | 0.8706 | 12,752 / 43 / 118 / 562 |
| **Random Forest** | Cost-Sensitive | 0.9419 | 0.9929 | 0.6031 | 0.9362 | **0.9914** | 0.9091 | 0.8235 | 0.8642 | 0.8662 | 12,739 / 56 / 120 / 560 |
| **Logistic Regression** | Cost-Sensitive | 0.9397 | 0.9912 | 0.9590 | 0.9343 | 0.9911 | 0.9366 | 0.8250 | 0.8772 | 0.8809 | 12,757 / 38 / 119 / 561 |
| **Random Forest** | SMOTENC | 0.9349 | 0.9919 | 0.5081 | 0.9264 | 0.9896 | 0.8934 | 0.8132 | 0.8514 | 0.8765 | 12,729 / 66 / 127 / 553 |
| **Logistic Regression** | SMOTENC | 0.9147 | 0.9853 | 0.9357 | 0.9118 | 0.9842 | 0.9266 | 0.7794 | 0.8466 | 0.8397 | 12,753 / 42 / 150 / 530 |

---

## 3. Ablation & Strategy Findings

1. **Tier 1 vs Tier 2 Ablation:**
   - Adding the 3 causal/watchlist receiver intelligence columns (`Receiver_Transaction_Count`, `Receiver_Unique_Senders`, `High_Risk_Receiver`) raises validation PR-AUC from `0.9410` to `0.9478` (`+0.0069`) and internal test PR-AUC from `0.9305` (Tier 1 CatBoost) to `0.9413` (Tier 2 CatBoost Cost-Sensitive, `+0.0108`).
   - Error-slice breakdown (`error_slices_internal_test_tier1.csv` vs `tier2.csv`) pinpoints where the lift comes from:
     - `Rapid Transaction / Mule Activity`: recall improves from **`70.51%`** (`110/156`) in Tier 1 to **`78.21%`** (`122/156`) in Tier 2.
     - `Suspicious Beneficiary`: recall improves from **`89.29%`** (`75/84`) in Tier 1 to **`92.86%`** (`78/84`) in Tier 2.
     - `Account Takeover` (`98.26%` Tier 1, `97.09%` Tier 2) and `Phishing / Social Engineering` (`82.35%` both) remain strongly captured by behavioral features alone.
2. **SMOTENC vs Cost-Sensitive Comparison:**
   - **Cost-sensitive weighting outperforms SMOTENC** on `internal_test_15d` PR-AUC across **4 of 5 models on Tier 1** (and CatBoost `0.9305` vs `0.9282`) and wins overall internal-test PR-AUC on Tier 2 (`0.9413` vs `0.9374`), with ~`1.5x–2x` faster training and no synthetic sample distortion in high-dimensional city/state spaces (most pronounced on Logistic Regression: Tier 1 `0.9201` CS vs `0.8965` SMOTENC).
   - **Probability Calibration:** Uncalibrated `cost_sensitive` CatBoost has an inflated Brier score (`0.0161` on Tier 1) because balanced weighting shifts raw probabilities upward (`val_thr_f1 = 0.8431`). Fitting post-hoc Platt scaling strictly on `val_15d` lowers `internal_test_15d` Brier score to **`0.009900`** (Tier 1) and **`0.009446`** (Tier 2) while preserving exact ranking (`PR-AUC = 0.9305` / `0.9374`) and shifting the operating threshold back to natural risk levels (`0.4320` / `0.4418`).
   - **Cost-Weighted Threshold (`FN:FP = 10:1`):** Achieves `90.88%` recall at `70.55%` precision (`thr = 0.41`) for Tier 1 CatBoost and `93.24%` recall at `65.97%` precision (`thr = 0.15`) for Tier 2 CatBoost SMOTENC on `internal_test_15d`.

---

## 4. Complementary Unseen-Sender Diagnostic (`StratifiedGroupKFold`, `k=5` inside `train_60d`)

Zero `Sender_ID` overlap across any fold; preprocessing and `SMOTENC` fitted strictly inside each 4-fold training subset.

| Tier | Strategy | Model | CV PR-AUC (Mean ± Std) | CV ROC-AUC (Mean ± Std) | CV F1 (Mean ± Std) | CV Precision | CV Recall |
|---|---|---|---:|---:|---:|---:|---:|
| Tier 1 | Cost-Sensitive | **CatBoost** | **0.9557 ± 0.0097** | **0.9928 ± 0.0022** | 0.9164 ± 0.0127 | 0.9500 | **0.8855** |
| Tier 1 | SMOTENC | CatBoost | 0.9543 ± 0.0082 | 0.9920 ± 0.0019 | 0.9150 ± 0.0121 | 0.9673 | 0.8686 |
| Tier 1 | Cost-Sensitive | XGBoost | 0.9536 ± 0.0092 | 0.9920 ± 0.0023 | **0.9165 ± 0.0140** | **0.9679** | 0.8705 |
| Tier 1 | Cost-Sensitive | Random Forest | 0.9526 ± 0.0114 | 0.9917 ± 0.0028 | 0.9115 ± 0.0175 | 0.9662 | 0.8633 |
| Tier 1 | SMOTENC | XGBoost | 0.9525 ± 0.0074 | 0.9915 ± 0.0020 | 0.9164 ± 0.0118 | 0.9611 | 0.8761 |
| Tier 1 | SMOTENC | LightGBM | 0.9524 ± 0.0081 | 0.9915 ± 0.0019 | 0.9160 ± 0.0118 | 0.9570 | 0.8787 |
| Tier 1 | Cost-Sensitive | LightGBM | 0.9520 ± 0.0107 | 0.9916 ± 0.0030 | 0.9154 ± 0.0126 | 0.9661 | 0.8701 |
| Tier 1 | SMOTENC | Random Forest | 0.9502 ± 0.0097 | 0.9909 ± 0.0022 | 0.9093 ± 0.0143 | 0.9417 | 0.8795 |
| Tier 1 | Cost-Sensitive | Logistic Regression | 0.9499 ± 0.0100 | 0.9898 ± 0.0039 | 0.9137 ± 0.0107 | 0.9585 | 0.8731 |
| Tier 1 | SMOTENC | Logistic Regression | 0.9376 ± 0.0083 | 0.9851 ± 0.0029 | 0.9056 ± 0.0109 | 0.9682 | 0.8509 |
| Tier 2 | Cost-Sensitive | **CatBoost** | **0.9593 ± 0.0093** | **0.9934 ± 0.0020** | **0.9224 ± 0.0108** | **0.9664** | 0.8825 |
| Tier 2 | Cost-Sensitive | XGBoost | 0.9574 ± 0.0083 | 0.9928 ± 0.0023 | 0.9206 ± 0.0112 | 0.9554 | **0.8885** |
| Tier 2 | Cost-Sensitive | LightGBM | 0.9561 ± 0.0094 | 0.9923 ± 0.0028 | 0.9194 ± 0.0101 | 0.9574 | 0.8843 |
| Tier 2 | Cost-Sensitive | Random Forest | 0.9554 ± 0.0118 | 0.9923 ± 0.0030 | 0.9148 ± 0.0179 | 0.9558 | 0.8772 |
| Tier 2 | Cost-Sensitive | Logistic Regression | 0.9530 ± 0.0081 | 0.9903 ± 0.0040 | 0.9169 ± 0.0115 | 0.9613 | 0.8765 |

Both tiers generalize strongly to completely unseen senders (`0.9557` Tier 1 / `0.9593` Tier 2 PR-AUC), proving the models learn transactional/behavioral fraud signatures rather than memorizing sender identities. *(Logistic Regression hit `max_iter=1500` convergence warnings in some `lbfgs` folds, with stable metrics; tree models converged cleanly).*

---

## 5. Feature Importance & Error Slice Audit (`internal_test_15d`)

**Top 10 Drivers — Tier 1 Champion (`CatBoost Cost-Sensitive`):**
- **Gain Importance:** `Amount_Deviation` (`24.08%`), `Transaction_Amount_INR` (`18.51%`), `Average_Transaction_Amount_INR` (`10.07%`), `Failed_PIN_Attempts` (`9.06%`), `Is_New_Beneficiary` (`5.75%`), `Last_Transaction_Gap_Minutes` (`3.12%`), `Account_Age_Days` (`2.90%`), `day_of_week` (`2.14%`), `Authentication_Method_Device PIN` (`1.39%`), `Previous_Transaction_Count` (`1.34%`).
- **Top 5 Mean |SHAP| (`internal_test_15d`, `n=2,000` sample):** `num__Amount_Deviation` (`2.746`), `num__Transaction_Amount_INR` (`2.251`), `bin__Is_New_Beneficiary` (`1.463`), `num__Failed_PIN_Attempts` (`1.411`), `num__Average_Transaction_Amount_INR` (`0.378`).
- **Tier 2 Champion Additions:** `num__Receiver_Unique_Senders` (`4.93%`), `num__Receiver_Transaction_Count` (`3.79%`), `bin__High_Risk_Receiver` (`0.38%`).
- **Synthetic `Device PIN` Note:** `0/637` frauds on `Authentication_Method == "Device PIN"` in `internal_test_15d` (`0.00%` FPR in Tier 1, `0.16%` FPR in Tier 2).

---

## 6. Saved Artifacts & Strict Preservation Check

- **Models (`models/custom_80k_20k/`):** `tier1_champion/`, `tier1_cost_sensitive_best/`, `tier1_smotenc_best/`, `tier2_champion/` (each containing `model.joblib`, `preprocessor.joblib`, `metadata.json`, plus `platt_calibrator.joblib` on champions).
- **Metrics (`results/custom_80k_20k/metrics/`):** `chronological_and_internal_test_metrics.csv`, `grouped_cv_sender_folds.csv`, `grouped_cv_sender_summary.csv`, `feature_importance_tier1_champion.csv`, `feature_importance_tier2_champion.csv`, `shap_top15_tier1_champion.csv`, `error_slices_internal_test_tier1.csv`, `error_slices_internal_test_tier2.csv`, `training_manifest.json`.
- **Plots (`results/custom_80k_20k/plots/`):** `model_comparison_prauc_rocauc.png`, `pr_roc_curves_internal_test.png`, `confusion_matrices_internal_test.png`, `feature_importance_top20.png`.
- **Preservation:** Zero modifications to existing `dataset/synthetic_2026/`, `models/synthetic_2026/`, `configs/dataset_config.json`, `results/stage5`–`stage12`, `src/backend/`, or PostgreSQL schemas.

---

## Next Step — Awaiting Approval for 20K Demo Holdout

Per Stage 13 governance, execution has **stopped prior to opening `upi_fraud_demo_20k.csv`** for evaluation.  
Please confirm which frozen model bundle(s) and threshold mode you approve for final one-pass evaluation on the sealed 20K holdout (note: `99.79%` of Demo rows share `Sender_ID` with `train_80k`, so Demo evaluation will be documented explicitly as an **in-distribution unseen-transaction evaluation**, not an unseen-user evaluation):
1. **Primary recommendation:** `tier1_champion` (`CatBoost` cost-sensitive + Platt calibration) alongside `tier2_champion` (`CatBoost` — note Tier 2 `cost_sensitive` achieved higher internal-test PR-AUC `0.9413` while `smotenc` achieved slightly higher val PR-AUC `0.9478`; both can be scored cleanly on `demo_20k` once approved).
