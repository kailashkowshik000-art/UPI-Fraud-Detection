# Stage 14 — Final 20K Demo Dataset Evaluation Report (`custom_80k_20k`)

**Evaluation Timestamp:** `2026-12-02T22:42:31`  
**Evaluation Script:** `src/custom_80k_20k/run_stage14_demo_eval.py`  
**Methodology Classification:** **Unseen-transaction, in-distribution evaluation — NOT unseen-user generalisation or real-world external validation.**  
`upi_fraud_demo_20k.csv` (`20,000` rows, `1,000` fraud labels, `19,000` genuine labels, `5.00%` fraud rate) shares **`9,743 / 9,765` (`99.7747%`) unique `Sender_ID`s** and **`19,958 / 20,000` (`99.79%`) transaction rows** with `upi_fraud_train_80k.csv` across the same 90-day timeline (`2026-01-01` – `2026-03-31`).

---

## 1. Integrity, Freeze & SHA-256 Verification

Zero retraining, recalibration, threshold tuning, hyperparameter tuning, or feature selection occurred in Stage 14. Both frozen Stage 13 bundles (`models/custom_80k_20k/tier1_champion` and `models/custom_80k_20k/tier2_champion`), all Stage 13 metrics, all legacy Stage 4–12 artifacts, and the FastAPI/PostgreSQL stack remained completely unmodified (`16 / 16` pre- vs. post-evaluation SHA-256 hashes matched identically).

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `dataset/custom_80k_20k/raw/upi_fraud_demo_20k.csv` | `4,799,067` | `df19098fc54e17ee94c025a0a23e5a3d49d3c27888217b5250069e00674a0ece` |
| `tier1_champion/model.joblib` | — | `e5a0c2f0e57c605391d4977ee87ac3c47dba794a1f4a52c40998e5c65a472bcb` |
| `tier1_champion/preprocessor.joblib` | — | `b1a37fd73b2694f685d8f10b4d1e6bb57821583705acee3a24d89c0c38fa079f` |
| `tier1_champion/platt_calibrator.joblib` | — | `4609831779f6ce70b53d1135a23cece253bef725abc0ffb72f6652037e9112f0` |
| `tier1_champion/metadata.json` | — | `05e408840bff5b43ae64f868db8adcae2e7cb902a457afa74e071e5d0eb044a7` |
| `tier2_champion/model.joblib` | — | `f84cdc28496a04271e715c337fe23e0b6b621c1ece664d52c5816e4bd4e1dff8` |
| `tier2_champion/preprocessor.joblib` | — | `ab4991a3e4d6f8ce19f54d86ed9d812e26ce647f39b4d895d01eee7aea8d6fab` |
| `tier2_champion/platt_calibrator.joblib` | — | `a135f578c6c86b3ae4608e5f35deea56c7a1600fc2cb2f4d408126282bf8e170` |
| `tier2_champion/metadata.json` | — | `f36caf33ad8dd9fb7dd22efd8a71c27330a8bebc09a9ffdfc48da0e4470bf803` |

- **Schema & Preprocessing Checks:** Verified exact `20,000` rows, `1,000` positive `Fraud_Label`, `19,000` negative `Fraud_Label`, exact feature order match (`112` features in Tier 1; `115` in Tier 2), and zero `Fraud_Type` or quarantined inputs.

---

## 2. Frozen Champion Performance on `upi_fraud_demo_20k.csv` vs. Stage 13 `internal_test_15d`

Full table exported in `stage14_model_comparison.csv`.

| Metric | Tier 1 Champion (`cost_sensitive CatBoost`, Thr=`0.843092`) |  |  | Tier 2 Champion (`smotenc CatBoost`, Thr=`0.564992`) |  |  |
|---|---:|---:|---:|---:|---:|---:|
|  | Stage 13 (`internal_test_15d`) | **Stage 14 (`demo_20k`)** | Delta | Stage 13 (`internal_test_15d`) | **Stage 14 (`demo_20k`)** | Delta |
| **PR-AUC** | `0.930503` | **`0.950377`** | `+0.019874` | `0.937363` | **`0.952355`** | `+0.014992` |
| **ROC-AUC** | `0.989486` | **`0.990564`** | `+0.001078` | `0.990959` | **`0.991118`** | `+0.000159` |
| **Precision** | `0.912052` | **`0.942122`** | `+0.030070` | `0.908800` | **`0.952226`** | `+0.043426` |
| **Recall** | `0.823529` | **`0.879000`** | `+0.055471` | `0.835294` | **`0.877000`** | `+0.041706` |
| **F1-score** | `0.865533` | **`0.909467`** | `+0.043934` | `0.870498` | **`0.913066`** | `+0.042568` |
| **Specificity** | `0.995780` | **`0.997158`** | `+0.001378` | `0.995545` | **`0.997684`** | `+0.002139` |
| **Accuracy** | `0.987087` | **`0.991250`** | `+0.004163` | `0.987458` | **`0.991650`** | `+0.004192` |
| **Balanced Accuracy** | `0.909654` | **`0.938079`** | `+0.028425` | `0.915420` | **`0.937342`** | `+0.021922` |
| **Brier Score (Raw)** | `0.016105` | **`0.012872`** | `-0.003233` | `0.010069` | **`0.007198`** | `-0.002871` |
| **Brier Score (Frozen Platt)** | `0.009900` | **`0.006993`** | `-0.002907` | `0.009446` | **`0.006847`** | `-0.002599` |
| **Confusion Matrix (TN / FP / FN / TP)** | `12,741 / 54 / 120 / 560` | **`18,946 / 54 / 121 / 879`** | — | `12,738 / 57 / 112 / 568` | **`18,956 / 44 / 123 / 877`** | — |

### Why Performance Improved Rather Than Degraded on `demo_20k`
Neither champion experienced performance degradation on `demo_20k`; instead, PR-AUC rose by `+0.0150`–`+0.0199` and F1 rose by `+0.0426`–`+0.0439`:
1. **In-Distribution Horizon vs. Tail Window:** `demo_20k` spans the exact 90-day generation window (`2026-01-01` – `2026-03-31`) matching `train_60d` (`2026-01-01` – `2026-03-01`), whereas `internal_test_15d` evaluated strictly on the late 15-day tail (`2026-03-17` – `2026-03-31`). Notably, `demo_20k` PR-AUC (`0.9504` / `0.9524`) aligns closely with Stage 13's `StratifiedGroupKFold` CV estimate (`0.9557` / `0.9593`).
2. **Cold-Start (`is_first_sender_txn == 1`) Cohort Lift:** `demo_20k` contains `2,372` (`11.86%`) first-sender transactions (`129` frauds), compared with `6` (`0.04%`, `0` frauds) in `internal_test_15d`. Both models score substantially higher on `is_first_sender_txn == 1` (`tier1_champion`: `PR-AUC = 0.9659`, `F1 = 0.9370`, `Recall = 0.9225`; `tier2_champion`: `PR-AUC = 0.9633`, `F1 = 0.9402`, `Recall = 0.9147`) than on repeat transactions (`0.9053` / `0.9090` F1), lifting aggregate Demo metrics.
3. **Unseen-Sender Cohort (`42` rows, `3` frauds):** Both champions scored `100%` (`3/3` TP, `0` FP, `0` FN), though the sample size (`42` rows) is too small to establish generalizable unseen-user performance.

---

## 3. Post-Evaluation `Fraud_Type` Scenario Analysis & Error Profile

Full breakdown exported in `stage14_scenario_performance.csv`. `Fraud_Type` was used strictly post-hoc on ground-truth fraud predictions.

| Fraud Scenario (`Fraud_Type`) | Support | Tier 1 TP / FN | Tier 1 Recall | Tier 2 TP / FN | Tier 2 Recall | Notes |
|---|---:|---|---:|---|---:|---|
| `Account Takeover` | `263` | `262 / 1` | **`99.62%`** | `261 / 2` | **`99.24%`** | Strongest scenario; driven by `Is_New_Device` & `Amount_Deviation` |
| `Phishing / Social Engineering` | `264` | `247 / 17` | **`93.56%`** | `242 / 22` | `91.67%` | Tier 1 catches `+5` more frauds (`247` vs `242`) |
| `Suspicious Beneficiary` | `112` | `102 / 10` | `91.07%` | `102 / 10` | `91.07%` | Identical recall across tiers despite `High_Risk_Receiver` in Tier 2 |
| `Rapid Transaction / Mule Activity` | `194` | `152 / 42` | `78.35%` | `156 / 38` | **`80.41%`** | Tier 2 receiver history rescues `+4` mule frauds (`156` vs `152`) |
| `Impersonation` | `167` | `116 / 51` | `69.46%` | `116 / 51` | `69.46%` | Primary missed-fraud source across both tiers (`51` FNs each) |
| **Genuine (`Fraud_Type = NULL`; FP Source)** | `19,000` | `TN=18,946 / FP=54` | `FPR = 0.284%` | `TN=18,956 / FP=44` | **`FPR = 0.232%`** | All FPs occur on genuine transactions (`Fraud_Type` is null) |

### False Negative & False Positive Diagnosis
- **False Negatives (`121` Tier 1, `123` Tier 2):** `Impersonation` (`51` FN) and `Rapid Transaction / Mule Activity` (`42` FN Tier 1, `38` FN Tier 2) together cause `76.9%` of Tier 1 FNs and `72.4%` of Tier 2 FNs. Missed frauds exhibit noticeably lower median `Amount_Deviation` (`0.6856` Tier 1 / `0.7161` Tier 2) and moderate median amount (`₹5,160.04` / `₹5,413.19`) compared with flagged transactions.
- **False Positives (`54` Tier 1, `44` Tier 2):** Because `Fraud_Type` is `NULL` on all genuine rows, FPs cannot be broken down by `Fraud_Type`; profiling pre-auth attributes shows FPs concentrate on genuine high-amount (`median ₹7,518.16` Tier 1 / `₹7,464.68` Tier 2, median `Amount_Deviation = 2.1883` / `1.4663`), `P2P` (`28` / `29`), `Is_New_Beneficiary == 1` (`47/54` = `87.0%` Tier 1; `41/44` = `93.2%` Tier 2) transactions. Tier 2 reduces FPs by `10` (`54 -> 44`) primarily by clearing genuine high-amount `P2M` / repeat-receiver transfers.

---

## 4. Probability Calibration Examination

- **`tier1_champion` (`cost_sensitive CatBoost`):** Balanced class weighting inflates raw mid-range risk estimates, yielding uncalibrated **`ECE = 0.025274`** and **`Brier = 0.012872`** (e.g., raw bin `[0.8, 0.9]` has mean predicted `0.8488` vs. empirical fraud rate `0.4328`). Applying the **frozen Stage 13 Platt calibrator** drops `demo_20k` **`ECE` to `0.001311`** (`-94.8%`) and **`Brier` to `0.006993`** (`[0.8, 0.9]` calibrates to `0.8654` predicted vs. `0.8649` empirical; `[0.9, 1.0]` calibrates to `0.9917` vs. `0.9925`).
- **`tier2_champion` (`smotenc CatBoost`):** Naturally better calibrated in raw space (`ECE = 0.004093`, `Brier = 0.007198`), with frozen Platt calibration tightening alignment further (`ECE = 0.001796`, `Brier = 0.006847`).

---

## 5. Required Stage 14 Deliverables (`results/custom_80k_20k/stage14/`)

- `results/custom_80k_20k/stage14/stage14_final_demo_evaluation_report.md`
- `results/custom_80k_20k/stage14/stage14_model_comparison.csv`
- `results/custom_80k_20k/stage14/stage14_scenario_performance.csv`
- `results/custom_80k_20k/stage14/stage14_confusion_matrices.png`
- `results/custom_80k_20k/stage14/stage14_precision_recall_curves.png`
- `results/custom_80k_20k/stage14/stage14_evaluation_manifest.json`

**Stop Condition Honored:** Execution halted cleanly after Stage 14 verification. Neither champion has been integrated into FastAPI or PostgreSQL, and the existing production/research model registry remains untouched.
