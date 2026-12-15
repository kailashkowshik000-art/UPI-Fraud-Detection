# Dataset Source and Authenticity Audit (`DATASET_AUTHENTICITY_AUDIT.md`)

**Project:** UPI Fraud Detection Using Machine Learning  
**Audit Target:** `dataset/upi_transactions.csv` and derived Phase 2–4 datasets  
**Audit Date:** November 12, 2026  
**Audit Mode:** Strictly Read-Only Forensic Source & Authenticity Investigation (no existing files, datasets, models, thresholds, or reports modified)

---

## Executive Verdict

> [!WARNING]
> **The dataset used in this project (`dataset/upi_transactions.csv`) does NOT contain genuine UPI transaction records and has NO external download URL (Kaggle, GitHub, NPCI, or banking source).**
>
> Forensic analysis proves with mathematical certainty (`Equals after CSV roundtrip: True`) that `dataset/upi_transactions.csv` was **generated locally as a 100% synthetic dataset** on November 2, 2026 by the repository's own script [`generate_dataset.py`](generate_dataset.py) (written ~91 seconds earlier). While its column naming borrows from the public PaySim mobile-money schema, it is **not even an export of the PaySim simulator**—it is a standalone NumPy/Python synthetic generator with deterministic seed `42` and hand-coded statistical rules.

### Summary of All 10 Audit Findings

| # | Investigation Area | Finding Summary | Evidence Basis |
| :---: | :--- | :--- | :--- |
| **1** | **Exact Original Source** | Local Python script `generate_dataset.py` (`generate_upi_dataset`), borrowing PaySim column naming. | Byte-equivalent CSV roundtrip reproduction (`Equals after CSV roundtrip: True`); timestamps. |
| **2** | **Original Download URL / Repo** | **None exists.** Not downloaded from Kaggle, GitHub, NPCI, or any external repository. | Workspace search found zero external dataset URLs; exact PRNG seed (`42`) matches local script. |
| **3** | **Dataset Composition** | **100% synthetic transactions** in raw CSV (`98,700` genuine + `1,300` fraud). Zero genuine UPI or external combined records. Phase 2+ `smotenc` train splits add `19,784` second-order synthetic fraud rows. | [`generate_dataset.py`](generate_dataset.py#L27-L163), [`src/preprocessing.py`](src/preprocessing.py#L420-L433). |
| **4** | **How `isFraud` Labels Were Assigned** | Assigned **by construction** to two separately generated blocks (`isFraud=0` for `98,700` rows, `isFraud=1` for `1,300` rows) before concatenating and sorting by `step`. | [`generate_dataset.py`](generate_dataset.py#L73-L157). |
| **5** | **Random vs. Real Fraud Labels** | **Neither real fraud logs nor post-hoc random label flipping.** Labels correspond deterministically to two separate parametric data-generating distributions. | 100% structural divergence (`newbalanceOrig == 0`, sender/receiver ID pools, `oldbalanceOrg/amount` ratio). |
| **6** | **Documentation Provenance Evidence** | Documentation is **incomplete and partially inaccurate**: `README.md` implies user-supplied CSV; Phase 1 ignores origin; Phase 7/8 call it a "PaySim derivative" without citing `generate_dataset.py`. | [`README.md`](README.md), [`reports/phase7_final_consistency_audit.md`](reports/phase7_final_consistency_audit.md#L27). |
| **7** | **Synthetic Data Generation Scripts** | Two synthetic mechanisms exist: (1) [`generate_dataset.py`](generate_dataset.py) (raw CSV generator), and (2) `SMOTENC` in [`src/preprocessing.py`](src/preprocessing.py#L420-L433) (training oversampler). | Full source inspection of both files. |
| **8** | **Modification During Preprocessing** | Raw `dataset/upi_transactions.csv` was **preserved unmodified**. Derived `processed_*.csv` and `phase4_*.csv` applied sorting, cleaning, column drops, causal features, scaling, Z/MAD/SVD features, and SMOTENC. | SHA-256 & dimensions intact (`100,000 x 11`); [`src/preprocessing.py`](src/preprocessing.py); [`src/anomaly_detection.py`](src/anomaly_detection.py). |
| **9** | **Target Leakage & Artificial Features** | Phase 3 remediated explicit post-transaction leakage (`newbalanceOrig`, `newbalanceDest`, `oldbalanceDest`, etc.). However, **generator-induced structural artifacts persist** in safe features (`balance_ratio_org`, `amount`, sender history). | `balance_ratio_org` lies strictly in `[0.66696, 0.99990)` for 1,300/1,300 frauds; fraud senders restricted to `U000001..U000500`. |
| **10** | **Evidence & Reproducibility** | Fully verified with exact file hashes, timestamps, code line citations, forensic invariants, and full in-memory CSV roundtrip equality. | Detailed sections below. |

---

## Detailed Forensic Investigation

### 1 & 2. Exact Original Source and Download URL / External Repository

- **Original Source:** [`generate_dataset.py`](generate_dataset.py) inside the local project root (`generate_upi_dataset(n_transactions=100000, fraud_rate=0.013)`).
- **External Download URL / Kaggle / GitHub Origin:** **None.** A workspace-wide search across all `.py`, `.md`, and `.txt` files found zero external dataset URLs, Kaggle slugs, GitHub repositories, or NPCI data citations. Furthermore, the workspace is not a Git repository.
- **Timeline & Hash Evidence:**
  - `generate_dataset.py`: `8,216` bytes, last modified `2026-11-02 19:13:37`
  - `dataset/upi_transactions.csv`: `8,357,017` bytes, last modified `2026-11-02 19:15:08`
  - `dataset/upi_transactions.csv` SHA-256: `79e693d21a43fd3060d29387e797b6c6a0b14a9f9f8ca12376082dbce6b939b4`
- **Deterministic Reproduction Proof:**
  Executing [`generate_upi_dataset(n_transactions=100000)`](generate_dataset.py#L27-L163) (with `np.random.seed(42)` and `random.seed(42)` at lines 24–25) in memory and performing a CSV string roundtrip produces an identical DataFrame across all `100,000` rows × `11` columns:
  ```text
  Equals after CSV roundtrip: True
  ```
  This establishes beyond doubt that `dataset/upi_transactions.csv` was created directly by running [`generate_dataset.py`](generate_dataset.py) rather than downloaded from any external source.
- **Why PaySim Was Referenced Elsewhere:**
  The column names (`step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`) and mobile-money transaction labels (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, `CASH_IN`) follow the schema conventions popularized by the PaySim simulator (Lopez-Rojas et al.). However, `dataset/upi_transactions.csv` is **not** a PaySim export—it uses stateless NumPy random distributions implemented purely in Python in [`generate_dataset.py`](generate_dataset.py).

---

### 3. Dataset Composition: Genuine vs. Synthetic vs. Combined Records

1. **Raw Dataset (`dataset/upi_transactions.csv`):**
   - **0 genuine UPI transaction records.**
   - **0 external / combined records from third-party datasets.**
   - **100,000 artificially generated synthetic records** (`98,700` rows labeled `isFraud = 0` + `1,300` rows labeled `isFraud = 1`).
2. **Domain Markers Conflicting with Real Indian UPI:**
   - **Transaction Types:** Includes `CASH_IN` and `CASH_OUT` (typical of agent-based mobile money benchmarks like PaySim/M-Pesa), whereas real Indian UPI traffic uses P2P, P2M, Collect, and Mandate/AutoPay flows.
   - **ID Space:** Uses artificial zero-padded pools of exactly `5,000` sender IDs (`U000001`–`U005000`) and `8,000` receiver IDs (`M000001`–`M008000`) ([`generate_dataset.py`](generate_dataset.py#L64-L68)) instead of VPA handles (`@okicici`, `@ybl`, etc.) or hashed real customer tokens.
   - **Timestamps:** Uses coarse uniform integer hours `step` in `[1, 743]` rather than sub-second timestamps with realistic diurnal traffic patterns.
3. **Second-Order Synthetic Records in Modeling Datasets (`*_smotenc.csv`):**
   - In [`src/preprocessing.py`](src/preprocessing.py#L420-L433), `SMOTENC(sampling_strategy=0.30, k_neighbors=5, random_state=42)` interpolated **`19,784` additional synthetic fraud vectors** on top of the already synthetic training partition (`70,000` → `89,784` rows; fraud count `935` → `20,719`).

---

### 4 & 5. How Fraud Labels (`isFraud`) Were Assigned

The `isFraud` target label (referenced as `is_fraud` in the audit prompt; actual column name in CSV is `isFraud`) was **neither extracted from confirmed real-world fraud incidents nor randomly flipped after transaction generation**. Instead, fraud and genuine transactions were generated as **two completely separate synthetic blocks** with different parameterized statistical rules, then shuffled and sorted by `step`:

- **Block 1 — Genuine (`n_genuine = 98,700`, `isFraud = 0`)** ([`generate_dataset.py`](generate_dataset.py#L73-L108)):
  - Sampled from all `5,000` senders and all `8,000` receivers.
  - Type probabilities: `[0.40, 0.30, 0.15, 0.10, 0.05]` for `["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]`.
  - Amounts skewed lower (`min = 1.32`, `median = 821.05`, `max = 200,000.00`).
  - Sender balance sampled independently via lognormal (`mean=9.0, sigma=1.5`); `newbalanceOrig` calculated via arithmetic subtraction clipped at zero: `(oldbalanceOrg - amount).clip(0).round(2)`.
- **Block 2 — Fraud (`n_fraud = 1,300`, `isFraud = 1`)** ([`generate_dataset.py`](generate_dataset.py#L113-L143)):
  - **Restricted ID pools:** `nameOrig` sampled strictly from `sender_ids[:500]` (`U000001`–`U000500`; `455` unique observed in fraud), and `nameDest` sampled strictly from `receiver_ids[:200]` (`M000001`–`M000200`; `200` unique observed in fraud).
  - **Type bias:** Heavily shifted toward `CASH_OUT` (40%, `540` observed) and `TRANSFER` (35%, `457` observed), with `DEBIT` (`128`), `PAYMENT` (`115`), `CASH_IN` (`60`).
  - **High-value amount regimes:** `pattern` sampled with probabilities `[0.4, 0.35, 0.25]` across `"large"`, `"medium"`, and `"small_rapid"` (`min = 1,067.71`, `median = 66,114.72`, `max = 499,443.24`).
  - **Forced pre- and post-transaction balances (lines 139–140):**
    - `fraud_data["oldbalanceOrg"] = (fraud_data["amount"] * np.random.uniform(1.0, 1.5, size=n_fraud)).round(2)`
    - `fraud_data["newbalanceOrig"] = np.zeros(n_fraud)  # Account drained`
- **Concatenation & Ordering** ([`generate_dataset.py`](generate_dataset.py#L150-L163)):
  - Blocks concatenated, shuffled (`random_state=42`), sorted by `step`, assigned sequential `TXN00000001`–`TXN00100000`, and injected with `100` intentional missing values (`50` in `oldbalanceDest`, `50` in `newbalanceDest`).

#### Forensic Verification Metrics on `dataset/upi_transactions.csv`

| Forensic Invariant | Genuine (`isFraud = 0`, `n = 98,700`) | Fraud (`isFraud = 1`, `n = 1,300`) | Evidence / Implication |
| :--- | :--- | :--- | :--- |
| **Sender ID Range** | `U000001`–`U005000` (`5,000` unique) | `U000001`–`U000500` (`455` unique) | Fraud restricted to first 10% of sender pool. |
| **Receiver ID Range** | `M000001`–`M008000` (`8,000` unique) | `M000001`–`M000200` (`200` unique) | Fraud restricted to first 2.5% of receiver pool. |
| **`newbalanceOrig == 0`** | `15,392 / 98,700` (`15.59%`) | **`1,300 / 1,300` (`100.00%`)** | Artificially forced to zero in every fraud row. |
| **`oldbalanceOrg < amount`** | `15,392 / 98,700` (`15.59%`) | **`0 / 1,300` (`0.00%`)** | Fraud never overdrafts because `oldbalanceOrg = amount * U(1.0, 1.5)`. |
| **Consistent `newbalanceOrig` Arithmetic** | **`98,700 / 98,700` (`100.00%`)** | **`0 / 1,300` (`0.00%`)** | Fraud violates `max(oldbalanceOrg - amount, 0)` on 100% of rows (exact `oldbalanceOrg / amount` observed range: `1.00008`–`1.49934`). |
| **`amount` Median (Min – Max)** | `821.05` (`1.32` – `200,000.00`) | `66,114.72` (`1,067.71` – `499,443.24`) | Nearly two orders of magnitude median separation. |
| **Null Values** | `50` `oldbalanceDest`, `50` `newbalanceDest` | (Combined total `100` injected nulls) | Exact match to lines 160–163 of `generate_dataset.py`. |

---

### 6. Assessment of Project Documentation on Dataset Origin

Existing documentation provides **fragmented and inconsistent evidence** regarding dataset origin:

1. [`README.md`](README.md): Instructs *"Place your UPI transaction CSV file in the `dataset/` folder"* and never discloses [`generate_dataset.py`](generate_dataset.py) or synthetic data generation.
2. [`reports/phase1_dataset_inspection.txt`](reports/phase1_dataset_inspection.txt) & [`src/data_loader.py`](src/data_loader.py): Perform schema/statistic inspection on whatever CSV is found in `dataset/` without checking or documenting data provenance.
3. [`reports/phase3_transaction_time_feature_audit.md`](reports/phase3_transaction_time_feature_audit.md): Uncovered key synthetic anomalies empirically (notably that `1,300/1,300` fraud transactions had `newbalanceOrig = 0.00` despite `amount < oldbalanceOrg`), motivating post-transaction feature removal.
4. [`reports/phase7_final_consistency_audit.md`](reports/phase7_final_consistency_audit.md#L27-L55): Correctly warned that the dataset is not live NPCI/UPI telemetry, **but inaccurately classified it as a "PaySim derivative" generated via "an agent-based financial simulation engine"** rather than tracing it to [`generate_dataset.py`](generate_dataset.py).

Thus, prior documentation established that the data was simulated, **but did not previously identify the true local Python script origin (`generate_dataset.py`)**.

---

### 7. Synthetic-Data Generation Scripts Identified

| Script / Function | Role | Key Parameters / Mechanism | Output Artifact |
| :--- | :--- | :--- | :--- |
| [`generate_dataset.py`](generate_dataset.py) (`generate_upi_dataset`) | Primary raw dataset generator | `n_transactions=100000`, `fraud_rate=0.013`, `seed=42`, separate genuine & fraud NumPy distributions | `dataset/upi_transactions.csv` (`100,000 × 11`) |
| [`src/preprocessing.py`](src/preprocessing.py#L420-L433) (`step7_handle_imbalance`) | Training minority oversampler | `SMOTENC(sampling_strategy=0.30, k_neighbors=5, random_state=42)` synthesizing `+19,784` fraud samples in scaled feature space | `dataset/processed_train_smotenc.csv` (`89,784 × 15`) → `dataset/phase4_train_smotenc.csv` (`89,784 × 42`) |

---

### 8. Was the Dataset Modified During Preprocessing?

- **Raw Source CSV:** **`dataset/upi_transactions.csv` was NOT modified.** It remains exact (`100,000` rows × `11` columns, `8,357,017` bytes, SHA-256 `79e693d21a43fd3060d29387e797b6c6a0b14a9f9f8ca12376082dbce6b939b4`). [`src/config.py`](src/config.py) explicitly isolates `get_dataset_path()` from `processed_*.csv`.
- **Derived Pipeline Datasets (`processed_*.csv` and `phase4_*.csv`):**
  The preprocessing and feature engineering pipeline (`src/preprocessing.py`, `src/anomaly_detection.py`) produced derived datasets without altering the raw file:
  1. **Median Imputation ([`src/preprocessing.py`](src/preprocessing.py#L126-L131)):** Filled the `50 + 50` missing values in `oldbalanceDest` and `newbalanceDest`.
  2. **Chronological Sort & Causal Sender Profiling ([`src/preprocessing.py`](src/preprocessing.py#L168-L179)):** Sorted by `['step', 'transaction_id']` and added strictly causal prior-history features `txn_count_sender` (`cumcount()`) and `avg_amount_sender` (`shift(1).expanding().mean().fillna(0.0)`).
  3. **Feature Engineering & Leakage Remediation ([`src/preprocessing.py`](src/preprocessing.py#L201-L243)):** Derived `balance_ratio_org`, `amount_to_avg_ratio`, `hour_of_day`, `is_new_sender`; dropped `transaction_id`, `newbalanceOrig`, `newbalanceDest`, `nameOrig`, `nameDest`, `oldbalanceDest`; and verified exclusion of `balance_change_org`, `balance_change_dest`, `amount_balance_diff`, and `account_drained`.
  4. **70/15/15 Chronological Split & RobustScaler ([`src/preprocessing.py`](src/preprocessing.py#L284-L340)):** Split `70,000` / `15,000` / `15,000`, fit `RobustScaler` on train only, one-hot encoded `type`, yielding `15`-column `processed_*.csv` datasets (`isFraud` sums: `935` train orig, `20,719` train smotenc, `188` val, `177` test).
  5. **Phase 4 Anomaly & SVD Features ([`src/anomaly_detection.py`](src/anomaly_detection.py), [`reports/phase4_final_technical_audit.md`](reports/phase4_final_technical_audit.md#L38-L72)):** Added `27` derived features (`5` Robust Z-scores, `5` Standard Z-scores, `10` feature anomaly flags, `2` composite flags, `1` anomaly count, `3` causal `TruncatedSVD` components, `1` SVD deviation score), yielding `42`-column `phase4_*.csv` datasets (`41` features + `isFraud`).

---

### 9. Target Leakage and Artificially Generated Features

A two-level distinction must be drawn between **pipeline leakage** and **underlying generator artifacts**:

1. **Pipeline-Level Target Leakage (Largely Remediated):**
   - **Resolved post-transaction leakage:** Pre-remediation Phase 2/3 originally included `balance_change_org`, `balance_change_dest`, `amount_balance_diff`, and `account_drained` derived from `newbalanceOrig` and `newbalanceDest`, all of which directly encoded [`generate_dataset.py`](generate_dataset.py#L140)'s synthetic `newbalanceOrig = 0` rule. Phase 3 remediation removed all of them (`processed_*.csv` columns verified: `['step', 'amount', 'oldbalanceOrg', 'txn_count_sender', 'avg_amount_sender', 'balance_ratio_org', 'amount_to_avg_ratio', 'hour_of_day', 'is_new_sender', 'type_CASH_IN', 'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER', 'isFraud']`).
   - **Benign global-median detail:** `step2_handle_missing_values` ([`src/preprocessing.py`](src/preprocessing.py#L129-L131)) computes full-dataset medians before splitting, but only on `oldbalanceDest` and `newbalanceDest`, which are both dropped in `step4_feature_engineering` (line 241) and never reach any downstream feature or model.
   - **Temporal / SVD causality:** Phase 4 causal history (`shift(1)`) and train-only `RobustZScoreDetector.fit()` / `SVDUserProfiler.fit()` isolation were verified cleanly in [`reports/phase4_final_technical_audit.md`](reports/phase4_final_technical_audit.md#L77-L97).

2. **Generator-Induced Synthetic Separability ("Data-Generation Artifacts" in Remaining Safe Features):**
   Even though post-transaction columns were cleanly removed and every remaining feature in `processed_*.csv` and `phase4_*.csv` is strictly pre-authorization and causally valid, **models can still exploit artificial mathematical artifacts baked into the raw data by [`generate_dataset.py`](generate_dataset.py)**:
   - **`balance_ratio_org` Bounded-Interval Artifact:** Because [`generate_dataset.py`](generate_dataset.py#L139) forces `oldbalanceOrg = amount * U(1.0, 1.5)` for all frauds, the ratio `balance_ratio_org = amount / (oldbalanceOrg + 1.0)` falls strictly inside **`[0.66696, 0.99990)` for 1,300 out of 1,300 fraud rows (`100.00%`)**, whereas genuine transactions span `9.43e-06` to `1,175.08` (median `0.10665`, with `15,391 / 98,700` genuine rows having `balance_ratio_org >= 1.0`). Tree ensembles (`XGBoost`, `LightGBM`, `CatBoost`) can trivially isolate that synthetic `[0.667, 1.0)` interval.
   - **Dual-Distribution `amount` & `type` Shifts:** Fraud amounts (`median = 66,114.72`) and types (`76.7%` `CASH_OUT`/`TRANSFER`) come from a completely disjoint parametric generator block.
   - **Causal Sender Pool Signal:** Because only `U000001`–`U000500` can originate fraud (while also originating ~1/10th of genuine transactions), repeated-sender features (`avg_amount_sender`, `txn_count_sender`, `svd_comp_*`) inherit subtle population differences originating from the synthetic ID-pool partition.

---

## Final Audit Conclusions & Scientific Caveats

1. **Not Authentic UPI Telemetry:** `dataset/upi_transactions.csv` is **100% synthetic data** generated locally by [`generate_dataset.py`](generate_dataset.py), with no Kaggle, GitHub, NPCI, or real banking origin.
2. **Exact Reproducibility Without External Data:** Every row, column, timestamp step, missing value, and `isFraud` label in `dataset/upi_transactions.csv` is deterministically reproduced (`Equals after CSV roundtrip: True`) by running `generate_upi_dataset(n_transactions=100000)` with seed `42`.
3. **Methodology vs. Generalization:** While the Phase 3–8 engineering pipeline itself (chronological splitting, causal expanding windows, post-transaction feature removal, validation-only threshold tuning, untouched chronological test evaluation) is methodologically sound as an **offline experimental benchmark**, all observed model metrics (recall, precision, F1, AUC, and INR cost reductions) measure how well classifiers separate **the synthetic parametric distributions defined in [`generate_dataset.py`](generate_dataset.py)**—**NOT** real-world UPI fraud detection performance.
