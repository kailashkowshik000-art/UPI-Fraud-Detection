# Research Evidence Inventory — UPI Fraud Detection and Intelligence Platform

**Audit Date:** December 16, 2026  
**Scope:** Complete repository inspection (`reports/`, `results/`, `docs/`, `src/`, `dataset/`, `tests/`, root audits) with zero modifications to source code, datasets, or trained models.

---

## 1. Verified Facts (Directly Observed in Code, Artifacts, and Reports)

### A. Legacy Benchmark Corpus (`dataset/upi_transactions.csv` — Phases 1–8)
- **Provenance (`DATASET_AUTHENTICITY_AUDIT.md`)**: `100,000` synthetic transactions generated deterministically (`seed=42`) by `generate_dataset.py` (`98,700` genuine, `1,300` fraud; `1.30%` prevalence; PaySim-like column naming).
- **Chronological Splits (`reports/phase3_eda_report.md`, `reports/phase5_model_training_report.md`, `reports/phase7_final_evaluation_report.md`)**:
  - Train (`phase4_train_orig.csv`): `70,000` rows (`935` fraud, `1.336%`, `73.87:1` imbalance).
  - Train SMOTENC (`phase4_train_smotenc.csv`): `89,784` rows (`20,719` fraud, `23.08%`).
  - Validation (`phase4_val.csv`): `15,000` rows (`188` fraud, `1.253%`).
  - Test (`phase4_test.csv`): `15,000` rows (`177` fraud, `1.180%`, `14,823` genuine).
- **41 Engineered Features (`reports/phase4_anomaly_svd_report.md`)**: `14` base pre-authorization features + `5` Robust Z-Score (MAD) features + `1` Standard Z-Score baseline (`5` Std Z evaluated in Phase 4) + `13` anomaly flags + `4` SVD user profile features (`svd_comp_1..3`, `svd_deviation_score`).
- **Phase 4 Unsupervised Anomaly & SVD Results on Test (`N = 15,000`, `177` fraud)**:
  - `amount` Standard Z (`>3.0`): Recall `47.46%` (`84/177`), Precision `88.42%`, F1 `61.76%`.
  - `amount` Robust Z (MAD `>3.0`): Recall `92.09%` (`163/177`), Precision `5.37%`, F1 `10.14%`.
  - `balance_ratio_org` Standard Z (`>3.0`): Recall `0.00%` (`0/177`); Robust Z (MAD): Recall **`100.00%` (`177/177`)**, Precision `4.89%`.
  - Composite Robust Z (`is_anomaly_composite_30`): Recall **`100.00%` (`177/177`)**, Anomaly Rate `47.48%` (`7,122/15,000`), Precision `2.49%`.
  - Truncated SVD (`k=3` on `70,000 x 10` causal history): `66.28%` cumulative explained variance (`32.94%`, `17.67%`, `15.68%`); `svd_deviation_score` mean `1.845 ± 0.94` (genuine) vs. `2.287 ± 1.25` (fraud), `+24.0%` elevation.
- **Phase 7 Test Evaluation (`N = 15,000`, `177` fraud)**:
  - **LightGBM (Cost-Sensitive, Primary Champion)**: `PR-AUC = 0.9623`, `ROC-AUC = 0.9994`; at Opt F1 (`θ = 0.93`): `F1 = 90.91%`, `Recall = 87.57%` (`155/177`), `Precision = 94.51%`, `FP = 9`, `FN = 22`; at Opt F2 (`θ = 0.75`): `Recall = 91.53%`, `F2 = 89.90%`; at Opt Cost (`θ = 0.10`): `Recall = 99.44%` (`176/177`), `FP = 189`, `FN = 1`, simulated loss `INR 4,780`.
  - **CatBoost (Cost-Sensitive, Precision Specialist)**: `PR-AUC = 0.9442`, `ROC-AUC = 0.9989`; at `θ = 0.92`: `F1 = 88.17%`, `Precision = 92.55%`, `Recall = 84.18%`, `FP = 12`.
  - **XGBoost (Cost-Sensitive)**: `PR-AUC = 0.9574`, `ROC-AUC = 0.9992`; at `θ = 0.80`: `F1 = 88.70%`.
  - **SMOTENC Models at Opt F1**: XGBoost (`θ = 0.71`, `PR-AUC = 0.9539`, `F1 = 88.37%`), LightGBM (`θ = 0.66`, `PR-AUC = 0.9533`, `F1 = 87.32%`), CatBoost (`θ = 0.82`, `PR-AUC = 0.9552`, `F1 = 87.88%`).
- **Phase 8 TreeSHAP Explainability (`reports/phase8_shap_explainability_report.md`)**:
  - Exact margin-space additivity error `< 10^-13` (`1.42e-14` LightGBM, `0.00` CatBoost).
  - Spearman rank correlation between LightGBM and CatBoost global attributions: `0.5685`.

### B. Production Corpus (`dataset/synthetic_2026/` — Stages 1–9 & FastAPI Backend)
- **Dataset (`docs/FINAL_PROJECT_DOCUMENTATION.md`)**: `200,000` synthetic transactions (`140k` train / `30k` val / `30k` test, `2.0%` fraud across `F01`–`F08`, `47` raw ML features -> `93` Application-Only / `95` Combined OHE features) + `34,000`-row Stage 8 independent holdout (`680` fraud).
- **Stage 7 Platt Calibration & Stage 8 Holdout (`results/stage7/`, `results/stage8/`)**:
  - `optimized_lightgbm_app` (93f, `t* = 0.1600`): Stage 8 `PR-AUC = 0.998273`, `ROC-AUC = 0.999961`, `Recall = 1.0000`, `Precision = 0.7861`, `F1 = 0.8803`, `Brier = 0.000620`, `ECE = 0.00053`.
  - `optimized_catboost_combined` (95f, `t* = 0.9500`): Stage 8 `PR-AUC = 1.0000`, `ROC-AUC = 1.0000`, `Precision = 1.0000`, `Recall = 1.0000`, `F1 = 1.0000`, `Brier = 0.0`, `ECE = 0.00001`.
- **Cross-Model Comparison (`MODEL_PREDICTION_COMPARISON_REPORT.md`)**: On `validation.csv` (`N = 30,000`, `602` fraud), LightGBM App-Only (`0.1600`) vs. CatBoost Combined (`0.9500`) achieved `99.85%` agreement (`46` disagreements: `40` LGB-only, `6` CB-only).

### C. Experimental Unsupervised ML Lab (`src/ml_lab/unsupervised_lab.py`)
- **Implemented Detectors**: Local Outlier Factor (`LOF`), `DBSCAN`, `PCA Reconstruction Error`, and `One-Class SVM (RBF)`.
- **Observed Benchmark (`N = 5,000` rows of `validation.csv`, `97` frauds, `1.94%`)**:
  - `LOF`: `P = 0.1320`, `R = 0.3402`, `F1 = 0.1902`, `PR-AUC = 0.1313`, `ROC-AUC = 0.8042` (`0.284s`).
  - `PCA Reconstruction Error (k=3)`: `P = 0.0480`, `R = 0.1237`, `F1 = 0.0692`, `PR-AUC = 0.0618`, `ROC-AUC = 0.8531` (`0.109s`).
  - `One-Class SVM`: `P = 0.1787`, `R = 0.4845`, `F1 = 0.2611`, `PR-AUC = 0.1185`, `ROC-AUC = 0.7505` (`0.581s`).
  - `DBSCAN`: `P = 0.0665`, `R = 0.6392`, `F1 = 0.1204`, `933` outliers (`0.269s`).

---

## 2. Reported but Independently Unverified Facts
- Exact live NPCI production latency/throughput under real bank traffic (only FastAPI `TestClient` and local single-node benchmarks were executed).
- External generalization to real Indian UPI VPA logs (all corpora are synthetic).

---

## 3. Missing Information & Experiments
- **Isolation Forest**: Omitted in `src/ml_lab/unsupervised_lab.py` due to Windows Application Control blocking `sklearn.ensemble._hist_gradient_boosting.histogram`.
- **Deep Autoencoders & K-Means Anomaly Scoring**: Not implemented or evaluated in the repository.
- **Hybrid Supervised-Unsupervised Stage 6/8 Benchmark**: While Phase 4 SVD/MAD features fed Phase 5–7 models (`dataset/upi_transactions.csv`), `LOF`/`OCSVM`/`DBSCAN` scores were not fused into the Stage 6–8 `synthetic_2026` production models.

---

## 4. Conflicting Information Across Repository Versions
1. **Two Distinct Model & Dataset Generations**:
   - Legacy Phase 1–8 (`dataset/upi_transactions.csv`, `100k` rows, `15k` test, `177` fraud, `41` features, LightGBM Cost-Sensitive `PR-AUC = 0.9623`, `F1 = 90.91%`, `θ = 0.93`).
   - Production Stage 1–9 (`dataset/synthetic_2026/`, `200k` rows, `30k` val / `30k` test / `34k` Stage 8, `93`/`95` features, `optimized_lightgbm_app` `t* = 0.16`, `optimized_catboost_combined` `t* = 0.95`).
   - *Resolution*: Both papers explicitly state which dataset/pipeline each table comes from and never mix metrics across corpora.
2. **Legacy PaySim Attribution**: Older Phase 1–7 docs called `upi_transactions.csv` a "PaySim derivative"; `DATASET_AUTHENTICITY_AUDIT.md` proved it was generated locally by `generate_dataset.py` using PaySim-inspired column names.

---

## 5. Unsupported Claims to Avoid
- Do **not** claim real-world banking accuracy or NPCI production readiness.
- Do **not** claim `Isolation Forest`, `Autoencoders`, or `K-Means` were experimentally evaluated in this project.
- Do **not** claim `1.0000` PR-AUC on `CatBoost Combined` reflects real-world performance (it is a consequence of synthetic clearing-house feature separability).
