# Model Prediction Comparison Report: LightGBM App-Only vs. CatBoost Combined

## 1. Executive Summary & Root Cause

The difference in batch fraud predictions between **Optimized LightGBM (Application-Only)** (`18/100` flagged, threshold `0.1600`, `93` features) and **Optimized CatBoost (Combined)** (`8/100` flagged, threshold `0.9500`, `95` features) is **technically expected and mathematically consistent** with their Stage 7 threshold calibration and feature availability:

1. **Asymmetric Operating Thresholds (`0.1600` vs. `0.9500`)**:
   - **LightGBM App-Only (`0.1600`)** uses the Stage 7 **Minimum Financial Decision Cost** threshold (`FN = ₹1,000`, `FP = ₹20`, a 50:1 cost ratio). It intentionally flags borderline/moderate-suspicion transactions (`0.16 <= p_cal < 0.95`) to keep client-side recall near `99%+` when central clearing-house telemetry is unavailable.
   - **CatBoost Combined (`0.9500`)** uses all 95 features including the 2 central clearing-house network features (`receiver_inflow_to_outflow_ratio_24h` and `receiver_distinct_senders_last_24h`). Because these network signals strongly separate fraud from genuine traffic in the synthetic 2026 dataset (`Brier = 0.0`, `ECE = 2e-05`), all 5 Stage 7 optimization criteria converge at `0.9500`.
2. **Feature Set Difference (`93` vs. `95` Features)**:
   - When a transaction exhibits suspicious application-level patterns (e.g., high amount ratio, VPN/proxy, new device) but has benign/low clearing-house inflow/outflow values, LightGBM App-Only flags it (`p_cal >= 0.16`), whereas CatBoost Combined incorporates the benign clearing-house telemetry and scores it below `0.95`.

---

## 2. Input Consistency & Feature Pipeline Verification

- **Identical Input Sequence**: Both models receive the exact same transaction rows and `transaction_id` ordering via `CsvFeatureMapper.inspect_and_prepare()` and `BatchService.compare_models_on_records()`.
- **Training-Time Feature Alignment**:
  - `optimized_lightgbm_app` receives exactly `93` features matching `results/stage6/models/feature_names_app.json`.
  - `optimized_catboost_combined` receives exactly `95` features matching `results/stage6/models/feature_names_combined.json`.
  - Both apply frozen Stage 4 `RobustScaler` medians/IQRs and categorical one-hot mappings.
- **No Target or Metadata Leakage**: Tracking metadata (`transaction_id`, `timestamp`, `sender_id`, `receiver_id`, `device_id`) and any label columns (`is_fraud`, `fraud_label`) are strictly excluded from the feature matrices (`X_app`, `X_comb`).
- **Calibrated Probability & Threshold Direction**: Both models extract raw margins (`raw_score=True` for LightGBM, `RawFormulaVal` for CatBoost), apply Platt Scaling (`calibrator.predict_proba(margins.reshape(-1, 1))[:, 1]`), and classify `1 (FRAUD)` when `p_cal >= operating_threshold`.

---

## 3. Threshold Provenance (Stage 7 Calibration & Cost Audit)

Verified against `results/stage7/metrics/champion_threshold_metadata.json`, `optimal_threshold_comparison.csv`, and `calibration_metrics.csv` (3-fold expanding-window OOF, `N = 84,000`, `1,732` fraud cases):

| Model | Feature Group | Calibrator | Brier Score (Calibrated) | ECE | Selected Criterion | Threshold `t*` | OOF Precision | OOF Recall | OOF F1 |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `optimized_lightgbm_app` | Application-Only (93) | Platt Scaling | `0.000653` | `0.00046` | Min Financial Cost (`₹9,440`) | `0.1600` | `0.8230` | `0.9988` | `0.9025` |
| `optimized_catboost_combined` | Combined (95) | Platt Scaling | `0.000000` | `0.00002` | Min Financial Cost (`₹40`) | `0.9500` | `0.9988` | `1.0000` | `0.9994` |

---

## 4. Empirical Evaluation on `validation.csv` (`N = 30,000`)

Executed directly on `dataset/synthetic_2026/processed/validation.csv` (`602` actual fraud, `29,398` genuine):

- **Agreement**: `29,954 / 30,000` (**99.85%**)
- **Disagreement**: `46 / 30,000` (**0.15%**) — `40` flagged by LightGBM only, `6` flagged by CatBoost only.
- **LightGBM App-Only (`t* = 0.1600`)**:
  - Predicted Fraud: `636` (`TP = 596`, `FP = 40`, `FN = 6`, `TN = 29,358`)
  - Precision: `0.9371` | Recall: `0.9900` | F1: `0.9628` | ROC-AUC: `0.999963` | PR-AUC: `0.998334`
  - Probability distribution: `mean = 0.020220`, `median = 0.0`, `p95 = 0.000030`, `max = 0.999659`
- **CatBoost Combined (`t* = 0.9500`)**:
  - Predicted Fraud: `602` (`TP = 602`, `FP = 0`, `FN = 0`, `TN = 29,398`)
  - Precision: `1.0000` | Recall: `1.0000` | F1: `1.0000` | ROC-AUC: `1.000000` | PR-AUC: `1.000000`
  - Probability distribution: `mean = 0.020067`, `median = 0.0`, `p95 = 0.000002`, `max = 0.999995`

---

## 5. Cross-Model Comparison API & UI Implemented

- **Backend Endpoint**: `POST /api/v1/predict/batch/compare` in `src/backend/api/routes/batch.py` + `BatchService.compare_models_on_records()` in `src/backend/services/batch_service.py`.
- **Frontend Comparison View**: Added **Compare Both Models** action and a side-by-side comparison ledger in `frontend/src/pages/BatchAnalysis.tsx` displaying per-model fraud/genuine counts, agreement percentage, disagreement count, operating thresholds, average calibrated probabilities, and row-level disagreement highlighting (plus ground-truth metrics when labels exist in the CSV).

---

## 6. Test & Build Verification

- **Pytest (`tests/test_model_comparison.py`, `tests/test_batch_ownership_and_csv.py`, `tests/test_backend.py`)**: **27 passed, 0 failed** in `30.87s`.
- **Frontend (`npx tsc -b && npm run build`)**: **Passed** (`3,156` modules).

---

## 7. Recommendations

1. **Preserve Frozen Thresholds**: Keep `0.1600` for `optimized_lightgbm_app` (PSP high-recall screening) and `0.9500` for `optimized_catboost_combined` (NPCI clearing-house high-precision confirmation).
2. **Two-Stage Operational Triage**: Use LightGBM App-Only for real-time client screening, and escalate `0.16 <= p_cal < 0.95` alerts for clearing-house verification with CatBoost Combined rather than treating disagreements as model bugs.
